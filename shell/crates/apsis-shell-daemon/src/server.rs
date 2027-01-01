//! Minimal multithreaded HTTP/1.1 + SSE server built on raw `TcpListener`.

use anyhow::{Context, Result};
use serde::Serialize;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const MAX_HEADER_LINE: usize = 16 * 1024;
const MAX_BODY_BYTES: usize = 8 * 1024 * 1024;
const ACCEPT_POLL_MS: u64 = 25;
const READ_TIMEOUT: Duration = Duration::from_secs(30);
const WRITE_TIMEOUT: Duration = Duration::from_secs(10);
pub const SSE_KEEPALIVE_INTERVAL: Duration = Duration::from_secs(15);

/// Parsed inbound HTTP/1.1 request.
#[derive(Debug, Clone)]
pub struct HttpRequest {
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: HashMap<String, String>,
    pub body: Vec<u8>,
    /// Peer socket address for the connection (None for synthetic/internal requests).
    pub remote_addr: Option<SocketAddr>,
}

impl HttpRequest {
    pub fn header(&self, name: &str) -> Option<&str> {
        let lower = name.to_ascii_lowercase();
        self.headers.get(&lower).map(String::as_str)
    }

    pub fn query_param(&self, key: &str) -> Option<&str> {
        for pair in self.query.split('&') {
            if pair.is_empty() {
                continue;
            }
            let (k, v) = pair.split_once('=').unwrap_or((pair, ""));
            if k == key {
                return Some(v);
            }
        }
        None
    }

    pub fn wants_sse(&self) -> bool {
        self.header("accept")
            .map(|v| v.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false)
            || self
                .query_param("stream")
                .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
                .unwrap_or(false)
    }
}

/// Outbound HTTP/1.1 response (either buffered body or SSE callback stream).
pub enum HttpResponse {
    Fixed {
        status: u16,
        reason: &'static str,
        content_type: &'static str,
        body: Vec<u8>,
    },
    Sse(Box<dyn FnOnce(&mut SseWriter, &AtomicBool) + Send + 'static>),
}

impl HttpResponse {
    pub fn json<T: Serialize>(status: u16, value: &T) -> Self {
        let body = serde_json::to_vec(value).unwrap_or_else(|_| b"{}".to_vec());
        Self::Fixed {
            status,
            reason: status_reason(status),
            content_type: "application/json; charset=utf-8",
            body,
        }
    }

    pub fn raw_json(status: u16, body: Vec<u8>) -> Self {
        Self::Fixed {
            status,
            reason: status_reason(status),
            content_type: "application/json; charset=utf-8",
            body,
        }
    }

    pub fn error(status: u16, message: impl Into<String>) -> Self {
        let msg = message.into();
        let body = serde_json::json!({
            "ok": false,
            "error": msg,
        });
        Self::json(status, &body)
    }

    pub fn empty(status: u16) -> Self {
        Self::Fixed {
            status,
            reason: status_reason(status),
            content_type: "text/plain; charset=utf-8",
            body: Vec::new(),
        }
    }

    pub fn sse<F>(f: F) -> Self
    where
        F: FnOnce(&mut SseWriter, &AtomicBool) + Send + 'static,
    {
        Self::Sse(Box::new(f))
    }
}

/// Streaming SSE writer over an accepted `TcpStream`.
pub struct SseWriter {
    stream: TcpStream,
    closed: bool,
    last_write: Instant,
}

impl SseWriter {
    fn new(stream: TcpStream) -> std::io::Result<Self> {
        stream.set_write_timeout(Some(WRITE_TIMEOUT))?;
        let mut writer = Self {
            stream,
            closed: false,
            last_write: Instant::now(),
        };
        let head = concat!(
            "HTTP/1.1 200 OK\r\n",
            "Content-Type: text/event-stream; charset=utf-8\r\n",
            "Cache-Control: no-cache\r\n",
            "Connection: close\r\n",
            "X-Accel-Buffering: no\r\n",
            "\r\n"
        );
        writer.write_all(head.as_bytes())?;
        Ok(writer)
    }

    fn write_all(&mut self, bytes: &[u8]) -> std::io::Result<()> {
        if self.closed {
            return Err(std::io::Error::new(ErrorKind::BrokenPipe, "sse closed"));
        }
        if let Err(err) = self.stream.write_all(bytes) {
            self.closed = true;
            return Err(err);
        }
        if let Err(err) = self.stream.flush() {
            self.closed = true;
            return Err(err);
        }
        self.last_write = Instant::now();
        Ok(())
    }

    pub fn send_event(&mut self, event: &str, data: &str) -> bool {
        let mut frame = String::with_capacity(event.len() + data.len() + 18);
        frame.push_str("event: ");
        frame.push_str(event);
        frame.push('\n');
        for line in data.lines() {
            frame.push_str("data: ");
            frame.push_str(line);
            frame.push('\n');
        }
        frame.push('\n');
        self.write_all(frame.as_bytes()).is_ok()
    }

    pub fn send_data(&mut self, data: &str) -> bool {
        let mut frame = String::with_capacity(data.len() + 10);
        for line in data.lines() {
            frame.push_str("data: ");
            frame.push_str(line);
            frame.push('\n');
        }
        frame.push('\n');
        self.write_all(frame.as_bytes()).is_ok()
    }

    pub fn send_keepalive(&mut self) -> bool {
        self.write_all(b": keepalive\n\n").is_ok()
    }

    pub fn maybe_keepalive(&mut self, interval: Duration) -> bool {
        if self.last_write.elapsed() >= interval {
            self.send_keepalive()
        } else {
            !self.closed
        }
    }

    pub fn is_closed(&self) -> bool {
        self.closed
    }
}

/// Match a route pattern like `/api/sessions/:id/prompt` against an actual request path.
pub fn match_route<'a>(pattern: &str, path: &'a str) -> Option<HashMap<String, &'a str>> {
    let pat_segs: Vec<&str> = pattern.trim_matches('/').split('/').collect();
    let path_segs: Vec<&str> = path.trim_matches('/').split('/').collect();
    if pat_segs.len() != path_segs.len() {
        return None;
    }
    let mut params = HashMap::new();
    for (p, s) in pat_segs.iter().zip(path_segs.iter()) {
        if let Some(key) = p.strip_prefix(':') {
            if s.is_empty() {
                return None;
            }
            params.insert(key.to_string(), *s);
        } else if p != s {
            return None;
        }
    }
    Some(params)
}

pub type RouteHandler = Arc<dyn Fn(HttpRequest) -> HttpResponse + Send + Sync + 'static>;

/// Running multithreaded HTTP/1.1 + SSE server handle.
pub struct HttpServer {
    local_addr: SocketAddr,
    shutdown: Arc<AtomicBool>,
    accept_thread: Option<JoinHandle<()>>,
    on_shutdown: Mutex<Vec<Box<dyn FnOnce() + Send + 'static>>>,
}

impl HttpServer {
    pub fn bind_and_start(
        bind_addr: &str,
        shutdown: Arc<AtomicBool>,
        handler: RouteHandler,
    ) -> Result<Self> {
        let listener = TcpListener::bind(bind_addr)
            .with_context(|| format!("failed to bind daemon HTTP server on {bind_addr}"))?;
        let local_addr = listener.local_addr()?;
        listener.set_nonblocking(true)?;

        let shutdown_bg = Arc::clone(&shutdown);
        let accept_thread = thread::Builder::new()
            .name("apsis-shell-daemon-accept".to_string())
            .spawn(move || {
                while !shutdown_bg.load(Ordering::Relaxed) {
                    match listener.accept() {
                        Ok((stream, _peer)) => {
                            let h = Arc::clone(&handler);
                            let sd = Arc::clone(&shutdown_bg);
                            let _ = thread::Builder::new()
                                .name("apsis-shell-daemon-conn".to_string())
                                .spawn(move || handle_connection(stream, h, sd));
                        }
                        Err(e) if e.kind() == ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
                        }
                        Err(_) => {
                            if shutdown_bg.load(Ordering::Relaxed) {
                                break;
                            }
                            thread::sleep(Duration::from_millis(ACCEPT_POLL_MS));
                        }
                    }
                }
            })
            .context("failed to spawn daemon accept thread")?;

        Ok(Self {
            local_addr,
            shutdown,
            accept_thread: Some(accept_thread),
            on_shutdown: Mutex::new(Vec::new()),
        })
    }

    pub fn local_addr(&self) -> SocketAddr {
        self.local_addr
    }

    pub fn shutdown_flag(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.shutdown)
    }

    pub fn register_shutdown_hook(&self, hook: impl FnOnce() + Send + 'static) {
        self.on_shutdown.lock().expect("lock shutdown hooks").push(Box::new(hook));
    }

    pub fn shutdown(&mut self) {
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(handle) = self.accept_thread.take() {
            let _ = handle.join();
        }
        let hooks: Vec<_> = self
            .on_shutdown
            .lock()
            .expect("lock shutdown hooks")
            .drain(..)
            .collect();
        for hook in hooks {
            hook();
        }
    }
}

impl Drop for HttpServer {
    fn drop(&mut self) {
        self.shutdown();
    }
}

fn handle_connection(stream: TcpStream, handler: RouteHandler, shutdown: Arc<AtomicBool>) {
    let _ = stream.set_nonblocking(false);
    let _ = stream.set_read_timeout(Some(READ_TIMEOUT));
    let _ = stream.set_write_timeout(Some(WRITE_TIMEOUT));

    let mut req = match read_request(&stream) {
        Ok(Some(r)) => r,
        Ok(None) => return,
        Err((status, msg)) => {
            let mut w = stream;
            let _ = write_fixed_response(&mut w, status, status_reason(status), "application/json", msg.as_bytes());
            return;
        }
    };
    req.remote_addr = stream.peer_addr().ok();

    let resp = handler(req);
    match resp {
        HttpResponse::Fixed {
            status,
            reason,
            content_type,
            body,
        } => {
            let mut w = stream;
            let _ = write_fixed_response(&mut w, status, reason, content_type, &body);
        }
        HttpResponse::Sse(stream_fn) => {
            if let Ok(mut sse) = SseWriter::new(stream) {
                stream_fn(&mut sse, &shutdown);
            }
        }
    }
}

fn read_request(stream: &TcpStream) -> Result<Option<HttpRequest>, (u16, String)> {
    let cloned = stream
        .try_clone()
        .map_err(|e| (500, format!(r#"{{"ok":false,"error":"{e}"}}"#)))?;
    let mut reader = BufReader::new(cloned);

    let mut req_line = String::new();
    match reader.read_line(&mut req_line) {
        Ok(0) => return Ok(None),
        Ok(_) => {}
        Err(e) if e.kind() == ErrorKind::TimedOut || e.kind() == ErrorKind::WouldBlock => {
            return Ok(None);
        }
        Err(e) => return Err((400, format!(r#"{{"ok":false,"error":"read error: {e}"}}"#))),
    }
    if req_line.len() > MAX_HEADER_LINE {
        return Err((431, r#"{"ok":false,"error":"request line too long"}"#.to_string()));
    }
    let req_line = req_line.trim_end_matches(&['\r', '\n'][..]);
    let mut parts = req_line.split_whitespace();
    let method = parts.next().unwrap_or("").to_ascii_uppercase();
    let target = parts.next().unwrap_or("");
    let _version = parts.next().unwrap_or("");
    if method.is_empty() || target.is_empty() {
        return Err((400, r#"{"ok":false,"error":"malformed request line"}"#.to_string()));
    }

    let (path, query) = match target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (target.to_string(), String::new()),
    };

    let mut headers = HashMap::new();
    let mut content_length = 0usize;
    loop {
        let mut line = String::new();
        let n = reader
            .read_line(&mut line)
            .map_err(|e| (400, format!(r#"{{"ok":false,"error":"header read error: {e}"}}"#)))?;
        if n == 0 {
            break;
        }
        if line.len() > MAX_HEADER_LINE {
            return Err((431, r#"{"ok":false,"error":"header too large"}"#.to_string()));
        }
        let trimmed = line.trim_end_matches(&['\r', '\n'][..]);
        if trimmed.is_empty() {
            break;
        }
        if let Some((k, v)) = trimmed.split_once(':') {
            let key = k.trim().to_ascii_lowercase();
            let val = v.trim().to_string();
            if key == "content-length" {
                content_length = val
                    .parse::<usize>()
                    .map_err(|_| (400, r#"{"ok":false,"error":"invalid content-length"}"#.to_string()))?;
            }
            headers.insert(key, val);
        }
    }

    if content_length > MAX_BODY_BYTES {
        return Err((413, r#"{"ok":false,"error":"request body too large"}"#.to_string()));
    }

    let mut body = vec![0u8; content_length];
    if content_length > 0 {
        reader
            .read_exact(&mut body)
            .map_err(|e| (400, format!(r#"{{"ok":false,"error":"body read error: {e}"}}"#)))?;
    }

    Ok(Some(HttpRequest {
        method,
        path,
        query,
        headers,
        body,
        remote_addr: None,
    }))
}

fn write_fixed_response(
    stream: &mut TcpStream,
    status: u16,
    reason: &str,
    content_type: &str,
    body: &[u8],
) -> std::io::Result<()> {
    let head = format!(
        "HTTP/1.1 {status} {reason}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(head.as_bytes())?;
    if !body.is_empty() {
        stream.write_all(body)?;
    }
    stream.flush()
}

fn status_reason(status: u16) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        400 => "Bad Request",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Payload Too Large",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "OK",
    }
}

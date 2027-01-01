//! Raw HTTP/1.1 loopback client for `apsis-core` with SSE streaming,
//! KV-cache-preserving verbatim JSON splicing, cancellation, retry, and `ureq` fallback.

use crate::types::{ChatMessage, Effort, EngineStatsSnapshot, Role, ToolCall, UsageInfo};
use serde_json::{json, Value};
use std::fmt;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{Shutdown, TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

const MAX_RESPONSE_HEAD: usize = 64 * 1024;
const MAX_BUSY_RETRIES: usize = 4;
const DEFAULT_RETRY_AFTER_MS: u64 = 2_000;
const MAX_RETRY_AFTER_MS: u64 = 10_000;
const IO_POLL_TIMEOUT: Duration = Duration::from_millis(250);
const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
const NON_STREAM_TIMEOUT: Duration = Duration::from_secs(30);

/// Parameters for a `/v1/chat/completions` request.
#[derive(Debug, Clone)]
pub struct ChatRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,
    pub tools_json: String,
    pub reasoning_effort: Effort,
    pub temperature: f32,
    pub max_tokens: Option<u32>,
    pub stream: bool,
}

/// Live streaming delta callbacks invoked as SSE events arrive.
pub struct StreamCallbacks<'a> {
    pub on_reasoning: &'a mut dyn FnMut(&str),
    pub on_content: &'a mut dyn FnMut(&str),
    /// Called for every streamed tool-call delta with the slot index and the
    /// accumulated call (id, name, raw arguments so far).
    pub on_tool_call: &'a mut dyn FnMut(usize, &ToolCall),
    /// Live tool-call preparation progress from `apsis-core` (emitted while the
    /// model is still generating raw tool-call arguments, before the final call).
    pub on_tool_progress: &'a mut dyn FnMut(usize, &str, &str, &str, usize),
    /// Live prompt-prefill progress from `apsis-core` (large/cold prompt chunks).
    pub on_prefill_progress: &'a mut dyn FnMut(&PrefillSample),
}

/// One prefill-progress sample forwarded from `apsis-core`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PrefillSample {
    pub percent: f32,
    pub read_tokens: usize,
    pub total_tokens: usize,
    pub reused_tokens: usize,
    pub new_tokens: usize,
    pub prefill_tok_s: f64,
    pub elapsed_ms: u64,
}

/// Final assembled response and timing metrics from `chat_stream`.
#[derive(Debug, Clone)]
pub struct ChatResponse {
    pub message: ChatMessage,
    pub finish_reason: String,
    pub usage: UsageInfo,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub decode_tok_s: f64,
}

/// Errors produced by `EngineClient`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EngineError {
    Busy { retry_after_ms: u64, message: String },
    MalformedToolCall(String),
    ContextOverflow(String),
    Cancelled,
    Http { status: u16, message: String },
    Io(String),
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            EngineError::Busy {
                retry_after_ms,
                message,
            } => write!(f, "engine busy (retry after {retry_after_ms}ms): {message}"),
            EngineError::MalformedToolCall(msg) => write!(f, "malformed tool call: {msg}"),
            EngineError::ContextOverflow(msg) => write!(f, "context overflow: {msg}"),
            EngineError::Cancelled => f.write_str("request cancelled"),
            EngineError::Http { status, message } => write!(f, "http {status}: {message}"),
            EngineError::Io(msg) => write!(f, "engine io error: {msg}"),
        }
    }
}

impl std::error::Error for EngineError {}

/// HTTP client speaking directly to `apsis-core` on loopback via raw `TcpStream`
/// (guaranteeing explicit `Content-Length`, no `Origin`, no chunked POST) with a `ureq`
/// fallback for non-loopback or `https://` endpoints.
#[derive(Debug, Clone)]
pub struct EngineClient {
    base_url: String,
    loopback: Option<LoopbackTarget>,
    ureq_agent: ureq::Agent,
}

#[derive(Debug, Clone)]
struct LoopbackTarget {
    host_header: String,
    connect_host: String,
    port: u16,
    path_prefix: String,
}

impl EngineClient {
    pub fn new(base_url: impl Into<String>) -> Self {
        let base_url = base_url.into().trim().trim_end_matches('/').to_string();
        let loopback = parse_loopback_url(&base_url);
        let ureq_agent: ureq::Agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .timeout_connect(Some(CONNECT_TIMEOUT))
            .build()
            .into();
        Self {
            base_url,
            loopback,
            ureq_agent,
        }
    }

    pub fn base_url(&self) -> &str {
        &self.base_url
    }

    /// `GET /health`. Returns `Ok(true)` on HTTP 200, `Ok(false)` on non-200 HTTP status.
    pub fn health(&self) -> Result<bool, EngineError> {
        let (status, _body, _retry_after) = self.request_json("GET", "/health", None)?;
        Ok(status == 200)
    }

    /// `GET /v1/stats`.
    pub fn stats(&self) -> Result<EngineStatsSnapshot, EngineError> {
        let (status, body, retry_after) = self.request_json("GET", "/v1/stats", None)?;
        if status != 200 {
            return Err(classify_http_error(status, &body, retry_after));
        }
        serde_json::from_str(&body)
            .map_err(|e| EngineError::Io(format!("failed to parse /v1/stats JSON: {e}")))
    }

    /// `POST /v1/model/load` with `{}`.
    pub fn model_load(&self) -> Result<Value, EngineError> {
        let (status, body, retry_after) =
            self.request_json("POST", "/v1/model/load", Some("{}"))?;
        if status != 200 {
            return Err(classify_http_error(status, &body, retry_after));
        }
        serde_json::from_str(&body)
            .map_err(|e| EngineError::Io(format!("failed to parse /v1/model/load JSON: {e}")))
    }

    /// `POST /v1/model/unload` with `{}`.
    pub fn model_unload(&self) -> Result<Value, EngineError> {
        let (status, body, retry_after) =
            self.request_json("POST", "/v1/model/unload", Some("{}"))?;
        if status != 200 {
            return Err(classify_http_error(status, &body, retry_after));
        }
        serde_json::from_str(&body)
            .map_err(|e| EngineError::Io(format!("failed to parse /v1/model/unload JSON: {e}")))
    }

    /// `POST /v1/chat/completions` with streaming SSE parsing, verbatim `tools_json`
    /// splicing, `503` retries honoring `Retry-After`, and prompt cancellation.
    pub fn chat_stream(
        &self,
        req: &ChatRequest,
        cancel: &Arc<AtomicBool>,
        callbacks: &mut StreamCallbacks<'_>,
    ) -> Result<ChatResponse, EngineError> {
        let body = build_chat_body(req);
        let mut attempt = 0usize;

        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(EngineError::Cancelled);
            }

            let res = match &self.loopback {
                Some(target) => {
                    chat_stream_loopback(target, &body, req.stream, cancel, callbacks)
                }
                None => chat_stream_ureq(
                    &self.ureq_agent,
                    &self.base_url,
                    &body,
                    req.stream,
                    cancel,
                    callbacks,
                ),
            };

            match res {
                Err(EngineError::Busy {
                    retry_after_ms,
                    message,
                }) if attempt < MAX_BUSY_RETRIES => {
                    attempt += 1;
                    let wait_ms = retry_after_ms.min(MAX_RETRY_AFTER_MS);
                    if !sleep_interruptible(Duration::from_millis(wait_ms), cancel) {
                        return Err(EngineError::Cancelled);
                    }
                    let _ = message;
                }
                other => return other,
            }
        }
    }

    /// Spawn a background thread polling `GET /v1/stats` at `interval_active_ms`
    /// when `active` is true and `interval_idle_ms` otherwise.
    pub fn spawn_stats_poller(
        base_url: String,
        interval_active_ms: u64,
        interval_idle_ms: u64,
        stop: Arc<AtomicBool>,
        active: Arc<AtomicBool>,
        on_stats: impl Fn(EngineStatsSnapshot) + Send + 'static,
    ) -> JoinHandle<()> {
        Self::spawn_stats_poller_with_error(
            base_url,
            interval_active_ms,
            interval_idle_ms,
            stop,
            active,
            move |res| {
                if let Ok(snap) = res {
                    on_stats(snap);
                }
            },
        )
    }

    /// Like `spawn_stats_poller`, but forwards both successful snapshots and errors so
    /// consumers can detect when the engine goes offline and when it recovers.
    pub fn spawn_stats_poller_with_error(
        base_url: String,
        interval_active_ms: u64,
        interval_idle_ms: u64,
        stop: Arc<AtomicBool>,
        active: Arc<AtomicBool>,
        mut on_result: impl FnMut(Result<EngineStatsSnapshot, EngineError>) + Send + 'static,
    ) -> JoinHandle<()> {
        let client = EngineClient::new(base_url);
        let active_dur = Duration::from_millis(interval_active_ms.max(50));
        let idle_dur = Duration::from_millis(interval_idle_ms.max(50));

        std::thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                on_result(client.stats());
                let wait = if active.load(Ordering::Relaxed) {
                    active_dur
                } else {
                    idle_dur
                };
                if !sleep_interruptible(wait, &stop) {
                    break;
                }
            }
        })
    }

    fn request_json(
        &self,
        method: &str,
        path: &str,
        body: Option<&str>,
    ) -> Result<(u16, String, u64), EngineError> {
        match &self.loopback {
            Some(target) => request_json_loopback(target, method, path, body),
            None => request_json_ureq(&self.ureq_agent, &self.base_url, method, path, body),
        }
    }
}

/// Build the exact `/v1/chat/completions` JSON payload while preserving
/// `reasoning_content`, raw `tool_calls[].function.arguments`, and `tools_json` verbatim.
pub(crate) fn build_chat_body(req: &ChatRequest) -> String {
    let model_json = serde_json::to_string(&req.model).unwrap_or_else(|_| "\"\"".to_string());
    let effort_json = serde_json::to_string(req.reasoning_effort.as_str())
        .unwrap_or_else(|_| "\"high\"".to_string());
    let temp = if req.temperature.is_finite() {
        req.temperature
    } else {
        0.0
    };
    let temp_json = serde_json::to_string(&temp).unwrap_or_else(|_| "0.0".to_string());

    let messages_val: Vec<Value> = req.messages.iter().map(ChatMessage::to_api_json).collect();
    let messages_json =
        serde_json::to_string(&messages_val).unwrap_or_else(|_| "[]".to_string());

    let mut out = String::with_capacity(messages_json.len() + req.tools_json.len() + 256);
    out.push_str("{\"model\":");
    out.push_str(&model_json);
    out.push_str(",\"messages\":");
    out.push_str(&messages_json);

    let tools_trimmed = req.tools_json.trim();
    if !tools_trimmed.is_empty() && tools_trimmed != "[]" {
        out.push_str(",\"tools\":");
        out.push_str(tools_trimmed);
    }

    out.push_str(",\"reasoning_effort\":");
    out.push_str(&effort_json);
    out.push_str(",\"temperature\":");
    out.push_str(&temp_json);

    if let Some(max_tokens) = req.max_tokens {
        out.push_str(",\"max_tokens\":");
        out.push_str(&max_tokens.to_string());
    }

    out.push_str(",\"stream\":");
    out.push_str(if req.stream { "true" } else { "false" });
    out.push('}');
    out
}

fn parse_loopback_url(base_url: &str) -> Option<LoopbackTarget> {
    let rest = if let Some(r) = base_url.strip_prefix("http://") {
        r
    } else if base_url.len() >= 7 && base_url[..7].eq_ignore_ascii_case("http://") {
        &base_url[7..]
    } else {
        return None;
    };

    let (authority, path_prefix) = match rest.find('/') {
        Some(idx) => (&rest[..idx], rest[idx..].trim_end_matches('/').to_string()),
        None => (rest, String::new()),
    };

    let (host, port_str) = match authority.rsplit_once(':') {
        Some((h, p)) => (h, Some(p)),
        None => (authority, None),
    };

    let host_lc = host.to_ascii_lowercase();
    if !matches!(host_lc.as_str(), "127.0.0.1" | "localhost") {
        return None;
    }

    let port = match port_str {
        Some(p) => p.parse::<u16>().ok()?,
        None => 80,
    };

    let host_header = format!("{host_lc}:{port}");
    Some(LoopbackTarget {
        host_header,
        connect_host: "127.0.0.1".to_string(),
        port,
        path_prefix,
    })
}

fn connect_loopback(target: &LoopbackTarget) -> Result<TcpStream, EngineError> {
    let addr = format!("{}:{}", target.connect_host, target.port)
        .to_socket_addrs()
        .map_err(|e| EngineError::Io(format!("resolve {}: {e}", target.host_header)))?
        .next()
        .ok_or_else(|| EngineError::Io(format!("no socket address for {}", target.host_header)))?;

    let stream = TcpStream::connect_timeout(&addr, CONNECT_TIMEOUT)
        .map_err(|e| EngineError::Io(format!("connect {}: {e}", target.host_header)))?;
    let _ = stream.set_nodelay(true);
    let _ = stream.set_write_timeout(Some(CONNECT_TIMEOUT));
    let _ = stream.set_read_timeout(Some(IO_POLL_TIMEOUT));
    Ok(stream)
}

fn write_http_request(
    stream: &mut TcpStream,
    method: &str,
    full_path: &str,
    host_header: &str,
    accept: &str,
    body: Option<&str>,
) -> Result<(), EngineError> {
    let mut head = String::with_capacity(256);
    head.push_str(&format!("{method} {full_path} HTTP/1.1\r\n"));
    head.push_str(&format!("Host: {host_header}\r\n"));
    head.push_str(&format!("Accept: {accept}\r\n"));
    if let Some(b) = body {
        head.push_str("Content-Type: application/json\r\n");
        head.push_str(&format!("Content-Length: {}\r\n", b.len()));
    }
    head.push_str("Connection: close\r\n\r\n");

    stream
        .write_all(head.as_bytes())
        .map_err(|e| EngineError::Io(format!("write request headers: {e}")))?;
    if let Some(b) = body {
        stream
            .write_all(b.as_bytes())
            .map_err(|e| EngineError::Io(format!("write request body: {e}")))?;
    }
    stream
        .flush()
        .map_err(|e| EngineError::Io(format!("flush request: {e}")))?;
    Ok(())
}

struct ParsedResponseHead {
    status: u16,
    headers: Vec<(String, String)>,
    leftover: Vec<u8>,
}

impl ParsedResponseHead {
    fn header(&self, name: &str) -> Option<&str> {
        self.headers
            .iter()
            .find(|(k, _)| k == name)
            .map(|(_, v)| v.as_str())
    }

    fn is_chunked(&self) -> bool {
        self.header("transfer-encoding")
            .map(|v| {
                v.split(',')
                    .any(|part| part.trim().eq_ignore_ascii_case("chunked"))
            })
            .unwrap_or(false)
    }

    fn content_length(&self) -> Option<usize> {
        self.header("content-length")
            .and_then(|v| v.trim().parse::<usize>().ok())
    }

    fn is_event_stream(&self) -> bool {
        self.header("content-type")
            .map(|v| v.to_ascii_lowercase().contains("text/event-stream"))
            .unwrap_or(false)
    }

    fn retry_after_ms(&self) -> u64 {
        parse_retry_after_ms(self.header("retry-after"))
    }
}

fn parse_retry_after_ms(header: Option<&str>) -> u64 {
    let Some(raw) = header else {
        return DEFAULT_RETRY_AFTER_MS;
    };
    match raw.trim().parse::<u64>() {
        Ok(secs) => secs.saturating_mul(1000).min(MAX_RETRY_AFTER_MS),
        Err(_) => DEFAULT_RETRY_AFTER_MS,
    }
}

fn read_response_head(
    stream: &mut TcpStream,
    cancel: &AtomicBool,
    hard_timeout: Option<Duration>,
) -> Result<ParsedResponseHead, EngineError> {
    let start = Instant::now();
    let mut buf = Vec::with_capacity(4096);
    let mut tmp = [0u8; 4096];

    let end = loop {
        if cancel.load(Ordering::Relaxed) {
            let _ = stream.shutdown(Shutdown::Both);
            return Err(EngineError::Cancelled);
        }
        if let Some(limit) = hard_timeout {
            if start.elapsed() >= limit {
                return Err(EngineError::Io("timed out waiting for response headers".into()));
            }
        }
        if let Some(pos) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
            break pos;
        }
        if buf.len() > MAX_RESPONSE_HEAD {
            return Err(EngineError::Io("response headers exceeded 64 KiB".into()));
        }
        match stream.read(&mut tmp) {
            Ok(0) => {
                return Err(EngineError::Io(
                    "connection closed before HTTP response headers".into(),
                ));
            }
            Ok(n) => buf.extend_from_slice(&tmp[..n]),
            Err(e) if matches!(e.kind(), ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                continue;
            }
            Err(e) => return Err(EngineError::Io(format!("read response headers: {e}"))),
        }
    };

    let leftover = buf.split_off(end + 4);
    let head_str = String::from_utf8_lossy(&buf);
    let mut lines = head_str.split("\r\n");
    let status_line = lines.next().unwrap_or("");
    let status = status_line
        .split_whitespace()
        .nth(1)
        .and_then(|s| s.parse::<u16>().ok())
        .ok_or_else(|| EngineError::Io(format!("invalid HTTP status line: {status_line:?}")))?;

    let mut headers = Vec::new();
    for line in lines {
        if let Some((k, v)) = line.split_once(':') {
            headers.push((k.trim().to_ascii_lowercase(), v.trim().to_string()));
        }
    }

    Ok(ParsedResponseHead {
        status,
        headers,
        leftover,
    })
}

/// Decodes optional HTTP/1.1 `Transfer-Encoding: chunked` and `Content-Length` framing
/// while polling `cancel` on read timeouts.
struct HttpBodyReader {
    stream: TcpStream,
    raw: Vec<u8>,
    pos: usize,
    chunked: bool,
    chunk_rem: usize,
    chunk_done: bool,
    chunk_need_crlf: bool,
    content_length: Option<usize>,
    total_read: usize,
}

impl HttpBodyReader {
    fn new(stream: TcpStream, head: &ParsedResponseHead) -> Self {
        Self {
            stream,
            raw: head.leftover.clone(),
            pos: 0,
            chunked: head.is_chunked(),
            chunk_rem: 0,
            chunk_done: false,
            chunk_need_crlf: false,
            content_length: if head.is_chunked() {
                None
            } else {
                head.content_length()
            },
            total_read: 0,
        }
    }

    fn cancel_and_shutdown(&self) -> EngineError {
        let _ = self.stream.shutdown(Shutdown::Both);
        EngineError::Cancelled
    }

    fn fill_raw(&mut self, cancel: &AtomicBool, hard_deadline: Option<Instant>) -> Result<bool, EngineError> {
        let mut tmp = [0u8; 8192];
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(self.cancel_and_shutdown());
            }
            if let Some(deadline) = hard_deadline {
                if Instant::now() >= deadline {
                    return Err(EngineError::Io("timed out reading response body".into()));
                }
            }
            match self.stream.read(&mut tmp) {
                Ok(0) => return Ok(false),
                Ok(n) => {
                    self.raw.clear();
                    self.raw.extend_from_slice(&tmp[..n]);
                    self.pos = 0;
                    return Ok(true);
                }
                Err(e)
                    if matches!(
                        e.kind(),
                        ErrorKind::Interrupted | ErrorKind::WouldBlock | ErrorKind::TimedOut
                    ) =>
                {
                    continue;
                }
                Err(e) => return Err(EngineError::Io(format!("read response body: {e}"))),
            }
        }
    }

    fn next_raw_byte(
        &mut self,
        cancel: &AtomicBool,
        hard_deadline: Option<Instant>,
    ) -> Result<Option<u8>, EngineError> {
        if self.pos >= self.raw.len() && !self.fill_raw(cancel, hard_deadline)? {
            return Ok(None);
        }
        let b = self.raw[self.pos];
        self.pos += 1;
        Ok(Some(b))
    }

    fn read_raw_line(
        &mut self,
        cancel: &AtomicBool,
        hard_deadline: Option<Instant>,
    ) -> Result<Option<Vec<u8>>, EngineError> {
        let mut line = Vec::new();
        loop {
            match self.next_raw_byte(cancel, hard_deadline)? {
                None => {
                    if line.is_empty() {
                        return Ok(None);
                    }
                    return Ok(Some(line));
                }
                Some(b'\n') => {
                    if line.last() == Some(&b'\r') {
                        line.pop();
                    }
                    return Ok(Some(line));
                }
                Some(b) => line.push(b),
            }
        }
    }

    fn read_decoded(
        &mut self,
        out: &mut Vec<u8>,
        cancel: &AtomicBool,
        hard_deadline: Option<Instant>,
    ) -> Result<usize, EngineError> {
        if !self.chunked {
            if let Some(len) = self.content_length {
                if self.total_read >= len {
                    return Ok(0);
                }
            }
            if self.pos >= self.raw.len() && !self.fill_raw(cancel, hard_deadline)? {
                return Ok(0);
            }
            let avail = self.raw.len() - self.pos;
            let take = match self.content_length {
                Some(len) => avail.min(len - self.total_read),
                None => avail,
            };
            out.extend_from_slice(&self.raw[self.pos..self.pos + take]);
            self.pos += take;
            self.total_read += take;
            return Ok(take);
        }

        // Chunked transfer-encoding decoder.
        loop {
            if self.chunk_done {
                return Ok(0);
            }
            if self.chunk_rem == 0 {
                if self.chunk_need_crlf {
                    let _ = self.read_raw_line(cancel, hard_deadline)?;
                    self.chunk_need_crlf = false;
                }
                let Some(size_line) = self.read_raw_line(cancel, hard_deadline)? else {
                    self.chunk_done = true;
                    return Ok(0);
                };
                let size_str = String::from_utf8_lossy(&size_line);
                let hex = size_str.split(';').next().unwrap_or("").trim();
                let size = usize::from_str_radix(hex, 16)
                    .map_err(|e| EngineError::Io(format!("invalid chunk size {hex:?}: {e}")))?;
                if size == 0 {
                    // Drain trailing headers until empty line (or EOF).
                    while let Some(trailer) = self.read_raw_line(cancel, hard_deadline)? {
                        if trailer.is_empty() {
                            break;
                        }
                    }
                    self.chunk_done = true;
                    return Ok(0);
                }
                self.chunk_rem = size;
            }

            if self.pos >= self.raw.len() && !self.fill_raw(cancel, hard_deadline)? {
                self.chunk_done = true;
                return Ok(0);
            }
            let avail = self.raw.len() - self.pos;
            let take = avail.min(self.chunk_rem);
            out.extend_from_slice(&self.raw[self.pos..self.pos + take]);
            self.pos += take;
            self.chunk_rem -= take;
            if self.chunk_rem == 0 {
                self.chunk_need_crlf = true;
            }
            return Ok(take);
        }
    }

    fn read_to_string(
        &mut self,
        cancel: &AtomicBool,
        hard_timeout: Option<Duration>,
    ) -> Result<String, EngineError> {
        let deadline = hard_timeout.map(|d| Instant::now() + d);
        let mut buf = Vec::new();
        while self.read_decoded(&mut buf, cancel, deadline)? > 0 {}
        Ok(String::from_utf8_lossy(&buf).into_owned())
    }

    fn stream_lines(
        &mut self,
        cancel: &AtomicBool,
        mut on_line: impl FnMut(&str) -> Result<bool, EngineError>,
    ) -> Result<(), EngineError> {
        let mut pending = Vec::new();
        let mut chunk = Vec::with_capacity(4096);
        loop {
            if cancel.load(Ordering::Relaxed) {
                return Err(self.cancel_and_shutdown());
            }
            chunk.clear();
            let n = self.read_decoded(&mut chunk, cancel, None)?;
            if n == 0 {
                if !pending.is_empty() {
                    if pending.last() == Some(&b'\r') {
                        pending.pop();
                    }
                    let line = String::from_utf8_lossy(&pending);
                    let _ = on_line(&line)?;
                }
                return Ok(());
            }
            pending.extend_from_slice(&chunk);
            while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                let mut line_bytes: Vec<u8> = pending.drain(..=pos).collect();
                line_bytes.pop(); // '\n'
                if line_bytes.last() == Some(&b'\r') {
                    line_bytes.pop();
                }
                let line = String::from_utf8_lossy(&line_bytes);
                if !on_line(&line)? {
                    return Ok(());
                }
            }
        }
    }
}

fn request_json_loopback(
    target: &LoopbackTarget,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String, u64), EngineError> {
    let cancel = AtomicBool::new(false);
    let mut stream = connect_loopback(target)?;
    let full_path = format!("{}{path}", target.path_prefix);
    write_http_request(
        &mut stream,
        method,
        &full_path,
        &target.host_header,
        "application/json",
        body,
    )?;
    let head = read_response_head(&mut stream, &cancel, Some(NON_STREAM_TIMEOUT))?;
    let status = head.status;
    let retry_after = head.retry_after_ms();
    let mut reader = HttpBodyReader::new(stream, &head);
    let text = reader.read_to_string(&cancel, Some(NON_STREAM_TIMEOUT))?;
    Ok((status, text, retry_after))
}

fn request_json_ureq(
    agent: &ureq::Agent,
    base_url: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> Result<(u16, String, u64), EngineError> {
    let url = format!("{base_url}{path}");
    let mut resp = match method {
        "GET" => agent.get(&url).call(),
        "POST" => agent
            .post(&url)
            .header("Content-Type", "application/json")
            .send(body.unwrap_or("{}")),
        other => {
            return Err(EngineError::Io(format!("unsupported HTTP method: {other}")));
        }
    }
    .map_err(|e| EngineError::Io(format!("request {method} {url}: {e}")))?;

    let status = resp.status().as_u16();
    let retry_after = parse_retry_after_ms(
        resp.headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
    );
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| EngineError::Io(format!("read response {url}: {e}")))?;
    Ok((status, text, retry_after))
}

fn chat_stream_loopback(
    target: &LoopbackTarget,
    body: &str,
    want_stream: bool,
    cancel: &Arc<AtomicBool>,
    callbacks: &mut StreamCallbacks<'_>,
) -> Result<ChatResponse, EngineError> {
    let started_at = Instant::now();
    let mut stream = connect_loopback(target)?;
    let full_path = format!("{}/v1/chat/completions", target.path_prefix);
    write_http_request(
        &mut stream,
        "POST",
        &full_path,
        &target.host_header,
        "text/event-stream, application/json",
        Some(body),
    )?;
    let head = read_response_head(&mut stream, cancel, None)?;
    let status = head.status;
    let retry_after = head.retry_after_ms();
    let is_sse = head.is_event_stream();
    let mut reader = HttpBodyReader::new(stream, &head);

    if status != 200 {
        let err_body = reader.read_to_string(cancel, Some(NON_STREAM_TIMEOUT))?;
        return Err(classify_http_error(status, &err_body, retry_after));
    }

    if !want_stream && !is_sse {
        let json_body = reader.read_to_string(cancel, None)?;
        return parse_non_stream_response(&json_body, started_at, callbacks);
    }

    let mut acc = StreamAccumulator::new(started_at);
    let mut stream_err: Option<EngineError> = None;

    let res = reader.stream_lines(cancel, |line| {
        if cancel.load(Ordering::Relaxed) {
            return Err(EngineError::Cancelled);
        }
        match acc.process_sse_line(line, callbacks) {
            Ok(cont) => Ok(cont),
            Err(e) => {
                stream_err = Some(e);
                Ok(false)
            }
        }
    });

    if let Some(err) = stream_err {
        return Err(err);
    }
    res?;
    Ok(acc.finish())
}

fn chat_stream_ureq(
    agent: &ureq::Agent,
    base_url: &str,
    body: &str,
    want_stream: bool,
    cancel: &Arc<AtomicBool>,
    callbacks: &mut StreamCallbacks<'_>,
) -> Result<ChatResponse, EngineError> {
    let started_at = Instant::now();
    let url = format!("{base_url}/v1/chat/completions");
    let mut resp = agent
        .post(&url)
        .header("Content-Type", "application/json")
        .header("Accept", "text/event-stream, application/json")
        .send(body)
        .map_err(|e| EngineError::Io(format!("POST {url}: {e}")))?;

    let status = resp.status().as_u16();
    let retry_after = parse_retry_after_ms(
        resp.headers()
            .get("retry-after")
            .and_then(|v| v.to_str().ok()),
    );
    let is_sse = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .map(|v| v.to_ascii_lowercase().contains("text/event-stream"))
        .unwrap_or(false);

    if status != 200 {
        let err_body = resp.body_mut().read_to_string().unwrap_or_default();
        return Err(classify_http_error(status, &err_body, retry_after));
    }

    if !want_stream && !is_sse {
        let json_body = resp
            .body_mut()
            .read_to_string()
            .map_err(|e| EngineError::Io(format!("read response {url}: {e}")))?;
        return parse_non_stream_response(&json_body, started_at, callbacks);
    }

    let mut acc = StreamAccumulator::new(started_at);
    let mut reader = resp.body_mut().as_reader();
    let mut buf = [0u8; 4096];
    let mut pending = Vec::new();

    loop {
        if cancel.load(Ordering::Relaxed) {
            return Err(EngineError::Cancelled);
        }
        match reader.read(&mut buf) {
            Ok(0) => {
                if !pending.is_empty() {
                    if pending.last() == Some(&b'\r') {
                        pending.pop();
                    }
                    let line = String::from_utf8_lossy(&pending);
                    let _ = acc.process_sse_line(&line, callbacks)?;
                }
                break;
            }
            Ok(n) => {
                pending.extend_from_slice(&buf[..n]);
                while let Some(pos) = pending.iter().position(|&b| b == b'\n') {
                    let mut line_bytes: Vec<u8> = pending.drain(..=pos).collect();
                    line_bytes.pop();
                    if line_bytes.last() == Some(&b'\r') {
                        line_bytes.pop();
                    }
                    let line = String::from_utf8_lossy(&line_bytes);
                    if !acc.process_sse_line(&line, callbacks)? {
                        return Ok(acc.finish());
                    }
                }
            }
            Err(e) if e.kind() == io::ErrorKind::Interrupted => continue,
            Err(e) => return Err(EngineError::Io(format!("read SSE stream {url}: {e}"))),
        }
    }

    Ok(acc.finish())
}

fn extract_error_fields(raw: &str) -> (String, Option<String>) {
    if let Ok(val) = serde_json::from_str::<Value>(raw) {
        if let Some(err) = val.get("error") {
            let msg = err
                .get("message")
                .and_then(Value::as_str)
                .map(str::to_string)
                .or_else(|| err.as_str().map(str::to_string))
                .unwrap_or_else(|| err.to_string());
            let code = err
                .get("code")
                .and_then(Value::as_str)
                .map(str::to_string);
            return (msg, code);
        }
    }
    let trimmed = raw.trim();
    (trimmed.to_string(), None)
}

fn classify_http_error(status: u16, body: &str, retry_after_ms: u64) -> EngineError {
    let (msg, code) = extract_error_fields(body);
    let display_msg = if msg.is_empty() {
        format!("HTTP {status}")
    } else {
        msg.clone()
    };

    if status == 503 {
        return EngineError::Busy {
            retry_after_ms,
            message: display_msg,
        };
    }

    let msg_lc = display_msg.to_ascii_lowercase();
    let code_lc = code.as_deref().unwrap_or("").to_ascii_lowercase();
    let body_lc = body.to_ascii_lowercase();

    if status == 400
        && (code_lc == "context_length_exceeded"
            || msg_lc.contains("context_length_exceeded")
            || body_lc.contains("context_length_exceeded"))
    {
        return EngineError::ContextOverflow(display_msg);
    }

    if status == 500
        && (msg_lc.contains("tool call")
            || msg_lc.contains("incomplete")
            || msg_lc.contains("unreadable")
            || body_lc.contains("tool call"))
    {
        return EngineError::MalformedToolCall(display_msg);
    }

    EngineError::Http {
        status,
        message: display_msg,
    }
}

fn parse_usage(val: &Value) -> UsageInfo {
    let prompt_tokens = val
        .get("prompt_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let completion_tokens = val
        .get("completion_tokens")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let total_tokens = val
        .get("total_tokens")
        .and_then(Value::as_u64)
        .map(|v| v as usize)
        .unwrap_or(prompt_tokens + completion_tokens);
    let cached_tokens = val
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;

    UsageInfo {
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cached_tokens: cached_tokens.min(prompt_tokens),
    }
}

fn parse_non_stream_response(
    json_body: &str,
    started_at: Instant,
    callbacks: &mut StreamCallbacks<'_>,
) -> Result<ChatResponse, EngineError> {
    let val: Value = serde_json::from_str(json_body)
        .map_err(|e| EngineError::Io(format!("failed to parse completion JSON: {e}")))?;

    if val.get("error").is_some() {
        return Err(classify_http_error(500, json_body, DEFAULT_RETRY_AFTER_MS));
    }

    let mut acc = StreamAccumulator::new(started_at);
    if let Some(usage) = val.get("usage") {
        if usage.is_object() {
            acc.usage = parse_usage(usage);
        }
    }
    if let Some(choice) = val
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|a| a.first())
    {
        if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
            acc.finish_reason = reason.to_string();
        }
        if let Some(msg) = choice.get("message") {
            acc.apply_delta(msg, callbacks);
        }
    }
    Ok(acc.finish())
}

struct StreamAccumulator {
    started_at: Instant,
    first_token_at: Option<Instant>,
    reasoning: String,
    content: String,
    tool_calls: Vec<ToolCall>,
    finish_reason: String,
    usage: UsageInfo,
}

impl StreamAccumulator {
    fn new(started_at: Instant) -> Self {
        Self {
            started_at,
            first_token_at: None,
            reasoning: String::new(),
            content: String::new(),
            tool_calls: Vec::new(),
            finish_reason: String::new(),
            usage: UsageInfo::default(),
        }
    }

    fn mark_first_token(&mut self) {
        if self.first_token_at.is_none() {
            self.first_token_at = Some(Instant::now());
        }
    }

    fn process_sse_line(
        &mut self,
        line: &str,
        callbacks: &mut StreamCallbacks<'_>,
    ) -> Result<bool, EngineError> {
        // Ignore blank lines and SSE comments (including `: keepalive`).
        if line.is_empty() || line.starts_with(':') {
            return Ok(true);
        }
        let Some(rest) = line.strip_prefix("data:") else {
            return Ok(true);
        };
        let payload = rest.strip_prefix(' ').unwrap_or(rest).trim();
        if payload.is_empty() {
            return Ok(true);
        }
        if payload == "[DONE]" {
            return Ok(false);
        }

        let val: Value = serde_json::from_str(payload)
            .map_err(|e| EngineError::Io(format!("invalid SSE JSON chunk: {e} ({payload})")))?;

        if val.get("error").is_some() {
            let (msg, code) = extract_error_fields(payload);
            let status = if code.as_deref() == Some("context_length_exceeded") {
                400
            } else {
                500
            };
            let synthetic = json!({
                "error": {
                    "message": msg,
                    "code": code,
                }
            })
            .to_string();
            return Err(classify_http_error(
                status,
                &synthetic,
                DEFAULT_RETRY_AFTER_MS,
            ));
        }

        if let Some(pf) = val.get("apsis_prefill_progress") {
            let sample = PrefillSample {
                percent: pf
                    .get("percent")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0) as f32,
                read_tokens: pf
                    .get("read_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                total_tokens: pf
                    .get("total_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                reused_tokens: pf
                    .get("reused_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                new_tokens: pf
                    .get("new_tokens")
                    .and_then(Value::as_u64)
                    .unwrap_or(0) as usize,
                prefill_tok_s: pf
                    .get("prefill_tok_s")
                    .and_then(Value::as_f64)
                    .unwrap_or(0.0),
                elapsed_ms: pf
                    .get("elapsed_ms")
                    .and_then(Value::as_u64)
                    .unwrap_or(0),
            };
            (callbacks.on_prefill_progress)(&sample);
        }

        if let Some(tp) = val.get("apsis_tool_progress") {
            let idx = tp
                .get("index")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            let call_id = tp.get("call_id").and_then(Value::as_str).unwrap_or("");
            let name = tp.get("name").and_then(Value::as_str).unwrap_or("");
            let path = tp.get("path").and_then(Value::as_str).unwrap_or("");
            let bytes = tp
                .get("arguments_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0) as usize;
            if !name.is_empty() {
                self.mark_first_token();
                (callbacks.on_tool_progress)(idx, call_id, name, path, bytes);
            }
        }

        if let Some(usage) = val.get("usage") {
            if usage.is_object() {
                self.usage = parse_usage(usage);
            }
        }

        if let Some(choice) = val
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|a| a.first())
        {
            if let Some(reason) = choice.get("finish_reason").and_then(Value::as_str) {
                self.finish_reason = reason.to_string();
            }
            if let Some(delta) = choice.get("delta") {
                self.apply_delta(delta, callbacks);
            }
        }

        Ok(true)
    }

    fn apply_delta(&mut self, delta: &Value, callbacks: &mut StreamCallbacks<'_>) {
        if let Some(r) = delta
            .get("reasoning_content")
            .or_else(|| delta.get("reasoning"))
            .and_then(Value::as_str)
        {
            if !r.is_empty() {
                self.mark_first_token();
                self.reasoning.push_str(r);
                (callbacks.on_reasoning)(r);
            }
        }

        if let Some(c) = delta.get("content").and_then(Value::as_str) {
            if !c.is_empty() {
                self.mark_first_token();
                self.content.push_str(c);
                (callbacks.on_content)(c);
            }
        }

        if let Some(calls) = delta.get("tool_calls").and_then(Value::as_array) {
            for (pos, item) in calls.iter().enumerate() {
                let idx = item
                    .get("index")
                    .and_then(Value::as_u64)
                    .map(|i| i as usize)
                    .unwrap_or(pos);
                while self.tool_calls.len() <= idx {
                    self.tool_calls.push(ToolCall {
                        id: String::new(),
                        name: String::new(),
                        arguments: String::new(),
                    });
                }
                let mut saw_token = false;
                let slot = &mut self.tool_calls[idx];
                if let Some(id) = item.get("id").and_then(Value::as_str) {
                    if !id.is_empty() {
                        slot.id = id.to_string();
                        saw_token = true;
                    }
                }
                if let Some(func) = item.get("function") {
                    if let Some(name) = func.get("name").and_then(Value::as_str) {
                        if !name.is_empty() {
                            if slot.name.is_empty() {
                                slot.name = name.to_string();
                            } else if slot.name != name {
                                slot.name.push_str(name);
                            }
                            saw_token = true;
                        }
                    }
                    // Concatenate arguments verbatim without parsing or re-serializing.
                    if let Some(args) = func.get("arguments").and_then(Value::as_str) {
                        if !args.is_empty() {
                            slot.arguments.push_str(args);
                            saw_token = true;
                        }
                    }
                }
                if saw_token {
                    self.mark_first_token();
                    let call = &self.tool_calls[idx];
                    (callbacks.on_tool_call)(idx, call);
                }
            }
        }
    }

    fn finish(self) -> ChatResponse {
        let finished_at = Instant::now();
        let ttft_ms = self
            .first_token_at
            .map(|t| t.duration_since(self.started_at).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let decode_ms = self
            .first_token_at
            .map(|t| finished_at.duration_since(t).as_secs_f64() * 1000.0)
            .unwrap_or(0.0);
        let decode_tok_s = if decode_ms > 0.0 && self.usage.completion_tokens > 0 {
            self.usage.completion_tokens as f64 / (decode_ms / 1000.0)
        } else {
            0.0
        };

        let tool_calls: Vec<ToolCall> = self
            .tool_calls
            .into_iter()
            .filter(|tc| !tc.id.is_empty() || !tc.name.is_empty() || !tc.arguments.is_empty())
            .collect();

        let content = if !tool_calls.is_empty() && self.content.trim().is_empty() {
            None
        } else if self.content.is_empty() {
            Some(String::new())
        } else {
            Some(self.content)
        };

        let reasoning_content = if self.reasoning.is_empty() {
            None
        } else {
            Some(self.reasoning)
        };

        let message = ChatMessage {
            role: Role::Assistant,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id: None,
            name: None,
        };

        let finish_reason = if !self.finish_reason.is_empty() {
            self.finish_reason
        } else if !message.tool_calls.is_empty() {
            "tool_calls".to_string()
        } else {
            "stop".to_string()
        };

        ChatResponse {
            message,
            finish_reason,
            usage: self.usage,
            ttft_ms,
            decode_ms,
            decode_tok_s,
        }
    }
}

fn sleep_interruptible(dur: Duration, flag: &AtomicBool) -> bool {
    let deadline = Instant::now() + dur;
    while Instant::now() < deadline {
        if flag.load(Ordering::Relaxed) {
            return false;
        }
        let remaining = deadline.saturating_duration_since(Instant::now());
        std::thread::sleep(remaining.min(Duration::from_millis(25)));
    }
    !flag.load(Ordering::Relaxed)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::canonical_tools_json;
    use std::net::TcpListener;
    use std::sync::Mutex;

    fn read_mock_http_request(stream: &mut TcpStream) -> (String, Vec<(String, String)>, String) {
        let _ = stream.set_read_timeout(Some(Duration::from_secs(5)));
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let head_end = loop {
            if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                break p;
            }
            let n = stream.read(&mut tmp).unwrap();
            assert!(n > 0, "client closed before sending headers");
            buf.extend_from_slice(&tmp[..n]);
        };
        let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
        let mut lines = head.split("\r\n");
        let req_line = lines.next().unwrap().to_string();
        let headers: Vec<(String, String)> = lines
            .filter_map(|l| l.split_once(':'))
            .map(|(k, v)| (k.trim().to_ascii_lowercase(), v.trim().to_string()))
            .collect();
        let mut body = buf.split_off(head_end + 4);
        if let Some((_, len_str)) = headers.iter().find(|(k, _)| k == "content-length") {
            let len: usize = len_str.parse().unwrap();
            while body.len() < len {
                let n = stream.read(&mut tmp).unwrap();
                assert!(n > 0, "client closed before sending full body");
                body.extend_from_slice(&tmp[..n]);
            }
            body.truncate(len);
        }
        (req_line, headers, String::from_utf8(body).unwrap())
    }

    fn spawn_mock_server(
        handler: impl FnOnce(TcpListener) + Send + 'static,
    ) -> (String, JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let handle = std::thread::spawn(move || handler(listener));
        (format!("http://127.0.0.1:{port}"), handle)
    }

    fn chunked_encode(parts: &[&str]) -> String {
        let mut out = String::new();
        for p in parts {
            out.push_str(&format!("{:x}\r\n{p}\r\n", p.len()));
        }
        out.push_str("0\r\n\r\n");
        out
    }

    #[test]
    fn chat_stream_enforces_engine_headers_and_roundtrips_verbatim_reasoning_and_args() {
        let tools_json = canonical_tools_json();
        let tools_expected = tools_json.clone();
        let raw_args = r#"{ "description" : "list",  "command":"ls -la" }"#;
        let captured = Arc::new(Mutex::new(None));
        let captured_srv = Arc::clone(&captured);

        let (url, handle) = spawn_mock_server(move |listener| {
            let (mut stream, _) = listener.accept().unwrap();
            let (req_line, headers, body) = read_mock_http_request(&mut stream);
            *captured_srv.lock().unwrap() = Some((req_line, headers, body));

            let part1 = format!(
                ": keepalive\n\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning_content\":\"Step 1. \"}}}}]}}\n\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"reasoning\":\"Step 2.\"}}}}]}}\n\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"   \"}},\"finish_reason\":null}}]}}\n\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{}}}}],\"apsis_prefill_progress\":{{\"percent\":42.5,\"read_tokens\":4250,\"total_tokens\":10000,\"reused_tokens\":2000,\"new_tokens\":8000,\"prefill_tok_s\":612.0,\"elapsed_ms\":1800}}}}\n\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{}}}}],\"apsis_tool_progress\":{{\"index\":0,\"call_id\":\"call_abc\",\"name\":\"bash\",\"path\":\"\",\"arguments_bytes\":20}}}}\n\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"id\":\"call_abc\",\"function\":{{\"name\":\"bash\",\"arguments\":{}}}}}]}}}}]}}\n\n",
                serde_json::to_string(&raw_args[..20]).unwrap()
            );
            let part2 = format!(
                ": keepalive\r\n\r\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":0,\"function\":{{\"arguments\":{}}}}}]}}}}]}}\r\n\r\n\
                 data: {{\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":1200,\"completion_tokens\":40,\"total_tokens\":1240,\"prompt_tokens_details\":{{\"cached_tokens\":1000}}}}}}\r\n\r\n\
                 data: [DONE]\r\n\r\n",
                serde_json::to_string(&raw_args[20..]).unwrap()
            );
            let body_chunked = chunked_encode(&[&part1, &part2]);
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\nConnection: close\r\n\r\n{body_chunked}"
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let client = EngineClient::new(url);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut reasoning = String::new();
        let mut content = String::new();
        let mut streamed_tools = 0usize;
        let mut progress_events = Vec::new();
        let mut prefill_events = Vec::new();
        let mut callbacks = StreamCallbacks {
            on_reasoning: &mut |s| reasoning.push_str(s),
            on_content: &mut |s| content.push_str(s),
            on_tool_call: &mut |_, _| streamed_tools += 1,
            on_tool_progress: &mut |idx, call_id, name, path, bytes| {
                progress_events.push((idx, call_id.to_string(), name.to_string(), path.to_string(), bytes));
            },
            on_prefill_progress: &mut |sample| prefill_events.push(*sample),
        };
        let req = ChatRequest {
            model: "qwen4-35b-a3b".into(),
            messages: vec![
                ChatMessage::system("sys"),
                ChatMessage::user("hi"),
            ],
            tools_json,
            reasoning_effort: Effort::High,
            temperature: 0.0,
            max_tokens: Some(1024),
            stream: true,
        };

        let resp = client.chat_stream(&req, &cancel, &mut callbacks).unwrap();
        handle.join().unwrap();

        let (req_line, headers, body) = captured.lock().unwrap().take().unwrap();
        assert_eq!(req_line, "POST /v1/chat/completions HTTP/1.1");
        assert!(headers.iter().any(|(k, v)| k == "content-length" && v.parse::<usize>().unwrap() == body.len()));
        assert!(headers.iter().any(|(k, v)| k == "content-type" && v == "application/json"));
        assert!(headers.iter().any(|(k, v)| k == "host" && v.starts_with("127.0.0.1:")));
        assert!(!headers.iter().any(|(k, _)| k == "origin"));
        assert!(!headers.iter().any(|(k, _)| k == "sec-fetch-site"));
        assert!(!headers.iter().any(|(k, _)| k == "transfer-encoding"));
        assert!(body.contains(&format!("\"tools\":{tools_expected}")));

        assert_eq!(reasoning, "Step 1. Step 2.");
        assert_eq!(resp.message.reasoning_content.as_deref(), Some("Step 1. Step 2."));
        // Whitespace-only content cleared when tool_calls are present.
        assert!(resp.message.content.is_none());
        assert_eq!(resp.message.tool_calls.len(), 1);
        assert!(streamed_tools >= 1);
        assert_eq!(
            progress_events,
            vec![(0, "call_abc".to_string(), "bash".to_string(), String::new(), 20)]
        );
        assert_eq!(
            prefill_events,
            vec![PrefillSample {
                percent: 42.5,
                read_tokens: 4250,
                total_tokens: 10000,
                reused_tokens: 2000,
                new_tokens: 8000,
                prefill_tok_s: 612.0,
                elapsed_ms: 1800,
            }]
        );
        assert_eq!(resp.message.tool_calls[0].id, "call_abc");
        assert_eq!(resp.message.tool_calls[0].name, "bash");
        assert_eq!(resp.message.tool_calls[0].arguments, raw_args);
        assert_eq!(resp.finish_reason, "tool_calls");
        assert_eq!(resp.usage.prompt_tokens, 1200);
        assert_eq!(resp.usage.completion_tokens, 40);
        assert_eq!(resp.usage.total_tokens, 1240);
        assert_eq!(resp.usage.cached_tokens, 1000);
    }

    #[test]
    fn retries_503_honoring_retry_after_and_classifies_errors() {
        let (url, handle) = spawn_mock_server(move |listener| {
            // Attempt 1: 503
            let (mut s1, _) = listener.accept().unwrap();
            let _ = read_mock_http_request(&mut s1);
            let err = r#"{"error":{"message":"engine busy"}}"#;
            s1.write_all(
                format!(
                    "HTTP/1.1 503 Service Unavailable\r\nContent-Type: application/json\r\nRetry-After: 0\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{err}",
                    err.len()
                )
                .as_bytes(),
            )
            .unwrap();

            // Attempt 2: 200 SSE
            let (mut s2, _) = listener.accept().unwrap();
            let _ = read_mock_http_request(&mut s2);
            let sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"ok\"},\"finish_reason\":\"stop\"}]}\n\ndata: [DONE]\n\n";
            s2.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                )
                .as_bytes(),
            )
            .unwrap();
        });

        let client = EngineClient::new(url);
        let cancel = Arc::new(AtomicBool::new(false));
        let mut callbacks = StreamCallbacks {
            on_reasoning: &mut |_| {},
            on_content: &mut |_| {},
            on_tool_call: &mut |_, _| {},
            on_tool_progress: &mut |_, _, _, _, _| {},
            on_prefill_progress: &mut |_| {},
        };
        let req = ChatRequest {
            model: "m".into(),
            messages: vec![ChatMessage::user("hi")],
            tools_json: "[]".into(),
            reasoning_effort: Effort::Off,
            temperature: 0.0,
            max_tokens: None,
            stream: true,
        };
        let resp = client.chat_stream(&req, &cancel, &mut callbacks).unwrap();
        handle.join().unwrap();
        assert_eq!(resp.message.content.as_deref(), Some("ok"));

        // Classification checks
        assert!(matches!(
            classify_http_error(
                400,
                r#"{"error":{"message":"too long","code":"context_length_exceeded"}}"#,
                0
            ),
            EngineError::ContextOverflow(_)
        ));
        assert!(matches!(
            classify_http_error(
                500,
                r#"{"error":{"message":"the model's tool call was incomplete or unreadable"}}"#,
                0
            ),
            EngineError::MalformedToolCall(_)
        ));
    }

    #[test]
    fn cancels_inflight_sse_stream_promptly() {
        let (url, handle) = spawn_mock_server(move |listener| {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_mock_http_request(&mut stream);
            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n: keepalive\n\n";
            let _ = stream.write_all(head.as_bytes());
            // Keep connection open longer than cancel delay.
            std::thread::sleep(Duration::from_millis(800));
        });

        let client = EngineClient::new(url);
        let cancel = Arc::new(AtomicBool::new(false));
        let cancel_bg = Arc::clone(&cancel);
        let canceller = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(120));
            cancel_bg.store(true, Ordering::Relaxed);
        });

        let mut callbacks = StreamCallbacks {
            on_reasoning: &mut |_| {},
            on_content: &mut |_| {},
            on_tool_call: &mut |_, _| {},
            on_tool_progress: &mut |_, _, _, _, _| {},
            on_prefill_progress: &mut |_| {},
        };
        let req = ChatRequest {
            model: "m".into(),
            messages: vec![ChatMessage::user("hi")],
            tools_json: "[]".into(),
            reasoning_effort: Effort::Off,
            temperature: 0.0,
            max_tokens: None,
            stream: true,
        };
        let start = Instant::now();
        let err = client.chat_stream(&req, &cancel, &mut callbacks).unwrap_err();
        assert_eq!(err, EngineError::Cancelled);
        assert!(start.elapsed() < Duration::from_millis(700));
        canceller.join().unwrap();
        let _ = handle.join();
    }

    #[test]
    fn health_stats_and_in_stream_error() {
        let (url, handle) = spawn_mock_server(move |listener| {
            // /health
            let (mut s1, _) = listener.accept().unwrap();
            let (rl, headers, _) = read_mock_http_request(&mut s1);
            assert_eq!(rl, "GET /health HTTP/1.1");
            assert!(!headers.iter().any(|(k, _)| k == "origin"));
            let b = r#"{"status":"ok"}"#;
            s1.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
                    b.len()
                )
                .as_bytes(),
            )
            .unwrap();

            // /v1/stats
            let (mut s2, _) = listener.accept().unwrap();
            let _ = read_mock_http_request(&mut s2);
            let st = r#"{"ok":true,"loaded":true,"model":"qwen4-35b-a3b"}"#;
            s2.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{st}",
                    st.len()
                )
                .as_bytes(),
            )
            .unwrap();

            // /v1/chat/completions with in-stream error
            let (mut s3, _) = listener.accept().unwrap();
            let _ = read_mock_http_request(&mut s3);
            let sse = "data: {\"error\":{\"message\":\"context_length_exceeded\",\"code\":\"context_length_exceeded\"}}\n\n";
            s3.write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                    sse.len()
                )
                .as_bytes(),
            )
            .unwrap();
        });

        let client = EngineClient::new(url);
        assert!(client.health().unwrap());
        let st = client.stats().unwrap();
        assert!(st.ok && st.loaded);

        let cancel = Arc::new(AtomicBool::new(false));
        let mut callbacks = StreamCallbacks {
            on_reasoning: &mut |_| {},
            on_content: &mut |_| {},
            on_tool_call: &mut |_, _| {},
            on_tool_progress: &mut |_, _, _, _, _| {},
            on_prefill_progress: &mut |_| {},
        };
        let req = ChatRequest {
            model: "m".into(),
            messages: vec![ChatMessage::user("hi")],
            tools_json: "[]".into(),
            reasoning_effort: Effort::Off,
            temperature: 0.0,
            max_tokens: None,
            stream: true,
        };
        let err = client.chat_stream(&req, &cancel, &mut callbacks).unwrap_err();
        assert!(matches!(err, EngineError::ContextOverflow(_)));
        handle.join().unwrap();
    }
}

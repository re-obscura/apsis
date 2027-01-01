//! LSP tool: read-only language-server navigation and diagnostics over stdio JSON-RPC.
//!
//! Actions: `diagnostics`, `definition`, `references`, `implementation`, `hover`.
//! Positions are one-based line/character (UTF-16) for the model; on the wire they are
//! converted to zero-based LSP coordinates. Servers are configured under `[lsp.servers.*]`
//! or auto-detected from well-known binaries on PATH. Each call spawns a bounded server
//! process, opens the file transiently, queries, and tears the process down.

use crate::config::{LspConfig, LspServerConfig};
use crate::tools::fs::display_rel_path;
use crate::tools::{ToolContext, ToolOutput};
use serde_json::{json, Value};
use std::collections::{BTreeMap, HashMap};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_DOCUMENT_BYTES: u64 = 4 * 1024 * 1024;
const MAX_MESSAGE_BYTES: usize = 16 * 1024 * 1024;
const MAX_LOCATIONS: usize = 60;
const MAX_HOVER_BYTES: usize = 6_000;
const MAX_DIAGNOSTICS: usize = 80;
const MAX_TIMEOUT_MS: u64 = 120_000;

struct BuiltinServer {
    id: &'static str,
    command: &'static str,
    args: &'static [&'static str],
    extensions: &'static [&'static str],
}

const BUILTIN_SERVERS: &[BuiltinServer] = &[
    BuiltinServer {
        id: "rust",
        command: "rust-analyzer",
        args: &[],
        extensions: &[".rs"],
    },
    BuiltinServer {
        id: "python-pyright",
        command: "pyright-langserver",
        args: &["--stdio"],
        extensions: &[".py", ".pyi"],
    },
    BuiltinServer {
        id: "python-pylsp",
        command: "pylsp",
        args: &[],
        extensions: &[".py", ".pyi"],
    },
    BuiltinServer {
        id: "typescript",
        command: "typescript-language-server",
        args: &["--stdio"],
        extensions: &[".ts", ".tsx", ".js", ".jsx", ".mjs", ".cjs"],
    },
    BuiltinServer {
        id: "go",
        command: "gopls",
        args: &[],
        extensions: &[".go"],
    },
    BuiltinServer {
        id: "clangd",
        command: "clangd",
        args: &[],
        extensions: &[".c", ".h", ".cc", ".cpp", ".cxx", ".hpp", ".hh"],
    },
    BuiltinServer {
        id: "lua",
        command: "lua-language-server",
        args: &[],
        extensions: &[".lua"],
    },
    BuiltinServer {
        id: "bash",
        command: "bash-language-server",
        args: &["start"],
        extensions: &[".sh", ".bash"],
    },
    BuiltinServer {
        id: "yaml",
        command: "yaml-language-server",
        args: &["--stdio"],
        extensions: &[".yaml", ".yml"],
    },
    BuiltinServer {
        id: "json",
        command: "vscode-json-language-server",
        args: &["--stdio"],
        extensions: &[".json", ".jsonc"],
    },
    BuiltinServer {
        id: "html",
        command: "vscode-html-language-server",
        args: &["--stdio"],
        extensions: &[".html", ".htm"],
    },
    BuiltinServer {
        id: "css",
        command: "vscode-css-language-server",
        args: &["--stdio"],
        extensions: &[".css", ".scss", ".less"],
    },
];

struct ResolvedServer {
    id: String,
    config: LspServerConfig,
    language_id: String,
}

fn normalize_ext(raw: &str) -> String {
    let trimmed = raw.trim().to_ascii_lowercase();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.starts_with('.') {
        trimmed
    } else {
        format!(".{trimmed}")
    }
}

fn command_on_path(command: &str) -> bool {
    if command.trim().is_empty() {
        return false;
    }
    if command.contains('/') {
        let p = Path::new(command);
        return p.is_file();
    }
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    std::env::split_paths(&paths).any(|dir| {
        let candidate = dir.join(command);
        candidate.is_file()
    })
}

fn builtin_language_id(ext: &str) -> &'static str {
    match ext {
        ".rs" => "rust",
        ".py" | ".pyi" => "python",
        ".ts" | ".tsx" => "typescript",
        ".js" | ".jsx" | ".mjs" | ".cjs" => "javascript",
        ".go" => "go",
        ".c" | ".h" => "c",
        ".cc" | ".cpp" | ".cxx" | ".hpp" | ".hh" => "cpp",
        ".lua" => "lua",
        ".sh" | ".bash" => "shellscript",
        ".yaml" | ".yml" => "yaml",
        ".json" | ".jsonc" => "json",
        ".html" | ".htm" => "html",
        ".css" | ".scss" | ".less" => "css",
        _ => "plaintext",
    }
}

fn language_for_extension(ext: &str) -> String {
    builtin_language_id(ext).to_string()
}

fn resolve_server(config: &LspConfig, ext: &str) -> Result<ResolvedServer, String> {
    if !config.enabled {
        return Err("disabled (set lsp.enabled = true in config.toml)".to_string());
    }
    // Explicitly configured servers take priority over auto-detected binaries.
    for (id, server) in &config.servers {
        let matches = server
            .extensions
            .iter()
            .map(|e| normalize_ext(e))
            .any(|e| e == ext);
        if !matches {
            continue;
        }
        if server.command.trim().is_empty() {
            return Err(format!(
                "server '{id}' for {ext} has an empty command in [lsp.servers.{id}]"
            ));
        }
        if !command_on_path(&server.command) {
            return Err(format!(
                "server '{id}' command not found: {} (configure [lsp.servers.{id}].command)",
                server.command
            ));
        }
        let language_id = server
            .language_id
            .clone()
            .filter(|s| !s.trim().is_empty())
            .unwrap_or_else(|| language_for_extension(ext));
        return Ok(ResolvedServer {
            id: id.clone(),
            config: server.clone(),
            language_id,
        });
    }
    for builtin in BUILTIN_SERVERS {
        if builtin.extensions.iter().any(|e| *e == ext) && command_on_path(builtin.command) {
            let mut cfg = LspServerConfig::default();
            cfg.command = builtin.command.to_string();
            cfg.args = builtin.args.iter().map(|s| s.to_string()).collect();
            cfg.extensions = builtin.extensions.iter().map(|s| s.to_string()).collect();
            cfg.language_id = Some(language_for_extension(ext));
            return Ok(ResolvedServer {
                id: builtin.id.to_string(),
                config: cfg,
                language_id: language_for_extension(ext),
            });
        }
    }
    Err(format!(
        "no language server configured for '{ext}' (add [lsp.servers.<id>] command/args/extensions to config.toml)"
    ))
}

fn percent_encode_path(path: &str) -> String {
    let mut out = String::with_capacity(path.len());
    for b in path.bytes() {
        let keep = b.is_ascii_alphanumeric()
            || matches!(b, b'/' | b'-' | b'_' | b'.' | b'~' | b':');
        if keep {
            out.push(b as char);
        } else {
            out.push_str(&format!("%{b:02X}"));
        }
    }
    out
}

fn path_to_uri(path: &Path) -> String {
    let abs = std::fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    format!("file://{}", percent_encode_path(&abs.to_string_lossy()))
}

fn uri_to_path(uri: &str) -> Option<PathBuf> {
    let rest = uri.strip_prefix("file://")?;
    let rest = rest.strip_prefix("localhost").unwrap_or(rest);
    let mut bytes = Vec::with_capacity(rest.len());
    let raw = rest.as_bytes();
    let mut i = 0;
    while i < raw.len() {
        if raw[i] == b'%' && i + 2 < raw.len() {
            let hex = std::str::from_utf8(&raw[i + 1..i + 3]).ok();
            if let Some(v) = hex.and_then(|h| u8::from_str_radix(h, 16).ok()) {
                bytes.push(v);
                i += 3;
                continue;
            }
        }
        bytes.push(raw[i]);
        i += 1;
    }
    Some(PathBuf::from(String::from_utf8_lossy(&bytes).into_owned()))
}

fn which_extension(path: &Path) -> String {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| normalize_ext(e))
        .unwrap_or_default()
}

fn validate_doc_path(workspace: &Path, raw: &str) -> Result<PathBuf, String> {
    if raw.trim().is_empty() {
        return Err("missing required string parameter 'path'".to_string());
    }
    let ws_norm = std::fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let candidate = if Path::new(raw).is_absolute() {
        PathBuf::from(raw)
    } else {
        workspace.join(raw)
    };
    let canon = std::fs::canonicalize(&candidate)
        .map_err(|e| format!("file not found: {raw} ({e})"))?;
    if !canon.starts_with(&ws_norm) {
        return Err(format!("path is outside workspace: {raw}"));
    }
    let meta = std::fs::metadata(&canon).map_err(|e| format!("cannot stat {raw}: {e}"))?;
    if !meta.is_file() {
        return Err(format!("not a regular file: {raw}"));
    }
    if meta.len() > MAX_DOCUMENT_BYTES {
        return Err(format!(
            "file too large ({} bytes; max {MAX_DOCUMENT_BYTES})",
            meta.len()
        ));
    }
    Ok(canon)
}

fn read_document(path: &Path) -> Result<String, String> {
    let bytes = std::fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    String::from_utf8(bytes).map_err(|_| format!("file is not valid UTF-8: {}", path.display()))
}

struct LspClient {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<Value>,
    next_id: i64,
    diagnostics: HashMap<String, Vec<Value>>,
    diagnostics_seen: HashMap<String, bool>,
    stderr_tail: Arc<Mutex<String>>,
    pid: i32,
    server_id: String,
}

impl LspClient {
    fn spawn(server: &ResolvedServer, workspace: &Path) -> Result<Self, String> {
        let mut cmd = Command::new(&server.config.command);
        cmd.args(&server.config.args)
            .current_dir(workspace)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd.env_clear();
        for (k, v) in crate::tools::shell::build_scrubbed_env() {
            cmd.env(k, v);
        }
        for (k, v) in &server.config.env {
            cmd.env(k, v);
        }
        #[cfg(unix)]
        {
            use std::os::unix::process::CommandExt;
            cmd.process_group(0);
        }
        let mut child = cmd.spawn().map_err(|e| {
            format!(
                "failed to spawn server '{}' ({}): {e}",
                server.id, server.config.command
            )
        })?;
        let pid = child.id() as i32;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| format!("server '{}' stdin unavailable", server.id))?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| format!("server '{}' stdout unavailable", server.id))?;
        let stderr = child.stderr.take();
        let stderr_tail = Arc::new(Mutex::new(String::new()));
        let tail_clone = Arc::clone(&stderr_tail);
        if let Some(err) = stderr {
            thread::spawn(move || {
                let mut reader = BufReader::new(err);
                let mut line = String::new();
                while reader.read_line(&mut line).unwrap_or(0) > 0 {
                    if let Ok(mut guard) = tail_clone.lock() {
                        if guard.len() < 16_384 {
                            guard.push_str(&line);
                        }
                    }
                    line.clear();
                }
            });
        }
        let (tx, rx) = mpsc::channel::<Value>();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            loop {
                match read_message(&mut reader) {
                    Ok(Some(msg)) => {
                        if tx.send(msg).is_err() {
                            break;
                        }
                    }
                    Ok(None) | Err(_) => break,
                }
            }
        });
        Ok(Self {
            child,
            stdin,
            rx,
            next_id: 1,
            diagnostics: HashMap::new(),
            diagnostics_seen: HashMap::new(),
            stderr_tail,
            pid,
            server_id: server.id.clone(),
        })
    }

    fn stderr_snippet(&self) -> String {
        self.stderr_tail
            .lock()
            .map(|s| {
                s.lines()
                    .rev()
                    .take(3)
                    .collect::<Vec<_>>()
                    .into_iter()
                    .rev()
                    .collect::<Vec<_>>()
                    .join(" | ")
            })
            .unwrap_or_default()
    }

    fn send(&mut self, msg: &Value) -> Result<(), String> {
        write_message(&mut self.stdin, msg)
    }

    fn respond_to_server_request(&mut self, msg: &Value) -> Result<(), String> {
        let method = msg["method"].as_str().unwrap_or("");
        let result = match method {
            "workspace/configuration" => {
                let n = msg["params"]["items"]
                    .as_array()
                    .map(|a| a.len())
                    .unwrap_or(0);
                Value::Array(vec![Value::Null; n])
            }
            "workspace/applyEdit" => json!({"applied": false}),
            _ => Value::Null,
        };
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": msg["id"],
            "result": result,
        }))
    }

    fn handle_notification(&mut self, msg: &Value) {
        if msg.get("method").and_then(Value::as_str) == Some("textDocument/publishDiagnostics") {
            let uri = msg["params"]["uri"].as_str().unwrap_or("").to_string();
            let items = msg["params"]["diagnostics"]
                .as_array()
                .cloned()
                .unwrap_or_default();
            self.diagnostics.insert(uri.clone(), items);
            self.diagnostics_seen.insert(uri, true);
        }
    }

    fn request(&mut self, method: &str, params: Value, timeout: Duration) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id += 1;
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params,
        }))?;
        let deadline = Instant::now() + timeout;
        loop {
            let now = Instant::now();
            if now >= deadline {
                return Err(self.with_context(format!(
                    "timed out after {} ms waiting for {method}",
                    timeout.as_millis()
                )));
            }
            let remaining = deadline.saturating_duration_since(now);
            match self.rx.recv_timeout(remaining) {
                Ok(msg) => {
                    if msg.get("id").is_some() && msg.get("method").is_some() {
                        self.respond_to_server_request(&msg)?;
                        continue;
                    }
                    if msg.get("id").and_then(Value::as_i64) == Some(id) {
                        if let Some(err) = msg.get("error") {
                            let code = err["code"].as_i64().unwrap_or(0);
                            let message = err["message"].as_str().unwrap_or("unknown error");
                            return Err(format!("{method} failed ({code}): {message}"));
                        }
                        return Ok(msg.get("result").cloned().unwrap_or(Value::Null));
                    }
                    if msg.get("method").is_some() {
                        self.handle_notification(&msg);
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    return Err(self.with_context(format!(
                        "timed out after {} ms waiting for {method}",
                        timeout.as_millis()
                    )));
                }
                Err(RecvTimeoutError::Disconnected) => {
                    return Err(self.with_context(format!(
                        "server exited while waiting for {method}"
                    )));
                }
            }
        }
    }

    fn notify(&mut self, method: &str, params: Value) -> Result<(), String> {
        self.send(&json!({
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }))
    }

    fn pump_until(
        &mut self,
        uri: &str,
        wait: Duration,
        first_only: bool,
    ) -> (Vec<Value>, bool) {
        let started = Instant::now();
        let deadline = started + wait;
        let mut saw_any = false;
        let mut last_new = Instant::now();
        loop {
            let now = Instant::now();
            if now >= deadline {
                break;
            }
            let mut slice = deadline.saturating_duration_since(now);
            if first_only && saw_any {
                // Quiet window for follow-up publishDiagnostics updates.
                let quiet = Duration::from_millis(120).saturating_sub(last_new.elapsed());
                if quiet.is_zero() {
                    break;
                }
                slice = slice.min(quiet);
            }
            match self.rx.recv_timeout(slice) {
                Ok(msg) => {
                    if msg.get("id").is_some() && msg.get("method").is_some() {
                        let _ = self.respond_to_server_request(&msg);
                        continue;
                    }
                    if msg.get("method").is_some() {
                        let is_diag = msg.get("method").and_then(Value::as_str)
                            == Some("textDocument/publishDiagnostics")
                            && msg["params"]["uri"].as_str() == Some(uri);
                        self.handle_notification(&msg);
                        if is_diag {
                            saw_any = true;
                            last_new = Instant::now();
                            if !first_only {
                                // Continue until deadline to allow delayed publishes.
                            }
                        }
                    }
                }
                Err(RecvTimeoutError::Timeout) => {
                    if first_only && saw_any {
                        break;
                    }
                }
                Err(RecvTimeoutError::Disconnected) => break,
            }
        }
        (
            self.diagnostics.get(uri).cloned().unwrap_or_default(),
            saw_any || self.diagnostics_seen.get(uri).copied().unwrap_or(false),
        )
    }

    fn with_context(&self, msg: String) -> String {
        let snippet = self.stderr_snippet();
        if snippet.is_empty() {
            format!("server '{}': {msg}", self.server_id)
        } else {
            format!("server '{}': {msg} (stderr: {snippet})", self.server_id)
        }
    }

    fn shutdown(&mut self) {
        let _ = self.request("shutdown", Value::Null, Duration::from_millis(500));
        let _ = self.notify("exit", Value::Null);
        let deadline = Instant::now() + Duration::from_millis(500);
        loop {
            match self.child.try_wait() {
                Ok(Some(_)) => return,
                _ if Instant::now() >= deadline => break,
                _ => thread::sleep(Duration::from_millis(20)),
            }
        }
        #[cfg(unix)]
        unsafe {
            libc::kill(-self.pid, libc::SIGTERM);
        }
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for LspClient {
    fn drop(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
        #[cfg(unix)]
        unsafe {
            libc::kill(-self.pid, libc::SIGKILL);
        }
    }
}

fn read_message(reader: &mut impl BufRead) -> std::io::Result<Option<Value>> {
    let mut content_length: Option<usize> = None;
    loop {
        let mut line = String::new();
        let n = reader.read_line(&mut line)?;
        if n == 0 {
            return Ok(None);
        }
        let trimmed = line.trim_end_matches(['\r', '\n']);
        if trimmed.is_empty() {
            break;
        }
        if let Some((key, value)) = trimmed.split_once(':') {
            if key.trim().eq_ignore_ascii_case("Content-Length") {
                content_length = value.trim().parse::<usize>().ok();
            }
        }
    }
    let len = content_length.ok_or_else(|| {
        std::io::Error::new(std::io::ErrorKind::InvalidData, "missing Content-Length")
    })?;
    if len > MAX_MESSAGE_BYTES {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "LSP message exceeds maximum size",
        ));
    }
    let mut buf = vec![0u8; len];
    reader.read_exact(&mut buf)?;
    let value = serde_json::from_slice(&buf)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    Ok(Some(value))
}

fn write_message(stdin: &mut ChildStdin, msg: &Value) -> Result<(), String> {
    let body = serde_json::to_vec(msg).map_err(|e| format!("serialize LSP message: {e}"))?;
    write!(stdin, "Content-Length: {}\r\n\r\n", body.len())
        .map_err(|e| format!("write LSP header: {e}"))?;
    stdin
        .write_all(&body)
        .map_err(|e| format!("write LSP body: {e}"))?;
    stdin.flush().map_err(|e| format!("flush LSP stdin: {e}"))?;
    Ok(())
}

fn parse_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace(['-', '_'], "").as_str() {
        "diagnostics" | "diagnostic" => Ok("diagnostics"),
        "definition" | "gotodefinition" => Ok("definition"),
        "references" | "findreferences" => Ok("references"),
        "implementation" | "gotoimplementation" => Ok("implementation"),
        "hover" => Ok("hover"),
        other => Err(format!(
            "unknown lsp action '{other}' (expected diagnostics|definition|references|implementation|hover)"
        )),
    }
}

fn line_preview(path: &Path, line0: u32) -> String {
    let Ok(text) = std::fs::read_to_string(path) else {
        return String::new();
    };
    let Some(line) = text.lines().nth(line0 as usize) else {
        return String::new();
    };
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    let mut out: String = trimmed.chars().take(120).collect();
    if trimmed.chars().count() > 120 {
        out.push('…');
    }
    out
}

fn format_location(workspace: &Path, uri: &str, range: &Value) -> Option<String> {
    let path = uri_to_path(uri)?;
    let start = &range["start"];
    let line0 = start["line"].as_u64()? as u32;
    let char0 = start["character"].as_u64().unwrap_or(0) as u32;
    let line = line0.saturating_add(1);
    let col = char0.saturating_add(1);
    let display = if path.starts_with(workspace) {
        display_rel_path(workspace, &path)
    } else {
        path.display().to_string()
    };
    let preview = line_preview(&path, line0);
    if preview.is_empty() {
        Some(format!("{display}:{line}:{col}"))
    } else {
        Some(format!("{display}:{line}:{col} — {preview}"))
    }
}

fn collect_locations(workspace: &Path, result: &Value) -> Vec<String> {
    let mut items: Vec<Value> = Vec::new();
    match result {
        Value::Array(arr) => {
            for item in arr {
                items.push(item.clone());
            }
        }
        Value::Object(_) => items.push(result.clone()),
        _ => {}
    }
    let mut out: Vec<String> = Vec::new();
    for item in items {
        let (uri, range) = if let Some(uri) = item.get("uri").and_then(Value::as_str) {
            let range = item.get("range").cloned().unwrap_or(Value::Null);
            (uri.to_string(), range)
        } else if let Some(uri) = item.get("targetUri").and_then(Value::as_str) {
            let range = item
                .get("targetSelectionRange")
                .or_else(|| item.get("targetRange"))
                .cloned()
                .unwrap_or(Value::Null);
            (uri.to_string(), range)
        } else {
            continue;
        };
        if let Some(line) = format_location(workspace, &uri, &range) {
            if !out.contains(&line) {
                out.push(line);
            }
        }
        if out.len() >= MAX_LOCATIONS {
            break;
        }
    }
    out
}

fn format_hover(result: &Value) -> Option<String> {
    let mut parts: Vec<String> = Vec::new();
    let contents = result.get("contents");
    fn push_marked(parts: &mut Vec<String>, v: &Value) {
        match v {
            Value::String(s) => {
                if !s.trim().is_empty() {
                    parts.push(s.trim().to_string());
                }
            }
            Value::Object(map) => {
                if let Some(value) = map.get("value").and_then(Value::as_str) {
                    if let Some(lang) = map.get("language").and_then(Value::as_str) {
                        parts.push(format!("```{lang}\n{}\n```", value.trim()));
                    } else if !value.trim().is_empty() {
                        parts.push(value.trim().to_string());
                    }
                }
            }
            Value::Array(items) => {
                for item in items {
                    push_marked(parts, item);
                }
            }
            _ => {}
        }
    }
    if let Some(c) = contents {
        push_marked(&mut parts, c);
    }
    if parts.is_empty() {
        None
    } else {
        Some(parts.join("\n\n"))
    }
}

fn severity_label(severity: u64) -> &'static str {
    match severity {
        1 => "error",
        2 => "warning",
        3 => "info",
        4 => "hint",
        _ => "diagnostic",
    }
}

fn format_diagnostics(workspace: &Path, path: &Path, items: &[Value]) -> String {
    let rel = display_rel_path(workspace, path);
    if items.is_empty() {
        return format!("No diagnostics for {rel}.");
    }
    let mut counts = [0usize; 4];
    let mut lines: Vec<String> = Vec::new();
    for item in items.iter().take(MAX_DIAGNOSTICS) {
        let start = &item["range"]["start"];
        let line = start["line"].as_u64().unwrap_or(0) + 1;
        let col = start["character"].as_u64().unwrap_or(0) + 1;
        let raw_sev = item["severity"].as_u64().unwrap_or(1);
        if (1..=4).contains(&raw_sev) {
            counts[(raw_sev - 1) as usize] += 1;
        }
        let label = severity_label(raw_sev);
        let source = item["source"].as_str().unwrap_or("");
        let code = match item.get("code") {
            Some(Value::String(s)) => s.clone(),
            Some(Value::Number(n)) => n.to_string(),
            _ => String::new(),
        };
        let tag = match (source.is_empty(), code.is_empty()) {
            (true, true) => String::new(),
            (false, true) => format!(" [{source}]"),
            (true, false) => format!(" [{code}]"),
            (false, false) => format!(" [{source} {code}]"),
        };
        let message = item["message"].as_str().unwrap_or("").trim();
        let first_line = format!("{rel}:{line}:{col}: {label}{tag}: {message}");
        lines.push(first_line);
    }
    let omitted = items.len().saturating_sub(MAX_DIAGNOSTICS);
    let header = format!(
        "{} diagnostic(s) for {rel}: {} error, {} warning, {} info, {} hint{}",
        items.len(),
        counts[0],
        counts[1],
        counts[2],
        counts[3],
        if omitted > 0 {
            format!(" ({omitted} omitted)")
        } else {
            String::new()
        }
    );
    format!("{header}\n{}", lines.join("\n"))
}

fn run_lsp(args: &Value, ctx: &ToolContext, config: &LspConfig) -> Result<String, String> {
    let action_raw = args
        .get("action")
        .or_else(|| args.get("operation"))
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string parameter 'action'".to_string())?;
    let action = parse_action(action_raw)?;
    let path_raw = args
        .get("path")
        .or_else(|| args.get("file_path"))
        .and_then(Value::as_str)
        .ok_or_else(|| "missing required string parameter 'path'".to_string())?;
    let path = validate_doc_path(&ctx.workspace, path_raw)?;
    let ext = which_extension(&path);
    let server = resolve_server(config, &ext)?;
    let text = read_document(&path)?;
    let workspace = std::fs::canonicalize(&ctx.workspace).unwrap_or_else(|_| ctx.workspace.clone());
    let uri = path_to_uri(&path);

    let timeout_ms = args
        .get("timeout_ms")
        .and_then(Value::as_u64)
        .unwrap_or(config.timeout_ms)
        .clamp(100, MAX_TIMEOUT_MS);
    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let rem = |deadline: Instant| -> Result<Duration, String> {
        let now = Instant::now();
        if now >= deadline {
            Err(format!("timed out after {timeout_ms} ms"))
        } else {
            Ok(deadline - now)
        }
    };

    let mut client = LspClient::spawn(&server, &workspace)?;
    let outcome = (|| -> Result<String, String> {
        let mut init_params = json!({
            "processId": Value::Null,
            "clientInfo": {"name": "apsis-shell", "version": env!("CARGO_PKG_VERSION")},
            "rootUri": path_to_uri(&workspace),
            "workspaceFolders": [{"uri": path_to_uri(&workspace), "name": workspace.file_name().and_then(|n| n.to_str()).unwrap_or("workspace")}],
            "capabilities": {
                "textDocument": {
                    "synchronization": {"dynamicRegistration": false, "didSave": true},
                    "publishDiagnostics": {"relatedInformation": true},
                    "hover": {"contentFormat": ["markdown", "plaintext"]},
                    "definition": {"linkSupport": true},
                    "references": {},
                    "implementation": {"linkSupport": true},
                    "diagnostic": {"dynamicRegistration": false, "relatedDocumentSupport": false}
                },
                "workspace": {"workspaceFolders": true, "configuration": true}
            }
        });
        if let Some(opts) = &server.config.initialization_options {
            init_params["initializationOptions"] = opts.clone();
        }
        let init = client.request("initialize", init_params, rem(deadline)?)?;
        if let Some(encoding) = init["capabilities"]["positionEncoding"].as_str() {
            if !encoding.eq_ignore_ascii_case("utf-16") {
                return Err(format!("unsupported positionEncoding '{encoding}' (only utf-16)"));
            }
        }
        let can_pull_diag = init["capabilities"].get("diagnosticProvider").is_some();
        client.notify("initialized", json!({}))?;
        client.notify(
            "textDocument/didOpen",
            json!({
                "textDocument": {
                    "uri": uri,
                    "languageId": server.language_id,
                    "version": 1,
                    "text": text,
                }
            }),
        )?;

        let rel = display_rel_path(&workspace, &path);
        let result = match action {
            "diagnostics" => {
                if can_pull_diag {
                    match client.request(
                        "textDocument/diagnostic",
                        json!({"textDocument": {"uri": uri}}),
                        rem(deadline)?,
                    ) {
                        Ok(res) => {
                            let items = res["items"].as_array().cloned().unwrap_or_default();
                            Ok(format_diagnostics(&workspace, &path, &items))
                        }
                        Err(_) => {
                            let wait = Duration::from_millis(config.diagnostics_wait_ms)
                                .min(rem(deadline)?);
                            let (items, _) = client.pump_until(&uri, wait, true);
                            Ok(format_diagnostics(&workspace, &path, &items))
                        }
                    }
                } else {
                    let wait = Duration::from_millis(config.diagnostics_wait_ms)
                        .min(rem(deadline)?);
                    let (items, seen) = client.pump_until(&uri, wait, true);
                    if !seen && items.is_empty() {
                        Ok(format!(
                            "No diagnostics for {rel} within {} ms (server sent no publishDiagnostics).",
                            config.diagnostics_wait_ms
                        ))
                    } else {
                        Ok(format_diagnostics(&workspace, &path, &items))
                    }
                }
            }
            "definition" | "references" | "implementation" | "hover" => {
                let line_raw = args
                    .get("line")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing integer parameter 'line' (1-based)".to_string())?;
                let char_raw = args
                    .get("character")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| "missing integer parameter 'character' (1-based)".to_string())?;
                if line_raw == 0 || char_raw == 0 {
                    return Err("line and character are 1-based and must be >= 1".to_string());
                }
                let position = json!({
                    "line": line_raw - 1,
                    "character": char_raw - 1,
                });
                match action {
                    "definition" | "implementation" => {
                        let method = if action == "definition" {
                            "textDocument/definition"
                        } else {
                            "textDocument/implementation"
                        };
                        let res = client.request(
                            method,
                            json!({"textDocument": {"uri": uri}, "position": position}),
                            rem(deadline)?,
                        )?;
                        let locs = collect_locations(&workspace, &res);
                        if locs.is_empty() {
                            Ok(format!("No {action} found for {rel}:{}:{}.", line_raw, char_raw))
                        } else {
                            let header = format!(
                                "{} {action} location(s) for {rel}:{}:{}:",
                                locs.len(),
                                line_raw,
                                char_raw
                            );
                            Ok(format!("{header}\n{}", locs.join("\n")))
                        }
                    }
                    "references" => {
                        let res = client.request(
                            "textDocument/references",
                            json!({
                                "textDocument": {"uri": uri},
                                "position": position,
                                "context": {"includeDeclaration": true}
                            }),
                            rem(deadline)?,
                        )?;
                        let locs = collect_locations(&workspace, &res);
                        if locs.is_empty() {
                            Ok(format!("No references found for {rel}:{}:{}.", line_raw, char_raw))
                        } else {
                            let header = format!(
                                "{} reference(s) for {rel}:{}:{}:",
                                locs.len(),
                                line_raw,
                                char_raw
                            );
                            Ok(format!("{header}\n{}", locs.join("\n")))
                        }
                    }
                    "hover" => {
                        let res = client.request(
                            "textDocument/hover",
                            json!({"textDocument": {"uri": uri}, "position": position}),
                            rem(deadline)?,
                        )?;
                        match format_hover(&res) {
                            Some(text) => {
                                let mut truncated = text;
                                if truncated.len() > MAX_HOVER_BYTES {
                                    let cut = crate::spill::floor_char_boundary(&truncated, MAX_HOVER_BYTES);
                                    truncated.truncate(cut);
                                    truncated.push_str("… [hover truncated]");
                                }
                                Ok(format!("Hover at {rel}:{line_raw}:{char_raw}:\n{truncated}"))
                            }
                            None => Ok(format!("No hover information at {rel}:{line_raw}:{char_raw}.")),
                        }
                    }
                    _ => unreachable!(),
                }
            }
            _ => unreachable!(),
        };
        let _ = client.notify("textDocument/didClose", json!({"textDocument": {"uri": uri}}));
        result
    })();
    client.shutdown();
    outcome
}

/// Executes the `lsp` tool for the given arguments.
pub fn execute(args: &Value, ctx: &ToolContext, config: &LspConfig) -> ToolOutput {
    match run_lsp(args, ctx, config) {
        Ok(out) => ToolOutput::ok(out),
        Err(err) => ToolOutput::err(format!("lsp: {err}")),
    }
}

/// Returns a compact human-readable description of configured/auto-detected servers.
pub fn servers_summary(config: &LspConfig) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    let mut covered_exts: BTreeMap<String, String> = BTreeMap::new();
    for (id, server) in &config.servers {
        let exts: Vec<String> = server.extensions.iter().map(|e| normalize_ext(e)).collect();
        for ext in &exts {
            covered_exts.insert(ext.clone(), id.clone());
        }
        out.push(format!(
            "{id}: {} {} [{}] ({})",
            server.command,
            server.args.join(" "),
            exts.join(", "),
            if command_on_path(&server.command) {
                "found"
            } else {
                "missing"
            }
        ));
    }
    for builtin in BUILTIN_SERVERS {
        let available_exts: Vec<&str> = builtin
            .extensions
            .iter()
            .copied()
            .filter(|e| !covered_exts.contains_key(*e))
            .collect();
        if available_exts.is_empty() {
            continue;
        }
        out.push(format!(
            "{}(auto): {} [{}] ({})",
            builtin.id,
            builtin.command,
            available_exts.join(", "),
            if command_on_path(builtin.command) {
                "found"
            } else {
                "missing"
            }
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ctx(label: &str) -> (ToolContext, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "apsis-lsp-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let ctx = ToolContext {
            workspace: dir.clone(),
            session_dir: dir.join("session"),
            seq: 1,
            read_default_lines: 300,
            read_max_bytes: 24_576,
            spill_max_bytes: 200_000,
            bash_timeout_ms: 5_000,
            cancel: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        };
        (ctx, dir)
    }

    #[test]
    fn parses_actions_ranges_and_uris() {
        assert_eq!(parse_action("diagnostics").unwrap(), "diagnostics");
        assert_eq!(parse_action("goToDefinition").unwrap(), "definition");
        assert_eq!(parse_action("findReferences").unwrap(), "references");
        assert_eq!(parse_action("goToImplementation").unwrap(), "implementation");
        assert!(parse_action("rename").is_err());

        let uri = path_to_uri(Path::new("/tmp/a b/café.rs"));
        assert!(uri.starts_with("file:///tmp/a%20b/caf%C3%A9.rs"));
        let decoded = uri_to_path(&uri).unwrap();
        assert_eq!(decoded, PathBuf::from("/tmp/a b/café.rs"));

        assert_eq!(
            format_hover(&json!({"contents": {"kind": "markdown", "value": "fn main()"}})),
            Some("fn main()".to_string())
        );
        assert_eq!(
            format_hover(&json!({"contents": [{"language": "rust", "value": "fn a()"}, "doc"]})),
            Some("```rust\nfn a()\n```\n\ndoc".to_string())
        );
    }

    #[test]
    fn disabled_or_unknown_extension_returns_errors() {
        let (ctx, dir) = temp_ctx("err");
        let file = dir.join("a.rs");
        std::fs::write(&file, "fn main() {}\n").unwrap();

        let mut cfg = LspConfig::default();
        cfg.enabled = false;
        let out = execute(&json!({"action": "diagnostics", "path": "a.rs"}), &ctx, &cfg);
        assert!(out.is_error);
        assert!(out.content.contains("disabled"), "{}", out.content);

        let cfg = LspConfig::default();
        let out = execute(&json!({"action": "diagnostics", "path": "../escape.rs"}), &ctx, &cfg);
        assert!(out.is_error);
        assert!(out.content.contains("lsp:"), "{}", out.content);
        let _ = std::fs::remove_dir_all(&dir);
    }

    const MOCK_LSP_PY: &str = r#"
import json, sys

def read_msg():
    headers = {}
    while True:
        line = sys.stdin.buffer.readline()
        if not line:
            return None
        if line in (b"\r\n", b"\n"):
            break
        k, v = line.decode().split(":", 1)
        headers[k.strip().lower()] = v.strip()
    n = int(headers.get("content-length", "0"))
    data = sys.stdin.buffer.read(n)
    return json.loads(data.decode())

def send(msg):
    body = json.dumps(msg).encode()
    sys.stdout.buffer.write(b"Content-Length: %d\r\n\r\n" % len(body))
    sys.stdout.buffer.write(body)
    sys.stdout.buffer.flush()

docs = {}
while True:
    msg = read_msg()
    if msg is None:
        break
    method = msg.get("method")
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {
            "capabilities": {
                "textDocumentSync": 1,
                "hoverProvider": True,
                "definitionProvider": True,
                "referencesProvider": True,
                "implementationProvider": True
            }
        }})
    elif method == "initialized":
        pass
    elif method == "textDocument/didOpen":
        td = msg["params"]["textDocument"]
        uri = td["uri"]
        docs[uri] = td["text"]
        line = 0
        for i, l in enumerate(td["text"].splitlines()):
            if "Broken" in l:
                line = i
        send({"jsonrpc": "2.0", "method": "textDocument/publishDiagnostics", "params": {
            "uri": uri,
            "diagnostics": [
                {"range": {"start": {"line": line, "character": 0}, "end": {"line": line, "character": 6}},
                 "severity": 1, "code": "E001", "source": "mock-lsp", "message": "found Broken symbol"},
                {"range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 4}},
                 "severity": 2, "source": "mock-lsp", "message": "style nit"}
            ]
        }})
    elif method == "textDocument/definition":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {
            "uri": msg["params"]["textDocument"]["uri"],
            "range": {"start": {"line": 2, "character": 4}, "end": {"line": 2, "character": 8}}
        }})
    elif method == "textDocument/references":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": [
            {"uri": msg["params"]["textDocument"]["uri"],
             "range": {"start": {"line": 0, "character": 3}, "end": {"line": 0, "character": 6}}},
            {"uri": msg["params"]["textDocument"]["uri"],
             "range": {"start": {"line": 2, "character": 9}, "end": {"line": 2, "character": 12}}}
        ]})
    elif method == "textDocument/implementation":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": [
            {"targetUri": msg["params"]["textDocument"]["uri"],
             "targetRange": {"start": {"line": 2, "character": 0}, "end": {"line": 2, "character": 20}},
             "targetSelectionRange": {"start": {"line": 2, "character": 4}, "end": {"line": 2, "character": 8}}}
        ]})
    elif method == "textDocument/hover":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": {
            "contents": {"kind": "markdown", "value": "**fn target()** -> i32"}
        }})
    elif method == "shutdown":
        send({"jsonrpc": "2.0", "id": msg["id"], "result": None})
    elif method == "exit":
        break
    elif msg.get("id") is not None:
        send({"jsonrpc": "2.0", "id": msg["id"], "error": {"code": -32601, "message": "not found"}})
"#;

    #[test]
    fn lsp_mock_server_diagnostics_and_navigation() {
        if !command_on_path("python3") {
            return;
        }
        let (ctx, dir) = temp_ctx("mock");
        let script = dir.join("mock_lsp.py");
        std::fs::write(&script, MOCK_LSP_PY).unwrap();
        let src = dir.join("sample.rs");
        std::fs::write(&src, "fn ok() {}\n// note\nfn target() {}\nBroken();\n").unwrap();

        let mut cfg = LspConfig::default();
        let mut srv = LspServerConfig::default();
        srv.command = "python3".to_string();
        srv.args = vec![script.display().to_string()];
        srv.extensions = vec![".rs".to_string()];
        srv.language_id = Some("rust".to_string());
        cfg.servers.insert("mock".to_string(), srv);

        let diag = execute(&json!({"action": "diagnostics", "path": "sample.rs"}), &ctx, &cfg);
        assert!(!diag.is_error, "{}", diag.content);
        assert!(diag.content.contains("2 diagnostic(s) for sample.rs"), "{}", diag.content);
        assert!(diag.content.contains("sample.rs:4:1: error [mock-lsp E001]: found Broken symbol"), "{}", diag.content);
        assert!(diag.content.contains("sample.rs:1:4: warning [mock-lsp]: style nit"), "{}", diag.content);

        let def = execute(
            &json!({"action": "definition", "path": "sample.rs", "line": 1, "character": 4}),
            &ctx,
            &cfg,
        );
        assert!(!def.is_error, "{}", def.content);
        assert!(def.content.contains("sample.rs:3:5"), "{}", def.content);
        assert!(def.content.contains("fn target()"), "{}", def.content);

        let refs = execute(
            &json!({"action": "references", "path": "sample.rs", "line": 1, "character": 4}),
            &ctx,
            &cfg,
        );
        assert!(!refs.is_error, "{}", refs.content);
        assert!(refs.content.contains("2 reference(s)"), "{}", refs.content);
        assert!(refs.content.contains("sample.rs:1:4"), "{}", refs.content);
        assert!(refs.content.contains("sample.rs:3:10"), "{}", refs.content);

        let imp_res = execute(
            &json!({"action": "implementation", "path": "sample.rs", "line": 1, "character": 4}),
            &ctx,
            &cfg,
        );
        assert!(!imp_res.is_error, "{}", imp_res.content);
        assert!(imp_res.content.contains("sample.rs:3:5"), "{}", imp_res.content);

        let hover = execute(
            &json!({"action": "hover", "path": "sample.rs", "line": 1, "character": 4}),
            &ctx,
            &cfg,
        );
        assert!(!hover.is_error, "{}", hover.content);
        assert!(hover.content.contains("Hover at sample.rs:1:4"), "{}", hover.content);
        assert!(hover.content.contains("**fn target()** -> i32"), "{}", hover.content);

        let bad_pos = execute(
            &json!({"action": "hover", "path": "sample.rs", "line": 0, "character": 1}),
            &ctx,
            &cfg,
        );
        assert!(bad_pos.is_error);
        assert!(bad_pos.content.contains("1-based"), "{}", bad_pos.content);

        let _ = std::fs::remove_dir_all(&dir);
    }
}

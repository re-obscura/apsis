//! `tf acp` — Agent Client Protocol v1 bridge over NDJSON stdin/stdout.
//!
//! Implements the editor-facing subset used by ACP clients:
//! `initialize`, `session/new`, `session/prompt`, `session/cancel`, `session/set_mode`,
//! streaming `session/update` notifications (agent messages, reasoning, tool calls, plan),
//! and `session/request_permission` round-trips for approvals and `question` prompts.

use serde_json::{json, Value};
use std::collections::HashMap;
use std::fs;
use std::io::{self, BufRead, Write};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use apsis_shell_core::tools::image::view_image;
use apsis_shell_core::{
    AgentEvent, AgentSession, Config, SessionStore, TodoStatus, ToolContext, ToolOutput,
};

const ACP_PROTOCOL_VERSION: u64 = 1;
const CLIENT_REQUEST_TIMEOUT: Duration = Duration::from_secs(1800);
const TOOL_OUTPUT_PREVIEW_CHARS: usize = 24_000;
static ATTACHMENT_COUNTER: AtomicU64 = AtomicU64::new(0);

struct Shared {
    writer: Mutex<Box<dyn Write + Send>>,
    /// Outgoing server->client requests awaiting a response: request id -> (session id, sender).
    pending: Mutex<HashMap<String, (String, mpsc::Sender<Value>)>>,
    next_id: AtomicU64,
}

impl Shared {
    fn new(writer: Box<dyn Write + Send>) -> Arc<Self> {
        Arc::new(Self {
            writer: Mutex::new(writer),
            pending: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(0),
        })
    }

    fn send(&self, msg: &Value) {
        let Ok(line) = serde_json::to_string(msg) else {
            return;
        };
        let mut w = self.writer.lock().expect("lock acp writer");
        if w.write_all(line.as_bytes()).is_err() || w.write_all(b"\n").is_err() {
            return;
        }
        let _ = w.flush();
    }

    fn respond(&self, id: &Value, result: Value) {
        self.send(&json!({"jsonrpc": "2.0", "id": id, "result": result}));
    }

    fn respond_error(&self, id: &Value, code: i64, message: impl Into<String>) {
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "error": { "code": code, "message": message.into() }
        }));
    }

    fn notify(&self, method: &str, params: Value) {
        self.send(&json!({"jsonrpc": "2.0", "method": method, "params": params}));
    }

    /// Sends a server->client JSON-RPC request and waits (on the calling thread) for its result.
    fn call_client(&self, session_id: &str, method: &str, params: Value) -> Option<Value> {
        let n = self.next_id.fetch_add(1, Ordering::SeqCst) + 1;
        let id = format!("apsis-{n}");
        let (tx, rx) = mpsc::channel();
        self.pending
            .lock()
            .expect("lock acp pending")
            .insert(id.clone(), (session_id.to_string(), tx));
        self.send(&json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
            "params": params
        }));
        let outcome = rx.recv_timeout(CLIENT_REQUEST_TIMEOUT).ok();
        self.pending.lock().expect("lock acp pending").remove(&id);
        outcome
    }

    fn resolve_client_response(&self, id: &str, result: Value) {
        if let Some((_sid, tx)) = self.pending.lock().expect("lock acp pending").remove(id) {
            let _ = tx.send(result);
        }
    }

    fn cancel_pending_for_session(&self, session_id: &str) {
        let mut pending = self.pending.lock().expect("lock acp pending");
        let ids: Vec<String> = pending
            .iter()
            .filter(|(_, (sid, _))| sid == session_id)
            .map(|(id, _)| id.clone())
            .collect();
        for id in ids {
            if let Some((_, tx)) = pending.remove(&id) {
                let _ = tx.send(json!({"cancelled": true}));
            }
        }
    }
}

#[derive(Clone)]
struct AcpSession {
    agent: Arc<Mutex<AgentSession>>,
    cancel: Arc<AtomicBool>,
    approvals: Arc<Mutex<HashMap<String, mpsc::Sender<bool>>>>,
    busy: Arc<AtomicBool>,
}

struct AcpServer {
    base_config: Config,
    workspace: PathBuf,
    shared: Arc<Shared>,
    sessions: HashMap<String, AcpSession>,
}

use std::path::PathBuf;

/// Runs the ACP stdio server until stdin closes.
pub fn serve(mut config: Config, workspace: PathBuf) -> anyhow::Result<()> {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let shared = Shared::new(Box::new(stdout));
    let mut server = AcpServer {
        base_config: {
            // Session cwd/config is reloaded per session; keep CLI overrides from base config.
            config.clone()
        },
        workspace,
        shared,
        sessions: HashMap::new(),
    };
    let _ = &mut config;
    let reader = stdin.lock();
    for line in reader.lines() {
        let Ok(line) = line else { break };
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let msg: Value = match serde_json::from_str(trimmed) {
            Ok(v) => v,
            Err(e) => {
                server
                    .shared
                    .respond_error(&Value::Null, -32700, format!("parse error: {e}"));
                continue;
            }
        };
        server.handle_message(msg);
    }
    // Close running sessions on EOF.
    let sessions: Vec<AcpSession> = server.sessions.values().cloned().collect();
    for s in sessions {
        s.cancel.store(true, Ordering::Relaxed);
    }
    Ok(())
}

impl AcpServer {
    fn handle_message(&mut self, msg: Value) {
        let Some(obj) = msg.as_object() else {
            self.shared
                .respond_error(&Value::Null, -32600, "invalid request");
            return;
        };
        let method = obj.get("method").and_then(Value::as_str);
        let id = obj.get("id").cloned();
        if let Some(method) = method {
            let params = obj.get("params").cloned().unwrap_or(Value::Null);
            if let Some(id) = id {
                if method == "session/prompt" {
                    if let Err((code, message)) = self.session_prompt(id.clone(), params) {
                        self.shared.respond_error(&id, code, message);
                    }
                } else {
                    match self.handle_request(method, params) {
                        Ok(result) => self.shared.respond(&id, result),
                        Err((code, message)) => self.shared.respond_error(&id, code, message),
                    }
                }
            } else {
                self.handle_notification(method, params);
            }
        } else if let Some(id) = id {
            let key = match &id {
                Value::String(s) => s.clone(),
                Value::Number(n) => n.to_string(),
                other => other.to_string(),
            };
            let result = obj
                .get("result")
                .cloned()
                .or_else(|| obj.get("error").cloned().map(|e| json!({"error": e})))
                .unwrap_or(Value::Null);
            self.shared.resolve_client_response(&key, result);
        } else {
            self.shared
                .respond_error(&Value::Null, -32600, "invalid request");
        }
    }

    fn handle_notification(&mut self, method: &str, params: Value) {
        match method {
            "session/cancel" => {
                if let Some(sid) = params.get("sessionId").and_then(Value::as_str) {
                    self.cancel_session(sid);
                }
            }
            "initialized" | "notifications/initialized" => {}
            other => eprintln!("tf acp: ignoring notification '{other}'"),
        }
    }

    fn cancel_session(&self, session_id: &str) {
        if let Some(session) = self.sessions.get(session_id) {
            session.cancel.store(true, Ordering::Relaxed);
            let approvals: Vec<mpsc::Sender<bool>> = session
                .approvals
                .lock()
                .expect("lock approvals")
                .drain()
                .map(|(_, tx)| tx)
                .collect();
            for tx in approvals {
                let _ = tx.send(false);
            }
        }
        self.shared.cancel_pending_for_session(session_id);
    }

    fn handle_request(
        &mut self,
        method: &str,
        params: Value,
    ) -> Result<Value, (i64, String)> {
        match method {
            "initialize" => Ok(initialize_response()),
            "authenticate" => Ok(json!({})),
            "session/new" => self.session_new(params),
            "session/cancel" => {
                if let Some(sid) = params.get("sessionId").and_then(Value::as_str) {
                    self.cancel_session(sid);
                }
                Ok(json!({}))
            }
            "session/set_mode" => self.session_set_mode(params),
            "session/set_config_option" => Ok(json!({})),
            other => Err((-32601, format!("method not found: {other}"))),
        }
    }

    fn session_new(&mut self, params: Value) -> Result<Value, (i64, String)> {
        let cwd = params
            .get("cwd")
            .and_then(Value::as_str)
            .map(PathBuf::from)
            .unwrap_or_else(|| self.workspace.clone());
        if !cwd.is_dir() {
            return Err((-32602, format!("cwd is not a directory: {}", cwd.display())));
        }
        if let Some(servers) = params.get("mcpServers").and_then(Value::as_array) {
            if !servers.is_empty() {
                eprintln!(
                    "apsis-shell acp: session/new received {} inline MCP server(s); use .mcp.json/.apsis/mcp.json in the workspace for now",
                    servers.len()
                );
            }
        }
        let mut config = Config::load(&cwd).unwrap_or_else(|_| self.base_config.clone());
        // Preserve CLI overrides (e.g. --engine-url) across per-session config reloads.
        config.engine_url = self.base_config.engine_url.clone();
        let store = SessionStore::create(
            &config.sessions_dir,
            &cwd,
            &config.model,
            config.effort,
            None,
        )
        .map_err(|e| (-32603, format!("failed to create session: {e}")))?;
        let mut agent = AgentSession::new(config, cwd, store);
        let rx = agent.subscribe();
        let cancel = agent.cancel_handle();
        let approvals = agent.approval_handle();
        let questions = agent.question_handle();
        let session_id = agent.session().id().to_string();
        spawn_event_pump(
            rx,
            Arc::clone(&self.shared),
            session_id.clone(),
            Arc::clone(&approvals),
            questions,
            Arc::clone(&cancel),
        );
        self.sessions.insert(
            session_id.clone(),
            AcpSession {
                agent: Arc::new(Mutex::new(agent)),
                cancel,
                approvals,
                busy: Arc::new(AtomicBool::new(false)),
            },
        );
        Ok(json!({ "sessionId": session_id }))
    }

    fn prompt_text(&self, params: &Value) -> Result<String, (i64, String)> {
        let blocks = params
            .get("prompt")
            .and_then(Value::as_array)
            .ok_or_else(|| (-32602, "prompt must be an array of content blocks".to_string()))?;
        if blocks.is_empty() {
            return Err((-32602, "prompt must not be empty".to_string()));
        }
        Ok(blocks_to_prompt_text(blocks))
    }

    fn session_prompt(&mut self, id: Value, params: Value) -> Result<(), (i64, String)> {
        let sid = params
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, "missing sessionId".to_string()))?
            .to_string();
        let session = self
            .sessions
            .get(&sid)
            .cloned()
            .ok_or_else(|| (-32602, format!("unknown session: {sid}")))?;
        if session
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            return Err((-32000, format!("session {sid} is already running a prompt")));
        }
        let prompt = match self.prompt_text(&params) {
            Ok(p) => p,
            Err(e) => {
                session.busy.store(false, Ordering::SeqCst);
                return Err(e);
            }
        };
        if prompt.trim().is_empty() {
            session.busy.store(false, Ordering::SeqCst);
            return Err((-32602, "prompt contains no usable content".to_string()));
        }
        let shared = Arc::clone(&self.shared);
        // ACP prompt requests are asynchronous: the JSON-RPC response is emitted when the turn ends.
        thread::spawn(move || {
            let result = {
                let mut guard = session.agent.lock().expect("lock acp agent");
                guard.run_prompt(&prompt)
            };
            session.busy.store(false, Ordering::SeqCst);
            let stop_reason = if session.cancel.load(Ordering::Relaxed) {
                "cancelled"
            } else if result.is_err() {
                "refusal"
            } else {
                "end_turn"
            };
            if let Err(err) = &result {
                eprintln!("tf acp: prompt failed: {err}");
            }
            shared.respond(&id, json!({ "stopReason": stop_reason }));
        });
        Ok(())
    }

    fn session_set_mode(&mut self, params: Value) -> Result<Value, (i64, String)> {
        let sid = params
            .get("sessionId")
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, "missing sessionId".to_string()))?;
        let mode = params
            .get("modeId")
            .and_then(Value::as_str)
            .ok_or_else(|| (-32602, "missing modeId".to_string()))?;
        let session = self
            .sessions
            .get(sid)
            .cloned()
            .ok_or_else(|| (-32602, format!("unknown session: {sid}")))?;
        if session.busy.load(Ordering::SeqCst) {
            return Err((-32000, "session is busy running a prompt".to_string()));
        }
        let cmd = match mode {
            "plan" => "/plan",
            "build" | "default" => "/build",
            "goal" => "/build",
            other => return Err((-32602, format!("unknown mode: {other}"))),
        };
        let mut agent = session.agent.lock().expect("lock acp agent");
        agent
            .run_command(cmd)
            .map_err(|e| (-32603, format!("failed to set mode: {e}")))?;
        Ok(json!({}))
    }
}

fn initialize_response() -> Value {
    json!({
        "protocolVersion": ACP_PROTOCOL_VERSION,
        "agentCapabilities": {
            "loadSession": false,
            "promptCapabilities": {
                "image": true,
                "audio": false,
                "embeddedContext": true
            },
            "mcpCapabilities": {
                "http": true,
                "sse": false
            }
        },
        "agentInfo": {
            "name": "apsis-shell",
            "version": env!("CARGO_PKG_VERSION")
        },
        "authMethods": []
    })
}

fn tool_kind(name: &str) -> &'static str {
    match name {
        "read" | "view_image" | "lsp" | "workflow" => "read",
        "edit" | "write" | "patch" => "edit",
        "bash" | "job" | "run_code" => "execute",
        "search" => "search",
        "web_fetch" | "web_search" => "fetch",
        _ => "other",
    }
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let collected: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        format!("{collected}\n... [truncated]")
    } else {
        collected
    }
}

fn blocks_to_prompt_text(blocks: &[Value]) -> String {
    let mut parts: Vec<String> = Vec::new();
    for block in blocks {
        match block.get("type").and_then(Value::as_str).unwrap_or("") {
            "text" => {
                if let Some(text) = block.get("text").and_then(Value::as_str) {
                    if !text.is_empty() {
                        parts.push(text.to_string());
                    }
                }
            }
            "resource" => {
                if let Some(res) = block.get("resource") {
                    let uri = res.get("uri").and_then(Value::as_str).unwrap_or("");
                    if let Some(text) = res.get("text").and_then(Value::as_str) {
                        parts.push(format!("[resource {uri}]\n{text}"));
                    } else {
                        parts.push(format!("[resource {uri}: binary omitted]"));
                    }
                }
            }
            "resource_link" => {
                let uri = block.get("uri").and_then(Value::as_str).unwrap_or("");
                let name = block.get("name").and_then(Value::as_str).unwrap_or(uri);
                parts.push(format!("[resource link: {name} ({uri})]"));
            }
            "image" => {
                let mime = block
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("application/octet-stream");
                let b64 = block.get("data").and_then(Value::as_str).unwrap_or("");
                parts.push(image_block_to_text(mime, b64));
            }
            "audio" => {
                let mime = block
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or("audio/*");
                let bytes = block
                    .get("data")
                    .and_then(Value::as_str)
                    .map(|s| s.len() * 3 / 4)
                    .unwrap_or(0);
                parts.push(format!(
                    "[audio attachment: {mime}, ~{bytes} bytes — audio input is not supported by the local text engine]"
                ));
            }
            other => parts.push(format!("[{other} block omitted]")),
        }
    }
    parts.join("\n\n")
}

/// Converts an ACP image content block to text using OCR + metadata (`view_image`).
fn image_block_to_text(mime: &str, base64_data: &str) -> String {
    let Some(bytes) = decode_base64(base64_data) else {
        return format!(
            "[image attachment: {mime}, {} base64 chars — invalid base64]",
            base64_data.len()
        );
    };
    let ext = match mime {
        "image/png" => "png",
        "image/jpeg" | "image/jpg" => "jpg",
        "image/webp" => "webp",
        "image/gif" => "gif",
        "image/bmp" => "bmp",
        "image/tiff" => "tiff",
        "image/svg+xml" => "svg",
        _ => "bin",
    };
    let n = ATTACHMENT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let stamp = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_nanos())
        .unwrap_or(0);
    let path = std::env::temp_dir().join(format!(
        "apsis-acp-{}-{}-{n}.{ext}",
        std::process::id(),
        stamp
    ));
    if fs::write(&path, &bytes).is_err() {
        return format!("[image attachment: {mime}, {} bytes — failed to write temp file]", bytes.len());
    }
    let ctx = ToolContext {
        workspace: std::env::temp_dir(),
        session_dir: std::env::temp_dir(),
        seq: n,
        read_default_lines: 300,
        read_max_bytes: 24_576,
        spill_max_bytes: 200_000,
        bash_timeout_ms: 5_000,
        cancel: Arc::new(AtomicBool::new(false)),
    };
    let out: ToolOutput = view_image(&json!({"path": path.to_string_lossy(), "ocr": true}), &ctx);
    let _ = fs::remove_file(&path);
    format!(
        "[image attachment: {mime}, {} bytes — local engine is text-only; metadata/OCR follows]\n{}",
        bytes.len(),
        out.content
    )
}

fn decode_base64(input: &str) -> Option<Vec<u8>> {
    let mut out = Vec::new();
    let mut buf = 0u32;
    let mut bits = 0u32;
    for b in input.bytes() {
        if b.is_ascii_whitespace() || b == b'=' {
            continue;
        }
        let val = match b {
            b'A'..=b'Z' => b - b'A',
            b'a'..=b'z' => b - b'a' + 26,
            b'0'..=b'9' => b - b'0' + 52,
            b'+' | b'-' => 62,
            b'/' | b'_' => 63,
            _ => return None,
        };
        buf = (buf << 6) | val as u32;
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push(((buf >> bits) & 0xFF) as u8);
        }
    }
    Some(out)
}

fn permission_allowed(response: &Option<Value>) -> bool {
    let Some(value) = response else {
        return false;
    };
    let outcome = value
        .get("outcome")
        .or_else(|| value.get("result").and_then(|r| r.get("outcome")));
    let Some(outcome) = outcome else {
        return false;
    };
    if outcome.get("outcome").and_then(Value::as_str) != Some("selected") {
        return false;
    }
    matches!(
        outcome.get("optionId").and_then(Value::as_str),
        Some("allow") | Some("allow_always")
    )
}

fn ask_questions(
    shared: &Arc<Shared>,
    session_id: &str,
    request_id: &str,
    questions: &Value,
) -> Value {
    let qs = questions.as_array().cloned().unwrap_or_default();
    let mut answers: Vec<Value> = Vec::new();
    for (qi, q) in qs.iter().enumerate() {
        let qtext = q
            .get("question")
            .and_then(Value::as_str)
            .unwrap_or("Question")
            .to_string();
        let opts = q
            .get("options")
            .and_then(Value::as_array)
            .cloned()
            .unwrap_or_default();
        let mut acp_options: Vec<Value> = Vec::new();
        for (oi, opt) in opts.iter().enumerate() {
            let label = opt
                .get("label")
                .and_then(Value::as_str)
                .unwrap_or("Option")
                .to_string();
            acp_options.push(json!({
                "optionId": format!("opt-{oi}"),
                "name": label,
                "kind": "allow_once"
            }));
        }
        acp_options.push(json!({
            "optionId": "cancel",
            "name": "Cancel",
            "kind": "reject_once"
        }));
        let params = json!({
            "sessionId": session_id,
            "toolCall": {
                "toolCallId": format!("question-{request_id}-{qi}"),
                "title": qtext,
                "kind": "other",
                "status": "pending"
            },
            "options": acp_options
        });
        let response = shared.call_client(session_id, "session/request_permission", params);
        let Some(value) = response else {
            return json!({"answers": answers, "cancelled": true});
        };
        let outcome = value
            .get("outcome")
            .or_else(|| value.get("result").and_then(|r| r.get("outcome")));
        let selected = outcome
            .filter(|o| o.get("outcome").and_then(Value::as_str) == Some("selected"))
            .and_then(|o| o.get("optionId").and_then(Value::as_str));
        let Some(sel) = selected else {
            return json!({"answers": answers, "cancelled": true});
        };
        if sel == "cancel" {
            return json!({"answers": answers, "cancelled": true});
        }
        if let Some(oi) = sel.strip_prefix("opt-").and_then(|s| s.parse::<usize>().ok()) {
            if let Some(label) = opts
                .get(oi)
                .and_then(|o| o.get("label"))
                .and_then(Value::as_str)
            {
                answers.push(json!({"question": qtext, "selected": [label]}));
            }
        }
    }
    json!({"answers": answers})
}

fn spawn_event_pump(
    rx: mpsc::Receiver<AgentEvent>,
    shared: Arc<Shared>,
    session_id: String,
    approvals: Arc<Mutex<HashMap<String, mpsc::Sender<bool>>>>,
    questions: Arc<Mutex<HashMap<String, mpsc::Sender<Value>>>>,
    cancel: Arc<AtomicBool>,
) {
    thread::spawn(move || {
        for ev in rx {
            match ev {
                AgentEvent::ReasoningDelta { text } => {
                    shared.notify(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_thought_chunk",
                                "content": { "type": "text", "text": text }
                            }
                        }),
                    );
                }
                AgentEvent::ContentDelta { text } => {
                    shared.notify(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "agent_message_chunk",
                                "content": { "type": "text", "text": text }
                            }
                        }),
                    );
                }
                AgentEvent::ToolCallStarted { call } => {
                    let raw_input: Value =
                        serde_json::from_str(&call.arguments).unwrap_or(Value::Null);
                    shared.notify(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "tool_call",
                                "toolCallId": call.id,
                                "title": call.name,
                                "kind": tool_kind(&call.name),
                                "status": "in_progress",
                                "rawInput": raw_input
                            }
                        }),
                    );
                }
                AgentEvent::ToolCallFinished {
                    call_id,
                    name,
                    output,
                    is_error,
                    cancelled,
                    duration_ms,
                    ..
                } => {
                    let status = if is_error || cancelled { "failed" } else { "completed" };
                    let preview = truncate_chars(&output, TOOL_OUTPUT_PREVIEW_CHARS);
                    shared.notify(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": {
                                "sessionUpdate": "tool_call_update",
                                "toolCallId": call_id,
                                "title": name,
                                "kind": tool_kind(&name),
                                "status": status,
                                "content": [{
                                    "type": "content",
                                    "content": { "type": "text", "text": preview }
                                }],
                                "rawOutput": {
                                    "output": preview,
                                    "isError": is_error,
                                    "cancelled": cancelled,
                                    "durationMs": duration_ms
                                }
                            }
                        }),
                    );
                }
                AgentEvent::ApprovalRequired {
                    request_id,
                    tool,
                    summary,
                    details,
                } => {
                    let shared2 = Arc::clone(&shared);
                    let approvals2 = Arc::clone(&approvals);
                    let sid = session_id.clone();
                    thread::spawn(move || {
                        let params = json!({
                            "sessionId": sid,
                            "toolCall": {
                                "toolCallId": format!("approval-{request_id}"),
                                "title": summary,
                                "kind": tool_kind(&tool),
                                "status": "pending"
                            },
                            "options": [
                                { "optionId": "allow", "name": "Allow", "kind": "allow_once" },
                                { "optionId": "allow_always", "name": "Always allow for this session", "kind": "allow_always" },
                                { "optionId": "reject", "name": "Reject", "kind": "reject_once" }
                            ],
                            "_meta": { "details": details, "tool": tool }
                        });
                        let response =
                            shared2.call_client(&sid, "session/request_permission", params);
                        let allowed = permission_allowed(&response);
                        if let Some(tx) = approvals2
                            .lock()
                            .expect("lock approvals")
                            .remove(&request_id)
                        {
                            let _ = tx.send(allowed);
                        }
                    });
                }
                AgentEvent::QuestionRequired {
                    request_id,
                    questions: qs,
                } => {
                    let shared2 = Arc::clone(&shared);
                    let questions2 = Arc::clone(&questions);
                    let sid = session_id.clone();
                    thread::spawn(move || {
                        let answer = {
                            let shared3 = Arc::clone(&shared2);
                            let sid3 = sid.clone();
                            let rid = request_id.clone();
                            ask_questions(&shared3, &sid3, &rid, &qs)
                        };
                        if answer.get("cancelled").and_then(Value::as_bool) == Some(true) {
                            if let Some(tx) = questions2
                                .lock()
                                .expect("lock questions")
                                .remove(&request_id)
                            {
                                let _ = tx.send(Value::Null);
                            }
                        } else if let Some(tx) = questions2
                            .lock()
                            .expect("lock questions")
                            .remove(&request_id)
                        {
                            let _ = tx.send(answer);
                        }
                    });
                }
                AgentEvent::TodoUpdated { todos } => {
                    let entries: Vec<Value> = todos
                        .iter()
                        .map(|t| {
                            let status = match t.status {
                                TodoStatus::Pending => "pending",
                                TodoStatus::InProgress => "in_progress",
                                TodoStatus::Completed => "completed",
                            };
                            json!({
                                "content": t.content,
                                "priority": "medium",
                                "status": status
                            })
                        })
                        .collect();
                    shared.notify(
                        "session/update",
                        json!({
                            "sessionId": session_id,
                            "update": { "sessionUpdate": "plan", "entries": entries }
                        }),
                    );
                }
                AgentEvent::TurnFinished {
                    cancelled,
                    error,
                    ..
                } => {
                    if cancelled {
                        cancel.store(true, Ordering::Relaxed);
                    }
                    if let Some(err) = error {
                        eprintln!("tf acp: turn finished with error: {err}");
                    }
                }
                AgentEvent::Notice { level, text } => {
                    if level == "error" {
                        eprintln!("tf acp: notice: {text}");
                    }
                }
                _ => {}
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn initialize_advertises_acp_v1_and_prompt_capabilities() {
        let init = initialize_response();
        assert_eq!(init["protocolVersion"], 1);
        assert_eq!(init["agentCapabilities"]["promptCapabilities"]["image"], true);
        assert_eq!(init["agentCapabilities"]["promptCapabilities"]["audio"], false);
        assert_eq!(init["agentInfo"]["name"], "apsis-shell");
    }

    #[test]
    fn prompt_blocks_extract_text_resource_link_and_image_ocr() {
        let blocks = vec![
            json!({"type": "text", "text": "hello"}),
            json!({"type": "resource_link", "uri": "file:///a.rs", "name": "a.rs"}),
            json!({"type": "resource", "resource": {"uri": "mem://x", "text": "inner"}}),
        ];
        let text = blocks_to_prompt_text(&blocks);
        assert!(text.contains("hello"));
        assert!(text.contains("a.rs"));
        assert!(text.contains("inner"));

        // 1x1 PNG as base64 (valid image, OCR may be empty or unavailable).
        let png_b64 = "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAFgwJ/lpQ6WQAAAABJRU5ErkJggg==";
        let img_blocks = vec![json!({"type": "image", "mimeType": "image/png", "data": png_b64})];
        let out = blocks_to_prompt_text(&img_blocks);
        assert!(out.contains("Format: PNG, 1x1 px"), "{out}");
        assert!(out.contains("local engine is text-only"), "{out}");
    }

    #[test]
    fn base64_decode_handles_standard_and_urlsafe() {
        assert_eq!(decode_base64("aGVsbG8=").unwrap(), b"hello");
        assert_eq!(decode_base64("aGVsbG8").unwrap(), b"hello");
        assert_eq!(decode_base64("_-8=").unwrap(), vec![0xFF, 0xEF]);
        assert!(decode_base64("!!!").is_none());
    }

    #[test]
    fn permission_and_question_outcomes_map_to_answers() {
        let allow = Some(json!({"outcome": {"outcome": "selected", "optionId": "allow"}}));
        assert!(permission_allowed(&allow));
        let allow_always = Some(json!({"result": {"outcome": {"outcome": "selected", "optionId": "allow_always"}}}));
        assert!(permission_allowed(&allow_always));
        let reject = Some(json!({"outcome": {"outcome": "selected", "optionId": "reject"}}));
        assert!(!permission_allowed(&reject));
        let cancelled = Some(json!({"outcome": {"outcome": "cancelled"}}));
        assert!(!permission_allowed(&cancelled));
        assert!(!permission_allowed(&None));
    }

    #[test]
    fn server_handles_initialize_and_unknown_method_over_duplex_pipe() {
        // Drive AcpServer with a buffered writer so protocol output can be inspected without stdio.
        let sink: Arc<Mutex<Vec<u8>>> = Arc::new(Mutex::new(Vec::new()));
        struct SharedBuf(Arc<Mutex<Vec<u8>>>);
        impl Write for SharedBuf {
            fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
                self.0.lock().unwrap().extend_from_slice(buf);
                Ok(buf.len())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let shared = Arc::new(Shared {
            writer: Mutex::new(Box::new(SharedBuf(Arc::clone(&sink)))),
            pending: Mutex::new(HashMap::new()),
            next_id: AtomicU64::new(0),
        });
        let mut server = AcpServer {
            base_config: Config::default(),
            workspace: std::env::temp_dir(),
            shared,
            sessions: HashMap::new(),
        };
        server.handle_message(json!({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}}));
        server.handle_message(json!({"jsonrpc": "2.0", "id": "x", "method": "nope", "params": {}}));
        let raw = String::from_utf8(sink.lock().unwrap().clone()).unwrap();
        let lines: Vec<&str> = raw.lines().collect();
        assert_eq!(lines.len(), 2);
        let init: Value = serde_json::from_str(lines[0]).unwrap();
        assert_eq!(init["id"], 1);
        assert_eq!(init["result"]["protocolVersion"], 1);
        let err: Value = serde_json::from_str(lines[1]).unwrap();
        assert_eq!(err["id"], "x");
        assert_eq!(err["error"]["code"], -32601);
    }
}

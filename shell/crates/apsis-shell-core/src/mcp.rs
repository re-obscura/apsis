//! Lazy O(1) MCP client manager supporting `stdio` and `streamable-http` transports.
//!
//! INVARIANT: MCP tool schemas are NEVER injected into the static system prompt or the
//! canonical 11-tool list. Agents discover and invoke MCP tools through the single
//! `mcp` meta-tool (`list`, `describe`, `call`, `resources`, `read_resource`, `prompts`,
//! `prompt`), keeping KV-cache prefix overhead at zero regardless of how many MCP
//! servers are attached.

use crate::cache_guard::estimate_tokens;
use crate::oauth::{OAuthClient, OAuthConfig};
use serde::Deserialize;
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::mpsc::{self, Receiver};
use std::thread;
use std::time::{Duration, Instant};
use ureq::Agent;

const PROTOCOL_VERSION: &str = "2025-03-26";
const MAX_LIST_PAGES: usize = 64;
const HTTP_TIMEOUT_SECS: u64 = 30;
const DEFAULT_STDIO_TIMEOUT_MS: u64 = 60_000;
const SUMMARY_MAX_CHARS: usize = 120;

/// Metadata for a single discovered MCP tool.
#[derive(Debug, Clone, PartialEq)]
pub struct McpToolInfo {
    pub name: String,
    pub description: String,
    pub input_schema: Value,
}

/// Metadata for a single discovered MCP resource.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpResourceInfo {
    pub uri: String,
    pub name: String,
    pub description: String,
    pub mime_type: Option<String>,
}

/// Metadata summary for a single discovered MCP prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct McpPromptInfo {
    pub name: String,
    pub description: String,
    pub arguments: Vec<String>,
}

/// Status snapshot for one configured MCP server.
#[derive(Debug, Clone, PartialEq)]
pub struct McpServerStatus {
    pub name: String,
    pub transport: String,
    pub connected: bool,
    pub tool_count: usize,
    pub resource_count: usize,
    pub eager_est_tokens: usize,
    pub error: Option<String>,
    pub tools: Vec<McpToolInfo>,
}

#[derive(Debug, Deserialize)]
struct McpConfigFile {
    #[serde(default, rename = "mcpServers")]
    mcp_servers: BTreeMap<String, RawServerConfig>,
}

#[derive(Debug, Clone, Deserialize)]
struct RawServerConfig {
    command: Option<String>,
    #[serde(default)]
    args: Vec<String>,
    #[serde(default)]
    env: BTreeMap<String, String>,
    cwd: Option<PathBuf>,
    url: Option<String>,
    #[serde(default)]
    headers: BTreeMap<String, String>,
    #[serde(default = "default_true")]
    enabled: bool,
    #[serde(default)]
    oauth: Option<OAuthConfig>,
}

fn default_true() -> bool {
    true
}

#[derive(Debug, Clone)]
enum ServerTransportConfig {
    Stdio {
        command: String,
        args: Vec<String>,
        env: BTreeMap<String, String>,
        cwd: PathBuf,
    },
    StreamableHttp {
        url: String,
        headers: BTreeMap<String, String>,
        oauth: Option<OAuthConfig>,
    },
}

impl ServerTransportConfig {
    fn transport_name(&self) -> &'static str {
        match self {
            ServerTransportConfig::Stdio { .. } => "stdio",
            ServerTransportConfig::StreamableHttp { .. } => "streamable-http",
        }
    }
}

struct StdioConn {
    child: Child,
    stdin: ChildStdin,
    rx: Receiver<String>,
    next_id: u64,
}

impl StdioConn {
    fn spawn(
        command: &str,
        args: &[String],
        env_overrides: &BTreeMap<String, String>,
        cwd: &Path,
    ) -> Result<Self, String> {
        let mut cmd = Command::new(command);
        cmd.args(args)
            .current_dir(cwd)
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null());

        // Scrub secrets from inherited environment before applying explicit overrides.
        cmd.env_clear();
        for (k, v) in env::vars() {
            if !is_secret_env_key(&k) {
                cmd.env(k, v);
            }
        }
        for (k, v) in env_overrides {
            cmd.env(k, v);
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn MCP command '{command}': {e}"))?;
        let stdin = child
            .stdin
            .take()
            .ok_or_else(|| "failed to open MCP child stdin".to_string())?;
        let stdout = child
            .stdout
            .take()
            .ok_or_else(|| "failed to open MCP child stdout".to_string())?;

        // Forward stdout lines on a channel so requests can enforce a deadline.
        // The thread terminates on pipe EOF or when the receiver is dropped.
        let (tx, rx) = mpsc::channel::<String>();
        thread::spawn(move || {
            let mut reader = BufReader::new(stdout);
            let mut line = String::new();
            loop {
                line.clear();
                match reader.read_line(&mut line) {
                    Ok(0) | Err(_) => break,
                    Ok(_) => {
                        if tx.send(std::mem::take(&mut line)).is_err() {
                            break;
                        }
                    }
                }
            }
        });

        Ok(Self {
            child,
            stdin,
            rx,
            next_id: 1,
        })
    }

    fn send_json(&mut self, value: &Value) -> Result<(), String> {
        let mut line =
            serde_json::to_string(value).map_err(|e| format!("serialize JSON-RPC: {e}"))?;
        line.push('\n');
        self.stdin
            .write_all(line.as_bytes())
            .map_err(|e| format!("stdio write error: {e}"))?;
        self.stdin
            .flush()
            .map_err(|e| format!("stdio flush error: {e}"))
    }

    fn notify(&mut self, method: &str, params: Option<Value>) -> Result<(), String> {
        let mut msg = json!({
            "jsonrpc": "2.0",
            "method": method,
        });
        if let Some(p) = params {
            msg["params"] = p;
        }
        self.send_json(&msg)
    }

    fn request(&mut self, method: &str, params: Option<Value>) -> Result<Value, String> {
        self.request_timeout(method, params, stdio_timeout())
    }

    fn request_timeout(
        &mut self,
        method: &str,
        params: Option<Value>,
        timeout: Duration,
    ) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);

        let mut msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
        });
        if let Some(p) = params {
            msg["params"] = p;
        }
        self.send_json(&msg)?;

        let deadline = Instant::now() + timeout;
        loop {
            let remaining = deadline.saturating_duration_since(Instant::now());
            if remaining.is_zero() {
                return Err(format!(
                    "stdio timeout after {}ms waiting for '{method}' response",
                    timeout.as_millis()
                ));
            }
            let line = match self.rx.recv_timeout(remaining) {
                Ok(l) => l,
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    return Err(format!(
                        "stdio timeout after {}ms waiting for '{method}' response",
                        timeout.as_millis()
                    ));
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err("stdio EOF: MCP server closed stdout".to_string());
                }
            };
            let trimmed = line.trim();
            if trimmed.is_empty() {
                continue;
            }
            let parsed: Value = match serde_json::from_str(trimmed) {
                Ok(v) => v,
                Err(_) => continue,
            };
            // Skip server notifications or unrelated messages lacking a matching id.
            let resp_id = parsed.get("id");
            if resp_id.and_then(Value::as_u64) != Some(id) {
                continue;
            }
            return extract_jsonrpc_result(parsed);
        }
    }

    fn close(&mut self) {
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for StdioConn {
    fn drop(&mut self) {
        self.close();
    }
}

struct HttpConn {
    agent: Agent,
    url: String,
    headers: BTreeMap<String, String>,
    oauth: Option<OAuthClient>,
    session_id: Option<String>,
    next_id: u64,
}

impl HttpConn {
    fn new(url: String, headers: BTreeMap<String, String>, oauth: Option<OAuthClient>) -> Self {
        let agent: Agent = Agent::config_builder()
            .http_status_as_error(false)
            .timeout_global(Some(Duration::from_secs(HTTP_TIMEOUT_SECS)))
            .build()
            .into();
        Self {
            agent,
            url,
            headers,
            oauth,
            session_id: None,
            next_id: 1,
        }
    }

    fn post_json(&mut self, payload: &Value, expected_id: Option<u64>) -> HttpCallOutcome {
        let body = match serde_json::to_string(payload) {
            Ok(s) => s,
            Err(e) => return HttpCallOutcome::Error(format!("serialize JSON-RPC: {e}")),
        };

        let mut allow_oauth_retry = self.oauth.is_some();
        loop {
            let auth_header = if let Some(oauth) = self.oauth.as_mut() {
                match oauth.bearer() {
                    Ok(value) => Some(value),
                    Err(e) => return HttpCallOutcome::Error(format!("OAuth: {e}")),
                }
            } else {
                None
            };
            let mut req = self
                .agent
                .post(&self.url)
                .header("Content-Type", "application/json")
                .header("Accept", "application/json, text/event-stream");

            if let Some(sid) = &self.session_id {
                req = req.header("Mcp-Session-Id", sid);
            }
            for (k, v) in &self.headers {
                if auth_header.is_some() && k.eq_ignore_ascii_case("authorization") {
                    continue;
                }
                req = req.header(k, v);
            }
            if let Some(token) = &auth_header {
                req = req.header("Authorization", token);
            }

            let mut resp = match req.send(body.as_str()) {
                Ok(r) => r,
                Err(e) => {
                    return HttpCallOutcome::Error(format!("HTTP POST {} failed: {e}", self.url));
                }
            };

            let status = resp.status().as_u16();
            if status == 401 && allow_oauth_retry {
                allow_oauth_retry = false;
                if let Some(oauth) = self.oauth.as_mut() {
                    oauth.invalidate_access_token();
                }
                continue;
            }
            if let Some(sid) = resp
                .headers()
                .get("mcp-session-id")
                .and_then(|v| v.to_str().ok())
                .filter(|s| !s.is_empty())
            {
                self.session_id = Some(sid.to_string());
            }
            let content_type = resp
                .headers()
                .get("content-type")
                .and_then(|v| v.to_str().ok())
                .unwrap_or("")
                .to_ascii_lowercase();

            let text = match resp.body_mut().read_to_string() {
                Ok(s) => s,
                Err(e) => return HttpCallOutcome::Error(format!("HTTP read body failed: {e}")),
            };

            if (status == 404 || status == 400) && self.session_id.is_some() {
                return HttpCallOutcome::SessionExpired(format!(
                    "HTTP {status} from {}: {}",
                    self.url,
                    truncate_chars(text.trim(), 200)
                ));
            }

            if status >= 400 {
                let mut msg = format!(
                    "HTTP {status} from {}: {}",
                    self.url,
                    truncate_chars(text.trim(), 200)
                );
                if status == 401 && self.oauth.is_some() {
                    msg.push_str(" (OAuth authorization failed; run `tf mcp auth <server>`)");
                }
                return HttpCallOutcome::Error(msg);
            }

            if expected_id.is_none() || status == 202 || text.trim().is_empty() {
                return HttpCallOutcome::Ok(Value::Null);
            }

            let target_id = expected_id.unwrap();
            let parsed = if content_type.contains("text/event-stream") || looks_like_sse(&text) {
                parse_sse_jsonrpc(&text, target_id)
            } else {
                serde_json::from_str::<Value>(&text)
                    .map_err(|e| format!("invalid JSON response from {}: {e}", self.url))
            };

            return match parsed.and_then(extract_jsonrpc_result) {
                Ok(v) => HttpCallOutcome::Ok(v),
                Err(e) => HttpCallOutcome::Error(e),
            };
        }
    }

    fn handshake(&mut self) -> Result<(), String> {
        self.session_id = None;
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let init = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": "initialize",
            "params": init_params(),
        });
        match self.post_json(&init, Some(id)) {
            HttpCallOutcome::Ok(_) => {}
            HttpCallOutcome::SessionExpired(e) | HttpCallOutcome::Error(e) => return Err(e),
        }
        let notif = json!({
            "jsonrpc": "2.0",
            "method": "notifications/initialized",
        });
        let _ = self.post_json(&notif, None);
        Ok(())
    }

    fn request(&mut self, method: &str, params: Option<Value>) -> Result<Value, String> {
        let id = self.next_id;
        self.next_id = self.next_id.wrapping_add(1);
        let mut msg = json!({
            "jsonrpc": "2.0",
            "id": id,
            "method": method,
        });
        if let Some(p) = params {
            msg["params"] = p;
        }
        match self.post_json(&msg, Some(id)) {
            HttpCallOutcome::Ok(v) => Ok(v),
            HttpCallOutcome::SessionExpired(_) => {
                // Re-initialize once on expired session and retry.
                self.handshake()?;
                let retry_id = self.next_id;
                self.next_id = self.next_id.wrapping_add(1);
                msg["id"] = json!(retry_id);
                match self.post_json(&msg, Some(retry_id)) {
                    HttpCallOutcome::Ok(v) => Ok(v),
                    HttpCallOutcome::SessionExpired(e) | HttpCallOutcome::Error(e) => Err(e),
                }
            }
            HttpCallOutcome::Error(e) => Err(e),
        }
    }

    fn close(&mut self) {
        if let Some(sid) = self.session_id.take() {
            let auth_header = self
                .oauth
                .as_mut()
                .and_then(|oauth| oauth.bearer().ok());
            let mut req = self.agent.delete(&self.url).header("Mcp-Session-Id", &sid);
            for (k, v) in &self.headers {
                if auth_header.is_some() && k.eq_ignore_ascii_case("authorization") {
                    continue;
                }
                req = req.header(k, v);
            }
            if let Some(token) = &auth_header {
                req = req.header("Authorization", token);
            }
            let _ = req.call();
        }
    }
}

enum HttpCallOutcome {
    Ok(Value),
    SessionExpired(String),
    Error(String),
}

enum ActiveConn {
    Stdio(StdioConn),
    Http(HttpConn),
}

impl ActiveConn {
    fn request(&mut self, method: &str, params: Option<Value>) -> Result<Value, String> {
        match self {
            ActiveConn::Stdio(c) => c.request(method, params),
            ActiveConn::Http(c) => c.request(method, params),
        }
    }

    fn close(&mut self) {
        match self {
            ActiveConn::Stdio(c) => c.close(),
            ActiveConn::Http(c) => c.close(),
        }
    }
}

struct McpServer {
    name: String,
    config: ServerTransportConfig,
    conn: Option<ActiveConn>,
    tools: Vec<McpToolInfo>,
    resources: Vec<McpResourceInfo>,
    prompts: Vec<McpPromptInfo>,
    eager_est_tokens: usize,
    error: Option<String>,
}

impl McpServer {
    fn new(name: String, config: ServerTransportConfig) -> Self {
        Self {
            name,
            config,
            conn: None,
            tools: Vec::new(),
            resources: Vec::new(),
            prompts: Vec::new(),
            eager_est_tokens: 0,
            error: None,
        }
    }

    fn connect(&mut self) {
        self.disconnect();
        self.error = None;
        self.tools.clear();
        self.resources.clear();
        self.prompts.clear();
        self.eager_est_tokens = 0;

        let mut conn = match &self.config {
            ServerTransportConfig::Stdio {
                command,
                args,
                env,
                cwd,
            } => {
                let mut c = match StdioConn::spawn(command, args, env, cwd) {
                    Ok(c) => c,
                    Err(e) => {
                        self.error = Some(e);
                        return;
                    }
                };
                if let Err(e) = c.request("initialize", Some(init_params())) {
                    c.close();
                    self.error = Some(format!("initialize failed: {e}"));
                    return;
                }
                if let Err(e) = c.notify("notifications/initialized", None) {
                    c.close();
                    self.error = Some(format!("initialized notification failed: {e}"));
                    return;
                }
                ActiveConn::Stdio(c)
            }
            ServerTransportConfig::StreamableHttp { url, headers, oauth } => {
                let oauth_client = oauth
                    .clone()
                    .map(|cfg| OAuthClient::new(cfg, &self.name));
                let mut c = HttpConn::new(url.clone(), headers.clone(), oauth_client);
                if let Err(e) = c.handshake() {
                    self.error = Some(format!("initialize failed: {e}"));
                    return;
                }
                ActiveConn::Http(c)
            }
        };

        let tools = match list_tools_all(&mut conn) {
            Ok(t) => t,
            Err(e) => {
                conn.close();
                self.error = Some(format!("tools/list failed: {e}"));
                return;
            }
        };

        let resources = list_resources_best_effort(&mut conn);
        let eager_est_tokens = estimate_eager_tool_tokens(&self.name, &tools);

        self.tools = tools;
        self.resources = resources;
        self.eager_est_tokens = eager_est_tokens;
        self.conn = Some(conn);
    }

    fn request_with_retry(&mut self, method: &str, params: Option<Value>) -> Result<Value, String> {
        let is_stdio = matches!(self.config, ServerTransportConfig::Stdio { .. });
        if self.conn.is_none() {
            self.connect();
        }
        let first_err = match self.conn.as_mut() {
            Some(c) => match c.request(method, params.clone()) {
                Ok(v) => return Ok(v),
                Err(e) => e,
            },
            None => {
                return Err(self
                    .error
                    .clone()
                    .unwrap_or_else(|| format!("server '{}' is not connected", self.name)));
            }
        };

        // Automatic single reconnect retry if stdio pipe broke.
        if is_stdio && is_broken_pipe_error(&first_err) {
            self.connect();
            if let Some(c) = self.conn.as_mut() {
                return c.request(method, params);
            }
            return Err(self
                .error
                .clone()
                .unwrap_or_else(|| format!("reconnect to '{}' failed: {first_err}", self.name)));
        }

        Err(first_err)
    }

    fn status(&self) -> McpServerStatus {
        McpServerStatus {
            name: self.name.clone(),
            transport: self.config.transport_name().to_string(),
            connected: self.conn.is_some(),
            tool_count: self.tools.len(),
            resource_count: self.resources.len(),
            eager_est_tokens: self.eager_est_tokens,
            error: self.error.clone(),
            tools: self.tools.clone(),
        }
    }

    fn disconnect(&mut self) {
        if let Some(mut c) = self.conn.take() {
            c.close();
        }
    }
}

impl Drop for McpServer {
    fn drop(&mut self) {
        self.disconnect();
    }
}

/// Manages configured MCP servers behind a single lazy meta-tool interface.
pub struct McpManager {
    workspace: PathBuf,
    servers: BTreeMap<String, McpServer>,
}

impl McpManager {
    /// Discover MCP config files, merge overrides, and attempt to connect all enabled servers.
    /// Connection failures are captured per-server in `error` and never crash startup.
    pub fn load(workspace: &Path) -> Self {
        let mut mgr = Self {
            workspace: workspace.to_path_buf(),
            servers: BTreeMap::new(),
        };
        mgr.reload();
        mgr
    }

    /// Shutdown existing servers, re-read config files, reconnect, and return statuses.
    pub fn reload(&mut self) -> Vec<McpServerStatus> {
        self.shutdown();
        let configs = load_configs(&self.workspace);
        self.servers = configs
            .into_iter()
            .map(|(name, cfg)| {
                let mut srv = McpServer::new(name.clone(), cfg);
                srv.connect();
                (name, srv)
            })
            .collect();
        self.statuses()
    }

    /// Return current status snapshots ordered alphabetically by server name.
    pub fn statuses(&self) -> Vec<McpServerStatus> {
        self.servers.values().map(McpServer::status).collect()
    }

    /// Estimated prompt tokens saved by not eagerly injecting all MCP tool schemas.
    pub fn total_eager_tokens_saved(&self) -> usize {
        self.servers
            .values()
            .filter(|s| s.conn.is_some())
            .map(|s| s.eager_est_tokens)
            .sum()
    }

    /// Execute a lazy `mcp` meta-tool call.
    /// Supported actions: `list`, `describe`, `call`, `resources`, `read_resource`,
    /// `prompts`, `prompt`.
    pub fn handle_meta_tool(&mut self, args: &Value) -> Result<String, String> {
        let action = args
            .get("action")
            .and_then(Value::as_str)
            .ok_or_else(|| "missing required 'action' field".to_string())?;

        match action {
            "list" => self.action_list(args),
            "describe" => self.action_describe(args),
            "call" => self.action_call(args),
            "resources" => self.action_resources(args),
            "read_resource" => self.action_read_resource(args),
            "prompts" => self.action_prompts(args),
            "prompt" => self.action_prompt(args),
            other => Err(format!(
                "unknown mcp action '{other}' (expected list|describe|call|resources|read_resource|prompts|prompt)"
            )),
        }
    }

    fn action_list(&self, args: &Value) -> Result<String, String> {
        let server_filter = args.get("server").and_then(Value::as_str);
        if self.servers.is_empty() {
            return Ok("No MCP servers configured.".to_string());
        }

        let mut lines = Vec::new();
        for (name, srv) in &self.servers {
            if let Some(filter) = server_filter {
                if name != filter {
                    continue;
                }
            }
            if srv.conn.is_none() {
                let err = srv.error.as_deref().unwrap_or("disconnected");
                lines.push(format!("- {name} [error]: {err}"));
                continue;
            }
            for tool in &srv.tools {
                let summary = first_line_summary(&tool.description, SUMMARY_MAX_CHARS);
                if summary.is_empty() {
                    lines.push(format!("- {name}/{}", tool.name));
                } else {
                    lines.push(format!("- {name}/{}: {summary}", tool.name));
                }
            }
        }

        if lines.is_empty() {
            if let Some(filter) = server_filter {
                return Err(format!("MCP server '{filter}' not found or has no tools."));
            }
            return Ok("No MCP tools available.".to_string());
        }

        Ok(lines.join("\n"))
    }

    fn action_describe(&self, args: &Value) -> Result<String, String> {
        let server_name = args
            .get("server")
            .and_then(Value::as_str)
            .ok_or_else(|| "describe requires 'server'".to_string())?;
        let tool_name = args
            .get("tool")
            .and_then(Value::as_str)
            .ok_or_else(|| "describe requires 'tool'".to_string())?;

        let srv = self
            .servers
            .get(server_name)
            .ok_or_else(|| format!("MCP server '{server_name}' not found"))?;
        let tool = srv
            .tools
            .iter()
            .find(|t| t.name == tool_name)
            .ok_or_else(|| format!("tool '{tool_name}' not found on server '{server_name}'"))?;

        let schema = serde_json::to_string_pretty(&tool.input_schema)
            .unwrap_or_else(|_| tool.input_schema.to_string());
        Ok(format!(
            "server: {server_name}\ntool: {tool_name}\ndescription: {}\ninput_schema:\n{schema}",
            tool.description.trim()
        ))
    }

    fn action_call(&mut self, args: &Value) -> Result<String, String> {
        let server_name = args
            .get("server")
            .and_then(Value::as_str)
            .ok_or_else(|| "call requires 'server'".to_string())?;
        let tool_name = args
            .get("tool")
            .and_then(Value::as_str)
            .ok_or_else(|| "call requires 'tool'".to_string())?;
        let arguments = args
            .get("arguments")
            .filter(|v| !v.is_null())
            .cloned()
            .unwrap_or_else(|| json!({}));

        let srv = self
            .servers
            .get_mut(server_name)
            .ok_or_else(|| format!("MCP server '{server_name}' not found"))?;

        if let Some(tool) = srv.tools.iter().find(|t| t.name == tool_name) {
            if tool.input_schema.is_object() {
                validate_arguments(&arguments, &tool.input_schema)
                    .map_err(|e| format!("invalid arguments for {server_name}/{tool_name}: {e}"))?;
            }
        }

        let result = srv.request_with_retry(
            "tools/call",
            Some(json!({
                "name": tool_name,
                "arguments": arguments,
            })),
        )?;

        let is_error = result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let formatted = format_tool_call_result(&result);
        if is_error {
            Err(formatted)
        } else {
            Ok(formatted)
        }
    }

    fn action_resources(&mut self, args: &Value) -> Result<String, String> {
        let server_filter = args.get("server").and_then(Value::as_str);
        if self.servers.is_empty() {
            return Ok("No MCP servers configured.".to_string());
        }

        let mut lines = Vec::new();
        for (name, srv) in &mut self.servers {
            if let Some(filter) = server_filter {
                if name != filter {
                    continue;
                }
            }
            if srv.conn.is_none() {
                continue;
            }
            let refreshed = srv
                .conn
                .as_mut()
                .map(list_resources_best_effort)
                .unwrap_or_default();
            srv.resources = refreshed;
            for res in &srv.resources {
                let summary = first_line_summary(&res.description, SUMMARY_MAX_CHARS);
                if summary.is_empty() {
                    lines.push(format!("- {name} | {} ({})", res.uri, res.name));
                } else {
                    lines.push(format!("- {name} | {} ({}): {summary}", res.uri, res.name));
                }
            }
        }

        if lines.is_empty() {
            if let Some(filter) = server_filter {
                if !self.servers.contains_key(filter) {
                    return Err(format!("MCP server '{filter}' not found"));
                }
            }
            return Ok("No MCP resources available.".to_string());
        }
        Ok(lines.join("\n"))
    }

    fn action_read_resource(&mut self, args: &Value) -> Result<String, String> {
        let server_name = args
            .get("server")
            .and_then(Value::as_str)
            .ok_or_else(|| "read_resource requires 'server'".to_string())?;
        let uri = args
            .get("uri")
            .and_then(Value::as_str)
            .ok_or_else(|| "read_resource requires 'uri'".to_string())?;

        let srv = self
            .servers
            .get_mut(server_name)
            .ok_or_else(|| format!("MCP server '{server_name}' not found"))?;
        let result = srv.request_with_retry("resources/read", Some(json!({ "uri": uri })))?;
        Ok(format_resource_contents(&result))
    }

    fn action_prompts(&mut self, args: &Value) -> Result<String, String> {
        let server_filter = args.get("server").and_then(Value::as_str);
        if self.servers.is_empty() {
            return Ok("No MCP servers configured.".to_string());
        }
        if let Some(filter) = server_filter {
            if !self.servers.contains_key(filter) {
                return Err(format!("MCP server '{filter}' not found"));
            }
        }

        let mut lines = Vec::new();
        for (name, srv) in &mut self.servers {
            if let Some(filter) = server_filter {
                if name != filter {
                    continue;
                }
            }
            if srv.conn.is_none() {
                continue;
            }
            // Cache prompt metadata on the server; fetch lazily when not yet populated.
            if srv.prompts.is_empty() {
                let refreshed = srv
                    .conn
                    .as_mut()
                    .map(list_prompts_best_effort)
                    .unwrap_or_default();
                srv.prompts = refreshed;
            }
            for prompt in &srv.prompts {
                let mut line = format!("- {name}/{}", prompt.name);
                let summary = first_line_summary(&prompt.description, SUMMARY_MAX_CHARS);
                if !summary.is_empty() {
                    line.push_str(&format!(": {summary}"));
                }
                if !prompt.arguments.is_empty() {
                    line.push_str(&format!(" ({})", prompt.arguments.join(", ")));
                }
                lines.push(line);
            }
        }

        if lines.is_empty() {
            return Ok("No MCP prompts available.".to_string());
        }
        Ok(lines.join("\n"))
    }

    fn action_prompt(&mut self, args: &Value) -> Result<String, String> {
        let server_name = args
            .get("server")
            .and_then(Value::as_str)
            .ok_or_else(|| "prompt requires 'server'".to_string())?;
        let prompt_name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "prompt requires 'name'".to_string())?;
        let mut params = json!({ "name": prompt_name });
        if let Some(obj) = args.get("arguments").and_then(Value::as_object) {
            let stringified: BTreeMap<String, String> = obj
                .iter()
                .map(|(k, v)| {
                    let s = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    (k.clone(), s)
                })
                .collect();
            params["arguments"] = json!(stringified);
        }

        let srv = self
            .servers
            .get_mut(server_name)
            .ok_or_else(|| format!("MCP server '{server_name}' not found"))?;
        let result = srv.request_with_retry("prompts/get", Some(params))?;
        Ok(format_prompt_result(&result))
    }

    /// Cleanly terminate all child processes and close HTTP sessions.
    pub fn shutdown(&mut self) {
        for srv in self.servers.values_mut() {
            srv.disconnect();
        }
    }
}

impl Drop for McpManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Returns the configured OAuth block for a named Streamable HTTP MCP server, if any.
pub fn oauth_config_for(workspace: &Path, server: &str) -> Option<OAuthConfig> {
    let configs = load_configs(workspace);
    match configs.get(server) {
        Some(ServerTransportConfig::StreamableHttp { oauth, .. }) => oauth.clone(),
        _ => None,
    }
}

/// Lists configured OAuth-capable MCP server names (used by `tf mcp auth`).
pub fn oauth_server_names(workspace: &Path) -> Vec<String> {
    let configs = load_configs(workspace);
    configs
        .into_iter()
        .filter_map(|(name, cfg)| match cfg {
            ServerTransportConfig::StreamableHttp { oauth: Some(_), .. } => Some(name),
            _ => None,
        })
        .collect()
}

fn load_configs(workspace: &Path) -> BTreeMap<String, ServerTransportConfig> {
    let mut merged: BTreeMap<String, ServerTransportConfig> = BTreeMap::new();
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    // Precedence (lowest -> highest): global, user/project plugin MCP configs,
    // workspace .mcp.json, workspace .apsis/mcp.json.
    merge_config_file(&home.join(".apsis").join("mcp.json"), workspace, &mut merged);
    for source in crate::plugins::mcp_sources(workspace) {
        match source {
            crate::plugins::McpSource::File(path) => {
                merge_config_file(&path, workspace, &mut merged);
            }
            crate::plugins::McpSource::Inline(value) => {
                if let Ok(file) = serde_json::from_value::<McpConfigFile>(value) {
                    merge_config(file, workspace, &mut merged);
                }
            }
        }
    }
    merge_config_file(&workspace.join(".mcp.json"), workspace, &mut merged);
    merge_config_file(&workspace.join(".apsis").join("mcp.json"), workspace, &mut merged);
    merged
}

fn merge_config_file(
    path: &Path,
    workspace: &Path,
    merged: &mut BTreeMap<String, ServerTransportConfig>,
) {
    let Ok(content) = fs::read_to_string(path) else {
        return;
    };
    let Ok(file) = serde_json::from_str::<McpConfigFile>(&content) else {
        return;
    };
    merge_config(file, workspace, merged);
}

fn merge_config(
    file: McpConfigFile,
    workspace: &Path,
    merged: &mut BTreeMap<String, ServerTransportConfig>,
) {
    for (name, raw) in file.mcp_servers {
        if !raw.enabled {
            merged.remove(&name);
            continue;
        }
        if let Some(url) = raw.url.filter(|u| !u.trim().is_empty()) {
            merged.insert(
                name,
                ServerTransportConfig::StreamableHttp {
                    url,
                    headers: raw.headers,
                    oauth: raw.oauth,
                },
            );
        } else if let Some(command) = raw.command.filter(|c| !c.trim().is_empty()) {
            let cwd = match raw.cwd {
                Some(c) if c.is_relative() => workspace.join(c),
                Some(c) => c,
                None => workspace.to_path_buf(),
            };
            merged.insert(
                name,
                ServerTransportConfig::Stdio {
                    command,
                    args: raw.args,
                    env: raw.env,
                    cwd,
                },
            );
        }
    }
}

#[cfg(test)]
fn load_configs_from_paths(
    paths: &[PathBuf],
    workspace: &Path,
) -> BTreeMap<String, ServerTransportConfig> {
    let mut merged: BTreeMap<String, ServerTransportConfig> = BTreeMap::new();
    for path in paths {
        merge_config_file(path, workspace, &mut merged);
    }
    merged
}

fn init_params() -> Value {
    json!({
        "protocolVersion": PROTOCOL_VERSION,
        "capabilities": {},
        "clientInfo": {
            "name": "apsis-shell",
            "version": env!("CARGO_PKG_VERSION"),
        }
    })
}

fn extract_jsonrpc_result(resp: Value) -> Result<Value, String> {
    if let Some(err) = resp.get("error") {
        let code = err.get("code").and_then(Value::as_i64).unwrap_or(-1);
        let msg = err
            .get("message")
            .and_then(Value::as_str)
            .unwrap_or("unknown JSON-RPC error");
        return Err(format!("MCP error {code}: {msg}"));
    }
    Ok(resp.get("result").cloned().unwrap_or(Value::Null))
}

fn validate_arguments(arguments: &Value, schema: &Value) -> Result<(), String> {
    validate_value("", arguments, schema)
}

fn validate_value(path: &str, value: &Value, schema: &Value) -> Result<(), String> {
    let Some(schema) = schema.as_object() else {
        return Ok(());
    };
    let field = |name: &str| {
        if path.is_empty() {
            name.to_string()
        } else {
            format!("{path}.{name}")
        }
    };

    if let Some(required) = schema.get("required").and_then(Value::as_array) {
        for item in required {
            let Some(key) = item.as_str() else { continue };
            if let Some(obj) = value.as_object() {
                if !obj.contains_key(key) {
                    return Err(format!("missing required field '{}'", field(key)));
                }
            } else {
                return Err(format!("missing required field '{}'", field(key)));
            }
        }
    }

    if let Some(expected_type) = schema.get("type") {
        let allowed: Vec<&str> = match expected_type {
            Value::String(s) => vec![s.as_str()],
            Value::Array(arr) => arr.iter().filter_map(Value::as_str).collect(),
            _ => Vec::new(),
        };
        if !allowed.is_empty() && !allowed.iter().any(|t| matches_type(t, value)) {
            return Err(format!(
                "field '{}' expected {}, got {}",
                if path.is_empty() { "arguments" } else { path },
                allowed.join("|"),
                json_type_name(value)
            ));
        }
    }

    if let Some(enum_values) = schema.get("enum").and_then(Value::as_array) {
        if !enum_values.contains(value) {
            return Err(format!(
                "field '{}' must be one of {}",
                if path.is_empty() { "arguments" } else { path },
                enum_values
                    .iter()
                    .map(ToString::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ));
        }
    }

    if let Some(obj) = value.as_object() {
        let properties = schema.get("properties").and_then(Value::as_object);
        if schema.get("additionalProperties") == Some(&json!(false)) {
            if let Some(props) = properties {
                for key in obj.keys() {
                    if !props.contains_key(key) {
                        return Err(format!("unexpected field '{}'", field(key)));
                    }
                }
            }
        }
        if let Some(props) = properties {
            for (key, val) in obj {
                if let Some(prop_schema) = props.get(key) {
                    validate_value(&field(key), val, prop_schema)?;
                }
            }
        }
    } else if let Some(arr) = value.as_array() {
        if let Some(items_schema) = schema.get("items") {
            for (i, item) in arr.iter().enumerate() {
                validate_value(&format!("{path}[{i}]"), item, items_schema)?;
            }
        }
    }
    Ok(())
}

fn matches_type(expected: &str, value: &Value) -> bool {
    match expected {
        "string" => value.is_string(),
        "integer" => value.as_i64().is_some()
            || value.as_u64().is_some()
            || value
                .as_f64()
                .map(|f| f.is_finite() && f.fract() == 0.0)
                .unwrap_or(false),
        "number" => value.is_number(),
        "boolean" => value.is_boolean(),
        "array" => value.is_array(),
        "object" => value.is_object(),
        "null" => value.is_null(),
        _ => true,
    }
}

fn json_type_name(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn list_tools_all(conn: &mut ActiveConn) -> Result<Vec<McpToolInfo>, String> {
    let mut tools = Vec::new();
    let mut cursor: Option<String> = None;

    for _ in 0..MAX_LIST_PAGES {
        let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
        let res = conn.request("tools/list", params)?;
        if let Some(arr) = res.get("tools").and_then(Value::as_array) {
            for item in arr {
                let Some(name) = item.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let description = item
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let input_schema = item
                    .get("inputSchema")
                    .cloned()
                    .unwrap_or_else(|| json!({ "type": "object", "properties": {} }));
                tools.push(McpToolInfo {
                    name: name.to_string(),
                    description,
                    input_schema,
                });
            }
        }
        cursor = res
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        if cursor.is_none() {
            break;
        }
    }

    tools.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(tools)
}

fn list_resources_best_effort(conn: &mut ActiveConn) -> Vec<McpResourceInfo> {
    let mut resources = Vec::new();
    let mut cursor: Option<String> = None;

    for _ in 0..MAX_LIST_PAGES {
        let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
        let Ok(res) = conn.request("resources/list", params) else {
            break;
        };
        if let Some(arr) = res.get("resources").and_then(Value::as_array) {
            for item in arr {
                let Some(uri) = item.get("uri").and_then(Value::as_str) else {
                    continue;
                };
                let name = item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or(uri)
                    .to_string();
                let description = item
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let mime_type = item
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                resources.push(McpResourceInfo {
                    uri: uri.to_string(),
                    name,
                    description,
                    mime_type,
                });
            }
        }
        cursor = res
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        if cursor.is_none() {
            break;
        }
    }

    resources.sort_by(|a, b| a.uri.cmp(&b.uri));
    resources
}

fn list_prompts_best_effort(conn: &mut ActiveConn) -> Vec<McpPromptInfo> {
    let mut prompts = Vec::new();
    let mut cursor: Option<String> = None;

    for _ in 0..MAX_LIST_PAGES {
        let params = cursor.as_ref().map(|c| json!({ "cursor": c }));
        let Ok(res) = conn.request("prompts/list", params) else {
            break;
        };
        if let Some(arr) = res.get("prompts").and_then(Value::as_array) {
            for item in arr {
                let Some(name) = item.get("name").and_then(Value::as_str) else {
                    continue;
                };
                let description = item
                    .get("description")
                    .and_then(Value::as_str)
                    .unwrap_or("")
                    .to_string();
                let arguments = item
                    .get("arguments")
                    .and_then(Value::as_array)
                    .map(|args| {
                        args.iter()
                            .filter_map(|a| a.get("name").and_then(Value::as_str))
                            .map(ToOwned::to_owned)
                            .collect()
                    })
                    .unwrap_or_default();
                prompts.push(McpPromptInfo {
                    name: name.to_string(),
                    description,
                    arguments,
                });
            }
        }
        cursor = res
            .get("nextCursor")
            .and_then(Value::as_str)
            .filter(|s| !s.is_empty())
            .map(ToOwned::to_owned);
        if cursor.is_none() {
            break;
        }
    }

    prompts.sort_by(|a, b| a.name.cmp(&b.name));
    prompts
}

fn estimate_eager_tool_tokens(server_name: &str, tools: &[McpToolInfo]) -> usize {
    tools
        .iter()
        .map(|t| {
            let schema = json!({
                "type": "function",
                "function": {
                    "name": format!("{server_name}__{}", t.name),
                    "description": t.description,
                    "parameters": t.input_schema,
                }
            });
            estimate_tokens(&schema.to_string())
        })
        .sum()
}

fn format_tool_call_result(result: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(arr) = result.get("content").and_then(Value::as_array) {
        for item in arr {
            let kind = item.get("type").and_then(Value::as_str).unwrap_or("text");
            match kind {
                "text" => {
                    if let Some(text) = item.get("text").and_then(Value::as_str) {
                        parts.push(text.to_string());
                    }
                }
                "image" | "audio" => {
                    let bytes = item
                        .get("data")
                        .and_then(Value::as_str)
                        .map(decoded_base64_len)
                        .unwrap_or(0);
                    parts.push(format!("[binary: {bytes} bytes]"));
                }
                "resource" => {
                    if let Some(res) = item.get("resource") {
                        parts.push(format_single_resource(res));
                    }
                }
                _ => {
                    if let Some(blob) = item.get("blob").and_then(Value::as_str) {
                        parts.push(format!("[binary: {} bytes]", decoded_base64_len(blob)));
                    } else if let Some(data) = item.get("data").and_then(Value::as_str) {
                        parts.push(format!("[binary: {} bytes]", decoded_base64_len(data)));
                    } else {
                        parts.push(item.to_string());
                    }
                }
            }
        }
    }

    if let Some(structured) = result.get("structuredContent") {
        let s = serde_json::to_string_pretty(structured)
            .unwrap_or_else(|_| structured.to_string());
        parts.push(s);
    }

    if parts.is_empty() {
        return serde_json::to_string_pretty(result).unwrap_or_else(|_| result.to_string());
    }
    parts.join("\n")
}

fn format_resource_contents(result: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(arr) = result.get("contents").and_then(Value::as_array) {
        for item in arr {
            parts.push(format_single_resource(item));
        }
    }
    if parts.is_empty() {
        return serde_json::to_string_pretty(result).unwrap_or_else(|_| result.to_string());
    }
    parts.join("\n")
}

fn format_single_resource(item: &Value) -> String {
    if let Some(text) = item.get("text").and_then(Value::as_str) {
        text.to_string()
    } else if let Some(blob) = item.get("blob").and_then(Value::as_str) {
        format!("[binary: {} bytes]", decoded_base64_len(blob))
    } else {
        item.to_string()
    }
}

fn format_prompt_result(result: &Value) -> String {
    let mut parts = Vec::new();
    if let Some(desc) = result.get("description").and_then(Value::as_str) {
        let trimmed = desc.trim();
        if !trimmed.is_empty() {
            parts.push(trimmed.to_string());
        }
    }
    if let Some(messages) = result.get("messages").and_then(Value::as_array) {
        for msg in messages {
            let role = msg.get("role").and_then(Value::as_str).unwrap_or("message");
            let text = match msg.get("content") {
                Some(content) if content.get("type").and_then(Value::as_str) == Some("text") => {
                    content
                        .get("text")
                        .and_then(Value::as_str)
                        .map(ToOwned::to_owned)
                        .unwrap_or_else(|| content.to_string())
                }
                Some(content) if content.get("type").and_then(Value::as_str) == Some("resource") => {
                    match content.get("resource") {
                        Some(res) => {
                            let uri = res
                                .get("uri")
                                .and_then(Value::as_str)
                                .map(|u| format!("{u}: "))
                                .unwrap_or_default();
                            format!("{uri}{}", format_single_resource(res))
                        }
                        None => content.to_string(),
                    }
                }
                Some(content) => content
                    .get("text")
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned)
                    .unwrap_or_else(|| content.to_string()),
                None => String::new(),
            };
            parts.push(format!("[{role}] {text}"));
        }
    }
    if parts.is_empty() {
        return serde_json::to_string_pretty(result).unwrap_or_else(|_| result.to_string());
    }
    parts.join("\n")
}

fn decoded_base64_len(b64: &str) -> usize {
    let clean_len = b64.bytes().filter(|b| !b.is_ascii_whitespace()).count();
    if clean_len == 0 {
        return 0;
    }
    let padding = b64.trim_end().bytes().rev().take(2).filter(|&b| b == b'=').count();
    (clean_len / 4) * 3 - padding.min((clean_len / 4) * 3)
}

fn looks_like_sse(text: &str) -> bool {
    text.lines().any(|line| {
        let l = line.trim_start();
        l.starts_with("data:") || l.starts_with("event:")
    })
}

fn parse_sse_jsonrpc(body: &str, expected_id: u64) -> Result<Value, String> {
    let mut data_buf = Vec::new();
    let mut fallback: Option<Value> = None;

    let flush = |buf: &mut Vec<String>, fallback: &mut Option<Value>| -> Option<Value> {
        if buf.is_empty() {
            return None;
        }
        let joined = buf.join("\n");
        buf.clear();
        let val: Value = serde_json::from_str(joined.trim()).ok()?;
        if val.get("id").and_then(Value::as_u64) == Some(expected_id) {
            return Some(val);
        }
        if fallback.is_none() && (val.get("result").is_some() || val.get("error").is_some()) {
            *fallback = Some(val);
        }
        None
    };

    for raw_line in body.lines() {
        let line = raw_line.trim_end_matches('\r');
        if line.is_empty() {
            if let Some(matched) = flush(&mut data_buf, &mut fallback) {
                return Ok(matched);
            }
            continue;
        }
        if line.starts_with(':') {
            continue;
        }
        if let Some(rest) = line.strip_prefix("data:") {
            data_buf.push(rest.trim_start().to_string());
        }
    }

    if let Some(matched) = flush(&mut data_buf, &mut fallback) {
        return Ok(matched);
    }
    fallback.ok_or_else(|| format!("no matching SSE JSON-RPC frame for id {expected_id}"))
}

fn is_secret_env_key(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    if matches!(
        upper.as_str(),
        "TERM" | "COLORTERM" | "DBUS_SESSION_BUS_ADDRESS"
    ) {
        return false;
    }
    const SECRET_PATTERNS: &[&str] = &[
        "API_KEY",
        "APIKEY",
        "SECRET",
        "TOKEN",
        "PASSWORD",
        "PASSWD",
        "PRIVATE_KEY",
        "CREDENTIAL",
        "COOKIE",
        "AUTH_HEADER",
        "BEARER",
        "ACCESS_KEY",
        "PGPASSWORD",
        "DATABASE_URL",
    ];
    SECRET_PATTERNS.iter().any(|p| upper.contains(p))
}

fn stdio_timeout() -> Duration {
    let ms = env::var("APSIS_MCP_TIMEOUT_MS")
        .ok()
        .and_then(|v| v.parse::<u64>().ok())
        .filter(|&v| v > 0)
        .unwrap_or(DEFAULT_STDIO_TIMEOUT_MS);
    Duration::from_millis(ms)
}

fn is_broken_pipe_error(err: &str) -> bool {
    let lower = err.to_ascii_lowercase();
    lower.contains("stdio eof")
        || lower.contains("stdio timeout")
        || lower.contains("broken pipe")
        || lower.contains("stdio write error")
        || lower.contains("stdio read error")
        || lower.contains("connection reset")
}

fn first_line_summary(text: &str, max_chars: usize) -> String {
    let first = text.lines().next().unwrap_or("").trim();
    truncate_chars(first, max_chars)
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let collected: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() && max_chars > 3 {
        let trimmed: String = collected.chars().take(max_chars - 3).collect();
        format!("{trimmed}...")
    } else {
        collected
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::thread;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "apsis-shell-core-mcp-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn config_merging_precedence_and_disable() {
        let dir = temp_dir("merge");
        let global = dir.join("global.json");
        let ws_mcp = dir.join(".mcp.json");
        let ws_tf = dir.join("apsis.json");

        fs::write(
            &global,
            r#"{
                "mcpServers": {
                    "alpha": { "command": "old-alpha", "args": ["1"] },
                    "beta": { "command": "beta-cmd" },
                    "gamma": { "url": "http://127.0.0.1:9001/mcp" }
                }
            }"#,
        )
        .unwrap();
        fs::write(
            &ws_mcp,
            r#"{
                "mcpServers": {
                    "alpha": { "command": "ws-alpha", "args": ["2"] },
                    "beta": { "enabled": false }
                }
            }"#,
        )
        .unwrap();
        fs::write(
            &ws_tf,
            r#"{
                "mcpServers": {
                    "alpha": { "command": "apsis-alpha", "args": ["3"], "cwd": "sub" }
                }
            }"#,
        )
        .unwrap();

        let merged = load_configs_from_paths(&[global, ws_mcp, ws_tf], &dir);
        assert_eq!(merged.len(), 2);
        assert!(!merged.contains_key("beta"));
        assert!(matches!(
            &merged["alpha"],
            ServerTransportConfig::Stdio { command, args, cwd, .. }
                if command == "apsis-alpha" && args == &vec!["3".to_string()] && cwd == &dir.join("sub")
        ));
        assert!(matches!(
            &merged["gamma"],
            ServerTransportConfig::StreamableHttp { url, .. }
                if url == "http://127.0.0.1:9001/mcp"
        ));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn stdio_mock_server_full_lifecycle_and_meta_tool() {
        let ws = temp_dir("stdio");
        fs::create_dir_all(ws.join(".apsis")).unwrap();

        let py_server = r#"
import sys, json

for line in sys.stdin:
    line = line.strip()
    if not line:
        continue
    msg = json.loads(line)
    mid = msg.get("id")
    method = msg.get("method")
    if mid is None:
        continue
    if method == "initialize":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": "2025-03-26", "capabilities": {"tools": {}, "resources": {}}, "serverInfo": {"name": "mock", "version": "1.0"}}}
    elif method == "tools/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"tools": [
            {"name": "echo", "description": "Echo input text back\nMore details here.", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}},
            {"name": "img", "description": "Return binary image", "inputSchema": {"type": "object", "properties": {}}}
        ]}}
    elif method == "tools/call":
        p = msg.get("params", {})
        if p.get("name") == "echo":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "text", "text": "echo:" + p["arguments"]["text"]}], "structuredContent": {"ok": True}}}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "result": {"content": [{"type": "image", "mimeType": "image/png", "data": "AQIDBA=="}]}}
    elif method == "resources/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"resources": [{"uri": "mem://hello", "name": "Hello", "description": "Greeting resource"}]}}
    elif method == "resources/read":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"contents": [{"uri": "mem://hello", "text": "hello world"}]}}
    elif method == "prompts/list":
        resp = {"jsonrpc": "2.0", "id": mid, "result": {"prompts": [
            {"name": "greet", "description": "Say hello\nMore prompt details.", "arguments": [{"name": "name", "required": True}, {"name": "loud"}]},
            {"name": "simple", "description": "Simple prompt"}
        ]}}
    elif method == "prompts/get":
        p = msg.get("params", {})
        args = p.get("arguments", {})
        if p.get("name") == "greet":
            resp = {"jsonrpc": "2.0", "id": mid, "result": {
                "description": "Greeting prompt",
                "messages": [
                    {"role": "user", "content": {"type": "text", "text": "Hello " + str(args.get("name", "world"))}},
                    {"role": "assistant", "content": {"type": "resource", "resource": {"uri": "mem://hello", "text": "hello world"}}}
                ]
            }}
        else:
            resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32602, "message": "unknown prompt"}}
    else:
        resp = {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}}
    sys.stdout.write(json.dumps(resp) + "\n")
    sys.stdout.flush()
"#;
        let cfg = json!({
            "mcpServers": {
                "mock": {
                    "command": "python3",
                    "args": ["-u", "-c", py_server]
                }
            }
        });
        fs::write(
            ws.join(".apsis/mcp.json"),
            serde_json::to_string(&cfg).unwrap(),
        )
        .unwrap();

        let mut mgr = McpManager::load(&ws);
        let statuses = mgr.statuses();
        assert_eq!(statuses.len(), 1);
        assert!(statuses[0].connected, "error={:?}", statuses[0].error);
        assert_eq!(statuses[0].transport, "stdio");
        assert_eq!(statuses[0].tool_count, 2);
        assert_eq!(statuses[0].resource_count, 1);
        assert!(mgr.total_eager_tokens_saved() > 0);

        let list = mgr.handle_meta_tool(&json!({"action": "list"})).unwrap();
        assert!(list.contains("- mock/echo: Echo input text back"));
        assert!(!list.contains("More details here."));
        assert!(list.contains("- mock/img: Return binary image"));

        let desc = mgr
            .handle_meta_tool(&json!({"action": "describe", "server": "mock", "tool": "echo"}))
            .unwrap();
        assert!(desc.contains("More details here."));
        assert!(desc.contains("\"text\""));

        let call = mgr
            .handle_meta_tool(&json!({
                "action": "call",
                "server": "mock",
                "tool": "echo",
                "arguments": {"text": "hi"}
            }))
            .unwrap();
        assert!(call.contains("echo:hi"));
        assert!(call.contains("\"ok\": true"));

        let img = mgr
            .handle_meta_tool(&json!({"action": "call", "server": "mock", "tool": "img"}))
            .unwrap();
        assert_eq!(img, "[binary: 4 bytes]");

        let resources = mgr
            .handle_meta_tool(&json!({"action": "resources"}))
            .unwrap();
        assert!(resources.contains("mem://hello"));

        let content = mgr
            .handle_meta_tool(&json!({
                "action": "read_resource",
                "server": "mock",
                "uri": "mem://hello"
            }))
            .unwrap();
        assert_eq!(content, "hello world");

        let prompts = mgr
            .handle_meta_tool(&json!({"action": "prompts"}))
            .unwrap();
        assert!(prompts.contains("- mock/greet: Say hello (name, loud)"), "{prompts}");
        assert!(prompts.contains("- mock/simple: Simple prompt"), "{prompts}");
        assert!(mgr
            .handle_meta_tool(&json!({"action": "prompts", "server": "nope"}))
            .is_err());

        let prompt = mgr
            .handle_meta_tool(&json!({
                "action": "prompt",
                "server": "mock",
                "name": "greet",
                "arguments": {"name": "Ada", "loud": true}
            }))
            .unwrap();
        assert!(prompt.contains("Greeting prompt"), "{prompt}");
        assert!(prompt.contains("[user] Hello Ada"), "{prompt}");
        assert!(prompt.contains("[assistant] mem://hello: hello world"), "{prompt}");
        assert!(mgr
            .handle_meta_tool(&json!({"action": "prompt", "server": "mock", "name": "missing"}))
            .is_err());

        let validation_err = mgr
            .handle_meta_tool(&json!({
                "action": "call",
                "server": "mock",
                "tool": "echo",
                "arguments": {}
            }))
            .unwrap_err();
        assert!(
            validation_err.contains("invalid arguments for mock/echo: missing required field 'text'"),
            "{validation_err}"
        );
        let type_err = mgr
            .handle_meta_tool(&json!({
                "action": "call",
                "server": "mock",
                "tool": "echo",
                "arguments": {"text": 123}
            }))
            .unwrap_err();
        assert!(type_err.contains("invalid arguments for mock/echo"), "{type_err}");

        mgr.shutdown();
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn streamable_http_session_json_and_sse() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let calls = Arc::new(AtomicUsize::new(0));
        let calls_srv = Arc::clone(&calls);

        let handle = thread::spawn(move || {
            for stream in listener.incoming().take(12) {
                let Ok(mut stream) = stream else { break };
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut content_len = 0usize;
                let mut has_session = false;
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 {
                        break;
                    }
                    let ht = h.trim();
                    if ht.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = ht.split_once(':') {
                        if k.eq_ignore_ascii_case("content-length") {
                            content_len = v.trim().parse().unwrap_or(0);
                        } else if k.eq_ignore_ascii_case("mcp-session-id") {
                            has_session = v.trim() == "sess-42";
                        }
                    }
                }
                if req_line.starts_with("DELETE ") {
                    let resp = "HTTP/1.1 204 No Content\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                    break;
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 {
                    use std::io::Read;
                    let _ = reader.read_exact(&mut body);
                }
                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let id = req.get("id").and_then(Value::as_u64);
                let n = calls_srv.fetch_add(1, Ordering::SeqCst);

                if method == "initialize" {
                    let resp_body = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "http-mock", "version": "1.0" }
                        }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nMcp-Session-Id: sess-42\r\nContent-Length: {}\r\n\r\n{}",
                        resp_body.len(),
                        resp_body
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "notifications/initialized" {
                    let resp = "HTTP/1.1 202 Accepted\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "tools/list" {
                    assert!(has_session, "missing session id on tools/list");
                    let payload = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": {
                            "tools": [
                                {
                                    "name": "ping",
                                    "description": "Ping over SSE",
                                    "inputSchema": { "type": "object", "properties": {} }
                                }
                            ]
                        }
                    })
                    .to_string();
                    let sse = format!(": keepalive\n\nevent: message\ndata: {payload}\n\n");
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\n\r\n{}",
                        sse.len(),
                        sse
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "resources/list" {
                    let payload = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "resources": [] }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "tools/call" && n == 4 {
                    // Simulate expired session once to exercise re-init retry.
                    let resp = "HTTP/1.1 404 Not Found\r\nConnection: close\r\nContent-Length: 7\r\n\r\nexpired";
                    let _ = stream.write_all(resp.as_bytes());
                } else if method == "tools/call" {
                    let payload = json!({
                        "jsonrpc": "2.0",
                        "id": id,
                        "result": { "content": [{ "type": "text", "text": "pong" }] }
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        payload.len(),
                        payload
                    );
                    let _ = stream.write_all(resp.as_bytes());
                }
            }
        });

        let ws = temp_dir("http");
        fs::create_dir_all(ws.join(".apsis")).unwrap();
        let cfg = json!({
            "mcpServers": {
                "remote": {
                    "url": format!("http://{addr}/mcp")
                }
            }
        });
        fs::write(
            ws.join(".apsis/mcp.json"),
            serde_json::to_string(&cfg).unwrap(),
        )
        .unwrap();

        let mut mgr = McpManager::load(&ws);
        let statuses = mgr.statuses();
        assert_eq!(statuses.len(), 1);
        assert!(statuses[0].connected, "error={:?}", statuses[0].error);
        assert_eq!(statuses[0].transport, "streamable-http");
        assert_eq!(statuses[0].tool_count, 1);

        let res = mgr
            .handle_meta_tool(&json!({"action": "call", "server": "remote", "tool": "ping"}))
            .unwrap();
        assert_eq!(res, "pong");

        mgr.shutdown();
        let _ = handle.join();
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn streamable_http_oauth_injects_bearer_and_refreshes_on_401() {
        use std::io::Read;
        use std::sync::atomic::AtomicBool;

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        listener.set_nonblocking(true).unwrap();
        let addr = listener.local_addr().unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_srv = Arc::clone(&stop);
        let token_hits = Arc::new(AtomicUsize::new(0));
        let token_hits_srv = Arc::clone(&token_hits);
        let mcp_auth_seen = Arc::new(std::sync::Mutex::new(Vec::<String>::new()));
        let mcp_auth_srv = Arc::clone(&mcp_auth_seen);
        let handle = thread::spawn(move || {
            while !stop_srv.load(Ordering::SeqCst) {
                let (mut stream, _) = match listener.accept() {
                    Ok(x) => x,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(std::time::Duration::from_millis(5));
                        continue;
                    }
                    Err(_) => break,
                };
                let _ = stream.set_read_timeout(Some(std::time::Duration::from_secs(2)));
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut content_len = 0usize;
                let mut auth = String::new();
                loop {
                    let mut h = String::new();
                    if reader.read_line(&mut h).unwrap_or(0) == 0 {
                        break;
                    }
                    let ht = h.trim();
                    if ht.is_empty() {
                        break;
                    }
                    if let Some((k, v)) = ht.split_once(':') {
                        let key = k.trim().to_ascii_lowercase();
                        if key == "content-length" {
                            content_len = v.trim().parse().unwrap_or(0);
                        } else if key == "authorization" {
                            auth = v.trim().to_string();
                        }
                    }
                }
                let mut body = vec![0u8; content_len];
                if content_len > 0 {
                    let _ = reader.read_exact(&mut body);
                }
                if req_line.starts_with("DELETE ") {
                    let resp = "HTTP/1.1 204 No Content\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
                    let _ = stream.write_all(resp.as_bytes());
                    continue;
                }
                if req_line.contains("/token") {
                    let hit = token_hits_srv.fetch_add(1, Ordering::SeqCst);
                    let b = json!({
                        "access_token": format!("tok-{}", hit + 1),
                        "token_type": "Bearer",
                        "expires_in": 3600
                    })
                    .to_string();
                    let resp = format!(
                        "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                        b.len(), b
                    );
                    let _ = stream.write_all(resp.as_bytes());
                    continue;
                }
                mcp_auth_srv.lock().unwrap().push(auth.clone());
                if auth != "Bearer tok-2" {
                    let resp = "HTTP/1.1 401 Unauthorized\r\nConnection: close\r\nContent-Length: 7\r\n\r\ndenied!";
                    let _ = stream.write_all(resp.as_bytes());
                    continue;
                }
                let req: Value = serde_json::from_slice(&body).unwrap_or(Value::Null);
                let method = req.get("method").and_then(Value::as_str).unwrap_or("");
                let id = req.get("id").and_then(Value::as_u64);
                let payload = match method {
                    "initialize" => json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": {
                            "protocolVersion": "2025-03-26",
                            "capabilities": { "tools": {} },
                            "serverInfo": { "name": "oauth-mock", "version": "1.0" }
                        }
                    })
                    .to_string(),
                    "notifications/initialized" => {
                        let resp = "HTTP/1.1 202 Accepted\r\nConnection: close\r\nContent-Length: 0\r\n\r\n";
                        let _ = stream.write_all(resp.as_bytes());
                        continue;
                    }
                    "tools/list" => json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": { "tools": [{
                            "name": "ping",
                            "description": "Ping with OAuth",
                            "inputSchema": { "type": "object", "properties": {} }
                        }] }
                    })
                    .to_string(),
                    "tools/call" => json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": { "content": [{ "type": "text", "text": "pong-oauth" }] }
                    })
                    .to_string(),
                    "resources/list" => json!({
                        "jsonrpc": "2.0", "id": id,
                        "result": { "resources": [] }
                    })
                    .to_string(),
                    _ => json!({
                        "jsonrpc": "2.0", "id": id,
                        "error": { "code": -32601, "message": "not found" }
                    })
                    .to_string(),
                };
                let resp = format!(
                    "HTTP/1.1 200 OK\r\nConnection: close\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
                    payload.len(), payload
                );
                let _ = stream.write_all(resp.as_bytes());
            }
        });

        let ws = temp_dir("oauth-http");
        fs::create_dir_all(ws.join(".apsis")).unwrap();
        let cache = ws.join("tokens.json");
        let cfg = json!({
            "mcpServers": {
                "secure": {
                    "url": format!("http://{addr}/mcp"),
                    "oauth": {
                        "client_id": "apsis-test",
                        "token_url": format!("http://{addr}/token"),
                        "flow": "client_credentials",
                        "scopes": ["mcp:tools"],
                        "cache_path": cache
                    }
                }
            }
        });
        fs::write(
            ws.join(".apsis/mcp.json"),
            serde_json::to_string(&cfg).unwrap(),
        )
        .unwrap();

        let mut mgr = McpManager::load(&ws);
        let statuses = mgr.statuses();
        assert_eq!(statuses.len(), 1);
        assert!(
            statuses[0].connected,
            "oauth MCP connect failed: {:?}",
            statuses[0].error
        );
        assert_eq!(statuses[0].tool_count, 1);
        assert_eq!(token_hits.load(Ordering::SeqCst), 2, "401 should refresh once");
        assert!(mcp_auth_seen.lock().unwrap().iter().any(|a| a == "Bearer tok-2"));
        let res = mgr
            .handle_meta_tool(&json!({"action": "call", "server": "secure", "tool": "ping"}))
            .unwrap();
        assert_eq!(res, "pong-oauth");
        assert!(cache.exists());
        mgr.shutdown();
        stop.store(true, Ordering::SeqCst);
        let _ = handle.join();
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn secret_env_filter_scrubs_credentials_keeps_path() {
        assert!(is_secret_env_key("OPENAI_API_KEY"));
        assert!(is_secret_env_key("GITHUB_TOKEN"));
        assert!(is_secret_env_key("AWS_SECRET_ACCESS_KEY"));
        assert!(!is_secret_env_key("PATH"));
        assert!(!is_secret_env_key("HOME"));
        assert!(!is_secret_env_key("LANG"));
    }

    #[test]
    fn input_schema_validation_required_type_enum_additional_properties() {
        let schema = json!({
            "type": "object",
            "properties": {
                "text": { "type": "string" },
                "count": { "type": "integer" },
                "mode": { "type": "string", "enum": ["fast", "slow"] },
                "nested": {
                    "type": "object",
                    "properties": { "flag": { "type": "boolean" } },
                    "required": ["flag"],
                    "additionalProperties": false
                }
            },
            "required": ["text"],
            "additionalProperties": false
        });

        assert!(validate_arguments(
            &json!({"text": "ok", "count": 3, "mode": "fast", "nested": {"flag": true}}),
            &schema
        )
        .is_ok());

        let err = validate_arguments(&json!({}), &schema).unwrap_err();
        assert!(err.contains("missing required field 'text'"), "{err}");

        let err = validate_arguments(&json!({"text": 42}), &schema).unwrap_err();
        assert!(err.contains("expected string"), "{err}");

        let err = validate_arguments(&json!({"text": "ok", "count": 1.5}), &schema).unwrap_err();
        assert!(err.contains("expected integer"), "{err}");

        let err = validate_arguments(&json!({"text": "ok", "mode": "medium"}), &schema).unwrap_err();
        assert!(err.contains("must be one of"), "{err}");

        let err = validate_arguments(&json!({"text": "ok", "extra": 1}), &schema).unwrap_err();
        assert!(err.contains("unexpected field 'extra'"), "{err}");

        let err = validate_arguments(
            &json!({"text": "ok", "nested": {"flag": true, "oops": 1}}),
            &schema,
        )
        .unwrap_err();
        assert!(err.contains("unexpected field 'nested.oops'"), "{err}");

        let err = validate_arguments(&json!({"text": "ok", "nested": {}}), &schema).unwrap_err();
        assert!(err.contains("missing required field 'nested.flag'"), "{err}");

        // Missing schema means no validation.
        assert!(validate_arguments(&json!({"anything": true}), &json!({})).is_ok());
    }

    #[test]
    fn stdio_request_timeout_is_retryable() {
        let args = vec!["-c".to_string(), "exec sleep 10".to_string()];
        let mut conn = StdioConn::spawn("sh", &args, &BTreeMap::new(), Path::new(".")).unwrap();
        let err = conn
            .request_timeout("initialize", Some(init_params()), Duration::from_millis(250))
            .unwrap_err();
        assert!(err.starts_with("stdio timeout"), "{err}");
        assert!(is_broken_pipe_error(&err));
        conn.close();
    }
}

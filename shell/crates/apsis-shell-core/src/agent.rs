//! Core Apsis agent runtime: step loop, KV-cache invariants, tool scheduling,
//! permission enforcement, repeat-tool loop guard, slash commands, and subagent bridge.

use crate::cache_guard::{
    context_breakdown_from_messages, estimate_message_tokens, estimate_tokens, sha256_hex,
    CacheGuard,
};
use crate::compaction::{compact_session, should_auto_compact};
use crate::config::Config;
use crate::custom::{commands_catalog, find_agent, find_command};
use crate::engine_client::{ChatRequest, EngineClient, EngineError, PrefillSample, StreamCallbacks};
use crate::hooks::{HookOutcome, HookPermission, HookRunner};
use crate::mcp::{McpManager, McpServerStatus};
use crate::permissions::{load_saved_rules, Decision, PermissionGuard, PermissionRule, RuleEffect};
use crate::prompt::{canonical_tools_json, format_initial_context, STATIC_SYSTEM_PROMPT};
use crate::session::SessionStore;
use crate::skills::{SkillEntry, SkillRegistry};
use crate::spill::floor_char_boundary;
use crate::subagent::{SubagentManager, SubagentRunner, SubagentSummary};
use crate::tools::{
    classify_concurrency, ExternalToolHandler, ToolConcurrency, ToolContext, ToolOutput,
    ToolRegistry,
};
use crate::types::{
    AgentEvent, AgentMode, ApprovalPolicy, CacheAudit, ChatMessage, ContextBreakdown, Effort,
    FileSnapshot, Role, SandboxMode, SessionEventKind, StepMetric, TodoItem, ToolCall,
};
use anyhow::{bail, Result};
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::str::FromStr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex, RwLock};
use std::thread;
use std::time::{Duration, Instant};

const MAX_STEPS: usize = 64;
const MAX_GOAL_ROUNDS: usize = 6;
const MAX_SUBAGENT_STEPS: usize = 16;
const MAX_PROJECT_INSTRUCTIONS_BYTES: usize = 8 * 1024;
const APPROVAL_POLL_MS: u64 = 50;
const GIT_BRANCH_TIMEOUT: Duration = Duration::from_millis(500);
const LOOP_GUARD_THRESHOLDS: [usize; 3] = [3, 5, 8];
const TOOL_PROGRESS_INTERVAL: Duration = Duration::from_millis(55);

fn extract_json_string_field(raw: &str, key: &str) -> Option<String> {
    let needle = format!("\"{key}\"");
    let mut search_from = 0usize;
    while let Some(rel) = raw[search_from..].find(&needle) {
        let pos = search_from + rel;
        search_from = pos + needle.len();
        let rest = &raw[search_from..];
        let trimmed = rest.trim_start();
        let Some(after_colon_raw) = trimmed.strip_prefix(':') else {
            continue;
        };
        let after_colon = after_colon_raw.trim_start();
        let Some(body) = after_colon.strip_prefix('"') else {
            continue;
        };
        let mut out = String::new();
        let mut chars = body.chars();
        while let Some(c) = chars.next() {
            match c {
                '"' => break,
                '\\' => match chars.next() {
                    Some('"') => out.push('"'),
                    Some('\\') => out.push('\\'),
                    Some('/') => out.push('/'),
                    Some('n') => out.push('\n'),
                    Some('r') => out.push('\r'),
                    Some('t') => out.push('\t'),
                    Some('u') => {
                        let hex: String = chars.by_ref().take(4).collect();
                        if let Ok(code) = u32::from_str_radix(&hex, 16) {
                            if let Some(ch) = char::from_u32(code) {
                                out.push(ch);
                            }
                        }
                    }
                    Some(other) => out.push(other),
                    None => break,
                },
                other => out.push(other),
            }
        }
        let cleaned = out.trim().to_string();
        if !cleaned.is_empty() {
            return Some(cleaned);
        }
    }
    None
}

fn extract_patch_path(raw: &str) -> Option<String> {
    for marker in [
        "*** Add File: ",
        "*** Update File: ",
        "*** Delete File: ",
        "*** Move to: ",
    ] {
        if let Some(pos) = raw.find(marker) {
            let tail = &raw[pos + marker.len()..];
            let mut end = tail.len();
            for (i, ch) in tail.char_indices() {
                if ch == '\\' || ch == '"' || ch == '\n' || ch == '\r' {
                    end = i;
                    break;
                }
            }
            let path = tail[..end].trim();
            if !path.is_empty() {
                return Some(path.to_string());
            }
        }
    }
    None
}

fn extract_stream_path(name: &str, raw_args: &str) -> String {
    if matches!(name, "patch" | "apply_patch") {
        return extract_patch_path(raw_args).unwrap_or_default();
    }
    for key in ["path", "file_path", "target_file", "filename"] {
        if let Some(v) = extract_json_string_field(raw_args, key) {
            return v;
        }
    }
    String::new()
}

const BUILTIN_COMMANDS: &[&str] = &[
    "help",
    "new",
    "clear",
    "compact",
    "prune",
    "plan",
    "build",
    "goal",
    "effort",
    "temp",
    "permission",
    "permissions",
    "autonomy",
    "mcp",
    "skills",
    "sessions",
    "resume",
    "fork",
    "undo",
    "rewind",
    "diff",
    "rename",
    "remember",
    "memory",
    "plugins",
    "init",
    "context",
    "doctor",
    "stats",
    "hooks",
    "tasks",
    "exit",
];

/// Bridges `mcp`, `skill`, and `agent` tool calls from `ToolRegistry` to the session's managers.
struct BridgeExternal {
    mcp: Arc<Mutex<McpManager>>,
    skills: Arc<RwLock<SkillRegistry>>,
    subagents: Arc<SubagentManager>,
    parent_session_id: Arc<RwLock<String>>,
    workspace: PathBuf,
    permissions: Arc<Mutex<PermissionGuard>>,
    temp_allow_rules: Arc<Mutex<Vec<PermissionRule>>>,
    hooks: Arc<HookRunner>,
}

/// Maps Claude-style tool names in skill `allowed-tools` frontmatter to shell tool names.
fn normalize_skill_tool_pattern(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if let Some(open) = trimmed.find('(') {
        let tool = trimmed[..open].trim();
        let rest = &trimmed[open..];
        let mapped = map_skill_tool_name(tool);
        return format!("{mapped}{rest}");
    }
    map_skill_tool_name(trimmed)
}

fn map_skill_tool_name(name: &str) -> String {
    match name.trim().to_ascii_lowercase().as_str() {
        "read" | "read_file" => "read".to_string(),
        "view_image" | "read_image" | "viewimage" => "view_image".to_string(),
        "write" | "write_file" => "write".to_string(),
        "edit" | "multiedit" | "str_replace" => "edit".to_string(),
        "patch" | "apply_patch" => "patch".to_string(),
        "bash" | "shell" | "terminal" => "bash".to_string(),
        "run_code" | "code_mode" | "codemode" | "ptc" | "run_js" => "run_code".to_string(),
        "cua" | "computer_use" | "computeruse" => "cua".to_string(),
        "workflow" | "workflows" => "workflow".to_string(),
        "lsp" | "language_server" | "languageserver" => "lsp".to_string(),
        "grep" | "glob" | "search" => "grep".to_string(),
        "webfetch" | "web_fetch" | "fetch" => "web_fetch".to_string(),
        "websearch" | "web_search" => "web_search".to_string(),
        "todowrite" | "todo" => "todo".to_string(),
        "agent" | "subagent" => "agent".to_string(),
        "task" => "task".to_string(),
        "askuserquestion" | "ask_user_question" | "question" => "question".to_string(),
        "skill" => "skill".to_string(),
        "mcp" => "mcp".to_string(),
        "job" => "job".to_string(),
        other => other.to_string(),
    }
}

/// Adds temporary Allow rules (from skill `allowed-tools`) to the shared permission guard.
fn add_temp_allow_rules(
    permissions: &Arc<Mutex<PermissionGuard>>,
    temp: &Arc<Mutex<Vec<PermissionRule>>>,
    patterns: &[String],
) {
    if patterns.is_empty() {
        return;
    }
    let parsed: Vec<PermissionRule> = patterns
        .iter()
        .map(|p| normalize_skill_tool_pattern(p))
        .filter(|p| !p.is_empty())
        .filter_map(|p| PermissionRule::parse(RuleEffect::Allow, &p))
        .collect();
    if parsed.is_empty() {
        return;
    }
    let mut guard = permissions.lock().expect("lock permissions");
    let mut existing: Vec<PermissionRule> = guard.rules().to_vec();
    let mut added: Vec<PermissionRule> = Vec::new();
    for rule in parsed {
        if existing.iter().any(|r| r == &rule) || added.iter().any(|r| r == &rule) {
            continue;
        }
        // Do not shadow an explicit deny/ask rule with a skill allow rule.
        added.push(rule);
    }
    if !added.is_empty() {
        guard.add_rules(added.clone());
        existing.extend(added.iter().cloned());
        temp.lock()
            .expect("lock temp allow rules")
            .extend(added);
    }
}

impl ExternalToolHandler for BridgeExternal {
    fn call(&self, tool: &str, args: &Value, _ctx: &ToolContext) -> ToolOutput {
        match tool {
            "mcp" => {
                let mut mgr = self.mcp.lock().expect("lock mcp manager");
                match mgr.handle_meta_tool(args) {
                    Ok(out) => ToolOutput::ok(out),
                    Err(err) => ToolOutput::err(err),
                }
            }
            "skill" => {
                let mut reg = self.skills.write().expect("write skill registry");
                reg.reload();
                let outcome = reg.handle_tool(args);
                let action = args.get("action").and_then(Value::as_str);
                let is_load = action == Some("load")
                    || (action.is_none() && args.get("name").and_then(Value::as_str).is_some());
                if outcome.is_ok() && is_load {
                    if let Some(name) = args.get("name").and_then(Value::as_str) {
                        let allowed = reg.allowed_tools_for(name);
                        add_temp_allow_rules(&self.permissions, &self.temp_allow_rules, &allowed);
                    }
                }
                match outcome {
                    Ok(out) => ToolOutput::ok(out),
                    Err(err) => ToolOutput::err(err),
                }
            }
            "agent" => {
                let parent_id = self
                    .parent_session_id
                    .read()
                    .expect("read parent_session_id")
                    .clone();
                let mut effective = args.clone();
                let agent_name = effective
                    .get("agent")
                    .or_else(|| effective.get("subagent_type"))
                    .and_then(Value::as_str)
                    .map(ToOwned::to_owned);
                if let Some(agent_name) = agent_name {
                    if let Some(ca) = find_agent(&self.workspace, &agent_name) {
                        let field = if effective.get("prompt").is_some() { "prompt" } else { "task" };
                        if let Some(prompt) = effective.get(field).and_then(Value::as_str) {
                            let combined = if ca.body.trim().is_empty() {
                                prompt.to_string()
                            } else {
                                format!("{}\n\n{}", ca.body.trim(), prompt)
                            };
                            effective[field] = json!(combined);
                        }
                    }
                }
                let action = effective
                    .get("action")
                    .and_then(Value::as_str)
                    .unwrap_or("spawn");
                let is_spawn = !matches!(action, "send" | "wait" | "list" | "cancel");
                let agent_label = effective
                    .get("name")
                    .or_else(|| effective.get("agent"))
                    .or_else(|| effective.get("subagent_type"))
                    .and_then(Value::as_str)
                    .unwrap_or("subagent")
                    .to_string();
                if is_spawn && self.hooks.has_hooks("SubagentStart") {
                    let prompt = effective
                        .get("prompt")
                        .or_else(|| effective.get("task"))
                        .and_then(Value::as_str)
                        .unwrap_or("");
                    let payload = json!({
                        "hookEventName": "SubagentStart",
                        "hook_event_name": "SubagentStart",
                        "session_id": parent_id,
                        "sessionId": parent_id,
                        "cwd": self.workspace.display().to_string(),
                        "agent_name": agent_label,
                        "name": agent_label,
                        "agent_type": agent_label,
                        "prompt": prompt,
                    });
                    let out = self.hooks.run("SubagentStart", &payload);
                    if out.blocked || out.permission == Some(HookPermission::Deny) {
                        let why = out
                            .block_reason
                            .or(out.permission_reason)
                            .unwrap_or_else(|| "blocked by SubagentStart hook".to_string());
                        return ToolOutput::err(format!("subagent start blocked by hook: {why}"));
                    }
                }
                let result = self.subagents.handle_tool(&effective, &parent_id);
                if is_spawn && self.hooks.has_hooks("SubagentStop") {
                    let (status, output) = match &result {
                        Ok(out) => ("ok", out.chars().take(2000).collect::<String>()),
                        Err(err) => ("error", format!("error: {err}")),
                    };
                    let payload = json!({
                        "hookEventName": "SubagentStop",
                        "hook_event_name": "SubagentStop",
                        "session_id": parent_id,
                        "sessionId": parent_id,
                        "cwd": self.workspace.display().to_string(),
                        "agent_name": agent_label,
                        "name": agent_label,
                        "agent_type": agent_label,
                        "status": status,
                        "output": output,
                    });
                    let _ = self.hooks.run("SubagentStop", &payload);
                }
                match result {
                    Ok(out) => ToolOutput::ok(out),
                    Err(err) => ToolOutput::err(err),
                }
            }
            other => ToolOutput::err(format!("unsupported external tool '{other}'")),
        }
    }
}

/// Executes subagent tasks using either a dedicated secondary engine or serialized local calls
/// sharing the immutable `base` KV-cache prefix.
struct LocalSubagentRunner {
    config: Config,
    workspace: PathBuf,
    engine_url: String,
    effort: Effort,
    temperature: f32,
    tools: Arc<ToolRegistry>,
    permissions: Arc<Mutex<PermissionGuard>>,
}

impl SubagentRunner for LocalSubagentRunner {
    fn run_task(
        &self,
        name: &str,
        prompt: &str,
        forked_from: Option<&str>,
        cancel: Arc<AtomicBool>,
    ) -> Result<(String, Option<String>), String> {
        let mut store = if let Some(parent_id) = forked_from {
            let parent = SessionStore::open(&self.config.sessions_dir, parent_id)
                .map_err(|e| format!("failed to open parent session '{parent_id}': {e}"))?;
            parent
                .fork(&self.config.sessions_dir, None)
                .map_err(|e| format!("failed to fork session '{parent_id}': {e}"))?
        } else {
            SessionStore::create(
                &self.config.sessions_dir,
                &self.workspace,
                &self.config.model,
                self.effort,
                Some(&format!("subagent:{name}")),
            )
            .map_err(|e| format!("failed to create subagent session: {e}"))?
        };

        let sub_id = store.id().to_string();
        store
            .append(SessionEventKind::MessageAdded {
                message: ChatMessage::user(prompt.to_string()),
                transient_context: false,
            })
            .map_err(|e| format!("failed to record subagent prompt: {e}"))?;

        let client = EngineClient::new(self.engine_url.clone());
        let tools_json = canonical_tools_json();
        let mut cache_guard = CacheGuard::new(self.effort, STATIC_SYSTEM_PROMPT, &tools_json);
        let mut final_text = String::new();

        for step_index in 0..MAX_SUBAGENT_STEPS {
            if cancel.load(Ordering::Relaxed) {
                return Err("subagent cancelled".to_string());
            }

            let messages = store.derive_messages(STATIC_SYSTEM_PROMPT);
            let req = ChatRequest {
                model: self.config.model.clone(),
                messages: messages.clone(),
                tools_json: tools_json.clone(),
                reasoning_effort: self.effort,
                temperature: self.temperature,
                max_tokens: self.config.max_tokens,
                stream: true,
            };
            let mut callbacks = StreamCallbacks {
                on_reasoning: &mut |_| {},
                on_content: &mut |_| {},
                on_tool_call: &mut |_, _| {},
                on_tool_progress: &mut |_, _, _, _, _| {},
                on_prefill_progress: &mut |_| {},
            };
            let resp = client
                .chat_stream(&req, &cancel, &mut callbacks)
                .map_err(|e| e.to_string())?;

            let audit = cache_guard.record_and_audit(
                self.effort,
                STATIC_SYSTEM_PROMPT,
                &tools_json,
                &messages,
                &resp.usage,
            );
            store
                .append(SessionEventKind::AssistantTurn {
                    message: resp.message.clone(),
                    finish_reason: resp.finish_reason.clone(),
                    usage: resp.usage.clone(),
                    ttft_ms: resp.ttft_ms,
                    decode_ms: resp.decode_ms,
                    decode_tok_s: resp.decode_tok_s,
                    cache_audit: audit,
                    step_index,
                })
                .map_err(|e| format!("failed to record subagent turn: {e}"))?;

            if let Some(c) = resp.message.content.as_deref() {
                if !c.trim().is_empty() {
                    final_text = c.to_string();
                }
            }

            if resp.message.tool_calls.is_empty() {
                return Ok((final_text, Some(sub_id)));
            }

            for call in &resp.message.tool_calls {
                let args: Value =
                    serde_json::from_str(&call.arguments).unwrap_or_else(|_| Value::Object(Map::new()));
                let started = Instant::now();
                let decision = {
                    let guard = self.permissions.lock().expect("lock permissions");
                    guard.check(&call.name, &args, false)
                };
                let output = match decision {
                    Decision::Allow => {
                        let ctx = ToolContext {
                            workspace: self.workspace.clone(),
                            session_dir: store.dir().to_path_buf(),
                            seq: store.last_seq() + 1,
                            read_default_lines: self.config.read_default_lines,
                            read_max_bytes: self.config.read_max_bytes,
                            spill_max_bytes: self.config.spill_max_bytes,
                            bash_timeout_ms: self.config.bash_timeout_ms,
                            cancel: Arc::clone(&cancel),
                        };
                        self.tools.execute(&call.name, &args, &ctx)
                    }
                    Decision::Ask { summary, .. } => {
                        ToolOutput::err(format!("subagent denied action requiring approval: {summary}"))
                    }
                    Decision::Deny { reason } => ToolOutput::err(reason),
                };
                let duration_ms = started.elapsed().as_secs_f64() * 1000.0;
                store
                    .append(SessionEventKind::ToolCalled { call: call.clone() })
                    .map_err(|e| format!("failed to record subagent tool call: {e}"))?;
                store
                    .append(SessionEventKind::ToolCompleted {
                        call_id: call.id.clone(),
                        name: call.name.clone(),
                        output: output.content,
                        is_error: output.is_error,
                        duration_ms,
                        meta: output.meta,
                    })
                    .map_err(|e| format!("failed to record subagent tool result: {e}"))?;
            }
        }

        Ok((final_text, Some(sub_id)))
    }
}

/// Tracks consecutive identical `(tool_name, canonical_sorted_args)` hashes to catch stuck loops.
#[derive(Debug, Default)]
struct RepeatLoopGuard {
    last_hash: Option<String>,
    last_tool: Option<String>,
    count: usize,
}

impl RepeatLoopGuard {
    fn reset(&mut self) {
        self.last_hash = None;
        self.last_tool = None;
        self.count = 0;
    }

    /// Record a tool invocation and optionally return a `<system-reminder>` warning.
    fn record(&mut self, tool_name: &str, args: &Value) -> Option<String> {
        if tool_name == "todo" {
            return None;
        }
        if is_loop_reset_tool(tool_name, args) {
            self.reset();
            return None;
        }

        let hash = canonical_call_hash(tool_name, args);
        if self.last_hash.as_deref() == Some(hash.as_str()) {
            self.count += 1;
        } else {
            self.last_hash = Some(hash);
            self.last_tool = Some(tool_name.to_string());
            self.count = 1;
        }

        if LOOP_GUARD_THRESHOLDS.contains(&self.count) {
            Some(format!(
                "<system-reminder>\nYou have called `{tool_name}` with identical arguments {} consecutive times. Stop repeating the exact same call; inspect the previous output, change strategy/arguments, or report the blocker clearly.\n</system-reminder>",
                self.count
            ))
        } else {
            None
        }
    }
}

fn is_loop_reset_tool(tool_name: &str, args: &Value) -> bool {
    match (tool_name, args.get("action").and_then(Value::as_str)) {
        ("job", Some("output")) | ("agent", Some("wait")) => true,
        _ => false,
    }
}

fn canonical_call_hash(tool_name: &str, args: &Value) -> String {
    let sorted = deep_sort_json(args);
    let payload = format!("{tool_name}\0{}", serde_json::to_string(&sorted).unwrap_or_default());
    sha256_hex(&payload)
}

fn deep_sort_json(value: &Value) -> Value {
    match value {
        Value::Object(map) => {
            let sorted: BTreeMap<String, Value> = map
                .iter()
                .map(|(k, v)| (k.clone(), deep_sort_json(v)))
                .collect();
            let mut out = Map::with_capacity(sorted.len());
            for (k, v) in sorted {
                out.insert(k, v);
            }
            Value::Object(out)
        }
        Value::Array(items) => Value::Array(items.iter().map(deep_sort_json).collect()),
        other => other.clone(),
    }
}

struct ToolOutcome {
    call: ToolCall,
    output: ToolOutput,
    duration_ms: f64,
}

/// Interactive agent session orchestrating engine streaming, KV-cache guarding,
/// tool execution, permissions, compaction, skills, MCP, subagents, and session persistence.
pub struct AgentSession {
    config: Config,
    workspace: PathBuf,
    session: SessionStore,
    client: EngineClient,
    cache_guard: CacheGuard,
    tools: Arc<ToolRegistry>,
    permissions: Arc<Mutex<PermissionGuard>>,
    mcp: Arc<Mutex<McpManager>>,
    skills: Arc<RwLock<SkillRegistry>>,
    subagents: Arc<SubagentManager>,
    mode: AgentMode,
    goal: Option<String>,
    effort: Effort,
    temperature: f32,
    listeners: Mutex<Vec<mpsc::Sender<AgentEvent>>>,
    pending_approvals: Arc<Mutex<HashMap<String, mpsc::Sender<bool>>>>,
    pending_approval_meta: Arc<Mutex<HashMap<String, (String, Value)>>>,
    pending_approval_feedback: Arc<Mutex<HashMap<String, String>>>,
    pending_questions: Arc<Mutex<HashMap<String, mpsc::Sender<Value>>>>,
    temp_allow_rules: Arc<Mutex<Vec<PermissionRule>>>,
    hooks: Arc<HookRunner>,
    hooks_session_started: bool,
    steer_queue: Arc<Mutex<VecDeque<String>>>,
    cancel: Arc<AtomicBool>,
    parent_session_id: Arc<RwLock<String>>,
    last_cache_audit: Option<CacheAudit>,
    pending_mode_reminder: Option<String>,
    pending_workspace_notice: Option<String>,
    loop_guard: RepeatLoopGuard,
    auto_memory: bool,
    next_turn_id: u64,
}

impl AgentSession {
    /// Construct a new `AgentSession` bound to `workspace` and `session`.
    pub fn new(config: Config, workspace: PathBuf, session: SessionStore) -> Self {
        let auto_memory = config.auto_memory;
        if auto_memory {
            let _ = crate::memory::auto_maintain(&workspace);
        }
        let effort = session.meta().effort;
        let temperature = config.temperature;
        let (mode, goal) = session.current_mode();
        let (sandbox, policy) = session
            .current_permissions()
            .unwrap_or((config.sandbox_mode, config.approval_policy));
        let next_turn_id = session.latest_turn_id() + 1;
        let parent_session_id = Arc::new(RwLock::new(session.id().to_string()));

        let client = EngineClient::new(config.engine_url.clone());
        let tools_json = canonical_tools_json();
        let cache_guard = CacheGuard::new(effort, STATIC_SYSTEM_PROMPT, &tools_json);
        let permissions = Arc::new(Mutex::new({
            let mut guard = PermissionGuard::new(sandbox, policy, workspace.clone());
            guard.set_rules(config.permission_rules.to_rules());
            guard.add_rules(load_saved_rules(&workspace));
            guard.set_auto_classifier(config.auto_classifier);
            guard
        }));
        let mcp = Arc::new(Mutex::new(McpManager::load(&workspace)));
        let skills = Arc::new(RwLock::new(SkillRegistry::discover_with(
            &workspace,
            &config.skills_dirs,
            config.skills_include_home_agents,
        )));

        let subagent_tools = Arc::new(ToolRegistry::new().with_lsp_config(config.lsp.clone()));
        let secondary_url = config.secondary_engine_url.clone();
        let has_secondary = secondary_url.is_some();
        let mut subagent_mgr = SubagentManager::new(has_secondary);
        subagent_mgr.set_runner(Arc::new(LocalSubagentRunner {
            config: config.clone(),
            workspace: workspace.clone(),
            engine_url: secondary_url.unwrap_or_else(|| config.engine_url.clone()),
            effort,
            temperature,
            tools: subagent_tools,
            permissions: Arc::clone(&permissions),
        }));
        let subagents = Arc::new(subagent_mgr);

        let temp_allow_rules: Arc<Mutex<Vec<PermissionRule>>> = Arc::new(Mutex::new(Vec::new()));
        let hooks = Arc::new(HookRunner::load(&workspace));
        let bridge = Arc::new(BridgeExternal {
            mcp: Arc::clone(&mcp),
            skills: Arc::clone(&skills),
            subagents: Arc::clone(&subagents),
            parent_session_id: Arc::clone(&parent_session_id),
            workspace: workspace.clone(),
            permissions: Arc::clone(&permissions),
            temp_allow_rules: Arc::clone(&temp_allow_rules),
            hooks: Arc::clone(&hooks),
        });
        let tools = Arc::new(
            ToolRegistry::new()
                .with_lsp_config(config.lsp.clone())
                .with_external(bridge),
        );

        Self {
            config,
            workspace,
            session,
            client,
            cache_guard,
            tools,
            permissions,
            mcp,
            skills,
            subagents,
            mode,
            goal,
            effort,
            temperature,
            listeners: Mutex::new(Vec::new()),
            pending_approvals: Arc::new(Mutex::new(HashMap::new())),
            pending_approval_meta: Arc::new(Mutex::new(HashMap::new())),
            pending_approval_feedback: Arc::new(Mutex::new(HashMap::new())),
            pending_questions: Arc::new(Mutex::new(HashMap::new())),
            temp_allow_rules,
            hooks,
            hooks_session_started: false,
            steer_queue: Arc::new(Mutex::new(VecDeque::new())),
            cancel: Arc::new(AtomicBool::new(false)),
            parent_session_id,
            last_cache_audit: None,
            pending_mode_reminder: None,
            pending_workspace_notice: None,
            loop_guard: RepeatLoopGuard::default(),
            auto_memory,
            next_turn_id,
        }
    }

    pub fn subscribe(&mut self) -> mpsc::Receiver<AgentEvent> {
        let (tx, rx) = mpsc::channel();
        self.add_listener(tx);
        rx
    }

    pub fn add_listener(&mut self, tx: mpsc::Sender<AgentEvent>) {
        self.listeners.lock().expect("lock listeners").push(tx);
    }

    pub fn emit(&self, ev: AgentEvent) {
        let mut listeners = self.listeners.lock().expect("lock listeners");
        listeners.retain(|tx| tx.send(ev.clone()).is_ok());
    }

    pub fn cancel_handle(&self) -> Arc<AtomicBool> {
        Arc::clone(&self.cancel)
    }

    /// Shared queue used by the daemon/GUI to steer an active turn while it is running.
    pub fn steer_handle(&self) -> Arc<Mutex<VecDeque<String>>> {
        Arc::clone(&self.steer_queue)
    }

    /// Queue a mid-turn steering message. The next model step (or the end of the current
    /// assistant step when it has no tool calls) appends it as a user message.
    pub fn steer(&self, text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        match self.steer_queue.lock() {
            Ok(mut q) => {
                q.push_back(trimmed.to_string());
                true
            }
            Err(_) => false,
        }
    }

    pub fn approval_handle(&self) -> Arc<Mutex<HashMap<String, mpsc::Sender<bool>>>> {
        Arc::clone(&self.pending_approvals)
    }

    pub fn permissions_handle(&self) -> Arc<Mutex<PermissionGuard>> {
        Arc::clone(&self.permissions)
    }

    pub fn approval_meta_handle(&self) -> Arc<Mutex<HashMap<String, (String, Value)>>> {
        Arc::clone(&self.pending_approval_meta)
    }

    pub fn approval_feedback_handle(&self) -> Arc<Mutex<HashMap<String, String>>> {
        Arc::clone(&self.pending_approval_feedback)
    }

    pub fn question_handle(&self) -> Arc<Mutex<HashMap<String, mpsc::Sender<Value>>>> {
        Arc::clone(&self.pending_questions)
    }

    /// Delivers the user's answer to a pending `question` tool call. Returns true if found.
    pub fn resolve_question(&self, request_id: &str, answer: Value) -> bool {
        let sender = self
            .pending_questions
            .lock()
            .expect("lock pending_questions")
            .remove(request_id);
        match sender {
            Some(tx) => tx.send(answer).is_ok(),
            None => false,
        }
    }

    pub fn workspace_path(&self) -> &Path {
        &self.workspace
    }

    /// Rebinds this session to a new working directory. Refreshes workspace-scoped
    /// permissions, MCP servers, skills, hooks and tool bridges while preserving history.
    pub fn set_workspace(&mut self, workspace: &Path) -> Result<()> {
        let ws = workspace
            .canonicalize()
            .unwrap_or_else(|_| workspace.to_path_buf());
        if !ws.is_dir() {
            bail!("workspace is not a directory: {}", ws.display());
        }
        if ws == self.workspace {
            return Ok(());
        }
        self.session.set_cwd(&ws)?;
        self.workspace = ws.clone();
        {
            let mut guard = self.permissions.lock().expect("lock permissions");
            guard.set_workspace(&ws);
            guard.add_rules(load_saved_rules(&ws));
        }
        {
            let mut mgr = self.mcp.lock().expect("lock mcp manager");
            *mgr = McpManager::load(&ws);
        }
        {
            let mut reg = self.skills.write().expect("write skill registry");
            *reg = SkillRegistry::discover_with(
                &ws,
                &self.config.skills_dirs,
                self.config.skills_include_home_agents,
            );
        }
        let hooks = Arc::new(HookRunner::load(&ws));
        let subagent_tools =
            Arc::new(ToolRegistry::new().with_lsp_config(self.config.lsp.clone()));
        let secondary_url = self.config.secondary_engine_url.clone();
        let mut subagent_mgr = SubagentManager::new(secondary_url.is_some());
        subagent_mgr.set_runner(Arc::new(LocalSubagentRunner {
            config: self.config.clone(),
            workspace: ws.clone(),
            engine_url: secondary_url.unwrap_or_else(|| self.config.engine_url.clone()),
            effort: self.effort,
            temperature: self.temperature,
            tools: subagent_tools,
            permissions: Arc::clone(&self.permissions),
        }));
        let subagents = Arc::new(subagent_mgr);
        let bridge = Arc::new(BridgeExternal {
            mcp: Arc::clone(&self.mcp),
            skills: Arc::clone(&self.skills),
            subagents: Arc::clone(&subagents),
            parent_session_id: Arc::clone(&self.parent_session_id),
            workspace: ws.clone(),
            permissions: Arc::clone(&self.permissions),
            temp_allow_rules: Arc::clone(&self.temp_allow_rules),
            hooks: Arc::clone(&hooks),
        });
        self.tools = Arc::new(
            ToolRegistry::new()
                .with_lsp_config(self.config.lsp.clone())
                .with_external(bridge),
        );
        self.subagents = subagents;
        self.hooks = hooks;
        self.hooks_session_started = false;
        let mut notice = String::from("<system-reminder>\n");
        notice.push_str(&format!(
            "Workspace changed. The working directory is now: {}\n",
            ws.display()
        ));
        if let Some(branch) = detect_git_branch(&ws) {
            notice.push_str(&format!("git_branch: {branch}\n"));
        }
        notice.push_str("Resolve relative paths and shell commands from this directory.\n</system-reminder>");
        self.pending_workspace_notice = Some(notice);
        Ok(())
    }

    fn has_pending_steers(&self) -> bool {
        self.steer_queue
            .lock()
            .map(|q| !q.is_empty())
            .unwrap_or(false)
    }

    /// Drain steering messages queued while the turn was running and append them to
    /// the durable session history as user messages (so they survive reload/undo).
    fn apply_pending_steers(&mut self) -> Result<usize> {
        let items: Vec<String> = {
            let mut q = self.steer_queue.lock().expect("lock steer queue");
            q.drain(..).collect()
        };
        let n = items.len();
        for text in items {
            self.session.append(SessionEventKind::MessageAdded {
                message: ChatMessage::user(text.clone()),
                transient_context: false,
            })?;
            self.emit(AgentEvent::Notice {
                level: "info".to_string(),
                text: format!("Steer: {text}"),
            });
        }
        Ok(n)
    }

    /// Runs a hook event with the common Apsis payload fields merged with `fields`.
    fn run_hooks(&self, event: &str, fields: Vec<(&str, Value)>) -> HookOutcome {
        let mut map = Map::new();
        let session_id = self.session.id().to_string();
        let cwd = self.workspace.display().to_string();
        let transcript = self.session.dir().join("session.jsonl").display().to_string();
        let mode = self.mode.as_str().to_string();
        // Emit both Claude Code snake_case fields and Apsis camelCase aliases.
        map.insert("hookEventName".to_string(), Value::String(event.to_string()));
        map.insert("hook_event_name".to_string(), Value::String(event.to_string()));
        map.insert("sessionId".to_string(), Value::String(session_id.clone()));
        map.insert("session_id".to_string(), Value::String(session_id));
        map.insert("cwd".to_string(), Value::String(cwd));
        map.insert("transcript_path".to_string(), Value::String(transcript));
        map.insert("permissionMode".to_string(), Value::String(mode.clone()));
        map.insert("permission_mode".to_string(), Value::String(mode));
        map.insert(
            "effort".to_string(),
            json!({ "level": self.effort.to_string() }),
        );
        for (k, v) in fields {
            map.insert(k.to_string(), v);
        }
        self.hooks.run(event, &Value::Object(map))
    }

    fn notify_hooks(
        &self,
        notification_type: &str,
        title: &str,
        message: &str,
        extra: Option<(&str, Value)>,
    ) {
        if !self.hooks.has_hooks("Notification") {
            return;
        }
        let mut fields: Vec<(&str, Value)> = vec![
            ("message", json!(message)),
            ("title", json!(title)),
            ("notification_type", json!(notification_type)),
            ("notificationType", json!(notification_type)),
        ];
        if let Some((k, v)) = extra {
            fields.push((k, v));
        }
        let out = self.run_hooks("Notification", fields);
        self.emit_hook_warnings(&out);
    }

    fn emit_hook_warnings(&self, outcome: &HookOutcome) {
        for warning in &outcome.warnings {
            self.emit_notice("warn", format!("hook: {warning}"));
        }
    }

    pub fn cancel(&self) {
        self.cancel.store(true, Ordering::Relaxed);
    }

    pub fn resolve_approval(&self, request_id: &str, approved: bool) -> bool {
        self.resolve_approval_with_feedback(request_id, approved, "")
    }

    /// Resolve a pending approval, optionally carrying user feedback for a denial.
    /// Feedback is appended to the tool error shown to the model on the next step.
    pub fn resolve_approval_with_feedback(
        &self,
        request_id: &str,
        approved: bool,
        feedback: &str,
    ) -> bool {
        let sender = self
            .pending_approvals
            .lock()
            .expect("lock pending_approvals")
            .remove(request_id);
        match sender {
            Some(tx) => {
                if !approved && !feedback.trim().is_empty() {
                    self.pending_approval_feedback
                        .lock()
                        .expect("lock approval_feedback")
                        .insert(request_id.to_string(), feedback.trim().to_string());
                }
                let sent = tx.send(approved).is_ok();
                self.emit(AgentEvent::ApprovalResolved {
                    request_id: request_id.to_string(),
                    approved,
                });
                sent
            }
            None => false,
        }
    }

    /// Path of the per-session editable plan artifact (`<session_dir>/plan.md`).
    pub fn plan_path(&self) -> PathBuf {
        self.session.dir().join("plan.md")
    }

    /// Persist the latest plan text to `<session_dir>/plan.md`.
    pub fn save_plan(&self, text: &str) -> std::io::Result<PathBuf> {
        let path = self.plan_path();
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent)?;
        }
        let body = text.trim();
        fs::write(&path, format!("{body}\n"))?;
        Ok(path)
    }

    /// Read the saved plan if present.
    pub fn load_plan(&self) -> Option<String> {
        fs::read_to_string(self.plan_path())
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
    }

    /// Run a user prompt (or built-in slash command) to completion.
    fn clear_temp_allow_rules(&mut self) {
        let mut temp = self.temp_allow_rules.lock().expect("lock temp allow rules");
        if temp.is_empty() {
            return;
        }
        let temp_rules: Vec<PermissionRule> = temp.drain(..).collect();
        let mut guard = self.permissions.lock().expect("lock permissions");
        let kept: Vec<PermissionRule> = guard
            .rules()
            .iter()
            .filter(|r| !temp_rules.contains(r))
            .cloned()
            .collect();
        guard.set_rules(kept);
    }

    pub fn run_prompt(&mut self, user_text: &str) -> Result<String> {
        self.clear_temp_allow_rules();
        let trimmed = user_text.trim();
        if is_builtin_slash_command(trimmed) {
            return self.run_command(trimmed);
        }
        if let Some(rest) = trimmed.strip_prefix('/') {
            let cmd = rest
                .split_once(char::is_whitespace)
                .map(|(c, _)| c)
                .unwrap_or(rest);
            if !cmd.is_empty() && find_command(&self.workspace, cmd).is_some() {
                return self.run_command(trimmed);
            }
        }

        self.cancel.store(false, Ordering::Relaxed);
        self.loop_guard.reset();

        let turn_id = self.next_turn_id;
        self.next_turn_id += 1;

        self.emit(AgentEvent::TurnStarted {
            turn_id,
            session_id: self.session.id().to_string(),
        });

        // SessionStart hook (once per AgentSession instance).
        let mut hook_context = String::new();
        if !self.hooks_session_started && self.hooks.has_hooks("SessionStart") {
            self.hooks_session_started = true;
            let out = self.run_hooks(
                "SessionStart",
                vec![("source", json!("startup")), ("model", json!(self.config.model))],
            );
            self.emit_hook_warnings(&out);
            if let Some(ctx) = out.additional_context {
                hook_context.push_str(&ctx);
                hook_context.push_str("\n\n");
            }
        }
        // UserPromptSubmit hooks: may block or add context.
        let mut effective_prompt = format!("{hook_context}{user_text}");
        if self.hooks.has_hooks("UserPromptSubmit") {
            let out = self.run_hooks("UserPromptSubmit", vec![("prompt", json!(user_text))]);
            self.emit_hook_warnings(&out);
            if out.blocked {
                let reason = out
                    .block_reason
                    .unwrap_or_else(|| "blocked by UserPromptSubmit hook".to_string());
                self.emit_notice("warn", format!("Prompt blocked by hook: {reason}"));
                self.emit(AgentEvent::TurnFinished {
                    turn_id,
                    cancelled: true,
                    error: None,
                });
                return Ok(String::new());
            }
            if let Some(ctx) = out.additional_context {
                effective_prompt = format!("{ctx}\n\n{effective_prompt}");
            }
        }
        if self.auto_memory {
            if let Some((kind, fact)) = crate::memory::extract_explicit_memory(user_text) {
                match crate::memory::remember(&self.workspace, kind, &fact) {
                    Ok(crate::memory::AddOutcome::Added { id, total }) => {
                        let _ = crate::memory::auto_maintain(&self.workspace);
                        self.emit(AgentEvent::Notice {
                            level: "info".to_string(),
                            text: format!(
                                "Auto-memory saved ({}, {}, {total} total): {}",
                                kind.as_str(),
                                id,
                                crate::memory::truncate_bytes(&fact, 160)
                            ),
                        });
                    }
                    Ok(crate::memory::AddOutcome::Existing { .. }) => {}
                    Err(err) => {
                        self.emit(AgentEvent::Notice {
                            level: "warn".to_string(),
                            text: format!("Auto-memory save failed: {err}"),
                        });
                    }
                }
            }
        }
        let user_text = effective_prompt.as_str();

        let user_result = self.prepare_and_append_user_turn(user_text);
        if let Err(err) = user_result {
            self.emit(AgentEvent::TurnFinished {
                turn_id,
                cancelled: false,
                error: Some(err.to_string()),
            });
            return Err(err);
        }

        let tools_json = canonical_tools_json();
        let mut final_text = String::new();
        let mut goal_rounds = 0usize;
        let mut overflow_retried = false;
        let mut malformed_retried = false;
        let mut stop_hook_retries: usize = 0;
        let mut micro_pruned_this_turn = false;
        let mut step_index = self.session.fold_step_metrics().len();

        for _ in 0..MAX_STEPS {
            if self.cancel.load(Ordering::Relaxed) {
                self.emit(AgentEvent::TurnFinished {
                    turn_id,
                    cancelled: true,
                    error: None,
                });
                return Ok(final_text);
            }

            if self.has_pending_steers() {
                if let Err(err) = self.apply_pending_steers() {
                    self.emit(AgentEvent::TurnFinished {
                        turn_id,
                        cancelled: false,
                        error: Some(err.to_string()),
                    });
                    return Err(err);
                }
            }

            let mut derived = self.session.derive_messages(STATIC_SYSTEM_PROMPT);
            let mut est_prompt_tokens = estimate_total_prompt_tokens(&tools_json, &derived);

            if self.config.microcompact_ratio > 0.0 && !micro_pruned_this_turn {
                let threshold = (self.config.context_window as f64
                    * self.config.microcompact_ratio as f64) as usize;
                if est_prompt_tokens >= threshold {
                    micro_pruned_this_turn = true;
                    match self.session.prune_tool_outputs(
                        self.config.microcompact_keep_last,
                        self.config.microcompact_min_bytes,
                    ) {
                        Ok((n, saved)) if n > 0 => {
                            self.cache_guard.reset_to_base();
                            self.emit_notice(
                                "info",
                                format!(
                                    "Microcompact: pruned {n} old tool output(s), ~{saved} est tokens saved."
                                ),
                            );
                            derived = self.session.derive_messages(STATIC_SYSTEM_PROMPT);
                            est_prompt_tokens =
                                estimate_total_prompt_tokens(&tools_json, &derived);
                        }
                        _ => {}
                    }
                }
            }

            if should_auto_compact(est_prompt_tokens, &self.config) {
                let pre_ok = self.pre_compact_hook("auto");
                if pre_ok {
                    match compact_session(
                        &mut self.session,
                        &self.client,
                        &self.config,
                        &mut self.cache_guard,
                        STATIC_SYSTEM_PROMPT,
                        &tools_json,
                        self.effort,
                        self.temperature,
                        &self.cancel,
                        false,
                    ) {
                        Ok(Some(report)) => {
                            self.emit_compacted(&report);
                            self.post_compact_hook("auto", &report.summary);
                            derived = self.session.derive_messages(STATIC_SYSTEM_PROMPT);
                            est_prompt_tokens = estimate_total_prompt_tokens(&tools_json, &derived);
                        }
                        Ok(None) => {}
                        Err(err) => {
                            self.emit_notice("warn", format!("Auto-compaction failed: {err}"));
                        }
                    }
                } else {
                    self.emit_notice("warn", "Automatic compaction blocked by PreCompact hook.".to_string());
                }
            }

            let (expected_tier, _reason) = self.cache_guard.predict_tier(
                self.effort,
                STATIC_SYSTEM_PROMPT,
                &tools_json,
                &derived,
            );
            self.emit(AgentEvent::StepStarted {
                step_index,
                expected_tier,
                est_prompt_tokens,
            });

            let req = ChatRequest {
                model: self.config.model.clone(),
                messages: derived.clone(),
                tools_json: tools_json.clone(),
                reasoning_effort: self.effort,
                temperature: self.temperature,
                max_tokens: self.config.max_tokens,
                stream: true,
            };

            let stream_res = {
                let mut on_reasoning = |delta: &str| {
                    self.emit(AgentEvent::ReasoningDelta {
                        text: delta.to_string(),
                    });
                };
                let mut on_content = |delta: &str| {
                    self.emit(AgentEvent::ContentDelta {
                        text: delta.to_string(),
                    });
                };
                let mut tool_progress: HashMap<usize, (Instant, String, String, String, usize)> =
                    HashMap::new();
                let progress_seen = std::cell::RefCell::new(std::collections::HashSet::<usize>::new());
                let mut on_tool_call = |idx: usize, call: &ToolCall| {
                    if call.name.is_empty() || progress_seen.borrow().contains(&idx) {
                        return;
                    }
                    let now = Instant::now();
                    let path = extract_stream_path(&call.name, &call.arguments);
                    let bytes = call.arguments.len();
                    let should = match tool_progress.get(&idx) {
                        None => true,
                        Some((at, last_id, last_name, last_path, last_bytes)) => {
                            *last_id != call.id
                                || *last_name != call.name
                                || (now.duration_since(*at) >= TOOL_PROGRESS_INTERVAL
                                    && (*last_bytes != bytes || *last_path != path))
                        }
                    };
                    if should {
                        tool_progress.insert(
                            idx,
                            (
                                now,
                                call.id.clone(),
                                call.name.clone(),
                                path.clone(),
                                bytes,
                            ),
                        );
                        self.emit(AgentEvent::ToolCallProgress {
                            index: idx,
                            call_id: call.id.clone(),
                            name: call.name.clone(),
                            path,
                            arguments_bytes: bytes,
                        });
                    }
                };
                let mut on_tool_progress =
                    |idx: usize, call_id: &str, name: &str, path: &str, bytes: usize| {
                        if name.is_empty() {
                            return;
                        }
                        progress_seen.borrow_mut().insert(idx);
                        self.emit(AgentEvent::ToolCallProgress {
                            index: idx,
                            call_id: call_id.to_string(),
                            name: name.to_string(),
                            path: path.to_string(),
                            arguments_bytes: bytes,
                        });
                    };
                let mut on_prefill_progress = |sample: &PrefillSample| {
                    self.emit(AgentEvent::PrefillProgress {
                        percent: sample.percent,
                        read_tokens: sample.read_tokens,
                        total_tokens: sample.total_tokens,
                        reused_tokens: sample.reused_tokens,
                        prefill_tok_s: sample.prefill_tok_s,
                        elapsed_ms: sample.elapsed_ms,
                    });
                };
                let mut callbacks = StreamCallbacks {
                    on_reasoning: &mut on_reasoning,
                    on_content: &mut on_content,
                    on_tool_call: &mut on_tool_call,
                    on_tool_progress: &mut on_tool_progress,
                    on_prefill_progress: &mut on_prefill_progress,
                };
                self.client.chat_stream(&req, &self.cancel, &mut callbacks)
            };

            let resp = match stream_res {
                Ok(r) => {
                    overflow_retried = false;
                    malformed_retried = false;
                    r
                }
                Err(EngineError::Cancelled) => {
                    self.emit(AgentEvent::TurnFinished {
                        turn_id,
                        cancelled: true,
                        error: None,
                    });
                    return Ok(final_text);
                }
                Err(EngineError::ContextOverflow(msg)) if !overflow_retried => {
                    overflow_retried = true;
                    self.emit_notice(
                        "warn",
                        format!("Context overflow ({msg}); running reactive compaction."),
                    );
                    let pre_ok = self.pre_compact_hook("auto");
                    if !pre_ok {
                        let err_msg = format!("context overflow and PreCompact hook blocked compaction: {msg}");
                        self.emit(AgentEvent::TurnFinished {
                            turn_id,
                            cancelled: false,
                            error: Some(err_msg.clone()),
                        });
                        bail!("{err_msg}");
                    }
                    match compact_session(
                        &mut self.session,
                        &self.client,
                        &self.config,
                        &mut self.cache_guard,
                        STATIC_SYSTEM_PROMPT,
                        &tools_json,
                        self.effort,
                        self.temperature,
                        &self.cancel,
                        true,
                    ) {
                        Ok(Some(report)) => {
                            self.emit_compacted(&report);
                            self.post_compact_hook("auto", &report.summary);
                            continue;
                        }
                        Ok(None) => {
                            let err_msg = format!("context overflow and nothing to compact: {msg}");
                            self.emit(AgentEvent::TurnFinished {
                                turn_id,
                                cancelled: false,
                                error: Some(err_msg.clone()),
                            });
                            bail!("{err_msg}");
                        }
                        Err(err) => {
                            self.emit(AgentEvent::TurnFinished {
                                turn_id,
                                cancelled: false,
                                error: Some(err.to_string()),
                            });
                            return Err(err);
                        }
                    }
                }
                Err(EngineError::MalformedToolCall(msg)) if !malformed_retried => {
                    malformed_retried = true;
                    let note = format!(
                        "<system-reminder>\nYour previous tool call was malformed ({msg}). Emit valid JSON matching the requested tool schema and retry.\n</system-reminder>"
                    );
                    self.emit_notice("warn", format!("Malformed tool call: {msg}; retrying once."));
                    self.session.append(SessionEventKind::MessageAdded {
                        message: ChatMessage::user(note),
                        transient_context: true,
                    })?;
                    continue;
                }
                Err(err) => {
                    let err_msg = err.to_string();
                    self.emit(AgentEvent::TurnFinished {
                        turn_id,
                        cancelled: false,
                        error: Some(err_msg),
                    });
                    return Err(err.into());
                }
            };

            let cache_audit = self.cache_guard.record_and_audit(
                self.effort,
                STATIC_SYSTEM_PROMPT,
                &tools_json,
                &derived,
                &resp.usage,
            );
            self.last_cache_audit = Some(cache_audit.clone());

            self.session.append(SessionEventKind::AssistantTurn {
                message: resp.message.clone(),
                finish_reason: resp.finish_reason.clone(),
                usage: resp.usage.clone(),
                ttft_ms: resp.ttft_ms,
                decode_ms: resp.decode_ms,
                decode_tok_s: resp.decode_tok_s,
                cache_audit: cache_audit.clone(),
                step_index,
            })?;

            let context_breakdown =
                context_breakdown_from_messages(&derived, STATIC_SYSTEM_PROMPT, &tools_json);
            self.emit(AgentEvent::StepFinished {
                step_index,
                finish_reason: resp.finish_reason.clone(),
                usage: resp.usage.clone(),
                ttft_ms: resp.ttft_ms,
                decode_ms: resp.decode_ms,
                decode_tok_s: resp.decode_tok_s,
                cache_audit,
                context_tokens_est: estimate_total_prompt_tokens(&tools_json, &derived),
                context_breakdown,
            });
            step_index += 1;

            if let Some(content) = resp.message.content.as_deref() {
                if !content.trim().is_empty() {
                    final_text = content.to_string();
                }
            }

            if resp.message.tool_calls.is_empty() {
                if self.mode == AgentMode::Goal {
                    if let Some(goal_text) = self.goal.clone() {
                        let done = resp
                            .message
                            .content
                            .as_deref()
                            .map(|c| c.contains("GOAL_COMPLETE"))
                            .unwrap_or(false);
                        if !done && goal_rounds < MAX_GOAL_ROUNDS {
                            goal_rounds += 1;
                            let reminder = format!(
                                "<system-reminder>\nGoal mode active (round {goal_rounds}/{MAX_GOAL_ROUNDS}): continue working toward the objective below. Include `GOAL_COMPLETE` in your response once verified complete.\nObjective: {goal_text}\n</system-reminder>"
                            );
                            self.session.append(SessionEventKind::MessageAdded {
                                message: ChatMessage::user(reminder),
                                transient_context: true,
                            })?;
                            continue;
                        }
                    }
                }
                // Stop hook: may ask the agent to continue with a reason.
                if self.hooks.has_hooks("Stop") && stop_hook_retries < 2 {
                    let out = self.run_hooks(
                        "Stop",
                        vec![
                            ("stopHookActive", json!(stop_hook_retries > 0)),
                            ("lastAssistantMessage", json!(final_text)),
                        ],
                    );
                    self.emit_hook_warnings(&out);
                    if out.blocked {
                        stop_hook_retries += 1;
                        let reason = out
                            .block_reason
                            .unwrap_or_else(|| "Stop hook requested continuation".to_string());
                        self.emit_notice("info", format!("Stop hook: {reason}"));
                        self.session.append(SessionEventKind::MessageAdded {
                            message: ChatMessage::user(format!(
                                "<system-reminder>\nStop hook requested you to continue: {reason}\n</system-reminder>"
                            )),
                            transient_context: true,
                        })?;
                        continue;
                    }
                }
                if self.has_pending_steers() {
                    continue;
                }
                break;
            }

            let outcomes = self.execute_tool_batch(&resp.message.tool_calls, turn_id);
            let mut loop_warnings = Vec::new();
            let mut all_snapshots: Vec<FileSnapshot> = Vec::new();

            for outcome in outcomes {
                let tokens = outcome.output.meta.tokens;
                let cancelled = outcome.output.meta.cancelled;
                self.session.append(SessionEventKind::ToolCalled {
                    call: outcome.call.clone(),
                })?;
                self.session.append(SessionEventKind::ToolCompleted {
                    call_id: outcome.call.id.clone(),
                    name: outcome.call.name.clone(),
                    output: outcome.output.content.clone(),
                    is_error: outcome.output.is_error,
                    duration_ms: outcome.duration_ms,
                    meta: outcome.output.meta.clone(),
                })?;
                let switch_to_build =
                    outcome.call.name == "exit_plan_mode" && !outcome.output.is_error;
                self.emit(AgentEvent::ToolCallFinished {
                    call_id: outcome.call.id.clone(),
                    name: outcome.call.name.clone(),
                    output: outcome.output.content,
                    is_error: outcome.output.is_error,
                    duration_ms: outcome.duration_ms,
                    meta: outcome.output.meta,
                    tokens,
                    cancelled,
                });
                if switch_to_build && self.mode == AgentMode::Plan {
                    self.mode = AgentMode::Build;
                    self.goal = None;
                    self.session.append(SessionEventKind::ModeChanged {
                        mode: AgentMode::Build,
                        goal: None,
                    })?;
                    self.emit(AgentEvent::ModeUpdated {
                        mode: AgentMode::Build,
                        goal: None,
                    });
                }

                if !outcome.output.snapshots.is_empty() {
                    all_snapshots.extend(outcome.output.snapshots);
                }
                if let Some(todos) = outcome.output.todos {
                    self.session
                        .append(SessionEventKind::TodoUpdate { todos: todos.clone() })?;
                    self.emit(AgentEvent::TodoUpdated { todos });
                }

                let parsed_args: Value = serde_json::from_str(&outcome.call.arguments)
                    .unwrap_or_else(|_| Value::String(outcome.call.arguments.clone()));
                if let Some(warn) = self.loop_guard.record(&outcome.call.name, &parsed_args) {
                    loop_warnings.push(warn);
                }
            }

            if !all_snapshots.is_empty() {
                self.session.append(SessionEventKind::FileSnapshotTaken {
                    turn_id,
                    snapshots: all_snapshots,
                })?;
            }

            // Inject repeat-tool loop reminders strictly after all tool results in the step.
            for warn in loop_warnings {
                self.emit_notice("warn", warn.clone());
                self.session.append(SessionEventKind::MessageAdded {
                    message: ChatMessage::user(warn),
                    transient_context: true,
                })?;
            }
        }

        self.notify_hooks(
            "idle_prompt",
            "Agent finished",
            "Agent finished responding and is idle.",
            None,
        );
        self.emit(AgentEvent::TurnFinished {
            turn_id,
            cancelled: false,
            error: None,
        });
        if self.mode == AgentMode::Plan && !final_text.trim().is_empty() {
            let _ = self.save_plan(&final_text);
        }
        Ok(final_text)
    }

    /// Execute a built-in slash command (e.g. `/plan`, `/compact`, `/undo`, `/stats`).
    pub fn run_command(&mut self, raw: &str) -> Result<String> {
        let trimmed = raw.trim();
        let without_slash = trimmed.strip_prefix('/').unwrap_or(trimmed);
        let (cmd, rest) = match without_slash.split_once(char::is_whitespace) {
            Some((c, r)) => (c, r.trim()),
            None => (without_slash, ""),
        };

        match cmd {
            "help" => Ok(help_text()),
            "new" | "clear" => {
                self.run_session_end_hook("clear");
                let new_session = SessionStore::create(
                    &self.config.sessions_dir,
                    &self.workspace,
                    &self.config.model,
                    self.effort,
                    None,
                )?;
                self.swap_session(new_session);
                Ok(format!("Started new session: {}", self.session.id()))
            }
            "compact" => {
                if !self.pre_compact_hook("manual") {
                    return Ok("Compaction blocked by PreCompact hook.".to_string());
                }
                let tools_json = canonical_tools_json();
                let extra = if rest.is_empty() { None } else { Some(rest) };
                match crate::compaction::compact_session_instructed(
                    &mut self.session,
                    &self.client,
                    &self.config,
                    &mut self.cache_guard,
                    STATIC_SYSTEM_PROMPT,
                    &tools_json,
                    self.effort,
                    self.temperature,
                    &self.cancel,
                    true,
                    extra,
                )? {
                    Some(report) => {
                        self.emit_compacted(&report);
                        self.post_compact_hook("manual", &report.summary);
                        Ok(format!(
                            "Compacted {} -> {} est tokens (reused {}/{} cached tokens).",
                            report.tokens_before,
                            report.tokens_after,
                            report.cache_reused_tokens,
                            report.cache_prompt_tokens
                        ))
                    }
                    None => Ok("Nothing to compact.".to_string()),
                }
            }
            "prune" => {
                let keep: usize = if rest.is_empty() {
                    self.config.microcompact_keep_last
                } else {
                    rest.parse::<usize>()
                        .map_err(|_| anyhow::anyhow!("usage: /prune [keep_last]"))?
                };
                let (n, saved) = self
                    .session
                    .prune_tool_outputs(keep, self.config.microcompact_min_bytes)?;
                if n == 0 {
                    return Ok(
                        "Nothing to prune (no older tool outputs above the size threshold)."
                            .to_string(),
                    );
                }
                self.cache_guard.reset_to_base();
                Ok(format!(
                    "Pruned {n} old tool output(s), ~{saved} est tokens saved. Context now ~{} est tokens (prefix changed; next turn re-prefills).",
                    self.context_tokens_estimate()
                ))
            }
            "plan" => {
                if rest.eq_ignore_ascii_case("show") || rest.eq_ignore_ascii_case("view") {
                    return Ok(match self.load_plan() {
                        Some(plan) => plan,
                        None => "No plan saved yet. Enter plan mode with /plan <task>.".to_string(),
                    });
                }
                if let Some(new_plan) = rest.strip_prefix("set ") {
                    self.save_plan(new_plan)?;
                    return Ok(format!("Plan saved to {}.", self.plan_path().display()));
                }
                if rest.eq_ignore_ascii_case("clear") {
                    let _ = fs::remove_file(self.plan_path());
                    return Ok("Saved plan cleared.".to_string());
                }
                self.mode = AgentMode::Plan;
                self.goal = None;
                self.session.append(SessionEventKind::ModeChanged {
                    mode: AgentMode::Plan,
                    goal: None,
                })?;
                self.pending_mode_reminder = Some(
                    "<system-reminder>\nPlan mode enabled: inspect and plan only. Mutating tools (write, edit, patch, bash) are blocked until the user approves the plan via exit_plan_mode (or /build).\n</system-reminder>".to_string(),
                );
                self.emit(AgentEvent::ModeUpdated {
                    mode: AgentMode::Plan,
                    goal: None,
                });
                if rest.is_empty() {
                    Ok("Switched to plan mode (read-only). Use /plan show to inspect the saved plan; /build approves it.".to_string())
                } else {
                    self.run_prompt(rest)
                }
            }
            "build" => {
                self.mode = AgentMode::Build;
                self.goal = None;
                self.session.append(SessionEventKind::ModeChanged {
                    mode: AgentMode::Build,
                    goal: None,
                })?;
                self.pending_mode_reminder = Some(
                    "<system-reminder>\nBuild mode enabled: full edits and tool execution are allowed according to sandbox policy.\n</system-reminder>".to_string(),
                );
                self.emit(AgentEvent::ModeUpdated {
                    mode: AgentMode::Build,
                    goal: None,
                });
                let note = if self.load_plan().is_some() {
                    format!(" Plan kept at {}.", self.plan_path().display())
                } else {
                    String::new()
                };
                Ok(format!("Switched to build mode.{note}"))
            }
            "goal" => {
                if rest.is_empty() {
                    return Ok(match &self.goal {
                        Some(g) => format!("Current goal: {g}"),
                        None => "No active goal. Usage: /goal <objective|off>".to_string(),
                    });
                }
                if rest.eq_ignore_ascii_case("off") {
                    self.mode = AgentMode::Build;
                    self.goal = None;
                    self.session.append(SessionEventKind::ModeChanged {
                        mode: AgentMode::Build,
                        goal: None,
                    })?;
                    self.emit(AgentEvent::ModeUpdated {
                        mode: AgentMode::Build,
                        goal: None,
                    });
                    Ok("Goal mode disabled; switched to build mode.".to_string())
                } else {
                    let objective = rest.to_string();
                    self.mode = AgentMode::Goal;
                    self.goal = Some(objective.clone());
                    self.session.append(SessionEventKind::ModeChanged {
                        mode: AgentMode::Goal,
                        goal: Some(objective.clone()),
                    })?;
                    self.pending_mode_reminder = Some(format!(
                        "<system-reminder>\nGoal mode enabled. Work until the objective is verified complete, then include `GOAL_COMPLETE`.\nObjective: {objective}\n</system-reminder>"
                    ));
                    self.emit(AgentEvent::ModeUpdated {
                        mode: AgentMode::Goal,
                        goal: Some(objective.clone()),
                    });
                    Ok(format!("Goal mode enabled: {objective}"))
                }
            }
            "effort" => {
                if rest.is_empty() {
                    return Ok(format!("Current effort: {}", self.effort));
                }
                let next = Effort::from_str(rest).map_err(|e| anyhow::anyhow!("{e}"))?;
                let prev = self.effort;
                self.effort = next;
                if next != prev && self.last_cache_audit.is_some() {
                    let msg = format!(
                        "Effort changed ({prev} -> {next}). WARNING: changing reasoning_effort invalidates live/snap/base KV cache on the next turn."
                    );
                    self.emit_notice("warn", msg.clone());
                    Ok(msg)
                } else {
                    Ok(format!("Effort set to {next}."))
                }
            }
            "temp" => {
                if rest.is_empty() {
                    return Ok(format!("Current temperature: {}", self.temperature));
                }
                let val: f32 = rest
                    .parse()
                    .map_err(|_| anyhow::anyhow!("invalid temperature '{rest}' (expected 0..2)"))?;
                if !val.is_finite() || !(0.0..=2.0).contains(&val) {
                    bail!("temperature must be between 0.0 and 2.0");
                }
                self.temperature = val;
                Ok(format!("Temperature set to {val}."))
            }
            "permission" => {
                let (cur_sb, cur_pol) = self.permissions();
                if rest.is_empty() || rest.eq_ignore_ascii_case("status") {
                    return Ok(format!(
                        "Sandbox: {cur_sb}, approval: {cur_pol}. Presets: safe (read-only+ask), default (workspace-write+ask), auto (workspace-write+auto), never (workspace-write+never), yolo (full-access+unattended)."
                    ));
                }
                let parts: Vec<&str> = rest.split_whitespace().collect();
                let first = parts.first().copied().unwrap_or("").to_ascii_lowercase();
                let (sb, pol, label) = match first.as_str() {
                    "safe" | "readonly" | "read-only" => (SandboxMode::ReadOnly, ApprovalPolicy::Ask, "safe".to_string()),
                    "default" | "ask" => (SandboxMode::WorkspaceWrite, ApprovalPolicy::Ask, "default".to_string()),
                    "auto" => (SandboxMode::WorkspaceWrite, ApprovalPolicy::Auto, "auto".to_string()),
                    "never" | "dontask" | "dont-ask" => (SandboxMode::WorkspaceWrite, ApprovalPolicy::Never, "never".to_string()),
                    "yolo" | "bypass" | "danger-full-access" => (SandboxMode::FullAccess, ApprovalPolicy::Unattended, "yolo".to_string()),
                    "approval" => {
                        let arg = parts.get(1).copied().unwrap_or("");
                        let p = ApprovalPolicy::from_str(arg).map_err(|e| anyhow::anyhow!("{e}"))?;
                        (cur_sb, p, "approval".to_string())
                    }
                    "sandbox" => {
                        let arg = parts.get(1).copied().unwrap_or("");
                        let sb = SandboxMode::from_str(arg).map_err(|e| anyhow::anyhow!("{e}"))?;
                        (sb, cur_pol, "sandbox".to_string())
                    }
                    _ => {
                        let sb = SandboxMode::from_str(rest).map_err(|e| anyhow::anyhow!("{e}"))?;
                        (sb, cur_pol, "sandbox".to_string())
                    }
                };
                {
                    let mut guard = self.permissions.lock().expect("lock permissions");
                    guard.set_sandbox(sb);
                    guard.set_policy(pol);
                }
                self.session.append(SessionEventKind::PermissionChanged {
                    sandbox: sb,
                    approval: pol,
                })?;
                Ok(format!("Permission preset '{label}' applied: sandbox {sb}, approval {pol}."))
            }
            "permissions" => {
                let parts: Vec<&str> = rest.splitn(3, char::is_whitespace).collect();
                if rest.is_empty() || rest.eq_ignore_ascii_case("list") {
                    let rules = self.permissions.lock().expect("lock permissions").rules().to_vec();
                    if rules.is_empty() {
                        return Ok("No permission rules configured. Use /permissions add allow|ask|deny <pattern> (e.g. Bash(git *)).".to_string());
                    }
                    let mut out = format!("Permission rules ({}):", rules.len());
                    for r in &rules {
                        out.push_str(&format!("\n  {} {}", r.effect.as_str(), r.pattern));
                    }
                    return Ok(out);
                }
                if parts.len() < 3 {
                    bail!("usage: /permissions [list | add <allow|ask|deny> <pattern> | remove <allow|ask|deny> <pattern>]");
                }
                let effect = match parts[1].to_ascii_lowercase().as_str() {
                    "allow" => crate::permissions::RuleEffect::Allow,
                    "ask" => crate::permissions::RuleEffect::Ask,
                    "deny" => crate::permissions::RuleEffect::Deny,
                    other => bail!("unknown effect '{other}' (expected allow|ask|deny)"),
                };
                let pattern = parts[2].trim();
                let rule = PermissionRule::parse(effect, pattern)
                    .ok_or_else(|| anyhow::anyhow!("invalid rule pattern '{pattern}'"))?;
                match parts[0].to_ascii_lowercase().as_str() {
                    "add" => {
                        let mut guard = self.permissions.lock().expect("lock permissions");
                        let exists = guard.rules().iter().any(|r| r.effect == effect && r.pattern == rule.pattern);
                        if !exists {
                            guard.add_rules(vec![rule.clone()]);
                        }
                        drop(guard);
                        crate::permissions::save_rule_persistent(&self.workspace, &rule)?;
                        Ok(format!("Added permission rule: {} {}", effect.as_str(), rule.pattern))
                    }
                    "remove" => {
                        let mut guard = self.permissions.lock().expect("lock permissions");
                        let before = guard.rules().len();
                        let kept: Vec<PermissionRule> = guard
                            .rules()
                            .iter()
                            .filter(|r| !(r.effect == effect && r.pattern == rule.pattern))
                            .cloned()
                            .collect();
                        let removed = before - kept.len();
                        guard.set_rules(kept);
                        drop(guard);
                        let persisted = crate::permissions::remove_rule_persistent(
                            &self.workspace,
                            effect,
                            &rule.pattern,
                        )?;
                        if removed == 0 && !persisted {
                            bail!("permission rule not found: {} {}", effect.as_str(), rule.pattern);
                        }
                        Ok(format!("Removed permission rule: {} {}", effect.as_str(), rule.pattern))
                    }
                    other => bail!("unknown /permissions action '{other}' (expected list|add|remove)"),
                }
            }
            "autonomy" => {
                let (cur_sb, cur_pol) = self.permissions();
                let cur = cur_sb == SandboxMode::FullAccess
                    && cur_pol == ApprovalPolicy::Unattended;
                let want = if rest.is_empty() {
                    !cur
                } else if rest.eq_ignore_ascii_case("on")
                    || rest.eq_ignore_ascii_case("true")
                    || rest.eq_ignore_ascii_case("1")
                    || rest.eq_ignore_ascii_case("full")
                {
                    true
                } else if rest.eq_ignore_ascii_case("off")
                    || rest.eq_ignore_ascii_case("false")
                    || rest.eq_ignore_ascii_case("0")
                {
                    false
                } else if rest.eq_ignore_ascii_case("status") {
                    return Ok(if cur {
                        "Full autonomy is ON (sandbox: full-access, approvals: unattended)."
                            .to_string()
                    } else {
                        format!(
                            "Full autonomy is OFF (sandbox: {cur_sb}, approvals: {cur_pol})."
                        )
                    });
                } else {
                    bail!("usage: /autonomy [on|off|status]");
                };
                let (sb, pol) = if want {
                    (SandboxMode::FullAccess, ApprovalPolicy::Unattended)
                } else {
                    (SandboxMode::WorkspaceWrite, ApprovalPolicy::Auto)
                };
                {
                    let mut guard = self.permissions.lock().expect("lock permissions");
                    guard.set_sandbox(sb);
                    guard.set_policy(pol);
                }
                self.session.append(SessionEventKind::PermissionChanged {
                    sandbox: sb,
                    approval: pol,
                })?;
                if want {
                    Ok("Полная автономия включена: агент работает без запросов разрешений (sandbox: full-access, approvals: unattended; явные deny-правила и план-режим сохраняются).".to_string())
                } else {
                    Ok("Полная автономия выключена: sandbox workspace-write, approvals auto.".to_string())
                }
            }
            "mcp" => {
                let statuses = if rest.eq_ignore_ascii_case("reload") {
                    self.mcp_reload()
                } else {
                    self.mcp_statuses()
                };
                if statuses.is_empty() {
                    return Ok("No MCP servers configured.".to_string());
                }
                let mut lines = Vec::with_capacity(statuses.len() + 1);
                for s in statuses {
                    let state = if s.connected { "connected" } else { "disconnected" };
                    let err_suffix = s
                        .error
                        .as_deref()
                        .map(|e| format!(" ({e})"))
                        .unwrap_or_default();
                    lines.push(format!(
                        "- {}: {} ({} tools, {} resources){}",
                        s.name, state, s.tool_count, s.resource_count, err_suffix
                    ));
                }
                lines.push(format!(
                    "Estimated eager tokens saved: {}",
                    self.mcp_tokens_saved()
                ));
                Ok(lines.join("\n"))
            }
            "skills" => {
                self.skills.write().expect("write skill registry").reload();
                let entries = self.skill_entries();
                if entries.is_empty() {
                    return Ok("No skills discovered.".to_string());
                }
                let lines: Vec<String> = entries
                    .into_iter()
                    .map(|s| {
                        let tools = if s.allowed_tools.is_empty() {
                            String::new()
                        } else {
                            format!(" [allowed: {}]", s.allowed_tools.join(", "))
                        };
                        format!("- {} ({}): {}{}", s.name, s.root_label, s.description, tools)
                    })
                    .collect();
                Ok(lines.join("\n"))
            }
            "sessions" => {
                let list = SessionStore::list(&self.config.sessions_dir)?;
                if list.is_empty() {
                    return Ok("No saved sessions.".to_string());
                }
                let lines: Vec<String> = list
                    .into_iter()
                    .take(20)
                    .map(|m| {
                        let cur = if m.id == self.session.id() { " *" } else { "" };
                        format!("- {}{cur} | {} ({} events)", m.id, m.title, m.event_count)
                    })
                    .collect();
                Ok(lines.join("\n"))
            }
            "resume" => {
                if rest.is_empty() {
                    bail!("usage: /resume <session-id>");
                }
                let opened = SessionStore::open(&self.config.sessions_dir, rest)?;
                self.swap_session(opened);
                Ok(format!(
                    "Resumed session {} ({}).",
                    self.session.id(),
                    self.session.meta().title
                ))
            }
            "fork" | "branch" => {
                let forked = self.session.fork(&self.config.sessions_dir, None)?;
                let parent_id = self.session.id().to_string();
                let root_id = forked.meta().root_session_id.clone();
                self.swap_session(forked);
                Ok(format!(
                    "Forked session {} from {} (root {}).",
                    self.session.id(),
                    parent_id,
                    root_id
                ))
            }
            "undo" => {
                let (reverted_to_seq, restored_files) = self.session.undo_last_turn()?;
                self.cache_guard.reset_to_base();
                if restored_files.is_empty() {
                    Ok(format!("Reverted to seq {reverted_to_seq}."))
                } else {
                    Ok(format!(
                        "Reverted to seq {reverted_to_seq}; restored: {}",
                        restored_files.join(", ")
                    ))
                }
            }
            "rewind" => {
                let n: usize = if rest.is_empty() {
                    1
                } else {
                    rest.parse::<usize>().map_err(|_| anyhow::anyhow!("usage: /rewind [N]"))?
                };
                let count = n.clamp(1, 20);
                let mut restored_all: Vec<String> = Vec::new();
                let mut last_seq = 0u64;
                let mut done = 0usize;
                for _ in 0..count {
                    match self.session.undo_last_turn() {
                        Ok((seq, files)) => {
                            last_seq = seq;
                            for f in files {
                                if !restored_all.contains(&f) {
                                    restored_all.push(f);
                                }
                            }
                            done += 1;
                        }
                        Err(_) => break,
                    }
                }
                if done == 0 {
                    return Ok("Nothing to rewind.".to_string());
                }
                self.cache_guard.reset_to_base();
                if restored_all.is_empty() {
                    Ok(format!("Rewound {done} turn(s) to seq {last_seq}."))
                } else {
                    Ok(format!(
                        "Rewound {done} turn(s) to seq {last_seq}; restored: {}",
                        restored_all.join(", ")
                    ))
                }
            }
            "diff" => {
                let active = self.session.active_events_excluding_undone();
                let last_turn = active.iter().rev().find_map(|ev| match &ev.kind {
                    SessionEventKind::FileSnapshotTaken { turn_id, .. } => Some(*turn_id),
                    _ => None,
                });
                let Some(turn_id) = last_turn else {
                    return Ok("No file changes in the last turn.".to_string());
                };
                let mut earliest: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::new();
                let mut seen: HashSet<PathBuf> = HashSet::new();
                for ev in &active {
                    if let SessionEventKind::FileSnapshotTaken { turn_id: t, snapshots } = &ev.kind {
                        if *t == turn_id {
                            for snap in snapshots {
                                if seen.insert(snap.path.clone()) {
                                    earliest.push((snap.path.clone(), snap.content.clone()));
                                }
                            }
                        }
                    }
                }
                if earliest.is_empty() {
                    return Ok("No file changes in the last turn.".to_string());
                }
                let mut lines = vec![format!("Changes in turn {turn_id}:")];
                let mut total_add = 0usize;
                let mut total_rem = 0usize;
                for (path, before) in earliest {
                    let old_bytes = before.unwrap_or_default();
                    let old_text = String::from_utf8_lossy(&old_bytes).into_owned();
                    let new_bytes = fs::read(&path).unwrap_or_default();
                    let new_text = String::from_utf8_lossy(&new_bytes).into_owned();
                    let rel = crate::tools::fs::display_rel_path(&self.workspace, &path);
                    if old_text == new_text {
                        lines.push(format!("  {rel}: unchanged"));
                        continue;
                    }
                    let status = if !path.exists() {
                        "deleted"
                    } else if old_bytes.is_empty() {
                        "created"
                    } else {
                        "modified"
                    };
                    let (_, added, removed) = crate::tools::fs::compute_diff_hunks(&rel, &old_text, &new_text);
                    total_add += added;
                    total_rem += removed;
                    lines.push(format!("  {rel} ({status}) +{added} -{removed}"));
                }
                lines.push(format!("Total: +{total_add} -{total_rem}"));
                Ok(lines.join("\n"))
            }
            "rename" => {
                if rest.is_empty() {
                    return Ok(format!("Current title: {}", self.session.meta().title));
                }
                let title = self.session.rename(rest)?;
                Ok(format!("Renamed session to: {title}"))
            }
            "remember" => {
                if rest.is_empty() {
                    let store = crate::memory::load(&self.workspace);
                    if store.entries.is_empty() {
                        return Ok(
                            "No persisted memories yet. Usage: /remember [user|feedback|project|reference] <fact>"
                                .to_string(),
                        );
                    }
                    return Ok(crate::memory::format_list(&store, &self.workspace));
                }
                let (kind, fact) = crate::memory::parse_kind_prefixed(rest);
                match crate::memory::remember(&self.workspace, kind, &fact)? {
                    crate::memory::AddOutcome::Added { id, total } => Ok(format!(
                        "Remembered ({}, {}, {total} total) in {}",
                        kind.as_str(),
                        id,
                        crate::memory::memory_dir(&self.workspace).display()
                    )),
                    crate::memory::AddOutcome::Existing { id } => {
                        Ok(format!("Already remembered ({}, {})", kind.as_str(), id))
                    }
                }
            }
            "memory" => {
                let mut parts = rest.splitn(2, char::is_whitespace);
                let sub = parts.next().unwrap_or("").to_ascii_lowercase();
                let arg = parts.next().unwrap_or("").trim();
                match sub.as_str() {
                    "" | "list" => {
                        let store = crate::memory::load(&self.workspace);
                        Ok(crate::memory::format_list(&store, &self.workspace))
                    }
                    "search" | "find" => {
                        if arg.is_empty() {
                            return Ok("Usage: /memory search <query>".to_string());
                        }
                        let found = crate::memory::search(&self.workspace, arg);
                        Ok(crate::memory::format_search(&found, arg))
                    }
                    "add" => {
                        if arg.is_empty() {
                            return Ok("Usage: /memory add [user|feedback|project|reference] <fact>"
                                .to_string());
                        }
                        let (kind, fact) = crate::memory::parse_kind_prefixed(arg);
                        match crate::memory::remember(&self.workspace, kind, &fact)? {
                            crate::memory::AddOutcome::Added { id, total } => Ok(format!(
                                "Remembered ({}, {}, {total} total) in {}",
                                kind.as_str(),
                                id,
                                crate::memory::memory_dir(&self.workspace).display()
                            )),
                            crate::memory::AddOutcome::Existing { id } => {
                                Ok(format!("Already remembered ({}, {})", kind.as_str(), id))
                            }
                        }
                    }
                    "forget" | "rm" | "remove" => {
                        if arg.is_empty() {
                            return Ok("Usage: /memory forget <id-or-text>".to_string());
                        }
                        match crate::memory::forget(&self.workspace, arg)? {
                            Some(entry) => Ok(format!(
                                "Forgot ({}, {}): {}",
                                entry.kind.as_str(),
                                entry.id,
                                entry.text
                            )),
                            None => Ok(format!("No unique memory matching '{arg}'.")),
                        }
                    }
                    "consolidate" | "dream" | "compact" => {
                        let report = crate::memory::consolidate(&self.workspace)?;
                        Ok(report.summary())
                    }
                    "auto" | "toggle" => match arg.to_ascii_lowercase().as_str() {
                        "on" | "enable" => {
                            self.auto_memory = true;
                            Ok("Auto-memory enabled for this session.".to_string())
                        }
                        "off" | "disable" => {
                            self.auto_memory = false;
                            Ok("Auto-memory disabled for this session (explicit /remember still works)."
                                .to_string())
                        }
                        "" | "status" => Ok(format!(
                            "Auto-memory: {} (config.auto_memory = {})",
                            if self.auto_memory { "on" } else { "off" },
                            self.config.auto_memory
                        )),
                        _ => Ok("Usage: /memory auto <on|off|status>".to_string()),
                    },
                    "path" => Ok(crate::memory::memory_dir(&self.workspace)
                        .display()
                        .to_string()),
                    other => Ok(format!(
                        "Unknown /memory action '{other}'. Usage: /memory [list|search <q>|add [type] <fact>|forget <id>|consolidate|auto on|off|status]"
                    )),
                }
            }
            "plugins" => {
                let (infos, errors) = crate::plugins::summaries(&self.workspace);
                Ok(crate::plugins::format_listing(&infos, &errors))
            }
            "init" => {
                let path = self.workspace.join("AGENTS.md");
                if path.is_file() {
                    return Ok(format!("AGENTS.md already exists at {}", path.display()));
                }
                let mut entries: Vec<String> = Vec::new();
                if let Ok(rd) = fs::read_dir(&self.workspace) {
                    for e in rd.flatten() {
                        if let Some(name) = e.file_name().to_str() {
                            if name == ".git" || name == "target" || name == "node_modules" {
                                continue;
                            }
                            entries.push(name.to_string());
                        }
                    }
                }
                entries.sort();
                entries.truncate(30);
                let template = format!(
                    "# AGENTS.md\n\nProject instructions for coding agents.\n\n## Workspace layout\n{}\n\n## Build & test\n- Build: \n- Test: \n\n## Conventions\n- \n",
                    entries.iter().map(|e| format!("- {e}")).collect::<Vec<_>>().join("\n")
                );
                fs::write(&path, template)?;
                Ok(format!(
                    "Created {} (edit it to describe build/test commands and conventions).",
                    path.display()
                ))
            }
            "context" => {
                let b = self.context_breakdown();
                let est = self.context_tokens_estimate();
                let window = self.config.context_window;
                let pct = if window > 0 { est as f64 / window as f64 * 100.0 } else { 0.0 };
                Ok(format!(
                    "Context: {} / {} est tokens ({:.1}%)\n  system: {}\n  tools: {}\n  messages: {}\n  reasoning: {}\n  files: {}\n  shell: {}\n  subagents: {}\nCompact threshold: {}",
                    est,
                    window,
                    pct,
                    b.system,
                    b.tools,
                    b.messages,
                    b.reasoning,
                    b.files,
                    b.shell,
                    b.subagents,
                    self.config.compact_trigger_tokens()
                ))
            }
            "doctor" => {
                let mut lines = Vec::new();
                lines.push(format!("workspace: {}", self.workspace.display()));
                lines.push(format!(
                    "workspace writable: {}",
                    fs::metadata(&self.workspace).map(|m| !m.permissions().readonly()).unwrap_or(false)
                ));
                let sessions_ok = self.config.sessions_dir.is_dir()
                    || fs::create_dir_all(&self.config.sessions_dir).is_ok();
                lines.push(format!("sessions dir: {} ({})", self.config.sessions_dir.display(), if sessions_ok { "ok" } else { "unavailable" }));
                let rg_ok = Command::new("rg")
                    .arg("--version")
                    .stdin(Stdio::null())
                    .stdout(Stdio::null())
                    .stderr(Stdio::null())
                    .status()
                    .map(|s| s.success())
                    .unwrap_or(false);
                lines.push(format!("ripgrep (rg): {}", if rg_ok { "ok" } else { "missing" }));
                lines.push(format!("skills discovered: {}", self.skill_entries().len()));
                let mcp = self.mcp_statuses();
                let connected = mcp.iter().filter(|s| s.connected).count();
                lines.push(format!("mcp servers: {connected}/{} connected", mcp.len()));
                let cmds = commands_catalog(&self.workspace);
                let custom_cmds = cmds.iter().filter(|c| c.source == "custom").count();
                lines.push(format!("commands: {} builtin + {custom_cmds} custom", cmds.len() - custom_cmds));
                let agents = crate::custom::discover_agents(&self.workspace);
                lines.push(format!("custom agents: {}", agents.len()));
                lines.push(format!(
                    "engine: {} ({})",
                    self.config.engine_url,
                    if self.client.health().unwrap_or(false) { "ok" } else { "unreachable" }
                ));
                lines.push(format!("model: {} | effort: {} | mode: {}", self.config.model, self.effort, self.mode.as_str()));
                lines.push(format!(
                    "hooks: {}",
                    if self.hooks.is_empty() { "none" } else { "configured" }
                ));
                let (plugins, plugin_errors) = crate::plugins::summaries(&self.workspace);
                lines.push(format!(
                    "plugins: {}{}",
                    plugins.len(),
                    if plugin_errors.is_empty() {
                        String::new()
                    } else {
                        format!(" ({} errors)", plugin_errors.len())
                    }
                ));
                let mem = crate::memory::load(&self.workspace);
                lines.push(format!(
                    "auto-memory: {} entries ({}), auto: {}",
                    mem.entries.len(),
                    crate::memory::memory_dir(&self.workspace).display(),
                    if self.auto_memory { "on" } else { "off" }
                ));
                lines.push(format!(
                    "run_code JS runtime: {}",
                    crate::code_mode::detect_runtime().unwrap_or_else(|| "missing (install node or set APSIS_JS_RUNTIME)".to_string())
                ));
                Ok(lines.join("\n"))
            }
            "tasks" => Ok(crate::tools::task::render_board(&self.session.dir())),
            "hooks" => {
                let events = self.hooks.events_summary();
                if events.is_empty() {
                    Ok("No hooks configured. Add hooks to ~/.apsis/hooks.json or <workspace>/.apsis/hooks.json.".to_string())
                } else {
                    let lines: Vec<String> = events
                        .iter()
                        .map(|(event, count)| format!("  {event}: {count} hook(s)"))
                        .collect();
                    Ok(format!("Configured hooks:\n{}", lines.join("\n")))
                }
            }
            "stats" => {
                let est = self.context_tokens_estimate();
                let steps = self.step_metrics();
                let mut out = format!(
                    "Session: {}\nModel: {} | Effort: {} | Temp: {}\nMode: {} | Est ctx tokens: {}\nSteps: {}",
                    self.session.id(),
                    self.config.model,
                    self.effort,
                    self.temperature,
                    self.mode.as_str(),
                    est,
                    steps.len()
                );
                if let Some(audit) = &self.last_cache_audit {
                    out.push_str(&format!(
                        "\nLast cache: {:?} ({}/{} reused, {:.1}% hit)",
                        audit.tier, audit.reused_tokens, audit.prompt_tokens, audit.hit_pct
                    ));
                }
                Ok(out)
            }
            "exit" => Ok("exit".to_string()),
            other => {
                if let Some(cc) = find_command(&self.workspace, other) {
                    let expanded = cc.expand(rest);
                    let text = if let Some(agent_name) = &cc.agent {
                        match find_agent(&self.workspace, agent_name) {
                            Some(agent) => format!(
                                "<agent name=\"{}\">\n{}\n</agent>\n\n{}",
                                agent.name,
                                agent.body.trim(),
                                expanded
                            ),
                            None => expanded,
                        }
                    } else {
                        expanded
                    };
                    return self.run_prompt(&text);
                }
                bail!("unknown command '/{other}'. Try /help.")
            }
        }
    }

    pub fn session(&self) -> &SessionStore {
        &self.session
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn mode(&self) -> (AgentMode, Option<&str>) {
        (self.mode, self.goal.as_deref())
    }

    pub fn effort(&self) -> Effort {
        self.effort
    }

    pub fn temperature(&self) -> f32 {
        self.temperature
    }

    pub fn permissions(&self) -> (SandboxMode, ApprovalPolicy) {
        let guard = self.permissions.lock().expect("lock permissions");
        (guard.sandbox(), guard.policy())
    }

    pub fn mcp_statuses(&self) -> Vec<McpServerStatus> {
        self.mcp.lock().expect("lock mcp manager").statuses()
    }

    pub fn mcp_reload(&mut self) -> Vec<McpServerStatus> {
        self.mcp.lock().expect("lock mcp manager").reload()
    }

    pub fn mcp_tokens_saved(&self) -> usize {
        self.mcp
            .lock()
            .expect("lock mcp manager")
            .total_eager_tokens_saved()
    }

    pub fn skill_entries(&self) -> Vec<SkillEntry> {
        self.skills
            .read()
            .expect("read skill registry")
            .entries()
            .to_vec()
    }

    pub fn step_metrics(&self) -> Vec<StepMetric> {
        self.session.fold_step_metrics()
    }

    pub fn todos(&self) -> Vec<TodoItem> {
        self.session.current_todos()
    }

    pub fn last_cache_audit(&self) -> Option<&CacheAudit> {
        self.last_cache_audit.as_ref()
    }

    pub fn context_tokens_estimate(&self) -> usize {
        let tools_json = canonical_tools_json();
        let derived = self.session.derive_messages(STATIC_SYSTEM_PROMPT);
        estimate_total_prompt_tokens(&tools_json, &derived)
    }

    /// Seven-category token breakdown of the active context (after compaction/undo).
    pub fn context_breakdown(&self) -> ContextBreakdown {
        let tools_json = canonical_tools_json();
        let derived = self.session.derive_messages(STATIC_SYSTEM_PROMPT);
        context_breakdown_from_messages(&derived, STATIC_SYSTEM_PROMPT, &tools_json)
    }

    /// Structured diff of the last turn's file edits (for the GUI diff viewer and API).
    pub fn last_turn_diff(&self) -> Value {
        let active = self.session.active_events_excluding_undone();
        let last_turn = active.iter().rev().find_map(|ev| match &ev.kind {
            SessionEventKind::FileSnapshotTaken { turn_id, .. } => Some(*turn_id),
            _ => None,
        });
        let Some(turn_id) = last_turn else {
            return json!({
                "ok": true,
                "turn_id": Value::Null,
                "files": [],
                "total_added": 0,
                "total_removed": 0,
                "can_rewind": false,
            });
        };
        let mut earliest: Vec<(PathBuf, Option<Vec<u8>>)> = Vec::new();
        let mut seen: HashSet<PathBuf> = HashSet::new();
        for ev in &active {
            if let SessionEventKind::FileSnapshotTaken { turn_id: t, snapshots } = &ev.kind {
                if *t == turn_id {
                    for snap in snapshots {
                        if seen.insert(snap.path.clone()) {
                            earliest.push((snap.path.clone(), snap.content.clone()));
                        }
                    }
                }
            }
        }
        let mut files: Vec<Value> = Vec::new();
        let mut total_add = 0usize;
        let mut total_rem = 0usize;
        for (path, before) in earliest {
            let old_bytes = before.unwrap_or_default();
            let old_text = String::from_utf8_lossy(&old_bytes).into_owned();
            let exists = path.exists();
            let new_bytes = if exists {
                fs::read(&path).unwrap_or_default()
            } else {
                Vec::new()
            };
            let new_text = String::from_utf8_lossy(&new_bytes).into_owned();
            if old_text == new_text {
                continue;
            }
            let rel = crate::tools::fs::display_rel_path(&self.workspace, &path);
            let status = if !exists {
                "deleted"
            } else if old_bytes.is_empty() {
                "created"
            } else {
                "modified"
            };
            let (hunks, added, removed) =
                crate::tools::fs::compute_diff_hunks(&rel, &old_text, &new_text);
            total_add += added;
            total_rem += removed;
            files.push(json!({
                "path": rel,
                "status": status,
                "added": added,
                "removed": removed,
                "hunks": hunks,
                "binary": false,
            }));
        }
        files.sort_by(|a, b| {
            a["path"]
                .as_str()
                .unwrap_or("")
                .cmp(b["path"].as_str().unwrap_or(""))
        });
        let has_turns = active
            .iter()
            .filter(|ev| matches!(ev.kind, SessionEventKind::FileSnapshotTaken { .. }))
            .count();
        json!({
            "ok": true,
            "turn_id": turn_id,
            "files": files,
            "total_added": total_add,
            "total_removed": total_rem,
            "can_rewind": has_turns > 0,
        })
    }

    pub fn subagent_summaries(&self) -> Vec<SubagentSummary> {
        self.subagents.summaries()
    }

    /// Non-blocking handle for reading subagent summaries while a turn is running.
    pub fn subagents_handle(&self) -> Arc<SubagentManager> {
        Arc::clone(&self.subagents)
    }

    pub fn shutdown(&mut self) {
        self.run_session_end_hook("other");
        self.cancel();
        for summary in self.subagents.summaries() {
            self.subagents.cancel(&summary.name);
        }
        self.tools.shutdown();
        self.mcp.lock().expect("lock mcp manager").shutdown();
        if self.auto_memory {
            let _ = crate::memory::auto_maintain(&self.workspace);
        }
    }

    fn run_session_end_hook(&self, reason: &str) {
        if !self.hooks.has_hooks("SessionEnd") {
            return;
        }
        let out = self.run_hooks("SessionEnd", vec![("reason", json!(reason))]);
        self.emit_hook_warnings(&out);
    }

    fn swap_session(&mut self, next: SessionStore) {
        self.hooks_session_started = false;
        let (mode, goal) = next.current_mode();
        let (sandbox, policy) = next
            .current_permissions()
            .unwrap_or((self.config.sandbox_mode, self.config.approval_policy));
        self.effort = next.meta().effort;
        self.mode = mode;
        self.goal = goal;
        self.next_turn_id = next.latest_turn_id() + 1;
        {
            let mut guard = self.permissions.lock().expect("lock permissions");
            guard.set_sandbox(sandbox);
            guard.set_policy(policy);
        }
        *self
            .parent_session_id
            .write()
            .expect("write parent_session_id") = next.id().to_string();
        self.cache_guard = CacheGuard::new(
            self.effort,
            STATIC_SYSTEM_PROMPT,
            &canonical_tools_json(),
        );
        self.last_cache_audit = None;
        self.pending_mode_reminder = None;
        self.loop_guard.reset();
        self.session = next;
    }

    fn prepare_and_append_user_turn(&mut self, user_text: &str) -> Result<()> {
        let is_first_user_turn = !self.session.active_events_excluding_undone().iter().any(|ev| {
            matches!(
                &ev.kind,
                SessionEventKind::MessageAdded {
                    message,
                    transient_context: false,
                } if message.role == Role::User
            ) || matches!(&ev.kind, SessionEventKind::CompactionSummary { .. })
        });

        if is_first_user_turn {
            self.session.retitle_from_prompt(user_text)?;
        }

        // Hot reload: rescan skill roots each prompt so added/removed/edited skills
        // (including allowed-tools metadata) take effect without a daemon restart.
        self.skills
            .write()
            .expect("write skill registry")
            .reload();
        let latest_digest = self.session.latest_skills_digest().map(ToOwned::to_owned);
        let (skills_update, expanded_skills, gesture_allowed_tools) = {
            let reg = self.skills.read().expect("read skill registry");
            let update = reg.format_catalog_if_changed(latest_digest.as_deref());
            let expanded = reg.expand_user_gestures(user_text);
            let mut allowed: Vec<String> = Vec::new();
            for (name, _) in &expanded {
                allowed.extend(reg.allowed_tools_for(name));
            }
            (update, expanded, allowed)
        };
        add_temp_allow_rules(&self.permissions, &self.temp_allow_rules, &gesture_allowed_tools);

        let instructions = discover_project_instructions(&self.workspace);
        let instructions_digest = instructions.as_ref().map(|s| sha256_hex(s));

        let mut body = String::new();
        if is_first_user_turn {
            let branch = detect_git_branch(&self.workspace);
            let catalog_str = skills_update.as_ref().map(|(_, c)| c.as_str());
            let initial_ctx = format_initial_context(
                &self.workspace,
                branch.as_deref(),
                instructions.as_deref(),
                catalog_str,
            );
            body.push_str(&initial_ctx);
            body.push_str("\n\n");
            if let Some((digest, _)) = &skills_update {
                self.session.append(SessionEventKind::SkillsDigest {
                    digest: digest.clone(),
                })?;
            }
            if let Some(digest) = &instructions_digest {
                self.session
                    .append(SessionEventKind::InstructionsDigest {
                        digest: digest.clone(),
                    })?;
            }
        } else {
            if let Some((digest, catalog)) = &skills_update {
                let reminder = format!(
                    "<system-reminder>\nSkills catalog updated:\n{catalog}\n</system-reminder>"
                );
                self.session.append(SessionEventKind::MessageAdded {
                    message: ChatMessage::user(reminder),
                    transient_context: false,
                })?;
                self.session.append(SessionEventKind::SkillsDigest {
                    digest: digest.clone(),
                })?;
            }
            let prev_instructions_digest = self
                .session
                .latest_instructions_digest()
                .map(ToOwned::to_owned);
            if let (Some(new_instr), Some(new_digest)) =
                (instructions.as_ref(), instructions_digest.as_ref())
            {
                if prev_instructions_digest.as_deref() != Some(new_digest.as_str()) {
                    let reminder = format!(
                        "<system-reminder>\nProject instructions changed (refreshed context):\n{new_instr}\n</system-reminder>"
                    );
                    self.session.append(SessionEventKind::MessageAdded {
                        message: ChatMessage::user(reminder),
                        transient_context: true,
                    })?;
                    self.session
                        .append(SessionEventKind::InstructionsDigest {
                            digest: new_digest.clone(),
                        })?;
                }
            }
        }

        if let Some(ws_notice) = self.pending_workspace_notice.take() {
            if !is_first_user_turn {
                self.session.append(SessionEventKind::MessageAdded {
                    message: ChatMessage::user(ws_notice),
                    transient_context: false,
                })?;
            }
        }

        if let Some(mode_reminder) = self.pending_mode_reminder.take() {
            if is_first_user_turn {
                body.push_str(&mode_reminder);
                body.push_str("\n\n");
            } else {
                self.session.append(SessionEventKind::MessageAdded {
                    message: ChatMessage::user(mode_reminder),
                    transient_context: false,
                })?;
            }
        }

        body.push_str(user_text);
        for (_name, skill_block) in expanded_skills {
            body.push_str("\n\n");
            body.push_str(&skill_block);
        }

        self.session.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user(body),
            transient_context: false,
        })?;
        Ok(())
    }

    fn execute_tool_batch(&self, calls: &[ToolCall], turn_id: u64) -> Vec<ToolOutcome> {
        let mut results: Vec<Option<ToolOutcome>> = (0..calls.len()).map(|_| None).collect();
        let base_seq = self.session.last_seq();
        let mut i = 0;

        while i < calls.len() {
            let parsed_i = parse_tool_args(&calls[i].arguments);
            if classify_concurrency(&calls[i].name, &parsed_i) == ToolConcurrency::ReadOnly {
                let start = i;
                while i < calls.len() {
                    let parsed = parse_tool_args(&calls[i].arguments);
                    if classify_concurrency(&calls[i].name, &parsed) != ToolConcurrency::ReadOnly {
                        break;
                    }
                    i += 1;
                }
                let batch = &calls[start..i];
                for call in batch {
                    self.emit(AgentEvent::ToolCallStarted { call: call.clone() });
                }

                let mut batch_outcomes = Vec::with_capacity(batch.len());
                let max_parallel = self.config.max_parallel_tool_calls.clamp(1, 32);
                thread::scope(|scope| {
                    for window_start in (0..batch.len()).step_by(max_parallel) {
                        let window_end = (window_start + max_parallel).min(batch.len());
                        let mut handles = Vec::with_capacity(window_end - window_start);
                        for offset in window_start..window_end {
                            let call = &batch[offset];
                            let seq = base_seq + (start + offset) as u64 + 1;
                            handles.push(scope.spawn(move || {
                                self.run_single_tool(call, seq, turn_id)
                            }));
                        }
                        for h in handles {
                            batch_outcomes.push(h.join().expect("read-only tool thread panicked"));
                        }
                    }
                });

                for (offset, outcome) in batch_outcomes.into_iter().enumerate() {
                    results[start + offset] = Some(outcome);
                }
            } else {
                let call = &calls[i];
                self.emit(AgentEvent::ToolCallStarted { call: call.clone() });
                let seq = base_seq + i as u64 + 1;
                let outcome = self.run_single_tool(call, seq, turn_id);
                results[i] = Some(outcome);
                i += 1;
            }
        }

        results.into_iter().flatten().collect()
    }

    /// Handles the plan-mode only `exit_plan_mode` tool: saves the submitted plan, asks the
    /// user to approve it (except in unattended autonomy), and reports approval so the caller
    /// can switch the session to build mode after the step.
    fn run_exit_plan_mode(
        &self,
        call: &ToolCall,
        args: &Value,
        turn_id: u64,
        started: Instant,
    ) -> ToolOutcome {
        let elapsed = || started.elapsed().as_secs_f64() * 1000.0;
        if self.mode != AgentMode::Plan {
            return ToolOutcome {
                call: call.clone(),
                output: ToolOutput::err("exit_plan_mode is only available in plan mode"),
                duration_ms: elapsed(),
            };
        }
        let plan_arg = args
            .get("plan")
            .and_then(Value::as_str)
            .map(str::trim)
            .unwrap_or("")
            .to_string();
        if !plan_arg.is_empty() {
            if let Err(err) = self.save_plan(&plan_arg) {
                return ToolOutcome {
                    call: call.clone(),
                    output: ToolOutput::err(format!("failed to save plan: {err}")),
                    duration_ms: elapsed(),
                };
            }
        }
        let plan_text = if !plan_arg.is_empty() {
            plan_arg
        } else {
            self.load_plan().unwrap_or_default()
        };
        if plan_text.trim().is_empty() {
            return ToolOutcome {
                call: call.clone(),
                output: ToolOutput::err("exit_plan_mode needs a non-empty 'plan' argument or a saved plan"),
                duration_ms: elapsed(),
            };
        }
        let (_, policy) = self.permissions();
        let approved = if matches!(policy, ApprovalPolicy::Unattended) {
            true
        } else {
            let req_id = format!("t{turn_id}-{}-exit-plan", call.id);
            let summary = "Approve the plan and switch to build mode?".to_string();
            let details = format!("Plan:\n{plan_text}");
            let (ok, feedback) = self.wait_for_approval(&req_id, "exit_plan_mode", args, summary, details);
            if ok {
                true
            } else if self.cancel.load(Ordering::Relaxed) {
                return ToolOutcome {
                    call: call.clone(),
                    output: ToolOutput::cancelled("plan approval cancelled"),
                    duration_ms: elapsed(),
                };
            } else {
                let mut msg = "plan rejected by user; stay in plan mode and revise it".to_string();
                if !feedback.trim().is_empty() {
                    msg.push_str("\nUser feedback: ");
                    msg.push_str(feedback.trim());
                }
                return ToolOutcome {
                    call: call.clone(),
                    output: ToolOutput::err(msg),
                    duration_ms: elapsed(),
                };
            }
        };
        if approved {
            return ToolOutcome {
                call: call.clone(),
                output: ToolOutput::ok(format!(
                    "Plan approved. Leaving plan mode and switching to build mode; proceed with implementation. Plan saved to {}.",
                    self.plan_path().display()
                )),
                duration_ms: elapsed(),
            };
        }
        ToolOutcome {
            call: call.clone(),
            output: ToolOutput::err("plan was not approved"),
            duration_ms: elapsed(),
        }
    }

    fn run_single_tool(&self, call: &ToolCall, seq: u64, turn_id: u64) -> ToolOutcome {
        let started = Instant::now();
        let mut args = parse_tool_args(&call.arguments);

        if self.cancel.load(Ordering::Relaxed) {
            return ToolOutcome {
                call: call.clone(),
                output: ToolOutput::cancelled("cancelled"),
                duration_ms: 0.0,
            };
        }

        if call.name == "exit_plan_mode" {
            return self.run_exit_plan_mode(call, &args, turn_id, started);
        }

        // PreToolUse hooks: deny, ask/allow override, or rewrite input.
        let mut hook_permission: Option<HookPermission> = None;
        let mut hook_permission_reason: Option<String> = None;
        let mut hook_context: Option<String> = None;
        if self.hooks.has_hooks("PreToolUse") {
            let out = self.run_hooks(
                "PreToolUse",
                vec![
                    ("toolName", json!(call.name)),
                    ("tool_name", json!(call.name)),
                    ("toolInput", args.clone()),
                    ("tool_input", args.clone()),
                    ("toolCallId", json!(call.id)),
                    ("tool_call_id", json!(call.id)),
                ],
            );
            self.emit_hook_warnings(&out);
            if out.blocked {
                let reason = out
                    .block_reason
                    .unwrap_or_else(|| "blocked by PreToolUse hook".to_string());
                return ToolOutcome {
                    call: call.clone(),
                    output: ToolOutput::err(format!("Blocked by PreToolUse hook: {reason}")),
                    duration_ms: started.elapsed().as_secs_f64() * 1000.0,
                };
            }
            if let Some(updated) = out.updated_input {
                if updated.is_object() {
                    args = updated;
                }
            }
            hook_permission = out.permission;
            hook_permission_reason = out.permission_reason;
            hook_context = out.additional_context;
        }

        let plan_mode = self.mode == AgentMode::Plan;
        let decision = {
            let guard = self.permissions.lock().expect("lock permissions");
            let mut d = guard.check(&call.name, &args, plan_mode);
            match hook_permission {
                Some(HookPermission::Deny) => {
                    d = Decision::Deny {
                        reason: hook_permission_reason
                            .clone()
                            .unwrap_or_else(|| format!("tool '{}' denied by PreToolUse hook", call.name)),
                    };
                }
                Some(HookPermission::Allow) if matches!(d, Decision::Ask { .. }) && !plan_mode => {
                    d = Decision::Allow;
                }
                Some(HookPermission::Ask) if matches!(d, Decision::Allow) => {
                    d = Decision::Ask {
                        summary: format!("approval required by PreToolUse hook for '{}'", call.name),
                        details: args.to_string(),
                    };
                }
                _ => {}
            }
            d
        };

        let mut allowed = false;
        let mut output = match decision {
            Decision::Allow => {
                allowed = true;
                ToolOutput::ok("")
            }
            Decision::Deny { reason } => ToolOutput::err(reason),
            Decision::Ask { summary, details } => {
                let mut hook_decision: Option<HookPermission> = None;
                let mut hook_reason: Option<String> = None;
                if self.hooks.has_hooks("PermissionRequest") {
                    let out = self.run_hooks(
                        "PermissionRequest",
                        vec![
                            ("toolName", json!(call.name)),
                            ("tool_name", json!(call.name)),
                            ("toolInput", args.clone()),
                            ("tool_input", args.clone()),
                            ("toolCallId", json!(call.id)),
                            ("tool_call_id", json!(call.id)),
                            ("summary", json!(summary)),
                            ("details", json!(details)),
                        ],
                    );
                    self.emit_hook_warnings(&out);
                    if out.blocked {
                        hook_decision = Some(HookPermission::Deny);
                        hook_reason = out.block_reason;
                    } else if out.permission.is_some() {
                        hook_decision = out.permission;
                        hook_reason = out.permission_reason;
                    }
                }
                match hook_decision {
                    Some(HookPermission::Allow) => {
                        allowed = true;
                        ToolOutput::ok("")
                    }
                    Some(HookPermission::Deny) => {
                        let reason = hook_reason.unwrap_or_else(|| "denied by PermissionRequest hook".to_string());
                        ToolOutput::err(format!("approval denied by hook for '{}': {reason}", call.name))
                    }
                    _ => {
                        let req_id = format!("t{turn_id}-{}-{}", seq, call.id);
                        let (approved, feedback) = self
                            .wait_for_approval(&req_id, &call.name, &args, summary.clone(), details);
                        if approved {
                            allowed = true;
                            ToolOutput::ok("")
                        } else if self.cancel.load(Ordering::Relaxed) {
                            ToolOutput::cancelled("approval cancelled")
                        } else {
                            let mut msg = format!("approval denied for '{}': {summary}", call.name);
                            if !feedback.trim().is_empty() {
                                msg.push_str("\nUser feedback: ");
                                msg.push_str(feedback.trim());
                            }
                            ToolOutput::err(msg)
                        }
                    }
                }
            }
        };
        if allowed {
            if call.name == "question" {
                output = self.run_question_tool(turn_id, seq, &args);
            } else if call.name == "run_code" {
                output = self.run_code_tool(&call.id, &args, seq, turn_id);
            } else {
                let ctx = ToolContext {
                    workspace: self.workspace.clone(),
                    session_dir: self.session.dir().to_path_buf(),
                    seq,
                    read_default_lines: self.config.read_default_lines,
                    read_max_bytes: self.config.read_max_bytes,
                    spill_max_bytes: self.config.spill_max_bytes,
                    bash_timeout_ms: self.config.bash_timeout_ms,
                    cancel: Arc::clone(&self.cancel),
                };
                output = self.tools.execute(&call.name, &args, &ctx);
            }
        }

        // PostToolUse / PostToolUseFailure hooks.
        let post_event = if output.is_error {
            "PostToolUseFailure"
        } else {
            "PostToolUse"
        };
        if self.hooks.has_hooks(post_event) {
            let mut fields: Vec<(&str, Value)> = vec![
                ("toolName", json!(call.name)),
                ("tool_name", json!(call.name)),
                ("toolInput", args.clone()),
                ("tool_input", args.clone()),
                ("toolCallId", json!(call.id)),
                ("tool_call_id", json!(call.id)),
                (
                    "toolResponse",
                    json!({"content": output.content, "isError": output.is_error}),
                ),
                (
                    "tool_response",
                    json!({"content": output.content, "isError": output.is_error}),
                ),
            ];
            if output.is_error {
                fields.push(("error", json!({"message": output.content})));
            }
            let out = self.run_hooks(post_event, fields);
            self.emit_hook_warnings(&out);
            if out.blocked {
                let reason = out
                    .block_reason
                    .unwrap_or_else(|| format!("blocked by {post_event} hook"));
                output.content = format!("{}\n\n[{post_event} hook] {reason}", output.content);
            } else if let Some(updated) = out.updated_output {
                output.content = updated;
            }
            if let Some(ctx) = out.additional_context {
                output
                    .content
                    .push_str(&format!("\n\n<hook_context>\n{ctx}\n</hook_context>"));
            }
        }
        if let Some(ctx) = hook_context {
            output
                .content
                .push_str(&format!("\n\n<hook_context>\n{ctx}\n</hook_context>"));
        }

        let cancelled = output.cancelled
            || (output.is_error && output.content.to_ascii_lowercase().contains("cancel"));
        output.meta.tokens = estimate_tokens(&output.content);
        output.meta.cancelled = cancelled;

        ToolOutcome {
            call: call.clone(),
            output,
            duration_ms: started.elapsed().as_secs_f64() * 1000.0,
        }
    }

    fn run_code_tool(&self, call_id: &str, args: &Value, seq: u64, turn_id: u64) -> ToolOutput {
        let Some(code) = args.get("code").and_then(Value::as_str) else {
            return ToolOutput::err("run_code: missing required string parameter 'code'");
        };
        let timeout_ms = args.get("timeout_ms").and_then(Value::as_u64);
        let mut snapshots: Vec<FileSnapshot> = Vec::new();
        let mut todos: Option<Vec<TodoItem>> = None;
        let mut meta = crate::types::ToolResultMeta::default();
        let mut call_index: u64 = 0;
        let result = crate::code_mode::execute(
            code,
            timeout_ms,
            &self.cancel,
            &self.workspace,
            &std::env::temp_dir(),
            |name, sub_args| {
                call_index += 1;
                let sub_seq = seq.saturating_mul(1000).saturating_add(call_index);
                let subcall = ToolCall {
                    id: format!("{call_id}:{call_index}"),
                    name: name.to_string(),
                    arguments: serde_json::to_string(sub_args)
                        .unwrap_or_else(|_| "{}".to_string()),
                };
                let outcome = self.run_single_tool(&subcall, sub_seq, turn_id);
                let cancelled = outcome.output.cancelled || outcome.output.meta.cancelled;
                let is_error = outcome.output.is_error;
                let content = outcome.output.content;
                snapshots.extend(outcome.output.snapshots);
                if outcome.output.todos.is_some() {
                    todos = outcome.output.todos;
                }
                let sub_meta = outcome.output.meta;
                meta.diffs.extend(sub_meta.diffs);
                meta.added_lines += sub_meta.added_lines;
                meta.removed_lines += sub_meta.removed_lines;
                if meta.exit_code.is_none() {
                    meta.exit_code = sub_meta.exit_code;
                }
                if meta.job_id.is_none() {
                    meta.job_id = sub_meta.job_id;
                }
                crate::code_mode::SubcallResult {
                    content,
                    is_error,
                    cancelled,
                }
            },
        );
        let mut output = ToolOutput {
            content: result.content,
            is_error: result.is_error,
            cancelled: result.cancelled,
            meta,
            snapshots,
            todos,
        };
        let spill_max = self.config.spill_max_bytes;
        if output.content.len() > spill_max {
            let spilled = crate::spill::maybe_spill(
                self.session.dir(),
                seq,
                "run_code",
                &output.content,
                spill_max,
            );
            output.content = spilled.content;
            output.meta.spilled_path = spilled.spilled_path;
            output.meta.omitted_bytes = spilled.omitted_bytes;
        }
        output
    }

    fn run_question_tool(&self, turn_id: u64, seq: u64, args: &Value) -> ToolOutput {
        let questions = match args.get("questions") {
            Some(Value::Array(arr)) if !arr.is_empty() => Value::Array(arr.clone()),
            _ => return ToolOutput::err("question: 'questions' must be a non-empty array"),
        };
        let request_id = format!("q{turn_id}-{seq}");
        let (tx, rx) = mpsc::channel::<Value>();
        self.pending_questions
            .lock()
            .expect("lock pending_questions")
            .insert(request_id.clone(), tx);
        self.emit(AgentEvent::QuestionRequired {
            request_id: request_id.clone(),
            questions: questions.clone(),
        });
        self.notify_hooks(
            "question",
            "Agent question",
            "Agent is waiting for your answer to a question.",
            Some(("question", questions.clone())),
        );
        let result = loop {
            if self.cancel.load(Ordering::Relaxed) {
                break None;
            }
            match rx.recv_timeout(Duration::from_millis(APPROVAL_POLL_MS)) {
                Ok(answer) => break Some(answer),
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break None,
            }
        };
        self.pending_questions
            .lock()
            .expect("lock pending_questions")
            .remove(&request_id);
        match result {
            Some(answer) => {
                self.emit(AgentEvent::QuestionResolved {
                    request_id,
                    answer: Some(answer.clone()),
                    cancelled: false,
                });
                ToolOutput::ok(format_questions_answer(&questions, &answer))
            }
            None => {
                self.emit(AgentEvent::QuestionResolved {
                    request_id,
                    answer: None,
                    cancelled: true,
                });
                ToolOutput::cancelled("question cancelled")
            }
        }
    }

    fn wait_for_approval(
        &self,
        request_id: &str,
        tool: &str,
        args: &Value,
        summary: String,
        details: String,
    ) -> (bool, String) {
        let (tx, rx) = mpsc::channel::<bool>();
        self.pending_approval_meta
            .lock()
            .expect("lock pending_approval_meta")
            .insert(request_id.to_string(), (tool.to_string(), args.clone()));
        self.pending_approvals
            .lock()
            .expect("lock pending_approvals")
            .insert(request_id.to_string(), tx);

        self.append_approval_audit(json!({
            "type": "asked",
            "request_id": request_id,
            "tool": tool,
            "summary": summary,
            "details": details,
        }));

        self.emit(AgentEvent::ApprovalRequired {
            request_id: request_id.to_string(),
            tool: tool.to_string(),
            summary: summary.clone(),
            details: details.clone(),
        });
        self.notify_hooks(
            "permission_prompt",
            "Approval required",
            &format!("Approval required for tool '{tool}': {summary}"),
            Some(("toolName", json!(tool))),
        );

        let result = loop {
            if self.cancel.load(Ordering::Relaxed) {
                self.pending_approvals
                    .lock()
                    .expect("lock pending_approvals")
                    .remove(request_id);
                break false;
            }
            match rx.recv_timeout(Duration::from_millis(APPROVAL_POLL_MS)) {
                Ok(approved) => break approved,
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => break false,
            }
        };
        self.pending_approval_meta
            .lock()
            .expect("lock pending_approval_meta")
            .remove(request_id);
        let feedback = self
            .pending_approval_feedback
            .lock()
            .expect("lock approval_feedback")
            .remove(request_id)
            .unwrap_or_default();
        self.append_approval_audit(json!({
            "type": "decided",
            "request_id": request_id,
            "tool": tool,
            "approved": result,
            "cancelled": self.cancel.load(Ordering::Relaxed),
            "feedback": feedback,
        }));
        (result, feedback)
    }

    /// Append a log-only approval audit record under `<session_dir>/approvals.jsonl` (0600).
    fn append_approval_audit(&self, mut record: Value) {
        static AUDIT_SEQ: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
        let ts = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0);
        if let Some(obj) = record.as_object_mut() {
            obj.insert("ts_ms".to_string(), json!(ts));
            obj.insert(
                "seq".to_string(),
                json!(AUDIT_SEQ.fetch_add(1, Ordering::Relaxed)),
            );
        }
        let path = self.session.dir().join("approvals.jsonl");
        if let Ok(mut file) = fs::OpenOptions::new().create(true).append(true).open(&path) {
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
            }
            if let Ok(line) = serde_json::to_string(&record) {
                let _ = writeln!(file, "{line}");
            }
        }
    }

    fn pre_compact_hook(&self, trigger: &str) -> bool {
        if !self.hooks.has_hooks("PreCompact") {
            return true;
        }
        let out = self.run_hooks("PreCompact", vec![("trigger", json!(trigger))]);
        self.emit_hook_warnings(&out);
        if out.blocked {
            return false;
        }
        if let Some(ctx) = out.additional_context {
            self.emit_notice("info", format!("PreCompact hook: {ctx}"));
        }
        true
    }

    fn post_compact_hook(&self, trigger: &str, summary: &str) {
        if !self.hooks.has_hooks("PostCompact") {
            return;
        }
        let out = self.run_hooks(
            "PostCompact",
            vec![("trigger", json!(trigger)), ("compactSummary", json!(summary))],
        );
        self.emit_hook_warnings(&out);
        if let Some(ctx) = out.additional_context {
            self.emit_notice("info", format!("PostCompact hook: {ctx}"));
        }
    }

    fn emit_compacted(&self, report: &crate::compaction::CompactionReport) {
        let preview_end = floor_char_boundary(&report.summary, 240);
        self.emit(AgentEvent::Compacted {
            tokens_before: report.tokens_before,
            tokens_after: report.tokens_after,
            cache_reused_tokens: report.cache_reused_tokens,
            summary_preview: report.summary[..preview_end].to_string(),
        });
    }

    fn emit_notice(&self, level: &str, text: String) {
        self.emit(AgentEvent::Notice {
            level: level.to_string(),
            text,
        });
    }
}

/// Formats a user's answer to `question` into concise model-readable text.
pub fn format_questions_answer(questions: &Value, answer: &Value) -> String {
    let mut lines: Vec<String> = Vec::new();
    let qs = questions.as_array().cloned().unwrap_or_default();
    let answers = answer
        .get("answers")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if !answers.is_empty() {
        for (i, ans) in answers.iter().enumerate() {
            let q_text = ans
                .get("question")
                .and_then(Value::as_str)
                .or_else(|| {
                    qs.get(i)
                        .and_then(|q| q.get("question"))
                        .and_then(Value::as_str)
                })
                .unwrap_or("");
            let selected: Vec<String> = ans
                .get("selected")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(|v| match v {
                            Value::String(s) => Some(s.clone()),
                            other => Some(other.to_string()),
                        })
                        .collect()
                })
                .unwrap_or_default();
            let text = ans
                .get("text")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|t| !t.is_empty());
            let mut parts = selected;
            if let Some(t) = text {
                parts.push(t.to_string());
            }
            let joined = if parts.is_empty() {
                "(no answer)".to_string()
            } else {
                parts.join(", ")
            };
            if q_text.is_empty() {
                lines.push(format!("- {joined}"));
            } else {
                lines.push(format!("- {q_text}: {joined}"));
            }
        }
    } else {
        lines.push(answer.to_string());
    }
    format!("User answered:\n{}", lines.join("\n"))
}

fn parse_tool_args(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| Value::Object(Map::new()))
}

fn estimate_total_prompt_tokens(tools_json: &str, messages: &[ChatMessage]) -> usize {
    estimate_tokens(tools_json) + messages.iter().map(estimate_message_tokens).sum::<usize>()
}

fn is_builtin_slash_command(trimmed: &str) -> bool {
    let Some(rest) = trimmed.strip_prefix('/') else {
        return false;
    };
    let cmd = rest.split_whitespace().next().unwrap_or("");
    BUILTIN_COMMANDS.contains(&cmd)
}

fn detect_git_branch(workspace: &Path) -> Option<String> {
    let mut child = Command::new("git")
        .args(["rev-parse", "--abbrev-ref", "HEAD"])
        .current_dir(workspace)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .ok()?;

    let deadline = Instant::now() + GIT_BRANCH_TIMEOUT;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                if !status.success() {
                    return None;
                }
                let mut stdout = String::new();
                if let Some(mut pipe) = child.stdout.take() {
                    let _ = pipe.read_to_string(&mut stdout);
                }
                let branch = stdout.trim();
                return (!branch.is_empty()).then(|| branch.to_string());
            }
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    return None;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => return None,
        }
    }
}

fn discover_project_instructions(workspace: &Path) -> Option<String> {
    let mut candidates: Vec<(String, PathBuf)> = Vec::new();
    let home = std::env::var_os("HOME").map(PathBuf::from);

    // 1. Parent directory instructions (outermost -> nearest), Claude Code style.
    // Skip the user's home directory itself to avoid pulling global agent files.
    let ws_abs = workspace
        .canonicalize()
        .unwrap_or_else(|_| workspace.to_path_buf());
    let mut ancestors: Vec<PathBuf> = Vec::new();
    let mut cur = ws_abs.parent();
    while let Some(dir) = cur {
        if dir.as_os_str().is_empty() {
            break;
        }
        if home.as_deref() == Some(dir) {
            cur = dir.parent();
            continue;
        }
        ancestors.push(dir.to_path_buf());
        cur = dir.parent();
    }
    ancestors.reverse();
    for dir in ancestors {
        for name in ["AGENTS.md", "CLAUDE.md"] {
            let path = dir.join(name);
            if path.is_file() {
                candidates.push((format!("parent:{}", path.display()), path));
            }
        }
    }

    // 2. Workspace root instructions.
    candidates.extend([
        ("AGENTS.md".to_string(), workspace.join("AGENTS.md")),
        ("CLAUDE.md".to_string(), workspace.join("CLAUDE.md")),
        (
            ".apsis/instructions.md".to_string(),
            workspace.join(".apsis/instructions.md"),
        ),
        (
            ".apsis/memory.md".to_string(),
            workspace.join(".apsis/memory.md"),
        ),
    ]);

    // 2b. Nested AGENTS.md / CLAUDE.md files up to depth 2 (sorted, bounded).
    let mut nested: Vec<PathBuf> = Vec::new();
    collect_nested_instruction_files(workspace, 0, &mut nested);
    nested.sort();
    for path in nested.into_iter().take(8) {
        let label = path
            .strip_prefix(workspace)
            .map(|r| r.display().to_string())
            .unwrap_or_else(|_| path.display().to_string());
        candidates.push((label, path));
    }

    // 3. Project rule files under `.apsis/rules/*.md` (sorted).
    let rules_dir = workspace.join(".apsis/rules");
    if let Ok(rd) = fs::read_dir(&rules_dir) {
        let mut files: Vec<PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md")
            })
            .collect();
        files.sort();
        for path in files {
            let label = path
                .strip_prefix(workspace)
                .map(|r| r.display().to_string())
                .unwrap_or_else(|_| path.display().to_string());
            candidates.push((label, path));
        }
    }

    // 3b. Plugin-provided instruction files (project and user plugins).
    let plugin_discovery = crate::plugins::discover(workspace);
    for plugin in plugin_discovery.plugins {
        for path in plugin.instructions {
            if !path.is_file() {
                continue;
            }
            let rel = path
                .strip_prefix(&plugin.root)
                .map(|r| r.display().to_string())
                .unwrap_or_else(|_| path.display().to_string());
            candidates.push((format!("plugin:{}:{rel}", plugin.name), path));
        }
    }

    // 4. Global user-level instructions (lowest precedence, concatenated last).
    if let Some(home) = &home {
        for name in ["AGENTS.md", "instructions.md", "memory.md"] {
            candidates.push((
                format!("user:~/.apsis/{name}"),
                home.join(".apsis").join(name),
            ));
        }
    }

    let mut combined = String::new();
    for (label, path) in candidates {
        if !path.is_file() {
            continue;
        }
        let Ok(content) = fs::read_to_string(&path) else {
            continue;
        };
        let expanded = expand_markdown_imports(&content, workspace, 0);
        let trimmed = expanded.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !combined.is_empty() {
            combined.push_str("\n\n");
        }
        combined.push_str(&format!("## {label}\n{trimmed}"));
    }

    if let Some(mem_ctx) = crate::memory::render_context(workspace) {
        if !combined.is_empty() {
            combined.push_str("\n\n");
        }
        combined.push_str("## auto:memory\n");
        combined.push_str(&mem_ctx);
    }

    if combined.is_empty() {
        return None;
    }

    if combined.len() > MAX_PROJECT_INSTRUCTIONS_BYTES {
        let cut = floor_char_boundary(&combined, MAX_PROJECT_INSTRUCTIONS_BYTES);
        combined.truncate(cut);
        combined.push_str(&format!(
            "\n... [truncated at {MAX_PROJECT_INSTRUCTIONS_BYTES} bytes]"
        ));
    }

    Some(combined)
}

/// Collects nested `AGENTS.md` / `CLAUDE.md` files up to depth 2, skipping vendor and
/// hidden directories so large repositories do not flood the instruction block.
fn collect_nested_instruction_files(dir: &Path, depth: usize, out: &mut Vec<PathBuf>) {
    if depth >= 2 {
        return;
    }
    let Ok(rd) = fs::read_dir(dir) else {
        return;
    };
    let mut children: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    children.sort();
    for child in children {
        let Some(name) = child.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.starts_with('.')
            || matches!(
                name,
                "target" | "node_modules" | "dist" | "build" | "vendor" | "out"
            )
        {
            continue;
        }
        for fname in ["AGENTS.md", "CLAUDE.md"] {
            let candidate = child.join(fname);
            if candidate.is_file() {
                out.push(candidate);
            }
        }
        collect_nested_instruction_files(&child, depth + 1, out);
    }
}

/// Expands simple `@relative/path.md` import lines (outside code fences), depth <= 2.
fn expand_markdown_imports(text: &str, workspace: &Path, depth: usize) -> String {
    if depth > 2 {
        return text.to_string();
    }
    let mut out = String::new();
    let mut in_fence = false;
    for line in text.lines() {
        let trimmed = line.trim();
        if trimmed.starts_with("```") {
            in_fence = !in_fence;
            out.push_str(line);
            out.push('\n');
            continue;
        }
        if !in_fence {
            if let Some(rel) = trimmed.strip_prefix('@') {
                let rel = rel.trim();
                if !rel.is_empty()
                    && !rel.starts_with('/')
                    && !rel.contains("..")
                    && rel.chars().all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-' | '/'))
                {
                    let candidate = workspace.join(rel);
                    if candidate.is_file() {
                        if let Ok(imported) = fs::read_to_string(&candidate) {
                            let expanded = expand_markdown_imports(&imported, workspace, depth + 1);
                            out.push_str(&format!("<!-- import: {rel} -->\n"));
                            out.push_str(expanded.trim_end());
                            out.push('\n');
                            continue;
                        }
                    }
                }
            }
        }
        out.push_str(line);
        out.push('\n');
    }
    out
}

fn help_text() -> String {
    "\
Commands:
  /help                                  Show this help
  /new, /clear                           Start a new session
  /compact [instructions]                Compact context (KV-cache safe)
  /prune [keep]                          Prune old tool outputs locally (microcompact)
  /plan [msg]                            Switch to read-only plan mode
  /build                                 Switch to build mode
  /goal <objective|off>                  Toggle autonomous goal mode
  /effort <off|low|high|xhigh>           Set reasoning effort (warns: invalidates cache)
  /temp <0..2>                           Set sampling temperature
  /permission [safe|default|auto|never|yolo|sandbox <m>|approval <p>]
  /permissions [list|add|remove <allow|ask|deny> <pattern>]  Manage wildcard rules
  /autonomy [on|off|status]              Toggle full autonomy (no approval prompts)
  /mcp [reload]                          List or reload MCP servers
  /skills                                List discovered skills
  /sessions                              List saved sessions
  /resume <id>                           Resume a saved session
  /fork                                  Fork current session (keeps root lineage)
  /undo                                  Undo last file-editing turn
  /rewind [N]                            Undo last N turns (restores files)
  /diff                                  Summarize file changes of the last turn
  /rename <title>                        Rename current session
  /remember [type] <fact>                Save a fact to .apsis/memory/ (auto-memory)
  /memory [list|search|add|forget|consolidate|auto] Manage persisted auto-memory
  /plugins                               List plugin manifests and validation errors
  /init                                  Create AGENTS.md template
  /context                               Show context token breakdown
  /doctor                                Check workspace/engine/tools readiness
  /stats                                 Show session & cache stats
  /hooks                                 List configured hook events
  /tasks                                 Show the persisted task board
  /exit                                  Exit
Custom commands: .apsis/commands/*.md (invoked as /name args)"
        .to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::CacheTier;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::io::{BufRead, BufReader, Write};
    use std::net::TcpListener;
    use std::time::{SystemTime, UNIX_EPOCH};

    enum MockReply {
        Sse {
            reasoning: Option<String>,
            content: Option<String>,
            tool_calls: Vec<(String, String, String)>, // (id, name, raw_args)
            finish_reason: String,
            prompt_tokens: usize,
            cached_tokens: usize,
            completion_tokens: usize,
        },
        HttpError {
            status: u16,
            reason: &'static str,
            retry_after: Option<&'static str>,
            body: String,
        },
    }

    struct MockEngine {
        url: String,
        captured: Arc<Mutex<Vec<String>>>,
        handle: Option<thread::JoinHandle<()>>,
    }

    impl MockEngine {
        fn start(replies: Vec<MockReply>) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind mock engine");
            let addr = listener.local_addr().unwrap();
            let captured = Arc::new(Mutex::new(Vec::new()));
            let captured_bg = Arc::clone(&captured);
            let mut queue: VecDeque<MockReply> = replies.into();

            let handle = thread::spawn(move || {
                while let Some(reply) = queue.pop_front() {
                    let Ok((stream, _)) = listener.accept() else {
                        break;
                    };
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut content_length = 0usize;
                    let mut line = String::new();
                    loop {
                        line.clear();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 {
                            break;
                        }
                        if line == "\r\n" || line == "\n" {
                            break;
                        }
                        if let Some((k, v)) = line.split_once(':') {
                            if k.eq_ignore_ascii_case("content-length") {
                                content_length = v.trim().parse().unwrap_or(0);
                            }
                        }
                    }
                    let mut body_buf = vec![0u8; content_length];
                    if content_length > 0 {
                        let _ = reader.read_exact(&mut body_buf);
                    }
                    let body_str = String::from_utf8_lossy(&body_buf).to_string();
                    captured_bg.lock().unwrap().push(body_str);

                    let mut out = stream;
                    match reply {
                        MockReply::HttpError {
                            status,
                            reason,
                            retry_after,
                            body,
                        } => {
                            let mut head = format!(
                                "HTTP/1.1 {status} {reason}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n",
                                body.len()
                            );
                            if let Some(ra) = retry_after {
                                head.push_str(&format!("Retry-After: {ra}\r\n"));
                            }
                            head.push_str("\r\n");
                            let _ = out.write_all(head.as_bytes());
                            let _ = out.write_all(body.as_bytes());
                            let _ = out.flush();
                        }
                        MockReply::Sse {
                            reasoning,
                            content,
                            tool_calls,
                            finish_reason,
                            prompt_tokens,
                            cached_tokens,
                            completion_tokens,
                        } => {
                            let head = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n";
                            let _ = out.write_all(head.as_bytes());
                            let _ = out.write_all(b": keepalive\n\n");

                            if let Some(r) = reasoning {
                                let chunk = json!({
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "reasoning_content": r },
                                        "finish_reason": null
                                    }]
                                });
                                let _ = out.write_all(format!("data: {chunk}\n\n").as_bytes());
                            }
                            if let Some(c) = content {
                                let chunk = json!({
                                    "choices": [{
                                        "index": 0,
                                        "delta": { "content": c },
                                        "finish_reason": null
                                    }]
                                });
                                let _ = out.write_all(format!("data: {chunk}\n\n").as_bytes());
                            }
                            for (idx, (id, name, raw_args)) in tool_calls.into_iter().enumerate() {
                                let chunk = json!({
                                    "choices": [{
                                        "index": 0,
                                        "delta": {
                                            "tool_calls": [{
                                                "index": idx,
                                                "id": id,
                                                "type": "function",
                                                "function": {
                                                    "name": name,
                                                    "arguments": raw_args
                                                }
                                            }]
                                        },
                                        "finish_reason": null
                                    }]
                                });
                                let _ = out.write_all(format!("data: {chunk}\n\n").as_bytes());
                            }
                            let final_chunk = json!({
                                "choices": [{
                                    "index": 0,
                                    "delta": {},
                                    "finish_reason": finish_reason
                                }],
                                "usage": {
                                    "prompt_tokens": prompt_tokens,
                                    "completion_tokens": completion_tokens,
                                    "total_tokens": prompt_tokens + completion_tokens,
                                    "prompt_tokens_details": {
                                        "cached_tokens": cached_tokens
                                    }
                                }
                            });
                            let _ = out.write_all(format!("data: {final_chunk}\n\n").as_bytes());
                            let _ = out.write_all(b"data: [DONE]\n\n");
                            let _ = out.flush();
                        }
                    }
                }
            });

            Self {
                url: format!("http://{addr}"),
                captured,
                handle: Some(handle),
            }
        }

        fn requests(&self) -> Vec<String> {
            self.captured.lock().unwrap().clone()
        }
    }

    impl Drop for MockEngine {
        fn drop(&mut self) {
            if let Some(h) = self.handle.take() {
                let _ = h.join();
            }
        }
    }

    fn temp_workspace(label: &str) -> (PathBuf, PathBuf) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let ws = std::env::temp_dir().join(format!(
            "apsis-agent-{label}-{}-{nanos}",
            std::process::id()
        ));
        let sessions = ws.join(".sessions");
        fs::create_dir_all(&sessions).unwrap();
        (ws, sessions)
    }

    fn make_agent(label: &str, engine_url: String) -> (AgentSession, PathBuf) {
        let (ws, sessions) = temp_workspace(label);
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions.clone();
        cfg.sandbox_mode = SandboxMode::WorkspaceWrite;
        cfg.approval_policy = ApprovalPolicy::Auto;
        let store = SessionStore::create(&sessions, &ws, &cfg.model, cfg.effort, None).unwrap();
        (AgentSession::new(cfg, ws.clone(), store), ws)
    }

    fn extract_raw_tools_slice(body: &str) -> &str {
        let marker = "\"tools\":";
        let start = body.find(marker).expect("body must contain tools field") + marker.len();
        let bytes = body.as_bytes();
        let mut depth = 0i32;
        let mut in_str = false;
        let mut escape = false;
        for (i, &b) in bytes[start..].iter().enumerate() {
            if in_str {
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    in_str = false;
                }
                continue;
            }
            match b {
                b'"' => in_str = true,
                b'[' => depth += 1,
                b']' => {
                    depth -= 1;
                    if depth == 0 {
                        return &body[start..start + i + 1];
                    }
                }
                _ => {}
            }
        }
        panic!("unterminated tools JSON array");
    }

    #[test]
    fn set_workspace_rebinds_workspace_permissions_and_session_meta() {
        let (mut agent, ws_a) = make_agent("cwd-switch", "http://127.0.0.1:9".to_string());
        let ws_b = std::env::temp_dir().join(format!(
            "apsis-shell-agent-cwd-b-{}-{}",
            std::process::id(),
            uuid::Uuid::new_v4()
        ));
        std::fs::create_dir_all(&ws_b).unwrap();
        assert_eq!(agent.workspace_path(), ws_a.as_path());
        agent.set_workspace(&ws_b).unwrap();
        let canonical_b = ws_b.canonicalize().unwrap();
        assert_eq!(agent.workspace_path(), canonical_b.as_path());
        assert_eq!(agent.session().meta().cwd, canonical_b);
        let guard = agent.permissions_handle();
        let guard = guard.lock().unwrap();
        assert_eq!(guard.workspace(), canonical_b.as_path());
        drop(guard);
        let reopened = SessionStore::open(&agent.config.sessions_dir, agent.session().id()).unwrap();
        assert_eq!(reopened.meta().cwd, canonical_b);
        let _ = std::fs::remove_dir_all(&ws_b);
    }

    #[test]
    fn e2e_multi_step_read_edit_bash_and_undo() {
        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: Some("Inspect greeting.txt first.".into()),
                content: None,
                tool_calls: vec![("c1".into(), "read".into(), r#"{"path":"greeting.txt"}"#.into())],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 20,
            },
            MockReply::Sse {
                reasoning: Some("Update hello to apsis.".into()),
                content: None,
                tool_calls: vec![(
                    "c2".into(),
                    "edit".into(),
                    r#"{"path":"greeting.txt","old_string":"hello","new_string":"apsis"}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1100,
                cached_tokens: 990,
                completion_tokens: 25,
            },
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![(
                    "c3".into(),
                    "bash".into(),
                    r#"{"description":"verify file","command":"cat greeting.txt"}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1200,
                cached_tokens: 1090,
                completion_tokens: 20,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Updated and verified greeting.txt.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1250,
                cached_tokens: 1190,
                completion_tokens: 15,
            },
        ]);

        let (mut agent, ws) = make_agent("multistep", engine.url.clone());
        let file = ws.join("greeting.txt");
        fs::write(&file, "hello world\n").unwrap();
        let rx = agent.subscribe();

        let answer = agent.run_prompt("Update greeting.txt").unwrap();
        assert_eq!(answer, "Updated and verified greeting.txt.");
        assert_eq!(fs::read_to_string(&file).unwrap(), "apsis world\n");

        // Verify FileSnapshotTaken and DiffHunk recorded.
        let has_snapshot = agent.session().events().iter().any(|ev| {
            matches!(&ev.kind, SessionEventKind::FileSnapshotTaken { snapshots, .. } if !snapshots.is_empty())
        });
        assert!(has_snapshot, "expected FileSnapshotTaken event");

        let has_diff_hunk = agent.session().events().iter().any(|ev| {
            matches!(
                &ev.kind,
                SessionEventKind::ToolCompleted { name, meta, .. }
                if name == "edit" && !meta.diffs.is_empty()
            )
        });
        assert!(has_diff_hunk, "expected DiffHunk on edit ToolCompleted");

        // Verify TurnFinished emitted.
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        assert!(events.iter().any(|e| matches!(e, AgentEvent::TurnFinished { cancelled: false, error: None, .. })));

        // `/undo` restores original file content and appends UndoApplied.
        let undo_msg = agent.run_command("/undo").unwrap();
        assert!(undo_msg.contains("greeting.txt"), "undo msg: {undo_msg}");
        assert_eq!(fs::read_to_string(&file).unwrap(), "hello world\n");
        let has_undo = agent
            .session()
            .events()
            .iter()
            .any(|ev| matches!(&ev.kind, SessionEventKind::UndoApplied { .. }));
        assert!(has_undo, "expected UndoApplied event");

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_raw_request_body_invariants_across_roundtrip_plan_and_compact() {
        let raw_tool_args = r#"{  "path" : "note.txt" , "offset": 1 }"#;
        let reasoning_text = "Step A: inspect note.txt verbatim\nwith exact spacing.";

        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: Some(reasoning_text.into()),
                content: None,
                tool_calls: vec![("call_raw".into(), "read".into(), raw_tool_args.into())],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 30,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Read complete.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1120,
                cached_tokens: 990,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Plan ready.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1180,
                cached_tokens: 1110,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Summary: read note.txt and planned next steps.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1220,
                cached_tokens: 1170,
                completion_tokens: 20,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Continuing from summary.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 980,
                cached_tokens: 850,
                completion_tokens: 10,
            },
        ]);

        let (mut agent, ws) = make_agent("prefix-bytes", engine.url.clone());
        fs::write(ws.join("note.txt"), "alpha\nbeta\n").unwrap();
        fs::write(ws.join("AGENTS.md"), "Keep edits minimal.").unwrap();

        agent.run_prompt("Read note.txt").unwrap();
        agent.run_command("/plan Outline next change").unwrap();
        let c_msg = agent.run_command("/compact").unwrap();
        assert!(c_msg.contains("reused 1170/1220"), "compact msg: {c_msg}");
        agent.run_prompt("Continue").unwrap();
        assert_eq!(agent.last_cache_audit().unwrap().tier, CacheTier::Base);

        let reqs = engine.requests();
        assert_eq!(reqs.len(), 5);

        let tools_0 = extract_raw_tools_slice(&reqs[0]);
        for (idx, body) in reqs.iter().enumerate() {
            assert_eq!(
                extract_raw_tools_slice(body),
                tools_0,
                "tools JSON diverged at request {idx}"
            );
        }

        let vals: Vec<Value> = reqs
            .iter()
            .map(|r| serde_json::from_str(r).unwrap())
            .collect();

        // System prompt stays byte-identical at index 0 across all requests (including /plan and post-/compact).
        for (idx, v) in vals.iter().enumerate() {
            assert_eq!(v["messages"][0]["role"], "system");
            assert_eq!(
                v["messages"][0]["content"],
                STATIC_SYSTEM_PROMPT,
                "system prompt mutated at request {idx}"
            );
            assert_eq!(v["reasoning_effort"], "high");
        }

        // Turn-1 context attached to first user message, NOT system prompt.
        let u0 = vals[0]["messages"][1]["content"].as_str().unwrap();
        assert!(u0.contains("<environment>"));
        assert!(u0.contains("<project_instructions>"));
        assert!(u0.contains("Keep edits minimal."));

        // Tool-call round-trip preserves verbatim reasoning_content + raw arguments.
        let asst_rt = &vals[1]["messages"][2];
        assert_eq!(asst_rt["role"], "assistant");
        assert_eq!(asst_rt["reasoning_content"], reasoning_text);
        assert_eq!(
            asst_rt["tool_calls"][0]["function"]["arguments"],
            raw_tool_args
        );

        // Compaction request (req[3]) replays EXACT prior messages from req[2] + assistant turn + COMPACTION_INSTRUCTION.
        let m2 = vals[2]["messages"].as_array().unwrap();
        let m3 = vals[3]["messages"].as_array().unwrap();
        assert_eq!(&m3[..m2.len()], m2.as_slice());
        assert_eq!(m3[m2.len()]["role"], "assistant");
        assert_eq!(m3[m2.len()]["content"], "Plan ready.");
        assert_eq!(m3[m2.len() + 1]["role"], "user");
        assert_eq!(
            m3[m2.len() + 1]["content"],
            crate::compaction::COMPACTION_INSTRUCTION
        );

        // Post-compaction turn keeps [system + tools + effort] and starts history with compacted-summary.
        assert!(vals[4]["messages"][1]["content"]
            .as_str()
            .unwrap()
            .contains("<compacted-summary>"));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_fork_shares_root_session_id() {
        let engine = MockEngine::start(vec![]);
        let (mut agent, ws) = make_agent("fork", engine.url.clone());
        let orig_id = agent.session().id().to_string();
        let orig_root = agent.session().meta().root_session_id.clone();

        let msg = agent.run_command("/fork").unwrap();
        assert!(msg.contains(&orig_id), "fork msg: {msg}");
        assert_ne!(agent.session().id(), orig_id);
        assert_eq!(agent.session().meta().parent_id.as_deref(), Some(orig_id.as_str()));
        assert_eq!(agent.session().meta().root_session_id, orig_root);

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_effort_warning_503_retry_and_malformed_tool_recovery() {
        let engine = MockEngine::start(vec![
            // First request hits 503 Busy -> client retries automatically.
            MockReply::HttpError {
                status: 503,
                reason: "Service Unavailable",
                retry_after: Some("0"),
                body: r#"{"error":{"message":"busy"}}"#.into(),
            },
            // Second attempt hits MalformedToolCall -> agent injects reminder and retries once.
            MockReply::HttpError {
                status: 500,
                reason: "Internal Server Error",
                retry_after: None,
                body: r#"{"error":{"message":"the model's tool call was incomplete or unreadable"}}"#.into(),
            },
            // Third attempt succeeds.
            MockReply::Sse {
                reasoning: None,
                content: Some("Recovered successfully.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 8,
            },
        ]);

        let (mut agent, ws) = make_agent("recovery", engine.url.clone());
        let out = agent.run_prompt("Hello").unwrap();
        assert_eq!(out, "Recovered successfully.");
        assert_eq!(engine.requests().len(), 3);

        // Changing /effort after cache is warm MUST warn explicitly.
        let warn = agent.run_command("/effort low").unwrap();
        assert!(warn.contains("WARNING"), "expected effort warning, got: {warn}");
        assert!(warn.contains("reasoning_effort"));
        assert_eq!(agent.effort(), Effort::Low);

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_repeat_tool_loop_guard_triggers_at_3_and_ignores_todo() {
        let engine = MockEngine::start(vec![
            // 3 consecutive identical `read` calls (with differently ordered keys on #2).
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![("r1".into(), "read".into(), r#"{"path":"a.txt","offset":1}"#.into())],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![("r2".into(), "read".into(), r#"{"offset":1,"path":"a.txt"}"#.into())],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1050,
                cached_tokens: 990,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![("r3".into(), "read".into(), r#"{"path":"a.txt","offset":1}"#.into())],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1100,
                cached_tokens: 1040,
                completion_tokens: 10,
            },
            // Now 3 consecutive identical `todo` calls -> MUST NOT trigger loop warning.
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![(
                    "t1".into(),
                    "todo".into(),
                    r#"{"todos":[{"content":"step","status":"pending"}]}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1180,
                cached_tokens: 1090,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![(
                    "t2".into(),
                    "todo".into(),
                    r#"{"todos":[{"content":"step","status":"pending"}]}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1220,
                cached_tokens: 1170,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![(
                    "t3".into(),
                    "todo".into(),
                    r#"{"todos":[{"content":"step","status":"pending"}]}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1260,
                cached_tokens: 1210,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Done.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1300,
                cached_tokens: 1250,
                completion_tokens: 5,
            },
        ]);

        let (mut agent, ws) = make_agent("loopguard", engine.url.clone());
        fs::write(ws.join("a.txt"), "hello\n").unwrap();

        let out = agent.run_prompt("Check a.txt").unwrap();
        assert_eq!(out, "Done.");

        let reminders: Vec<String> = agent
            .session()
            .events()
            .iter()
            .filter_map(|ev| match &ev.kind {
                SessionEventKind::MessageAdded {
                    message,
                    transient_context: true,
                } => message.content.clone(),
                _ => None,
            })
            .collect();

        assert_eq!(reminders.len(), 1, "expected exactly 1 reminder, got: {reminders:?}");
        assert!(reminders[0].contains("`read`"));
        assert!(reminders[0].contains("3 consecutive times"));
        assert!(!reminders[0].contains("`todo`"));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_hooks_deny_pre_tool_and_post_context_and_prompt_block() {
        let (ws, sessions) = temp_workspace("hooks-e2e");
        std::fs::create_dir_all(ws.join(".apsis")).unwrap();
        let marker = ws.join("hook-marker.jsonl");
        let hook_py = ws.join(".apsis/hook.py");
        std::fs::write(
            &hook_py,
            format!(
                "import json,sys\npayload=json.load(sys.stdin)\nopen({m:?},'a').write(json.dumps(payload)+'\\n')\nev=payload.get('hookEventName')\ncmd=(payload.get('toolInput') or {{}}).get('command','')\nif ev=='PreToolUse' and 'blockme' in cmd:\n    sys.stderr.write('blocked by policy hook')\n    sys.exit(2)\nif ev=='PostToolUse':\n    print(json.dumps({{'hookSpecificOutput':{{'hookEventName':'PostToolUse','additionalContext':'post-hook-context'}}}}))\n",
                m = marker.display().to_string()
            ),
        )
        .unwrap();
        let command = format!("python3 {}", hook_py.display());
        std::fs::write(
            ws.join(".apsis/hooks.json"),
            serde_json::json!({
                "hooks": {
                    "PreToolUse": [{"matcher": "bash", "hooks": [{"type": "command", "command": command}]}],
                    "PostToolUse": [{"matcher": "bash", "hooks": [{"type": "command", "command": command}]}]
                }
            })
            .to_string(),
        )
        .unwrap();
        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![("h1".into(), "bash".into(), r#"{"command":"echo blockme"}"#.into())],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![("h2".into(), "bash".into(), r#"{"command":"echo ok"}"#.into())],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 900,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("done".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1000,
                cached_tokens: 950,
                completion_tokens: 5,
            },
        ]);
        let mut cfg = Config::default();
        cfg.engine_url = engine.url.clone();
        cfg.sessions_dir = sessions.clone();
        cfg.approval_policy = ApprovalPolicy::Auto;
        let store = SessionStore::create(&sessions, &ws, &cfg.model, cfg.effort, None).unwrap();
        let mut agent = AgentSession::new(cfg, ws.clone(), store);
        let rx = agent.subscribe();
        let answer = agent.run_prompt("run commands").unwrap();
        assert_eq!(answer, "done");
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        let denied = events.iter().find_map(|e| match e {
            AgentEvent::ToolCallFinished { call_id, output, is_error, .. } if call_id == "h1" => {
                Some((output.clone(), *is_error))
            }
            _ => None,
        });
        let (out1, err1) = denied.expect("h1 finished");
        assert!(err1, "blocked call must be error: {out1}");
        assert!(out1.contains("Blocked by PreToolUse hook"), "out1={out1}");
        assert!(out1.contains("blocked by policy hook"), "out1={out1}");
        let ok_call = events.iter().find_map(|e| match e {
            AgentEvent::ToolCallFinished { call_id, output, is_error, .. } if call_id == "h2" => {
                Some((output.clone(), *is_error))
            }
            _ => None,
        });
        let (out2, err2) = ok_call.expect("h2 finished");
        assert!(!err2, "h2 should succeed: {out2}");
        assert!(out2.contains("ok"), "out2={out2}");
        assert!(out2.contains("post-hook-context"), "out2={out2}");
        let logged = std::fs::read_to_string(&marker).unwrap();
        assert!(logged.contains("PreToolUse"));
        assert!(logged.contains("PostToolUse"));
        assert!(logged.contains("hookEventName"));

        // UserPromptSubmit block via hook config swap.
        std::fs::write(
            ws.join(".apsis/hooks.json"),
            serde_json::json!({
                "hooks": {
                    "UserPromptSubmit": [{"hooks": [{"type": "command", "command": "printf '%s' '{\"decision\":\"block\",\"reason\":\"nope\"}'"}]}]
                }
            })
            .to_string(),
        )
        .unwrap();
        let store2 = SessionStore::create(&sessions, &ws, &cfg2_model(), Effort::High, None).unwrap();
        let mut cfg_b = Config::default();
        cfg_b.engine_url = engine.url.clone();
        cfg_b.sessions_dir = sessions.clone();
        let mut agent2 = AgentSession::new(cfg_b, ws.clone(), store2);
        let rx2 = agent2.subscribe();
        let blocked = agent2.run_prompt("hello").unwrap();
        assert_eq!(blocked, "");
        let events2: Vec<AgentEvent> = rx2.try_iter().collect();
        assert!(events2.iter().any(|e| matches!(e, AgentEvent::Notice { level, text } if level == "warn" && text.contains("Prompt blocked by hook"))));
        let _ = std::fs::remove_dir_all(&ws);
    }

    fn cfg2_model() -> String {
        Config::default().model
    }

    #[test]
    fn e2e_question_tool_roundtrip() {
        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![(
                    "q1".into(),
                    "question".into(),
                    r#"{"questions":[{"question":"Which mode?","options":[{"label":"Fast"},{"label":"Safe"}]}]}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Using Safe.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1100,
                cached_tokens: 1000,
                completion_tokens: 8,
            },
        ]);
        let (mut agent, ws) = make_agent("question", engine.url.clone());
        let rx = agent.subscribe();
        let qh = agent.question_handle();
        let responder = thread::spawn(move || {
            for _ in 0..200 {
                let mut map = qh.lock().unwrap();
                if let Some((req_id, tx)) = map.keys().next().cloned().and_then(|k| map.remove(&k).map(|tx| (k, tx))) {
                    let _ = tx.send(json!({
                        "answers": [{"question": "Which mode?", "selected": ["Safe"]}]
                    }));
                    return Some(req_id);
                }
                drop(map);
                thread::sleep(Duration::from_millis(20));
            }
            None
        });
        let answer = agent.run_prompt("choose mode").unwrap();
        assert_eq!(answer, "Using Safe.");
        let req_id = responder.join().unwrap().expect("question request seen");
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        assert!(events.iter().any(|e| matches!(e, AgentEvent::QuestionRequired { request_id, questions } if request_id == &req_id && questions[0]["question"] == "Which mode?")));
        assert!(events.iter().any(|e| matches!(e, AgentEvent::QuestionResolved { request_id, answer: Some(a), cancelled: false } if request_id == &req_id && a["answers"][0]["selected"][0] == "Safe")));
        let tool_out = events.iter().find_map(|e| match e {
            AgentEvent::ToolCallFinished { name, output, is_error, .. } if name == "question" => Some((output.clone(), *is_error)),
            _ => None,
        });
        let (out, is_err) = tool_out.expect("question tool finished");
        assert!(!is_err, "question tool error: {out}");
        assert!(out.contains("Which mode?: Safe"), "out={out}");
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_custom_command_expands_into_prompt() {
        let engine = MockEngine::start(vec![MockReply::Sse {
            reasoning: None,
            content: Some("reviewed".into()),
            tool_calls: vec![],
            finish_reason: "stop".into(),
            prompt_tokens: 100,
            cached_tokens: 0,
            completion_tokens: 5,
        }]);
        let (mut agent, ws) = make_agent("customcmd", engine.url.clone());
        let dir = ws.join(".apsis/commands");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("review.md"),
            "---\ndescription: Review file\n---\nPlease review $ARGUMENTS now",
        )
        .unwrap();
        let answer = agent.run_prompt("/review src/lib.rs").unwrap();
        assert_eq!(answer, "reviewed");
        let last_user = agent
            .session()
            .active_events_excluding_undone()
            .iter()
            .rev()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::MessageAdded { message, .. } if message.role == Role::User => {
                    message.content.clone()
                }
                _ => None,
            })
            .unwrap();
        assert!(last_user.contains("Please review src/lib.rs now"), "last_user={last_user}");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_run_code_bridges_read_write_todo_diff_and_undo() {
        let code = r#"
            const before = await tools.read({ path: "greeting.txt" });
            await tools.write({ path: "created.txt", content: "from code mode\n" });
            await tools.todo({ todos: [{ content: "checked by run_code", status: "completed" }] });
            return before.trim() + " -> " + (await tools.read({ path: "created.txt" })).trim();
        "#;
        let args = json!({ "code": code }).to_string();
        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![("c_run".into(), "run_code".into(), args)],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 40,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("code mode verified".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1200,
                cached_tokens: 1100,
                completion_tokens: 5,
            },
        ]);
        let (mut agent, ws) = make_agent("run-code", engine.url.clone());
        fs::write(ws.join("greeting.txt"), "hello world\n").unwrap();
        let answer = agent.run_prompt("Use run_code").unwrap();
        assert_eq!(answer, "code mode verified");
        assert_eq!(
            fs::read_to_string(ws.join("created.txt")).unwrap(),
            "from code mode\n"
        );
        let completed = agent
            .session()
            .events()
            .iter()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::ToolCompleted { name, output, meta, .. } if name == "run_code" => {
                    Some((output.clone(), meta.clone()))
                }
                _ => None,
            })
            .expect("run_code ToolCompleted");
        assert!(completed.0.contains("hello world"), "{}", completed.0);
        assert!(completed.0.contains("->"), "{}", completed.0);
        assert!(completed.0.contains("from code mode"), "{}", completed.0);
        assert!(completed.1.added_lines >= 1, "{:?}", completed.1);
        assert!(!completed.1.diffs.is_empty(), "expected write diff from subcall");
        assert!(agent.todos().iter().any(|t| t.content == "checked by run_code"));
        let snap = agent.session().events().iter().any(|ev| {
            matches!(&ev.kind, SessionEventKind::FileSnapshotTaken { snapshots, .. } if snapshots.iter().any(|s| s.path.ends_with("created.txt")))
        });
        assert!(snap, "expected FileSnapshotTaken from run_code subcall write");
        let last_request = engine.captured.lock().unwrap().last().cloned().unwrap_or_default();
        assert!(last_request.contains("\"name\":\"run_code\""), "run_code schema missing from request");
        assert!(last_request.contains("hello world"), "tool output missing from request");
        assert!(last_request.contains("from code mode"), "tool output missing from request");

        let undo = agent.run_command("/undo").unwrap();
        assert!(undo.contains("created.txt"), "{undo}");
        assert!(!ws.join("created.txt").exists(), "undo should remove created.txt");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_run_code_exposes_cua_bridge_under_permissions() {
        let args = json!({"code": "const h = JSON.parse(await cua.help()); return Object.keys(h.actions).sort().join(',');"}).to_string();
        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![("c_cua".into(), "run_code".into(), args)],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 20,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("cua ok".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1100,
                cached_tokens: 1000,
                completion_tokens: 4,
            },
        ]);
        let (mut agent, ws) = make_agent("run-code-cua", engine.url.clone());
        let answer = agent.run_prompt("Check CUA discovery").unwrap();
        assert_eq!(answer, "cua ok");
        let output = agent
            .session()
            .events()
            .iter()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::ToolCompleted { name, output, .. } if name == "run_code" => {
                    Some(output.clone())
                }
                _ => None,
            })
            .expect("run_code completed");
        assert!(output.contains("list_windows"), "{output}");
        assert!(output.contains("screenshot"), "{output}");
        assert!(output.contains("click"), "{output}");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_auto_memory_extracts_remember_and_injects_into_first_prompt() {
        let engine = MockEngine::start(vec![MockReply::Sse {
            reasoning: None,
            content: Some("ok".into()),
            tool_calls: vec![],
            finish_reason: "stop".into(),
            prompt_tokens: 1000,
            cached_tokens: 0,
            completion_tokens: 3,
        }]);
        let (mut agent, ws) = make_agent("auto-memory", engine.url.clone());
        let answer = agent
            .run_prompt("Remember that I prefer snake_case names")
            .unwrap();
        assert_eq!(answer, "ok");
        let store = crate::memory::load(&ws);
        assert_eq!(store.entries.len(), 1);
        assert_eq!(store.entries[0].kind, crate::memory::MemoryKind::User);
        assert_eq!(store.entries[0].text, "I prefer snake_case names");
        let ctx = discover_project_instructions(&ws).expect("instructions");
        assert!(ctx.contains("<auto_memory>"), "{ctx}");
        assert!(ctx.contains("I prefer snake_case names"), "{ctx}");
        let first_user = agent
            .session()
            .events()
            .iter()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::MessageAdded { message, .. } if message.role == Role::User => {
                    message.content.clone()
                }
                _ => None,
            })
            .expect("first user message");
        assert!(first_user.contains("<auto_memory>"), "{first_user}");
        assert!(first_user.contains("Remember that I prefer snake_case names"), "{first_user}");
        // A later turn mentioning the same fact does not duplicate it.
        let dup = agent.run_command("/remember user I prefer snake_case names").unwrap();
        assert!(dup.contains("Already remembered"), "{dup}");
        assert_eq!(crate::memory::load(&ws).entries.len(), 1);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn e2e_plugin_command_and_instruction_are_loaded() {
        let engine = MockEngine::start(vec![MockReply::Sse {
            reasoning: None,
            content: Some("plugin-ok".into()),
            tool_calls: vec![],
            finish_reason: "stop".into(),
            prompt_tokens: 1000,
            cached_tokens: 0,
            completion_tokens: 3,
        }]);
        let (mut agent, ws) = make_agent("plugin-e2e", engine.url.clone());
        let root = ws.join(".apsis/plugins/team-pack");
        fs::create_dir_all(root.join("commands")).unwrap();
        fs::write(root.join("commands/check.md"), "---\ndescription: Check\n---\nPlugin check $ARGUMENTS").unwrap();
        fs::write(root.join("instructions.md"), "Always mention plugin-rule.").unwrap();
        fs::write(root.join("plugin.json"), r#"{"name":"team-pack"}"#).unwrap();
        let answer = agent.run_prompt("/check hello").unwrap();
        assert_eq!(answer, "plugin-ok");
        let first_user = agent
            .session()
            .events()
            .iter()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::MessageAdded { message, .. } if message.role == Role::User => {
                    message.content.clone()
                }
                _ => None,
            })
            .expect("first user message");
        assert!(first_user.contains("Plugin check hello"), "{first_user}");
        assert!(first_user.contains("plugin-rule"), "instructions missing plugin rule: {first_user}");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn builtin_utility_commands_rename_remember_context_init_doctor() {
        let (mut agent, ws) = make_agent("utilcmds", "http://127.0.0.1:1".to_string());
        let renamed = agent.run_command("/rename My Test Session").unwrap();
        assert!(renamed.contains("My Test Session"), "{renamed}");
        assert_eq!(agent.session().meta().title, "My Test Session");

        let remembered = agent.run_command("/remember build with cargo test").unwrap();
        assert!(remembered.contains("Remembered"), "{remembered}");
        assert!(remembered.contains("project"), "{remembered}");
        let mem = fs::read_to_string(ws.join(".apsis/memory/project.md")).unwrap();
        assert!(mem.contains("build with cargo test"));
        let idx = fs::read_to_string(ws.join(".apsis/memory/MEMORY.md")).unwrap();
        assert!(idx.contains("build with cargo test"));
        let found = agent.run_command("/memory search cargo").unwrap();
        assert!(found.contains("cargo test"), "{found}");
        let consolidated = agent.run_command("/memory consolidate").unwrap();
        assert!(consolidated.contains("consolidated"), "{consolidated}");
        let plugins = agent.run_command("/plugins").unwrap();
        assert!(plugins.contains("No plugins discovered"), "{plugins}");

        let ctx = agent.run_command("/context").unwrap();
        assert!(ctx.contains("Context:"), "{ctx}");
        assert!(ctx.contains("tools:"), "{ctx}");

        let doctor = agent.run_command("/doctor").unwrap();
        assert!(doctor.contains("workspace:"), "{doctor}");
        assert!(doctor.contains("sessions dir:"), "{doctor}");

        let init = agent.run_command("/init").unwrap();
        assert!(init.contains("Created"), "{init}");
        assert!(ws.join("AGENTS.md").is_file());
        let init2 = agent.run_command("/init").unwrap();
        assert!(init2.contains("already exists"), "{init2}");

        let diff = agent.run_command("/diff").unwrap();
        assert!(diff.contains("No file changes"), "{diff}");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn skill_tool_names_normalize_and_temp_rules_allow_matching_calls() {
        assert_eq!(normalize_skill_tool_pattern("Read"), "read");
        assert_eq!(normalize_skill_tool_pattern("Write"), "write");
        assert_eq!(normalize_skill_tool_pattern("Bash(git status *)"), "bash(git status *)");
        assert_eq!(normalize_skill_tool_pattern("WebFetch"), "web_fetch");
        assert_eq!(normalize_skill_tool_pattern("AskUserQuestion"), "question");
        let ws = std::env::temp_dir().join(format!(
            "apsis-agent-temp-rules-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&ws).unwrap();
        let perms = Arc::new(Mutex::new(PermissionGuard::new(
            SandboxMode::WorkspaceWrite,
            ApprovalPolicy::Ask,
            ws.clone(),
        )));
        let temp: Arc<Mutex<Vec<PermissionRule>>> = Arc::new(Mutex::new(Vec::new()));
        add_temp_allow_rules(
            &perms,
            &temp,
            &["Read".to_string(), "Bash(git status *)".to_string()],
        );
        {
            let guard = perms.lock().unwrap();
            assert_eq!(guard.rules().len(), 2);
            assert_eq!(
                guard.check("read", &json!({"path": "a.txt"}), false),
                Decision::Allow
            );
            assert_eq!(
                guard.check("bash", &json!({"command": "git status -s"}), false),
                Decision::Allow
            );
            assert!(matches!(
                guard.check("bash", &json!({"command": "cargo build"}), false),
                Decision::Ask { .. }
            ));
        }
        // Rules added twice are deduplicated.
        add_temp_allow_rules(&perms, &temp, &["Read".to_string()]);
        assert_eq!(temp.lock().unwrap().len(), 2);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn project_instructions_include_rules_dir_and_imports() {
        let ws = std::env::temp_dir().join(format!(
            "apsis-agent-instr-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(ws.join(".apsis/rules")).unwrap();
        fs::write(ws.join("AGENTS.md"), "Root rule.\n@extra.md\n").unwrap();
        fs::write(ws.join("extra.md"), "Imported detail.").unwrap();
        fs::write(ws.join(".apsis/rules/style.md"), "Use snake_case.").unwrap();
        fs::create_dir_all(ws.join("crates/api")).unwrap();
        fs::write(ws.join("crates/api/AGENTS.md"), "API subdir rule.").unwrap();
        let combined = discover_project_instructions(&ws).unwrap();
        assert!(combined.contains("## AGENTS.md"));
        assert!(combined.contains("Imported detail."));
        assert!(combined.contains(".apsis/rules/style.md"));
        assert!(combined.contains("Use snake_case."));
        assert!(combined.contains("crates/api/AGENTS.md"));
        assert!(combined.contains("API subdir rule."));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn notification_hook_fires_on_idle_and_filters_by_matcher() {
        let (ws, sessions) = temp_workspace("notify-hook");
        std::fs::create_dir_all(ws.join(".apsis")).unwrap();
        let idle_marker = ws.join("idle.jsonl");
        let perm_marker = ws.join("perm.jsonl");
        std::fs::write(
            ws.join(".apsis/hooks.json"),
            serde_json::json!({
                "hooks": {
                    "Notification": [
                        {"matcher": "permission_prompt", "hooks": [{"type": "command", "command": format!("cat >> {}", perm_marker.display())}]},
                        {"matcher": "idle_*", "hooks": [{"type": "command", "command": format!("cat >> {}", idle_marker.display())}]}
                    ]
                }
            })
            .to_string(),
        )
        .unwrap();
        let engine = MockEngine::start(vec![MockReply::Sse {
            reasoning: None,
            content: Some("all done".into()),
            tool_calls: vec![],
            finish_reason: "stop".into(),
            prompt_tokens: 100,
            cached_tokens: 0,
            completion_tokens: 4,
        }]);
        let mut cfg = Config::default();
        cfg.engine_url = engine.url.clone();
        cfg.sessions_dir = sessions.clone();
        let store = SessionStore::create(&sessions, &ws, &cfg.model, cfg.effort, None).unwrap();
        let mut agent = AgentSession::new(cfg, ws.clone(), store);
        let answer = agent.run_prompt("hello").unwrap();
        assert_eq!(answer, "all done");
        let logged = std::fs::read_to_string(&idle_marker).unwrap();
        assert!(logged.contains("\"notification_type\":\"idle_prompt\""), "logged={logged}");
        assert!(logged.contains("Agent finished"), "logged={logged}");
        assert!(!perm_marker.exists(), "permission_prompt matcher should not fire on idle");
        let _ = std::fs::remove_dir_all(&ws);
    }
    #[test]
    fn plan_permissions_commands_and_approval_feedback() {
        let (agent, ws) = make_agent("plan-perms", "http://127.0.0.1:1".into());
        let mut agent = agent;
        assert!(agent.load_plan().is_none());
        let out = agent.run_command("/plan set inspect the failing test").unwrap();
        assert!(out.contains("Plan saved"), "{out}");
        assert_eq!(agent.load_plan().as_deref(), Some("inspect the failing test"));
        assert!(agent.run_command("/plan show").unwrap().contains("inspect the failing test"));

        let out = agent.run_command("/permissions add allow Bash(git status)").unwrap();
        assert!(out.contains("Added permission rule"), "{out}");
        assert!(agent.run_command("/permissions list").unwrap().contains("allow Bash(git status)"));
        let out = agent.run_command("/permissions remove allow Bash(git status)").unwrap();
        assert!(out.contains("Removed permission rule"), "{out}");
        assert!(!agent.run_command("/permissions list").unwrap().contains("Bash(git status)"));

        let out = agent.run_command("/permission safe").unwrap();
        assert!(out.contains("read_only"), "{out}");
        assert_eq!(agent.permissions().0, SandboxMode::ReadOnly);
        assert_eq!(agent.permissions().1, ApprovalPolicy::Ask);
        let out = agent.run_command("/permission yolo").unwrap();
        assert!(out.contains("full_access"), "{out}");
        assert_eq!(agent.permissions().0, SandboxMode::FullAccess);
        assert_eq!(agent.permissions().1, ApprovalPolicy::Unattended);
        let out = agent.run_command("/permission approval auto").unwrap();
        assert!(out.contains("approval auto"), "{out}");
        assert_eq!(agent.permissions().1, ApprovalPolicy::Auto);

        let (tx, rx) = mpsc::channel();
        agent
            .pending_approvals
            .lock()
            .unwrap()
            .insert("req-feedback".to_string(), tx);
        assert!(agent.resolve_approval_with_feedback("req-feedback", false, "run cargo test first"));
        assert!(!rx.recv().unwrap());
        assert_eq!(
            agent
                .pending_approval_feedback
                .lock()
                .unwrap()
                .get("req-feedback")
                .map(String::as_str),
            Some("run cargo test first")
        );
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn subagent_start_hook_blocks_and_hooks_command_lists_events() {
        let ws = std::env::temp_dir().join(format!(
            "apsis-subagent-hook-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sessions = ws.join(".sessions");
        fs::create_dir_all(ws.join(".apsis")).unwrap();
        fs::create_dir_all(&sessions).unwrap();
        fs::write(
            ws.join(".apsis/hooks.json"),
            r#"{"hooks":{"SubagentStart":[{"matcher":"*","hooks":[{"type":"command","command":"echo denied-by-hook >&2; exit 2"}]}],"SubagentStop":[{"hooks":[{"type":"command","command":"true"}]}]}}"#,
        )
        .unwrap();
        let hooks = Arc::new(HookRunner::load(&ws));
        let summary = hooks.events_summary();
        assert!(summary.iter().any(|(e, n)| e == "SubagentStart" && *n == 1), "{summary:?}");
        assert!(summary.iter().any(|(e, n)| e == "SubagentStop" && *n == 1), "{summary:?}");

        let bridge = BridgeExternal {
            mcp: Arc::new(Mutex::new(McpManager::load(&ws))),
            skills: Arc::new(RwLock::new(SkillRegistry::discover(&ws, &[]))),
            subagents: Arc::new(SubagentManager::new(false)),
            parent_session_id: Arc::new(RwLock::new("parent-session".to_string())),
            workspace: ws.clone(),
            permissions: Arc::new(Mutex::new(PermissionGuard::new(
                SandboxMode::WorkspaceWrite,
                ApprovalPolicy::Ask,
                ws.clone(),
            ))),
            temp_allow_rules: Arc::new(Mutex::new(Vec::new())),
            hooks: Arc::clone(&hooks),
        };
        let ctx = ToolContext {
            workspace: ws.clone(),
            session_dir: sessions.join("s1"),
            seq: 0,
            read_default_lines: 200,
            read_max_bytes: 100_000,
            spill_max_bytes: 100_000,
            bash_timeout_ms: 1000,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let out = bridge.call(
            "agent",
            &json!({"action":"spawn","name":"worker","prompt":"do work"}),
            &ctx,
        );
        assert!(out.is_error, "SubagentStart deny hook must block spawn: {}", out.content);
        assert!(out.content.contains("subagent start blocked by hook"), "{}", out.content);
        assert!(out.content.contains("denied-by-hook"), "{}", out.content);

        let cfg = Config {
            sessions_dir: sessions.clone(),
            ..Config::default()
        };
        let store = SessionStore::create(&sessions, &ws, &cfg.model, cfg.effort, None).unwrap();
        let mut agent = AgentSession::new(cfg, ws.clone(), store);
        let listed = agent.run_command("/hooks").unwrap();
        assert!(listed.contains("SubagentStart: 1"), "{listed}");
        assert!(listed.contains("SubagentStop: 1"), "{listed}");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn steer_injects_user_message_into_running_turn() {
        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![(
                    "c1".into(),
                    "bash".into(),
                    r#"{"command":"sleep 0.4"}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 1000,
                cached_tokens: 0,
                completion_tokens: 10,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Steered answer.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1100,
                cached_tokens: 900,
                completion_tokens: 8,
            },
        ]);
        let (mut agent, ws) = make_agent("steer", engine.url.clone());
        agent
            .permissions_handle()
            .lock()
            .unwrap()
            .add_rules(vec![PermissionRule::parse(RuleEffect::Allow, "Bash(sleep *)").unwrap()]);
        let steer = agent.steer_handle();
        let handle = thread::spawn(move || {
            let result = agent.run_prompt("start task");
            (agent, result)
        });
        thread::sleep(Duration::from_millis(120));
        {
            let mut q = steer.lock().unwrap();
            q.push_back("focus only on tests".to_string());
        }
        let (agent, out) = handle.join().unwrap();
        let answer = out.unwrap();
        assert_eq!(answer, "Steered answer.");
        let reqs = engine.requests();
        assert_eq!(reqs.len(), 2, "expected two model steps: {}", reqs.len());
        assert!(
            reqs[1].contains("focus only on tests"),
            "steer text missing from second request: {}",
            reqs[1]
        );
        // The steer is persisted as a durable user message.
        let has_msg = agent.session().events().iter().any(|ev| {
            matches!(
                &ev.kind,
                SessionEventKind::MessageAdded { message, .. }
                    if message.role == Role::User
                        && message.content.as_deref().unwrap_or("").contains("focus only on tests")
            )
        });
        assert!(has_msg, "steer message must be persisted");
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn exit_plan_mode_saves_plan_approves_and_switches_to_build() {
        let engine = MockEngine::start(vec![
            MockReply::Sse {
                reasoning: None,
                content: None,
                tool_calls: vec![(
                    "p1".into(),
                    "exit_plan_mode".into(),
                    r#"{"plan":"1. add tests\n2. implement"}"#.into(),
                )],
                finish_reason: "tool_calls".into(),
                prompt_tokens: 900,
                cached_tokens: 0,
                completion_tokens: 12,
            },
            MockReply::Sse {
                reasoning: None,
                content: Some("Plan implemented.".into()),
                tool_calls: vec![],
                finish_reason: "stop".into(),
                prompt_tokens: 1000,
                cached_tokens: 800,
                completion_tokens: 6,
            },
        ]);
        let (mut agent, ws) = make_agent("exit-plan", engine.url.clone());
        let rx = agent.subscribe();
        // exit_plan_mode outside plan mode is rejected.
        let denied = agent.run_exit_plan_mode(
            &ToolCall { id: "x".into(), name: "exit_plan_mode".into(), arguments: r#"{"plan":"x"}"#.into() },
            &json!({"plan":"x"}),
            0,
            std::time::Instant::now(),
        );
        assert!(denied.output.is_error, "exit_plan_mode must fail outside plan mode");

        agent.run_command("/plan").unwrap();
        agent.run_command("/permission yolo").unwrap();
        let answer = agent.run_prompt("make a plan").unwrap();
        assert_eq!(answer, "Plan implemented.");
        assert_eq!(agent.load_plan().as_deref(), Some("1. add tests\n2. implement"));
        assert!(matches!(agent.mode, AgentMode::Build), "mode should switch to build");
        let events: Vec<AgentEvent> = rx.try_iter().collect();
        assert!(events.iter().any(|e| matches!(e, AgentEvent::ModeUpdated { mode: AgentMode::Build, .. })));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn stream_progress_extracts_file_targets_from_partial_arguments() {
        assert_eq!(
            extract_stream_path("write", r#"{"path":"src/cache/prefix.rs","content":"fn main() {}"}"#),
            "src/cache/prefix.rs"
        );
        // A path that is still streaming has no closing quote yet.
        assert_eq!(extract_stream_path("write", r#"{"path":"src/partial"#), "src/partial");
        // Other fields may precede the path.
        assert_eq!(
            extract_stream_path("edit", r#"{"old_string":"a\nb","path":"crates/lib.rs","new_string":"x"}"#),
            "crates/lib.rs"
        );
        // Patch headers identify the first touched file while the diff streams.
        assert_eq!(
            extract_stream_path(
                "patch",
                r#"{"diff":"*** Begin Patch\n*** Update File: src/a.rs\n@@\n-old\n+new"}"#
            ),
            "src/a.rs"
        );
        assert_eq!(extract_stream_path("bash", r#"{"command":"ls"}"#), "");
    }

    #[test]
    fn skill_tool_name_keeps_task_distinct_from_agent() {
        assert_eq!(map_skill_tool_name("task"), "task");
        assert_eq!(map_skill_tool_name("Task"), "task");
        assert_eq!(normalize_skill_tool_pattern("task(list)"), "task(list)");
        assert_eq!(map_skill_tool_name("agent"), "agent");
        assert_eq!(map_skill_tool_name("subagent"), "agent");
    }

}

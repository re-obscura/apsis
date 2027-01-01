//! Shared domain types, telemetry snapshots, and event contracts for Apsis Shell.

use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::fmt;
use std::path::PathBuf;
use std::str::FromStr;

/// Reasoning / speculative-decode effort level forwarded to `apsis-core`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Effort {
    Off,
    Low,
    #[default]
    High,
    XHigh,
}

impl Effort {
    pub const fn as_str(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }
}

impl fmt::Display for Effort {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for Effort {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "none" => Ok(Effort::Off),
            "low" => Ok(Effort::Low),
            "high" => Ok(Effort::High),
            "xhigh" | "x-high" | "x_high" => Ok(Effort::XHigh),
            other => Err(format!("invalid effort '{other}' (expected off|low|high|xhigh)")),
        }
    }
}

/// Active shell execution mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AgentMode {
    #[default]
    Build,
    Plan,
    Goal,
}

impl AgentMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            AgentMode::Build => "build",
            AgentMode::Plan => "plan",
            AgentMode::Goal => "goal",
        }
    }
}

impl fmt::Display for AgentMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for AgentMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "build" => Ok(AgentMode::Build),
            "plan" => Ok(AgentMode::Plan),
            "goal" => Ok(AgentMode::Goal),
            other => Err(format!("invalid agent mode '{other}' (expected build|plan|goal)")),
        }
    }
}

/// Filesystem/process sandbox level enforced by tool execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SandboxMode {
    ReadOnly,
    #[default]
    WorkspaceWrite,
    FullAccess,
}

impl SandboxMode {
    pub const fn as_str(self) -> &'static str {
        match self {
            SandboxMode::ReadOnly => "read_only",
            SandboxMode::WorkspaceWrite => "workspace_write",
            SandboxMode::FullAccess => "full_access",
        }
    }
}

impl fmt::Display for SandboxMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for SandboxMode {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "read_only" | "read-only" | "readonly" => Ok(SandboxMode::ReadOnly),
            "workspace_write" | "workspace-write" | "workspacewrite" => {
                Ok(SandboxMode::WorkspaceWrite)
            }
            "full_access" | "full-access" | "fullaccess" => Ok(SandboxMode::FullAccess),
            other => Err(format!(
                "invalid sandbox mode '{other}' (expected read_only|workspace_write|full_access)"
            )),
        }
    }
}

/// Tool approval policy.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ApprovalPolicy {
    Ask,
    #[default]
    Auto,
    Never,
    /// Full autonomy: approval prompts are auto-allowed (explicit deny rules and plan mode still apply).
    Unattended,
}

impl ApprovalPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            ApprovalPolicy::Ask => "ask",
            ApprovalPolicy::Auto => "auto",
            ApprovalPolicy::Never => "never",
            ApprovalPolicy::Unattended => "unattended",
        }
    }
}

impl fmt::Display for ApprovalPolicy {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for ApprovalPolicy {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s.trim().to_ascii_lowercase().as_str() {
            "ask" => Ok(ApprovalPolicy::Ask),
            "auto" => Ok(ApprovalPolicy::Auto),
            "never" => Ok(ApprovalPolicy::Never),
            "unattended" | "autonomy" | "full-autonomy" | "full_autonomy" | "fullauto"
            | "full-auto" => Ok(ApprovalPolicy::Unattended),
            other => Err(format!("invalid approval policy '{other}' (expected ask|auto|never)")),
        }
    }
}

/// Predicted or observed KV-cache reuse tier.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheTier {
    Live,
    Snap,
    Base,
    #[default]
    Cold,
}

impl CacheTier {
    pub const fn as_str(self) -> &'static str {
        match self {
            CacheTier::Live => "live",
            CacheTier::Snap => "snap",
            CacheTier::Base => "base",
            CacheTier::Cold => "cold",
        }
    }
}

impl fmt::Display for CacheTier {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Chat message role.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

impl Role {
    pub const fn as_str(self) -> &'static str {
        match self {
            Role::System => "system",
            Role::User => "user",
            Role::Assistant => "assistant",
            Role::Tool => "tool",
        }
    }
}

impl fmt::Display for Role {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// A tool invocation carrying its raw verbatim JSON `arguments` string.
/// NEVER re-serialize or normalize `arguments` on round-trip — preserves KV-cache bytes.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ToolCall {
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Canonical conversation message stored in sessions and sent to `apsis-core`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ChatMessage {
    pub role: Role,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_content: Option<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tool_calls: Vec<ToolCall>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_call_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

impl ChatMessage {
    pub fn system(content: impl Into<String>) -> Self {
        Self {
            role: Role::System,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn user(content: impl Into<String>) -> Self {
        Self {
            role: Role::User,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: None,
            name: None,
        }
    }

    pub fn assistant(
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Vec<ToolCall>,
    ) -> Self {
        Self {
            role: Role::Assistant,
            content,
            reasoning_content,
            tool_calls,
            tool_call_id: None,
            name: None,
        }
    }

    pub fn tool(call_id: impl Into<String>, name: impl Into<String>, content: impl Into<String>) -> Self {
        Self {
            role: Role::Tool,
            content: Some(content.into()),
            reasoning_content: None,
            tool_calls: Vec::new(),
            tool_call_id: Some(call_id.into()),
            name: Some(name.into()),
        }
    }

    /// Serialize to OpenAI-compatible message JSON while preserving `reasoning_content`
    /// and raw `tool_calls[].function.arguments` verbatim (no parsing/re-encoding).
    pub fn to_api_json(&self) -> Value {
        let mut obj = Map::new();
        obj.insert("role".to_string(), Value::String(self.role.as_str().to_string()));

        match &self.content {
            Some(text) => {
                obj.insert("content".to_string(), Value::String(text.clone()));
            }
            None if self.role == Role::Assistant && self.tool_calls.is_empty() => {
                obj.insert("content".to_string(), Value::String(String::new()));
            }
            None => {}
        }

        if let Some(reasoning) = &self.reasoning_content {
            obj.insert("reasoning_content".to_string(), Value::String(reasoning.clone()));
        }

        if !self.tool_calls.is_empty() {
            let calls: Vec<Value> = self
                .tool_calls
                .iter()
                .map(|tc| {
                    json!({
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.name,
                            "arguments": tc.arguments,
                        }
                    })
                })
                .collect();
            obj.insert("tool_calls".to_string(), Value::Array(calls));
        }

        if let Some(id) = &self.tool_call_id {
            obj.insert("tool_call_id".to_string(), Value::String(id.clone()));
        }

        if let Some(name) = &self.name {
            obj.insert("name".to_string(), Value::String(name.clone()));
        }

        Value::Object(obj)
    }
}

/// Kind of line inside a unified diff hunk.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum DiffLineKind {
    Context,
    Add,
    Remove,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffLine {
    pub kind: DiffLineKind,
    pub text: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DiffHunk {
    pub file: String,
    pub old_start: usize,
    pub new_start: usize,
    pub lines: Vec<DiffLine>,
}

/// Pre-edit file snapshot used by undo/revert.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FileSnapshot {
    pub path: PathBuf,
    pub existed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub content: Option<Vec<u8>>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TodoStatus {
    #[default]
    Pending,
    InProgress,
    Completed,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct TodoItem {
    pub content: String,
    pub status: TodoStatus,
    /// Present-continuous label shown while the item is in progress (e.g. "Running tests").
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_form: Option<String>,
    /// Content labels of items that must complete before this one can be started.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub blocked_by: Vec<String>,
}

/// Structured side-channel metadata returned with tool results.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ToolResultMeta {
    pub diffs: Vec<DiffHunk>,
    pub spilled_path: Option<PathBuf>,
    pub omitted_bytes: usize,
    pub exit_code: Option<i32>,
    pub job_id: Option<String>,
    pub added_lines: usize,
    pub removed_lines: usize,
    /// Rough token estimate of the tool output (`estimate_tokens`).
    #[serde(default)]
    pub tokens: usize,
    /// True when the tool result was caused by cancellation.
    #[serde(default)]
    pub cancelled: bool,
}

/// Rough token breakdown of the active context across seven categories.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct ContextBreakdown {
    pub system: usize,
    pub tools: usize,
    pub messages: usize,
    pub reasoning: usize,
    pub files: usize,
    pub shell: usize,
    pub subagents: usize,
}

/// Token usage reported by `apsis-core` for a single step.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct UsageInfo {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
    pub cached_tokens: usize,
}

/// Per-step KV-cache audit record.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CacheAudit {
    pub tier: CacheTier,
    pub base_fingerprint: String,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub new_prefill_tokens: usize,
    pub hit_pct: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unexpected_miss_reason: Option<String>,
}

/// Active request telemetry inside `/v1/stats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct RequestTelemetry {
    pub state: String,
    pub effort: String,
    pub elapsed_ms: f64,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub prefill_read: usize,
    pub prefill_total: usize,
    pub prefill_percent: f64,
    pub ttft_ms: f64,
    pub decode_tokens: usize,
    pub decode_ms: f64,
    pub tok_s: f64,
    pub thinking: bool,
    pub spec_verifies: u32,
    pub spec_tokens: u32,
    pub tokens_per_verify: f64,
}

/// Previous completed request summary inside `/v1/stats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LastTelemetry {
    pub at: u64,
    pub ok: bool,
    pub cancelled: bool,
    pub error: Option<String>,
    pub tokens: usize,
    pub secs: f64,
    pub tok_s: f64,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub ttft_ms: f64,
    pub effort: String,
    pub hits: u64,
    pub misses: u64,
    pub swaps: u64,
    pub slots_used: usize,
    pub slots_total: usize,
    pub hit_rate: Option<f64>,
}

/// Engine cache/VRAM info inside `/v1/stats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineInfo {
    pub gpu: String,
    pub vram_used: u64,
    pub vram_budget: u64,
    pub slots_used: usize,
    pub slots_total: usize,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub cache_swaps: u64,
    pub cache_hit_rate: f64,
    pub context_max: usize,
}

/// Host GPU sensor snapshot inside `/v1/stats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct GpuTelemetry {
    pub name: String,
    pub temp_c: Option<f64>,
    pub util: Option<f64>,
    pub mem_used_mb: Option<f64>,
    pub mem_total_mb: Option<f64>,
    pub power_w: Option<f64>,
    pub fan_pct: Option<f64>,
    pub age_s: f64,
}

/// Host RAM snapshot inside `/v1/stats`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct HostTelemetry {
    pub ram_used_mb: Option<f64>,
    pub ram_total_mb: Option<f64>,
}

/// Full JSON snapshot returned by `GET /v1/stats` (and `/stats`) on `apsis-core`.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct EngineStatsSnapshot {
    pub ok: bool,
    pub server: String,
    pub version: String,
    pub loaded: bool,
    pub model: String,
    pub variant: String,
    pub turbo: bool,
    pub effort: String,
    pub context: usize,
    pub state: String,
    pub request: Option<RequestTelemetry>,
    pub last: Option<LastTelemetry>,
    pub engine: EngineInfo,
    pub gpu: GpuTelemetry,
    pub host: HostTelemetry,
    pub error: Option<String>,
}

impl EngineStatsSnapshot {
    /// Instantaneous/average prefill throughput (new tokens/sec) during an active prefill.
    pub fn live_prefill_tok_s(&self) -> f64 {
        let Some(req) = &self.request else {
            return 0.0;
        };
        let new_tokens = req.prefill_read.saturating_sub(req.reused_tokens);
        if new_tokens == 0 {
            return 0.0;
        }
        let elapsed_ms = if req.ttft_ms > 0.0 {
            req.ttft_ms
        } else {
            req.elapsed_ms
        };
        if elapsed_ms <= 0.0 {
            return 0.0;
        }
        new_tokens as f64 / (elapsed_ms / 1000.0)
    }

    /// KV-cache reuse percentage for the active request, or the last completed request if idle.
    pub fn kv_hit_pct(&self) -> f64 {
        if let Some(req) = &self.request {
            if req.prompt_tokens > 0 {
                return (req.reused_tokens as f64 / req.prompt_tokens as f64 * 100.0).clamp(0.0, 100.0);
            }
        }
        if let Some(last) = &self.last {
            if last.prompt_tokens > 0 {
                return (last.reused_tokens as f64 / last.prompt_tokens as f64 * 100.0).clamp(0.0, 100.0);
            }
        }
        0.0
    }
}

/// Persisted session event envelope (append-only JSONL).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionEvent {
    pub seq: u64,
    pub timestamp_ms: u64,
    pub kind: SessionEventKind,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum SessionEventKind {
    SessionCreated {
        id: String,
        cwd: PathBuf,
        model: String,
        effort: Effort,
        title: String,
    },
    MessageAdded {
        message: ChatMessage,
        transient_context: bool,
    },
    AssistantTurn {
        message: ChatMessage,
        finish_reason: String,
        usage: UsageInfo,
        ttft_ms: f64,
        decode_ms: f64,
        decode_tok_s: f64,
        cache_audit: CacheAudit,
        step_index: usize,
    },
    ToolCalled {
        call: ToolCall,
    },
    ToolCompleted {
        call_id: String,
        name: String,
        output: String,
        is_error: bool,
        duration_ms: f64,
        meta: ToolResultMeta,
    },
    FileSnapshotTaken {
        turn_id: u64,
        snapshots: Vec<FileSnapshot>,
    },
    CompactionSummary {
        summary: String,
        recent_excerpt: String,
        shadowed_up_to_seq: u64,
        tokens_before: usize,
        tokens_after: usize,
        cache_reused_tokens: usize,
        cache_prompt_tokens: usize,
    },
    TodoUpdate {
        todos: Vec<TodoItem>,
    },
    ModeChanged {
        mode: AgentMode,
        goal: Option<String>,
    },
    PermissionChanged {
        sandbox: SandboxMode,
        approval: ApprovalPolicy,
    },
    UndoApplied {
        reverted_to_seq: u64,
        restored_files: Vec<String>,
    },
    SkillsDigest {
        digest: String,
    },
    InstructionsDigest {
        digest: String,
    },
    ToolOutputsPruned {
        call_ids: Vec<String>,
        tokens_saved_est: usize,
    },
    Notice {
        level: String,
        text: String,
    },
}

/// A prompt waiting in the daemon-side per-session queue.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct QueuedPromptInfo {
    pub id: String,
    pub text: String,
    pub created_at_ms: u64,
    /// Client-managed queue item (e.g. Blood GUI): persisted for recovery, but the
    /// daemon does not auto-drain it; the owning client claims it when idle.
    #[serde(default)]
    pub manual: bool,
}

/// Live streaming event emitted to CLI/TUI/Daemon SSE subscribers.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AgentEvent {
    TurnStarted {
        turn_id: u64,
        session_id: String,
    },
    StepStarted {
        step_index: usize,
        expected_tier: CacheTier,
        est_prompt_tokens: usize,
    },
    PrefillProgress {
        percent: f32,
        read_tokens: usize,
        total_tokens: usize,
        reused_tokens: usize,
        prefill_tok_s: f64,
        #[serde(default)]
        elapsed_ms: u64,
    },
    ReasoningDelta {
        text: String,
    },
    ContentDelta {
        text: String,
    },
    /// Live progress while the model is still generating a tool call's arguments.
    /// `arguments_bytes` grows with the raw tool-call payload; `path` is extracted
    /// from the partial payload when a file target is already readable.
    ToolCallProgress {
        index: usize,
        call_id: String,
        name: String,
        path: String,
        arguments_bytes: usize,
    },
    ToolCallStarted {
        call: ToolCall,
    },
    ToolCallFinished {
        call_id: String,
        name: String,
        output: String,
        is_error: bool,
        duration_ms: f64,
        meta: ToolResultMeta,
        #[serde(default)]
        tokens: usize,
        #[serde(default)]
        cancelled: bool,
    },
    ApprovalRequired {
        request_id: String,
        tool: String,
        summary: String,
        details: String,
    },
    ApprovalResolved {
        request_id: String,
        approved: bool,
    },
    QuestionRequired {
        request_id: String,
        questions: Value,
    },
    QuestionResolved {
        request_id: String,
        answer: Option<Value>,
        cancelled: bool,
    },
    QueueUpdated {
        items: Vec<QueuedPromptInfo>,
    },
    StepFinished {
        step_index: usize,
        finish_reason: String,
        usage: UsageInfo,
        ttft_ms: f64,
        decode_ms: f64,
        decode_tok_s: f64,
        cache_audit: CacheAudit,
        #[serde(default)]
        context_tokens_est: usize,
        #[serde(default)]
        context_breakdown: ContextBreakdown,
    },
    Compacted {
        tokens_before: usize,
        tokens_after: usize,
        cache_reused_tokens: usize,
        summary_preview: String,
    },
    TodoUpdated {
        todos: Vec<TodoItem>,
    },
    ModeUpdated {
        mode: AgentMode,
        goal: Option<String>,
    },
    TelemetryTick {
        stats: EngineStatsSnapshot,
    },
    Notice {
        level: String,
        text: String,
    },
    TurnFinished {
        turn_id: u64,
        cancelled: bool,
        error: Option<String>,
    },
}

/// Step-by-step monitoring ledger row.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct StepMetric {
    pub step_index: usize,
    pub timestamp_ms: u64,
    pub prompt_tokens: usize,
    pub reused_tokens: usize,
    pub new_prefill_tokens: usize,
    pub hit_pct: f32,
    pub cache_tier: CacheTier,
    pub output_tokens: usize,
    pub ttft_ms: f64,
    pub decode_ms: f64,
    pub tok_s: f64,
    pub tool_ms: f64,
    pub tool_count: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn effort_roundtrip_and_parse() {
        for e in [Effort::Off, Effort::Low, Effort::High, Effort::XHigh] {
            let s = e.to_string();
            assert_eq!(Effort::from_str(&s).unwrap(), e);
            let j = serde_json::to_string(&e).unwrap();
            assert_eq!(j, format!("\"{s}\""));
            assert_eq!(serde_json::from_str::<Effort>(&j).unwrap(), e);
        }
        assert_eq!(Effort::from_str("x-high").unwrap(), Effort::XHigh);
    }

    #[test]
    fn to_api_json_preserves_reasoning_and_raw_arguments() {
        let raw_args = r#"{ "description" : "list",  "command":"ls -la" }"#;
        let msg = ChatMessage::assistant(
            None,
            Some("Thinking step 1.".to_string()),
            vec![ToolCall {
                id: "call_1".to_string(),
                name: "bash".to_string(),
                arguments: raw_args.to_string(),
            }],
        );
        let j = msg.to_api_json();
        assert_eq!(j["role"], "assistant");
        assert!(j.get("content").is_none());
        assert_eq!(j["reasoning_content"], "Thinking step 1.");
        assert_eq!(j["tool_calls"][0]["id"], "call_1");
        assert_eq!(j["tool_calls"][0]["type"], "function");
        assert_eq!(j["tool_calls"][0]["function"]["name"], "bash");
        assert_eq!(j["tool_calls"][0]["function"]["arguments"], raw_args);
    }

    #[test]
    fn parses_engine_stats_json_and_computes_metrics() {
        let sample = r#"{
            "ok": true,
            "server": "apsis-core",
            "version": "0.1.0",
            "loaded": true,
            "model": "qwen4-35b-a3b",
            "variant": "q4",
            "turbo": true,
            "effort": "high",
            "context": 262144,
            "state": "prefill",
            "request": {
                "state": "prefill",
                "effort": "high",
                "elapsed_ms": 2000,
                "prompt_tokens": 10000,
                "reused_tokens": 8000,
                "prefill_read": 9000,
                "prefill_total": 10000,
                "prefill_percent": 50.0,
                "ttft_ms": 0,
                "decode_tokens": 0,
                "decode_ms": 0,
                "tok_s": 0.0,
                "thinking": false,
                "spec_verifies": 0,
                "spec_tokens": 0,
                "tokens_per_verify": 0.0
            },
            "last": null,
            "engine": {
                "gpu": "RTX 2060",
                "vram_used": 5000,
                "vram_budget": 6144,
                "slots_used": 4,
                "slots_total": 4,
                "cache_hits": 100,
                "cache_misses": 20,
                "cache_swaps": 5,
                "cache_hit_rate": 83.3,
                "context_max": 262144
            },
            "gpu": { "name": "RTX 2060", "temp_c": 61.5, "util": 98.0, "age_s": 1.0 },
            "host": { "ram_used_mb": 20480.0, "ram_total_mb": 65536.0 }
        }"#;
        let snap: EngineStatsSnapshot = serde_json::from_str(sample).unwrap();
        assert!(snap.loaded);
        assert_eq!(snap.live_prefill_tok_s(), 500.0);
        assert_eq!(snap.kv_hit_pct(), 80.0);

        let partial: EngineStatsSnapshot = serde_json::from_str(r#"{"ok":true}"#).unwrap();
        assert!(partial.ok);
        assert_eq!(partial.live_prefill_tok_s(), 0.0);
        assert_eq!(partial.kv_hit_pct(), 0.0);
    }

    #[test]
    fn session_and_agent_events_roundtrip() {
        let sev = SessionEvent {
            seq: 1,
            timestamp_ms: 123456,
            kind: SessionEventKind::TodoUpdate {
                todos: vec![TodoItem {
                    content: "Implement apsis-shell-core".to_string(),
                    status: TodoStatus::InProgress,
                    active_form: None,
                    blocked_by: Vec::new(),
                }],
            },
        };
        let s = serde_json::to_string(&sev).unwrap();
        let back: SessionEvent = serde_json::from_str(&s).unwrap();
        assert_eq!(back, sev);

        let aev = AgentEvent::PrefillProgress {
            percent: 42.5,
            read_tokens: 4250,
            total_tokens: 10000,
            reused_tokens: 2000,
            prefill_tok_s: 612.0,
            elapsed_ms: 1870,
        };
        let a = serde_json::to_string(&aev).unwrap();
        let aback: AgentEvent = serde_json::from_str(&a).unwrap();
        assert_eq!(aback, aev);
    }

    #[test]
    fn new_event_and_meta_fields_default_for_older_payloads() {
        let old_tool = r#"{"type":"tool_call_finished","call_id":"c1","name":"read","output":"ok","is_error":false,"duration_ms":1.0,"meta":{}}"#;
        let ev: AgentEvent = serde_json::from_str(old_tool).unwrap();
        match ev {
            AgentEvent::ToolCallFinished {
                tokens,
                cancelled,
                meta,
                ..
            } => {
                assert_eq!(tokens, 0);
                assert!(!cancelled);
                assert_eq!(meta.tokens, 0);
                assert!(!meta.cancelled);
            }
            other => panic!("unexpected event: {other:?}"),
        }

        let old_step = r#"{"type":"step_finished","step_index":0,"finish_reason":"stop","usage":{},"ttft_ms":0.0,"decode_ms":0.0,"decode_tok_s":0.0,"cache_audit":{"tier":"cold","base_fingerprint":"fp","prompt_tokens":0,"reused_tokens":0,"new_prefill_tokens":0,"hit_pct":0.0}}"#;
        let ev: AgentEvent = serde_json::from_str(old_step).unwrap();
        match ev {
            AgentEvent::StepFinished {
                context_tokens_est,
                context_breakdown,
                ..
            } => {
                assert_eq!(context_tokens_est, 0);
                assert_eq!(context_breakdown, ContextBreakdown::default());
            }
            other => panic!("unexpected event: {other:?}"),
        }

        let partial: ContextBreakdown = serde_json::from_str(r#"{"files":42}"#).unwrap();
        assert_eq!(partial.files, 42);
        assert_eq!(partial.system, 0);
    }
}

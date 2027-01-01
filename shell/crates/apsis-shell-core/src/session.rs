//! Append-only JSONL session store with deterministic titles, cache-lineage forks,
//! compaction-aware message derivation, and turn-level file snapshot undo.

use crate::cache_guard::{context_breakdown_from_messages, estimate_tokens};
use crate::types::{
    AgentMode, ApprovalPolicy, ChatMessage, ContextBreakdown, Effort, FileSnapshot, Role,
    SandboxMode, SessionEvent, SessionEventKind, StepMetric, TodoItem, ToolResultMeta,
};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::{HashMap, HashSet};
use std::fs::{self, OpenOptions};
use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};
use uuid::Uuid;

const DEFAULT_TITLE: &str = "New session";

/// Summary metadata for a stored session.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SessionMeta {
    pub id: String,
    pub cwd: PathBuf,
    pub model: String,
    pub effort: Effort,
    pub title: String,
    pub created_at_ms: u64,
    pub updated_at_ms: u64,
    pub event_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    pub root_session_id: String,
}

/// JSON-friendly projection of a session's active event log for the GUI timeline.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SessionHistory {
    pub ok: bool,
    pub session_id: String,
    pub messages: Vec<Value>,
    pub todos: Vec<TodoItem>,
    pub mode: AgentMode,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub goal: Option<String>,
    pub step_metrics: Vec<StepMetric>,
    pub context_breakdown: ContextBreakdown,
}

impl Default for SessionHistory {
    fn default() -> Self {
        Self {
            ok: true,
            session_id: String::new(),
            messages: Vec::new(),
            todos: Vec::new(),
            mode: AgentMode::Build,
            goal: None,
            step_metrics: Vec::new(),
            context_breakdown: ContextBreakdown::default(),
        }
    }
}

/// Append-only JSONL session store rooted at `<sessions_dir>/<id>/session.jsonl`.
#[derive(Debug, Clone)]
pub struct SessionStore {
    dir: PathBuf,
    file: PathBuf,
    meta: SessionMeta,
    events: Vec<SessionEvent>,
    next_seq: u64,
}

/// Strips shell-injected XML context blocks (`<environment>`, `<project_instructions>`,
/// `<skills_catalog>`, `<system-reminder>`, `<skill_content>`, `<available_skills>`) from a
/// user message body, preserving the actual prompt text (including multi-line prompts).
pub fn strip_injected_context(text: &str) -> String {
    const BLOCKS: [&str; 6] = [
        "environment",
        "project_instructions",
        "skills_catalog",
        "system-reminder",
        "skill_content",
        "available_skills",
    ];
    let mut out: Vec<&str> = Vec::new();
    let mut open: Option<&'static str> = None;
    for raw in text.lines() {
        let trimmed = raw.trim_start();
        if let Some(tag) = open {
            if trimmed.starts_with(&format!("</{tag}")) {
                open = None;
            }
            continue;
        }
        if trimmed.starts_with('<') {
            if let Some(tag) = BLOCKS.iter().copied().find(|t| {
                trimmed.starts_with(&format!("<{t}>")) || trimmed.starts_with(&format!("<{t} "))
            }) {
                let close = format!("</{tag}");
                let opens_once = trimmed.matches(&format!("<{tag}")).count();
                let closes_once = trimmed.matches(&close).count();
                if opens_once > closes_once && !trimmed.contains(&close) {
                    open = Some(tag);
                }
                continue;
            }
        }
        out.push(raw);
    }
    while out.first().map(|l| l.trim().is_empty()).unwrap_or(false) {
        out.remove(0);
    }
    while out.last().map(|l| l.trim().is_empty()).unwrap_or(false) {
        out.pop();
    }
    out.join("\n")
}

/// Stub replacing a pruned tool output in model-visible projections.
pub fn pruned_output_stub(name: &str, output: &str) -> String {
    format!(
        "[tool output pruned to save context: {name}, {} bytes; re-run the tool if needed]",
        output.len()
    )
}

impl SessionStore {
    /// Current wall-clock timestamp in Unix milliseconds.
    pub fn now_ms() -> u64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_millis() as u64)
            .unwrap_or(0)
    }

    /// Generate a deterministic local title from the first user prompt (zero LLM calls).
    /// Takes the first non-empty line, collapses whitespace, and caps at 64 UTF-8 chars.
    pub fn deterministic_title(first_user_prompt: &str) -> String {
        // The first user message may carry injected XML context blocks
        // (<environment>, <skills_catalog>, <system-reminder>, ...). Skip those
        // blocks and title the session from the actual user prompt.
        let cleaned = strip_injected_context(first_user_prompt);
        let candidate = cleaned
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("");
        if candidate.is_empty() {
            return DEFAULT_TITLE.to_string();
        }
        let collapsed = candidate.split_whitespace().collect::<Vec<_>>().join(" ");
        let mut out = String::new();
        for ch in collapsed.chars().take(64) {
            out.push(ch);
        }
        let trimmed = out.trim();
        if trimmed.is_empty() {
            DEFAULT_TITLE.to_string()
        } else {
            trimmed.to_string()
        }
    }

    /// Updates and persists the working directory associated with this session.
    pub fn set_cwd(&mut self, cwd: &Path) -> Result<()> {
        self.meta.cwd = cwd.to_path_buf();
        self.meta.updated_at_ms = Self::now_ms();
        write_meta(&self.dir, &self.meta)
    }

    /// Changes the session title when it still has the default placeholder.
    pub fn retitle_from_prompt(&mut self, user_text: &str) -> Result<()> {
        if self.meta.title != DEFAULT_TITLE {
            return Ok(());
        }
        let candidate = Self::deterministic_title(user_text);
        if candidate == DEFAULT_TITLE {
            return Ok(());
        }
        self.meta.title = candidate;
        self.meta.updated_at_ms = Self::now_ms();
        write_meta(&self.dir, &self.meta)?;
        Ok(())
    }

    /// Create a new session under `<sessions_dir>/<id>/session.jsonl`.
    pub fn create(
        sessions_dir: &Path,
        cwd: &Path,
        model: &str,
        effort: Effort,
        title: Option<&str>,
    ) -> Result<Self> {
        let id = Uuid::new_v4().to_string();
        let dir = sessions_dir.join(&id);
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create session directory {}", dir.display()))?;
        let file = dir.join("session.jsonl");
        let now = Self::now_ms();
        let resolved_title = title
            .map(Self::deterministic_title)
            .unwrap_or_else(|| DEFAULT_TITLE.to_string());

        let meta = SessionMeta {
            id: id.clone(),
            cwd: cwd.to_path_buf(),
            model: model.to_string(),
            effort,
            title: resolved_title.clone(),
            created_at_ms: now,
            updated_at_ms: now,
            event_count: 0,
            parent_id: None,
            root_session_id: id.clone(),
        };

        let mut store = Self {
            dir,
            file,
            meta,
            events: Vec::new(),
            next_seq: 1,
        };

        store.append(SessionEventKind::SessionCreated {
            id,
            cwd: cwd.to_path_buf(),
            model: model.to_string(),
            effort,
            title: resolved_title,
        })?;

        Ok(store)
    }

    /// Open an existing session by id from `sessions_dir`.
    pub fn open(sessions_dir: &Path, id: &str) -> Result<Self> {
        let dir = sessions_dir.join(id);
        let file = dir.join("session.jsonl");
        if !file.is_file() {
            bail!("session '{id}' not found at {}", file.display());
        }

        let events = read_jsonl_events(&file)?;
        let meta_path = dir.join("meta.json");
        let mut meta = if meta_path.is_file() {
            fs::read_to_string(&meta_path)
                .ok()
                .and_then(|s| serde_json::from_str::<SessionMeta>(&s).ok())
                .unwrap_or_else(|| reconstruct_meta(id, &events))
        } else {
            reconstruct_meta(id, &events)
        };

        meta.event_count = events.len();
        if let Some(last) = events.last() {
            meta.updated_at_ms = meta.updated_at_ms.max(last.timestamp_ms);
        }
        let next_seq = events.last().map(|e| e.seq + 1).unwrap_or(1);

        Ok(Self {
            dir,
            file,
            meta,
            events,
            next_seq,
        })
    }

    /// List all readable sessions in `sessions_dir`, sorted newest `updated_at_ms` first.
    pub fn list(sessions_dir: &Path) -> Result<Vec<SessionMeta>> {
        if !sessions_dir.exists() {
            return Ok(Vec::new());
        }
        let mut metas = Vec::new();
        for entry in fs::read_dir(sessions_dir)
            .with_context(|| format!("failed to read sessions dir {}", sessions_dir.display()))?
        {
            let Ok(entry) = entry else { continue };
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(id) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            if !path.join("session.jsonl").is_file() {
                continue;
            }
            if let Ok(store) = Self::open(sessions_dir, id) {
                metas.push(store.meta);
            }
        }
        metas.sort_by(|a, b| {
            b.updated_at_ms
                .cmp(&a.updated_at_ms)
                .then_with(|| b.id.cmp(&a.id))
        });
        Ok(metas)
    }

    /// Fork this session up to `up_to_seq` (inclusive), preserving `root_session_id`
    /// so engine KV-cache lineage remains linked.
    pub fn fork(&self, sessions_dir: &Path, up_to_seq: Option<u64>) -> Result<Self> {
        let cutoff = up_to_seq.unwrap_or_else(|| self.last_seq());
        let new_id = Uuid::new_v4().to_string();
        let dir = sessions_dir.join(&new_id);
        fs::create_dir_all(&dir)
            .with_context(|| format!("failed to create forked session dir {}", dir.display()))?;
        let file = dir.join("session.jsonl");
        let now = Self::now_ms();

        let copied: Vec<SessionEvent> = self
            .events
            .iter()
            .filter(|e| e.seq <= cutoff)
            .cloned()
            .collect();

        let mut writer = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(true)
            .open(&file)
            .with_context(|| format!("failed to open forked session log {}", file.display()))?;

        let mut events = copied;
        if events.is_empty() {
            events.push(SessionEvent {
                seq: 1,
                timestamp_ms: now,
                kind: SessionEventKind::SessionCreated {
                    id: new_id.clone(),
                    cwd: self.meta.cwd.clone(),
                    model: self.meta.model.clone(),
                    effort: self.meta.effort,
                    title: self.meta.title.clone(),
                },
            });
        }

        for ev in &events {
            let line = serde_json::to_string(ev)?;
            writer.write_all(line.as_bytes())?;
            writer.write_all(b"\n")?;
        }
        writer.flush()?;

        let next_seq = events.last().map(|e| e.seq + 1).unwrap_or(1);
        let meta = SessionMeta {
            id: new_id,
            cwd: self.meta.cwd.clone(),
            model: self.meta.model.clone(),
            effort: self.meta.effort,
            title: self.meta.title.clone(),
            created_at_ms: now,
            updated_at_ms: now,
            event_count: events.len(),
            parent_id: Some(self.meta.id.clone()),
            root_session_id: self.meta.root_session_id.clone(),
        };

        write_meta(&dir, &meta)?;

        Ok(Self {
            dir,
            file,
            meta,
            events,
            next_seq,
        })
    }

    /// Append a single event line to `session.jsonl`, flush immediately, and update metadata.
    pub fn append(&mut self, kind: SessionEventKind) -> Result<SessionEvent> {
        let now = Self::now_ms();
        let ev = SessionEvent {
            seq: self.next_seq,
            timestamp_ms: now,
            kind,
        };

        let line = serde_json::to_string(&ev)?;
        let mut f = OpenOptions::new()
            .create(true)
            .append(true)
            .open(&self.file)
            .with_context(|| format!("failed to open session log {}", self.file.display()))?;
        f.write_all(line.as_bytes())?;
        f.write_all(b"\n")?;
        f.flush()?;

        self.next_seq += 1;
        self.meta.updated_at_ms = now;
        self.meta.event_count = self.events.len() + 1;

        if let SessionEventKind::MessageAdded {
            ref message,
            transient_context: false,
        } = ev.kind
        {
            if message.role == Role::User && self.meta.title == DEFAULT_TITLE {
                if let Some(content) = message.content.as_deref() {
                    let candidate = Self::deterministic_title(content);
                    if candidate != DEFAULT_TITLE {
                        self.meta.title = candidate;
                    }
                }
            }
        }

        self.events.push(ev.clone());
        write_meta(&self.dir, &self.meta)?;
        Ok(ev)
    }

    pub fn dir(&self) -> &Path {
        &self.dir
    }

    pub fn id(&self) -> &str {
        &self.meta.id
    }

    pub fn meta(&self) -> &SessionMeta {
        &self.meta
    }

    pub fn events(&self) -> &[SessionEvent] {
        &self.events
    }

    pub fn last_seq(&self) -> u64 {
        self.events.last().map(|e| e.seq).unwrap_or(0)
    }

    /// Return references to all events that remain active after applying any
    /// `UndoApplied` events in sequence order.
    pub fn active_events_excluding_undone(&self) -> Vec<&SessionEvent> {
        filter_active_events(&self.events)
    }

    /// Project active session events into the exact OpenAI-compatible `ChatMessage` sequence,
    /// keeping `system_prompt` at index 0, honoring the latest `CompactionSummary` and all
    /// `UndoApplied` markers, and preserving `reasoning_content` and raw `tool_calls` verbatim.
    pub fn derive_messages(&self, system_prompt: &str) -> Vec<ChatMessage> {
        let active = self.active_events_excluding_undone();
        let mut out = Vec::with_capacity(active.len() + 2);
        out.push(ChatMessage::system(system_prompt));

        let mut pruned_ids: HashSet<String> = HashSet::new();
        for ev in &active {
            if let SessionEventKind::ToolOutputsPruned { call_ids, .. } = &ev.kind {
                for id in call_ids {
                    pruned_ids.insert(id.clone());
                }
            }
        }

        let mut start_after_seq = 0u64;
        for ev in active.iter().rev() {
            if let SessionEventKind::CompactionSummary {
                summary,
                recent_excerpt,
                shadowed_up_to_seq,
                ..
            } = &ev.kind
            {
                let mut checkpoint = format!("<compacted-summary>\n{summary}\n</compacted-summary>");
                if !recent_excerpt.trim().is_empty() {
                    checkpoint.push_str("\n<recent-messages>\n");
                    checkpoint.push_str(recent_excerpt);
                    checkpoint.push_str("\n</recent-messages>");
                }
                out.push(ChatMessage::user(checkpoint));
                start_after_seq = *shadowed_up_to_seq;
                break;
            }
        }

        for ev in active {
            if ev.seq <= start_after_seq {
                continue;
            }
            match &ev.kind {
                SessionEventKind::MessageAdded { message, .. } => {
                    out.push(message.clone());
                }
                SessionEventKind::AssistantTurn { message, .. } => {
                    out.push(message.clone());
                }
                SessionEventKind::ToolCompleted {
                    call_id,
                    name,
                    output,
                    ..
                } => {
                    let body = if pruned_ids.contains(call_id) {
                        pruned_output_stub(name, output)
                    } else {
                        output.clone()
                    };
                    out.push(ChatMessage::tool(call_id.clone(), name.clone(), body));
                }
                _ => {}
            }
        }

        out
    }

    pub fn latest_skills_digest(&self) -> Option<&str> {
        self.active_events_excluding_undone()
            .into_iter()
            .rev()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::SkillsDigest { digest } => Some(digest.as_str()),
                _ => None,
            })
    }

    pub fn latest_instructions_digest(&self) -> Option<&str> {
        self.active_events_excluding_undone()
            .into_iter()
            .rev()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::InstructionsDigest { digest } => Some(digest.as_str()),
                _ => None,
            })
    }

    /// Local micro-compaction: stubs out older large tool outputs in the projected model
    /// context without calling the engine, preserving the latest `keep_last` tool results.
    /// Appends a `ToolOutputsPruned` event (the raw outputs remain in the JSONL log) and
    /// returns `(pruned_count, est_tokens_saved)`. The caller must reset the cache guard
    /// because the historical prefix changes.
    pub fn prune_tool_outputs(&mut self, keep_last: usize, min_bytes: usize) -> Result<(usize, usize)> {
        let active = self.active_events_excluding_undone();
        let mut already: HashSet<String> = HashSet::new();
        for ev in &active {
            if let SessionEventKind::ToolOutputsPruned { call_ids, .. } = &ev.kind {
                for id in call_ids {
                    already.insert(id.clone());
                }
            }
        }
        let mut candidates: Vec<(String, String, usize)> = Vec::new();
        for ev in &active {
            if let SessionEventKind::ToolCompleted {
                call_id,
                name,
                output,
                ..
            } = &ev.kind
            {
                if already.contains(call_id) || output.len() < min_bytes {
                    continue;
                }
                candidates.push((call_id.clone(), name.clone(), output.len()));
            }
        }
        if candidates.len() <= keep_last {
            return Ok((0, 0));
        }
        let prune_count = candidates.len() - keep_last;
        let mut call_ids: Vec<String> = Vec::with_capacity(prune_count);
        let mut tokens_saved = 0usize;
        for (cid, name, bytes) in candidates.iter().take(prune_count) {
            let approx_out = "x".repeat(*bytes);
            let stub = pruned_output_stub(name, &approx_out);
            tokens_saved += estimate_tokens(&approx_out).saturating_sub(estimate_tokens(&stub));
            call_ids.push(cid.clone());
        }
        let count = call_ids.len();
        self.append(SessionEventKind::ToolOutputsPruned {
            call_ids,
            tokens_saved_est: tokens_saved,
        })?;
        Ok((count, tokens_saved))
    }

    pub fn current_todos(&self) -> Vec<TodoItem> {
        self.active_events_excluding_undone()
            .into_iter()
            .rev()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::TodoUpdate { todos } => Some(todos.clone()),
                _ => None,
            })
            .unwrap_or_default()
    }

    pub fn current_mode(&self) -> (AgentMode, Option<String>) {
        self.active_events_excluding_undone()
            .into_iter()
            .rev()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::ModeChanged { mode, goal } => Some((*mode, goal.clone())),
                _ => None,
            })
            .unwrap_or((AgentMode::Build, None))
    }

    pub fn current_permissions(&self) -> Option<(SandboxMode, ApprovalPolicy)> {
        self.active_events_excluding_undone()
            .into_iter()
            .rev()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::PermissionChanged { sandbox, approval } => {
                    Some((*sandbox, *approval))
                }
                _ => None,
            })
    }

    pub fn fold_step_metrics(&self) -> Vec<StepMetric> {
        let mut metrics: Vec<StepMetric> = Vec::new();
        for ev in self.active_events_excluding_undone() {
            match &ev.kind {
                SessionEventKind::AssistantTurn {
                    usage,
                    ttft_ms,
                    decode_ms,
                    decode_tok_s,
                    cache_audit,
                    step_index,
                    ..
                } => {
                    metrics.push(StepMetric {
                        step_index: *step_index,
                        timestamp_ms: ev.timestamp_ms,
                        prompt_tokens: cache_audit.prompt_tokens,
                        reused_tokens: cache_audit.reused_tokens,
                        new_prefill_tokens: cache_audit.new_prefill_tokens,
                        hit_pct: cache_audit.hit_pct,
                        cache_tier: cache_audit.tier,
                        output_tokens: usage.completion_tokens,
                        ttft_ms: *ttft_ms,
                        decode_ms: *decode_ms,
                        tok_s: *decode_tok_s,
                        tool_ms: 0.0,
                        tool_count: 0,
                    });
                }
                SessionEventKind::ToolCompleted { duration_ms, .. } => {
                    if let Some(last) = metrics.last_mut() {
                        last.tool_ms += *duration_ms;
                        last.tool_count += 1;
                    }
                }
                _ => {}
            }
        }
        metrics
    }

    /// Project the active (non-undone) event log into a GUI-ready timeline.
    ///
    /// `MessageAdded` and `AssistantTurn` yield one message item each (an assistant
    /// `MessageAdded` immediately followed by an `AssistantTurn` with the same content
    /// is merged rather than duplicated). `ToolCalled` + `ToolCompleted` are paired by
    /// `call_id` into a single `role: "tool"` item; `CompactionSummary` and `Notice`
    /// become `role: "notice"` items.
    pub fn history(&self, system_prompt: &str, tools_json: &str) -> SessionHistory {
        let active = self.active_events_excluding_undone();
        let mut messages: Vec<Value> = Vec::new();
        let mut pending_tools: HashMap<String, (u64, u64, String)> = HashMap::new();
        let mut todos = Vec::new();
        let mut mode = AgentMode::Build;
        let mut goal = None;
        let mut pruned_ids: HashSet<String> = HashSet::new();
        for ev in &active {
            if let SessionEventKind::ToolOutputsPruned { call_ids, .. } = &ev.kind {
                for id in call_ids {
                    pruned_ids.insert(id.clone());
                }
            }
        }

        for ev in active {
            let seq = ev.seq;
            let ts = ev.timestamp_ms;
            match &ev.kind {
                SessionEventKind::MessageAdded {
                    message,
                    transient_context,
                } => {
                    let raw_text = message.content.clone().unwrap_or_default();
                    let display_text = if message.role == Role::User {
                        strip_injected_context(&raw_text)
                    } else {
                        raw_text
                    };
                    let mut item = json!({
                        "seq": seq,
                        "ts": ts,
                        "timestamp_ms": ts,
                        "role": message.role.as_str(),
                        "text": display_text,
                        "transient_context": transient_context,
                    });
                    if let Some(reasoning) = &message.reasoning_content {
                        item["reasoning"] = json!(reasoning);
                    }
                    if !message.tool_calls.is_empty() {
                        item["tool_calls"] = json!(message.tool_calls);
                    }
                    messages.push(item);
                }
                SessionEventKind::AssistantTurn {
                    message,
                    finish_reason,
                    usage,
                    ttft_ms,
                    decode_ms,
                    decode_tok_s,
                    cache_audit,
                    step_index,
                } => {
                    let text = message.content.clone().unwrap_or_default();
                    let mut item = json!({
                        "seq": seq,
                        "ts": ts,
                        "timestamp_ms": ts,
                        "role": "assistant",
                        "text": text,
                        "reasoning": message.reasoning_content.clone().unwrap_or_default(),
                        "step_index": step_index,
                        "usage": usage,
                        "ttft_ms": ttft_ms,
                        "decode_ms": decode_ms,
                        "decode_tok_s": decode_tok_s,
                        "hit_pct": cache_audit.hit_pct,
                        "tier": cache_audit.tier.as_str(),
                        "finish_reason": finish_reason,
                    });
                    if !message.tool_calls.is_empty() {
                        item["tool_calls"] = json!(message.tool_calls);
                    }
                    let duplicate = messages.last().and_then(Value::as_object).map(|o| {
                        o.get("role").and_then(Value::as_str) == Some("assistant")
                            && o.get("text").and_then(Value::as_str) == Some(text.as_str())
                            && o.get("reasoning")
                                .and_then(Value::as_str)
                                .unwrap_or("")
                                .is_empty()
                    }) == Some(true);
                    if duplicate {
                        if let Some(prev) = messages.last() {
                            item["seq"] = prev["seq"].clone();
                            item["ts"] = prev["ts"].clone();
                            item["timestamp_ms"] = prev["ts"].clone();
                        }
                        if let Some(last) = messages.last_mut() {
                            *last = item;
                        }
                    } else {
                        messages.push(item);
                    }
                }
                SessionEventKind::ToolCalled { call } => {
                    pending_tools.insert(
                        call.id.clone(),
                        (seq, ts, call.arguments.clone()),
                    );
                }
                SessionEventKind::ToolCompleted {
                    call_id,
                    name,
                    output,
                    is_error,
                    duration_ms,
                    meta,
                } => {
                    let (start_seq, start_ts, arguments) = pending_tools
                        .remove(call_id)
                        .unwrap_or((seq, ts, String::new()));
                    let pruned = pruned_ids.contains(call_id);
                    let shown_output = if pruned {
                        pruned_output_stub(name, output)
                    } else {
                        output.clone()
                    };
                    let mut item = json!({
                        "seq": start_seq,
                        "ts": start_ts,
                        "timestamp_ms": start_ts,
                        "role": "tool",
                        "call_id": call_id,
                        "name": name,
                        "arguments": arguments,
                        "output": shown_output,
                        "is_error": is_error,
                        "duration_ms": duration_ms,
                        "meta": meta,
                    });
                    if pruned {
                        item["pruned"] = json!(true);
                        item["pruned_bytes"] = json!(output.len());
                    }
                    messages.push(item);
                }
                SessionEventKind::CompactionSummary {
                    summary,
                    tokens_before,
                    tokens_after,
                    cache_reused_tokens,
                    shadowed_up_to_seq,
                    ..
                } => {
                    messages.push(json!({
                        "seq": seq,
                        "ts": ts,
                        "timestamp_ms": ts,
                        "role": "notice",
                        "text": summary,
                        "compaction": {
                            "tokens_before": tokens_before,
                            "tokens_after": tokens_after,
                            "cache_reused_tokens": cache_reused_tokens,
                            "shadowed_up_to_seq": shadowed_up_to_seq,
                        },
                    }));
                }
                SessionEventKind::Notice { level, text } => {
                    messages.push(json!({
                        "seq": seq,
                        "ts": ts,
                        "timestamp_ms": ts,
                        "role": "notice",
                        "level": level,
                        "text": text,
                    }));
                }
                SessionEventKind::TodoUpdate { todos: next } => {
                    todos = next.clone();
                }
                SessionEventKind::ModeChanged { mode: m, goal: g } => {
                    mode = *m;
                    goal = g.clone();
                }
                _ => {}
            }
        }

        // Tool calls still in flight appear as running tool items.
        let mut unfinished: Vec<(u64, u64, String, String)> = pending_tools
            .into_iter()
            .map(|(call_id, (seq, ts, arguments))| (seq, ts, call_id, arguments))
            .collect();
        unfinished.sort_by_key(|(seq, ..)| *seq);
        for (seq, ts, call_id, arguments) in unfinished {
            messages.push(json!({
                "seq": seq,
                "ts": ts,
                "timestamp_ms": ts,
                "role": "tool",
                "call_id": call_id,
                "arguments": arguments,
                "output": "",
                "is_error": false,
                "duration_ms": 0.0,
                "meta": ToolResultMeta::default(),
                "running": true,
            }));
        }
        messages.sort_by_key(|m| m.get("seq").and_then(Value::as_u64).unwrap_or(0));

        SessionHistory {
            ok: true,
            session_id: self.meta.id.clone(),
            messages,
            todos,
            mode,
            goal,
            step_metrics: self.fold_step_metrics(),
            context_breakdown: context_breakdown_from_messages(
                &self.derive_messages(system_prompt),
                system_prompt,
                tools_json,
            ),
        }
    }

    /// Renames the session (persisted in `meta.json`). Returns the trimmed title.
    pub fn rename(&mut self, title: &str) -> Result<String> {
        let clean = title.trim();
        if clean.is_empty() {
            bail!("title must not be empty");
        }
        let capped: String = clean.chars().take(120).collect();
        self.meta.title = capped.clone();
        self.meta.updated_at_ms = Self::now_ms();
        write_meta(&self.dir, &self.meta)?;
        Ok(capped)
    }

    pub fn latest_turn_id(&self) -> u64 {
        self.active_events_excluding_undone()
            .into_iter()
            .rev()
            .find_map(|ev| match &ev.kind {
                SessionEventKind::FileSnapshotTaken { turn_id, .. } => Some(*turn_id),
                _ => None,
            })
            .unwrap_or(0)
    }

    /// Restore files modified in the latest snapshot-tracked turn back to their earliest
    /// pre-image in that turn and append `UndoApplied`.
    pub fn undo_last_turn(&mut self) -> Result<(u64, Vec<String>)> {
        let active = self.active_events_excluding_undone();
        let Some((target_idx, target_turn_id)) = active
            .iter()
            .enumerate()
            .rev()
            .find_map(|(idx, ev)| match &ev.kind {
                SessionEventKind::FileSnapshotTaken { turn_id, .. } => Some((idx, *turn_id)),
                _ => None,
            })
        else {
            bail!("nothing to undo");
        };

        let mut earliest_idx = target_idx;
        let mut seen_paths: HashSet<PathBuf> = HashSet::new();
        let mut snapshots_to_restore: Vec<FileSnapshot> = Vec::new();

        for (idx, ev) in active.iter().enumerate() {
            if let SessionEventKind::FileSnapshotTaken { turn_id, snapshots } = &ev.kind {
                if *turn_id == target_turn_id {
                    if idx < earliest_idx {
                        earliest_idx = idx;
                    }
                    // Keep the earliest pre-image for each file touched during the turn.
                    for snap in snapshots {
                        if seen_paths.insert(snap.path.clone()) {
                            snapshots_to_restore.push(snap.clone());
                        }
                    }
                }
            }
        }

        // Walk back to the user prompt that started this turn. Between the prompt and
        // the first snapshot there are normally assistant/tool events (and transient
        // reminders), so skip all of them instead of stopping at the first tool event.
        let mut revert_before_idx = earliest_idx;
        let mut found_user = false;
        while revert_before_idx > 0 {
            let prev = active[revert_before_idx - 1];
            match &prev.kind {
                SessionEventKind::MessageAdded { message, .. } if message.role == Role::User => {
                    revert_before_idx -= 1;
                    found_user = true;
                    break;
                }
                _ => {
                    revert_before_idx -= 1;
                }
            }
        }
        // Also roll back injected context reminders prepended to this turn's prompt.
        if found_user {
            loop {
                if revert_before_idx == 0 {
                    break;
                }
                let prev = active[revert_before_idx - 1];
                let injected_user = match &prev.kind {
                    SessionEventKind::MessageAdded { message, .. } if message.role == Role::User => {
                        message
                            .content
                            .as_deref()
                            .map(|c| c.trim_start().starts_with('<'))
                            .unwrap_or(false)
                    }
                    _ => false,
                };
                if injected_user {
                    revert_before_idx -= 1;
                } else {
                    break;
                }
            }
        }
        let reverted_to_seq = if revert_before_idx > 0 {
            active[revert_before_idx - 1].seq
        } else {
            0
        };

        let mut restored_files = Vec::with_capacity(snapshots_to_restore.len());
        for snap in snapshots_to_restore {
            if snap.existed {
                if let Some(parent) = snap.path.parent() {
                    if !parent.as_os_str().is_empty() {
                        fs::create_dir_all(parent).with_context(|| {
                            format!("failed to create parent dir {}", parent.display())
                        })?;
                    }
                }
                let bytes = snap.content.as_deref().unwrap_or(&[]);
                fs::write(&snap.path, bytes).with_context(|| {
                    format!("failed to restore file {}", snap.path.display())
                })?;
            } else if snap.path.exists() {
                fs::remove_file(&snap.path).with_context(|| {
                    format!("failed to remove created file {}", snap.path.display())
                })?;
            }
            restored_files.push(snap.path.display().to_string());
        }

        self.append(SessionEventKind::UndoApplied {
            reverted_to_seq,
            restored_files: restored_files.clone(),
        })?;

        Ok((reverted_to_seq, restored_files))
    }
}

/// Filter out events reverted by any `UndoApplied` control event in sequence order.
pub(crate) fn filter_active_events(events: &[SessionEvent]) -> Vec<&SessionEvent> {
    let mut active: Vec<&SessionEvent> = Vec::with_capacity(events.len());
    for ev in events {
        if let SessionEventKind::UndoApplied {
            reverted_to_seq, ..
        } = &ev.kind
        {
            active.retain(|e| e.seq <= *reverted_to_seq);
        } else {
            active.push(ev);
        }
    }
    active
}

fn read_jsonl_events(path: &Path) -> Result<Vec<SessionEvent>> {
    let f = fs::File::open(path)
        .with_context(|| format!("failed to open session log {}", path.display()))?;
    let reader = BufReader::new(f);
    let mut events = Vec::new();
    for (line_no, line_res) in reader.lines().enumerate() {
        let line = line_res
            .with_context(|| format!("failed reading {} line {}", path.display(), line_no + 1))?;
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let ev: SessionEvent = serde_json::from_str(trimmed).with_context(|| {
            format!("failed parsing {} line {}", path.display(), line_no + 1)
        })?;
        events.push(ev);
    }
    Ok(events)
}

fn write_meta(dir: &Path, meta: &SessionMeta) -> Result<()> {
    let meta_path = dir.join("meta.json");
    let json = serde_json::to_string_pretty(meta)?;
    fs::write(&meta_path, json)
        .with_context(|| format!("failed to write {}", meta_path.display()))?;
    Ok(())
}

fn reconstruct_meta(id: &str, events: &[SessionEvent]) -> SessionMeta {
    let mut cwd = PathBuf::from(".");
    let mut model = String::new();
    let mut effort = Effort::default();
    let mut title = DEFAULT_TITLE.to_string();
    let mut created_at_ms = events.first().map(|e| e.timestamp_ms).unwrap_or(0);
    let updated_at_ms = events.last().map(|e| e.timestamp_ms).unwrap_or(created_at_ms);

    for ev in events {
        match &ev.kind {
            SessionEventKind::SessionCreated {
                cwd: c,
                model: m,
                effort: ef,
                title: t,
                ..
            } => {
                cwd = c.clone();
                model = m.clone();
                effort = *ef;
                if !t.trim().is_empty() {
                    title = t.clone();
                }
                created_at_ms = ev.timestamp_ms;
            }
            SessionEventKind::MessageAdded {
                message,
                transient_context: false,
            } if message.role == Role::User && title == DEFAULT_TITLE => {
                if let Some(content) = message.content.as_deref() {
                    title = SessionStore::deterministic_title(content);
                }
            }
            _ => {}
        }
    }

    SessionMeta {
        id: id.to_string(),
        cwd,
        model,
        effort,
        title,
        created_at_ms,
        updated_at_ms,
        event_count: events.len(),
        parent_id: None,
        root_session_id: id.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::types::{CacheAudit, CacheTier, TodoStatus, ToolCall, ToolResultMeta, UsageInfo};

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "apsis-shell-core-session-{label}-{}-{}",
            std::process::id(),
            Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn set_cwd_updates_and_persists_session_meta() {
        let ws_a = temp_dir("cwd-a");
        let ws_b = temp_dir("cwd-b");
        let sessions = temp_dir("cwd-sessions");
        let mut store =
            SessionStore::create(&sessions, &ws_a, "qwen4-35b-a3b", Effort::High, None).unwrap();
        store.set_cwd(&ws_b).unwrap();
        assert_eq!(store.meta().cwd, ws_b);
        let reopened = SessionStore::open(&sessions, store.id()).unwrap();
        assert_eq!(reopened.meta().cwd, ws_b);
    }

    fn dummy_audit() -> CacheAudit {
        CacheAudit {
            tier: CacheTier::Live,
            base_fingerprint: "fp".into(),
            prompt_tokens: 100,
            reused_tokens: 80,
            new_prefill_tokens: 20,
            hit_pct: 80.0,
            unexpected_miss_reason: None,
        }
    }

    #[test]
    fn deterministic_title_collapses_whitespace_and_caps_utf8_chars() {
        assert_eq!(SessionStore::deterministic_title(""), "New session");
        assert_eq!(
            SessionStore::deterministic_title("\n  Fix   the\tbug\nsecond line"),
            "Fix the bug"
        );
        let long_ru = "Привет".repeat(20); // 120 chars, 240 bytes
        let t = SessionStore::deterministic_title(&long_ru);
        assert_eq!(t.chars().count(), 64);
    }

    #[test]
    fn create_append_open_list_and_fork_preserve_lineage() {
        let root = temp_dir("lineage");
        let sessions = root.join("sessions");
        let mut s1 = SessionStore::create(&sessions, &root, "qwen4-35b-a3b", Effort::High, None).unwrap();
        assert_eq!(s1.meta().title, "New session");
        assert_eq!(s1.meta().root_session_id, s1.id());

        s1.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user("Refactor  parser\nwith tests"),
            transient_context: false,
        })
        .unwrap();
        assert_eq!(s1.meta().title, "Refactor parser");

        let raw_args = r#"{ "path" : "src/main.rs" }"#;
        let asst_seq = s1
            .append(SessionEventKind::AssistantTurn {
                message: ChatMessage::assistant(
                    None,
                    Some("Need to inspect main.rs".into()),
                    vec![ToolCall {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: raw_args.into(),
                    }],
                ),
                finish_reason: "tool_calls".into(),
                usage: UsageInfo {
                    prompt_tokens: 100,
                    completion_tokens: 25,
                    total_tokens: 125,
                    cached_tokens: 80,
                },
                ttft_ms: 50.0,
                decode_ms: 250.0,
                decode_tok_s: 100.0,
                cache_audit: dummy_audit(),
                step_index: 0,
            })
            .unwrap()
            .seq;
        s1.append(SessionEventKind::ToolCompleted {
            call_id: "c1".into(),
            name: "read".into(),
            output: "fn main() {}".into(),
            is_error: false,
            duration_ms: 12.0,
            meta: ToolResultMeta::default(),
        })
        .unwrap();

        let reopened = SessionStore::open(&sessions, s1.id()).unwrap();
        assert_eq!(reopened.events().len(), s1.events().len());
        let msgs = reopened.derive_messages("SYS");
        assert_eq!(msgs.len(), 4);
        assert_eq!(msgs[0], ChatMessage::system("SYS"));
        assert_eq!(msgs[2].reasoning_content.as_deref(), Some("Need to inspect main.rs"));
        assert_eq!(msgs[2].tool_calls[0].arguments, raw_args);
        assert_eq!(msgs[3].tool_call_id.as_deref(), Some("c1"));

        std::thread::sleep(std::time::Duration::from_millis(2));
        let forked = s1.fork(&sessions, Some(asst_seq)).unwrap();
        assert_ne!(forked.id(), s1.id());
        assert_eq!(forked.meta().parent_id.as_deref(), Some(s1.id()));
        assert_eq!(forked.meta().root_session_id, s1.id());
        assert_eq!(forked.last_seq(), asst_seq);

        let listed = SessionStore::list(&sessions).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, forked.id());

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn derive_messages_honors_compaction_and_state_accessors() {
        let root = temp_dir("compact");
        let sessions = root.join("sessions");
        let mut s = SessionStore::create(&sessions, &root, "m", Effort::High, Some("T")).unwrap();
        let u1 = s
            .append(SessionEventKind::MessageAdded {
                message: ChatMessage::user("old"),
                transient_context: false,
            })
            .unwrap()
            .seq;
        s.append(SessionEventKind::CompactionSummary {
            summary: "did old work".into(),
            recent_excerpt: "user: old".into(),
            shadowed_up_to_seq: u1,
            tokens_before: 1000,
            tokens_after: 100,
            cache_reused_tokens: 950,
            cache_prompt_tokens: 1000,
        })
        .unwrap();
        s.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user("new"),
            transient_context: false,
        })
        .unwrap();
        s.append(SessionEventKind::SkillsDigest {
            digest: "abc123".into(),
        })
        .unwrap();
        s.append(SessionEventKind::TodoUpdate {
            todos: vec![TodoItem {
                content: "ship".into(),
                status: TodoStatus::InProgress,
                active_form: None,
                blocked_by: Vec::new(),
            }],
        })
        .unwrap();
        s.append(SessionEventKind::ModeChanged {
            mode: AgentMode::Plan,
            goal: Some("design".into()),
        })
        .unwrap();
        s.append(SessionEventKind::PermissionChanged {
            sandbox: SandboxMode::ReadOnly,
            approval: ApprovalPolicy::Ask,
        })
        .unwrap();

        let msgs = s.derive_messages("SYS");
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[0].content.as_deref(), Some("SYS"));
        let cp = msgs[1].content.as_deref().unwrap();
        assert!(cp.contains("<compacted-summary>\ndid old work\n</compacted-summary>"));
        assert!(cp.contains("<recent-messages>\nuser: old\n</recent-messages>"));
        assert_eq!(msgs[2].content.as_deref(), Some("new"));

        assert_eq!(s.latest_skills_digest(), Some("abc123"));
        assert_eq!(s.current_todos().len(), 1);
        assert_eq!(s.current_mode(), (AgentMode::Plan, Some("design".into())));
        assert_eq!(
            s.current_permissions(),
            Some((SandboxMode::ReadOnly, ApprovalPolicy::Ask))
        );
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn undo_last_turn_restores_modified_and_deletes_created_files() {
        let root = temp_dir("undo");
        let sessions = root.join("sessions");
        let existing = root.join("a.txt");
        let created = root.join("b.txt");
        fs::write(&existing, b"v0").unwrap();

        let mut s = SessionStore::create(&sessions, &root, "m", Effort::High, None).unwrap();
        let u1_seq = s
            .append(SessionEventKind::MessageAdded {
                message: ChatMessage::user("turn 1"),
                transient_context: false,
            })
            .unwrap()
            .seq;
        s.append(SessionEventKind::FileSnapshotTaken {
            turn_id: 1,
            snapshots: vec![FileSnapshot {
                path: existing.clone(),
                existed: true,
                content: Some(b"v0".to_vec()),
            }],
        })
        .unwrap();
        fs::write(&existing, b"v1").unwrap();
        s.append(SessionEventKind::AssistantTurn {
            message: ChatMessage::assistant(Some("done 1".into()), None, vec![]),
            finish_reason: "stop".into(),
            usage: UsageInfo::default(),
            ttft_ms: 1.0,
            decode_ms: 1.0,
            decode_tok_s: 1.0,
            cache_audit: dummy_audit(),
            step_index: 0,
        })
        .unwrap();

        // Turn 2 modifies a.txt twice and creates b.txt
        s.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user("turn 2"),
            transient_context: false,
        })
        .unwrap();
        s.append(SessionEventKind::FileSnapshotTaken {
            turn_id: 2,
            snapshots: vec![FileSnapshot {
                path: existing.clone(),
                existed: true,
                content: Some(b"v1".to_vec()),
            }],
        })
        .unwrap();
        fs::write(&existing, b"v2").unwrap();
        s.append(SessionEventKind::FileSnapshotTaken {
            turn_id: 2,
            snapshots: vec![
                FileSnapshot {
                    path: existing.clone(),
                    existed: true,
                    content: Some(b"v2".to_vec()),
                },
                FileSnapshot {
                    path: created.clone(),
                    existed: false,
                    content: None,
                },
            ],
        })
        .unwrap();
        fs::write(&existing, b"v3").unwrap();
        fs::write(&created, b"new file").unwrap();
        s.append(SessionEventKind::AssistantTurn {
            message: ChatMessage::assistant(Some("done 2".into()), None, vec![]),
            finish_reason: "stop".into(),
            usage: UsageInfo::default(),
            ttft_ms: 1.0,
            decode_ms: 1.0,
            decode_tok_s: 1.0,
            cache_audit: dummy_audit(),
            step_index: 1,
        })
        .unwrap();

        assert_eq!(s.latest_turn_id(), 2);
        let (reverted_to, restored) = s.undo_last_turn().unwrap();
        assert!(reverted_to > u1_seq);
        assert_eq!(restored.len(), 2);
        assert_eq!(fs::read(&existing).unwrap(), b"v1");
        assert!(!created.exists());
        assert_eq!(s.latest_turn_id(), 1);
        assert_eq!(s.fold_step_metrics().len(), 1);

        let msgs = s.derive_messages("SYS");
        assert_eq!(msgs.len(), 3);
        assert_eq!(msgs[1].content.as_deref(), Some("turn 1"));
        assert_eq!(msgs[2].content.as_deref(), Some("done 1"));

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn history_projects_events_to_json_and_roundtrips() {
        let root = temp_dir("history");
        let sessions = root.join("sessions");
        let mut s = SessionStore::create(&sessions, &root, "m", Effort::High, None).unwrap();
        s.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user("inspect the cache"),
            transient_context: false,
        })
        .unwrap();
        s.append(SessionEventKind::AssistantTurn {
            message: ChatMessage::assistant(
                Some("Checking prefix hashing.".into()),
                Some("Need to compare hashes.".into()),
                vec![ToolCall {
                    id: "call_1".into(),
                    name: "read".into(),
                    arguments: r#"{"path":"src/cache.rs"}"#.into(),
                }],
            ),
            finish_reason: "tool_calls".into(),
            usage: UsageInfo {
                prompt_tokens: 100,
                completion_tokens: 25,
                total_tokens: 125,
                cached_tokens: 80,
            },
            ttft_ms: 12.0,
            decode_ms: 60.0,
            decode_tok_s: 416.6,
            cache_audit: dummy_audit(),
            step_index: 0,
        })
        .unwrap();
        s.append(SessionEventKind::ToolCalled {
            call: ToolCall {
                id: "call_1".into(),
                name: "read".into(),
                arguments: r#"{"path":"src/cache.rs"}"#.into(),
            },
        })
        .unwrap();
        s.append(SessionEventKind::ToolCompleted {
            call_id: "call_1".into(),
            name: "read".into(),
            output: "fn fingerprint() -> String { ... }".into(),
            is_error: false,
            duration_ms: 4.5,
            meta: ToolResultMeta {
                tokens: 8,
                ..ToolResultMeta::default()
            },
        })
        .unwrap();
        s.append(SessionEventKind::TodoUpdate {
            todos: vec![TodoItem {
                content: "verify".into(),
                status: TodoStatus::InProgress,
                active_form: None,
                blocked_by: Vec::new(),
            }],
        })
        .unwrap();
        s.append(SessionEventKind::ModeChanged {
            mode: AgentMode::Plan,
            goal: Some("audit".into()),
        })
        .unwrap();
        s.append(SessionEventKind::Notice {
            level: "warn".into(),
            text: "check hashes".into(),
        })
        .unwrap();

        // Read from disk via SessionStore::open (no live agent needed).
        let reopened = SessionStore::open(&sessions, s.id()).unwrap();
        let hist = reopened.history("SYS", "[]");
        let json_text = serde_json::to_string(&hist).unwrap();
        let parsed: SessionHistory = serde_json::from_str(&json_text).unwrap();
        assert_eq!(parsed, hist);
        assert_eq!(parsed.ok, true);
        assert_eq!(parsed.session_id, s.id());
        assert_eq!(parsed.mode, AgentMode::Plan);
        assert_eq!(parsed.goal.as_deref(), Some("audit"));
        assert_eq!(parsed.todos.len(), 1);
        assert_eq!(parsed.step_metrics.len(), 1);
        assert!(parsed.context_breakdown.files > 0);

        let msgs = parsed.messages;
        assert_eq!(msgs.len(), 4); // user, assistant, tool, notice
        assert_eq!(msgs[0]["role"], "user");
        assert_eq!(msgs[0]["text"], "inspect the cache");
        assert_eq!(msgs[1]["role"], "assistant");
        assert_eq!(msgs[1]["reasoning"], "Need to compare hashes.");
        assert_eq!(msgs[1]["usage"]["completion_tokens"], 25);
        assert_eq!(msgs[1]["hit_pct"], 80.0);
        assert_eq!(msgs[1]["tier"], "live");
        assert_eq!(msgs[1]["step_index"], 0);
        assert_eq!(msgs[2]["role"], "tool");
        assert_eq!(msgs[2]["call_id"], "call_1");
        assert_eq!(msgs[2]["name"], "read");
        assert_eq!(msgs[2]["arguments"], r#"{"path":"src/cache.rs"}"#);
        assert_eq!(msgs[2]["meta"]["tokens"], 8);
        assert_eq!(msgs[3]["role"], "notice");
        assert_eq!(msgs[3]["text"], "check hashes");

        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn prune_tool_outputs_stubs_old_results_and_preserves_latest() {
        let root = temp_dir("prune");
        let sessions = root.join("sessions");
        let mut s = SessionStore::create(&sessions, &root, "m", Effort::High, None).unwrap();
        for (id, name, len) in [("c1", "read", 200usize), ("c2", "search", 180), ("c3", "bash", 160)] {
            s.append(SessionEventKind::ToolCalled {
                call: ToolCall {
                    id: id.to_string(),
                    name: name.to_string(),
                    arguments: "{}".into(),
                },
            })
            .unwrap();
            s.append(SessionEventKind::ToolCompleted {
                call_id: id.to_string(),
                name: name.to_string(),
                output: "x".repeat(len),
                is_error: false,
                duration_ms: 1.0,
                meta: ToolResultMeta::default(),
            })
            .unwrap();
        }
        let (n, saved) = s.prune_tool_outputs(1, 50).unwrap();
        assert_eq!(n, 2);
        assert!(saved > 0, "expected positive token savings");
        // Second call has nothing new to prune.
        assert_eq!(s.prune_tool_outputs(1, 50).unwrap(), (0, 0));

        let msgs = s.derive_messages("SYS");
        // system + 3 tool messages
        assert_eq!(msgs.len(), 4);
        let tool = |msgs: &[ChatMessage], id: &str| {
            msgs.iter()
                .find(|m| m.tool_call_id.as_deref() == Some(id))
                .and_then(|m| m.content.clone())
                .unwrap()
        };
        assert!(tool(&msgs, "c1").contains("pruned to save context"));
        assert!(tool(&msgs, "c2").contains("pruned to save context"));
        assert_eq!(tool(&msgs, "c3"), "x".repeat(160));

        let hist = s.history("SYS", "[]");
        let t1 = hist.messages.iter().find(|m| m["call_id"] == "c1").unwrap();
        assert_eq!(t1["pruned"], true);
        assert_eq!(t1["pruned_bytes"], 200);
        assert!(t1["output"].as_str().unwrap().contains("pruned"));
        let t3 = hist.messages.iter().find(|m| m["call_id"] == "c3").unwrap();
        assert!(t3.get("pruned").is_none());
        assert_eq!(t3["output"].as_str().unwrap().len(), 160);
        let _ = fs::remove_dir_all(&root);
    }

    #[test]
    fn undo_last_turn_removes_whole_prompt_with_tool_steps_and_snapshot() {
        let root = temp_dir("undo-real-turn");
        let sessions = root.join("sessions");
        let path = root.join("note.txt");
        fs::write(&path, b"v0").unwrap();
        let mut s = SessionStore::create(&sessions, &root, "m", Effort::High, None).unwrap();
        // Previous completed turn.
        s.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user("old prompt"),
            transient_context: false,
        })
        .unwrap();
        s.append(SessionEventKind::AssistantTurn {
            message: ChatMessage::assistant(Some("old answer".into()), None, vec![]),
            finish_reason: "stop".into(),
            usage: UsageInfo::default(),
            ttft_ms: 1.0,
            decode_ms: 1.0,
            decode_tok_s: 1.0,
            cache_audit: dummy_audit(),
            step_index: 0,
        })
        .unwrap();
        // Current turn: reminder, user prompt, assistant tool call, tool call/result,
        // snapshot appended after tool execution, final assistant answer.
        s.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user("<system-reminder>\nskills updated\n</system-reminder>"),
            transient_context: false,
        })
        .unwrap();
        s.append(SessionEventKind::MessageAdded {
            message: ChatMessage::user("edit the file"),
            transient_context: false,
        })
        .unwrap();
        s.append(SessionEventKind::AssistantTurn {
            message: ChatMessage::assistant(
                None,
                None,
                vec![ToolCall {
                    id: "c_edit".into(),
                    name: "edit".into(),
                    arguments: "{}".into(),
                }],
            ),
            finish_reason: "tool_calls".into(),
            usage: UsageInfo::default(),
            ttft_ms: 1.0,
            decode_ms: 1.0,
            decode_tok_s: 1.0,
            cache_audit: dummy_audit(),
            step_index: 1,
        })
        .unwrap();
        s.append(SessionEventKind::ToolCalled {
            call: ToolCall {
                id: "c_edit".into(),
                name: "edit".into(),
                arguments: "{}".into(),
            },
        })
        .unwrap();
        fs::write(&path, b"v1").unwrap();
        s.append(SessionEventKind::ToolCompleted {
            call_id: "c_edit".into(),
            name: "edit".into(),
            output: "edited".into(),
            is_error: false,
            duration_ms: 1.0,
            meta: ToolResultMeta::default(),
        })
        .unwrap();
        s.append(SessionEventKind::FileSnapshotTaken {
            turn_id: 2,
            snapshots: vec![FileSnapshot {
                path: path.clone(),
                existed: true,
                content: Some(b"v0".to_vec()),
            }],
        })
        .unwrap();
        s.append(SessionEventKind::AssistantTurn {
            message: ChatMessage::assistant(Some("done".into()), None, vec![]),
            finish_reason: "stop".into(),
            usage: UsageInfo::default(),
            ttft_ms: 1.0,
            decode_ms: 1.0,
            decode_tok_s: 1.0,
            cache_audit: dummy_audit(),
            step_index: 2,
        })
        .unwrap();

        let (_, restored) = s.undo_last_turn().unwrap();
        assert_eq!(restored.len(), 1);
        assert_eq!(fs::read(&path).unwrap(), b"v0");
        let msgs = s.derive_messages("SYS");
        // system + old prompt + old answer only; reminders/tool steps/final answer gone.
        assert_eq!(msgs.len(), 3, "unexpected messages: {msgs:?}");
        assert_eq!(msgs[1].content.as_deref(), Some("old prompt"));
        assert_eq!(msgs[2].content.as_deref(), Some("old answer"));
        assert!(s.latest_skills_digest().is_none());
        let hist = s.history("SYS", "[]");
        assert_eq!(hist.messages.len(), 2);
        let _ = fs::remove_dir_all(&root);
    }
}

//! Cache-safe context compaction that replays the exact current prefix so the
//! summary call hits `apsis-core`'s `live` KV cache before shadowing history.

use crate::cache_guard::{estimate_message_tokens, estimate_tokens, CacheGuard};
use crate::config::Config;
use crate::engine_client::{ChatRequest, EngineClient, EngineError, StreamCallbacks};
use crate::session::{filter_active_events, SessionStore};
use crate::spill::{ceil_char_boundary, floor_char_boundary};
use crate::types::{ChatMessage, Effort, Role, SessionEvent, SessionEventKind};
use anyhow::{bail, Result};
use std::collections::HashSet;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

const EXCERPT_FIELD_MAX_CHARS: usize = 1_200;
const MAX_OVERFLOW_RETRIES: usize = 3;

/// Transient trailing user prompt used to summarize the conversation while hitting
/// the engine's `live` KV cache.
pub const COMPACTION_INSTRUCTION: &str = "\
Write a concise, factual engineering handoff summary of this session so work can continue seamlessly from a fresh context checkpoint.
Cover:
1. Objective and scope
2. Completed progress and verified results
3. Key technical decisions and constraints
4. Modified or created file paths
5. Unresolved issues, failing tests, or open questions
6. Exact next steps

Be concrete and dense. Preserve exact file paths, symbol names, commands, and errors. Do not invent details.";

/// Metrics and output produced by a completed compaction.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompactionReport {
    pub shadowed_up_to_seq: u64,
    pub tokens_before: usize,
    pub tokens_after: usize,
    pub cache_reused_tokens: usize,
    pub cache_prompt_tokens: usize,
    pub summary: String,
    pub recent_excerpt: String,
}

/// Returns true when the estimated prompt token count reaches the configured trigger.
pub fn should_auto_compact(estimated_prompt_tokens: usize, config: &Config) -> bool {
    estimated_prompt_tokens >= config.compact_trigger_tokens()
}

/// Find the last completed assistant or tool-result sequence number where no `tool_call`
/// is missing its `tool_result` (never splits a call/result pair).
pub fn select_shadow_boundary(events: &[SessionEvent]) -> Option<u64> {
    let active = filter_active_events(events);
    let last_shadowed = active
        .iter()
        .rev()
        .find_map(|ev| match &ev.kind {
            SessionEventKind::CompactionSummary {
                shadowed_up_to_seq, ..
            } => Some(*shadowed_up_to_seq),
            _ => None,
        })
        .unwrap_or(0);

    let mut pending_calls: HashSet<String> = HashSet::new();
    let mut best: Option<u64> = None;

    for ev in active {
        if ev.seq <= last_shadowed {
            continue;
        }
        match &ev.kind {
            SessionEventKind::AssistantTurn { message, .. } => {
                if message.tool_calls.is_empty() {
                    if pending_calls.is_empty() {
                        best = Some(ev.seq);
                    }
                } else {
                    for tc in &message.tool_calls {
                        pending_calls.insert(tc.id.clone());
                    }
                }
            }
            SessionEventKind::ToolCompleted { call_id, .. } => {
                pending_calls.remove(call_id);
                if pending_calls.is_empty() {
                    best = Some(ev.seq);
                }
            }
            _ => {}
        }
    }

    best
}

/// Build a bounded excerpt of the most recent whole user messages and whole assistant+tool
/// steps up to `up_to_seq`, middle-cutting long args/results (> 1,200 chars), omitting
/// reasoning, and skipping failed tool calls unless needed.
pub fn build_recent_excerpt(events: &[SessionEvent], up_to_seq: u64, max_tokens: usize) -> String {
    if max_tokens == 0 {
        return String::new();
    }

    let active = filter_active_events(events);
    let last_shadowed = active
        .iter()
        .rev()
        .find_map(|ev| match &ev.kind {
            SessionEventKind::CompactionSummary {
                shadowed_up_to_seq, ..
            } => Some(*shadowed_up_to_seq),
            _ => None,
        })
        .unwrap_or(0);

    // Group active events into whole user messages and whole assistant+tool steps.
    enum Unit {
        User(String),
        Step {
            text: Option<String>,
            tools: Vec<ToolEntry>,
        },
    }
    struct ToolEntry {
        call_id: String,
        name: String,
        args: Option<String>,
        output: String,
        is_error: bool,
    }

    let mut units: Vec<Unit> = Vec::new();
    for ev in active {
        if ev.seq <= last_shadowed || ev.seq > up_to_seq {
            continue;
        }
        match &ev.kind {
            SessionEventKind::MessageAdded {
                message,
                transient_context: false,
            } if message.role == Role::User => {
                if let Some(content) = message.content.as_deref() {
                    let trimmed = content.trim();
                    if !trimmed.is_empty() {
                        units.push(Unit::User(middle_cut_chars(trimmed, EXCERPT_FIELD_MAX_CHARS)));
                    }
                }
            }
            SessionEventKind::AssistantTurn { message, .. } => {
                let text = message
                    .content
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(|s| middle_cut_chars(s, EXCERPT_FIELD_MAX_CHARS));
                let tools = message
                    .tool_calls
                    .iter()
                    .map(|tc| ToolEntry {
                        call_id: tc.id.clone(),
                        name: tc.name.clone(),
                        args: Some(middle_cut_chars(&tc.arguments, EXCERPT_FIELD_MAX_CHARS)),
                        output: String::new(),
                        is_error: false,
                    })
                    .collect();
                units.push(Unit::Step { text, tools });
            }
            SessionEventKind::ToolCompleted {
                call_id,
                name,
                output,
                is_error,
                ..
            } => {
                let cut_out = middle_cut_chars(output, EXCERPT_FIELD_MAX_CHARS);
                if let Some(Unit::Step { tools, .. }) = units.last_mut() {
                    let pos = tools
                        .iter()
                        .position(|t| t.output.is_empty() && t.call_id == *call_id)
                        .or_else(|| {
                            tools
                                .iter()
                                .position(|t| t.output.is_empty() && t.name == *name)
                        });
                    if let Some(idx) = pos {
                        tools[idx].output = cut_out;
                        tools[idx].is_error = *is_error;
                        continue;
                    }
                    tools.push(ToolEntry {
                        call_id: call_id.clone(),
                        name: name.clone(),
                        args: None,
                        output: cut_out,
                        is_error: *is_error,
                    });
                }
            }
            _ => {}
        }
    }

    let mut rendered: Vec<String> = Vec::with_capacity(units.len());
    for unit in units {
        match unit {
            Unit::User(text) => rendered.push(format!("user: {text}")),
            Unit::Step { text, tools } => {
                let mut lines = Vec::new();
                if let Some(t) = text {
                    lines.push(format!("assistant: {t}"));
                }
                let has_ok_tool = tools.iter().any(|t| !t.is_error);
                for t in tools {
                    if t.is_error && (has_ok_tool || !lines.is_empty()) {
                        continue;
                    }
                    let mut entry = format!("tool[{}]", t.name);
                    if let Some(args) = t.args {
                        entry.push('(');
                        entry.push_str(&args);
                        entry.push(')');
                    }
                    if !t.output.is_empty() {
                        if t.is_error {
                            entry.push_str(" ERROR: ");
                        } else {
                            entry.push_str(": ");
                        }
                        entry.push_str(&t.output);
                    }
                    lines.push(entry);
                }
                if !lines.is_empty() {
                    rendered.push(lines.join("\n"));
                }
            }
        }
    }

    let mut kept: Vec<String> = Vec::new();
    let mut used_tokens = 0usize;
    for chunk in rendered.into_iter().rev() {
        let cost = estimate_tokens(&chunk) + if kept.is_empty() { 0 } else { 2 };
        if used_tokens + cost > max_tokens {
            break;
        }
        used_tokens += cost;
        kept.push(chunk);
    }
    kept.reverse();
    kept.join("\n\n")
}

/// Compact `store` by replaying the exact current `system_prompt`, `tools_json`, `effort`,
/// and derived messages plus one trailing transient `COMPACTION_INSTRUCTION` user message
/// (hitting `live` KV cache 100% on the first attempt). On `ContextOverflow`, retries up to
/// 3 times with trimmed oldest middle messages and shortened tool outputs in the request only.
fn compaction_instruction(extra_instructions: Option<&str>) -> String {
    match extra_instructions.map(str::trim).filter(|s| !s.is_empty()) {
        Some(extra) => format!(
            "{COMPACTION_INSTRUCTION}\n\nAdditional instructions from the user for this compaction:\n{extra}"
        ),
        None => COMPACTION_INSTRUCTION.to_string(),
    }
}

#[allow(clippy::too_many_arguments)]
pub fn compact_session(
    store: &mut SessionStore,
    client: &EngineClient,
    config: &Config,
    cache_guard: &mut CacheGuard,
    system_prompt: &str,
    tools_json: &str,
    effort: Effort,
    temperature: f32,
    cancel: &Arc<AtomicBool>,
    force: bool,
) -> Result<Option<CompactionReport>> {
    compact_session_instructed(
        store,
        client,
        config,
        cache_guard,
        system_prompt,
        tools_json,
        effort,
        temperature,
        cancel,
        force,
        None,
    )
}

/// Like [`compact_session`], but appends optional user instructions (e.g. `/compact keep
/// the failing test names and the chosen fix`) to the summarization request.
#[allow(clippy::too_many_arguments)]
pub fn compact_session_instructed(
    store: &mut SessionStore,
    client: &EngineClient,
    config: &Config,
    cache_guard: &mut CacheGuard,
    system_prompt: &str,
    tools_json: &str,
    effort: Effort,
    temperature: f32,
    cancel: &Arc<AtomicBool>,
    force: bool,
    extra_instructions: Option<&str>,
) -> Result<Option<CompactionReport>> {
    let instruction = compaction_instruction(extra_instructions);
    let derived = store.derive_messages(system_prompt);
    let base_prefix_tokens = estimate_tokens(system_prompt) + estimate_tokens(tools_json);
    let tokens_before = base_prefix_tokens
        + derived.iter().map(estimate_message_tokens).sum::<usize>();

    if !force && !should_auto_compact(tokens_before, config) {
        return Ok(None);
    }

    let Some(shadowed_up_to_seq) = select_shadow_boundary(store.events()) else {
        return Ok(None);
    };

    let mut attempt_messages = derived.clone();
    attempt_messages.push(ChatMessage::user(instruction.as_str()));

    let mut last_err: Option<EngineError> = None;
    let mut response = None;

    for attempt in 0..=MAX_OVERFLOW_RETRIES {
        if attempt > 0 {
            attempt_messages = build_trimmed_summary_messages(&derived, attempt);
            attempt_messages.push(ChatMessage::user(instruction.as_str()));
        }

        let req = ChatRequest {
            model: config.model.clone(),
            messages: attempt_messages.clone(),
            tools_json: tools_json.to_string(),
            reasoning_effort: effort,
            temperature,
            max_tokens: config.max_tokens.or(Some(4_096)),
            stream: true,
        };
        let mut callbacks = StreamCallbacks {
            on_reasoning: &mut |_| {},
            on_content: &mut |_| {},
            on_tool_call: &mut |_, _| {},
            on_tool_progress: &mut |_, _, _, _, _| {},
            on_prefill_progress: &mut |_| {},
        };

        match client.chat_stream(&req, cancel, &mut callbacks) {
            Ok(resp) => {
                response = Some(resp);
                break;
            }
            Err(EngineError::ContextOverflow(msg)) if attempt < MAX_OVERFLOW_RETRIES => {
                last_err = Some(EngineError::ContextOverflow(msg));
            }
            Err(err) => return Err(err.into()),
        }
    }

    let Some(resp) = response else {
        let err = last_err.unwrap_or_else(|| EngineError::ContextOverflow("overflow".into()));
        return Err(err.into());
    };

    let summary = resp
        .message
        .content
        .as_deref()
        .unwrap_or("")
        .trim()
        .to_string();
    if summary.is_empty() {
        bail!("compaction produced an empty summary");
    }

    let recent_excerpt =
        build_recent_excerpt(store.events(), shadowed_up_to_seq, config.compact_quote_tokens);

    let mut checkpoint = format!("<compacted-summary>\n{summary}\n</compacted-summary>");
    if !recent_excerpt.trim().is_empty() {
        checkpoint.push_str("\n<recent-messages>\n");
        checkpoint.push_str(&recent_excerpt);
        checkpoint.push_str("\n</recent-messages>");
    }

    // Estimate tokens after compaction (system + tools + checkpoint + unshadowed tail).
    let tail_tokens: usize = store
        .active_events_excluding_undone()
        .into_iter()
        .filter(|e| e.seq > shadowed_up_to_seq)
        .map(|e| match &e.kind {
            SessionEventKind::MessageAdded { message, .. }
            | SessionEventKind::AssistantTurn { message, .. } => estimate_message_tokens(message),
            SessionEventKind::ToolCompleted {
                call_id,
                name,
                output,
                ..
            } => estimate_message_tokens(&ChatMessage::tool(call_id, name, output)),
            _ => 0,
        })
        .sum();
    let tokens_after =
        base_prefix_tokens + estimate_message_tokens(&ChatMessage::user(checkpoint)) + tail_tokens;

    let cache_reused_tokens = resp.usage.cached_tokens;
    let cache_prompt_tokens = resp.usage.prompt_tokens;

    store.append(SessionEventKind::CompactionSummary {
        summary: summary.clone(),
        recent_excerpt: recent_excerpt.clone(),
        shadowed_up_to_seq,
        tokens_before,
        tokens_after,
        cache_reused_tokens,
        cache_prompt_tokens,
    })?;

    cache_guard.reset_to_base();

    Ok(Some(CompactionReport {
        shadowed_up_to_seq,
        tokens_before,
        tokens_after,
        cache_reused_tokens,
        cache_prompt_tokens,
        summary,
        recent_excerpt,
    }))
}

fn build_trimmed_summary_messages(derived: &[ChatMessage], attempt: usize) -> Vec<ChatMessage> {
    // Always preserve index 0 (system) and an existing compaction checkpoint at index 1.
    let mut keep_head = usize::from(!derived.is_empty());
    if derived.len() > 1
        && derived[1]
            .content
            .as_deref()
            .map(|c| c.starts_with("<compacted-summary>"))
            .unwrap_or(false)
    {
        keep_head = 2;
    }

    let tail = &derived[keep_head..];
    let drop_fraction = match attempt {
        1 => 0.25,
        2 => 0.50,
        _ => 0.75,
    };
    let mut drop_count = ((tail.len() as f64) * drop_fraction).ceil() as usize;
    if drop_count >= tail.len() {
        drop_count = tail.len().saturating_sub(1);
    }

    // Advance past any orphaned Tool result messages so we never start with a dangling result.
    while drop_count < tail.len() && tail[drop_count].role == Role::Tool {
        drop_count += 1;
    }
    if drop_count >= tail.len() && !tail.is_empty() {
        drop_count = tail.len() - 1;
        while drop_count > 0 && tail[drop_count].role == Role::Tool {
            drop_count -= 1;
        }
    }

    let tool_cut_chars = match attempt {
        1 => 2_000,
        2 => 1_000,
        _ => 500,
    };

    let mut out = Vec::with_capacity(keep_head + 1 + tail.len().saturating_sub(drop_count));
    out.extend(derived[..keep_head].iter().cloned());
    if drop_count > 0 {
        out.push(ChatMessage::user("[... earlier messages omitted ...]"));
    }
    for msg in &tail[drop_count..] {
        if msg.role == Role::Tool {
            let cut = msg
                .content
                .as_deref()
                .map(|c| middle_cut_chars(c, tool_cut_chars));
            out.push(ChatMessage {
                content: cut,
                ..msg.clone()
            });
        } else {
            out.push(msg.clone());
        }
    }
    out
}

fn middle_cut_chars(text: &str, max_chars: usize) -> String {
    let char_count = text.chars().count();
    if char_count <= max_chars {
        return text.to_string();
    }
    let head_chars = max_chars / 2;
    let tail_chars = max_chars - head_chars;

    let head_byte = text
        .char_indices()
        .nth(head_chars)
        .map(|(i, _)| i)
        .unwrap_or(text.len());
    let head_end = floor_char_boundary(text, head_byte);

    let tail_byte = text
        .char_indices()
        .nth(char_count.saturating_sub(tail_chars))
        .map(|(i, _)| i)
        .unwrap_or(0);
    let mut tail_start = ceil_char_boundary(text, tail_byte);
    if tail_start < head_end {
        tail_start = head_end;
    }

    let omitted = text[head_end..tail_start].chars().count();
    format!(
        "{}\n[... {omitted} chars omitted ...]\n{}",
        &text[..head_end],
        &text[tail_start..]
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::{canonical_tools_json, STATIC_SYSTEM_PROMPT};
    use crate::types::{CacheAudit, CacheTier, ToolCall, ToolResultMeta, UsageInfo};
    use std::fs;
    use std::io::{Read, Write};
    use std::net::TcpListener;
    use std::path::PathBuf;
    use std::sync::Mutex;
    use uuid::Uuid;

    fn temp_dir(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "apsis-shell-core-compact-{label}-{}-{}",
            std::process::id(),
            Uuid::new_v4()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn dummy_audit() -> CacheAudit {
        CacheAudit {
            tier: CacheTier::Live,
            base_fingerprint: "fp".into(),
            prompt_tokens: 100,
            reused_tokens: 90,
            new_prefill_tokens: 10,
            hit_pct: 90.0,
            unexpected_miss_reason: None,
        }
    }

    #[test]
    fn shadow_boundary_never_splits_tool_call_and_result() {
        let events = vec![
            SessionEvent {
                seq: 1,
                timestamp_ms: 1,
                kind: SessionEventKind::MessageAdded {
                    message: ChatMessage::user("start"),
                    transient_context: false,
                },
            },
            SessionEvent {
                seq: 2,
                timestamp_ms: 2,
                kind: SessionEventKind::AssistantTurn {
                    message: ChatMessage::assistant(
                        None,
                        None,
                        vec![ToolCall {
                            id: "c1".into(),
                            name: "read".into(),
                            arguments: "{}".into(),
                        }],
                    ),
                    finish_reason: "tool_calls".into(),
                    usage: UsageInfo::default(),
                    ttft_ms: 1.0,
                    decode_ms: 1.0,
                    decode_tok_s: 1.0,
                    cache_audit: dummy_audit(),
                    step_index: 0,
                },
            },
            SessionEvent {
                seq: 3,
                timestamp_ms: 3,
                kind: SessionEventKind::ToolCompleted {
                    call_id: "c1".into(),
                    name: "read".into(),
                    output: "ok".into(),
                    is_error: false,
                    duration_ms: 1.0,
                    meta: ToolResultMeta::default(),
                },
            },
            SessionEvent {
                seq: 4,
                timestamp_ms: 4,
                kind: SessionEventKind::AssistantTurn {
                    message: ChatMessage::assistant(
                        None,
                        None,
                        vec![ToolCall {
                            id: "c2".into(),
                            name: "bash".into(),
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
                },
            },
        ];

        assert_eq!(select_shadow_boundary(&events), Some(3));
    }

    #[test]
    fn recent_excerpt_cuts_long_fields_omits_reasoning_and_skips_errors_when_possible() {
        let long_out = "x".repeat(2_000);
        let events = vec![
            SessionEvent {
                seq: 1,
                timestamp_ms: 1,
                kind: SessionEventKind::MessageAdded {
                    message: ChatMessage::user("inspect repo"),
                    transient_context: false,
                },
            },
            SessionEvent {
                seq: 2,
                timestamp_ms: 2,
                kind: SessionEventKind::AssistantTurn {
                    message: ChatMessage::assistant(
                        Some("checked files".into()),
                        Some("SECRET_REASONING".into()),
                        vec![
                            ToolCall {
                                id: "c1".into(),
                                name: "bash".into(),
                                arguments: "{\"command\":\"bad\"}".into(),
                            },
                            ToolCall {
                                id: "c2".into(),
                                name: "read".into(),
                                arguments: "{\"path\":\"a.rs\"}".into(),
                            },
                        ],
                    ),
                    finish_reason: "tool_calls".into(),
                    usage: UsageInfo::default(),
                    ttft_ms: 1.0,
                    decode_ms: 1.0,
                    decode_tok_s: 1.0,
                    cache_audit: dummy_audit(),
                    step_index: 0,
                },
            },
            SessionEvent {
                seq: 3,
                timestamp_ms: 3,
                kind: SessionEventKind::ToolCompleted {
                    call_id: "c1".into(),
                    name: "bash".into(),
                    output: "FAILED_TOOL".into(),
                    is_error: true,
                    duration_ms: 1.0,
                    meta: ToolResultMeta::default(),
                },
            },
            SessionEvent {
                seq: 4,
                timestamp_ms: 4,
                kind: SessionEventKind::ToolCompleted {
                    call_id: "c2".into(),
                    name: "read".into(),
                    output: long_out,
                    is_error: false,
                    duration_ms: 1.0,
                    meta: ToolResultMeta::default(),
                },
            },
        ];

        let excerpt = build_recent_excerpt(&events, 4, 2_000);
        assert!(excerpt.contains("user: inspect repo"));
        assert!(excerpt.contains("assistant: checked files"));
        assert!(!excerpt.contains("SECRET_REASONING"));
        assert!(!excerpt.contains("FAILED_TOOL"));
        assert!(excerpt.contains("chars omitted"));
    }

    #[test]
    fn compact_session_replays_exact_prefix_and_resets_cache_guard_to_base() {
        let root = temp_dir("cache-safe");
        let sessions = root.join("sessions");
        let mut store = SessionStore::create(&sessions, &root, "qwen4-35b-a3b", Effort::High, None).unwrap();
        let tools_json = canonical_tools_json();
        let raw_args = r#"{ "path" : "lib.rs" }"#;

        store
            .append(SessionEventKind::MessageAdded {
                message: ChatMessage::user("Read lib.rs"),
                transient_context: false,
            })
            .unwrap();
        store
            .append(SessionEventKind::AssistantTurn {
                message: ChatMessage::assistant(
                    None,
                    Some("Reasoning must stay verbatim.".into()),
                    vec![ToolCall {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: raw_args.into(),
                    }],
                ),
                finish_reason: "tool_calls".into(),
                usage: UsageInfo {
                    prompt_tokens: 1500,
                    completion_tokens: 20,
                    total_tokens: 1520,
                    cached_tokens: 1400,
                },
                ttft_ms: 10.0,
                decode_ms: 100.0,
                decode_tok_s: 200.0,
                cache_audit: dummy_audit(),
                step_index: 0,
            })
            .unwrap();
        store
            .append(SessionEventKind::ToolCompleted {
                call_id: "c1".into(),
                name: "read".into(),
                output: "pub fn ok() {}".into(),
                is_error: false,
                duration_ms: 5.0,
                meta: ToolResultMeta::default(),
            })
            .unwrap();

        let expected_prefix_msgs = store.derive_messages(STATIC_SYSTEM_PROMPT);
        let mut guard = CacheGuard::new(Effort::High, STATIC_SYSTEM_PROMPT, &tools_json);
        guard.record_and_audit(
            Effort::High,
            STATIC_SYSTEM_PROMPT,
            &tools_json,
            &expected_prefix_msgs,
            &UsageInfo {
                prompt_tokens: 1600,
                completion_tokens: 20,
                total_tokens: 1620,
                cached_tokens: 0,
            },
        );

        let captured_body = Arc::new(Mutex::new(String::new()));
        let captured_srv = Arc::clone(&captured_body);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let srv = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let head_end = loop {
                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    break p;
                }
                let n = stream.read(&mut tmp).unwrap();
                buf.extend_from_slice(&tmp[..n]);
            };
            let head = String::from_utf8_lossy(&buf[..head_end]).into_owned();
            let len: usize = head
                .split("\r\n")
                .find_map(|l| {
                    let (k, v) = l.split_once(':')?;
                    k.eq_ignore_ascii_case("content-length")
                        .then(|| v.trim().parse().ok())
                        .flatten()
                })
                .unwrap();
            let mut body = buf.split_off(head_end + 4);
            while body.len() < len {
                let n = stream.read(&mut tmp).unwrap();
                body.extend_from_slice(&tmp[..n]);
            }
            body.truncate(len);
            *captured_srv.lock().unwrap() = String::from_utf8(body).unwrap();

            let sse = "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Summary: read lib.rs\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1650,\"completion_tokens\":8,\"total_tokens\":1658,\"prompt_tokens_details\":{\"cached_tokens\":1600}}}\n\ndata: [DONE]\n\n";
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{sse}",
                sse.len()
            );
            stream.write_all(resp.as_bytes()).unwrap();
        });

        let client = EngineClient::new(format!("http://127.0.0.1:{port}"));
        let cfg = Config::default();
        let cancel = Arc::new(AtomicBool::new(false));

        let report = compact_session(
            &mut store,
            &client,
            &cfg,
            &mut guard,
            STATIC_SYSTEM_PROMPT,
            &tools_json,
            Effort::High,
            0.0,
            &cancel,
            true,
        )
        .unwrap()
        .expect("forced compaction should succeed");
        srv.join().unwrap();

        let body = captured_body.lock().unwrap().clone();
        assert!(body.contains(&format!("\"tools\":{tools_json}")));
        assert!(body.contains("Reasoning must stay verbatim."));
        assert!(body.contains(&serde_json::to_string(raw_args).unwrap()));
        let val: serde_json::Value = serde_json::from_str(&body).unwrap();
        let msgs = val["messages"].as_array().unwrap();
        assert_eq!(msgs.len(), expected_prefix_msgs.len() + 1);
        assert_eq!(msgs.last().unwrap()["content"], COMPACTION_INSTRUCTION);

        assert_eq!(report.summary, "Summary: read lib.rs");
        assert_eq!(report.cache_reused_tokens, 1600);
        assert_eq!(report.cache_prompt_tokens, 1650);

        let (next_tier, _) = guard.predict_tier(
            Effort::High,
            STATIC_SYSTEM_PROMPT,
            &tools_json,
            &store.derive_messages(STATIC_SYSTEM_PROMPT),
        );
        assert_eq!(next_tier, CacheTier::Base);

        let _ = fs::remove_dir_all(&root);
    }
    #[test]
    fn compaction_instruction_appends_trimmed_user_focus() {
        assert_eq!(compaction_instruction(None), COMPACTION_INSTRUCTION);
        assert_eq!(compaction_instruction(Some("   ")), COMPACTION_INSTRUCTION);
        let with = compaction_instruction(Some("  keep failing test names  "));
        assert!(with.starts_with(COMPACTION_INSTRUCTION));
        assert!(with.contains("Additional instructions from the user for this compaction:\nkeep failing test names"));
    }

}

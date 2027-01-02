//! KV-cache prefix guard, token estimation, and reuse auditing.

use crate::types::{CacheAudit, CacheTier, ChatMessage, ContextBreakdown, Effort, Role, UsageInfo};
use sha2::{Digest, Sha256};

/// Compute lowercase hex SHA-256 digest of `input`.
pub fn sha256_hex(input: &str) -> String {
    let digest = Sha256::digest(input.as_bytes());
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

/// Rough token estimate tuned for code/JSON/mixed ASCII + non-ASCII (e.g. Cyrillic/CJK):
/// ASCII bytes / 3.8 + non-ASCII UTF-8 bytes / 2.5, rounded up.
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }
    let ascii_bytes = text.bytes().filter(|b| b.is_ascii()).count();
    let non_ascii_bytes = text.len() - ascii_bytes;
    ((ascii_bytes as f64 / 3.8) + (non_ascii_bytes as f64 / 2.5)).ceil() as usize
}

/// Rough token estimate for a single `ChatMessage` including framing overhead.
pub fn estimate_message_tokens(msg: &ChatMessage) -> usize {
    let mut total = 4; // role/delimiter framing overhead
    if let Some(c) = &msg.content {
        total += estimate_tokens(c);
    }
    if let Some(r) = &msg.reasoning_content {
        total += estimate_tokens(r);
    }
    for tc in &msg.tool_calls {
        total += 6 + estimate_tokens(&tc.name) + estimate_tokens(&tc.arguments);
    }
    if let Some(id) = &msg.tool_call_id {
        total += estimate_tokens(id);
    }
    if let Some(name) = &msg.name {
        total += estimate_tokens(name);
    }
    total
}

/// Classify a tool name into one of the GUI's seven context categories.
fn tool_output_category(name: &str) -> &'static str {
    match name {
        "read" | "read_file" | "write" | "write_file" | "edit" | "edit_file" | "patch"
        | "apply_patch" | "search" | "glob" | "grep" | "find" | "list_files" => "files",
        "bash" | "shell" | "job" | "exec" | "command" | "run" => "shell",
        "agent" | "subagent" | "spawn" | "fork" | "delegate" => "subagents",
        _ => "tools",
    }
}

/// Estimate the seven-category token breakdown for an **active** message slice
/// (use `SessionStore::derive_messages` so compaction/undo are honored).
///
/// - `system`: `estimate_tokens(system_prompt)` (the immutable static prefix)
/// - `tools`: `estimate_tokens(tools_json)` + assistant tool-call name/argument estimates
///   + outputs of any other tool
/// - `messages`: user/assistant content strings (excluding reasoning)
/// - `reasoning`: assistant `reasoning_content`
/// - `files` / `shell` / `subagents`: tool-message outputs classified by tool name
pub fn context_breakdown_from_messages(
    messages: &[ChatMessage],
    system_prompt: &str,
    tools_json: &str,
) -> ContextBreakdown {
    let mut out = ContextBreakdown {
        system: estimate_tokens(system_prompt),
        tools: estimate_tokens(tools_json),
        ..ContextBreakdown::default()
    };

    for msg in messages {
        match msg.role {
            // The static system prefix is already accounted for above.
            Role::System => {}
            Role::User => {
                if let Some(c) = msg.content.as_deref() {
                    out.messages += estimate_tokens(c);
                }
            }
            Role::Assistant => {
                if let Some(c) = msg.content.as_deref() {
                    out.messages += estimate_tokens(c);
                }
                if let Some(r) = msg.reasoning_content.as_deref() {
                    out.reasoning += estimate_tokens(r);
                }
                for tc in &msg.tool_calls {
                    out.tools += 6 + estimate_tokens(&tc.name) + estimate_tokens(&tc.arguments);
                }
            }
            Role::Tool => {
                let tokens = estimate_tokens(msg.content.as_deref().unwrap_or(""));
                let name = msg.name.as_deref().unwrap_or("").to_ascii_lowercase();
                match tool_output_category(&name) {
                    "files" => out.files += tokens,
                    "shell" => out.shell += tokens,
                    "subagents" => out.subagents += tokens,
                    _ => out.tools += tokens,
                }
            }
        }
    }

    out
}

fn fingerprint_base(effort: Effort, system_prompt: &str, tools_json: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(effort.as_str().as_bytes());
    hasher.update([0]);
    hasher.update(system_prompt.as_bytes());
    hasher.update([0]);
    hasher.update(tools_json.as_bytes());
    let digest = hasher.finalize();
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

fn fingerprint_message(msg: &ChatMessage) -> String {
    let api_json = serde_json::to_string(&msg.to_api_json()).unwrap_or_default();
    sha256_hex(&api_json)
}

/// Tracks the immutable prefix (`effort + system_prompt + tools_json`) and previously
/// sent message hashes to predict expected KV-cache tier and flag unexpected misses.
#[derive(Debug, Clone)]
pub struct CacheGuard {
    effort: Effort,
    base_fingerprint: String,
    has_warm_base: bool,
    last_message_hashes: Vec<String>,
    last_prompt_tokens: usize,
}

impl CacheGuard {
    pub fn new(effort: Effort, system_prompt: &str, tools_json: &str) -> Self {
        Self {
            effort,
            base_fingerprint: fingerprint_base(effort, system_prompt, tools_json),
            has_warm_base: false,
            last_message_hashes: Vec::new(),
            last_prompt_tokens: 0,
        }
    }

    pub fn base_fingerprint(&self) -> &str {
        &self.base_fingerprint
    }

    /// Predict expected KV-cache tier for the next request and report why if it would go cold/base.
    pub fn predict_tier(
        &self,
        effort: Effort,
        system_prompt: &str,
        tools_json: &str,
        messages: &[ChatMessage],
    ) -> (CacheTier, Option<String>) {
        let current_fp = fingerprint_base(effort, system_prompt, tools_json);
        if current_fp != self.base_fingerprint {
            let reason = if effort != self.effort {
                format!("effort changed ({} -> {})", self.effort, effort)
            } else {
                "system prompt or tools schema changed".to_string()
            };
            return (CacheTier::Cold, Some(reason));
        }

        if !self.has_warm_base {
            return (CacheTier::Cold, None);
        }

        if self.last_message_hashes.is_empty() {
            return (CacheTier::Base, None);
        }

        if messages.len() >= self.last_message_hashes.len() {
            let prefix_matches = self
                .last_message_hashes
                .iter()
                .zip(messages.iter())
                .all(|(prev, msg)| prev == &fingerprint_message(msg));
            if prefix_matches {
                return (CacheTier::Live, None);
            }
        }

        let common = self
            .last_message_hashes
            .iter()
            .zip(messages.iter())
            .take_while(|(prev, msg)| *prev == &fingerprint_message(msg))
            .count();

        if common > 0 {
            (
                CacheTier::Snap,
                Some(format!(
                    "history diverged at message index {common} (prev len {})",
                    self.last_message_hashes.len()
                )),
            )
        } else {
            (
                CacheTier::Base,
                Some("message history replaced; reusing base prefix only".to_string()),
            )
        }
    }

    /// Record a completed request and return a KV-cache audit comparing prediction vs engine usage.
    pub fn record_and_audit(
        &mut self,
        effort: Effort,
        system_prompt: &str,
        tools_json: &str,
        sent_messages: &[ChatMessage],
        usage: &UsageInfo,
    ) -> CacheAudit {
        let (predicted_tier, predict_reason) =
            self.predict_tier(effort, system_prompt, tools_json, sent_messages);
        let new_fp = fingerprint_base(effort, system_prompt, tools_json);

        let reused_tokens = usage.cached_tokens.min(usage.prompt_tokens);
        let new_prefill_tokens = usage.prompt_tokens.saturating_sub(reused_tokens);
        let hit_pct = if usage.prompt_tokens > 0 {
            (reused_tokens as f32 / usage.prompt_tokens as f32 * 100.0).clamp(0.0, 100.0)
        } else {
            0.0
        };

        let unexpected_miss_reason = match (predicted_tier, reused_tokens, usage.prompt_tokens) {
            (CacheTier::Live, r, p) if p > 0 && self.last_prompt_tokens > 0 => {
                // Allow tiny boundary slack (e.g. 16 tokens for assistant/tool seam)
                let min_expected = self.last_prompt_tokens.saturating_sub(64);
                if r < min_expected {
                    Some(format!(
                        "expected live reuse >= {min_expected} tokens, got {r}/{p}"
                    ))
                } else {
                    None
                }
            }
            (CacheTier::Base | CacheTier::Snap, 0, p) if p > 0 => Some(
                predict_reason.unwrap_or_else(|| "expected prefix reuse, got 0 cached tokens".into()),
            ),
            _ => predict_reason,
        };

        self.effort = effort;
        self.base_fingerprint = new_fp;
        self.has_warm_base = usage.prompt_tokens > 0;
        self.last_message_hashes = sent_messages.iter().map(fingerprint_message).collect();
        self.last_prompt_tokens = usage.prompt_tokens;

        CacheAudit {
            tier: predicted_tier,
            base_fingerprint: self.base_fingerprint.clone(),
            prompt_tokens: usage.prompt_tokens,
            reused_tokens,
            new_prefill_tokens,
            hit_pct,
            unexpected_miss_reason,
        }
    }

    /// Call after cache-safe compaction so the next turn predicts `Base` reuse
    /// rather than flagging a false live-history divergence.
    pub fn reset_to_base(&mut self) {
        self.last_message_hashes.clear();
        self.last_prompt_tokens = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::prompt::{canonical_tools_json, STATIC_SYSTEM_PROMPT};

    #[test]
    fn sha256_matches_known_vector() {
        assert_eq!(
            sha256_hex("abc"),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
    }

    #[test]
    fn token_estimator_handles_ascii_and_cyrillic() {
        assert_eq!(estimate_tokens(""), 0);
        let ascii = estimate_tokens("hello world from rust code");
        assert!(ascii >= 6 && ascii <= 9, "ascii={ascii}");
        let ru = estimate_tokens("Привет мир из системы");
        assert!(ru > ascii, "cyrillic bytes should estimate more tokens: ru={ru}, ascii={ascii}");
    }

    #[test]
    fn transitions_cold_to_live_to_base_to_cold_and_detects_unexpected_miss() {
        let tools = canonical_tools_json();
        let mut guard = CacheGuard::new(Effort::High, STATIC_SYSTEM_PROMPT, &tools);
        let m1 = ChatMessage::user("hi");
        let m2 = ChatMessage::assistant(Some("hello".into()), Some("r".into()), vec![]);
        let m3 = ChatMessage::user("next");

        // Turn 1: Cold
        let (tier, reason) =
            guard.predict_tier(Effort::High, STATIC_SYSTEM_PROMPT, &tools, &[m1.clone()]);
        assert_eq!(tier, CacheTier::Cold);
        assert!(reason.is_none());

        let a1 = guard.record_and_audit(
            Effort::High,
            STATIC_SYSTEM_PROMPT,
            &tools,
            &[m1.clone()],
            &UsageInfo {
                prompt_tokens: 1200,
                completion_tokens: 50,
                total_tokens: 1250,
                cached_tokens: 0,
            },
        );
        assert_eq!(a1.tier, CacheTier::Cold);
        assert_eq!(a1.new_prefill_tokens, 1200);
        assert!(a1.unexpected_miss_reason.is_none());

        // Turn 2: Live (exact append)
        let msgs2 = vec![m1.clone(), m2.clone(), m3.clone()];
        let (tier2, reason2) =
            guard.predict_tier(Effort::High, STATIC_SYSTEM_PROMPT, &tools, &msgs2);
        assert_eq!(tier2, CacheTier::Live);
        assert!(reason2.is_none());

        // Unexpected miss on Live turn
        let a2 = guard.record_and_audit(
            Effort::High,
            STATIC_SYSTEM_PROMPT,
            &tools,
            &msgs2,
            &UsageInfo {
                prompt_tokens: 1400,
                completion_tokens: 20,
                total_tokens: 1420,
                cached_tokens: 100,
            },
        );
        assert_eq!(a2.tier, CacheTier::Live);
        assert!(a2.unexpected_miss_reason.is_some());

        // After compaction reset: Base
        guard.reset_to_base();
        let (tier3, _) =
            guard.predict_tier(Effort::High, STATIC_SYSTEM_PROMPT, &tools, &[ChatMessage::user("summary")]);
        assert_eq!(tier3, CacheTier::Base);

        // Changing effort invalidates base -> Cold
        let (tier4, reason4) =
            guard.predict_tier(Effort::Low, STATIC_SYSTEM_PROMPT, &tools, &[ChatMessage::user("summary")]);
        assert_eq!(tier4, CacheTier::Cold);
        assert!(reason4.unwrap().contains("effort changed"));

        // Changing tools invalidates base -> Cold
        let (tier5, reason5) =
            guard.predict_tier(Effort::High, STATIC_SYSTEM_PROMPT, "[]", &[ChatMessage::user("summary")]);
        assert_eq!(tier5, CacheTier::Cold);
        assert!(reason5.unwrap().contains("tools schema"));
    }

    #[test]
    fn context_breakdown_classifies_active_messages() {
        use crate::types::ToolCall;
        let tools = canonical_tools_json();
        let messages = vec![
            ChatMessage::system(STATIC_SYSTEM_PROMPT),
            ChatMessage::user("read the cache module and fix the hash"),
            ChatMessage::assistant(
                Some("I will inspect the code.".into()),
                Some("Checking prefix stability across requests.".into()),
                vec![
                    ToolCall {
                        id: "c1".into(),
                        name: "read".into(),
                        arguments: r#"{"path":"src/cache.rs"}"#.into(),
                    },
                    ToolCall {
                        id: "c2".into(),
                        name: "bash".into(),
                        arguments: r#"{"command":"cargo test"}"#.into(),
                    },
                    ToolCall {
                        id: "c3".into(),
                        name: "agent".into(),
                        arguments: r#"{"action":"spawn","prompt":"audit"}"#.into(),
                    },
                ],
            ),
            ChatMessage::tool("c1", "read", "pub fn fingerprint() { /* long file body */ }"),
            ChatMessage::tool("c2", "bash", "test result: ok. 12 passed"),
            ChatMessage::tool("c3", "agent", "Subagent 'review' completed."),
        ];

        let b = context_breakdown_from_messages(&messages, STATIC_SYSTEM_PROMPT, &tools);
        assert_eq!(b.system, estimate_tokens(STATIC_SYSTEM_PROMPT));
        assert!(b.tools >= estimate_tokens(&tools));
        assert!(b.messages > 0);
        assert!(b.reasoning > 0);
        assert!(b.files > 0);
        assert!(b.shell > 0);
        assert!(b.subagents > 0);
        let total = b.system + b.tools + b.messages + b.reasoning + b.files + b.shell + b.subagents;
        assert!(total > 0);
    }

    #[test]
    fn tool_output_category_places_task_under_tools_not_subagents() {
        assert_eq!(tool_output_category("task"), "tools");
        assert_eq!(tool_output_category("todo"), "tools");
        assert_eq!(tool_output_category("agent"), "subagents");
        assert_eq!(tool_output_category("subagent"), "subagents");

        let tools = canonical_tools_json();
        let messages = vec![ChatMessage::tool("c1", "task", "T1 [pending] Fix bug")];
        let b = context_breakdown_from_messages(&messages, STATIC_SYSTEM_PROMPT, &tools);
        assert_eq!(b.subagents, 0);
        assert!(b.tools > estimate_tokens(&tools));
    }
}

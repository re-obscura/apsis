//! Modal overlays (approval prompt, `/stats` performance ledger) and slash autocomplete.

use crate::tui::theme;
use crate::tui::widgets::wrap_text;
use apsis_shell_core::{EngineStatsSnapshot, SessionMeta, StepMetric};

pub const SLASH_COMMANDS: &[(&str, &str)] = &[
    ("/help", "Show available commands"),
    ("/new", "Start a fresh session (keeps base KV)"),
    ("/clear", "Clear transcript and start new session"),
    ("/compact", "Run cache-safe compaction"),
    ("/plan", "Switch to read-only plan mode"),
    ("/build", "Switch to build mode"),
    ("/goal", "Set autonomous goal objective"),
    ("/effort", "Set reasoning effort (warns cache miss)"),
    ("/temp", "Set sampling temperature"),
    ("/permission", "Set sandbox mode"),
    ("/autonomy", "Toggle full autonomy (no approval prompts)"),
    ("/mcp", "Show or reload MCP servers"),
    ("/skills", "List discovered skills"),
    ("/sessions", "List saved sessions"),
    ("/resume", "Resume a saved session by id"),
    ("/fork", "Fork current session"),
    ("/undo", "Revert last file-editing turn"),
    ("/rewind", "Rewind N turns and restore files"),
    ("/diff", "Show file changes of the last turn"),
    ("/rename", "Rename current session"),
    ("/remember", "Append a fact to project memory"),
    ("/init", "Create AGENTS.md template"),
    ("/context", "Show context token breakdown"),
    ("/doctor", "Check workspace/engine readiness"),
    ("/stats", "Open step-by-step performance ledger"),
    ("/exit", "Quit Apsis TUI"),
];

#[derive(Debug, Clone)]
pub struct PendingQuestion {
    pub request_id: String,
    pub question: String,
    pub options: Vec<String>,
    pub selected: usize,
}

#[derive(Debug, Clone)]
pub struct PendingApproval {
    pub request_id: String,
    pub tool: String,
    pub summary: String,
    pub details: String,
}

/// Return matching slash commands for the current input buffer.
pub fn matching_commands(input: &str) -> Vec<(&'static str, &'static str)> {
    let trimmed = input.trim_start();
    if !trimmed.starts_with('/') || trimmed.contains(' ') {
        return Vec::new();
    }
    let needle = trimmed.to_ascii_lowercase();
    SLASH_COMMANDS
        .iter()
        .copied()
        .filter(|(cmd, _)| cmd.starts_with(&needle))
        .collect()
}

/// Filter slash commands for the TUI command palette (substring match on name or description).
pub fn filter_slash_commands(query: &str) -> Vec<(&'static str, &'static str)> {
    let needle = query.trim().trim_start_matches('/').to_ascii_lowercase();
    SLASH_COMMANDS
        .iter()
        .copied()
        .filter(|(cmd, desc)| {
            needle.is_empty()
                || cmd.trim_start_matches('/').to_ascii_lowercase().contains(&needle)
                || desc.to_ascii_lowercase().contains(&needle)
        })
        .collect()
}

/// Render a framed approval overlay box anchored in the center of the screen.
pub fn render_approval_overlay(req: &PendingApproval, width: usize) -> Vec<String> {
    let box_w = width.saturating_sub(6).clamp(40, 78);
    let inner = box_w.saturating_sub(4);
    let mut lines = Vec::new();

    let border_top = format!(
        "{}{}{}",
        theme::style("┌─ ", theme::AMBER, true),
        theme::style("APPROVAL REQUIRED", theme::AMBER, true),
        theme::style(
            &format!(" {}┐", "─".repeat(box_w.saturating_sub(22))),
            theme::AMBER,
            false
        )
    );
    lines.push(border_top);

    let push_row = |lines: &mut Vec<String>, text: String| {
        lines.push(format!(
            "{} {} {}",
            theme::style("│", theme::AMBER, false),
            theme::fit_width(&text, inner),
            theme::style("│", theme::AMBER, false),
        ));
    };

    push_row(
        &mut lines,
        format!(
            "{} {}",
            theme::style("Tool:", theme::MUTE, false),
            theme::style(&req.tool, theme::INK, true)
        ),
    );
    for l in wrap_text(&req.summary, inner) {
        push_row(&mut lines, theme::style(&l, theme::SEC, false));
    }
    if !req.details.trim().is_empty() {
        push_row(&mut lines, String::new());
        for l in wrap_text(&req.details, inner).into_iter().take(6) {
            push_row(&mut lines, theme::style(&l, theme::MUTE, false));
        }
    }
    push_row(&mut lines, String::new());
    push_row(
        &mut lines,
        format!(
            "{} {}   {} {}   {} {}",
            theme::style_on(" y ", theme::VOID, theme::TEAL_HI, true),
            theme::style("Allow once", theme::INK, false),
            theme::style_on(" n ", theme::VOID, theme::ERR, true),
            theme::style("Deny", theme::INK, false),
            theme::style_on(" a ", theme::VOID, theme::AMBER, true),
            theme::style("Always allow tool", theme::INK, false),
        ),
    );

    lines.push(theme::style(
        &format!("└{}┘", "─".repeat(box_w.saturating_sub(2))),
        theme::AMBER,
        false,
    ));
    lines
}

/// Render `/stats` step-by-step performance ledger modal.
pub fn render_stats_overlay(
    metrics: &[StepMetric],
    stats: Option<&EngineStatsSnapshot>,
    width: usize,
) -> Vec<String> {
    let box_w = width.saturating_sub(4).clamp(52, 92);
    let inner = box_w.saturating_sub(4);
    let mut lines = Vec::new();

    lines.push(format!(
        "{}{}{}",
        theme::style("┌─ ", theme::TEAL, true),
        theme::style("PERFORMANCE LEDGER (/stats)", theme::TEAL_HI, true),
        theme::style(
            &format!(" {}┐", "─".repeat(box_w.saturating_sub(32))),
            theme::TEAL,
            false
        )
    ));

    let push_row = |lines: &mut Vec<String>, text: String| {
        lines.push(format!(
            "{} {} {}",
            theme::style("│", theme::TEAL, false),
            theme::fit_width(&text, inner),
            theme::style("│", theme::TEAL, false),
        ));
    };

    if let Some(s) = stats {
        let hit = s.kv_hit_pct();
        let vram_gb = s.engine.vram_used as f64 / 1073741824.0;
        let budget_gb = s.engine.vram_budget as f64 / 1073741824.0;
        push_row(
            &mut lines,
            theme::style(
                &format!(
                    "Engine: {} ({})  state={}  KV={:.1}%  VRAM={:.2}/{:.2}GB  slots={}/{}",
                    s.model,
                    s.effort,
                    s.state,
                    hit,
                    vram_gb,
                    budget_gb,
                    s.engine.slots_used,
                    s.engine.slots_total
                ),
                theme::INK,
                false,
            ),
        );
    } else {
        push_row(
            &mut lines,
            theme::style("Engine telemetry: offline / unreachable", theme::MUTE, false),
        );
    }

    push_row(
        &mut lines,
        theme::style(&"─".repeat(inner), theme::RULE_FRAME, false),
    );
    push_row(
        &mut lines,
        theme::style(
            "STEP  TIER   PROMPT   REUSED    HIT%     TTFT   TOK/S  TOOLS",
            theme::MUTE,
            true,
        ),
    );

    if metrics.is_empty() {
        push_row(
            &mut lines,
            theme::style("(no completed steps yet)", theme::MUTED, false),
        );
    } else {
        let start = metrics.len().saturating_sub(14);
        for m in &metrics[start..] {
            let tier = format!("{:?}", m.cache_tier).to_ascii_uppercase();
            let row = format!(
                "{:>4}  {:<4}  {:>7}  {:>7}  {:>5.1}%  {:>6.0}ms  {:>6.1}  {:>2} ({:.0}ms)",
                m.step_index + 1,
                tier,
                m.prompt_tokens,
                m.reused_tokens,
                m.hit_pct,
                m.ttft_ms,
                m.tok_s,
                m.tool_count,
                m.tool_ms
            );
            let color = if m.hit_pct >= 90.0 {
                theme::TEAL_HI
            } else if m.hit_pct >= 50.0 {
                theme::AMBER
            } else {
                theme::SEC
            };
            push_row(&mut lines, theme::style(&row, color, false));
        }
    }

    push_row(&mut lines, String::new());
    push_row(
        &mut lines,
        theme::style("Press Esc, Enter, or q to close.", theme::MUTE, false),
    );
    lines.push(theme::style(
        &format!("└{}┘", "─".repeat(box_w.saturating_sub(2))),
        theme::TEAL,
        false,
    ));
    lines
}

/// Render slash-command autocomplete popup rows.
pub fn render_autocomplete(
    matches: &[(&str, &str)],
    selected: usize,
    width: usize,
) -> Vec<String> {
    let mut out = Vec::new();
    let max_items = matches.len().min(6);
    for (idx, (cmd, desc)) in matches.iter().take(max_items).enumerate() {
        let row_text = format!("  {cmd:<13} {desc}");
        let fitted = theme::fit_width(&row_text, width);
        if idx == selected {
            out.push(theme::style_on(&fitted, theme::VOID, theme::TEAL_HI, true));
        } else {
            out.push(theme::style_on(&fitted, theme::SEC, theme::WELL, false));
        }
    }
    out
}


/// Render the F1/Ctrl+G keyboard shortcut help overlay.
pub fn render_help_overlay(width: usize) -> Vec<String> {
    let box_w = width.saturating_sub(4).clamp(54, 92);
    let inner = box_w.saturating_sub(4);
    let mut lines = Vec::new();
    lines.push(format!(
        "{}{}{}",
        theme::style("┌─ ", theme::TEAL, true),
        theme::style("KEYBOARD SHORTCUTS", theme::TEAL_HI, true),
        theme::style(
            &format!(" {}┐", "─".repeat(box_w.saturating_sub(21))),
            theme::TEAL,
            false
        )
    ));
    let push = |lines: &mut Vec<String>, text: &str| {
        lines.push(format!(
            "{} {} {}",
            theme::style("│", theme::TEAL, false),
            theme::fit_width(text, inner),
            theme::style("│", theme::TEAL, false),
        ));
    };
    let rows: &[(&str, &str)] = &[
        ("Enter", "Submit prompt / slash command"),
        ("Esc", "Cancel active turn / clear filter / close overlay"),
        ("Ctrl+C", "Cancel active turn, or quit when idle"),
        ("Ctrl+P / Ctrl+K", "Command palette"),
        ("Ctrl+R", "Saved sessions picker"),
        ("Ctrl+F", "Filter transcript (Enter applies, Esc clears)"),
        ("Ctrl+L", "Clear transcript view (session preserved)"),
        ("Ctrl+S", "Performance ledger (/stats)"),
        ("Ctrl+T", "Toggle thinking blocks"),
        ("Ctrl+B / F2", "Toggle telemetry rail"),
        ("Shift+Tab", "Cycle Build / Plan mode"),
        ("Tab", "Autocomplete slash command"),
        ("Up / Down", "Input history (or autocomplete selection)"),
        ("PgUp / PgDn / Wheel", "Scroll transcript"),
        ("Ctrl+U", "Clear input line"),
        ("Ctrl+W", "Delete previous word"),
        ("Ctrl+G / Ctrl+/ / F1", "This shortcut help"),
    ];
    for (key, desc) in rows {
        push(
            &mut lines,
            &format!(
                "{}  {}",
                theme::style(&format!("{key:<22}"), theme::TEAL_HI, true),
                theme::style(desc, theme::SEC, false)
            ),
        );
    }
    push(&mut lines, "");
    push(
        &mut lines,
        &theme::style("Press Esc, Enter, q, or F1 to close.", theme::MUTE, false),
    );
    lines.push(theme::style(
        &format!("└{}┘", "─".repeat(box_w.saturating_sub(2))),
        theme::TEAL,
        false,
    ));
    lines
}

/// Render the Ctrl+P/Ctrl+K command palette overlay.
pub fn render_palette_overlay(
    matches: &[(&str, &str)],
    selected: usize,
    query: &str,
    width: usize,
) -> Vec<String> {
    let box_w = width.saturating_sub(4).clamp(54, 92);
    let inner = box_w.saturating_sub(4);
    let mut lines = Vec::new();
    lines.push(format!(
        "{}{}{}",
        theme::style("┌─ ", theme::TEAL, true),
        theme::style("COMMAND PALETTE", theme::TEAL_HI, true),
        theme::style(
            &format!(" {}┐", "─".repeat(box_w.saturating_sub(20))),
            theme::TEAL,
            false
        )
    ));
    let push = |lines: &mut Vec<String>, text: String| {
        lines.push(format!(
            "{} {} {}",
            theme::style("│", theme::TEAL, false),
            theme::fit_width(&text, inner),
            theme::style("│", theme::TEAL, false),
        ));
    };
    push(
        &mut lines,
        format!(
            "{} {}{}",
            theme::style(">", theme::TEAL_HI, true),
            theme::style(query, theme::INK, false),
            theme::style("▌", theme::TEAL_HI, false)
        ),
    );
    push(
        &mut lines,
        theme::style(&"─".repeat(inner), theme::RULE_FRAME, false),
    );
    if matches.is_empty() {
        push(&mut lines, theme::style("(no matching commands)", theme::MUTE, false));
    } else {
        for (idx, (cmd, desc)) in matches.iter().take(14).enumerate() {
            let row_text = format!("  {cmd:<13} {desc}");
            let styled = if idx == selected {
                theme::style_on(&theme::fit_width(&row_text, inner), theme::VOID, theme::TEAL_HI, true)
            } else {
                theme::style(&theme::fit_width(&row_text, inner), theme::SEC, false)
            };
            push(&mut lines, styled);
        }
    }
    push(
        &mut lines,
        theme::style(
            "Type to filter · ↑/↓ select · Enter run · Esc close",
            theme::MUTE,
            false,
        ),
    );
    lines.push(theme::style(
        &format!("└{}┘", "─".repeat(box_w.saturating_sub(2))),
        theme::TEAL,
        false,
    ));
    lines
}

/// Render the Ctrl+F transcript filter overlay.
pub fn render_search_overlay(query: &str, width: usize) -> Vec<String> {
    let box_w = width.saturating_sub(8).clamp(44, 78);
    let inner = box_w.saturating_sub(4);
    let mut lines = Vec::new();
    lines.push(format!(
        "{}{}{}",
        theme::style("┌─ ", theme::AMBER, true),
        theme::style("FILTER TRANSCRIPT", theme::AMBER, true),
        theme::style(
            &format!(" {}┐", "─".repeat(box_w.saturating_sub(22))),
            theme::AMBER,
            false
        )
    ));
    let push = |lines: &mut Vec<String>, s: String| {
        lines.push(format!(
            "{} {} {}",
            theme::style("│", theme::AMBER, false),
            theme::fit_width(&s, inner),
            theme::style("│", theme::AMBER, false),
        ));
    };
    push(
        &mut lines,
        format!(
            "{} {}{}",
            theme::style("/", theme::AMBER, true),
            theme::style(query, theme::INK, false),
            theme::style("▌", theme::AMBER, false)
        ),
    );
    push(
        &mut lines,
        theme::style(
            "Enter apply filter · empty query clears · Esc cancel",
            theme::MUTE,
            false,
        ),
    );
    lines.push(theme::style(
        &format!("└{}┘", "─".repeat(box_w.saturating_sub(2))),
        theme::AMBER,
        false,
    ));
    lines
}

/// Render the Ctrl+R saved-session picker overlay.
pub fn render_sessions_overlay(
    items: &[SessionMeta],
    selected: usize,
    width: usize,
) -> Vec<String> {
    let box_w = width.saturating_sub(4).clamp(54, 100);
    let inner = box_w.saturating_sub(4);
    let mut lines = Vec::new();
    lines.push(format!(
        "{}{}{}",
        theme::style("┌─ ", theme::TEAL, true),
        theme::style("SAVED SESSIONS", theme::TEAL_HI, true),
        theme::style(
            &format!(" {}┐", "─".repeat(box_w.saturating_sub(19))),
            theme::TEAL,
            false
        )
    ));
    let push = |lines: &mut Vec<String>, s: String| {
        lines.push(format!(
            "{} {} {}",
            theme::style("│", theme::TEAL, false),
            theme::fit_width(&s, inner),
            theme::style("│", theme::TEAL, false),
        ));
    };
    if items.is_empty() {
        push(&mut lines, theme::style("(no saved sessions)", theme::MUTE, false));
    } else {
        let start = selected.saturating_sub(10);
        for (idx, meta) in items.iter().enumerate().skip(start).take(12) {
            let title_snip: String = meta.title.chars().take(48).collect();
            let row_text = format!(
                " {}  {:<8}  {:>4}  {}",
                &meta.id.chars().take(8).collect::<String>(),
                meta.model.chars().take(8).collect::<String>(),
                meta.event_count,
                title_snip
            );
            let styled = if idx == selected {
                theme::style_on(&theme::fit_width(&row_text, inner), theme::VOID, theme::TEAL_HI, true)
            } else {
                theme::style(&theme::fit_width(&row_text, inner), theme::SEC, false)
            };
            push(&mut lines, styled);
        }
    }
    push(
        &mut lines,
        theme::style("↑/↓ select · Enter resume (/resume id) · Esc close", theme::MUTE, false),
    );
    lines.push(theme::style(
        &format!("└{}┘", "─".repeat(box_w.saturating_sub(2))),
        theme::TEAL,
        false,
    ));
    lines
}

/// Render the interactive `question` tool modal (options selectable with Up/Down + Enter).
pub fn render_question_overlay(req: &PendingQuestion, width: usize) -> Vec<String> {
    let box_w = width.saturating_sub(6).clamp(40, 78);
    let inner = box_w.saturating_sub(4);
    let mut lines = Vec::new();
    let accent = theme::TEAL;
    let border_top = format!(
        "{}{}{}",
        theme::style("┌─ ", accent, true),
        theme::style("QUESTION FROM AGENT", accent, true),
        theme::style(
            &format!(" {}┐", "─".repeat(box_w.saturating_sub(24))),
            accent,
            false
        )
    );
    lines.push(border_top);
    let push_row = |lines: &mut Vec<String>, text: String| {
        lines.push(format!(
            "{} {} {}",
            theme::style("│", accent, false),
            theme::fit_width(&text, inner),
            theme::style("│", accent, false),
        ));
    };
    for row in wrap_text(&req.question, inner) {
        push_row(&mut lines, row);
    }
    push_row(&mut lines, String::new());
    for (i, opt) in req.options.iter().enumerate() {
        let marker = if i == req.selected { "▶" } else { " " };
        let text = format!("{} {}. {}", marker, i + 1, opt);
        let styled = if i == req.selected {
            theme::style(&text, theme::AMBER, true)
        } else {
            text
        };
        push_row(&mut lines, styled);
    }
    push_row(&mut lines, String::new());
    push_row(
        &mut lines,
        theme::style(
            "↑/↓ select · Enter answer · Esc cancel",
            theme::MUTE,
            false,
        ),
    );
    lines.push(theme::style(
        &format!("└{}┘", "─".repeat(box_w.saturating_sub(2))),
        accent,
        false,
    ));
    lines
}

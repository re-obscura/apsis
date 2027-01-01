//! Crisp Unicode braille/block telemetry and conversation widgets for the Apsis TUI.

use crate::tui::theme::{self, Rgb};
use apsis_shell_core::{CacheTier, DiffHunk, DiffLineKind, TodoItem, TodoStatus};

const SPARK_BLOCKS: [char; 8] = ['▁', '▂', '▃', '▄', '▅', '▆', '▇', '█'];

/// Render a 60-sample (or window-fitted) `tok/s` sparkline with 50 tok/s target coloring.
pub fn render_sparkline(samples: &[f32], width: usize, target_tok_s: f32) -> String {
    if width == 0 {
        return String::new();
    }
    let max_val = samples
        .iter()
        .copied()
        .fold(target_tok_s.max(60.0), f32::max);
    let min_val = 0.0f32;
    let span = (max_val - min_val).max(1.0);

    let start = samples.len().saturating_sub(width);
    let slice = &samples[start..];
    let pad = width.saturating_sub(slice.len());

    let mut out = String::with_capacity(width * 20);
    if pad > 0 {
        out.push_str(&theme::fg(theme::WHISPER));
        for _ in 0..pad {
            out.push('·');
        }
    }
    for &v in slice {
        let norm = ((v - min_val) / span).clamp(0.0, 1.0);
        let idx = (norm * 7.0).round() as usize;
        let color = if v >= target_tok_s {
            theme::TEAL_HI
        } else if v >= target_tok_s * 0.7 {
            theme::AMBER
        } else {
            theme::ERR
        };
        out.push_str(&theme::fg(color));
        out.push(SPARK_BLOCKS[idx]);
    }
    out.push_str(theme::RESET);
    out
}

/// Colored KV-cache tier badge (`LIVE`/`SNAP`/`BASE`/`COLD` + hit%).
pub fn render_cache_badge(tier: CacheTier, hit_pct: f32) -> String {
    let (label, color) = match tier {
        CacheTier::Live => ("LIVE", theme::TEAL_HI),
        CacheTier::Snap => ("SNAP", theme::TEAL),
        CacheTier::Base => ("BASE", theme::AMBER),
        CacheTier::Cold => ("COLD", theme::ERR),
    };
    format!(
        "{} {}",
        theme::style_on(&format!(" {label} "), theme::VOID, color, true),
        theme::style(&format!("{hit_pct:.1}%"), color, true)
    )
}

/// Smooth Unicode block progress bar (used for prefill & context occupancy).
pub fn render_progress_bar(ratio: f32, width: usize, fill_color: Rgb) -> String {
    if width == 0 {
        return String::new();
    }
    let clamped = ratio.clamp(0.0, 1.0);
    let filled = (clamped * width as f32).round() as usize;
    let empty = width.saturating_sub(filled);

    let mut out = String::with_capacity(width * 8 + 32);
    out.push_str(&theme::fg(fill_color));
    for _ in 0..filled {
        out.push('━');
    }
    out.push_str(&theme::fg(theme::WHISPER));
    for _ in 0..empty {
        out.push('─');
    }
    out.push_str(theme::RESET);
    out
}

/// Render colored unified diff hunks capped at `max_lines` so large edits stay readable.
pub fn render_diff_lines(hunks: &[DiffHunk], width: usize, max_lines: usize) -> Vec<String> {
    let mut lines = Vec::new();
    let inner = width.saturating_sub(4).max(10);
    for hunk in hunks {
        if lines.len() >= max_lines {
            break;
        }
        let header = format!(
            "  @@ {} -{} +{} @@",
            hunk.file, hunk.old_start, hunk.new_start
        );
        lines.push(theme::style(&theme::truncate_plain(&header, width), theme::MUTE, false));
        for dl in &hunk.lines {
            if lines.len() >= max_lines {
                lines.push(theme::style("  … [diff truncated]", theme::MUTED, false));
                return lines;
            }
            let (prefix, color) = match dl.kind {
                DiffLineKind::Add => ("+", theme::TEAL_HI),
                DiffLineKind::Remove => ("-", theme::ERR),
                DiffLineKind::Context => (" ", theme::SEC),
            };
            let txt = theme::truncate_plain(&dl.text, inner);
            lines.push(format!("  {}", theme::style(&format!("{prefix} {txt}"), color, false)));
        }
    }
    lines
}

/// Render a compact tool card line (`● read path  14ms  +3/-1`).
pub fn render_tool_card(
    name: &str,
    summary: &str,
    done: bool,
    is_error: bool,
    duration_ms: f64,
    added: usize,
    removed: usize,
    width: usize,
) -> String {
    let (dot, dot_color) = if !done {
        ("▸", theme::AMBER)
    } else if is_error {
        ("✕", theme::ERR)
    } else {
        ("●", theme::TEAL)
    };
    let mut stats = String::new();
    if done {
        stats.push_str(&format!(" {:.0}ms", duration_ms));
    }
    if added > 0 || removed > 0 {
        stats.push_str(&format!(" +{added}/-{removed}"));
    }
    let avail = width.saturating_sub(name.len() + stats.len() + 6).max(8);
    let short_sum = theme::truncate_plain(summary, avail);
    let mut line = format!(
        "{} {} {}",
        theme::style(dot, dot_color, true),
        theme::style(name, theme::INK, true),
        theme::style(&short_sum, theme::SEC, false),
    );
    if !stats.is_empty() {
        let diff_color = if is_error {
            theme::ERR
        } else if added > 0 || removed > 0 {
            theme::TEAL
        } else {
            theme::MUTE
        };
        line.push_str(&theme::style(&stats, diff_color, false));
    }
    line
}

/// Render collapsible amber `THINKING` block lines.
pub fn render_thinking_block(text: &str, expanded: bool, width: usize) -> Vec<String> {
    let mut out = Vec::new();
    if expanded {
        out.push(theme::style(
            "▾ THINKING (Ctrl+T collapse)",
            theme::AMBER,
            true,
        ));
        for line in wrap_text(text, width.saturating_sub(4).max(12)) {
            out.push(format!(
                "{} {}",
                theme::style("│", theme::AMBER, false),
                theme::style(&line, theme::MUTE, false)
            ));
        }
    } else {
        let preview = text
            .lines()
            .map(str::trim)
            .find(|l| !l.is_empty())
            .unwrap_or("...");
        let line_count = text.lines().count().max(1);
        let head = format!(
            "▸ THINKING ({line_count} lines · Ctrl+T expand): {}",
            theme::truncate_plain(preview, width.saturating_sub(44).max(8))
        );
        out.push(theme::style(&head, theme::AMBER, false));
    }
    out
}

/// Render active session todo items for the monitoring rail.
pub fn render_todos(todos: &[TodoItem], width: usize) -> Vec<String> {
    if todos.is_empty() {
        return vec![theme::style("  (no active todos)", theme::MUTED, false)];
    }
    let done = todos
        .iter()
        .filter(|t| t.status == TodoStatus::Completed)
        .count();
    let mut out = vec![theme::style(
        &format!("TODOS ({done}/{})", todos.len()),
        theme::MUTE,
        true,
    )];
    let avail = width.saturating_sub(4).max(6);
    for t in todos.iter().take(8) {
        let (glyph, color) = match t.status {
            TodoStatus::Completed => ("✓", theme::TEAL),
            TodoStatus::InProgress => ("▸", theme::AMBER),
            TodoStatus::Pending => ("□", theme::MUTED),
        };
        out.push(format!(
            " {} {}",
            theme::style(glyph, color, true),
            theme::style(&theme::truncate_plain(&t.content, avail), theme::SEC, false)
        ));
    }
    out
}

/// Word-wrap plain UTF-8 text into lines of at most `max_width` columns.
pub fn wrap_text(text: &str, max_width: usize) -> Vec<String> {
    let w = max_width.max(8);
    let mut out = Vec::new();
    for raw_line in text.split('\n') {
        if raw_line.is_empty() {
            out.push(String::new());
            continue;
        }
        let mut cur = String::new();
        let mut cur_w = 0usize;
        for word in raw_line.split_inclusive(' ') {
            let ww = theme::visible_width(word);
            if cur_w > 0 && cur_w + ww > w {
                out.push(cur.trim_end().to_string());
                cur.clear();
                cur_w = 0;
            }
            if ww > w {
                for ch in word.chars() {
                    let cw = theme::char_width(ch);
                    if cur_w + cw > w && !cur.is_empty() {
                        out.push(cur.clone());
                        cur.clear();
                        cur_w = 0;
                    }
                    cur.push(ch);
                    cur_w += cw;
                }
            } else {
                cur.push_str(word);
                cur_w += ww;
            }
        }
        if !cur.is_empty() {
            out.push(cur.trim_end().to_string());
        }
    }
    if out.is_empty() {
        out.push(String::new());
    }
    out
}

//! Filesystem tools (`read`, `write`, `edit`) and unified diff computation.

use crate::spill::floor_char_boundary;
use crate::tools::{ToolContext, ToolOutput};
use crate::types::{DiffHunk, DiffLine, DiffLineKind, FileSnapshot};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

const READ_LINE_MAX_CHARS: usize = 2_000;
const DIFF_CONTEXT_LINES: usize = 3;
const DIFF_MAX_DP_CELLS: usize = 250_000;

/// Resolves `raw` relative to `workspace`, expanding a leading `~` if present.
pub fn resolve_path(workspace: &Path, raw: &str) -> PathBuf {
    let p = Path::new(raw);
    if p.is_absolute() {
        return p.to_path_buf();
    }
    if raw == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
    } else if let Some(rest) = raw.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    workspace.join(p)
}

/// Formats `path` relative to `workspace` when inside it, otherwise full path.
pub(crate) fn display_rel_path(workspace: &Path, path: &Path) -> String {
    if let Ok(rel) = path.strip_prefix(workspace) {
        let s = rel.to_string_lossy();
        if s.is_empty() {
            ".".to_string()
        } else {
            s.into_owned()
        }
    } else {
        path.to_string_lossy().into_owned()
    }
}

/// Reads a bounded, line-numbered slice of a file, or lists entries for a directory.
pub fn read_file(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(raw_path) = args["path"].as_str() else {
        return ToolOutput::err("missing required string parameter 'path'");
    };
    if raw_path.trim().is_empty() {
        return ToolOutput::err("parameter 'path' must not be empty");
    }

    let path = resolve_path(&ctx.workspace, raw_path);
    if !path.exists() {
        return ToolOutput::err(format!("path does not exist: {}", path.display()));
    }

    let offset = args["offset"]
        .as_u64()
        .map(|v| v as usize)
        .unwrap_or(1)
        .max(1);
    let limit = args["limit"]
        .as_u64()
        .map(|v| v as usize)
        .unwrap_or(ctx.read_default_lines)
        .max(1);

    if path.is_dir() {
        return read_directory(&path, offset, limit, ctx.read_max_bytes);
    }

    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) => return ToolOutput::err(format!("failed to read {}: {e}", path.display())),
    };

    // Detect binary files by NUL byte in the leading 8 KiB.
    let probe = &bytes[..bytes.len().min(8_192)];
    if probe.contains(&0) {
        return ToolOutput::ok(format!(
            "(Binary file: {} — {} bytes)",
            display_rel_path(&ctx.workspace, &path),
            bytes.len()
        ));
    }

    let text = String::from_utf8_lossy(&bytes);
    let lines: Vec<&str> = text.lines().collect();
    let total_lines = lines.len();

    if total_lines == 0 {
        return ToolOutput::ok(format!(
            "(Empty file: {})",
            display_rel_path(&ctx.workspace, &path)
        ));
    }

    if offset > total_lines {
        return ToolOutput::ok(format!(
            "(Offset {offset} is beyond end of file {}; total lines: {total_lines}.)",
            display_rel_path(&ctx.workspace, &path)
        ));
    }

    let start_idx = offset - 1;
    let max_idx = (start_idx.saturating_add(limit)).min(total_lines);
    let mut out = String::new();
    let mut end_idx = start_idx;
    let mut byte_capped = false;

    for (i, raw_line) in lines.iter().enumerate().take(max_idx).skip(start_idx) {
        let line_no = i + 1;
        let truncated = truncate_line_chars(raw_line, READ_LINE_MAX_CHARS);
        let formatted = if out.is_empty() {
            format!("{line_no}: {truncated}")
        } else {
            format!("\n{line_no}: {truncated}")
        };

        if !out.is_empty() && out.len() + formatted.len() > ctx.read_max_bytes {
            byte_capped = true;
            break;
        }
        if out.is_empty() && formatted.len() > ctx.read_max_bytes {
            let cut = floor_char_boundary(&formatted, ctx.read_max_bytes);
            out.push_str(&formatted[..cut]);
            out.push_str("... [truncated]");
            end_idx = i + 1;
            byte_capped = true;
            break;
        }
        out.push_str(&formatted);
        end_idx = i + 1;
    }

    let end_line = end_idx;
    if end_line < total_lines || byte_capped {
        let next_offset = end_line + 1;
        out.push_str(&format!(
            "\n(Showing lines {offset}-{end_line} of {total_lines}. Use offset={next_offset} to continue.)"
        ));
    }

    ToolOutput::ok(out)
}

fn read_directory(path: &Path, offset: usize, limit: usize, max_bytes: usize) -> ToolOutput {
    let read_dir = match fs::read_dir(path) {
        Ok(rd) => rd,
        Err(e) => return ToolOutput::err(format!("failed to list directory {}: {e}", path.display())),
    };

    let mut entries = Vec::new();
    for entry in read_dir.flatten() {
        let mut name = entry.file_name().to_string_lossy().into_owned();
        if entry.file_type().is_ok_and(|ft| ft.is_dir()) {
            name.push('/');
        }
        entries.push(name);
    }
    entries.sort();

    let total = entries.len();
    if total == 0 {
        return ToolOutput::ok(format!("(Empty directory: {})", path.display()));
    }
    if offset > total {
        return ToolOutput::ok(format!(
            "(Offset {offset} is beyond end of directory {}; total entries: {total}.)",
            path.display()
        ));
    }

    let start_idx = offset - 1;
    let max_idx = start_idx.saturating_add(limit).min(total);
    let mut out = format!("Directory {} ({total} entries):", path.display());
    let mut end_idx = start_idx;

    for (i, name) in entries.iter().enumerate().take(max_idx).skip(start_idx) {
        let line = format!("\n{}: {name}", i + 1);
        if end_idx > start_idx && out.len() + line.len() > max_bytes {
            break;
        }
        out.push_str(&line);
        end_idx = i + 1;
    }

    if end_idx < total {
        out.push_str(&format!(
            "\n(Showing entries {offset}-{end_idx} of {total}. Use offset={} to continue.)",
            end_idx + 1
        ));
    }
    ToolOutput::ok(out)
}

/// Creates or overwrites a UTF-8 file, creating parent directories and capturing a pre-image snapshot.
pub fn write_file(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(raw_path) = args["path"].as_str() else {
        return ToolOutput::err("missing required string parameter 'path'");
    };
    let Some(content) = args["content"].as_str() else {
        return ToolOutput::err("missing required string parameter 'content'");
    };
    if raw_path.trim().is_empty() {
        return ToolOutput::err("parameter 'path' must not be empty");
    }

    let path = resolve_path(&ctx.workspace, raw_path);
    let existed = path.exists();
    let old_bytes = if existed && path.is_file() {
        match fs::read(&path) {
            Ok(b) => Some(b),
            Err(e) => return ToolOutput::err(format!("failed to read existing {}: {e}", path.display())),
        }
    } else {
        None
    };

    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            if let Err(e) = fs::create_dir_all(parent) {
                return ToolOutput::err(format!(
                    "failed to create parent directory {}: {e}",
                    parent.display()
                ));
            }
        }
    }

    if let Err(e) = fs::write(&path, content.as_bytes()) {
        return ToolOutput::err(format!("failed to write {}: {e}", path.display()));
    }

    let rel = display_rel_path(&ctx.workspace, &path);
    let old_text = old_bytes
        .as_deref()
        .map(|b| String::from_utf8_lossy(b).into_owned())
        .unwrap_or_default();
    let (diffs, added, removed) = compute_diff_hunks(&rel, &old_text, content);

    let mut out = ToolOutput::ok(format!(
        "{} {} ({} bytes, +{added}/-{removed}).",
        if existed { "Updated" } else { "Created" },
        rel,
        content.len()
    ));
    out.meta.diffs = diffs;
    out.meta.added_lines = added;
    out.meta.removed_lines = removed;
    out.snapshots.push(FileSnapshot {
        path,
        existed,
        content: old_bytes,
    });
    out
}

/// Performs literal replacement (with a normalized typography/whitespace fallback)
/// in a file, preserving line endings, with uniqueness verification and diff generation.
pub fn edit_file(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(raw_path) = args["path"].as_str() else {
        return ToolOutput::err("missing required string parameter 'path'");
    };
    let Some(old_string) = args["old_string"].as_str() else {
        return ToolOutput::err("missing required string parameter 'old_string'");
    };
    let Some(new_string) = args["new_string"].as_str() else {
        return ToolOutput::err("missing required string parameter 'new_string'");
    };
    let replace_all = args["replace_all"].as_bool().unwrap_or(false);

    if raw_path.trim().is_empty() {
        return ToolOutput::err("parameter 'path' must not be empty");
    }
    if old_string.is_empty() {
        return ToolOutput::err("parameter 'old_string' must not be empty");
    }
    if old_string == new_string {
        return ToolOutput::err("'old_string' and 'new_string' are identical (no change)");
    }

    let path = resolve_path(&ctx.workspace, raw_path);
    let old_bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) => return ToolOutput::err(format!("failed to read {}: {e}", path.display())),
    };
    let old_text = match String::from_utf8(old_bytes.clone()) {
        Ok(s) => s,
        Err(_) => return ToolOutput::err(format!("file is not valid UTF-8: {}", path.display())),
    };

    let rel = display_rel_path(&ctx.workspace, &path);
    let crlf = has_crlf_dominant(&old_text);
    let adapted_old = adapt_newlines(old_string, crlf);
    let adapted_new = adapt_newlines(new_string, crlf);

    let old_norm: Vec<char> = normalized_chars(&adapted_old)
        .into_iter()
        .map(|n| n.ch)
        .collect();
    let new_norm: Vec<char> = normalized_chars(&adapted_new)
        .into_iter()
        .map(|n| n.ch)
        .collect();
    if old_norm == new_norm {
        return ToolOutput::err(
            "'old_string' and 'new_string' are equivalent after normalization (no change)",
        );
    }

    // Level 1: exact literal match against the file's dominant line endings.
    let mut ranges: Vec<(usize, usize)> = old_text
        .match_indices(&adapted_old)
        .map(|(idx, m)| (idx, idx + m.len()))
        .collect();
    // Level 2: normalized typography / trailing-whitespace match.
    if ranges.is_empty() {
        ranges = find_normalized_ranges(&old_text, &old_norm);
    }
    if ranges.is_empty() {
        return ToolOutput::err(edit_miss_hint(&old_text, &adapted_old, &adapted_new, &rel));
    }
    if ranges.len() > 1 && !replace_all {
        let line_nums: Vec<String> = ranges
            .iter()
            .map(|(start, _)| {
                (old_text[..*start].bytes().filter(|&b| b == b'\n').count() + 1).to_string()
            })
            .collect();
        return ToolOutput::err(format!(
            "old_string matched {} locations in {} (lines: {}). Provide more context to match uniquely or set replace_all=true.",
            ranges.len(),
            rel,
            line_nums.join(", ")
        ));
    }

    let mut new_text = String::with_capacity(old_text.len());
    let mut cursor = 0;
    for (start, end) in &ranges {
        new_text.push_str(&old_text[cursor..*start]);
        new_text.push_str(&adapted_new);
        cursor = *end;
    }
    new_text.push_str(&old_text[cursor..]);

    if let Err(e) = fs::write(&path, new_text.as_bytes()) {
        return ToolOutput::err(format!("failed to write {}: {e}", path.display()));
    }

    let (diffs, added, removed) = compute_diff_hunks(&rel, &old_text, &new_text);

    let mut out = ToolOutput::ok(format!(
        "Edited {rel} ({} replacement(s), +{added}/-{removed}).",
        ranges.len()
    ));
    out.meta.diffs = diffs;
    out.meta.added_lines = added;
    out.meta.removed_lines = removed;
    out.snapshots.push(FileSnapshot {
        path,
        existed: true,
        content: Some(old_bytes),
    });
    out
}

/// True when `\r\n` is at least as common as bare `\n` in `text`.
fn has_crlf_dominant(text: &str) -> bool {
    let crlf = text.matches("\r\n").count();
    if crlf == 0 {
        return false;
    }
    let lf = text.bytes().filter(|&b| b == b'\n').count();
    crlf >= lf - crlf
}

/// Converts bare `\n` into `\r\n` when `crlf` is true; existing `\r\n` stays untouched.
fn adapt_newlines(s: &str, crlf: bool) -> String {
    if !crlf {
        return s.to_string();
    }
    let mut out = String::with_capacity(s.len() + s.matches('\n').count());
    let mut prev = '\0';
    for (_, c) in s.char_indices() {
        if c == '\n' && prev != '\r' {
            out.push('\r');
        }
        out.push(c);
        prev = c;
    }
    out
}

/// A normalized character paired with its byte span in the original text.
#[derive(Clone, Copy)]
struct NormChar {
    start: usize,
    end: usize,
    ch: char,
}

/// Maps typographic punctuation and special spaces onto their ASCII equivalents.
fn normalize_char(c: char) -> &'static str {
    match c {
        '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' | '\u{00AB}' | '\u{00BB}' => "\"",
        '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => "'",
        '\u{00A0}' | '\u{202F}' | '\u{2009}' => " ",
        '\u{2014}' | '\u{2013}' | '\u{2212}' => "-",
        '\u{2026}' => "...",
        _ => "",
    }
}

/// Builds the normalized character stream of `s`, dropping trailing spaces/tabs on
/// each line (but never `\r`, so CRLF endings survive normalization).
fn normalized_chars(s: &str) -> Vec<NormChar> {
    let mut raw = Vec::with_capacity(s.len());
    for (idx, c) in s.char_indices() {
        let end = idx + c.len_utf8();
        let repl = normalize_char(c);
        if repl.is_empty() {
            raw.push(NormChar {
                start: idx,
                end,
                ch: c,
            });
        } else {
            for ch in repl.chars() {
                raw.push(NormChar { start: idx, end, ch });
            }
        }
    }

    let mut out = Vec::with_capacity(raw.len());
    let mut line_begin = 0;
    for i in 0..=raw.len() {
        let is_break = i < raw.len() && matches!(raw[i].ch, '\r' | '\n');
        if is_break || i == raw.len() {
            let mut end = i;
            while end > line_begin && matches!(raw[end - 1].ch, ' ' | '\t') {
                end -= 1;
            }
            out.extend_from_slice(&raw[line_begin..end]);
            if is_break {
                out.push(raw[i]);
            }
            line_begin = i + 1;
        }
    }
    out
}

/// Finds non-overlapping normalized occurrences of `needle` in `text` and returns
/// their original byte ranges (first byte of the first char to last byte of the last).
fn find_normalized_ranges(text: &str, needle: &[char]) -> Vec<(usize, usize)> {
    let hay = normalized_chars(text);
    if needle.is_empty() || needle.len() > hay.len() {
        return Vec::new();
    }
    let last = needle.len() - 1;
    let mut ranges = Vec::new();
    let mut i = 0;
    while i + needle.len() <= hay.len() {
        if hay[i].ch == needle[0]
            && hay[i + last].ch == needle[last]
            && needle
                .iter()
                .enumerate()
                .all(|(k, &c)| hay[i + k].ch == c)
        {
            ranges.push((hay[i].start, hay[i + last].end));
            i += needle.len();
        } else {
            i += 1;
        }
    }
    ranges
}

/// Builds a diagnostic message for an unmatched `old_string`, with hints when the
/// edit appears already applied or similar lines exist.
fn edit_miss_hint(text: &str, old_string: &str, new_string: &str, rel: &str) -> String {
    let base = format!("old_string not found in {rel}");
    let trimmed_new = new_string.trim();
    if !trimmed_new.is_empty()
        && (text.contains(trimmed_new) || text.contains(new_string.trim()))
    {
        return format!("{base} (note: new_string already appears in the file?)");
    }
    if let Some(token) = old_string.split_whitespace().next() {
        let mut lines = Vec::new();
        for (idx, line) in text.lines().enumerate() {
            if line.contains(token) {
                let shown = truncate_to_chars(line.trim_end(), 200);
                lines.push(format!("  {}: {}", idx + 1, shown));
                if lines.len() >= 12 {
                    break;
                }
            }
        }
        if !lines.is_empty() {
            return format!("{base}. Closest lines:\n{}", lines.join("\n"));
        }
    }
    base
}

fn truncate_to_chars(s: &str, max_chars: usize) -> &str {
    match s.char_indices().nth(max_chars) {
        Some((idx, _)) => &s[..idx],
        None => s,
    }
}

/// Computes concise unified diff hunks (3 context lines) plus total `(added, removed)` line counts.
pub fn compute_diff_hunks(file: &str, old: &str, new: &str) -> (Vec<DiffHunk>, usize, usize) {
    if old == new {
        return (Vec::new(), 0, 0);
    }

    let old_lines: Vec<&str> = old.lines().collect();
    let new_lines: Vec<&str> = new.lines().collect();

    // Trim shared prefix and suffix so edits in huge files run in O(changed_region).
    let mut prefix = 0;
    while prefix < old_lines.len()
        && prefix < new_lines.len()
        && old_lines[prefix] == new_lines[prefix]
    {
        prefix += 1;
    }

    let mut old_end = old_lines.len();
    let mut new_end = new_lines.len();
    while old_end > prefix
        && new_end > prefix
        && old_lines[old_end - 1] == new_lines[new_end - 1]
    {
        old_end -= 1;
        new_end -= 1;
    }

    let old_mid = &old_lines[prefix..old_end];
    let new_mid = &new_lines[prefix..new_end];

    let mut ops: Vec<(DiffLineKind, usize, usize, &str)> = Vec::new();
    // Keep prefix lines as context records.
    for (i, line) in old_lines[..prefix].iter().enumerate() {
        ops.push((DiffLineKind::Context, i + 1, i + 1, line));
    }

    let mut added = 0usize;
    let mut removed = 0usize;

    if old_mid.len().saturating_mul(new_mid.len()) <= DIFF_MAX_DP_CELLS {
        let m = old_mid.len();
        let n = new_mid.len();
        let width = n + 1;
        let mut dp = vec![0u32; (m + 1) * width];
        for i in (0..m).rev() {
            for j in (0..n).rev() {
                dp[i * width + j] = if old_mid[i] == new_mid[j] {
                    dp[(i + 1) * width + (j + 1)] + 1
                } else {
                    dp[(i + 1) * width + j].max(dp[i * width + (j + 1)])
                };
            }
        }
        let mut i = 0;
        let mut j = 0;
        while i < m && j < n {
            if old_mid[i] == new_mid[j] {
                ops.push((
                    DiffLineKind::Context,
                    prefix + i + 1,
                    prefix + j + 1,
                    old_mid[i],
                ));
                i += 1;
                j += 1;
            } else if dp[(i + 1) * width + j] >= dp[i * width + (j + 1)] {
                ops.push((
                    DiffLineKind::Remove,
                    prefix + i + 1,
                    prefix + j + 1,
                    old_mid[i],
                ));
                removed += 1;
                i += 1;
            } else {
                ops.push((
                    DiffLineKind::Add,
                    prefix + i + 1,
                    prefix + j + 1,
                    new_mid[j],
                ));
                added += 1;
                j += 1;
            }
        }
        while i < m {
            ops.push((
                DiffLineKind::Remove,
                prefix + i + 1,
                prefix + j + 1,
                old_mid[i],
            ));
            removed += 1;
            i += 1;
        }
        while j < n {
            ops.push((
                DiffLineKind::Add,
                prefix + i + 1,
                prefix + j + 1,
                new_mid[j],
            ));
            added += 1;
            j += 1;
        }
    } else {
        for (i, line) in old_mid.iter().enumerate() {
            ops.push((DiffLineKind::Remove, prefix + i + 1, prefix + 1, line));
            removed += 1;
        }
        for (j, line) in new_mid.iter().enumerate() {
            ops.push((DiffLineKind::Add, old_end + 1, prefix + j + 1, line));
            added += 1;
        }
    }

    // Keep suffix lines as context records.
    for k in 0..(old_lines.len() - old_end) {
        ops.push((
            DiffLineKind::Context,
            old_end + k + 1,
            new_end + k + 1,
            old_lines[old_end + k],
        ));
    }

    // Collect indices of non-context ops and expand by DIFF_CONTEXT_LINES.
    let changed: Vec<usize> = ops
        .iter()
        .enumerate()
        .filter(|(_, (kind, _, _, _))| *kind != DiffLineKind::Context)
        .map(|(idx, _)| idx)
        .collect();

    if changed.is_empty() {
        return (Vec::new(), 0, 0);
    }

    let mut ranges: Vec<(usize, usize)> = Vec::new();
    for idx in changed {
        let start = idx.saturating_sub(DIFF_CONTEXT_LINES);
        let end = (idx + DIFF_CONTEXT_LINES + 1).min(ops.len());
        if let Some(last) = ranges.last_mut() {
            if start <= last.1 {
                last.1 = last.1.max(end);
                continue;
            }
        }
        ranges.push((start, end));
    }

    let hunks = ranges
        .into_iter()
        .map(|(start, end)| {
            let slice = &ops[start..end];
            let old_start = slice.first().map(|o| o.1).unwrap_or(1);
            let new_start = slice.first().map(|o| o.2).unwrap_or(1);
            let lines = slice
                .iter()
                .map(|(kind, _, _, text)| DiffLine {
                    kind: *kind,
                    text: (*text).to_string(),
                })
                .collect();
            DiffHunk {
                file: file.to_string(),
                old_start,
                new_start,
                lines,
            }
        })
        .collect();

    (hunks, added, removed)
}

fn truncate_line_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let byte_end = s
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or_else(|| floor_char_boundary(s, s.len()));
    format!("{}... [line truncated]", &s[..byte_end])
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ctx(label: &str) -> ToolContext {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("apsis-fs-{label}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        ToolContext {
            workspace: dir.clone(),
            session_dir: dir.join("session"),
            seq: 1,
            read_default_lines: 300,
            read_max_bytes: 24_576,
            spill_max_bytes: 12_288,
            bash_timeout_ms: 5_000,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn read_supports_offset_limit_line_truncation_byte_cap_and_dirs() {
        let mut ctx = temp_ctx("read");
        let content = (1..=10).map(|i| format!("line-{i}\n")).collect::<String>();
        fs::write(ctx.workspace.join("sample.txt"), content).unwrap();

        let out = read_file(&json!({"path": "sample.txt", "offset": 3, "limit": 3}), &ctx);
        assert!(!out.is_error);
        assert!(out.content.contains("3: line-3"));
        assert!(out.content.contains("5: line-5"));
        assert!(!out.content.contains("6: line-6"));
        assert!(out.content.contains("Showing lines 3-5 of 10. Use offset=6 to continue."));

        // Long line truncation at 2000 chars.
        fs::write(ctx.workspace.join("wide.txt"), format!("{}\n", "a".repeat(2500))).unwrap();
        let wide = read_file(&json!({"path": "wide.txt"}), &ctx);
        assert!(wide.content.contains("[line truncated]"));
        assert!(wide.content.len() < 2100);

        // Byte cap truncation.
        ctx.read_max_bytes = 25;
        let capped = read_file(&json!({"path": "sample.txt"}), &ctx);
        assert!(capped.content.contains("Use offset="));

        // Directory listing.
        ctx.read_max_bytes = 24_576;
        fs::create_dir_all(ctx.workspace.join("subdir")).unwrap();
        let dir_out = read_file(&json!({"path": "."}), &ctx);
        assert!(!dir_out.is_error);
        assert!(dir_out.content.contains("subdir/"));
        assert!(dir_out.content.contains("sample.txt"));

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn write_creates_parents_snapshots_and_diffs() {
        let ctx = temp_ctx("write");
        let res = write_file(&json!({"path": "a/b/c.txt", "content": "one\ntwo\n"}), &ctx);
        assert!(!res.is_error);
        assert_eq!(res.snapshots.len(), 1);
        assert!(!res.snapshots[0].existed);
        assert_eq!(res.meta.added_lines, 2);
        assert_eq!(res.meta.removed_lines, 0);
        assert_eq!(res.meta.diffs.len(), 1);

        let res2 = write_file(&json!({"path": "a/b/c.txt", "content": "one\nTHREE\n"}), &ctx);
        assert!(!res2.is_error);
        assert!(res2.snapshots[0].existed);
        assert_eq!(res2.snapshots[0].content.as_deref(), Some(&b"one\ntwo\n"[..]));
        assert_eq!(res2.meta.added_lines, 1);
        assert_eq!(res2.meta.removed_lines, 1);

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn edit_checks_uniqueness_replace_all_and_emits_diff() {
        let ctx = temp_ctx("edit");
        let file = ctx.workspace.join("code.rs");
        fs::write(&file, "fn f() {\n    let x = 1;\n    let y = 1;\n    let z = 2;\n}\n").unwrap();

        // Empty old_string rejected.
        assert!(edit_file(&json!({"path": "code.rs", "old_string": "", "new_string": "a"}), &ctx).is_error);
        // No-op rejected.
        assert!(edit_file(&json!({"path": "code.rs", "old_string": "let x = 1;", "new_string": "let x = 1;"}), &ctx).is_error);

        // Ambiguous match reports line numbers.
        let amb = edit_file(&json!({"path": "code.rs", "old_string": "= 1;", "new_string": "= 9;"}), &ctx);
        assert!(amb.is_error);
        assert!(amb.content.contains("2, 3"));

        // Unique match succeeds with snapshot and diff.
        let ok = edit_file(&json!({"path": "code.rs", "old_string": "let x = 1;", "new_string": "let x = 42;"}), &ctx);
        assert!(!ok.is_error);
        assert_eq!(ok.meta.added_lines, 1);
        assert_eq!(ok.meta.removed_lines, 1);
        assert_eq!(ok.snapshots.len(), 1);
        assert!(!ok.meta.diffs.is_empty());

        // replace_all replaces all matches.
        let all = edit_file(
            &json!({"path": "code.rs", "old_string": "let ", "new_string": "const ", "replace_all": true}),
            &ctx,
        );
        assert!(!all.is_error);
        assert_eq!(fs::read_to_string(&file).unwrap().matches("const ").count(), 3);

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn edit_exact_replacement_regression() {
        let ctx = temp_ctx("edit-exact");
        let file = ctx.workspace.join("sample.txt");
        let original = "alpha\nbeta\ngamma\n";
        fs::write(&file, original).unwrap();

        let out = edit_file(
            &json!({"path": "sample.txt", "old_string": "beta", "new_string": "BETA"}),
            &ctx,
        );
        assert!(!out.is_error);
        assert_eq!(out.content, "Edited sample.txt (1 replacement(s), +1/-1).");
        assert_eq!(fs::read_to_string(&file).unwrap(), "alpha\nBETA\ngamma\n");
        assert_eq!(out.snapshots.len(), 1);
        assert_eq!(out.snapshots[0].content.as_deref(), Some(original.as_bytes()));
        assert!(!out.meta.diffs.is_empty());
        assert_eq!(out.meta.added_lines, 1);
        assert_eq!(out.meta.removed_lines, 1);

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn edit_typography_whitespace_and_ellipsis_normalization() {
        let ctx = temp_ctx("edit-typo");
        let file = ctx.workspace.join("typo.txt");
        let original = "say \u{201C}hello\u{201D}\u{00A0}\u{2014} world  \nit\u{2019}s \u{00AB}fine\u{00BB}\u{202F}\u{2212} ok\u{2026}\t\n";
        fs::write(&file, original).unwrap();

        let out = edit_file(
            &json!({"path": "typo.txt", "old_string": "say \"hello\" - world", "new_string": "say \"hello\" - WORLD"}),
            &ctx,
        );
        assert!(!out.is_error, "{}", out.content);
        // Trailing spaces of the line lie outside the matched range and are preserved.
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "say \"hello\" - WORLD  \nit\u{2019}s \u{00AB}fine\u{00BB}\u{202F}\u{2212} ok\u{2026}\t\n"
        );
        assert_eq!(out.snapshots[0].content.as_deref(), Some(original.as_bytes()));
        assert!(!out.meta.diffs.is_empty());

        let out2 = edit_file(
            &json!({"path": "typo.txt", "old_string": "it's \"fine\" - ok...", "new_string": "it's \"great\" - ok..."}),
            &ctx,
        );
        assert!(!out2.is_error, "{}", out2.content);
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "say \"hello\" - WORLD  \nit's \"great\" - ok...\t\n"
        );

        // Pure typographic normalization counts as "no change".
        fs::write(&file, "\u{201C}hi\u{201D}\n").unwrap();
        let noop = edit_file(
            &json!({"path": "typo.txt", "old_string": "\"hi\"", "new_string": "\u{201C}hi\u{201D}"}),
            &ctx,
        );
        assert!(noop.is_error);
        assert!(noop.content.contains("no change"));

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn edit_crlf_preserved_with_lf_old_and_new_strings() {
        let ctx = temp_ctx("edit-crlf");
        let file = ctx.workspace.join("crlf.txt");
        let original = b"first line\r\nold value\r\nlast line\r\n".to_vec();
        fs::write(&file, &original).unwrap();

        let out = edit_file(
            &json!({"path": "crlf.txt", "old_string": "old value", "new_string": "new\nvalue"}),
            &ctx,
        );
        assert!(!out.is_error, "{}", out.content);
        let bytes = fs::read(&file).unwrap();
        assert_eq!(bytes, b"first line\r\nnew\r\nvalue\r\nlast line\r\n");
        assert!(!String::from_utf8_lossy(&bytes).contains("\r\r\n"));
        assert_eq!(bytes.iter().filter(|&&b| b == b'\n').count(), bytes.iter().filter(|&&b| b == b'\r').count());
        assert_eq!(out.snapshots[0].content.as_deref(), Some(original.as_slice()));
        assert!(!out.meta.diffs.is_empty());

        // Normalized (trailing whitespace) match in a CRLF file also keeps CRLF.
        fs::write(&file, b"a\r\nfoo \r\nb\r\n").unwrap();
        let out3 = edit_file(
            &json!({"path": "crlf.txt", "old_string": "a\nfoo\nb", "new_string": "a\nbar\nb"}),
            &ctx,
        );
        assert!(!out3.is_error, "{}", out3.content);
        let bytes3 = fs::read(&file).unwrap();
        assert_eq!(bytes3, b"a\r\nbar\r\nb\r\n");
        assert!(!String::from_utf8_lossy(&bytes3).contains("\r\r\n"));
        assert_eq!(bytes3.iter().filter(|&&b| b == b'\n').count(), bytes3.iter().filter(|&&b| b == b'\r').count());

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn edit_replace_all_after_normalization_and_ambiguity() {
        let ctx = temp_ctx("edit-all");
        let file = ctx.workspace.join("quotes.txt");
        fs::write(&file, "\u{201C}a\u{201D}\u{00A0}\u{2014} one  \n\u{201C}a\u{201D}\u{00A0}\u{2014} two\n").unwrap();

        let amb = edit_file(
            &json!({"path": "quotes.txt", "old_string": "\"a\" - ", "new_string": "[a]: "}),
            &ctx,
        );
        assert!(amb.is_error);
        assert!(amb.content.contains("lines: 1, 2"), "{}", amb.content);

        let all = edit_file(
            &json!({"path": "quotes.txt", "old_string": "\"a\" - ", "new_string": "[a]: ", "replace_all": true}),
            &ctx,
        );
        assert!(!all.is_error, "{}", all.content);
        assert!(all.content.contains("2 replacement(s)"), "{}", all.content);
        assert_eq!(fs::read_to_string(&file).unwrap(), "[a]:  one  \n[a]:  two\n");

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn edit_miss_hint_already_applied() {
        let ctx = temp_ctx("edit-hint-done");
        fs::write(ctx.workspace.join("code.rs"), "let x = 42;\n").unwrap();

        let out = edit_file(
            &json!({"path": "code.rs", "old_string": "let y = 1;", "new_string": "let x = 42;"}),
            &ctx,
        );
        assert!(out.is_error);
        assert!(out.content.contains("already appears"), "{}", out.content);
        assert!(out.content.contains("old_string not found in code.rs"), "{}", out.content);

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn edit_miss_hint_closest_lines_handles_utf8() {
        let ctx = temp_ctx("edit-hint-lines");
        let long_line = format!("  значение: {}", "ж".repeat(250));
        fs::write(
            ctx.workspace.join("text.txt"),
            format!("before\n{long_line}\nafter\n"),
        )
        .unwrap();

        let out = edit_file(
            &json!({"path": "text.txt", "old_string": "значение missing", "new_string": "other"}),
            &ctx,
        );
        assert!(out.is_error);
        assert!(out.content.contains("Closest lines:"), "{}", out.content);
        assert!(out.content.contains("  2: "), "{}", out.content);
        // Truncated on a char boundary to <= 200 chars (plus line-number prefix).
        let hint_line = out
            .content
            .lines()
            .find(|l| l.starts_with("  2: "))
            .unwrap();
        assert!(hint_line[5..].chars().count() <= 200);

        let _ = fs::remove_dir_all(&ctx.workspace);
    }
}

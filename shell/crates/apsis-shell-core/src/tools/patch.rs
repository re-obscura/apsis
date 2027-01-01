//! Codex/DSH multi-file patch tool with 4-pass progressive fuzzy matching
//! and atomic per-file hunk resolution.

use crate::tools::fs::{compute_diff_hunks, display_rel_path, resolve_path};
use crate::tools::{ToolContext, ToolOutput};
use crate::types::FileSnapshot;
use serde_json::Value;
use std::fs;

#[derive(Debug, Clone)]
enum FilePatchOp {
    Add {
        path: String,
        content: String,
    },
    Delete {
        path: String,
    },
    Update {
        path: String,
        move_to: Option<String>,
        hunks: Vec<PatchHunk>,
    },
}

#[derive(Debug, Clone)]
struct PatchHunk {
    old_lines: Vec<String>,
    new_lines: Vec<String>,
    is_eof: bool,
}

/// Applies a Codex/DSH multi-file patch (`*** Begin Patch` ... `*** End Patch`).
pub fn apply_patch(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(raw) = args["diff"].as_str().or_else(|| args["patch"].as_str()) else {
        return ToolOutput::err("missing required string parameter 'diff'");
    };

    let ops = match parse_patch(raw) {
        Ok(ops) => ops,
        Err(e) => return ToolOutput::err(format!("invalid patch: {e}")),
    };
    if ops.is_empty() {
        return ToolOutput::err("patch contains no file operations");
    }

    let mut summary_lines = Vec::new();
    let mut diffs = Vec::new();
    let mut snapshots = Vec::new();
    let mut total_added = 0usize;
    let mut total_removed = 0usize;

    for op in ops {
        match op {
            FilePatchOp::Add { path, content } => {
                let target = resolve_path(&ctx.workspace, &path);
                let existed = target.exists();
                let old_bytes = if existed && target.is_file() {
                    fs::read(&target).ok()
                } else {
                    None
                };
                if let Some(parent) = target.parent() {
                    if !parent.as_os_str().is_empty() {
                        if let Err(e) = fs::create_dir_all(parent) {
                            return ToolOutput::err(format!(
                                "failed to create parent dir for {path}: {e}"
                            ));
                        }
                    }
                }
                if let Err(e) = fs::write(&target, content.as_bytes()) {
                    return ToolOutput::err(format!("failed to add file {path}: {e}"));
                }
                let rel = display_rel_path(&ctx.workspace, &target);
                let old_text = old_bytes
                    .as_deref()
                    .map(|b| String::from_utf8_lossy(b).into_owned())
                    .unwrap_or_default();
                let (hunks, added, removed) = compute_diff_hunks(&rel, &old_text, &content);
                diffs.extend(hunks);
                total_added += added;
                total_removed += removed;
                snapshots.push(FileSnapshot {
                    path: target,
                    existed,
                    content: old_bytes,
                });
                summary_lines.push(format!("A {rel} (+{added}/-{removed})"));
            }
            FilePatchOp::Delete { path } => {
                let target = resolve_path(&ctx.workspace, &path);
                let old_bytes = match fs::read(&target) {
                    Ok(b) => b,
                    Err(e) => return ToolOutput::err(format!("failed to read {path} for delete: {e}")),
                };
                if let Err(e) = fs::remove_file(&target) {
                    return ToolOutput::err(format!("failed to delete file {path}: {e}"));
                }
                let rel = display_rel_path(&ctx.workspace, &target);
                let old_text = String::from_utf8_lossy(&old_bytes).into_owned();
                let (hunks, added, removed) = compute_diff_hunks(&rel, &old_text, "");
                diffs.extend(hunks);
                total_added += added;
                total_removed += removed;
                snapshots.push(FileSnapshot {
                    path: target,
                    existed: true,
                    content: Some(old_bytes),
                });
                summary_lines.push(format!("D {rel} (+{added}/-{removed})"));
            }
            FilePatchOp::Update {
                path,
                move_to,
                hunks,
            } => {
                let src = resolve_path(&ctx.workspace, &path);
                let old_bytes = match fs::read(&src) {
                    Ok(b) => b,
                    Err(e) => return ToolOutput::err(format!("failed to read {path}: {e}")),
                };
                let old_text = match String::from_utf8(old_bytes.clone()) {
                    Ok(s) => s,
                    Err(_) => return ToolOutput::err(format!("file is not valid UTF-8: {path}")),
                };

                // Atomic per file: resolve EVERY hunk against original text before mutating.
                let new_text = match apply_hunks_atomic(&old_text, &hunks, &path) {
                    Ok(s) => s,
                    Err(e) => return ToolOutput::err(e),
                };

                let dst = move_to
                    .as_deref()
                    .map(|p| resolve_path(&ctx.workspace, p))
                    .unwrap_or_else(|| src.clone());

                if dst != src {
                    let dst_existed = dst.exists();
                    let dst_old = if dst_existed && dst.is_file() {
                        fs::read(&dst).ok()
                    } else {
                        None
                    };
                    if let Some(parent) = dst.parent() {
                        if !parent.as_os_str().is_empty() {
                            if let Err(e) = fs::create_dir_all(parent) {
                                return ToolOutput::err(format!(
                                    "failed to create parent dir for {}: {e}",
                                    dst.display()
                                ));
                            }
                        }
                    }
                    if let Err(e) = fs::write(&dst, new_text.as_bytes()) {
                        return ToolOutput::err(format!("failed to write {}: {e}", dst.display()));
                    }
                    if let Err(e) = fs::remove_file(&src) {
                        return ToolOutput::err(format!("failed to remove moved source {path}: {e}"));
                    }
                    snapshots.push(FileSnapshot {
                        path: src.clone(),
                        existed: true,
                        content: Some(old_bytes),
                    });
                    snapshots.push(FileSnapshot {
                        path: dst.clone(),
                        existed: dst_existed,
                        content: dst_old,
                    });
                } else {
                    if let Err(e) = fs::write(&src, new_text.as_bytes()) {
                        return ToolOutput::err(format!("failed to write {path}: {e}"));
                    }
                    snapshots.push(FileSnapshot {
                        path: src.clone(),
                        existed: true,
                        content: Some(old_bytes),
                    });
                }

                let rel = display_rel_path(&ctx.workspace, &dst);
                let (diff_hunks, added, removed) = compute_diff_hunks(&rel, &old_text, &new_text);
                diffs.extend(diff_hunks);
                total_added += added;
                total_removed += removed;
                if dst != src {
                    let old_rel = display_rel_path(&ctx.workspace, &src);
                    summary_lines.push(format!("R {old_rel} -> {rel} (+{added}/-{removed})"));
                } else {
                    summary_lines.push(format!("M {rel} (+{added}/-{removed})"));
                }
            }
        }
    }

    let mut out = ToolOutput::ok(format!(
        "Applied patch ({} file(s), +{total_added}/-{total_removed}):\n{}",
        summary_lines.len(),
        summary_lines.join("\n")
    ));
    out.meta.diffs = diffs;
    out.meta.added_lines = total_added;
    out.meta.removed_lines = total_removed;
    out.snapshots = snapshots;
    out
}

fn parse_patch(raw: &str) -> Result<Vec<FilePatchOp>, String> {
    let lines: Vec<&str> = raw.lines().collect();
    let Some(begin_idx) = lines.iter().position(|l| l.trim() == "*** Begin Patch") else {
        return Err("missing '*** Begin Patch' marker".to_string());
    };
    let Some(end_idx) = lines[begin_idx + 1..]
        .iter()
        .position(|l| l.trim() == "*** End Patch")
        .map(|rel| begin_idx + 1 + rel)
    else {
        return Err("missing '*** End Patch' marker".to_string());
    };

    let body = &lines[begin_idx + 1..end_idx];
    let mut ops = Vec::new();
    let mut i = 0;

    while i < body.len() {
        let line = body[i];
        let trimmed = line.trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("*** Add File:") {
            let path = rest.trim().to_string();
            if path.is_empty() {
                return Err("empty path in '*** Add File:'".to_string());
            }
            i += 1;
            let mut added_lines = Vec::new();
            while i < body.len() && !is_file_header(body[i]) {
                let l = body[i];
                if let Some(content) = l.strip_prefix('+') {
                    added_lines.push(content);
                } else {
                    return Err(format!("expected '+' line in Add File '{path}', got: {l}"));
                }
                i += 1;
            }
            let mut content = added_lines.join("\n");
            if !added_lines.is_empty() {
                content.push('\n');
            }
            ops.push(FilePatchOp::Add { path, content });
        } else if let Some(rest) = trimmed.strip_prefix("*** Delete File:") {
            let path = rest.trim().to_string();
            if path.is_empty() {
                return Err("empty path in '*** Delete File:'".to_string());
            }
            i += 1;
            ops.push(FilePatchOp::Delete { path });
        } else if let Some(rest) = trimmed.strip_prefix("*** Update File:") {
            let path = rest.trim().to_string();
            if path.is_empty() {
                return Err("empty path in '*** Update File:'".to_string());
            }
            i += 1;
            let mut move_to = None;
            if i < body.len() {
                if let Some(dest) = body[i].trim().strip_prefix("*** Move to:") {
                    let d = dest.trim();
                    if d.is_empty() {
                        return Err(format!("empty path in '*** Move to:' for '{path}'"));
                    }
                    move_to = Some(d.to_string());
                    i += 1;
                }
            }

            let mut hunks = Vec::new();
            let mut cur_old: Vec<String> = Vec::new();
            let mut cur_new: Vec<String> = Vec::new();
            let mut cur_eof = false;
            let mut in_hunk = false;

            while i < body.len() && !is_file_header(body[i]) {
                let l = body[i];
                if l.starts_with("@@") {
                    if in_hunk && (!cur_old.is_empty() || !cur_new.is_empty()) {
                        hunks.push(PatchHunk {
                            old_lines: std::mem::take(&mut cur_old),
                            new_lines: std::mem::take(&mut cur_new),
                            is_eof: std::mem::take(&mut cur_eof),
                        });
                    }
                    in_hunk = true;
                } else if l.trim() == "*** End of File" {
                    cur_eof = true;
                } else if let Some(ctx_line) = l.strip_prefix(' ') {
                    in_hunk = true;
                    cur_old.push(ctx_line.to_string());
                    cur_new.push(ctx_line.to_string());
                } else if let Some(rem_line) = l.strip_prefix('-') {
                    in_hunk = true;
                    cur_old.push(rem_line.to_string());
                } else if let Some(add_line) = l.strip_prefix('+') {
                    in_hunk = true;
                    cur_new.push(add_line.to_string());
                } else if l.is_empty() && in_hunk {
                    // Treat a bare empty line inside a hunk as an empty context line.
                    cur_old.push(String::new());
                    cur_new.push(String::new());
                } else {
                    return Err(format!(
                        "unexpected line inside Update File '{path}': {l}"
                    ));
                }
                i += 1;
            }

            if in_hunk && (!cur_old.is_empty() || !cur_new.is_empty()) {
                hunks.push(PatchHunk {
                    old_lines: cur_old,
                    new_lines: cur_new,
                    is_eof: cur_eof,
                });
            }

            if hunks.is_empty() && move_to.is_none() {
                return Err(format!("Update File '{path}' has no hunks"));
            }
            ops.push(FilePatchOp::Update {
                path,
                move_to,
                hunks,
            });
        } else {
            return Err(format!("unexpected directive: {line}"));
        }
    }

    Ok(ops)
}

fn is_file_header(line: &str) -> bool {
    let t = line.trim();
    t.starts_with("*** Add File:")
        || t.starts_with("*** Update File:")
        || t.starts_with("*** Delete File:")
}

/// Resolves all hunks against `old_text` before applying them in reverse offset order.
fn apply_hunks_atomic(old_text: &str, hunks: &[PatchHunk], file_label: &str) -> Result<String, String> {
    let had_trailing_newline = old_text.ends_with('\n');
    let use_crlf = old_text.contains("\r\n");
    let mut lines: Vec<String> = old_text.lines().map(ToOwned::to_owned).collect();

    // Resolve every hunk against the original snapshot first.
    let mut resolved: Vec<(usize, usize, &[String])> = Vec::with_capacity(hunks.len());
    let mut cursor = 0usize;

    for (h_idx, hunk) in hunks.iter().enumerate() {
        let pos = match_hunk_4pass(&lines, &hunk.old_lines, cursor, hunk.is_eof).ok_or_else(|| {
            format!(
                "failed to match hunk {} in {file_label} (atomic abort: file unchanged)",
                h_idx + 1
            )
        })?;
        let end = pos + hunk.old_lines.len();
        resolved.push((pos, end, &hunk.new_lines));
        cursor = end;
    }

    // Check for overlaps (possible if a later hunk wrapped around to before an earlier hunk).
    let mut order: Vec<usize> = (0..resolved.len()).collect();
    order.sort_by_key(|&i| (resolved[i].0, resolved[i].1));
    for w in order.windows(2) {
        let a = resolved[w[0]];
        let b = resolved[w[1]];
        if b.0 < a.1 {
            return Err(format!(
                "overlapping hunks in {file_label} (atomic abort: file unchanged)"
            ));
        }
    }

    // Apply in strictly descending offset order so earlier indices stay valid.
    for &idx in order.iter().rev() {
        let (start, end, replacement) = resolved[idx];
        lines.splice(start..end, replacement.iter().cloned());
    }

    let sep = if use_crlf { "\r\n" } else { "\n" };
    let mut out = lines.join(sep);
    if !lines.is_empty() && had_trailing_newline {
        out.push_str(sep);
    }
    Ok(out)
}

/// 4-pass progressive fuzzy hunk matcher:
/// 1. Exact line equality
/// 2. Trim trailing Unicode whitespace
/// 3. Trim leading and trailing Unicode whitespace
/// 4. Normalize Unicode punctuation + trim whitespace
fn match_hunk_4pass(
    haystack: &[String],
    needle: &[String],
    start_hint: usize,
    is_eof: bool,
) -> Option<usize> {
    if needle.is_empty() {
        return Some(if is_eof {
            haystack.len()
        } else {
            start_hint.min(haystack.len())
        });
    }
    if needle.len() > haystack.len() {
        return None;
    }

    let max_start = haystack.len() - needle.len();
    for pass in 0..4u8 {
        if is_eof {
            if slice_matches(haystack, needle, max_start, pass) {
                return Some(max_start);
            }
        }
        let hint = start_hint.min(max_start);
        for pos in hint..=max_start {
            if slice_matches(haystack, needle, pos, pass) {
                return Some(pos);
            }
        }
        for pos in 0..hint {
            if slice_matches(haystack, needle, pos, pass) {
                return Some(pos);
            }
        }
    }
    None
}

fn slice_matches(haystack: &[String], needle: &[String], start: usize, pass: u8) -> bool {
    for (i, pat) in needle.iter().enumerate() {
        if !lines_equal_pass(&haystack[start + i], pat, pass) {
            return false;
        }
    }
    true
}

fn lines_equal_pass(a: &str, b: &str, pass: u8) -> bool {
    match pass {
        0 => a == b,
        1 => a.trim_end() == b.trim_end(),
        2 => a.trim() == b.trim(),
        _ => normalize_unicode_punct(a.trim()) == normalize_unicode_punct(b.trim()),
    }
}

fn normalize_unicode_punct(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\u{2018}' | '\u{2019}' | '\u{201A}' | '\u{201B}' => out.push('\''),
            '\u{201C}' | '\u{201D}' | '\u{201E}' | '\u{201F}' => out.push('"'),
            '\u{2010}'..='\u{2015}' | '\u{2212}' => out.push('-'),
            '\u{00A0}' | '\u{2002}'..='\u{200B}' | '\u{202F}' | '\u{205F}' | '\u{3000}' => {
                out.push(' ')
            }
            other => out.push(other),
        }
    }
    out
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
        let dir = std::env::temp_dir().join(format!("apsis-patch-{label}-{}-{nanos}", std::process::id()));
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
    fn multi_file_add_update_move_and_delete() {
        let ctx = temp_ctx("multi");
        fs::write(ctx.workspace.join("old.rs"), "fn a() {\n    1\n}\n").unwrap();
        fs::write(ctx.workspace.join("bye.txt"), "remove me\n").unwrap();

        let patch = "\
*** Begin Patch
*** Add File: new.txt
+hello
+world
*** Update File: old.rs
*** Move to: moved.rs
@@
 fn a() {
-    1
+    42
 }
*** Delete File: bye.txt
*** End Patch";

        let res = apply_patch(&json!({"diff": patch}), &ctx);
        assert!(!res.is_error, "patch err: {}", res.content);
        assert_eq!(fs::read_to_string(ctx.workspace.join("new.txt")).unwrap(), "hello\nworld\n");
        assert!(!ctx.workspace.join("old.rs").exists());
        assert_eq!(fs::read_to_string(ctx.workspace.join("moved.rs")).unwrap(), "fn a() {\n    42\n}\n");
        assert!(!ctx.workspace.join("bye.txt").exists());
        assert!(res.snapshots.len() >= 3);
        assert!(!res.meta.diffs.is_empty());

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn four_pass_fuzzy_matching_handles_whitespace_and_unicode_punct() {
        let ctx = temp_ctx("fuzzy");
        // Line 1: trailing spaces (pass 2)
        // Line 2: leading indentation diff (pass 3)
        // Line 3: curly quotes, em-dash, NBSP (pass 4)
        let original = "let a = 1;   \n    let b = 2;\nlet s = \u{201C}hi\u{201D}\u{00A0}\u{2014}\u{00A0}\u{2018}ok\u{2019};\n";
        fs::write(ctx.workspace.join("fuzzy.rs"), original).unwrap();

        let patch = "\
*** Begin Patch
*** Update File: fuzzy.rs
@@
 let a = 1;
 let b = 2;
-let s = \"hi\" - 'ok';
+let s = \"FIXED\";
*** End Patch";

        let res = apply_patch(&json!({"diff": patch}), &ctx);
        assert!(!res.is_error, "fuzzy patch err: {}", res.content);
        let updated = fs::read_to_string(ctx.workspace.join("fuzzy.rs")).unwrap();
        assert!(updated.contains("let s = \"FIXED\";"));

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn atomic_failure_leaves_file_untouched_when_second_hunk_fails() {
        let ctx = temp_ctx("atomic");
        let original = "line1\nline2\nline3\nline4\n";
        fs::write(ctx.workspace.join("atom.txt"), original).unwrap();

        let patch = "\
*** Begin Patch
*** Update File: atom.txt
@@
-line1
+LINE_ONE
@@
-nonexistent_line
+NEVER_APPLIED
*** End Patch";

        let res = apply_patch(&json!({"diff": patch}), &ctx);
        assert!(res.is_error);
        assert!(res.content.contains("atomic abort"));
        assert_eq!(fs::read_to_string(ctx.workspace.join("atom.txt")).unwrap(), original);

        let _ = fs::remove_dir_all(&ctx.workspace);
    }
}

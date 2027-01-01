//! Unified file/content search tool backed directly by ripgrep (`rg`).

use crate::spill::floor_char_boundary;
use crate::tools::fs::{display_rel_path, resolve_path};
use crate::tools::{ToolContext, ToolOutput};
use serde_json::Value;
use std::path::Path;
use std::process::Command;

const DEFAULT_GLOB_MAX: usize = 100;
const DEFAULT_GREP_MAX: usize = 200;
const GREP_LINE_MAX_CHARS: usize = 300;

/// Executes `search(mode|kind: "grep"|"glob", pattern, path?, include|glob?, max_results?)`.
pub fn search(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let mode = args["mode"]
        .as_str()
        .or_else(|| args["kind"].as_str())
        .unwrap_or("grep");
    let Some(pattern) = args["pattern"].as_str() else {
        return ToolOutput::err("missing required string parameter 'pattern'");
    };
    if pattern.is_empty() {
        return ToolOutput::err("parameter 'pattern' must not be empty");
    }

    let search_path = match args["path"].as_str() {
        Some(p) if !p.is_empty() => resolve_path(&ctx.workspace, p),
        _ => ctx.workspace.clone(),
    };
    if !search_path.exists() {
        return ToolOutput::err(format!("search path does not exist: {}", search_path.display()));
    }

    match mode {
        "glob" => {
            let max_results = args["max_results"]
                .as_u64()
                .map(|v| v as usize)
                .unwrap_or(DEFAULT_GLOB_MAX)
                .max(1);
            run_glob(pattern, &search_path, &ctx.workspace, max_results)
        }
        "grep" => {
            let include = args["include"]
                .as_str()
                .or_else(|| args["glob"].as_str())
                .filter(|s| !s.is_empty());
            let max_results = args["max_results"]
                .as_u64()
                .map(|v| v as usize)
                .unwrap_or(DEFAULT_GREP_MAX)
                .max(1);
            run_grep(pattern, &search_path, &ctx.workspace, include, max_results)
        }
        other => ToolOutput::err(format!(
            "invalid search mode '{other}' (expected 'grep' or 'glob')"
        )),
    }
}

fn run_glob(pattern: &str, search_path: &Path, workspace: &Path, max_results: usize) -> ToolOutput {
    let output = Command::new("rg")
        .args([
            "--files",
            "--hidden",
            "--glob",
            "!.git/**",
            "--glob",
            pattern,
        ])
        .arg(search_path)
        .output();

    let output = match output {
        Ok(o) => o,
        Err(e) => return ToolOutput::err(format!("failed to execute rg: {e}")),
    };

    match output.status.code() {
        Some(0) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut lines: Vec<String> = stdout
                .lines()
                .map(|l| display_rel_path(workspace, Path::new(l)))
                .collect();
            let total = lines.len();
            let truncated = total > max_results;
            if truncated {
                lines.truncate(max_results);
            }
            if lines.is_empty() {
                return ToolOutput::ok("No files matched.");
            }
            let mut text = lines.join("\n");
            if truncated {
                text.push_str(&format!(
                    "\n(Showing {max_results} of {total} matched files. Narrow 'pattern' or increase 'max_results'.)"
                ));
            }
            ToolOutput::ok(text)
        }
        Some(1) => ToolOutput::ok("No files matched."),
        _ => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            ToolOutput::err(format!("rg glob failed: {}", stderr.trim()))
        }
    }
}

fn run_grep(
    pattern: &str,
    search_path: &Path,
    workspace: &Path,
    include: Option<&str>,
    max_results: usize,
) -> ToolOutput {
    let mut cmd = Command::new("rg");
    cmd.args([
        "--line-number",
        "--with-filename",
        "--no-heading",
        "--color=never",
    ]);
    if let Some(glob) = include {
        cmd.args(["--glob", glob]);
    }
    cmd.arg("--").arg(pattern).arg(search_path);

    let output = match cmd.output() {
        Ok(o) => o,
        Err(e) => return ToolOutput::err(format!("failed to execute rg: {e}")),
    };

    match output.status.code() {
        Some(0) => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let mut total = 0usize;
            let mut lines = Vec::new();
            for raw_line in stdout.lines() {
                total += 1;
                if lines.len() < max_results {
                    let formatted = format_grep_line(raw_line, workspace);
                    lines.push(truncate_chars(&formatted, GREP_LINE_MAX_CHARS));
                }
            }
            if lines.is_empty() {
                return ToolOutput::ok("No matches found.");
            }
            let mut text = lines.join("\n");
            if total > max_results {
                text.push_str(&format!(
                    "\n(Showing {max_results} of {total} matches. Narrow 'pattern'/'include' or increase 'max_results'.)"
                ));
            }
            ToolOutput::ok(text)
        }
        Some(1) => ToolOutput::ok("No matches found."),
        _ => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            ToolOutput::err(format!("rg grep failed: {}", stderr.trim()))
        }
    }
}

fn format_grep_line(line: &str, workspace: &Path) -> String {
    if let Some((path, rest)) = line.split_once(':') {
        let rel = display_rel_path(workspace, Path::new(path));
        format!("{rel}:{rest}")
    } else {
        line.to_string()
    }
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    if s.chars().count() <= max_chars {
        return s.to_string();
    }
    let byte_end = s
        .char_indices()
        .nth(max_chars)
        .map(|(i, _)| i)
        .unwrap_or_else(|| floor_char_boundary(s, s.len()));
    format!("{}...", &s[..byte_end])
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
        let dir = std::env::temp_dir().join(format!("apsis-search-{label}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(dir.join("src")).unwrap();
        std::fs::write(dir.join("src/a.rs"), "pub fn alpha() {}\npub fn beta() {}\n").unwrap();
        std::fs::write(dir.join("src/b.txt"), "alpha in text\n").unwrap();
        std::fs::write(dir.join("src/long.rs"), format!("alpha {}\n", "x".repeat(500))).unwrap();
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
    fn glob_and_grep_work_and_handle_no_matches() {
        let ctx = temp_ctx("basic");

        let g = search(&json!({"mode": "glob", "pattern": "*.rs"}), &ctx);
        assert!(!g.is_error, "glob err: {}", g.content);
        assert!(g.content.contains("src/a.rs"));
        assert!(!g.content.contains("src/b.txt"));

        let g_none = search(&json!({"kind": "glob", "pattern": "*.nonexistent"}), &ctx);
        assert!(!g_none.is_error);
        assert!(g_none.content.contains("No files matched"));

        let m = search(
            &json!({"mode": "grep", "pattern": "alpha", "include": "*.rs"}),
            &ctx,
        );
        assert!(!m.is_error, "grep err: {}", m.content);
        assert!(m.content.contains("src/a.rs:1:"));
        assert!(!m.content.contains("src/b.txt"));
        // Long line should be capped.
        let long_line = m.content.lines().find(|l| l.contains("src/long.rs")).unwrap();
        assert!(long_line.ends_with("..."));
        assert!(long_line.chars().count() <= 303);

        let m_none = search(&json!({"mode": "grep", "pattern": "zzzz_never_exists"}), &ctx);
        assert!(!m_none.is_error);
        assert!(m_none.content.contains("No matches found"));

        let _ = std::fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn respects_max_results() {
        let ctx = temp_ctx("max");
        let m = search(&json!({"mode": "grep", "pattern": "alpha", "max_results": 1}), &ctx);
        assert!(!m.is_error);
        assert!(m.content.contains("Showing 1 of"));
        let _ = std::fs::remove_dir_all(&ctx.workspace);
    }
}

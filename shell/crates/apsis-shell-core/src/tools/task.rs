//! Persistent per-session task board (`task` tool): create, update, get, list, delete.
//!
//! Stored as `<session_dir>/tasks.json` with `{ "next_id": u64, "tasks": [TaskItem] }`
//! so tasks survive daemon restarts and are independent from the ephemeral `todo` checklist.

use super::ToolContext;
use super::ToolOutput;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskItem {
    pub id: String,
    pub subject: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_status")]
    pub status: String,
    #[serde(default)]
    pub active_form: String,
    #[serde(default)]
    pub owner: String,
    #[serde(default)]
    pub blocks: Vec<String>,
    #[serde(default)]
    pub blocked_by: Vec<String>,
    #[serde(default)]
    pub created_at_ms: u64,
    #[serde(default)]
    pub updated_at_ms: u64,
}

fn default_status() -> String {
    "pending".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
struct TaskBoard {
    #[serde(default)]
    next_id: u64,
    #[serde(default)]
    tasks: Vec<TaskItem>,
}

fn board_path(session_dir: &Path) -> PathBuf {
    session_dir.join("tasks.json")
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn load_board(session_dir: &Path) -> TaskBoard {
    let Ok(raw) = fs::read_to_string(board_path(session_dir)) else {
        return TaskBoard::default();
    };
    serde_json::from_str(&raw).unwrap_or_default()
}

fn save_board(session_dir: &Path, board: &TaskBoard) -> Result<(), String> {
    fs::create_dir_all(session_dir)
        .map_err(|e| format!("failed to create session dir: {e}"))?;
    let path = board_path(session_dir);
    let body = serde_json::to_string_pretty(board)
        .map_err(|e| format!("failed to serialize task board: {e}"))?;
    fs::write(&path, body).map_err(|e| format!("failed to write {}: {e}", path.display()))
}

fn clean_status(raw: &str) -> Result<String, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "pending" | "todo" | "open" => Ok("pending".to_string()),
        "in_progress" | "doing" | "active" => Ok("in_progress".to_string()),
        "completed" | "done" | "complete" => Ok("completed".to_string()),
        "cancelled" | "canceled" => Ok("cancelled".to_string()),
        other => Err(format!(
            "invalid task status '{other}' (expected pending|in_progress|completed|cancelled)"
        )),
    }
}

fn str_list(args: &Value, keys: &[&str]) -> Option<Vec<String>> {
    for key in keys {
        if let Some(arr) = args.get(*key).and_then(Value::as_array) {
            let out: Vec<String> = arr
                .iter()
                .filter_map(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(ToOwned::to_owned)
                .collect();
            return Some(out);
        }
    }
    None
}

fn opt_str(args: &Value, keys: &[&str]) -> Option<String> {
    for key in keys {
        if let Some(v) = args.get(*key).and_then(Value::as_str) {
            return Some(v.trim().to_string());
        }
    }
    None
}

fn format_task(task: &TaskItem) -> String {
    let mut parts = vec![format!("{} [{}] {}", task.id, task.status, task.subject)];
    if !task.owner.is_empty() {
        parts.push(format!("owner={}", task.owner));
    }
    if !task.active_form.is_empty() && task.status == "in_progress" {
        parts.push(format!("active={}", task.active_form));
    }
    if !task.blocked_by.is_empty() {
        parts.push(format!("blocked_by={}", task.blocked_by.join(",")));
    }
    if !task.blocks.is_empty() {
        parts.push(format!("blocks={}", task.blocks.join(",")));
    }
    if !task.description.is_empty() {
        parts.push(format!("desc={}", task.description));
    }
    parts.join(" | ")
}

fn format_board(board: &TaskBoard) -> String {
    if board.tasks.is_empty() {
        return "Task board is empty.".to_string();
    }
    board
        .tasks
        .iter()
        .map(format_task)
        .collect::<Vec<_>>()
        .join("\n")
}

/// Render the persisted task board of a session (used by `/tasks`).
pub fn render_board(session_dir: &Path) -> String {
    format_board(&load_board(session_dir))
}

/// Execute the `task` tool. Actions: create|update|get|list|delete.
pub fn task(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let action = args
        .get("action")
        .and_then(Value::as_str)
        .unwrap_or("list")
        .trim()
        .to_ascii_lowercase();
    let mut board = load_board(&ctx.session_dir);
    let ts = now_ms();
    match action.as_str() {
        "create" => {
            let Some(subject) = opt_str(args, &["subject", "title", "task"]).filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("task create requires a non-empty 'subject'");
            };
            let status = match opt_str(args, &["status"]) {
                Some(s) if !s.is_empty() => match clean_status(&s) {
                    Ok(v) => v,
                    Err(e) => return ToolOutput::err(e),
                },
                _ => default_status(),
            };
            board.next_id += 1;
            let id = format!("T{}", board.next_id);
            let item = TaskItem {
                id: id.clone(),
                subject,
                description: opt_str(args, &["description"]).unwrap_or_default(),
                status,
                active_form: opt_str(args, &["active_form", "activeForm"]).unwrap_or_default(),
                owner: opt_str(args, &["owner"]).unwrap_or_default(),
                blocks: str_list(args, &["blocks"]).unwrap_or_default(),
                blocked_by: str_list(args, &["blocked_by", "blockedBy"]).unwrap_or_default(),
                created_at_ms: ts,
                updated_at_ms: ts,
            };
            let line = format_task(&item);
            board.tasks.push(item);
            if let Err(e) = save_board(&ctx.session_dir, &board) {
                return ToolOutput::err(e);
            }
            ToolOutput::ok(format!("Created {line}"))
        }
        "update" => {
            let Some(id) = opt_str(args, &["id", "task_id", "taskId"]).filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("task update requires 'id'");
            };
            let Some(pos) = board.tasks.iter().position(|t| t.id == id) else {
                return ToolOutput::err(format!("task '{id}' not found"));
            };
            {
                let task = &mut board.tasks[pos];
                if let Some(subject) = opt_str(args, &["subject", "title"]) {
                    if !subject.is_empty() {
                        task.subject = subject;
                    }
                }
                if let Some(desc) = opt_str(args, &["description"]) {
                    task.description = desc;
                }
                if let Some(owner) = opt_str(args, &["owner"]) {
                    task.owner = owner;
                }
                if let Some(active) = opt_str(args, &["active_form", "activeForm"]) {
                    task.active_form = active;
                }
                if let Some(s) = opt_str(args, &["status"]) {
                    if !s.is_empty() {
                        match clean_status(&s) {
                            Ok(v) => task.status = v,
                            Err(e) => return ToolOutput::err(e),
                        }
                    }
                }
                if let Some(blocks) = str_list(args, &["blocks"]) {
                    task.blocks = blocks;
                }
                if let Some(blocked_by) = str_list(args, &["blocked_by", "blockedBy"]) {
                    task.blocked_by = blocked_by;
                }
                task.updated_at_ms = ts;
            }
            // Cancelling a task removes its id from other tasks' blocker lists.
            if board.tasks[pos].status == "cancelled" {
                for (i, other) in board.tasks.iter_mut().enumerate() {
                    if i != pos {
                        other.blocked_by.retain(|dep| dep != &id);
                    }
                }
            }
            let line = format_task(&board.tasks[pos]);
            if let Err(e) = save_board(&ctx.session_dir, &board) {
                return ToolOutput::err(e);
            }
            ToolOutput::ok(format!("Updated {line}"))
        }
        "get" => {
            let Some(id) = opt_str(args, &["id", "task_id", "taskId"]).filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("task get requires 'id'");
            };
            let Some(task) = board.tasks.iter().find(|t| t.id == id) else {
                return ToolOutput::err(format!("task '{id}' not found"));
            };
            match serde_json::to_string_pretty(task) {
                Ok(json) => ToolOutput::ok(json),
                Err(e) => ToolOutput::err(format!("failed to serialize task: {e}")),
            }
        }
        "list" => {
            let status_filter = match opt_str(args, &["status"]).filter(|s| !s.is_empty()) {
                Some(s) => match clean_status(&s) {
                    Ok(v) => Some(v),
                    Err(e) => return ToolOutput::err(e),
                },
                None => None,
            };
            let owner_filter = opt_str(args, &["owner"]).filter(|s| !s.is_empty());
            let mut lines = Vec::new();
            for task in &board.tasks {
                if let Some(st) = &status_filter {
                    if task.status != *st {
                        continue;
                    }
                }
                if let Some(owner) = &owner_filter {
                    if task.owner != *owner {
                        continue;
                    }
                }
                lines.push(format_task(task));
            }
            if lines.is_empty() {
                ToolOutput::ok("Task board is empty.".to_string())
            } else {
                ToolOutput::ok(lines.join("\n"))
            }
        }
        "delete" => {
            let Some(id) = opt_str(args, &["id", "task_id", "taskId"]).filter(|s| !s.is_empty())
            else {
                return ToolOutput::err("task delete requires 'id'");
            };
            let before = board.tasks.len();
            board.tasks.retain(|t| t.id != id);
            if board.tasks.len() == before {
                return ToolOutput::err(format!("task '{id}' not found"));
            }
            for other in board.tasks.iter_mut() {
                other.blocked_by.retain(|dep| dep != &id);
                other.blocks.retain(|dep| dep != &id);
            }
            if let Err(e) = save_board(&ctx.session_dir, &board) {
                return ToolOutput::err(e);
            }
            ToolOutput::ok(format!("Deleted task {id}"))
        }
        other => ToolOutput::err(format!(
            "unknown task action '{other}' (expected create|update|get|list|delete)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn temp_ctx(label: &str) -> ToolContext {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "apsis-task-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        ToolContext {
            workspace: dir.clone(),
            session_dir: dir.join("session"),
            seq: 0,
            read_default_lines: 200,
            read_max_bytes: 100_000,
            spill_max_bytes: 100_000,
            bash_timeout_ms: 1000,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    #[test]
    fn task_board_crud_dependencies_and_persistence() {
        let ctx = temp_ctx("crud");
        let out = task(
            &serde_json::json!({"action":"create","subject":"Implement parser","owner":"dev","active_form":"Implementing parser"}),
            &ctx,
        );
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("T1 [pending] Implement parser"), "{}", out.content);
        let out = task(
            &serde_json::json!({"action":"create","subject":"Add tests","blocked_by":["T1"]}),
            &ctx,
        );
        assert!(out.content.contains("T2 [pending] Add tests"), "{}", out.content);
        assert!(out.content.contains("blocked_by=T1"), "{}", out.content);

        let out = task(
            &serde_json::json!({"action":"update","id":"T1","status":"in_progress"}),
            &ctx,
        );
        assert!(out.content.contains("T1 [in_progress] Implement parser"), "{}", out.content);
        assert!(out.content.contains("active=Implementing parser"), "{}", out.content);
        assert!(out.content.contains("blocked_by=T1") == false);

        // Persisted across a fresh load.
        let listed = task(&serde_json::json!({"action":"list"}), &ctx);
        assert!(listed.content.contains("T1 [in_progress]"), "{}", listed.content);
        assert!(listed.content.contains("T2 [pending] Add tests"), "{}", listed.content);
        assert!(render_board(&ctx.session_dir).contains("T2 [pending]"));

        let got = task(&serde_json::json!({"action":"get","id":"T2"}), &ctx);
        assert!(got.content.contains("\"blocked_by\""), "{}", got.content);
        assert!(got.content.contains("T1"), "{}", got.content);

        // status filter + owner filter
        let filtered = task(&serde_json::json!({"action":"list","status":"in_progress"}), &ctx);
        assert!(filtered.content.contains("T1") && !filtered.content.contains("T2"), "{}", filtered.content);
        let by_owner = task(&serde_json::json!({"action":"list","owner":"dev"}), &ctx);
        assert!(by_owner.content.contains("T1") && !by_owner.content.contains("T2"), "{}", by_owner.content);

        let del = task(&serde_json::json!({"action":"delete","id":"T1"}), &ctx);
        assert!(del.content.contains("Deleted task T1"), "{}", del.content);
        let listed = task(&serde_json::json!({"action":"list"}), &ctx);
        assert!(!listed.content.contains("T1"), "{}", listed.content);

        let bad = task(&serde_json::json!({"action":"update","id":"T99","status":"done"}), &ctx);
        assert!(bad.is_error);
        let bad_status = task(&serde_json::json!({"action":"create","subject":"x","status":"weird"}), &ctx);
        assert!(bad_status.is_error);
        let bad_action = task(&serde_json::json!({"action":"explode"}), &ctx);
        assert!(bad_action.is_error);
        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn cancelling_task_unblocks_dependents() {
        let ctx = temp_ctx("cancel");
        task(&serde_json::json!({"action":"create","subject":"A"}), &ctx);
        task(&serde_json::json!({"action":"create","subject":"B","blocked_by":["T1"]}), &ctx);
        let out = task(&serde_json::json!({"action":"update","id":"T1","status":"cancelled"}), &ctx);
        assert!(!out.is_error, "{}", out.content);
        let listed = task(&serde_json::json!({"action":"list"}), &ctx);
        assert!(listed.content.contains("T2 [pending] B"), "{}", listed.content);
        assert!(!listed.content.contains("blocked_by=T1"), "{}", listed.content);
        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn list_normalizes_status_filter_aliases() {
        let ctx = temp_ctx("filter-alias");
        task(&serde_json::json!({"action":"create","subject":"Open item","status":"pending"}), &ctx);
        task(&serde_json::json!({"action":"create","subject":"Active item","status":"in_progress"}), &ctx);
        task(&serde_json::json!({"action":"create","subject":"Done item","status":"completed"}), &ctx);
        task(&serde_json::json!({"action":"create","subject":"Canceled item","status":"cancelled"}), &ctx);

        let open = task(&serde_json::json!({"action":"list","status":"open"}), &ctx);
        assert!(!open.is_error && open.content.contains("Open item") && !open.content.contains("Done item"), "{}", open.content);
        let todo = task(&serde_json::json!({"action":"list","status":"TODO"}), &ctx);
        assert!(!todo.is_error && todo.content.contains("Open item"), "{}", todo.content);
        let doing = task(&serde_json::json!({"action":"list","status":"doing"}), &ctx);
        assert!(!doing.is_error && doing.content.contains("Active item") && !doing.content.contains("Open item"), "{}", doing.content);
        let done = task(&serde_json::json!({"action":"list","status":"done"}), &ctx);
        assert!(!done.is_error && done.content.contains("Done item") && !done.content.contains("Open item"), "{}", done.content);
        let canceled = task(&serde_json::json!({"action":"list","status":"canceled"}), &ctx);
        assert!(!canceled.is_error && canceled.content.contains("Canceled item") && !canceled.content.contains("Done item"), "{}", canceled.content);

        let invalid = task(&serde_json::json!({"action":"list","status":"bogus"}), &ctx);
        assert!(invalid.is_error, "expected error for invalid status filter");
        let _ = fs::remove_dir_all(&ctx.workspace);
    }
}

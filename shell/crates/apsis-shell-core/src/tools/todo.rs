//! Session checklist (`todo`) tool.

use crate::tools::ToolOutput;
use crate::types::{TodoItem, TodoStatus};
use serde_json::Value;

/// Replaces the session task checklist after validating each item.
pub fn todo(args: &Value) -> ToolOutput {
    let Some(arr) = args["todos"].as_array() else {
        return ToolOutput::err("missing required array parameter 'todos'");
    };

    let mut items = Vec::with_capacity(arr.len());
    let mut pending = 0usize;
    let mut in_progress = 0usize;
    let mut completed = 0usize;

    for (idx, entry) in arr.iter().enumerate() {
        let Some(content) = entry["content"].as_str().map(str::trim) else {
            return ToolOutput::err(format!("todo[{idx}]: missing string field 'content'"));
        };
        if content.is_empty() {
            return ToolOutput::err(format!("todo[{idx}]: 'content' must not be empty"));
        }
        let status = match entry["status"].as_str() {
            Some("pending") => {
                pending += 1;
                TodoStatus::Pending
            }
            Some("in_progress") => {
                in_progress += 1;
                TodoStatus::InProgress
            }
            Some("completed") => {
                completed += 1;
                TodoStatus::Completed
            }
            Some(other) => {
                return ToolOutput::err(format!(
                    "todo[{idx}]: invalid status '{other}' (expected pending|in_progress|completed)"
                ));
            }
            None => {
                return ToolOutput::err(format!("todo[{idx}]: missing string field 'status'"));
            }
        };
        let active_form = entry["active_form"]
            .as_str()
            .or_else(|| entry["activeForm"].as_str())
            .map(str::trim)
            .filter(|v| !v.is_empty())
            .map(ToOwned::to_owned);
        let mut blocked_by: Vec<String> = Vec::new();
        if let Some(list) = entry["blocked_by"].as_array().or_else(|| entry["blockedBy"].as_array()) {
            for v in list {
                if let Some(s) = v.as_str() {
                    let s = s.trim();
                    if !s.is_empty() && s != content {
                        blocked_by.push(s.to_string());
                    }
                }
            }
        }
        items.push(TodoItem {
            content: content.to_string(),
            status,
            active_form,
            blocked_by,
        });
    }

    let mut summary = format!(
        "Updated checklist ({} item(s): {completed} completed, {in_progress} in_progress, {pending} pending).",
        items.len()
    );
    for item in &items {
        let mark = match item.status {
            TodoStatus::Pending => "[ ]",
            TodoStatus::InProgress => "[~]",
            TodoStatus::Completed => "[x]",
        };
        let mut line = format!("\n- {mark} {}", item.content);
        if let Some(af) = &item.active_form {
            if item.status == TodoStatus::InProgress {
                line.push_str(&format!(" ({af})"));
            }
        }
        if !item.blocked_by.is_empty() {
            line.push_str(&format!(" [blocked by: {}]", item.blocked_by.join(", ")));
        }
        summary.push_str(&line);
    }

    let mut out = ToolOutput::ok(summary);
    out.todos = Some(items);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn validates_and_returns_todos() {
        let res = todo(&json!({
            "todos": [
                {"content": "Read code", "status": "completed"},
                {"content": "Implement tools", "status": "in_progress", "active_form": "Implementing tools"},
                {"content": "Run tests", "status": "pending", "blocked_by": ["Implement tools"]}
            ]
        }));
        assert!(!res.is_error);
        let items = res.todos.expect("should return todos");
        assert_eq!(items.len(), 3);
        assert_eq!(items[0].status, TodoStatus::Completed);
        assert_eq!(items[1].status, TodoStatus::InProgress);
        assert_eq!(items[2].status, TodoStatus::Pending);
        assert_eq!(items[1].active_form.as_deref(), Some("Implementing tools"));
        assert_eq!(items[2].blocked_by, vec!["Implement tools".to_string()]);
        assert!(res.content.contains("1 completed, 1 in_progress, 1 pending"));
        assert!(res.content.contains("(Implementing tools)"));
        assert!(res.content.contains("[blocked by: Implement tools]"));
    }

    #[test]
    fn rejects_invalid_status_or_empty_content() {
        assert!(todo(&json!({"todos": [{"content": "x", "status": "done"}]})).is_error);
        assert!(todo(&json!({"todos": [{"content": "   ", "status": "pending"}]})).is_error);
        assert!(todo(&json!({})).is_error);
    }
}

//! KV-cache-safe static system prompt and canonical 20-tool schema definitions.
//!
//! INVARIANT: `STATIC_SYSTEM_PROMPT` and `canonical_tools()` MUST contain zero dynamic
//! values (no cwd, no date/time, no skills list, no MCP server names) so the engine's
//! KV-cache prefix stays byte-identical across sessions and compactions.

use serde_json::{json, Value};
use std::path::Path;
use std::sync::OnceLock;

/// Static system prompt (~950 chars). Never inject dynamic runtime values here.
pub const STATIC_SYSTEM_PROMPT: &str = "\
You are Apsis Shell, a concise, high-precision systems engineering agent.
Act directly with tools to inspect, edit, build, and verify code.

Rules:
- Read files before editing; prefer targeted `edit`/`patch` over full rewrites.
- Verify changes by running the relevant build/tests when feasible.
- Never invent file contents, paths, command outputs, or APIs.
- Keep edits minimal, idiomatic, warning-free, and scoped to the request.
- When output is truncated or spilled, use `read` with `offset` and `limit`.
- Batch independent read/search calls in parallel when helpful.
- Use `todo` for multi-step work and keep item statuses current.
- Use `job` for long-running builds/servers instead of blocking `bash`.
- Never run destructive git/filesystem commands without clear intent.
- Respond concisely with concrete file paths, results, and next steps.
";

/// Summary metrics for the static KV-cache prefix.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PrefixStats {
    pub system_chars: usize,
    pub tools_chars: usize,
    pub total_chars: usize,
    pub est_tokens: usize,
    pub tool_count: usize,
}

/// Canonical 20 tools in strict alphabetical order with streaming-friendly field ordering.
/// Key order is preserved by `serde_json`'s `preserve_order` feature.
pub fn canonical_tools() -> Vec<Value> {
    vec![
        json!({
            "type": "function",
            "function": {
                "name": "agent",
                "description": "Manage subagents: spawn|fork|send|wait|list.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["spawn", "fork", "send", "wait", "list"] },
                        "name": { "type": "string" },
                        "prompt": { "type": "string" },
                        "message": { "type": "string" },
                        "task": { "type": "string" },
                        "mode": { "type": "string", "enum": ["research", "build"] },
                        "agent": { "type": "string" },
                        "timeout_ms": { "type": "integer" }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "bash",
                "description": "Run shell command; long commands can background.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "description": { "type": "string" },
                        "command": { "type": "string" },
                        "timeout_ms": { "type": "integer" },
                        "workdir": { "type": "string" },
                        "background": { "type": "boolean" }
                    },
                    "required": ["command"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "edit",
                "description": "Replace exact text in a file (fuzzy-tolerant for quotes/whitespace/CRLF).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "old_string": { "type": "string" },
                        "new_string": { "type": "string" },
                        "replace_all": { "type": "boolean" }
                    },
                    "required": ["path", "old_string", "new_string"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "exit_plan_mode",
                "description": "Submit the plan for user approval and leave plan mode to start implementation.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "plan": { "type": "string" }
                    },
                    "required": ["plan"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "job",
                "description": "Manage background shell jobs. Actions: start|status|list|output|kill.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["start", "status", "list", "output", "kill"] },
                        "job_id": { "type": "string" },
                        "id": { "type": "string" },
                        "command": { "type": "string" },
                        "description": { "type": "string" },
                        "wait_ms": { "type": "integer" }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "lsp",
                "description": "Language server (1-based line/char UTF-16): diagnostics, definition, references, implementation, hover.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["diagnostics", "definition", "references", "implementation", "hover"] },
                        "path": { "type": "string" },
                        "line": { "type": "integer" },
                        "character": { "type": "integer" },
                        "timeout_ms": { "type": "integer" }
                    },
                    "required": ["action", "path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "mcp",
                "description": "Lazy MCP tools/resources/prompts: list|describe|call|resources|read_resource|prompts|prompt.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "describe", "call", "resources", "read_resource", "prompts", "prompt"] },
                        "server": { "type": "string" },
                        "tool": { "type": "string" },
                        "name": { "type": "string" },
                        "arguments": { "type": "object" },
                        "uri": { "type": "string" }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "patch",
                "description": "Apply a multi-hunk patch (*** Begin Patch format).",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "diff": { "type": "string" }
                    },
                    "required": ["diff"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "question",
                "description": "Ask user a multiple-choice question if requirements are ambiguous.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "questions": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "question": { "type": "string" },
                                    "header": { "type": "string" },
                                    "multi_select": { "type": "boolean" },
                                    "options": {
                                        "type": "array",
                                        "items": {
                                            "type": "object",
                                            "properties": {
                                                "label": { "type": "string" },
                                                "description": { "type": "string" }
                                            },
                                            "required": ["label"]
                                        }
                                    }
                                },
                                "required": ["question", "options"]
                            }
                        }
                    },
                    "required": ["questions"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "read",
                "description": "Read file slice (line numbers) or list directory.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "offset": { "type": "integer" },
                        "limit": { "type": "integer" }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "run_code",
                "description": "Run JS; await tools.<name>(args) or cua.* (desktop GUI); return result.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "code": { "type": "string" },
                        "timeout_ms": { "type": "integer" }
                    },
                    "required": ["code"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "search",
                "description": "Search files by regex or glob.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "pattern": { "type": "string" },
                        "path": { "type": "string" },
                        "include": { "type": "string" },
                        "glob": { "type": "string" },
                        "mode": { "type": "string", "enum": ["grep", "glob"] },
                        "kind": { "type": "string", "enum": ["grep", "glob"] },
                        "max_results": { "type": "integer" }
                    },
                    "required": ["pattern"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "skill",
                "description": "List or load a named skill document.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "load"] },
                        "name": { "type": "string" }
                    },
                    "required": []
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "task",
                "description": "Persistent task board: create|update|get|list|delete.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["create", "update", "get", "list", "delete"] },
                        "id": { "type": "string" },
                        "subject": { "type": "string" },
                        "description": { "type": "string" },
                        "status": { "type": "string", "enum": ["pending", "in_progress", "completed", "cancelled"] },
                        "owner": { "type": "string" },
                        "active_form": { "type": "string" },
                        "blocks": { "type": "array", "items": { "type": "string" } },
                        "blocked_by": { "type": "array", "items": { "type": "string" } }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "todo",
                "description": "Replace task checklist.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "todos": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "content": { "type": "string" },
                                    "status": { "type": "string", "enum": ["pending", "in_progress", "completed"] },
                                    "active_form": { "type": "string" },
                                    "blocked_by": { "type": "array", "items": { "type": "string" } }
                                },
                                "required": ["content", "status"]
                            }
                        }
                    },
                    "required": ["todos"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "view_image",
                "description": "Inspect image/PDF metadata, text, EXIF, and OCR text.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "ocr": { "type": "boolean" },
                        "lang": { "type": "string" },
                        "pages": { "type": "string", "description": "PDF pages e.g. 1-3,5" }
                    },
                    "required": ["path"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_fetch",
                "description": "Fetch URL as text, markdown (default), or html.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "url": { "type": "string" },
                        "format": { "type": "string", "enum": ["markdown", "text", "html"] },
                        "timeout_ms": { "type": "integer" }
                    },
                    "required": ["url"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "web_search",
                "description": "Search the web; return titles, URLs, snippets.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "query": { "type": "string" },
                        "max_results": { "type": "integer" }
                    },
                    "required": ["query"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "workflow",
                "description": "Run local DAG workflows (.apsis/workflows/*.toml|json): list|validate|run.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "action": { "type": "string", "enum": ["list", "validate", "run"] },
                        "name": { "type": "string" },
                        "args": { "type": "object" }
                    },
                    "required": ["action"]
                }
            }
        }),
        json!({
            "type": "function",
            "function": {
                "name": "write",
                "description": "Create or overwrite a file.",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "path": { "type": "string" },
                        "content": { "type": "string" }
                    },
                    "required": ["path", "content"]
                }
            }
        }),
    ]
}

/// Deterministic serialized JSON string of `canonical_tools()`, cached via `OnceLock`.
pub fn canonical_tools_json() -> String {
    static CACHE: OnceLock<String> = OnceLock::new();
    CACHE
        .get_or_init(|| serde_json::to_string(&canonical_tools()).expect("serialize canonical tools"))
        .clone()
}

/// Character and rough token stats for the immutable system + tools prefix.
pub fn prefix_stats() -> PrefixStats {
    let system_chars = STATIC_SYSTEM_PROMPT.len();
    let tools_chars = canonical_tools_json().len();
    let total_chars = system_chars + tools_chars;
    let est_tokens = (total_chars as f64 / 4.0).ceil() as usize;
    PrefixStats {
        system_chars,
        tools_chars,
        total_chars,
        est_tokens,
        tool_count: canonical_tools().len(),
    }
}

/// Formats dynamic environment/project context to attach ONCE to turn 1's user message
/// (never to `STATIC_SYSTEM_PROMPT`).
pub fn format_initial_context(
    cwd: &Path,
    git_branch: Option<&str>,
    project_instructions: Option<&str>,
    skills_catalog: Option<&str>,
) -> String {
    let mut out = String::new();
    out.push_str("<environment>\n");
    out.push_str(&format!("cwd: {}\n", cwd.display()));
    if let Some(branch) = git_branch.map(str::trim).filter(|b| !b.is_empty()) {
        out.push_str(&format!("git_branch: {branch}\n"));
    }
    out.push_str("</environment>");

    if let Some(instr) = project_instructions.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("\n\n<project_instructions>\n");
        out.push_str(instr);
        out.push_str("\n</project_instructions>");
    }

    if let Some(skills) = skills_catalog.map(str::trim).filter(|s| !s.is_empty()) {
        out.push_str("\n\n<skills_catalog>\n");
        out.push_str(skills);
        out.push_str("\n</skills_catalog>");
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tools_alphabetical_and_count_20() {
        let tools = canonical_tools();
        let names: Vec<&str> = tools
            .iter()
            .map(|t| t["function"]["name"].as_str().unwrap())
            .collect();
        assert_eq!(
            names,
            vec![
                "agent", "bash", "edit", "exit_plan_mode", "job", "lsp", "mcp", "patch",
                "question", "read", "run_code", "search", "skill", "task", "todo",
                "view_image", "web_fetch", "web_search", "workflow", "write"
            ]
        );
        assert_eq!(names.len(), 20);

        // Verify streaming-friendly parameter field ordering.
        let bash_keys: Vec<&str> = tools[1]["function"]["parameters"]["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(bash_keys[0], "description");
        assert_eq!(bash_keys[1], "command");

        let edit_keys: Vec<&str> = tools[2]["function"]["parameters"]["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(edit_keys[0], "path");
        assert_eq!(edit_keys[1], "old_string");

        let write_idx = names.iter().position(|n| *n == "write").unwrap();
        let write_keys: Vec<&str> = tools[write_idx]["function"]["parameters"]["properties"]
            .as_object()
            .unwrap()
            .keys()
            .map(String::as_str)
            .collect();
        assert_eq!(write_keys[0], "path");
        assert_eq!(write_keys[1], "content");
    }

    #[test]
    fn test_prefix_budget_under_ceiling() {
        let stats = prefix_stats();
        assert_eq!(stats.tool_count, 20);
        assert!(
            stats.total_chars <= 8000,
            "prefix total_chars {} exceeded 8000 (system={}, tools={})",
            stats.total_chars,
            stats.system_chars,
            stats.tools_chars
        );
        assert!(
            stats.est_tokens <= 2000,
            "prefix est_tokens {} exceeded 2000",
            stats.est_tokens
        );
    }

    #[test]
    fn canonical_tools_json_is_deterministic() {
        assert_eq!(canonical_tools_json(), canonical_tools_json());
    }

    #[test]
    fn format_initial_context_includes_optional_sections() {
        let ctx = format_initial_context(
            Path::new("/repo"),
            Some("main"),
            Some("Follow repo conventions."),
            Some("- debug: debugging guide"),
        );
        assert!(ctx.contains("cwd: /repo"));
        assert!(ctx.contains("git_branch: main"));
        assert!(ctx.contains("<project_instructions>"));
        assert!(ctx.contains("<skills_catalog>"));
    }
}

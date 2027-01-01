//! Tool registry, concurrency classification, execution context, and spill middleware.

pub mod fs;
pub mod image;
pub mod patch;
pub mod search;
pub mod shell;
pub mod task;
pub mod todo;
pub mod web;

use crate::spill::maybe_spill;
use crate::types::{FileSnapshot, TodoItem, ToolResultMeta};
use serde_json::Value;
use std::path::PathBuf;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// Parallelism classification for scheduling tool calls inside a single step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ToolConcurrency {
    ReadOnly,
    Exclusive,
}

/// Classifies whether a tool call can safely execute concurrently with other read-only calls.
pub fn classify_concurrency(tool_name: &str, args: &Value) -> ToolConcurrency {
    match tool_name {
        "read" | "view_image" | "search" | "skill" | "todo" | "web_fetch" | "web_search" | "lsp" => {
            ToolConcurrency::ReadOnly
        }
        "task" => match args["action"].as_str() {
            Some("list") | Some("get") => ToolConcurrency::ReadOnly,
            _ => ToolConcurrency::Exclusive,
        },
        "question" => ToolConcurrency::Exclusive,
        "job" => match args["action"].as_str() {
            Some("list") | Some("output") | Some("status") => ToolConcurrency::ReadOnly,
            _ => ToolConcurrency::Exclusive,
        },
        "agent" => match args["action"].as_str() {
            Some("list") | Some("wait") => ToolConcurrency::ReadOnly,
            _ => ToolConcurrency::Exclusive,
        },
        "workflow" => match args["action"].as_str() {
            Some("list") | Some("validate") => ToolConcurrency::ReadOnly,
            _ => ToolConcurrency::Exclusive,
        },
        "mcp" => match args["action"].as_str() {
            Some("list") | Some("describe") | Some("resources") | Some("read_resource") => {
                ToolConcurrency::ReadOnly
            }
            _ => ToolConcurrency::Exclusive,
        },
        _ => ToolConcurrency::Exclusive,
    }
}

/// Unified output returned by every built-in and external tool.
#[derive(Debug, Clone, Default)]
pub struct ToolOutput {
    pub content: String,
    pub is_error: bool,
    pub cancelled: bool,
    pub meta: ToolResultMeta,
    pub snapshots: Vec<FileSnapshot>,
    pub todos: Option<Vec<TodoItem>>,
}

impl ToolOutput {
    pub fn ok(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: false,
            cancelled: false,
            meta: ToolResultMeta::default(),
            snapshots: Vec::new(),
            todos: None,
        }
    }

    pub fn err(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            cancelled: false,
            meta: ToolResultMeta::default(),
            snapshots: Vec::new(),
            todos: None,
        }
    }

    pub fn cancelled(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            cancelled: true,
            meta: ToolResultMeta::default(),
            snapshots: Vec::new(),
            todos: None,
        }
    }
}

/// Runtime context supplied to every tool execution.
#[derive(Debug, Clone)]
pub struct ToolContext {
    pub workspace: PathBuf,
    pub session_dir: PathBuf,
    pub seq: u64,
    pub read_default_lines: usize,
    pub read_max_bytes: usize,
    pub spill_max_bytes: usize,
    pub bash_timeout_ms: u64,
    pub cancel: Arc<AtomicBool>,
}

/// Extension hook allowing `agent.rs` to handle `mcp`, `skill`, and `agent`
/// without circular module dependencies.
pub trait ExternalToolHandler: Send + Sync {
    fn call(&self, tool: &str, args: &Value, ctx: &ToolContext) -> ToolOutput;
}

/// Dispatches built-in and external tool invocations and applies spill middleware.
pub struct ToolRegistry {
    jobs: Arc<shell::JobManager>,
    external: Option<Arc<dyn ExternalToolHandler>>,
    lsp: crate::config::LspConfig,
}

impl Default for ToolRegistry {
    fn default() -> Self {
        Self::new()
    }
}

impl ToolRegistry {
    pub fn new() -> Self {
        Self {
            jobs: Arc::new(shell::JobManager::new()),
            external: None,
            lsp: crate::config::LspConfig::default(),
        }
    }

    pub fn with_external(mut self, handler: Arc<dyn ExternalToolHandler>) -> Self {
        self.external = Some(handler);
        self
    }

    pub fn set_external(&mut self, handler: Arc<dyn ExternalToolHandler>) {
        self.external = Some(handler);
    }

    pub fn with_lsp_config(mut self, config: crate::config::LspConfig) -> Self {
        self.lsp = config;
        self
    }

    pub fn set_lsp_config(&mut self, config: crate::config::LspConfig) {
        self.lsp = config;
    }

    pub fn jobs(&self) -> Arc<shell::JobManager> {
        Arc::clone(&self.jobs)
    }

    /// Executes a tool by name and spills oversized output (for all tools except `read`).
    pub fn execute(&self, name: &str, args: &Value, ctx: &ToolContext) -> ToolOutput {
        let mut output = match name {
            "read" => fs::read_file(args, ctx),
            "view_image" => image::view_image(args, ctx),
            "write" => fs::write_file(args, ctx),
            "edit" => fs::edit_file(args, ctx),
            "patch" => patch::apply_patch(args, ctx),
            "search" => search::search(args, ctx),
            "bash" => shell::bash(args, ctx, &self.jobs),
            "job" => shell::job(args, ctx, &self.jobs),
            "lsp" => crate::lsp::execute(args, ctx, &self.lsp),
            "workflow" => crate::workflow::tool_execute(args, ctx),
            "todo" => todo::todo(args),
            "task" => task::task(args, ctx),
            "web_fetch" => web::web_fetch(args, ctx),
            "web_search" => web::web_search(args, ctx),
            "question" => ToolOutput::err(
                "question tool requires an interactive session; it is unavailable inside subagents",
            ),
            "run_code" => ToolOutput::err(
                "run_code is handled by AgentSession orchestration (code mode bridge)",
            ),
            "cua" => crate::cua::execute(args, ctx),
            "mcp" | "skill" | "agent" => match &self.external {
                Some(handler) => handler.call(name, args, ctx),
                None => ToolOutput::err(format!("external tool '{name}' handler is not configured")),
            },
            other => ToolOutput::err(format!("unknown tool '{other}'")),
        };

        // Post-execute spill middleware for all tools EXCEPT `read`.
        if name != "read" && output.content.len() > ctx.spill_max_bytes {
            let spilled = maybe_spill(
                &ctx.session_dir,
                ctx.seq,
                name,
                &output.content,
                ctx.spill_max_bytes,
            );
            output.content = spilled.content;
            output.meta.spilled_path = spilled.spilled_path;
            output.meta.omitted_bytes = spilled.omitted_bytes;
        }

        output
    }

    /// Cleanly terminates all running background shell jobs.
    pub fn shutdown(&self) {
        self.jobs.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ctx(label: &str, spill_max_bytes: usize) -> ToolContext {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("apsis-tools-{label}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        ToolContext {
            workspace: dir.clone(),
            session_dir: dir.join("session"),
            seq: 7,
            read_default_lines: 300,
            read_max_bytes: 24_576,
            spill_max_bytes,
            bash_timeout_ms: 5_000,
            cancel: Arc::new(AtomicBool::new(false)),
        }
    }

    struct EchoExternal;
    impl ExternalToolHandler for EchoExternal {
        fn call(&self, tool: &str, args: &Value, _ctx: &ToolContext) -> ToolOutput {
            ToolOutput::ok(format!("ext:{tool}:{}", args))
        }
    }

    #[test]
    fn concurrency_classification_matches_spec() {
        assert_eq!(classify_concurrency("read", &json!({})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("view_image", &json!({})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("search", &json!({})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("skill", &json!({})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("todo", &json!({})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("task", &json!({"action": "list"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("task", &json!({"action": "get"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("task", &json!({"action": "create"})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("task", &json!({"action": "update"})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("job", &json!({"action": "list"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("job", &json!({"action": "output"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("job", &json!({"action": "kill"})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("agent", &json!({"action": "list"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("agent", &json!({"action": "wait"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("agent", &json!({"task": "x"})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("mcp", &json!({"action": "list"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("mcp", &json!({"action": "describe"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("mcp", &json!({"action": "resources"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("mcp", &json!({"action": "read_resource"})), ToolConcurrency::ReadOnly);
        assert_eq!(classify_concurrency("mcp", &json!({"action": "call"})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("write", &json!({})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("edit", &json!({})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("patch", &json!({})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("bash", &json!({})), ToolConcurrency::Exclusive);
        assert_eq!(classify_concurrency("run_code", &json!({})), ToolConcurrency::Exclusive);
    }

    #[test]
    fn registry_spills_non_read_tools_and_never_spills_read() {
        let ctx = temp_ctx("spill", 200);
        let reg = ToolRegistry::new().with_external(Arc::new(EchoExternal));

        // Large bash output should spill.
        let out = reg.execute("bash", &json!({"command": "seq 1 200"}), &ctx);
        assert!(!out.is_error);
        assert!(out.meta.spilled_path.is_some());
        assert!(out.meta.omitted_bytes > 0);
        assert!(out.meta.spilled_path.unwrap().is_file());

        // `read` output exceeding spill_max_bytes must NOT trigger spill middleware.
        let big_file = ctx.workspace.join("big.txt");
        let body = "abcdefghij\n".repeat(100);
        std::fs::write(&big_file, &body).unwrap();
        let read_out = reg.execute("read", &json!({"path": "big.txt"}), &ctx);
        assert!(!read_out.is_error);
        assert!(read_out.content.len() > ctx.spill_max_bytes);
        assert!(read_out.meta.spilled_path.is_none());
        assert_eq!(read_out.meta.omitted_bytes, 0);

        // External handler dispatch.
        let ext_out = reg.execute("skill", &json!({"name": "rust"}), &ctx);
        assert!(!ext_out.is_error);
        assert!(ext_out.content.starts_with("ext:skill:"));

        let _ = std::fs::remove_dir_all(&ctx.workspace);
    }
}

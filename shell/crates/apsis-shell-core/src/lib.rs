//! Shared core contracts for Apsis Shell.

pub mod agent;
pub mod cache_guard;
pub mod code_mode;
pub mod compaction;
pub mod config;
pub mod cua;
pub mod custom;
pub mod engine_client;
pub mod hooks;
pub mod lsp;
pub mod mcp;
pub mod memory;
pub mod oauth;
pub mod plugins;
pub mod permissions;
pub mod prompt;
pub mod session;
pub mod shell_ast;
pub mod skills;
pub mod spill;
pub mod subagent;
pub mod tools;
pub mod types;
pub mod workflow;

pub use agent::AgentSession;
pub use cache_guard::{
    context_breakdown_from_messages, estimate_message_tokens, estimate_tokens, sha256_hex,
    CacheGuard,
};
pub use compaction::{
    build_recent_excerpt, compact_session, select_shadow_boundary, should_auto_compact,
    CompactionReport, COMPACTION_INSTRUCTION,
};
pub use config::Config;
pub use custom::{
    commands_catalog, discover_agents, discover_commands, find_agent, find_command,
    CommandCatalogEntry, CustomAgent, CustomCommand, BUILTIN_COMMAND_META,
};
pub use engine_client::{ChatRequest, ChatResponse, EngineClient, EngineError, StreamCallbacks};
pub use hooks::{HookOutcome, HookPermission, HookRunner};
pub use lsp::servers_summary as lsp_servers_summary;
pub use mcp::{McpManager, McpResourceInfo, McpServerStatus, McpToolInfo};
pub use permissions::{
    load_saved_rules, rules_for_always, save_rule_persistent, saved_permissions_path,
    ApprovalCallback, Decision, PermissionGuard, PermissionRule, RuleEffect,
};
pub use memory::{AddOutcome, ConsolidationReport, MemoryEntry, MemoryKind, MemoryStore};
pub use oauth::{authorize_interactive, OAuthConfig};
pub use plugins::{Plugin, PluginDiscovery, PluginInfo, PluginIssue};
pub use prompt::{
    canonical_tools, canonical_tools_json, format_initial_context, prefix_stats, PrefixStats,
    STATIC_SYSTEM_PROMPT,
};
pub use session::{strip_injected_context, SessionHistory, SessionMeta, SessionStore};
pub use skills::{SkillEntry, SkillRegistry};
pub use spill::{ceil_char_boundary, floor_char_boundary, maybe_spill, SpillResult};
pub use subagent::{SubagentManager, SubagentRunner, SubagentStatus, SubagentSummary};
pub use tools::{
    classify_concurrency, ExternalToolHandler, ToolConcurrency, ToolContext, ToolOutput,
    ToolRegistry,
};
pub use types::*;

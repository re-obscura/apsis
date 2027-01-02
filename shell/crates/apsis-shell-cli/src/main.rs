//! Unified `apsis-shell` CLI for Apsis Shell (interactive TUI, headless run, daemon, GUI, bench-prefix).

mod acp;
mod tui;

use anyhow::{bail, Result};
use clap::{Parser, Subcommand};
use std::fs;
use std::io::{self, Read, Write};
use std::net::TcpStream;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;
use apsis_shell_core::{
    canonical_tools_json, estimate_tokens, prefix_stats, AgentEvent, AgentSession, Config,
    EngineClient, McpManager, SessionStore, SkillRegistry, STATIC_SYSTEM_PROMPT,
};
use apsis_shell_daemon::start_daemon;

const DEFAULT_GUI_BIN: &str = "/home/reobscura/apsis/shell/bin/apsis-shell-gui";
const FALLBACK_GUI_BIN: &str = "/tmp/apsis-shell-gui";

#[derive(Debug, Parser)]
#[command(name = "apsis-shell", version, about = "Apsis Shell — KV-cache-first coding agent")]
struct Cli {
    /// Workspace directory (defaults to current directory).
    #[arg(long, global = true, default_value = ".")]
    workspace: PathBuf,

    /// Override apsis-core base URL.
    #[arg(long, global = true)]
    engine_url: Option<String>,

    /// Override daemon address used by status/schedule/remote commands.
    #[arg(long, global = true)]
    daemon: Option<String>,

    #[command(subcommand)]
    command: Option<Commands>,
}

#[derive(Debug, Subcommand)]
enum Commands {
    /// Run a single prompt headlessly with streaming output.
    Run {
        /// Prompt text to execute.
        prompt: String,
        /// Output format: text | json | stream-json.
        #[arg(long, default_value = "text")]
        output_format: String,
        /// Start in build, plan, or goal mode.
        #[arg(long)]
        mode: Option<String>,
        /// Reasoning effort: off | low | high | xhigh.
        #[arg(long)]
        effort: Option<String>,
        /// Permission preset: safe | default | auto | never | yolo.
        #[arg(long)]
        permission_mode: Option<String>,
    },
    /// Start the Apsis HTTP/1.1 + SSE daemon (`apsis-shelld`).
    Daemon {
        /// Bind address (defaults to config.daemon_bind, e.g. 127.0.0.1:8790).
        #[arg(long)]
        bind: Option<String>,
        /// Bind the remote control-plane address (config.remote.bind, requires a remote token).
        #[arg(long)]
        remote: bool,
    },
    /// Launch the native Blood GPU GUI (auto-spawns daemon if needed).
    Gui {
        /// Launch in synthetic demo mode without requiring daemon/engine.
        #[arg(long)]
        demo: bool,
        /// Daemon bind address (defaults to 127.0.0.1:8790).
        #[arg(long, default_value = "127.0.0.1:8790")]
        bind: String,
    },
    /// List persisted sessions.
    Sessions,
    /// Inspect, reload, or authorize configured MCP servers.
    Mcp {
        /// Force reload of configured MCP servers.
        #[arg(long)]
        reload: bool,
        #[command(subcommand)]
        action: Option<McpAction>,
    },
    /// List discovered skills.
    Skills,
    /// Diagnose workspace, tools, MCP, skills, hooks and engine connectivity.
    Doctor,
    /// Show live daemon status (telemetry summary) from the loopback daemon.
    Status,
    /// Export a session's projected history as JSON.
    Export {
        /// Session id (full or unique prefix); `active` uses the newest session.
        id: String,
    },
    /// Print merged configuration (TOML) with secrets not included.
    Config,
    /// Manage daemon-level scheduled prompts (repeating or one-shot).
    Schedule {
        #[command(subcommand)]
        action: ScheduleAction,
    },
    /// List, validate and run local DAG workflows (.apsis/workflows/*.toml|json).
    Workflow {
        #[command(subcommand)]
        action: WorkflowAction,
    },
    /// Configure and inspect the token-authenticated remote control-plane.
    Remote {
        #[command(subcommand)]
        action: RemoteAction,
    },
    /// Run the Agent Client Protocol v1 server over stdio (for editor integration).
    Acp,
    /// List, search, install, remove or scaffold plugins.
    Plugins {
        /// Print machine-readable JSON (for list/search/install).
        #[arg(long, global = true)]
        json: bool,
        #[command(subcommand)]
        action: Option<PluginsAction>,
    },
    /// Inspect or consolidate persisted project auto-memory.
    Memory {
        #[command(subcommand)]
        action: Option<MemoryAction>,
    },
    /// Measure the static KV-cache prefix budget.
    BenchPrefix {
        /// Optional path to a request JSON file for prefix comparison.
        #[arg(long)]
        compare: Option<PathBuf>,
        /// Also perform a read-only GET /v1/stats against apsis-core.
        #[arg(long)]
        live: bool,
    },
}

#[derive(Debug, Subcommand)]
enum PluginsAction {
    /// List installed plugins (default).
    List,
    /// Search installed plugins and marketplace entries.
    Search {
        /// Optional case-insensitive substring filter.
        query: Option<String>,
    },
    /// Install a plugin from a local directory, git URL or marketplace name.
    Install {
        /// Directory path, git URL, or marketplace entry name.
        source: String,
        /// Optional directory name override under .apsis/plugins/.
        #[arg(long)]
        name: Option<String>,
        /// Replace an already-installed plugin.
        #[arg(long)]
        force: bool,
    },
    /// Remove an installed project plugin by name.
    Remove {
        /// Plugin manifest or directory name.
        name: String,
    },
    /// Create a ready-to-edit plugin skeleton under .apsis/plugins/<name>/.
    Scaffold {
        /// Plugin name (letters, digits, '.', '_' or '-').
        name: String,
    },
}

#[derive(Debug, Subcommand)]
enum McpAction {
    /// Run the interactive OAuth 2.0 (PKCE) flow for a Streamable HTTP MCP server.
    Auth {
        /// MCP server name from .mcp.json / .apsis/mcp.json.
        server: String,
    },
}

#[derive(Debug, Subcommand)]
enum MemoryAction {
    /// List memories (default).
    List,
    /// Search memories by substring.
    Search {
        /// Text to search for.
        query: String,
    },
    /// Add a memory entry.
    Add {
        /// Optional kind: user|feedback|project|reference.
        #[arg(long)]
        kind: Option<String>,
        /// Fact text (quote multi-word facts).
        fact: String,
    },
    /// Remove a memory by id, unique prefix, exact fact or unique substring.
    Forget {
        /// Memory id or text.
        key: String,
    },
    /// Deduplicate, cap and rebuild the Markdown index.
    Consolidate,
}

#[derive(Debug, Clone, Subcommand)]
enum WorkflowAction {
    /// List discovered workflows and recent runs.
    List,
    /// Validate a workflow definition.
    Validate {
        /// Workflow name (file stem or declared name).
        name: String,
    },
    /// Run a workflow DAG.
    Run {
        /// Workflow name.
        name: String,
        /// Workflow argument as key=value (repeatable, available as {{args.key}}).
        #[arg(long = "arg", value_name = "KEY=VALUE")]
        args: Vec<String>,
        /// Override max parallel steps (1..=16).
        #[arg(long)]
        max_parallel: Option<usize>,
    },
    /// Show persisted workflow runs.
    Runs {
        /// Maximum number of runs to show.
        #[arg(long, default_value_t = 20)]
        limit: usize,
    },
}

#[derive(Debug, Clone, Subcommand)]
enum RemoteAction {
    /// Show remote bind, token status and connection URL.
    Status,
    /// Print or create the remote bearer token file (~/.apsis/remote.token, 0600).
    Token {
        /// Replace an existing token.
        #[arg(long)]
        rotate: bool,
    },
    /// Print the remote control-plane URL.
    Url,
}

#[derive(Debug, Subcommand)]
enum ScheduleAction {
    /// List schedules known to the daemon.
    List,
    /// Add a repeating (`--every-ms`) or one-shot (`--at-ms`) scheduled prompt.
    Add {
        /// Prompt to send when the schedule fires.
        prompt: String,
        /// Repeating interval in milliseconds (>= 100).
        #[arg(long)]
        every_ms: Option<u64>,
        /// One-shot unix timestamp in milliseconds (must be in the future).
        #[arg(long)]
        at_ms: Option<u64>,
        /// Target session id (defaults to the active session at fire time).
        #[arg(long)]
        session: Option<String>,
    },
    /// Remove a schedule by id.
    Remove {
        /// Schedule id (e.g. sch-…).
        id: String,
    },
    /// Fire a schedule immediately without changing its timer.
    Run {
        /// Schedule id.
        id: String,
    },
}

fn main() -> Result<()> {
    let cli = Cli::parse();
    let workspace = fs::canonicalize(&cli.workspace).unwrap_or(cli.workspace);
    let mut config = Config::load(&workspace)?;
    if let Some(url) = cli.engine_url {
        config.engine_url = url;
    }
    if let Some(daemon) = cli.daemon {
        config.daemon_bind = daemon;
    }

    match cli.command {
        None => {
            let mut app = tui::TuiApp::new(config, workspace)?;
            app.run()
        }
        Some(Commands::Run { prompt, output_format, mode, effort, permission_mode }) => {
            cmd_run(config, workspace, &prompt, &output_format, mode.as_deref(), effort.as_deref(), permission_mode.as_deref())
        }
        Some(Commands::Daemon { bind, remote }) => cmd_daemon(config, workspace, bind, remote),
        Some(Commands::Gui { demo, bind }) => cmd_gui(config, workspace, demo, &bind),
        Some(Commands::Sessions) => cmd_sessions(&config),
        Some(Commands::Mcp { reload, action }) => match action {
            Some(McpAction::Auth { server }) => cmd_mcp_auth(&workspace, &server),
            None => cmd_mcp(&workspace, reload),
        },
        Some(Commands::Skills) => cmd_skills(&config, &workspace),
        Some(Commands::Doctor) => cmd_doctor(&config, &workspace),
        Some(Commands::Status) => cmd_status(&config),
        Some(Commands::Export { id }) => cmd_export(&config, &id),
        Some(Commands::Config) => cmd_config(&config),
        Some(Commands::Schedule { action }) => cmd_schedule(&config, action),
        Some(Commands::Workflow { action }) => cmd_workflow(&config, &workspace, action),
        Some(Commands::Remote { action }) => cmd_remote(&config, action),
        Some(Commands::Acp) => acp::serve(config, workspace),
        Some(Commands::Plugins { json, action }) => cmd_plugins(&workspace, json, action),
        Some(Commands::Memory { action }) => cmd_memory(&workspace, action),
        Some(Commands::BenchPrefix { compare, live }) => {
            cmd_bench_prefix(&config, compare.as_deref(), live)
        }
    }
}

/// Validate and apply headless-run CLI flags (`--output-format`, `--mode`,
/// `--effort`, `--permission-mode`) to `config`. Returns the normalized format.
fn apply_run_options(
    config: &mut Config,
    output_format: &str,
    mode: Option<&str>,
    effort: Option<&str>,
    permission_mode: Option<&str>,
) -> Result<String> {
    let format = output_format.trim().to_ascii_lowercase();
    if !matches!(format.as_str(), "text" | "json" | "stream-json") {
        bail!("invalid --output-format '{output_format}' (expected text|json|stream-json)");
    }
    if let Some(e) = effort {
        config.effort = e.parse().map_err(|err| anyhow::anyhow!("invalid --effort: {err}"))?;
    }
    if let Some(p) = permission_mode {
        match p.trim().to_ascii_lowercase().as_str() {
            "safe" | "readonly" | "read-only" => {
                config.sandbox_mode = apsis_shell_core::SandboxMode::ReadOnly;
                config.approval_policy = apsis_shell_core::ApprovalPolicy::Ask;
            }
            "default" | "ask" => {
                config.sandbox_mode = apsis_shell_core::SandboxMode::WorkspaceWrite;
                config.approval_policy = apsis_shell_core::ApprovalPolicy::Ask;
            }
            "auto" | "edit" | "edits" => {
                config.sandbox_mode = apsis_shell_core::SandboxMode::WorkspaceWrite;
                config.approval_policy = apsis_shell_core::ApprovalPolicy::Auto;
            }
            "never" | "dontask" | "dont-ask" => {
                config.sandbox_mode = apsis_shell_core::SandboxMode::WorkspaceWrite;
                config.approval_policy = apsis_shell_core::ApprovalPolicy::Never;
            }
            "yolo" | "bypass" | "full-access" | "danger-full-access" => {
                config.sandbox_mode = apsis_shell_core::SandboxMode::FullAccess;
                config.approval_policy = apsis_shell_core::ApprovalPolicy::Unattended;
            }
            other => bail!("invalid --permission-mode '{other}' (expected safe|default|auto|never|yolo)"),
        }
    }
    if let Some(m) = mode {
        match m.trim().to_ascii_lowercase().as_str() {
            "build" | "plan" | "goal" => {}
            other => bail!("invalid --mode '{other}' (expected build|plan|goal)"),
        }
    }
    Ok(format)
}

fn cmd_run(
    mut config: Config,
    workspace: PathBuf,
    prompt: &str,
    output_format: &str,
    mode: Option<&str>,
    effort: Option<&str>,
    permission_mode: Option<&str>,
) -> Result<()> {
    let format = apply_run_options(
        &mut config,
        output_format,
        mode,
        effort,
        permission_mode,
    )?;
    let store = SessionStore::create(
        &config.sessions_dir,
        &workspace,
        &config.model,
        config.effort,
        None,
    )?;
    let mut agent = AgentSession::new(config, workspace, store);
    let rx = agent.subscribe();
    let fmt_for_printer = format.clone();
    let session_id = agent.session().id().to_string();

    let printer = thread::spawn(move || {
        let mut last_tok_s = 0.0f64;
        let mut last_ttft = 0.0f64;
        let mut last_hit = 0.0f32;
        let mut last_tier = apsis_shell_core::CacheTier::Cold;
        let mut in_reasoning = false;
        let mut stdout = io::stdout();
        let mut finished_error: Option<String> = None;
        let mut finished_cancelled = false;
        let mut saw_finished = false;

        while let Ok(ev) = rx.recv() {
            if let AgentEvent::TurnFinished { error, cancelled, .. } = &ev {
                finished_error = error.clone();
                finished_cancelled = *cancelled;
                saw_finished = true;
            }
            if fmt_for_printer == "stream-json" {
                if let Ok(line) = serde_json::to_string(&ev) {
                    let _ = writeln!(stdout, "{{\"type\":\"event\",\"event\":{line}}}");
                    let _ = stdout.flush();
                }
                if matches!(ev, AgentEvent::TurnFinished { .. }) { break; }
                continue;
            }
            if fmt_for_printer == "json" {
                if let AgentEvent::StepFinished { decode_tok_s, ttft_ms, cache_audit, .. } = &ev {
                    last_tok_s = *decode_tok_s;
                    last_ttft = *ttft_ms;
                    last_hit = cache_audit.hit_pct;
                    last_tier = cache_audit.tier;
                }
                if matches!(ev, AgentEvent::TurnFinished { .. }) { break; }
                continue;
            }
            match ev {
                AgentEvent::ReasoningDelta { text } => {
                    if !in_reasoning {
                        in_reasoning = true;
                        let _ = write!(stdout, "{}", tui::theme::fg(tui::theme::AMBER));
                    }
                    let _ = write!(stdout, "{text}");
                    let _ = stdout.flush();
                }
                AgentEvent::ContentDelta { text } => {
                    if in_reasoning {
                        in_reasoning = false;
                        let _ = write!(stdout, "{}\n", tui::theme::RESET);
                    }
                    let _ = write!(stdout, "{text}");
                    let _ = stdout.flush();
                }
                AgentEvent::ToolCallStarted { call } => {
                    if in_reasoning {
                        in_reasoning = false;
                        let _ = write!(stdout, "{}", tui::theme::RESET);
                    }
                    let _ = writeln!(
                        stdout,
                        "\n{}",
                        tui::theme::style(
                            &format!("▸ {} {}", call.name, call.arguments.chars().take(80).collect::<String>()),
                            tui::theme::TEAL,
                            true
                        )
                    );
                }
                AgentEvent::ToolCallFinished {
                    name,
                    is_error,
                    duration_ms,
                    meta,
                    ..
                } => {
                    let color = if is_error {
                        tui::theme::ERR
                    } else {
                        tui::theme::MUTE
                    };
                    let mut suffix = format!("  └ {name} ({duration_ms:.0}ms)");
                    if meta.added_lines > 0 || meta.removed_lines > 0 {
                        suffix.push_str(&format!(" +{}/-{}", meta.added_lines, meta.removed_lines));
                    }
                    let _ = writeln!(stdout, "{}", tui::theme::style(&suffix, color, false));
                    if !meta.diffs.is_empty() {
                        for dl in tui::widgets::render_diff_lines(&meta.diffs, 100, 16) {
                            let _ = writeln!(stdout, "{dl}");
                        }
                    }
                }
                AgentEvent::StepFinished {
                    ttft_ms,
                    decode_tok_s,
                    cache_audit,
                    ..
                } => {
                    last_tok_s = decode_tok_s;
                    last_ttft = ttft_ms;
                    last_hit = cache_audit.hit_pct;
                    last_tier = cache_audit.tier;
                }
                AgentEvent::Notice { level, text } => {
                    let color = match level.as_str() {
                        "err" => tui::theme::ERR,
                        "warn" => tui::theme::AMBER,
                        _ => tui::theme::MUTE,
                    };
                    let _ = writeln!(stdout, "{}", tui::theme::style(&text, color, false));
                }
                AgentEvent::TurnFinished { .. } => break,
                _ => {}
            }
        }
        if in_reasoning {
            let _ = write!(stdout, "{}", tui::theme::RESET);
        }
        if fmt_for_printer == "json" || fmt_for_printer == "stream-json" {
            let ok = saw_finished && finished_error.is_none();
            let err_json = match &finished_error {
                Some(err) => serde_json::Value::String(err.clone()),
                None => serde_json::Value::Null,
            };
            let result = serde_json::json!({
                "type": "result",
                "ok": ok,
                "session_id": session_id,
                "cancelled": finished_cancelled,
                "error": err_json,
                "decode_tok_s": last_tok_s,
                "ttft_ms": last_ttft,
                "cache_hit_pct": last_hit,
                "cache_tier": format!("{:?}", last_tier),
            });
            let _ = writeln!(stdout, "{result}");
            let _ = stdout.flush();
            return;
        }
        let _ = writeln!(
            stdout,
            "\n{}",
            tui::theme::style(
                &format!(
                    "{last_tok_s:.1} tok/s · TTFT {last_ttft:.0}ms · KV {:?} {last_hit:.1}%",
                    last_tier
                ),
                tui::theme::MUTE,
                false
            )
        );
        let _ = stdout.flush();
    });

    if let Some(m) = mode {
        match m.trim().to_ascii_lowercase().as_str() {
            "plan" => {
                agent.run_command("/plan")?;
            }
            "goal" => {
                agent.run_command(&format!("/goal {prompt}"))?;
                agent.shutdown();
                let _ = printer.join();
                return Ok(());
            }
            _ => {}
        }
    }
    let res = agent.run_prompt(prompt);
    agent.shutdown();
    let _ = printer.join();
    res?;
    Ok(())
}

fn cmd_daemon(config: Config, workspace: PathBuf, bind: Option<String>, remote: bool) -> Result<()> {
    let bind_addr = if remote {
        config
            .remote
            .bind
            .trim()
            .trim_start_matches("http://")
            .trim_end_matches('/')
            .to_string()
    } else {
        bind.unwrap_or_else(|| config.daemon_bind.clone())
    };
    let mut server = start_daemon(config, workspace, &bind_addr)?;
    println!("apsis-shelld listening on http://{}", server.local_addr());

    let stop = Arc::new(AtomicBool::new(false));
    while !stop.load(Ordering::Relaxed) && !server.http.shutdown_flag().load(Ordering::Relaxed) {
        thread::sleep(Duration::from_millis(200));
    }
    server.shutdown();
    Ok(())
}

fn cmd_gui(config: Config, workspace: PathBuf, demo: bool, bind: &str) -> Result<()> {
    let mut daemon_guard = if !demo && TcpStream::connect(bind).is_err() {
        let srv = start_daemon(config, workspace, bind)?;
        eprintln!("started embedded apsis-shelld on http://{}", srv.local_addr());
        Some(srv)
    } else {
        None
    };

    let gui_bin = if Path::new(DEFAULT_GUI_BIN).is_file() {
        PathBuf::from(DEFAULT_GUI_BIN)
    } else if Path::new(FALLBACK_GUI_BIN).is_file() {
        PathBuf::from(FALLBACK_GUI_BIN)
    } else {
        let build_sh = Path::new("./gui/build.sh");
        if build_sh.is_file() {
            let status = Command::new("bash")
                .arg(build_sh)
                .args(["build", "apsis_shell.main", "-o", FALLBACK_GUI_BIN])
                .status()?;
            if !status.success() {
                bail!("gui/build.sh failed with status {status}");
            }
        } else {
            bail!("GUI binary not found at {DEFAULT_GUI_BIN} and ./gui/build.sh missing");
        }
        PathBuf::from(FALLBACK_GUI_BIN)
    };

    let mut cmd = Command::new(&gui_bin);
    if std::env::var_os("WGPU_ADAPTER_NAME").is_none() {
        cmd.env("WGPU_ADAPTER_NAME", "AMD Radeon");
    }
    let port = daemon_guard
        .as_ref()
        .map(|srv| srv.local_addr().port())
        .or_else(|| {
            bind.rsplit_once(':')
                .and_then(|(_, p)| p.parse::<u16>().ok())
                .filter(|&p| p > 0)
        });
    if let Some(port) = port {
        cmd.env("APSIS_SHELL_PORT", port.to_string());
    }
    cmd.stdin(Stdio::inherit())
        .stdout(Stdio::inherit())
        .stderr(Stdio::inherit());
    if demo {
        cmd.arg("--demo");
    }
    let status = cmd.status()?;
    if let Some(ref mut srv) = daemon_guard {
        srv.shutdown();
    }
    if !status.success() {
        bail!("GUI exited with status {status}");
    }
    Ok(())
}

fn cmd_sessions(config: &Config) -> Result<()> {
    let list = SessionStore::list(&config.sessions_dir)?;
    if list.is_empty() {
        println!("No saved sessions in {}.", config.sessions_dir.display());
        return Ok(());
    }
    println!("{:<36}  {:<12}  {:>6}  TITLE", "ID", "MODEL", "EVENTS");
    for m in list {
        println!(
            "{:<36}  {:<12}  {:>6}  {}",
            m.id, m.model, m.event_count, m.title
        );
    }
    Ok(())
}

fn cmd_mcp(workspace: &Path, reload: bool) -> Result<()> {
    let mut mgr = McpManager::load(workspace);
    let statuses = if reload { mgr.reload() } else { mgr.statuses() };
    let saved = mgr.total_eager_tokens_saved();
    if statuses.is_empty() {
        println!("No MCP servers configured. (eager tokens saved: 0)");
        return Ok(());
    }
    println!(
        "{:<18}  {:<15}  {:<12}  {:>5}  {:>5}  {:>7}",
        "NAME", "TRANSPORT", "STATE", "TOOLS", "RES", "SAVED"
    );
    for s in statuses {
        let state = if s.connected { "connected" } else { "offline" };
        println!(
            "{:<18}  {:<15}  {:<12}  {:>5}  {:>5}  {:>7}",
            s.name, s.transport, state, s.tool_count, s.resource_count, s.eager_est_tokens
        );
        if let Some(err) = s.error {
            println!("  error: {err}");
        }
    }
    println!("Total eager tokens saved (O(1) lazy mcp meta-tool): {saved}");
    Ok(())
}

fn cmd_mcp_auth(workspace: &Path, server: &str) -> Result<()> {
    let Some(cfg) = apsis_shell_core::mcp::oauth_config_for(workspace, server) else {
        let names = apsis_shell_core::mcp::oauth_server_names(workspace);
        if names.is_empty() {
            bail!(
                "MCP server '{server}' has no `oauth` block (and no other OAuth-capable MCP servers are configured)"
            );
        }
        bail!(
            "MCP server '{server}' has no `oauth` block; OAuth-configured servers: {}",
            names.join(", ")
        );
    };
    match apsis_shell_core::oauth::authorize_interactive(&cfg, server) {
        Ok(msg) => {
            println!("{msg}");
            Ok(())
        }
        Err(err) => bail!("{err}"),
    }
}

fn cmd_skills(config: &Config, workspace: &Path) -> Result<()> {
    let reg = SkillRegistry::discover_with(
        workspace,
        &config.skills_dirs,
        config.skills_include_home_agents,
    );
    let entries = reg.entries();
    if entries.is_empty() {
        println!("No skills discovered (digest: {}).", &reg.digest()[..12.min(reg.digest().len())]);
        return Ok(());
    }
    println!("{:<22}  {:<18}  DESCRIPTION", "NAME", "ROOT");
    for s in entries {
        println!("{:<22}  {:<18}  {}", s.name, s.root_label, s.description);
    }
    println!("Digest: {}", reg.digest());
    Ok(())
}

fn cmd_bench_prefix(config: &Config, compare: Option<&Path>, live: bool) -> Result<()> {
    let stats = prefix_stats();
    let tools_json = canonical_tools_json();
    let sys_est = estimate_tokens(STATIC_SYSTEM_PROMPT);
    let tools_est = estimate_tokens(&tools_json);
    let prefill_est_s = stats.est_tokens as f64 / 250.0;

    println!("=== Apsis Shell Static Prefix ===");
    println!(
        "System prompt : {:>6} chars (~{} est tok)",
        stats.system_chars, sys_est
    );
    println!(
        "Canonical tools: {:>5} chars (~{} est tok, {} tools)",
        stats.tools_chars, tools_est, stats.tool_count
    );
    println!(
        "Total prefix  : {:>6} chars (~{} est tok)",
        stats.total_chars, stats.est_tokens
    );
    println!("Est cold prefill @ 250 tok/s: {:.2} s", prefill_est_s);

    if let Some(cmp) = compare {
        let cmp_path = cmp;
        if !cmp_path.is_file() {
            bail!("compare file not found: {}", cmp_path.display());
        }
        let raw = fs::read_to_string(cmp_path)?;
        if let Ok(v) = serde_json::from_str::<serde_json::Value>(&raw) {
            let sys_chars: usize = v
                .get("messages")
                .and_then(|m| m.as_array())
                .map(|arr| {
                    arr.iter()
                        .filter(|m| m.get("role").and_then(|r| r.as_str()) == Some("system"))
                        .map(|m| {
                            m.get("content")
                                .and_then(|c| c.as_str())
                                .map(str::len)
                                .unwrap_or(0)
                        })
                        .sum()
                })
                .unwrap_or(0);
            let tools_arr = v.get("tools").and_then(|t| t.as_array());
            let oc_tool_count = tools_arr.map(|a| a.len()).unwrap_or(0);
            let oc_tools_chars = v
                .get("tools")
                .map(|t| serde_json::to_string(t).unwrap_or_default().len())
                .unwrap_or(0);
            let oc_total = sys_chars + oc_tools_chars;
            let oc_est_tok = (oc_total as f64 / 4.0).ceil() as usize;
            let ratio = oc_total as f64 / stats.total_chars.max(1) as f64;
            let oc_prefill_s = oc_est_tok as f64 / 250.0;

            println!("\n=== Comparison baseline ({}) ===", cmp_path.display());
            println!(
                "Baseline      : {:>6} chars (~{} est tok, {} tools, sys={sys_chars}, tools={oc_tools_chars})",
                oc_total, oc_est_tok, oc_tool_count
            );
            println!(
                "Est cold prefill @ 250 tok/s: {:.2} s (Apsis saves {:.2} s)",
                oc_prefill_s,
                (oc_prefill_s - prefill_est_s).max(0.0)
            );
            println!("Reduction     : {:.2}x smaller prefix", ratio);
        } else {
            println!("\nNote: failed to parse JSON in {}", cmp_path.display());
        }
    }

    if live {
        println!("\n=== Live Engine (/v1/stats) ===");
        let client = EngineClient::new(config.engine_url.clone());
        match client.stats() {
            Ok(s) => {
                println!(
                    "Connected: {} | model={} | loaded={} | state={} | effort={} | KV hit={:.1}%",
                    config.engine_url,
                    s.model,
                    s.loaded,
                    s.state,
                    s.effort,
                    s.kv_hit_pct()
                );
                if let Some(last) = s.last {
                    println!(
                        "Last turn: {:.1} tok/s | TTFT {:.0}ms | prompt={} reused={}",
                        last.tok_s, last.ttft_ms, last.prompt_tokens, last.reused_tokens
                    );
                }
            }
            Err(e) => {
                println!("Engine unreachable at {}: {e}", config.engine_url);
            }
        }
    }

    Ok(())
}


fn auth_header(token: Option<&str>) -> String {
    match token.map(str::trim).filter(|t| !t.is_empty()) {
        Some(t) => format!("Authorization: Bearer {t}\r\n"),
        None => String::new(),
    }
}

fn daemon_http_get(addr: &str, path: &str, token: Option<&str>) -> Result<String> {
    let mut stream = TcpStream::connect(addr)
        .map_err(|e| anyhow::anyhow!("daemon not reachable at {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(2000)));
    write!(
        stream,
        "GET {path} HTTP/1.1\r\nHost: {addr}\r\n{}Connection: close\r\n\r\n",
        auth_header(token)
    )?;
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let (head, body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    if !head.starts_with("HTTP/1.1 200") && !head.starts_with("HTTP/1.0 200") {
        anyhow::bail!("daemon returned error for {path}: {}", head.lines().next().unwrap_or(""));
    }
    Ok(body.to_string())
}

fn daemon_http_request(
    addr: &str,
    method: &str,
    path: &str,
    body: Option<&str>,
    token: Option<&str>,
) -> Result<String> {
    let mut stream = TcpStream::connect(addr)
        .map_err(|e| anyhow::anyhow!("daemon not reachable at {addr}: {e}"))?;
    let _ = stream.set_read_timeout(Some(Duration::from_millis(30000)));
    let payload = body.unwrap_or("");
    if let Some(b) = body {
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            auth_header(token),
            b.len()
        )?;
    } else {
        write!(
            stream,
            "{method} {path} HTTP/1.1\r\nHost: {addr}\r\n{}Connection: close\r\n\r\n",
            auth_header(token)
        )?;
    }
    let mut raw = String::new();
    stream.read_to_string(&mut raw)?;
    let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
    let status_line = head.lines().next().unwrap_or("");
    let ok = status_line.starts_with("HTTP/1.1 2") || status_line.starts_with("HTTP/1.0 2");
    if !ok {
        let parsed: serde_json::Value = serde_json::from_str(resp_body).unwrap_or_default();
        let msg = parsed
            .get("error")
            .and_then(|v| v.as_str())
            .unwrap_or(resp_body);
        anyhow::bail!("daemon error for {method} {path}: {msg}");
    }
    let _ = payload;
    Ok(resp_body.to_string())
}

fn cmd_schedule(config: &Config, action: ScheduleAction) -> Result<()> {
    let addr = config.daemon_bind.as_str();
    let token = config.remote_token();
    let token = token.as_deref();
    match action {
        ScheduleAction::List => {
            let body = daemon_http_get(addr, "/api/schedules", token)?;
            let v: serde_json::Value = serde_json::from_str(&body)?;
            let list = v["schedules"].as_array().cloned().unwrap_or_default();
            if list.is_empty() {
                println!("No schedules configured.");
                return Ok(());
            }
            for item in list {
                let id = item["id"].as_str().unwrap_or("-");
                let prompt = item["prompt"].as_str().unwrap_or("");
                let enabled = item["enabled"].as_bool().unwrap_or(false);
                let runs = item["run_count"].as_u64().unwrap_or(0);
                let next = item["next_run_ms"]
                    .as_u64()
                    .map(|v| v.to_string())
                    .unwrap_or_else(|| "-".to_string());
                let kind = if let Some(every) = item["every_ms"].as_u64() {
                    format!("every {every}ms")
                } else if let Some(at) = item["at_ms"].as_u64() {
                    format!("at {at}")
                } else {
                    "-".to_string()
                };
                let short: String = prompt.chars().take(48).collect();
                println!(
                    "{id} | {kind} | next {next} | runs {runs} | {} | {short}",
                    if enabled { "on" } else { "off" }
                );
            }
            Ok(())
        }
        ScheduleAction::Add {
            prompt,
            every_ms,
            at_ms,
            session,
        } => {
            if every_ms.is_some() == at_ms.is_some() {
                bail!("provide exactly one of --every-ms or --at-ms");
            }
            let mut obj = serde_json::json!({ "prompt": prompt });
            if let Some(e) = every_ms {
                obj["every_ms"] = serde_json::json!(e);
            }
            if let Some(a) = at_ms {
                obj["at_ms"] = serde_json::json!(a);
            }
            if let Some(sid) = session {
                obj["session_id"] = serde_json::json!(sid);
            }
            let body = daemon_http_request(addr, "POST", "/api/schedules", Some(&obj.to_string()), token)?;
            let v: serde_json::Value = serde_json::from_str(&body)?;
            let id = v["schedule"]["id"].as_str().unwrap_or("-");
            let next = v["schedule"]["next_run_ms"].as_u64().unwrap_or(0);
            println!("Created schedule {id} (next run {next})");
            Ok(())
        }
        ScheduleAction::Remove { id } => {
            let body = daemon_http_request(
                addr,
                "DELETE",
                &format!("/api/schedules/{id}"),
                None,
                token,
            )?;
            let v: serde_json::Value = serde_json::from_str(&body)?;
            if v["ok"].as_bool() == Some(true) {
                println!("Removed schedule {id}");
            }
            Ok(())
        }
        ScheduleAction::Run { id } => {
            let body = daemon_http_request(
                addr,
                "POST",
                &format!("/api/schedules/{id}/run"),
                Some("{}"),
                token,
            )?;
            let v: serde_json::Value = serde_json::from_str(&body)?;
            if v["ok"].as_bool() == Some(true) {
                println!("Fired schedule {id}");
            }
            Ok(())
        }
    }
}

fn cmd_plugins(
    workspace: &Path,
    json: bool,
    action: Option<PluginsAction>,
) -> Result<()> {
    match action.unwrap_or(PluginsAction::List) {
        PluginsAction::List => {
            let (infos, errors) = apsis_shell_core::plugins::summaries(workspace);
            let marketplace = apsis_shell_core::plugins::marketplace_entries(workspace);
            if json {
                let value = serde_json::json!({
                    "ok": errors.is_empty(),
                    "plugins": infos,
                    "marketplace": marketplace,
                    "errors": errors,
                });
                println!("{}", serde_json::to_string_pretty(&value)?);
            } else {
                print!("{}", apsis_shell_core::plugins::format_listing(&infos, &errors));
                if !marketplace.is_empty() {
                    println!("\nMarketplace entries: {}", marketplace.len());
                    for e in &marketplace {
                        println!(
                            "  {} {} — {} ({})",
                            e.name,
                            e.version.as_deref().unwrap_or(""),
                            e.description,
                            e.source
                        );
                    }
                }
            }
            if !errors.is_empty() {
                bail!("plugin validation failed: {} issue(s)", errors.len());
            }
        }
        PluginsAction::Search { query } => {
            let q = query.unwrap_or_default().to_ascii_lowercase();
            let matches_q = |name: &str, desc: &str| {
                q.is_empty()
                    || name.to_ascii_lowercase().contains(&q)
                    || desc.to_ascii_lowercase().contains(&q)
            };
            let (infos, errors) = apsis_shell_core::plugins::summaries(workspace);
            let marketplace = apsis_shell_core::plugins::marketplace_entries(workspace);
            let installed: Vec<_> = infos
                .iter()
                .filter(|p| matches_q(&p.name, &p.description))
                .collect();
            let market: Vec<_> = marketplace
                .iter()
                .filter(|e| matches_q(&e.name, &e.description))
                .collect();
            if json {
                println!(
                    "{}",
                    serde_json::to_string_pretty(&serde_json::json!({
                        "ok": true,
                        "query": q,
                        "installed": installed,
                        "marketplace": market,
                        "errors": errors,
                    }))?
                );
            } else {
                println!("Installed plugins ({}):", installed.len());
                for p in &installed {
                    println!(
                        "  {} {} [{}] {}",
                        p.name,
                        p.version.as_deref().unwrap_or("-"),
                        p.scope,
                        p.description
                    );
                }
                println!("Marketplace ({}):", market.len());
                if market.is_empty() {
                    println!("  (none — add .apsis/marketplace.json)");
                }
                for e in &market {
                    println!(
                        "  {} {} — {} ({})",
                        e.name,
                        e.version.as_deref().unwrap_or("-"),
                        e.description,
                        e.source
                    );
                }
            }
        }
        PluginsAction::Install {
            source,
            name,
            force,
        } => {
            let result = apsis_shell_core::plugins::install_plugin(workspace, &source, name.as_deref(), force)
                .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!("{}", result.message);
            }
        }
        PluginsAction::Remove { name } => {
            let result = apsis_shell_core::plugins::remove_plugin(workspace, &name)
                .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!("{}", result.message);
            }
        }
        PluginsAction::Scaffold { name } => {
            let result = apsis_shell_core::plugins::scaffold_plugin(workspace, &name)
                .map_err(|e| anyhow::anyhow!(e))?;
            if json {
                println!("{}", serde_json::to_string_pretty(&result)?);
            } else {
                println!("{}", result.message);
            }
        }
    }
    Ok(())
}

fn cmd_memory(workspace: &Path, action: Option<MemoryAction>) -> Result<()> {
    match action.unwrap_or(MemoryAction::List) {
        MemoryAction::List => {
            let store = apsis_shell_core::memory::load(workspace);
            println!("{}", apsis_shell_core::memory::format_list(&store, workspace));
        }
        MemoryAction::Search { query } => {
            let found = apsis_shell_core::memory::search(workspace, &query);
            print!("{}", apsis_shell_core::memory::format_search(&found, &query));
        }
        MemoryAction::Add { kind, fact } => {
            let (kind, text) = match kind {
                Some(raw) => match apsis_shell_core::memory::MemoryKind::parse(&raw) {
                    Some(kind) => (kind, fact.trim().to_string()),
                    None => bail!("invalid memory kind '{raw}' (expected user|feedback|project|reference)"),
                },
                None => apsis_shell_core::memory::parse_kind_prefixed(&fact),
            };
            if text.is_empty() {
                bail!("fact must not be empty");
            }
            match apsis_shell_core::memory::remember(workspace, kind, &text)? {
                apsis_shell_core::memory::AddOutcome::Added { id, total } => {
                    println!("Remembered ({}, {}, {total} total): {text}", kind.as_str(), id);
                }
                apsis_shell_core::memory::AddOutcome::Existing { id } => {
                    println!("Already remembered ({}, {})", kind.as_str(), id);
                }
            }
        }
        MemoryAction::Forget { key } => match apsis_shell_core::memory::forget(workspace, &key)? {
            Some(entry) => println!(
                "Forgot ({}, {}): {}",
                entry.kind.as_str(),
                entry.id,
                entry.text
            ),
            None => bail!("no unique memory matching '{key}'"),
        },
        MemoryAction::Consolidate => {
            let report = apsis_shell_core::memory::consolidate(workspace)?;
            println!("{}", report.summary());
        }
    }
    Ok(())
}

fn cmd_doctor(config: &Config, workspace: &Path) -> Result<()> {
    let mut ok_all = true;
    println!("Apsis Shell doctor");
    println!("  workspace : {}", workspace.display());
    let writable = std::fs::metadata(workspace)
        .map(|m| !m.permissions().readonly())
        .unwrap_or(false);
    println!("  [{}] workspace writable", if writable { "ok" } else { "!!" });
    ok_all &= writable;

    let sessions_ok = config.sessions_dir.is_dir() || std::fs::create_dir_all(&config.sessions_dir).is_ok();
    println!(
        "  [{}] sessions dir: {}",
        if sessions_ok { "ok" } else { "!!" },
        config.sessions_dir.display()
    );
    ok_all &= sessions_ok;

    let rg_ok = Command::new("rg")
        .arg("--version")
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false);
    println!("  [{}] ripgrep (rg)", if rg_ok { "ok" } else { "warn" });

    let skills = SkillRegistry::discover_with(
        workspace,
        &config.skills_dirs,
        config.skills_include_home_agents,
    );
    println!("  [ok] skills: {} (digest {})", skills.entries().len(), &skills.digest()[..12.min(skills.digest().len())]);
    let cmds = apsis_shell_core::commands_catalog(workspace);
    let custom_cmds = cmds.iter().filter(|c| c.source == "custom").count();
    println!("  [ok] commands: {} builtin + {} custom", cmds.len() - custom_cmds, custom_cmds);
    let agents = apsis_shell_core::discover_agents(workspace);
    println!("  [ok] custom agents: {}", agents.len());
    let (plugins, plugin_errors) = apsis_shell_core::plugins::summaries(workspace);
    println!(
        "  [{}] plugins: {} ({} validation issue(s))",
        if plugin_errors.is_empty() { "ok" } else { "!!" },
        plugins.len(),
        plugin_errors.len()
    );
    let memory_store = apsis_shell_core::memory::load(workspace);
    println!(
        "  [ok] auto-memory: {} entries ({})",
        memory_store.entries.len(),
        apsis_shell_core::memory::memory_dir(workspace).display()
    );
    println!(
        "  [{}] run_code JS runtime: {}",
        if apsis_shell_core::code_mode::detect_runtime().is_some() { "ok" } else { "warn" },
        apsis_shell_core::code_mode::detect_runtime().unwrap_or_else(|| "missing (install node or set APSIS_JS_RUNTIME)".to_string())
    );
    let mgr = McpManager::load(workspace);
    let statuses = mgr.statuses();
    let connected = statuses.iter().filter(|s| s.connected).count();
    println!("  [ok] mcp servers: {connected}/{} connected", statuses.len());
    let hooks_ws = workspace.join(".apsis/hooks.json");
    let hooks_home = std::env::var_os("HOME")
        .map(|h| PathBuf::from(h).join(".apsis/hooks.json"))
        .unwrap_or_default();
    let hooks = apsis_shell_core::HookRunner::load(workspace);
    println!(
        "  [ok] hooks: {} ({} / {})",
        if hooks.is_empty() { "none" } else { "configured" },
        hooks_ws.display(),
        hooks_home.display()
    );
    let lsp = apsis_shell_core::lsp_servers_summary(&config.lsp);
    let lsp_found = lsp.iter().filter(|l| l.ends_with("(found)")).count();
    println!(
        "  [{}] lsp: {} available / {} profile(s) (enabled={})",
        if config.lsp.enabled && lsp_found > 0 { "ok" } else { "warn" },
        lsp_found,
        lsp.len(),
        config.lsp.enabled
    );
    for line in lsp.iter().filter(|l| !l.ends_with("(missing)")) {
        println!("       {line}");
    }
    #[cfg(target_os = "linux")]
    {
        let have_pdf = ["pdfinfo", "pdftotext", "pdftoppm"]
            .iter()
            .all(|tool| Command::new(tool).arg("-v").output().is_ok());
        println!(
            "  [{}] pdf text/OCR pipeline: {}",
            if have_pdf { "ok" } else { "warn" },
            if have_pdf {
                "pdfinfo + pdftotext + pdftoppm + tesseract"
            } else {
                "poppler-utils missing (pdfinfo/pdftotext/pdftoppm)"
            }
        );
    }
    println!(
        "  [ok] auto-mode shell classifier: {}",
        if config.auto_classifier { "enabled" } else { "disabled" }
    );
    let rules = apsis_shell_core::load_saved_rules(workspace);
    println!(
        "  [ok] permission rules: {} config + {} saved",
        config.permission_rules.to_rules().len(),
        rules.len()
    );
    let engine_ok = EngineClient::new(&config.engine_url).health().unwrap_or(false);
    println!(
        "  [{}] engine {} ({})",
        if engine_ok { "ok" } else { "warn" },
        config.engine_url,
        if engine_ok { "reachable" } else { "unreachable" }
    );
    let pstats = prefix_stats();
    println!(
        "  [ok] static prefix: {} chars (~{} est tok, {} tools)",
        pstats.total_chars, pstats.est_tokens, pstats.tool_count
    );
    if !ok_all {
        anyhow::bail!("doctor found blocking issues");
    }
    Ok(())
}

fn cmd_status(config: &Config) -> Result<()> {
    let token = config.remote_token();
    let body = daemon_http_get(&config.daemon_bind, "/api/telemetry", token.as_deref())?;
    let v: serde_json::Value = serde_json::from_str(&body)?;
    println!("Daemon  : http://{}", config.daemon_bind);
    println!("Phase   : {}", v["phase"].as_str().unwrap_or("unknown"));
    println!(
        "Engine  : running={} loaded={} state={} model={}",
        v["engine_running"], v["loaded"], v["state"].as_str().unwrap_or("-"), v["model"].as_str().unwrap_or("-")
    );
    println!(
        "Session : {} | mode={} | effort={}",
        v["active_session_id"].as_str().unwrap_or("-"),
        v["mode"].as_str().unwrap_or("build"),
        v["effort"].as_str().unwrap_or("high")
    );
    println!(
        "Context : {} est tokens (queue: {} item(s))",
        v["context_tokens_est"], v["queue_len"]
    );
    Ok(())
}

fn cmd_export(config: &Config, id: &str) -> Result<()> {
    let list = SessionStore::list(&config.sessions_dir)?;
    let resolved = if id == "active" {
        list.first()
            .map(|m| m.id.clone())
            .ok_or_else(|| anyhow::anyhow!("no saved sessions"))?
    } else {
        list.iter()
            .find(|m| m.id == id)
            .or_else(|| list.iter().find(|m| m.id.starts_with(id)))
            .map(|m| m.id.clone())
            .ok_or_else(|| anyhow::anyhow!("session '{id}' not found"))?
    };
    let store = SessionStore::open(&config.sessions_dir, &resolved)?;
    let tools_json = canonical_tools_json();
    let history = store.history(STATIC_SYSTEM_PROMPT, &tools_json);
    println!("{}", serde_json::to_string_pretty(&history)?);
    Ok(())
}

fn cmd_workflow(config: &Config, workspace: &Path, action: WorkflowAction) -> Result<()> {
    use apsis_shell_core::workflow;
    match action {
        WorkflowAction::List => {
            let (wfs, errors) = workflow::discover_workflows(workspace);
            if wfs.is_empty() && errors.is_empty() {
                println!(
                    "No workflows in {} (create *.toml or *.json).",
                    workflow::workflows_dir(workspace).display()
                );
            }
            for (wf, path) in &wfs {
                println!(
                    "{:<20} {:>2} step(s)  parallel {:<2}  {}  [{}]",
                    wf.name,
                    wf.steps.len(),
                    wf.max_parallel,
                    if wf.description.is_empty() { "-" } else { &wf.description },
                    path.display()
                );
            }
            for e in errors {
                println!("error: {e}");
            }
            let runs = workflow::list_runs(workspace, 5);
            if !runs.is_empty() {
                println!("\nRecent runs:");
                for run in runs {
                    println!(
                        "  {}  {:<16} {}  {} step(s)  {} ms",
                        run.id,
                        run.workflow,
                        if run.ok { "OK" } else { "FAILED" },
                        run.steps.len(),
                        run.duration_ms
                    );
                }
            }
            Ok(())
        }
        WorkflowAction::Validate { name } => {
            let wf = workflow::load_workflow(workspace, &name)?;
            workflow::validate_workflow(&wf)?;
            println!(
                "Workflow '{}' is valid: {} step(s), max_parallel {}{}",
                wf.name,
                wf.steps.len(),
                wf.max_parallel,
                if wf.description.is_empty() {
                    String::new()
                } else {
                    format!(" — {}", wf.description)
                }
            );
            Ok(())
        }
        WorkflowAction::Run {
            name,
            args,
            max_parallel,
        } => {
            let wf = workflow::load_workflow(workspace, &name)?;
            workflow::validate_workflow(&wf)?;
            let mut parsed_args = std::collections::BTreeMap::new();
            for raw in args {
                let Some((k, v)) = raw.split_once('=') else {
                    bail!("--arg expects KEY=VALUE, got '{raw}'");
                };
                if k.trim().is_empty() {
                    bail!("--arg key must not be empty");
                }
                parsed_args.insert(k.trim().to_string(), v.to_string());
            }
            let run = workflow::run_workflow(
                &wf,
                workspace,
                &parsed_args,
                Arc::new(AtomicBool::new(false)),
                max_parallel,
            )?;
            print!("{}", workflow::format_run_summary(&run));
            if !run.ok {
                bail!("workflow '{name}' failed");
            }
            let _ = config;
            Ok(())
        }
        WorkflowAction::Runs { limit } => {
            let runs = workflow::list_runs(workspace, limit);
            if runs.is_empty() {
                println!("No workflow runs recorded.");
                return Ok(());
            }
            for run in runs {
                println!(
                    "{}  {:<16} {}  {} step(s)  {} ms  started={}",
                    run.id,
                    run.workflow,
                    if run.ok { "OK" } else { "FAILED" },
                    run.steps.len(),
                    run.duration_ms,
                    run.started_at_ms
                );
            }
            Ok(())
        }
    }
}

fn local_ipv4() -> Option<std::net::IpAddr> {
    let sock = std::net::UdpSocket::bind("0.0.0.0:0").ok()?;
    sock.connect("192.0.2.1:80").ok()?;
    sock.local_addr().ok().map(|a| a.ip())
}

fn remote_token_source(config: &Config) -> &'static str {
    if std::env::var("APSIS_REMOTE_TOKEN")
        .map(|v| !v.trim().is_empty())
        .unwrap_or(false)
    {
        return "env APSIS_REMOTE_TOKEN";
    }
    if !config.remote.token.trim().is_empty() {
        return "config remote.token";
    }
    let path = config.remote_token_file();
    if std::fs::read_to_string(&path)
        .map(|s| !s.trim().is_empty())
        .unwrap_or(false)
    {
        return "token file";
    }
    "not configured"
}

fn remote_port(bind: &str) -> u16 {
    bind.rsplit(':')
        .next()
        .and_then(|p| p.parse::<u16>().ok())
        .unwrap_or(8790)
}

fn cmd_remote(config: &Config, action: RemoteAction) -> Result<()> {
    let path = config.remote_token_file();
    match action {
        RemoteAction::Token { rotate } => {
            let existing = std::fs::read_to_string(&path)
                .ok()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            if let Some(tok) = existing {
                if !rotate {
                    println!("{tok}");
                    eprintln!("remote token file: {}", path.display());
                    return Ok(());
                }
            }
            let tok = format!(
                "apsis_{}_{}",
                uuid::Uuid::new_v4().simple(),
                uuid::Uuid::new_v4().simple()
            );
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent)?;
            }
            std::fs::write(&path, format!("{tok}\n"))?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o600))?;
            }
            println!("{tok}");
            eprintln!("wrote remote token file: {}", path.display());
            Ok(())
        }
        RemoteAction::Url => {
            let port = remote_port(&config.remote.bind);
            let host = local_ipv4()
                .map(|ip| ip.to_string())
                .unwrap_or_else(|| "127.0.0.1".to_string());
            println!("http://{host}:{port}");
            Ok(())
        }
        RemoteAction::Status => {
            let port = remote_port(&config.remote.bind);
            let host = local_ipv4()
                .map(|ip| ip.to_string())
                .unwrap_or_else(|| "127.0.0.1".to_string());
            let source = remote_token_source(config);
            println!("local daemon : http://{} (loopback — token not required)", config.daemon_bind);
            println!(
                "remote bind  : {} (start: apsis-shell daemon --remote)",
                config.remote.bind
            );
            println!("remote token : {}", source);
            println!("token file   : {}", path.display());
            println!("remote URL   : http://{host}:{port}");
            if source == "not configured" {
                println!("next step    : apsis-shell remote token");
            } else {
                println!(
                    "remote usage : APSIS_DAEMON={host}:{port} APSIS_REMOTE_TOKEN=$(cat {}) apsis-shell status",
                    path.display()
                );
            }
            Ok(())
        }
    }
}

fn cmd_config(config: &Config) -> Result<()> {
    // never dump secrets; Config holds no credentials by design.
    println!("{}", toml_like(config));
    Ok(())
}

fn toml_like(c: &Config) -> String {
    let mut out = String::new();
    out.push_str(&format!("engine_url = \"{}\"\n", c.engine_url));
    out.push_str(&format!("model = \"{}\"\n", c.model));
    out.push_str(&format!("profile = \"{}\"\n", c.profile));
    out.push_str(&format!("effort = \"{}\"\n", c.effort));
    out.push_str(&format!("temperature = {}\n", c.temperature));
    out.push_str(&format!("context_window = {}\n", c.context_window));
    out.push_str(&format!("sandbox_mode = \"{}\"\n", c.sandbox_mode));
    out.push_str(&format!("approval_policy = \"{}\"\n", c.approval_policy));
    out.push_str(&format!("auto_memory = {}\n", c.auto_memory));
    out.push_str(&format!("daemon_bind = \"{}\"\n", c.daemon_bind));
    out.push_str(&format!("auto_classifier = {}\n", c.auto_classifier));
    out.push_str(&format!("lsp_enabled = {}\n", c.lsp.enabled));
    out.push_str("[remote]\n");
    out.push_str(&format!("bind = \"{}\"\n", c.remote.bind));
    out.push_str(&format!("token_file = \"{}\"\n", c.remote.token_file.display()));
    out.push_str(&format!(
        "token = \"{}\"\n",
        if c.remote.token.trim().is_empty() { "" } else { "<redacted>" }
    ));
    out.push_str(&format!("sessions_dir = \"{}\"\n", c.sessions_dir.display()));
    out.push_str(&format!("secondary_engine_url = {:?}\n", c.secondary_engine_url));
    out.push_str("[permissions]\n");
    for (name, list) in [
        ("allow", &c.permission_rules.allow),
        ("ask", &c.permission_rules.ask),
        ("deny", &c.permission_rules.deny),
    ] {
        let items: Vec<String> = list.iter().map(|s| format!("\"{}\"", s.replace('"', "\\\""))).collect();
        out.push_str(&format!("{name} = [{}]\n", items.join(", ")));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use apsis_shell_core::{ApprovalPolicy, SandboxMode};

    #[test]
    fn run_flags_validate_format_mode_effort_and_permission() {
        let mut cfg = Config::default();
        assert_eq!(
            apply_run_options(&mut cfg, "Stream-JSON", Some("plan"), Some("xhigh"), Some("yolo"))
                .unwrap(),
            "stream-json"
        );
        assert_eq!(cfg.effort.to_string(), "xhigh");
        assert_eq!(cfg.sandbox_mode, SandboxMode::FullAccess);
        assert_eq!(cfg.approval_policy, ApprovalPolicy::Unattended);

        apply_run_options(&mut cfg, "text", None, None, Some("safe")).unwrap();
        assert_eq!(cfg.sandbox_mode, SandboxMode::ReadOnly);
        assert_eq!(cfg.approval_policy, ApprovalPolicy::Ask);

        apply_run_options(&mut cfg, "json", Some("goal"), None, Some("never")).unwrap();
        assert_eq!(cfg.sandbox_mode, SandboxMode::WorkspaceWrite);
        assert_eq!(cfg.approval_policy, ApprovalPolicy::Never);

        assert!(apply_run_options(&mut cfg, "yaml", None, None, None).is_err());
        assert!(apply_run_options(&mut cfg, "text", Some("chaos"), None, None).is_err());
        assert!(apply_run_options(&mut cfg, "text", None, Some("turbo"), None).is_err());
        assert!(apply_run_options(&mut cfg, "text", None, None, Some("root")).is_err());
    }
}

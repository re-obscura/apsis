//! REST + SSE route handlers and shared `DaemonState` for `apsis-shelld`.

use crate::server::{match_route, HttpRequest, HttpResponse, SSE_KEEPALIVE_INTERVAL};
use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use std::collections::{HashMap, VecDeque};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::Duration;
use apsis_shell_core::{
    canonical_tools_json, prefix_stats, AgentEvent, AgentMode, AgentSession, ApprovalPolicy,
    CacheAudit, CacheGuard, Config, ContextBreakdown, Effort, EngineClient, EngineStatsSnapshot,
    PermissionGuard, QueuedPromptInfo, SandboxMode, SessionMeta, SessionStore, StepMetric,
    SubagentSummary, TodoItem, STATIC_SYSTEM_PROMPT,
};

const TOK_HISTORY_LEN: usize = 60;
const SSE_POLL_TIMEOUT: Duration = Duration::from_millis(200);
const SCHEDULE_TICK_MS: u64 = 200;
static SCHEDULE_SEQ: AtomicU64 = AtomicU64::new(1);

/// A scheduled prompt (daemon-level cron-lite): repeating `every_ms` or one-shot `at_ms`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScheduleEntry {
    pub id: String,
    pub prompt: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub every_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub at_ms: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_id: Option<String>,
    #[serde(default = "default_schedule_enabled")]
    pub enabled: bool,
    #[serde(default)]
    pub created_at_ms: u64,
    #[serde(default)]
    pub last_run_ms: Option<u64>,
    #[serde(default)]
    pub next_run_ms: Option<u64>,
    #[serde(default)]
    pub run_count: u64,
}

fn default_schedule_enabled() -> bool {
    true
}

/// Expands a leading `~` or `~/...` using the current user's home directory.
fn expand_tilde(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home);
        }
    }
    if let Some(rest) = trimmed.strip_prefix("~/") {
        if let Some(home) = std::env::var_os("HOME") {
            return PathBuf::from(home).join(rest);
        }
    }
    PathBuf::from(trimmed)
}

/// Validates a workspace path from a request and resolves relative paths against `base`.
fn resolve_workspace_path(raw: &str, base: &Path) -> std::result::Result<PathBuf, String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err("missing non-empty 'cwd'".to_string());
    }
    let mut candidate = expand_tilde(trimmed);
    if candidate.is_relative() {
        candidate = base.join(candidate);
    }
    let canonical = std::fs::canonicalize(&candidate)
        .map_err(|e| format!("cannot resolve directory '{}': {e}", candidate.display()))?;
    if !canonical.is_dir() {
        return Err(format!("not a directory: {}", canonical.display()));
    }
    Ok(canonical)
}


/// Per-session durable prompt queue file (`<session_dir>/queue.json`).
fn queue_file_path(session_dir: &Path) -> PathBuf {
    session_dir.join("queue.json")
}

fn load_persisted_queue(path: &Path) -> VecDeque<QueuedPromptInfo> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return VecDeque::new();
    };
    match serde_json::from_str::<Vec<QueuedPromptInfo>>(&raw) {
        Ok(items) => items
            .into_iter()
            .filter(|i| !i.text.trim().is_empty())
            .collect(),
        Err(_) => VecDeque::new(),
    }
}

fn save_persisted_queue(path: &Path, items: &VecDeque<QueuedPromptInfo>) {
    let Some(parent) = path.parent() else {
        return;
    };
    let _ = std::fs::create_dir_all(parent);
    let list: Vec<&QueuedPromptInfo> = items.iter().collect();
    let body = serde_json::to_string_pretty(&list).unwrap_or_else(|_| "[]".to_string());
    let tmp = path.with_extension("json.tmp");
    if std::fs::write(&tmp, format!("{body}\n")).is_ok() {
        let _ = std::fs::rename(&tmp, path);
    }
}

fn max_queue_seq(items: &VecDeque<QueuedPromptInfo>) -> u64 {
    items
        .iter()
        .filter_map(|i| i.id.strip_prefix('q'))
        .filter_map(|n| n.parse::<u64>().ok())
        .max()
        .unwrap_or(0)
        + 1
}

fn now_ms() -> u64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

fn load_schedules(path: &std::path::Path) -> Vec<ScheduleEntry> {
    let Ok(raw) = std::fs::read_to_string(path) else {
        return Vec::new();
    };
    let mut list: Vec<ScheduleEntry> = serde_json::from_str(&raw).unwrap_or_default();
    let now = now_ms();
    for entry in &mut list {
        if entry.enabled && entry.next_run_ms.is_none() {
            entry.next_run_ms = match (entry.every_ms, entry.at_ms) {
                (Some(every), _) => Some(entry.created_at_ms.saturating_add(every)),
                (None, Some(at)) => Some(at.max(now)),
                _ => None,
            };
        }
    }
    list
}

fn save_schedules(path: &std::path::Path, list: &[ScheduleEntry]) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let body = serde_json::to_string_pretty(list).unwrap_or_else(|_| "[]".to_string());
    std::fs::write(path, format!("{body}\n"))
}

#[derive(Debug, Clone)]
struct SessionView {
    meta: SessionMeta,
    mode: AgentMode,
    goal: Option<String>,
    effort: Effort,
    temperature: f32,
    sandbox: SandboxMode,
    approval: ApprovalPolicy,
    context_tokens_est: usize,
    context_breakdown: ContextBreakdown,
    step_metrics: Vec<StepMetric>,
    todos: Vec<TodoItem>,
    subagents: Vec<SubagentSummary>,
    last_cache_audit: Option<CacheAudit>,
    base_fingerprint: String,
}

impl SessionView {
    fn from_agent(agent: &AgentSession) -> Self {
        let (mode, goal) = agent.mode();
        let (sandbox, approval) = agent.permissions();
        let effort = agent.effort();
        let tools_json = canonical_tools_json();
        let base_fingerprint = CacheGuard::new(effort, STATIC_SYSTEM_PROMPT, &tools_json)
            .base_fingerprint()
            .to_string();
        Self {
            meta: agent.session().meta().clone(),
            mode,
            goal: goal.map(ToOwned::to_owned),
            effort,
            temperature: agent.temperature(),
            sandbox,
            approval,
            context_tokens_est: agent.context_tokens_estimate(),
            context_breakdown: agent.context_breakdown(),
            step_metrics: agent.step_metrics(),
            todos: agent.todos(),
            subagents: agent.subagent_summaries(),
            last_cache_audit: agent.last_cache_audit().cloned(),
            base_fingerprint,
        }
    }
}

fn subagents_json(summaries: &[SubagentSummary]) -> Vec<Value> {
    summaries.iter().map(SubagentSummary::to_json_value).collect()
}

/// Sorted relative file paths under `workspace` (bounded, skips build/VCS/hidden dirs).
fn list_workspace_files(workspace: &std::path::Path, limit: usize) -> Vec<String> {
    fn walk(dir: &std::path::Path, root: &std::path::Path, out: &mut Vec<String>, limit: usize) {
        if out.len() >= limit {
            return;
        }
        let Ok(rd) = std::fs::read_dir(dir) else {
            return;
        };
        let mut entries: Vec<std::path::PathBuf> = rd
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        entries.sort();
        for path in entries {
            if out.len() >= limit {
                return;
            }
            let name = path.file_name().and_then(|n| n.to_str()).unwrap_or("");
            if path.is_dir() {
                if name.starts_with('.')
                    || matches!(
                        name,
                        "target" | "node_modules" | "dist" | "build" | "vendor" | "out"
                    )
                {
                    continue;
                }
                walk(&path, root, out, limit);
            } else if path.is_file() {
                if let Ok(rel) = path.strip_prefix(root) {
                    out.push(rel.to_string_lossy().replace('\\', "/"));
                }
            }
        }
    }
    let mut out = Vec::new();
    walk(workspace, workspace, &mut out, limit);
    out
}

fn url_decode_query(raw: &str) -> String {
    let bytes = raw.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0usize;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Character-safe snippet around a byte offset (offset may land mid-UTF8 for lowercased strings).
fn snippet_around(text: &str, pos: usize, radius: usize) -> String {
    let chars: Vec<char> = text.chars().collect();
    let total = chars.len();
    // Map byte pos to a rough char index; clamp safely.
    let approx = text[..pos.min(text.len())].chars().count();
    let start = approx.saturating_sub(radius / 2);
    let end = (approx + radius).min(total);
    let mut out = String::new();
    if start > 0 {
        out.push('…');
    }
    for ch in &chars[start..end] {
        if *ch == '\n' {
            out.push(' ');
        } else {
            out.push(*ch);
        }
    }
    if end < total {
        out.push('…');
    }
    out
}

/// Clears the busy flag and starts the next queued prompt, if any.
fn finish_turn_and_drain(slot: &Arc<SessionSlot>, active: &Arc<AtomicBool>) {
    active.store(false, Ordering::Relaxed);
    slot.busy.store(false, Ordering::SeqCst);
    if slot.queue.lock().map(|q| q.is_empty()).unwrap_or(true) {
        return;
    }
    if slot
        .busy
        .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
        .is_err()
    {
        return;
    }
    let Some(next) = slot.pop_next_queued() else {
        slot.busy.store(false, Ordering::SeqCst);
        return;
    };
    let slot_bg = Arc::clone(slot);
    let active_bg = Arc::clone(active);
    let spawn = thread::Builder::new()
        .name("apsis-shell-daemon-turn-queued".to_string())
        .spawn(move || {
            {
                let mut agent = slot_bg.agent.lock().expect("lock agent");
                let _ = agent.run_prompt(&next.text);
                slot_bg.refresh_view(&agent);
            }
            finish_turn_and_drain(&slot_bg, &active_bg);
        });
    if let Err(e) = spawn {
        slot.busy.store(false, Ordering::SeqCst);
        eprintln!("failed to spawn queued turn worker: {e}");
    }
}

/// Thread-safe handle around one live `AgentSession` with non-blocking cancellation,
/// approval resolution, cached telemetry view, and SSE fanout.
pub struct SessionSlot {
    pub id: String,
    agent: Mutex<AgentSession>,
    busy: AtomicBool,
    cancel: Arc<AtomicBool>,
    approvals: Arc<Mutex<HashMap<String, mpsc::Sender<bool>>>>,
    approval_meta: Arc<Mutex<HashMap<String, (String, Value)>>>,
    approval_feedback: Arc<Mutex<HashMap<String, String>>>,
    questions: Arc<Mutex<HashMap<String, mpsc::Sender<Value>>>>,
    workspace: Mutex<PathBuf>,
    permissions: Arc<Mutex<PermissionGuard>>,
    subscribers: Arc<Mutex<Vec<mpsc::Sender<AgentEvent>>>>,
    view: Arc<Mutex<SessionView>>,
    queue: Mutex<VecDeque<QueuedPromptInfo>>,
    queue_seq: AtomicU64,
    queue_file: PathBuf,
    steering: Arc<Mutex<VecDeque<String>>>,
}

impl SessionSlot {
    fn new(
        mut agent: AgentSession,
        tok_history: Arc<Mutex<VecDeque<f32>>>,
    ) -> Arc<Self> {
        let id = agent.session().id().to_string();
        let cancel = agent.cancel_handle();
        let steering = agent.steer_handle();
        let approvals = agent.approval_handle();
        let approval_meta = agent.approval_meta_handle();
        let approval_feedback = agent.approval_feedback_handle();
        let questions = agent.question_handle();
        let workspace = agent.workspace_path().to_path_buf();
        let permissions = agent.permissions_handle();
        let view = Arc::new(Mutex::new(SessionView::from_agent(&agent)));
        let subscribers: Arc<Mutex<Vec<mpsc::Sender<AgentEvent>>>> =
            Arc::new(Mutex::new(Vec::new()));
        let subagents_bg = agent.subagents_handle();
        let queue_file = queue_file_path(agent.session().dir());
        let persisted_queue = load_persisted_queue(&queue_file);
        let queue_seq = max_queue_seq(&persisted_queue);

        let rx = agent.subscribe();
        let subs_bg = Arc::clone(&subscribers);
        let view_bg = Arc::clone(&view);
        let hist_bg = Arc::clone(&tok_history);
        let slot_id = id.clone();

        let _ = thread::Builder::new()
            .name(format!("apsis-ev-{}", &slot_id[..slot_id.len().min(8)]))
            .spawn(move || {
                while let Ok(ev) = rx.recv() {
                    match &ev {
                        AgentEvent::StepFinished {
                            decode_tok_s,
                            cache_audit,
                            context_tokens_est,
                            context_breakdown,
                            ..
                        } => {
                            let subagents = subagents_bg.summaries();
                            if let Ok(mut v) = view_bg.lock() {
                                v.last_cache_audit = Some(cache_audit.clone());
                                v.context_tokens_est = *context_tokens_est;
                                v.context_breakdown = context_breakdown.clone();
                                v.subagents = subagents;
                            }
                            if *decode_tok_s > 0.0 {
                                push_tok_sample(&hist_bg, *decode_tok_s as f32);
                            }
                        }
                        AgentEvent::TodoUpdated { todos } => {
                            if let Ok(mut v) = view_bg.lock() {
                                v.todos = todos.clone();
                            }
                        }
                        AgentEvent::ModeUpdated { mode, goal } => {
                            if let Ok(mut v) = view_bg.lock() {
                                v.mode = *mode;
                                v.goal = goal.clone();
                            }
                        }
                        AgentEvent::ToolCallFinished { .. } => {
                            let subagents = subagents_bg.summaries();
                            if let Ok(mut v) = view_bg.lock() {
                                v.subagents = subagents;
                            }
                        }
                        _ => {}
                    }
                    if let Ok(mut subs) = subs_bg.lock() {
                        subs.retain(|tx| tx.send(ev.clone()).is_ok());
                    }
                }
            });

        Arc::new(Self {
            id,
            agent: Mutex::new(agent),
            busy: AtomicBool::new(false),
            cancel,
            approvals,
            approval_meta,
            approval_feedback,
            questions,
            workspace: Mutex::new(workspace),
            permissions,
            subscribers,
            view,
            queue: Mutex::new(persisted_queue),
            queue_seq: AtomicU64::new(queue_seq),
            queue_file,
            steering,
        })
    }

    fn subscribe(&self) -> mpsc::Receiver<AgentEvent> {
        let (tx, rx) = mpsc::channel();
        self.subscribers.lock().expect("lock subscribers").push(tx);
        rx
    }

    fn broadcast(&self, ev: AgentEvent) {
        self.subscribers
            .lock()
            .expect("lock subscribers")
            .retain(|tx| tx.send(ev.clone()).is_ok());
    }

    fn resolve_question(&self, request_id: &str, answer: Value) -> bool {
        let sender = self
            .questions
            .lock()
            .expect("lock questions")
            .remove(request_id);
        match sender {
            Some(tx) => tx.send(answer).is_ok(),
            None => false,
        }
    }

    fn queue_snapshot(&self) -> Vec<QueuedPromptInfo> {
        self.queue.lock().expect("lock queue").iter().cloned().collect()
    }

    fn broadcast_queue(&self) {
        self.persist_queue();
        self.broadcast(AgentEvent::QueueUpdated {
            items: self.queue_snapshot(),
        });
    }

    fn persist_queue(&self) {
        let items = self.queue.lock().expect("lock queue");
        save_persisted_queue(&self.queue_file, &items);
    }

    fn push_steer(&self, text: &str) -> bool {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return false;
        }
        match self.steering.lock() {
            Ok(mut q) => {
                q.push_back(trimmed.to_string());
                true
            }
            Err(_) => false,
        }
    }

    fn enqueue_prompt(&self, text: &str, manual: bool) -> QueuedPromptInfo {
        let seq = self.queue_seq.fetch_add(1, Ordering::SeqCst);
        let item = QueuedPromptInfo {
            id: format!("q{seq}"),
            text: text.to_string(),
            created_at_ms: SessionStore::now_ms(),
            manual,
        };
        self.queue.lock().expect("lock queue").push_back(item.clone());
        self.broadcast_queue();
        item
    }

    fn pop_next_queued(&self) -> Option<QueuedPromptInfo> {
        let mut q = self.queue.lock().expect("lock queue");
        let pos = q.iter().position(|item| !item.manual)?;
        let item = q.remove(pos);
        drop(q);
        self.broadcast_queue();
        item
    }

    fn remove_queued(&self, qid: &str) -> bool {
        let mut q = self.queue.lock().expect("lock queue");
        let before = q.len();
        q.retain(|item| item.id != qid);
        let removed = q.len() < before;
        drop(q);
        if removed {
            self.broadcast_queue();
        }
        removed
    }

    fn edit_queued(&self, qid: &str, text: &str) -> Option<QueuedPromptInfo> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut q = self.queue.lock().expect("lock queue");
        let mut updated = None;
        for item in q.iter_mut() {
            if item.id == qid {
                item.text = trimmed.to_string();
                updated = Some(item.clone());
                break;
            }
        }
        drop(q);
        if updated.is_some() {
            self.broadcast_queue();
        }
        updated
    }

    fn clear_queue(&self) -> usize {
        let mut q = self.queue.lock().expect("lock queue");
        let n = q.len();
        q.clear();
        drop(q);
        if n > 0 {
            self.broadcast_queue();
        }
        n
    }

    fn phase_string(&self, engine_running: bool) -> &'static str {
        let busy = self.busy.load(Ordering::Relaxed);
        if !busy {
            return if engine_running { "idle" } else { "offline" };
        }
        let approvals = self.approvals.lock().map(|m| m.len()).unwrap_or(0);
        let questions = self.questions.lock().map(|m| m.len()).unwrap_or(0);
        if questions > 0 {
            "waiting_input"
        } else if approvals > 0 {
            "waiting_approval"
        } else {
            "streaming"
        }
    }

    fn refresh_view(&self, agent: &AgentSession) {
        let next = SessionView::from_agent(agent);
        *self.view.lock().expect("lock view") = next;
    }

    fn snapshot_view(&self) -> SessionView {
        self.view.lock().expect("lock view").clone()
    }

    fn workspace_path(&self) -> PathBuf {
        self.workspace.lock().expect("lock workspace").clone()
    }

    fn resolve_approval(
        &self,
        request_id: &str,
        approved: bool,
        always: bool,
        always_tool: Option<&str>,
        feedback: &str,
    ) -> bool {
        let workspace = self.workspace_path();
        if !approved && !feedback.trim().is_empty() {
            self.approval_feedback
                .lock()
                .expect("lock approval_feedback")
                .insert(request_id.to_string(), feedback.trim().to_string());
        }
        if approved && always {
            let meta = self
                .approval_meta
                .lock()
                .expect("lock approval_meta")
                .get(request_id)
                .cloned();
            let rules = if let Some((tool, args)) = meta {
                apsis_shell_core::rules_for_always(&tool, &args, &workspace)
            } else if let Some(tool) = always_tool {
                vec![apsis_shell_core::PermissionRule::from_tool(
                    apsis_shell_core::RuleEffect::Allow,
                    tool,
                )]
            } else {
                Vec::new()
            };
            if !rules.is_empty() {
                self.permissions
                    .lock()
                    .expect("lock permissions")
                    .add_rules(rules.clone());
                for rule in &rules {
                    let _ = apsis_shell_core::save_rule_persistent(&workspace, rule);
                }
            }
        }
        let sender = self
            .approvals
            .lock()
            .expect("lock approvals")
            .remove(request_id);
        match sender {
            Some(tx) => {
                let sent = tx.send(approved).is_ok();
                self.broadcast(AgentEvent::ApprovalResolved {
                    request_id: request_id.to_string(),
                    approved,
                });
                sent
            }
            None => false,
        }
    }
}

/// Shared daemon state backing all `/api/*` HTTP + SSE routes.
pub struct DaemonState {
    pub config: Config,
    pub workspace: PathBuf,
    engine_client: EngineClient,
    sessions: Mutex<HashMap<String, Arc<SessionSlot>>>,
    active_session_id: Mutex<String>,
    managed_engine: Mutex<Option<Child>>,
    tok_history: Arc<Mutex<VecDeque<f32>>>,
    last_engine_stats: Arc<Mutex<Option<EngineStatsSnapshot>>>,
    engine_active: Arc<AtomicBool>,
    engine_running: Arc<AtomicBool>,
    shutdown: Arc<AtomicBool>,
    schedule_path: PathBuf,
    schedules: Mutex<Vec<ScheduleEntry>>,
    remote_token: Option<String>,
}

impl DaemonState {
    pub fn new(config: Config, workspace: PathBuf, shutdown: Arc<AtomicBool>) -> Result<Arc<Self>> {
        let engine_client = EngineClient::new(config.engine_url.clone());
        let tok_history = Arc::new(Mutex::new(VecDeque::with_capacity(TOK_HISTORY_LEN)));
        let last_engine_stats = Arc::new(Mutex::new(None));
        let engine_active = Arc::new(AtomicBool::new(false));
        // Optimistic until the first poll confirms or rejects connectivity.
        let engine_running = Arc::new(AtomicBool::new(true));

        // Reuse existing latest session if available, otherwise create a fresh initial session.
        let initial_store = match SessionStore::list(&config.sessions_dir) {
            Ok(list) if !list.is_empty() => SessionStore::open(&config.sessions_dir, &list[0].id)
                .or_else(|_| {
                    SessionStore::create(
                        &config.sessions_dir,
                        &workspace,
                        &config.model,
                        config.effort,
                        None,
                    )
                })?,
            _ => SessionStore::create(
                &config.sessions_dir,
                &workspace,
                &config.model,
                config.effort,
                None,
            )?,
        };
        let initial_id = initial_store.id().to_string();
        let initial_agent = AgentSession::new(config.clone(), workspace.clone(), initial_store);
        let initial_slot = SessionSlot::new(initial_agent, Arc::clone(&tok_history));

        let mut sessions = HashMap::new();
        sessions.insert(initial_id.clone(), initial_slot);

        let schedule_path = workspace.join(".apsis").join("schedules.json");
        let schedules = load_schedules(&schedule_path);
        let remote_token = config.remote_token();

        let state = Arc::new(Self {
            config,
            workspace,
            engine_client,
            sessions: Mutex::new(sessions),
            active_session_id: Mutex::new(initial_id),
            managed_engine: Mutex::new(None),
            tok_history,
            last_engine_stats,
            engine_active,
            engine_running,
            shutdown,
            schedule_path,
            schedules: Mutex::new(schedules),
            remote_token,
        });

        Ok(state)
    }

    /// Start background `/v1/stats` poller feeding `tok_history`, `last_engine_stats`,
    /// and the `engine_running` health flag.
    pub fn start_stats_poller(self: &Arc<Self>) -> thread::JoinHandle<()> {
        let hist = Arc::clone(&self.tok_history);
        let stats_slot = Arc::clone(&self.last_engine_stats);
        let active = Arc::clone(&self.engine_active);
        let active_cb = Arc::clone(&self.engine_active);
        let running_cb = Arc::clone(&self.engine_running);
        let stop = Arc::clone(&self.shutdown);
        EngineClient::spawn_stats_poller_with_error(
            self.config.engine_url.clone(),
            250,
            1_000,
            stop,
            active,
            move |res| match res {
                Ok(snap) => {
                    running_cb.store(true, Ordering::Relaxed);
                    let is_busy = snap
                        .request
                        .as_ref()
                        .map(|r| r.state != "idle" && !r.state.is_empty())
                        .unwrap_or(false)
                        || (snap.state != "idle" && !snap.state.is_empty());
                    active_cb.store(is_busy, Ordering::Relaxed);
                    let tok_s = snap
                        .request
                        .as_ref()
                        .map(|r| r.tok_s)
                        .filter(|v| *v > 0.0)
                        .or_else(|| snap.last.as_ref().map(|l| l.tok_s).filter(|v| *v > 0.0));
                    if let Some(ts) = tok_s {
                        push_tok_sample(&hist, ts as f32);
                    }
                    if let Ok(mut guard) = stats_slot.lock() {
                        *guard = Some(snap);
                    }
                }
                Err(_) => {
                    running_cb.store(false, Ordering::Relaxed);
                    active_cb.store(false, Ordering::Relaxed);
                    if let Ok(mut guard) = stats_slot.lock() {
                        *guard = None;
                    }
                }
            },
        )
    }

    /// Cleanly shut down all active sessions and any managed engine child process.
    pub fn shutdown_all(&self) {
        self.shutdown.store(true, Ordering::Relaxed);
        let slots: Vec<Arc<SessionSlot>> = self
            .sessions
            .lock()
            .expect("lock sessions")
            .values()
            .cloned()
            .collect();
        for slot in slots {
            slot.cancel.store(true, Ordering::Relaxed);
            if let Ok(mut agent) = slot.agent.try_lock() {
                agent.shutdown();
            }
        }
        let mut child_opt = self.managed_engine.lock().expect("lock managed_engine");
        if let Some(mut child) = child_opt.take() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }

    pub fn active_session_id(&self) -> String {
        self.active_session_id
            .lock()
            .expect("lock active_session_id")
            .clone()
    }

    fn resolve_session_id(&self, id: &str) -> String {
        if id == "default" || id == "active" {
            self.active_session_id()
        } else {
            id.to_string()
        }
    }

    fn get_or_open_session(&self, id: &str) -> Result<Arc<SessionSlot>, HttpResponse> {
        let resolved_id = self.resolve_session_id(id);

        if let Some(slot) = self
            .sessions
            .lock()
            .expect("lock sessions")
            .get(&resolved_id)
            .cloned()
        {
            return Ok(slot);
        }

        let store = SessionStore::open(&self.config.sessions_dir, &resolved_id)
            .map_err(|_| HttpResponse::error(404, format!("session '{resolved_id}' not found")))?;
        let session_cwd = store.meta().cwd.clone();
        let workspace = if session_cwd.as_os_str().is_empty() {
            self.workspace.clone()
        } else {
            session_cwd
        };
        let agent = AgentSession::new(self.config.clone(), workspace, store);
        let slot = SessionSlot::new(agent, Arc::clone(&self.tok_history));
        self.sessions
            .lock()
            .expect("lock sessions")
            .insert(resolved_id, Arc::clone(&slot));
        Ok(slot)
    }

    fn active_slot(&self) -> Option<Arc<SessionSlot>> {
        let id = self.active_session_id();
        self.sessions.lock().expect("lock sessions").get(&id).cloned()
    }

    /// Working directory of the active session, falling back to the daemon default.
    fn active_workspace(&self) -> PathBuf {
        if let Some(slot) = self.active_slot() {
            return slot.workspace_path();
        }
        self.workspace.clone()
    }

    fn create_session(
        &self,
        title: Option<&str>,
        effort: Option<Effort>,
        cwd: Option<&Path>,
    ) -> Result<SessionMeta> {
        let eff = effort.unwrap_or(self.config.effort);
        let target = cwd
            .map(Path::to_path_buf)
            .unwrap_or_else(|| self.active_workspace());
        let store = SessionStore::create(
            &self.config.sessions_dir,
            &target,
            &self.config.model,
            eff,
            title,
        )?;
        let meta = store.meta().clone();
        let id = meta.id.clone();
        let agent = AgentSession::new(self.config.clone(), target, store);
        let slot = SessionSlot::new(agent, Arc::clone(&self.tok_history));
        self.sessions
            .lock()
            .expect("lock sessions")
            .insert(id.clone(), slot);
        *self.active_session_id.lock().expect("lock active_session_id") = id;
        Ok(meta)
    }

    /// Main HTTP/1.1 + SSE router.
    fn remote_authorized(&self, req: &HttpRequest) -> bool {
        let Some(expected) = &self.remote_token else {
            return true;
        };
        // Loopback/local requests stay trusted; remote peers must present the bearer token.
        let is_loopback = req
            .remote_addr
            .map(|addr| addr.ip().is_loopback())
            .unwrap_or(true);
        if is_loopback {
            return true;
        }
        let supplied = req
            .header("authorization")
            .and_then(|v| {
                v.strip_prefix("Bearer ")
                    .or_else(|| v.strip_prefix("bearer "))
            })
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| req.query_param("token").map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or("");
        constant_time_eq(supplied.as_bytes(), expected.as_bytes())
    }

    pub fn handle_request(self: &Arc<Self>, req: HttpRequest) -> HttpResponse {
        let method = req.method.as_str();
        let path = req.path.as_str();
        if !self.remote_authorized(&req) {
            return HttpResponse::error(
                401,
                "unauthorized: remote requests require Authorization: Bearer <token> or ?token=<token>",
            );
        }

        // Exact static routes
        match (method, path) {
            ("GET", "/api/health") => return self.route_health(),
            ("GET", "/api/telemetry") => return self.route_telemetry(),
            ("GET", "/api/sessions") => return self.route_list_sessions(),
            ("POST", "/api/sessions") => return self.route_create_session(&req),
            ("GET", "/api/mcp") => return self.route_mcp_list(),
            ("POST", "/api/mcp/reload") => return self.route_mcp_reload(),
            ("GET", "/api/skills") => return self.route_skills(),
            ("GET", "/api/commands") => return self.route_commands(),
            ("GET", "/api/plugins") => return self.route_plugins(),
            ("GET", "/api/agents") => return self.route_agents(),
            ("GET", "/api/files") => return self.route_files(req.query_param("q")),
            ("GET", "/api/vcs/diff") => return self.route_vcs_diff(),
            ("GET", "/api/schedules") => return self.route_schedules_list(),
            ("POST", "/api/schedules") => return self.route_schedule_create(&req),
            ("GET", "/api/workflows") => return self.route_workflows_list(),
            ("GET", "/api/workflows/runs") => {
                return self.route_workflow_runs(req.query_param("limit"))
            }
            ("POST", "/api/engine/start") => return self.route_engine_start(),
            ("POST", "/api/engine/stop") => return self.route_engine_stop(),
            ("POST", "/api/engine/load") => return self.route_engine_load(),
            ("POST", "/api/engine/unload") => return self.route_engine_unload(),
            _ => {}
        }

        if method == "GET" && path == "/api/sessions/search" {
            return self.route_sessions_search(req.query_param("q").unwrap_or(""));
        }

        if let Some(params) = match_route("/api/workflows/:name/run", path) {
            let name = params["name"];
            return match method {
                "POST" => self.route_workflow_run(name, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/workflows/:name", path) {
            let name = params["name"];
            return match method {
                "GET" => self.route_workflow_get(name),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/schedules/:id", path) {
            let id = params["id"];
            return match method {
                "PATCH" => self.route_schedule_update(id, &req),
                "DELETE" => self.route_schedule_delete(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/schedules/:id/run", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_schedule_run(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }

        // Parameterized session routes
        if let Some(params) = match_route("/api/sessions/:id", path) {
            let id = params["id"];
            return match method {
                "GET" => self.route_get_session(id),
                "PATCH" => self.route_rename_session(id, &req),
                "DELETE" => self.route_delete_session(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/rename", path) {
            let id = params["id"];
            return match method {
                "POST" | "PATCH" => self.route_rename_session(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/diff", path) {
            let id = params["id"];
            return match method {
                "GET" => self.route_session_diff(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/rewind", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_rewind(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/prompt", path) {
            let id = params["id"].to_string();
            return match method {
                "POST" => self.route_prompt(&id, req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/command", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_command(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/cancel", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_cancel(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/approval", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_approval(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/answer", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_answer(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/steer", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_steer(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/queue", path) {
            let id = params["id"];
            return match method {
                "GET" => self.route_queue_get(id),
                "POST" => self.route_queue_add(id, &req),
                "DELETE" => self.route_queue_clear(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/queue/:qid", path) {
            let id = params["id"].to_string();
            let qid = params["qid"].to_string();
            return match method {
                "DELETE" => self.route_queue_remove(&id, &qid),
                "PATCH" => self.route_queue_edit(&id, &qid, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/plan", path) {
            let id = params["id"].to_string();
            return match method {
                "GET" => self.route_plan_get(&id),
                "PUT" | "POST" => self.route_plan_put(&id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/fork", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_fork(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/undo", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_undo(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/events", path) {
            let id = params["id"];
            return match method {
                "GET" => self.route_events(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/messages", path)
            .or_else(|| match_route("/api/sessions/:id/history", path))
        {
            let id = params["id"];
            return match method {
                "GET" => self.route_session_messages(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/select", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_select_session(id),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }
        if let Some(params) = match_route("/api/sessions/:id/cwd", path) {
            let id = params["id"];
            return match method {
                "POST" => self.route_change_cwd(id, &req),
                _ => HttpResponse::error(405, "method not allowed"),
            };
        }

        HttpResponse::error(404, format!("unknown route: {method} {path}"))
    }

    /// Starts the daemon-level schedule runner (cron-lite). Fires due prompts via the
    /// normal prompt route (auto-queues when the target session is busy).
    pub fn start_schedule_runner(self: &Arc<Self>) -> thread::JoinHandle<()> {
        let state = Arc::clone(self);
        let stop = Arc::clone(&self.shutdown);
        thread::Builder::new()
            .name("apsis-schedule-runner".to_string())
            .spawn(move || {
                while !stop.load(Ordering::Relaxed) {
                    state.tick_schedules();
                    thread::sleep(Duration::from_millis(SCHEDULE_TICK_MS));
                }
            })
            .expect("spawn schedule runner")
    }

    fn tick_schedules(self: &Arc<Self>) {
        let now = now_ms();
        let mut due: Vec<ScheduleEntry> = Vec::new();
        let mut changed = false;
        {
            let mut guard = self.schedules.lock().expect("lock schedules");
            for entry in guard.iter_mut() {
                if !entry.enabled {
                    continue;
                }
                let Some(next) = entry.next_run_ms else {
                    continue;
                };
                if next > now {
                    continue;
                }
                let fired = entry.clone();
                entry.last_run_ms = Some(now);
                entry.run_count = entry.run_count.saturating_add(1);
                if let Some(every) = entry.every_ms.filter(|v| *v > 0) {
                    // Skip missed periods without a burst of catch-up runs.
                    let mut n = entry.next_run_ms.unwrap_or(now) + every;
                    if n <= now {
                        n += ((now - n) / every + 1) * every;
                    }
                    entry.next_run_ms = Some(n);
                } else {
                    // One-shot schedule completes after firing.
                    entry.enabled = false;
                    entry.next_run_ms = None;
                }
                due.push(fired);
                changed = true;
            }
            if changed {
                let _ = save_schedules(&self.schedule_path, &guard);
            }
        }
        for entry in due {
            self.fire_schedule(&entry);
        }
    }

    fn fire_schedule(self: &Arc<Self>, entry: &ScheduleEntry) {
        let target = entry
            .session_id
            .clone()
            .filter(|v| !v.trim().is_empty())
            .unwrap_or_else(|| "active".to_string());
        let body = serde_json::to_vec(&json!({ "text": entry.prompt })).unwrap_or_default();
        let req = HttpRequest {
            method: "POST".to_string(),
            path: format!("/api/sessions/{target}/prompt"),
            query: String::new(),
            headers: HashMap::new(),
            body,
            remote_addr: None,
        };
        let _ = self.route_prompt(&target, req);
    }

    fn schedule_json(entry: &ScheduleEntry) -> Value {
        serde_json::to_value(entry).unwrap_or_else(|_| json!({}))
    }

    /// `GET /api/files?q=...`: workspace file index for GUI `@` mentions.
    fn route_files(&self, query: Option<&str>) -> HttpResponse {
        let workspace = self.active_workspace();
        let mut files = list_workspace_files(&workspace, 2000);
        if let Some(q) = query.map(str::trim).filter(|q| !q.is_empty()) {
            let needle = q.to_ascii_lowercase();
            files.retain(|f| f.to_ascii_lowercase().contains(&needle));
        }
        files.truncate(300);
        HttpResponse::json(
            200,
            &json!({ "ok": true, "files": files, "count": files.len() }),
        )
    }

    fn route_schedules_list(&self) -> HttpResponse {
        let guard = self.schedules.lock().expect("lock schedules");
        let items: Vec<Value> = guard.iter().map(Self::schedule_json).collect();
        HttpResponse::json(200, &json!({ "ok": true, "schedules": items, "count": items.len() }))
    }

    fn route_schedule_create(&self, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct Body {
            prompt: Option<String>,
            text: Option<String>,
            every_ms: Option<u64>,
            at_ms: Option<u64>,
            session_id: Option<String>,
        }
        let parsed: Body = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let prompt = parsed
            .prompt
            .or(parsed.text)
            .map(|p| p.trim().to_string())
            .unwrap_or_default();
        if prompt.is_empty() {
            return HttpResponse::error(400, "missing non-empty 'prompt'");
        }
        if parsed.every_ms.is_some() == parsed.at_ms.is_some() {
            return HttpResponse::error(
                400,
                "provide exactly one of 'every_ms' (repeating) or 'at_ms' (one-shot)",
            );
        }
        let now = now_ms();
        if let Some(every) = parsed.every_ms {
            if every < 100 {
                return HttpResponse::error(400, "'every_ms' must be at least 100 ms");
            }
        }
        if let Some(at) = parsed.at_ms {
            if at <= now {
                return HttpResponse::error(400, "'at_ms' must be in the future (unix ms)");
            }
        }
        let counter = SCHEDULE_SEQ.fetch_add(1, Ordering::Relaxed);
        let id = format!("sch-{now:x}-{counter:x}");
        let next_run_ms = parsed
            .every_ms
            .map(|e| now.saturating_add(e))
            .or(parsed.at_ms);
        let session_id = parsed
            .session_id
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let entry = ScheduleEntry {
            id,
            prompt,
            every_ms: parsed.every_ms,
            at_ms: parsed.at_ms,
            session_id,
            enabled: true,
            created_at_ms: now,
            last_run_ms: None,
            next_run_ms,
            run_count: 0,
        };
        {
            let mut guard = self.schedules.lock().expect("lock schedules");
            guard.push(entry.clone());
            if let Err(e) = save_schedules(&self.schedule_path, &guard) {
                guard.pop();
                return HttpResponse::error(500, format!("failed to persist schedule: {e}"));
            }
        }
        HttpResponse::json(201, &json!({ "ok": true, "schedule": Self::schedule_json(&entry) }))
    }

    fn route_schedule_update(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct Body {
            enabled: Option<bool>,
            every_ms: Option<u64>,
            at_ms: Option<u64>,
            prompt: Option<String>,
        }
        let parsed: Body = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let now = now_ms();
        let mut guard = self.schedules.lock().expect("lock schedules");
        let Some(entry) = guard.iter_mut().find(|e| e.id == id) else {
            return HttpResponse::error(404, format!("schedule '{id}' not found"));
        };
        if let Some(p) = parsed.prompt {
            let clean = p.trim().to_string();
            if clean.is_empty() {
                return HttpResponse::error(400, "prompt must not be empty");
            }
            entry.prompt = clean;
        }
        if let Some(every) = parsed.every_ms {
            if every < 100 {
                return HttpResponse::error(400, "'every_ms' must be at least 100 ms");
            }
            entry.every_ms = Some(every);
            entry.at_ms = None;
            if entry.enabled {
                entry.next_run_ms = Some(entry.last_run_ms.unwrap_or(now).saturating_add(every));
            }
        }
        if let Some(at) = parsed.at_ms {
            if at <= now {
                return HttpResponse::error(400, "'at_ms' must be in the future (unix ms)");
            }
            entry.at_ms = Some(at);
            entry.every_ms = None;
            if entry.enabled {
                entry.next_run_ms = Some(at);
            }
        }
        if let Some(enabled) = parsed.enabled {
            entry.enabled = enabled;
            if enabled && entry.next_run_ms.is_none() {
                entry.next_run_ms = match (entry.every_ms, entry.at_ms) {
                    (Some(every), _) => Some(now.saturating_add(every)),
                    (None, Some(at)) => Some(at),
                    _ => None,
                };
            }
        }
        let out = Self::schedule_json(entry);
        if let Err(e) = save_schedules(&self.schedule_path, &guard) {
            return HttpResponse::error(500, format!("failed to persist schedule: {e}"));
        }
        HttpResponse::json(200, &json!({ "ok": true, "schedule": out }))
    }

    fn route_schedule_delete(&self, id: &str) -> HttpResponse {
        let mut guard = self.schedules.lock().expect("lock schedules");
        let before = guard.len();
        guard.retain(|e| e.id != id);
        if guard.len() == before {
            return HttpResponse::error(404, format!("schedule '{id}' not found"));
        }
        if let Err(e) = save_schedules(&self.schedule_path, &guard) {
            return HttpResponse::error(500, format!("failed to persist schedules: {e}"));
        }
        HttpResponse::json(200, &json!({ "ok": true, "deleted": id }))
    }

    fn route_schedule_run(self: &Arc<Self>, id: &str) -> HttpResponse {
        let entry = {
            let guard = self.schedules.lock().expect("lock schedules");
            guard.iter().find(|e| e.id == id).cloned()
        };
        let Some(entry) = entry else {
            return HttpResponse::error(404, format!("schedule '{id}' not found"));
        };
        self.fire_schedule(&entry);
        HttpResponse::json(200, &json!({ "ok": true, "fired": id }))
    }

    fn route_workflows_list(&self) -> HttpResponse {
        let workspace = self.active_workspace();
        let (wfs, errors) = apsis_shell_core::workflow::discover_workflows(&workspace);
        let list: Vec<Value> = wfs
            .iter()
            .map(|(wf, path)| {
                let summary = apsis_shell_core::workflow::summary_of(wf, path);
                serde_json::to_value(summary).unwrap_or_else(|_| json!({}))
            })
            .collect();
        HttpResponse::json(200, &json!({ "ok": true, "workflows": list, "errors": errors }))
    }

    fn route_workflow_get(&self, name: &str) -> HttpResponse {
        let workspace = self.active_workspace();
        match apsis_shell_core::workflow::load_workflow(&workspace, name) {
            Ok(wf) => HttpResponse::json(200, &json!({ "ok": true, "workflow": wf })),
            Err(e) => HttpResponse::error(404, format!("workflow '{name}': {e}")),
        }
    }

    fn route_workflow_runs(&self, raw_limit: Option<&str>) -> HttpResponse {
        let limit = raw_limit
            .and_then(|v| v.parse::<usize>().ok())
            .unwrap_or(20)
            .min(100);
        let workspace = self.active_workspace();
        let runs = apsis_shell_core::workflow::list_runs(&workspace, limit);
        HttpResponse::json(200, &json!({ "ok": true, "runs": runs }))
    }

    fn route_workflow_run(&self, name: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Default, Deserialize)]
        struct RunBody {
            #[serde(default)]
            args: std::collections::BTreeMap<String, Value>,
        }
        let parsed: RunBody = if req.body.is_empty() {
            RunBody::default()
        } else {
            match serde_json::from_slice::<RunBody>(&req.body) {
                Ok(v) => v,
                Err(e) => return HttpResponse::error(400, format!("invalid workflow run body: {e}")),
            }
        };
        let workspace = self.active_workspace();
        let wf = match apsis_shell_core::workflow::load_workflow(&workspace, name) {
            Ok(w) => w,
            Err(e) => return HttpResponse::error(404, format!("workflow '{name}': {e}")),
        };
        let mut args = std::collections::BTreeMap::new();
        for (k, v) in parsed.args {
            let s = match v {
                Value::String(s) => s,
                other => other.to_string(),
            };
            args.insert(k, s);
        }
        match apsis_shell_core::workflow::run_workflow(
            &wf,
            &workspace,
            &args,
            Arc::new(std::sync::atomic::AtomicBool::new(false)),
            None,
        ) {
            Ok(run) => HttpResponse::json(200, &json!({ "ok": true, "run": run })),
            Err(e) => HttpResponse::error(400, format!("workflow run failed: {e}")),
        }
    }

    fn route_health(&self) -> HttpResponse {
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "server": "apsis-shelld",
                "version": env!("CARGO_PKG_VERSION"),
                "model": self.config.model,
            }),
        )
    }

    fn route_telemetry(&self) -> HttpResponse {
        // The background poller owns engine health. When it reports the engine offline,
        // avoid a potentially blocking stats() call and serve clean offline defaults.
        let known_running = self.engine_running.load(Ordering::Relaxed);
        let cached = self
            .last_engine_stats
            .lock()
            .expect("lock last_engine_stats")
            .clone();
        let (engine_snap, engine_running) = if !known_running {
            (EngineStatsSnapshot::default(), false)
        } else {
            match cached {
                Some(s) => (s, true),
                None => match self.engine_client.stats() {
                    Ok(s) => {
                        *self
                            .last_engine_stats
                            .lock()
                            .expect("lock last_engine_stats") = Some(s.clone());
                        self.engine_running.store(true, Ordering::Relaxed);
                        (s, true)
                    }
                    Err(_) => {
                        self.engine_running.store(false, Ordering::Relaxed);
                        (EngineStatsSnapshot::default(), false)
                    }
                },
            }
        };

        let pstats = prefix_stats();
        let history: Vec<f32> = self
            .tok_history
            .lock()
            .expect("lock tok_history")
            .iter()
            .copied()
            .collect();

        let (
            active_id,
            effort,
            base_fp,
            last_audit,
            ctx_est,
            ctx_breakdown,
            step_metrics,
            todos,
            subagents,
            mode,
            goal,
            mcp_saved,
            active_sandbox,
            active_approval,
        ) = if let Some(slot) = self.active_slot() {
            let v = slot.snapshot_view();
            let saved = slot
                .agent
                .try_lock()
                .map(|a| a.mcp_tokens_saved())
                .unwrap_or(0);
            (
                v.meta.id,
                v.effort,
                v.base_fingerprint,
                v.last_cache_audit,
                v.context_tokens_est,
                v.context_breakdown,
                v.step_metrics,
                v.todos,
                v.subagents,
                v.mode,
                v.goal,
                saved,
                v.sandbox,
                v.approval,
            )
        } else {
            let tools_json = canonical_tools_json();
            let fp = CacheGuard::new(self.config.effort, STATIC_SYSTEM_PROMPT, &tools_json)
                .base_fingerprint()
                .to_string();
            (
                String::new(),
                self.config.effort,
                fp,
                None,
                0,
                ContextBreakdown::default(),
                Vec::new(),
                Vec::new(),
                Vec::new(),
                AgentMode::Build,
                None,
                0,
                self.config.sandbox_mode,
                self.config.approval_policy,
            )
        };

        // Start from EngineStatsSnapshot fields at top level so Blood GUI `client.blood`
        // parses every field verbatim (`ok`, `loaded`, `model`, `request`, `last`, `engine`, `gpu`, `host`).
        let mut obj = match serde_json::to_value(&engine_snap) {
            Ok(Value::Object(m)) => m,
            _ => Map::new(),
        };

        obj.insert("ok".to_string(), Value::Bool(true));
        obj.insert("engine_running".to_string(), Value::Bool(engine_running));
        if !engine_running {
            obj.insert("loaded".to_string(), Value::Bool(false));
            obj.insert("state".to_string(), Value::String("offline".to_string()));
            obj.insert("model".to_string(), Value::String(self.config.model.clone()));
            obj.insert("context".to_string(), json!(self.config.context_window));
        } else if engine_snap.model.is_empty() {
            obj.insert("model".to_string(), Value::String(self.config.model.clone()));
        }
        obj.insert("effort".to_string(), json!(effort.as_str()));
        obj.insert("active_session_id".to_string(), json!(active_id));
        obj.insert(
            "cwd".to_string(),
            json!(self.active_workspace().display().to_string()),
        );
        obj.insert("tok_history".to_string(), json!(history));
        obj.insert("prefix_tokens".to_string(), json!(pstats.est_tokens));
        obj.insert("prefix_chars".to_string(), json!(pstats.total_chars));
        obj.insert("base_fingerprint".to_string(), json!(base_fp));
        obj.insert("last_cache_audit".to_string(), json!(last_audit));
        obj.insert("context_tokens_est".to_string(), json!(ctx_est));
        obj.insert("context_breakdown".to_string(), json!(ctx_breakdown));
        obj.insert("context_window".to_string(), json!(self.config.context_window));
        obj.insert(
            "compact_threshold".to_string(),
            json!(self.config.compact_trigger_tokens()),
        );
        obj.insert("step_metrics".to_string(), json!(step_metrics));
        obj.insert("todos".to_string(), json!(todos));
        obj.insert("subagents".to_string(), json!(subagents_json(&subagents)));
        obj.insert("mode".to_string(), json!(mode.as_str()));
        obj.insert("goal".to_string(), json!(goal));
        obj.insert("mcp_tokens_saved".to_string(), json!(mcp_saved));
        obj.insert("sandbox".to_string(), json!(active_sandbox.as_str()));
        obj.insert("approval".to_string(), json!(active_approval.as_str()));
        obj.insert(
            "autonomy".to_string(),
            json!(active_approval == ApprovalPolicy::Unattended),
        );
        let (phase, queue_items) = match self.active_slot() {
            Some(slot) => (
                slot.phase_string(engine_running),
                slot.queue_snapshot(),
            ),
            None => (
                if engine_running { "idle" } else { "offline" },
                Vec::new(),
            ),
        };
        obj.insert("phase".to_string(), json!(phase));
        obj.insert("queue".to_string(), json!(queue_items));
        obj.insert("queue_len".to_string(), json!(queue_items.len()));

        HttpResponse::json(200, &Value::Object(obj))
    }

    fn route_list_sessions(&self) -> HttpResponse {
        match SessionStore::list(&self.config.sessions_dir) {
            Ok(metas) => {
                // Include `turns` alias expected by Blood GUI `parse_sessions_json`.
                let items: Vec<Value> = metas
                    .into_iter()
                    .map(|m| {
                        let mut map = match serde_json::to_value(&m) {
                            Ok(Value::Object(o)) => o,
                            _ => Map::new(),
                        };
                        map.insert("turns".to_string(), json!(m.event_count));
                        Value::Object(map)
                    })
                    .collect();
                HttpResponse::json(
                    200,
                    &json!({
                        "sessions": items,
                        "active_session_id": self.active_session_id(),
                    }),
                )
            }
            Err(e) => HttpResponse::error(500, format!("failed to list sessions: {e}")),
        }
    }

    fn route_create_session(&self, req: &HttpRequest) -> HttpResponse {
        #[derive(Default, Deserialize)]
        struct Body {
            title: Option<String>,
            effort: Option<String>,
            cwd: Option<String>,
            workspace: Option<String>,
        }
        let parsed: Body = if req.body.is_empty() {
            Body::default()
        } else {
            serde_json::from_slice(&req.body).unwrap_or_default()
        };
        let effort = parsed
            .effort
            .as_deref()
            .and_then(|s| s.parse::<Effort>().ok());
        let base = self.active_workspace();
        let cwd = match parsed.cwd.or(parsed.workspace) {
            Some(raw) => match resolve_workspace_path(&raw, &base) {
                Ok(p) => Some(p),
                Err(e) => return HttpResponse::error(400, e),
            },
            None => None,
        };

        match self.create_session(parsed.title.as_deref(), effort, cwd.as_deref()) {
            Ok(meta) => HttpResponse::json(
                201,
                &json!({
                    "id": meta.id,
                    "meta": meta,
                }),
            ),
            Err(e) => HttpResponse::error(500, format!("failed to create session: {e}")),
        }
    }

    /// `GET /api/sessions/search?q=...`: full-text search over session titles and messages.
    fn route_sessions_search(&self, raw_query: &str) -> HttpResponse {
        let query = url_decode_query(raw_query).trim().to_string();
        if query.is_empty() {
            return HttpResponse::json(
                200,
                &json!({ "ok": true, "query": "", "results": [], "count": 0 }),
            );
        }
        let needle = query.to_lowercase();
        let metas = SessionStore::list(&self.config.sessions_dir).unwrap_or_default();
        let mut results: Vec<Value> = Vec::new();
        for meta in metas.into_iter().take(200) {
            let mut matches: Vec<Value> = Vec::new();
            let title_hit = meta.title.to_lowercase().contains(&needle);
            if title_hit {
                matches.push(json!({"role": "title", "seq": 0u64, "text": meta.title}));
            }
            if let Ok(store) = SessionStore::open(&self.config.sessions_dir, &meta.id) {
                let mut hit_count = 0usize;
                for ev in store.active_events_excluding_undone() {
                    if hit_count >= 3 {
                        break;
                    }
                    let (role, text) = match &ev.kind {
                        apsis_shell_core::SessionEventKind::MessageAdded { message, .. }
                            if !message.content.as_deref().unwrap_or("").is_empty() =>
                        {
                            let t = message.content.clone().unwrap_or_default();
                            // Skip injected context blocks when displaying matches: use history projection style.
                            let t = apsis_shell_core::strip_injected_context(&t);
                            (message.role.as_str().to_string(), t)
                        }
                        apsis_shell_core::SessionEventKind::AssistantTurn { message, .. } => (
                            "assistant".to_string(),
                            message.content.clone().unwrap_or_default(),
                        ),
                        _ => continue,
                    };
                    if text.is_empty() {
                        continue;
                    }
                    let lower = text.to_lowercase();
                    if let Some(pos) = lower.find(&needle) {
                        hit_count += 1;
                        let snippet = snippet_around(&text, pos, 120);
                        matches.push(json!({
                            "role": role,
                            "seq": ev.seq,
                            "text": snippet,
                        }));
                    }
                }
            }
            if !matches.is_empty() {
                let mut map = match serde_json::to_value(&meta) {
                    Ok(Value::Object(o)) => o,
                    _ => Map::new(),
                };
                map.insert("turns".to_string(), json!(meta.event_count));
                map.insert("matches".to_string(), Value::Array(matches));
                results.push(Value::Object(map));
            }
        }
        HttpResponse::json(
            200,
            &json!({ "ok": true, "query": query, "results": results, "count": results.len() }),
        )
    }

    fn route_get_session(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let view = slot.snapshot_view();
        let busy = slot.busy.load(Ordering::Relaxed);
        let events_summary = slot
            .agent
            .try_lock()
            .map(|a| {
                json!({
                    "event_count": a.session().events().len(),
                    "last_seq": a.session().last_seq(),
                    "active_messages": a.session().derive_messages(STATIC_SYSTEM_PROMPT).len(),
                })
            })
            .unwrap_or_else(|_| {
                json!({
                    "event_count": view.meta.event_count,
                    "busy": true,
                })
            });

        HttpResponse::json(
            200,
            &json!({
                "id": view.meta.id,
                "meta": view.meta,
                "busy": busy,
                "mode": view.mode.as_str(),
                "goal": view.goal,
                "effort": view.effort.as_str(),
                "temperature": view.temperature,
                "sandbox": view.sandbox.as_str(),
                "approval": view.approval.as_str(),
                "context_tokens_est": view.context_tokens_est,
                "context_breakdown": view.context_breakdown,
                "step_metrics": view.step_metrics,
                "todos": view.todos,
                "subagents": subagents_json(&view.subagents),
                "last_cache_audit": view.last_cache_audit,
                "events_summary": events_summary,
                "phase": slot.phase_string(self.engine_running.load(Ordering::Relaxed)),
                "queue": slot.queue_snapshot(),
            }),
        )
    }

    /// `GET /api/sessions/:id/messages` (alias `/history`): project the session JSONL
    /// into a GUI-ready timeline without requiring a running agent or engine.
    fn route_session_messages(&self, id: &str) -> HttpResponse {
        let resolved = self.resolve_session_id(id);
        let store = match SessionStore::open(&self.config.sessions_dir, &resolved) {
            Ok(s) => s,
            Err(_) => return HttpResponse::error(404, format!("session '{resolved}' not found")),
        };
        let tools_json = canonical_tools_json();
        let mut history = store.history(STATIC_SYSTEM_PROMPT, &tools_json);
        if let Some(slot) = self
            .sessions
            .lock()
            .expect("lock sessions")
            .get(&resolved)
            .cloned()
        {
            if let Ok(agent) = slot.agent.try_lock() {
                history.context_breakdown = agent.context_breakdown();
            }
        }
        HttpResponse::json(200, &history)
    }

    /// `POST /api/sessions/:id/select`: make an existing (or default/active) session active.
    fn route_select_session(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        *self.active_session_id.lock().expect("lock active_session_id") = slot.id.clone();
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "session_id": slot.id,
            }),
        )
    }

    /// `POST /api/sessions/:id/cwd {cwd}`: rebind the session to another working directory.
    fn route_change_cwd(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Default, Deserialize)]
        struct Body {
            cwd: Option<String>,
            path: Option<String>,
            workspace: Option<String>,
        }
        let parsed: Body = if req.body.is_empty() {
            Body::default()
        } else {
            match serde_json::from_slice(&req.body) {
                Ok(b) => b,
                Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
            }
        };
        let raw = parsed
            .cwd
            .or(parsed.path)
            .or(parsed.workspace)
            .unwrap_or_default();
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let base = slot.workspace_path();
        let target = match resolve_workspace_path(&raw, &base) {
            Ok(p) => p,
            Err(e) => return HttpResponse::error(400, e),
        };
        let mut agent = match slot.agent.try_lock() {
            Ok(a) => a,
            Err(_) => return HttpResponse::error(409, "session is busy running a turn"),
        };
        if let Err(e) = agent.set_workspace(&target) {
            return HttpResponse::error(400, format!("failed to switch workspace: {e}"));
        }
        *slot.workspace.lock().expect("lock workspace") = target.clone();
        slot.refresh_view(&agent);
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "session_id": slot.id,
                "cwd": target.display().to_string(),
            }),
        )
    }

    /// `POST /api/sessions/:id/steer`: inject a steering user message into the active turn.
    fn route_steer(self: &Arc<Self>, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct SteerBody {
            text: Option<String>,
            prompt: Option<String>,
        }
        let parsed: SteerBody = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let text = match parsed.text.or(parsed.prompt) {
            Some(t) if !t.trim().is_empty() => t,
            _ => return HttpResponse::error(400, "missing non-empty 'text' (or 'prompt') field"),
        };
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        if !slot.busy.load(Ordering::SeqCst) {
            return HttpResponse::error(409, "session is not busy; send a prompt instead");
        }
        if !slot.push_steer(&text) {
            return HttpResponse::error(500, "failed to queue steering message");
        }
        HttpResponse::json(
            202,
            &json!({ "ok": true, "steered": true, "session_id": slot.id }),
        )
    }

    fn route_prompt(self: &Arc<Self>, id: &str, req: HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct PromptBody {
            text: Option<String>,
            prompt: Option<String>,
            #[serde(default)]
            steer: bool,
        }
        let parsed: PromptBody = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let has_gui_prompt_field = parsed.prompt.is_some() && parsed.text.is_none();
        let prompt_text = match parsed.text.or(parsed.prompt) {
            Some(t) if !t.trim().is_empty() => t,
            _ => return HttpResponse::error(400, "missing non-empty 'text' (or 'prompt') field"),
        };

        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };

        if slot
            .busy
            .compare_exchange(false, true, Ordering::SeqCst, Ordering::SeqCst)
            .is_err()
        {
            if parsed.steer && slot.push_steer(&prompt_text) {
                return HttpResponse::json(
                    202,
                    &json!({
                        "ok": true,
                        "accepted": true,
                        "steered": true,
                        "session_id": slot.id,
                    }),
                );
            }
            // Busy: enqueue the prompt on the daemon side and auto-drain when the turn ends.
            let item = slot.enqueue_prompt(&prompt_text, false);
            return HttpResponse::json(
                202,
                &json!({
                    "ok": true,
                    "accepted": true,
                    "queued": true,
                    "queue_id": item.id,
                    "session_id": slot.id,
                }),
            );
        }

        // Blood GUI (`client.blood`) posts `{"prompt":"..."}` and consumes SSE directly on the POST response.
        let inline_sse = has_gui_prompt_field || req.wants_sse();
        if inline_sse {
            let rx = slot.subscribe();
            let slot_bg = Arc::clone(&slot);
            let active_flag = Arc::clone(&self.engine_active);
            active_flag.store(true, Ordering::Relaxed);
            *self.active_session_id.lock().expect("lock active_session_id") = slot.id.clone();

            thread::Builder::new()
                .name("apsis-shell-daemon-turn-sse".to_string())
                .spawn(move || {
                    let mut agent = slot_bg.agent.lock().expect("lock agent");
                    let _ = agent.run_prompt(&prompt_text);
                    slot_bg.refresh_view(&agent);
                    drop(agent);
                    finish_turn_and_drain(&slot_bg, &active_flag);
                })
                .expect("spawn turn worker");

            return HttpResponse::sse(move |sse, shutdown| {
                while !shutdown.load(Ordering::Relaxed) && !sse.is_closed() {
                    match rx.recv_timeout(SSE_POLL_TIMEOUT) {
                        Ok(ev) => {
                            let is_done = matches!(ev, AgentEvent::TurnFinished { .. });
                            if let Ok(payload) = serde_json::to_string(&ev) {
                                if !sse.send_event("agent", &payload) {
                                    break;
                                }
                            }
                            if is_done {
                                let _ = sse.send_data("[DONE]");
                                break;
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Timeout) => {
                            if !sse.maybe_keepalive(SSE_KEEPALIVE_INTERVAL) {
                                break;
                            }
                        }
                        Err(mpsc::RecvTimeoutError::Disconnected) => break,
                    }
                }
            });
        }

        // Standard async REST mode: `POST {"text":"..."}` -> 202 Accepted; events arrive on GET /events.
        let slot_bg = Arc::clone(&slot);
        let active_flag = Arc::clone(&self.engine_active);
        let session_id = slot.id.clone();
        active_flag.store(true, Ordering::Relaxed);
        *self.active_session_id.lock().expect("lock active_session_id") = session_id.clone();

        if let Err(e) = thread::Builder::new()
            .name("apsis-shell-daemon-turn".to_string())
            .spawn(move || {
                let mut agent = slot_bg.agent.lock().expect("lock agent");
                let _ = agent.run_prompt(&prompt_text);
                slot_bg.refresh_view(&agent);
                drop(agent);
                finish_turn_and_drain(&slot_bg, &active_flag);
            })
        {
            slot.busy.store(false, Ordering::SeqCst);
            self.engine_active.store(false, Ordering::Relaxed);
            return HttpResponse::error(500, format!("failed to spawn worker thread: {e}"));
        }

        HttpResponse::json(
            202,
            &json!({
                "ok": true,
                "accepted": true,
                "session_id": session_id,
            }),
        )
    }

    fn route_command(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct CmdBody {
            command: String,
        }
        let parsed: CmdBody = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };

        let trimmed = parsed.command.trim();
        if trimmed.eq_ignore_ascii_case("/cancel") {
            slot.cancel.store(true, Ordering::Relaxed);
            let cleared = slot.clear_queue();
            return HttpResponse::json(
                200,
                &json!({ "ok": true, "output": "Cancelled.", "cleared_queue": cleared }),
            );
        }
        let cmd_name = trimmed
            .strip_prefix('/')
            .unwrap_or(trimmed)
            .split_whitespace()
            .next()
            .unwrap_or("")
            .to_ascii_lowercase();
        if matches!(cmd_name.as_str(), "new" | "clear" | "fork" | "resume") {
            return HttpResponse::json(
                200,
                &json!({
                    "ok": true,
                    "output": "Use HTTP endpoints for session lifecycle in daemon mode: POST /api/sessions (new), POST /api/sessions/:id/fork (fork), POST /api/sessions/:id/select (resume).",
                }),
            );
        }

        let mut agent = match slot.agent.try_lock() {
            Ok(a) => a,
            Err(_) => {
                return HttpResponse::error(409, "session is busy running a turn");
            }
        };

        match agent.run_command(trimmed) {
            Ok(output) => {
                slot.refresh_view(&agent);
                HttpResponse::json(200, &json!({ "ok": true, "output": output }))
            }
            Err(e) => HttpResponse::json(
                400,
                &json!({ "ok": false, "error": e.to_string(), "output": e.to_string() }),
            ),
        }
    }

    fn route_cancel(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        slot.cancel.store(true, Ordering::Relaxed);
        let cleared = slot.clear_queue();
        HttpResponse::json(200, &json!({ "ok": true, "cleared_queue": cleared }))
    }

    fn route_queue_get(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let items = slot.queue_snapshot();
        HttpResponse::json(200, &json!({ "ok": true, "items": items, "count": items.len() }))
    }

    fn route_queue_add(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct Body {
            text: Option<String>,
            prompt: Option<String>,
            #[serde(default)]
            manual: bool,
        }
        let parsed: Body = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let text = match parsed.text.or(parsed.prompt) {
            Some(t) if !t.trim().is_empty() => t,
            _ => return HttpResponse::error(400, "missing non-empty 'text' (or 'prompt') field"),
        };
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let item = slot.enqueue_prompt(&text, parsed.manual);
        HttpResponse::json(202, &json!({ "ok": true, "queued": true, "item": item }))
    }

    fn route_queue_remove(&self, id: &str, qid: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let removed = slot.remove_queued(qid);
        HttpResponse::json(200, &json!({ "ok": true, "removed": removed, "queue_id": qid }))
    }

    fn route_queue_edit(&self, id: &str, qid: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct Body {
            text: Option<String>,
            prompt: Option<String>,
        }
        let parsed: Body = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let text = match parsed.text.or(parsed.prompt) {
            Some(t) if !t.trim().is_empty() => t,
            _ => return HttpResponse::error(400, "missing non-empty 'text' (or 'prompt') field"),
        };
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        match slot.edit_queued(qid, &text) {
            Some(item) => HttpResponse::json(200, &json!({ "ok": true, "item": item })),
            None => HttpResponse::error(404, format!("queue item '{qid}' not found")),
        }
    }

    fn route_queue_clear(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let cleared = slot.clear_queue();
        HttpResponse::json(200, &json!({ "ok": true, "cleared": cleared }))
    }

    fn route_approval(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct ApprovalBody {
            request_id: String,
            approved: bool,
            #[serde(default)]
            always: bool,
            tool: Option<String>,
            #[serde(default)]
            feedback: String,
        }
        let parsed: ApprovalBody = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };

        let resolved = slot.resolve_approval(
            &parsed.request_id,
            parsed.approved,
            parsed.always,
            parsed.tool.as_deref(),
            &parsed.feedback,
        );
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "resolved": resolved,
                "request_id": parsed.request_id,
                "approved": parsed.approved,
            }),
        )
    }

    fn route_answer(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct AnswerBody {
            request_id: String,
            #[serde(default)]
            answer: Value,
            #[serde(default)]
            answers: Option<Value>,
        }
        let parsed: AnswerBody = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let answer = parsed.answers.unwrap_or(parsed.answer);
        let resolved = slot.resolve_question(&parsed.request_id, answer);
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "resolved": resolved,
                "request_id": parsed.request_id,
            }),
        )
    }

    fn route_plan_get(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let path = self.config.sessions_dir.join(&slot.id).join("plan.md");
        let plan = std::fs::read_to_string(&path).unwrap_or_default();
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "session_id": slot.id,
                "plan": plan,
                "path": path,
                "exists": path.is_file(),
            }),
        )
    }

    fn route_plan_put(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct Body {
            plan: Option<String>,
            text: Option<String>,
        }
        let parsed: Body = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let plan = parsed.plan.or(parsed.text).unwrap_or_default();
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let path = self.config.sessions_dir.join(&slot.id).join("plan.md");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        let body = format!("{}\n", plan.trim());
        match std::fs::write(&path, body) {
            Ok(()) => HttpResponse::json(
                200,
                &json!({ "ok": true, "session_id": slot.id, "path": path, "bytes": plan.trim().len() }),
            ),
            Err(e) => HttpResponse::error(500, format!("failed to save plan: {e}")),
        }
    }

    fn route_fork(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Default, Deserialize)]
        struct ForkBody {
            at_seq: Option<u64>,
        }
        let parsed: ForkBody = if req.body.is_empty() {
            ForkBody::default()
        } else {
            serde_json::from_slice(&req.body).unwrap_or_default()
        };

        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let forked_store = {
            let agent = match slot.agent.try_lock() {
                Ok(a) => a,
                Err(_) => return HttpResponse::error(409, "session is busy running a turn"),
            };
            match agent.session().fork(&self.config.sessions_dir, parsed.at_seq) {
                Ok(s) => s,
                Err(e) => return HttpResponse::error(500, format!("fork failed: {e}")),
            }
        };

        let meta = forked_store.meta().clone();
        let new_id = meta.id.clone();
        let fork_cwd = if meta.cwd.as_os_str().is_empty() {
            self.workspace.clone()
        } else {
            meta.cwd.clone()
        };
        let new_agent = AgentSession::new(self.config.clone(), fork_cwd, forked_store);
        let new_slot = SessionSlot::new(new_agent, Arc::clone(&self.tok_history));
        self.sessions
            .lock()
            .expect("lock sessions")
            .insert(new_id.clone(), new_slot);
        *self.active_session_id.lock().expect("lock active_session_id") = new_id.clone();

        HttpResponse::json(
            201,
            &json!({
                "ok": true,
                "id": new_id,
                "meta": meta,
            }),
        )
    }

    /// `PATCH /api/sessions/:id` or `POST /api/sessions/:id/rename`: rename a session.
    fn route_rename_session(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Deserialize)]
        struct RenameBody {
            title: Option<String>,
            name: Option<String>,
        }
        let parsed: RenameBody = match serde_json::from_slice(&req.body) {
            Ok(b) => b,
            Err(e) => return HttpResponse::error(400, format!("invalid JSON body: {e}")),
        };
        let raw = parsed.title.or(parsed.name).unwrap_or_default();
        let clean: String = raw
            .trim()
            .chars()
            .map(|c| if c == '\n' || c == '\r' || c == '\t' { ' ' } else { c })
            .collect();
        let clean = clean.trim();
        if clean.is_empty() {
            return HttpResponse::error(400, "missing non-empty 'title'");
        }
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let mut agent = match slot.agent.try_lock() {
            Ok(a) => a,
            Err(_) => return HttpResponse::error(409, "session is busy running a turn"),
        };
        let cmd = format!("/rename {clean}");
        match agent.run_command(&cmd) {
            Ok(output) => {
                let new_title = agent.session().meta().title.clone();
                let sid = agent.session().id().to_string();
                slot.refresh_view(&agent);
                HttpResponse::json(
                    200,
                    &json!({
                        "ok": true,
                        "id": sid,
                        "title": new_title,
                        "output": output,
                    }),
                )
            }
            Err(e) => HttpResponse::error(400, e.to_string()),
        }
    }

    /// `DELETE /api/sessions/:id`: remove a non-active session from disk and daemon memory.
    fn route_delete_session(&self, id: &str) -> HttpResponse {
        let resolved = self.resolve_session_id(id);
        if resolved.is_empty()
            || !resolved
                .chars()
                .all(|c| c.is_ascii_alphanumeric() || c == '-' || c == '_')
        {
            return HttpResponse::error(400, "invalid session id");
        }
        if resolved == self.active_session_id() {
            return HttpResponse::error(
                409,
                "cannot delete the active session; select another session first",
            );
        }
        if let Some(slot) = self
            .sessions
            .lock()
            .expect("lock sessions")
            .remove(&resolved)
        {
            slot.cancel.store(true, Ordering::Relaxed);
            if let Ok(mut agent) = slot.agent.try_lock() {
                agent.shutdown();
            }
        }
        let dir = self.config.sessions_dir.join(&resolved);
        match std::fs::remove_dir_all(&dir) {
            Ok(()) => HttpResponse::json(
                200,
                &json!({ "ok": true, "deleted": resolved }),
            ),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
                if dir.exists() {
                    HttpResponse::error(500, format!("failed to delete session: {e}"))
                } else {
                    HttpResponse::error(404, format!("session '{resolved}' not found"))
                }
            }
            Err(e) => HttpResponse::error(500, format!("failed to delete session: {e}")),
        }
    }

    /// `GET /api/vcs/diff`: unified git working-tree diff parsed into the same
    /// `{files:[{path,status,added,removed,hunks:[{old_start,new_start,lines}]}]}` shape.
    fn route_vcs_diff(&self) -> HttpResponse {
        let workspace = self.active_workspace();
        let output = Command::new("git")
            .args(["diff", "--no-color", "--unified=3", "HEAD"])
            .current_dir(&workspace)
            .output();
        let output = match output {
            Ok(o) if o.status.success() || !o.stdout.is_empty() => o,
            Ok(o) => {
                let err = String::from_utf8_lossy(&o.stderr).trim().to_string();
                return HttpResponse::json(200, &json!({ "ok": true, "files": [], "total_added": 0, "total_removed": 0, "source": "working_tree", "note": err }));
            }
            Err(e) => return HttpResponse::error(500, format!("git diff failed: {e}")),
        };
        let text = String::from_utf8_lossy(&output.stdout);
        let mut files: Vec<Value> = Vec::new();
        let mut cur: Option<(String, Vec<Value>, u64, u64)> = None;
        let mut cur_hunk: Vec<Value> = Vec::new();
        let mut old_start = 1u64;
        let mut new_start = 1u64;
        let flush_hunk = |cur_hunk: &mut Vec<Value>, old_start: u64, new_start: u64, file: &mut Option<(String, Vec<Value>, u64, u64)>| {
            if cur_hunk.is_empty() { return; }
            if let Some((_, hunks, _, _)) = file {
                hunks.push(json!({ "old_start": old_start, "new_start": new_start, "lines": std::mem::take(cur_hunk) }));
            } else { cur_hunk.clear(); }
        };
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("diff --git ") {
                flush_hunk(&mut cur_hunk, old_start, new_start, &mut cur);
                if let Some((path, hunks, added, removed)) = cur.take() {
                    files.push(json!({ "path": path, "status": "modified", "added": added, "removed": removed, "hunks": hunks }));
                }
                let path = rest
                    .split_whitespace()
                    .last()
                    .unwrap_or(rest)
                    .trim_start_matches("b/")
                    .to_string();
                cur = Some((path, Vec::new(), 0, 0));
            } else if line.starts_with("--- ") || line.starts_with("+++ ") || line.starts_with("index ") || line.starts_with("new file") || line.starts_with("deleted file") || line.starts_with("similarity") || line.starts_with("rename ") {
                if line.starts_with("new file") {
                    if let Some((_, _, _, _)) = cur.as_mut() { /* status set below when file flushes */ }
                }
                if line.starts_with("deleted file") {
                    if let Some((path, hunks, added, removed)) = cur.take() {
                        files.push(json!({ "path": path, "status": "deleted", "added": added, "removed": removed, "hunks": hunks }));
                        cur = None;
                    }
                }
            } else if line.starts_with("@@ ") {
                flush_hunk(&mut cur_hunk, old_start, new_start, &mut cur);
                let inner = line.trim_start_matches("@@ ").split(" @@").next().unwrap_or("");
                let mut parts = inner.split_whitespace();
                old_start = parts.next().unwrap_or("-1").trim_start_matches('-').split(',').next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1);
                new_start = parts.next().unwrap_or("+1").trim_start_matches('+').split(',').next().and_then(|v| v.parse::<u64>().ok()).unwrap_or(1);
            } else if cur.is_some() {
                if let Some(rest) = line.strip_prefix('+') {
                    if !line.starts_with("+++") {
                        cur_hunk.push(json!({ "kind": "add", "text": rest }));
                        if let Some((_, _, added, _)) = cur.as_mut() { *added += 1; }
                    }
                } else if let Some(rest) = line.strip_prefix('-') {
                    if !line.starts_with("---") {
                        cur_hunk.push(json!({ "kind": "remove", "text": rest }));
                        if let Some((_, _, _, removed)) = cur.as_mut() { *removed += 1; }
                    }
                } else if let Some(rest) = line.strip_prefix(' ') {
                    cur_hunk.push(json!({ "kind": "context", "text": rest }));
                }
            }
        }
        flush_hunk(&mut cur_hunk, old_start, new_start, &mut cur);
        if let Some((path, hunks, added, removed)) = cur.take() {
            files.push(json!({ "path": path, "status": "modified", "added": added, "removed": removed, "hunks": hunks }));
        }
        let total_added: u64 = files.iter().filter_map(|f| f.get("added").and_then(Value::as_u64)).sum();
        let total_removed: u64 = files.iter().filter_map(|f| f.get("removed").and_then(Value::as_u64)).sum();
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "source": "working_tree",
                "files": files,
                "total_added": total_added,
                "total_removed": total_removed,
                "can_rewind": false,
            }),
        )
    }

    /// `GET /api/sessions/:id/diff`: structured file changes of the last turn.
    fn route_session_diff(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let agent = match slot.agent.try_lock() {
            Ok(a) => a,
            Err(_) => {
                return HttpResponse::error(
                    409,
                    "session is busy running a turn; diff is available when idle",
                )
            }
        };
        HttpResponse::json(200, &agent.last_turn_diff())
    }

    /// `POST /api/sessions/:id/rewind {turns}`: undo N turns and restore file snapshots.
    fn route_rewind(&self, id: &str, req: &HttpRequest) -> HttpResponse {
        #[derive(Default, Deserialize)]
        struct RewindBody {
            turns: Option<usize>,
            n: Option<usize>,
        }
        let parsed: RewindBody = if req.body.is_empty() {
            RewindBody::default()
        } else {
            serde_json::from_slice(&req.body).unwrap_or_default()
        };
        let turns = parsed.turns.or(parsed.n).unwrap_or(1).clamp(1, 20);
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let mut agent = match slot.agent.try_lock() {
            Ok(a) => a,
            Err(_) => return HttpResponse::error(409, "session is busy running a turn"),
        };
        match agent.run_command(&format!("/rewind {turns}")) {
            Ok(output) => {
                slot.refresh_view(&agent);
                HttpResponse::json(
                    200,
                    &json!({
                        "ok": true,
                        "turns": turns,
                        "output": output,
                    }),
                )
            }
            Err(e) => HttpResponse::error(400, e.to_string()),
        }
    }

    fn route_undo(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let mut agent = match slot.agent.try_lock() {
            Ok(a) => a,
            Err(_) => return HttpResponse::error(409, "session is busy running a turn"),
        };

        match agent.run_command("/undo") {
            Ok(output) => {
                slot.refresh_view(&agent);
                let restored_files: Vec<String> = output
                    .split_once("restored: ")
                    .map(|(_, rest)| rest.split(", ").map(ToOwned::to_owned).collect())
                    .unwrap_or_default();
                HttpResponse::json(
                    200,
                    &json!({
                        "ok": true,
                        "restored_files": restored_files,
                        "output": output,
                    }),
                )
            }
            Err(e) => HttpResponse::error(400, e.to_string()),
        }
    }

    fn route_events(&self, id: &str) -> HttpResponse {
        let slot = match self.get_or_open_session(id) {
            Ok(s) => s,
            Err(resp) => return resp,
        };
        let rx = slot.subscribe();
        HttpResponse::sse(move |sse, shutdown| {
            // Send an initial keepalive comment immediately so clients confirm the stream is live.
            if !sse.send_keepalive() {
                return;
            }
            while !shutdown.load(Ordering::Relaxed) && !sse.is_closed() {
                match rx.recv_timeout(SSE_POLL_TIMEOUT) {
                    Ok(ev) => {
                        if let Ok(payload) = serde_json::to_string(&ev) {
                            if !sse.send_event("agent", &payload) {
                                break;
                            }
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Timeout) => {
                        if !sse.maybe_keepalive(SSE_KEEPALIVE_INTERVAL) {
                            break;
                        }
                    }
                    Err(mpsc::RecvTimeoutError::Disconnected) => break,
                }
            }
        })
    }

    fn route_mcp_list(&self) -> HttpResponse {
        self.mcp_response(false)
    }

    fn route_mcp_reload(&self) -> HttpResponse {
        self.mcp_response(true)
    }

    fn mcp_response(&self, reload: bool) -> HttpResponse {
        let Some(slot) = self.active_slot() else {
            return HttpResponse::json(
                200,
                &json!({ "servers": [], "total_eager_tokens_saved": 0 }),
            );
        };
        let (statuses, total_saved) = {
            let mut agent = match slot.agent.try_lock() {
                Ok(a) => a,
                Err(_) => {
                    return HttpResponse::json(
                        200,
                        &json!({ "servers": [], "total_eager_tokens_saved": 0, "busy": true }),
                    );
                }
            };
            let st = if reload {
                agent.mcp_reload()
            } else {
                agent.mcp_statuses()
            };
            let saved = agent.mcp_tokens_saved();
            (st, saved)
        };

        let servers: Vec<Value> = statuses
            .into_iter()
            .map(|s| {
                let note = s
                    .error
                    .clone()
                    .unwrap_or_else(|| "Lazy bound via mcp meta-tool".to_string());
                json!({
                    "name": s.name,
                    "transport": s.transport,
                    "endpoint": s.transport,
                    "connected": s.connected,
                    "tool_count": s.tool_count,
                    "tools_count": s.tool_count,
                    "resource_count": s.resource_count,
                    "resources_count": s.resource_count,
                    "eager_est_tokens": s.eager_est_tokens,
                    "eager_tokens_saved": s.eager_est_tokens,
                    "error": s.error,
                    "note": note,
                })
            })
            .collect();

        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "servers": servers,
                "total_eager_tokens_saved": total_saved,
            }),
        )
    }

    fn route_plugins(&self) -> HttpResponse {
        let workspace = self.active_workspace();
        let (plugins, errors) = apsis_shell_core::plugins::summaries(&workspace);
        let marketplace = apsis_shell_core::plugins::marketplace_entries(&workspace);
        HttpResponse::json(
            200,
            &json!({
                "ok": errors.is_empty(),
                "plugins": plugins,
                "marketplace": marketplace,
                "errors": errors,
            }),
        )
    }

    fn route_commands(&self) -> HttpResponse {
        let workspace = self.active_workspace();
        let commands = apsis_shell_core::commands_catalog(&workspace);
        let agents = apsis_shell_core::discover_agents(&workspace);
        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "commands": commands,
                "agents": agents,
            }),
        )
    }

    fn route_agents(&self) -> HttpResponse {
        let workspace = self.active_workspace();
        let agents = apsis_shell_core::discover_agents(&workspace);
        HttpResponse::json(200, &json!({ "ok": true, "agents": agents }))
    }

    fn route_skills(&self) -> HttpResponse {
        let workspace = self.active_workspace();
        let reg = apsis_shell_core::SkillRegistry::discover_with(
            &workspace,
            &self.config.skills_dirs,
            self.config.skills_include_home_agents,
        );
        let digest = reg.digest();
        let skills: Vec<Value> = reg
            .entries()
            .iter()
            .map(|s| {
                json!({
                    "name": s.name,
                    "root": s.root_label,
                    "root_label": s.root_label,
                    "description": s.description,
                    "when_to_use": s.when_to_use,
                    "path": s.path.display().to_string(),
                    "user_invocable": s.user_invocable,
                    "model_invocable": s.model_invocable,
                })
            })
            .collect();

        HttpResponse::json(
            200,
            &json!({
                "ok": true,
                "skills": skills,
                "digest": digest,
            }),
        )
    }

    fn route_engine_start(&self) -> HttpResponse {
        if self.engine_client.health().unwrap_or(false) {
            return HttpResponse::json(
                200,
                &json!({ "ok": true, "already_running": true }),
            );
        }
        let mut guard = self.managed_engine.lock().expect("lock managed_engine");
        if let Some(child) = guard.as_mut() {
            if let Ok(None) = child.try_wait() {
                return HttpResponse::json(
                    200,
                    &json!({ "ok": true, "already_running": true, "pid": child.id() }),
                );
            }
        }
        let script = &self.config.engine_script;
        if !script.is_file() {
            return HttpResponse::error(
                404,
                format!("engine script not found: {}", script.display()),
            );
        }
        match Command::new(script)
            .args(["--profile", &self.config.profile])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
        {
            Ok(child) => {
                let pid = child.id();
                *guard = Some(child);
                HttpResponse::json(200, &json!({ "ok": true, "pid": pid }))
            }
            Err(e) => HttpResponse::error(500, format!("failed to start engine: {e}")),
        }
    }

    fn route_engine_stop(&self) -> HttpResponse {
        let mut guard = self.managed_engine.lock().expect("lock managed_engine");
        if let Some(mut child) = guard.take() {
            let pid = child.id();
            let _ = child.kill();
            let _ = child.wait();
            return HttpResponse::json(200, &json!({ "ok": true, "stopped_pid": pid }));
        }
        HttpResponse::json(200, &json!({ "ok": true, "stopped": false }))
    }

    fn route_engine_load(&self) -> HttpResponse {
        match self.engine_client.model_load() {
            Ok(v) => HttpResponse::json(200, &v),
            Err(e) => HttpResponse::error(502, format!("engine model load failed: {e}")),
        }
    }

    fn route_engine_unload(&self) -> HttpResponse {
        match self.engine_client.model_unload() {
            Ok(v) => HttpResponse::json(200, &v),
            Err(e) => HttpResponse::error(502, format!("engine model unload failed: {e}")),
        }
    }
}

fn push_tok_sample(hist: &Arc<Mutex<VecDeque<f32>>>, sample: f32) {
    if !sample.is_finite() || sample <= 0.0 {
        return;
    }
    if let Ok(mut q) = hist.lock() {
        if q.len() >= TOK_HISTORY_LEN {
            q.pop_front();
        }
        q.push_back(sample);
    }
}

fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff = 0u8;
    for (x, y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::start_daemon;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "apsis-shell-daemon-test-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    fn start_mock_engine() -> (String, Arc<AtomicBool>, thread::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                let (stream, _) = match listener.accept() {
                    Ok(v) => v,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    Err(_) => break,
                };
                let _ = stream.set_nonblocking(false);
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut content_length = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                if content_length > 0 {
                    let mut buf = vec![0u8; content_length];
                    let _ = reader.read_exact(&mut buf);
                }

                let mut out = stream;
                if req_line.contains("/health") {
                    let body = r#"{"status":"ok"}"#;
                    let _ = write!(
                        out,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                } else if req_line.contains("/stats") {
                    let body = r#"{"ok":true,"server":"apsis-core","version":"0.1.0","loaded":true,"model":"qwen4-35b-a3b","variant":"q4","turbo":true,"effort":"high","context":262144,"state":"idle","last":{"tok_s":62.4,"prompt_tokens":1000,"reused_tokens":925,"ttft_ms":174.0}}"#;
                    let _ = write!(
                        out,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                } else if req_line.contains("/chat/completions") {
                    let sse = concat!(
                        ": keepalive\n\n",
                        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Checking\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{\"content\":\"Hello from mock!\"}}]}\n\n",
                        "data: {\"choices\":[{\"delta\":{},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":5,\"total_tokens\":1005,\"prompt_tokens_details\":{\"cached_tokens\":920}}}\n\n",
                        "data: [DONE]\n\n"
                    );
                    let _ = write!(
                        out,
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
                    );
                } else {
                    let body = r#"{"ok":true}"#;
                    let _ = write!(
                        out,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                }
                let _ = out.flush();
            }
        });

        (format!("http://{addr}"), stop, handle)
    }

    /// Toggleable mock engine on a fixed loopback port for offline/recovery tests.
    fn start_toggleable_engine() -> (
        String,
        Arc<AtomicBool>,
        Arc<AtomicBool>,
        thread::JoinHandle<()>,
    ) {
        let addr = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        let url = format!("http://{addr}");
        let up = Arc::new(AtomicBool::new(true));
        let stop = Arc::new(AtomicBool::new(false));
        let up_bg = Arc::clone(&up);
        let stop_bg = Arc::clone(&stop);

        let handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                if !up_bg.load(Ordering::Relaxed) {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                }
                let Ok(listener) = TcpListener::bind(addr) else {
                    thread::sleep(Duration::from_millis(10));
                    continue;
                };
                listener.set_nonblocking(true).unwrap();
                while up_bg.load(Ordering::Relaxed) && !stop_bg.load(Ordering::Relaxed) {
                    let (mut stream, _) = match listener.accept() {
                        Ok(v) => v,
                        Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(Duration::from_millis(5));
                            continue;
                        }
                        Err(_) => break,
                    };
                    let _ = stream.set_nonblocking(false);
                    let mut reader = BufReader::new(stream.try_clone().unwrap());
                    let mut req_line = String::new();
                    if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                        continue;
                    }
                    loop {
                        let mut line = String::new();
                        if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                            break;
                        }
                    }
                    let body = r#"{"ok":true,"server":"apsis-core","version":"0.1.0","loaded":true,"model":"qwen4-35b-a3b","context":262144,"state":"idle"}"#;
                    let _ = write!(
                        stream,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                        body.len()
                    );
                    let _ = stream.flush();
                }
            }
        });

        (url, up, stop, handle)
    }

    fn http_call(addr: std::net::SocketAddr, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
        let mut s = TcpStream::connect(addr).unwrap();
        s.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        let body_bytes = body.unwrap_or("").as_bytes();
        let req = if body.is_some() {
            format!(
                "{method} {path} HTTP/1.1\r\nHost: {addr}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body_bytes.len(),
                body.unwrap()
            )
        } else {
            format!("{method} {path} HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n")
        };
        s.write_all(req.as_bytes()).unwrap();
        let mut raw = String::new();
        s.read_to_string(&mut raw).unwrap();
        let (head, resp_body) = raw.split_once("\r\n\r\n").unwrap_or((&raw, ""));
        let status = head
            .lines()
            .next()
            .and_then(|l| l.split_whitespace().nth(1))
            .and_then(|c| c.parse::<u16>().ok())
            .unwrap_or(0);
        (status, resp_body.to_string())
    }

    #[test]
    fn daemon_routes_and_sse_streaming() {
        let ws = temp_dir("api");
        let sessions_dir = ws.join("sessions");
        let (engine_url, engine_stop, engine_handle) = start_mock_engine();

        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir;

        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        // Health
        let (st, body) = http_call(addr, "GET", "/api/health", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["server"], "apsis-shelld");

        // Telemetry matches Blood GUI client.blood expectations
        let (st, body) = http_call(addr, "GET", "/api/telemetry", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["engine_running"], true);
        assert_eq!(v["loaded"], true);
        assert!(v.get("prefix_tokens").is_some());
        assert!(v.get("base_fingerprint").is_some());
        assert!(v.get("tok_history").is_some());
        assert!(v.get("compact_threshold").is_some());
        assert!(v.get("context_breakdown").is_some());
        assert!(v["context_breakdown"]["system"].as_u64().unwrap() > 0);
        assert!(v["subagents"].is_array());

        // Create session & list sessions
        let (st, body) = http_call(addr, "POST", "/api/sessions", Some(r#"{"title":"smoke"}"#));
        assert_eq!(st, 201);
        let created: Value = serde_json::from_str(&body).unwrap();
        let sid = created["id"].as_str().unwrap().to_string();

        let (st, body) = http_call(addr, "GET", "/api/sessions", None);
        assert_eq!(st, 200);
        let list: Value = serde_json::from_str(&body).unwrap();
        assert!(list["sessions"].as_array().unwrap().iter().any(|s| s["id"] == sid));

        // Open SSE stream BEFORE posting prompt
        let mut sse_stream = TcpStream::connect(addr).unwrap();
        sse_stream.set_read_timeout(Some(Duration::from_secs(5))).unwrap();
        write!(
            sse_stream,
            "GET /api/sessions/{sid}/events HTTP/1.1\r\nHost: {addr}\r\nConnection: close\r\n\r\n"
        )
        .unwrap();
        let mut sse_reader = BufReader::new(sse_stream);
        // Drain headers + initial keepalive
        let mut line = String::new();
        loop {
            line.clear();
            sse_reader.read_line(&mut line).unwrap();
            if line.trim().is_empty() {
                break;
            }
        }
        line.clear();
        sse_reader.read_line(&mut line).unwrap();
        assert!(line.starts_with(':'));

        // Trigger async prompt
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/prompt"),
            Some(r#"{"text":"say hi"}"#),
        );
        assert_eq!(st, 202);
        let accepted: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(accepted["accepted"], true);

        // Read SSE events until turn_finished
        let mut saw_content = false;
        let mut saw_finished = false;
        let mut saw_step_finished = false;
        for _ in 0..80 {
            line.clear();
            if sse_reader.read_line(&mut line).unwrap_or(0) == 0 {
                break;
            }
            if let Some(data) = line.trim().strip_prefix("data:") {
                let ev: Value = serde_json::from_str(data.trim()).unwrap();
                if ev["type"] == "content_delta" {
                    saw_content = true;
                }
                if ev["type"] == "step_finished" {
                    saw_step_finished = true;
                    assert!(ev["context_tokens_est"].as_u64().unwrap() > 0);
                    assert!(ev["context_breakdown"]["system"].as_u64().unwrap() > 0);
                    assert!(ev["context_breakdown"]["messages"].as_u64().unwrap() > 0);
                }
                if ev["type"] == "turn_finished" {
                    saw_finished = true;
                    break;
                }
            }
        }
        assert!(saw_content, "expected content_delta over SSE");
        assert!(saw_step_finished, "expected step_finished over SSE");
        assert!(saw_finished, "expected turn_finished over SSE");

        // Wait briefly for worker lock release before commands
        thread::sleep(Duration::from_millis(50));

        // Slash commands /stats & /plan
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/command"),
            Some(r#"{"command":"/stats"}"#),
        );
        assert_eq!(st, 200);
        assert!(body.contains("Session:"));

        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/command"),
            Some(r#"{"command":"/plan"}"#),
        );
        assert_eq!(st, 200);
        assert!(body.contains("plan mode"));

        // Session detail, history/select endpoints, and 404 for unknown session
        let (st, body) = http_call(addr, "GET", &format!("/api/sessions/{sid}"), None);
        assert_eq!(st, 200);
        let detail: Value = serde_json::from_str(&body).unwrap();
        assert!(detail["context_breakdown"]["system"].as_u64().unwrap() > 0);
        assert!(detail["subagents"].is_array());
        assert_eq!(detail["mode"], "plan");

        for path in [
            format!("/api/sessions/{sid}/messages"),
            format!("/api/sessions/{sid}/history"),
        ] {
            let (st, body) = http_call(addr, "GET", &path, None);
            assert_eq!(st, 200, "path={path}");
            let hist: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(hist["ok"], true);
            assert_eq!(hist["session_id"], sid);
            assert_eq!(hist["mode"], "plan");
            assert!(hist["context_breakdown"]["system"].as_u64().unwrap() > 0);
            let msgs = hist["messages"].as_array().unwrap();
            assert!(msgs
                .iter()
                .any(|m| m["role"] == "user" && m["text"].as_str().unwrap_or("").contains("say hi")));
            assert!(msgs.iter().any(|m| m["role"] == "assistant" && m["ttft_ms"].is_number()));
            assert!(!hist["step_metrics"].as_array().unwrap().is_empty());
        }
        let (st, _) = http_call(addr, "GET", "/api/sessions/does-not-exist/messages", None);
        assert_eq!(st, 404);

        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/select"),
            Some("{}"),
        );
        assert_eq!(st, 200);
        let selected: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(selected["ok"], true);
        assert_eq!(selected["session_id"], sid);

        // Cancel & approval
        let (st, _) = http_call(addr, "POST", &format!("/api/sessions/{sid}/cancel"), Some("{}"));
        assert_eq!(st, 200);
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/approval"),
            Some(r#"{"request_id":"req-1","approved":true}"#),
        );
        assert_eq!(st, 200);
        let app_v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(app_v["ok"], true);

        // MCP & Skills
        let (st, body) = http_call(addr, "GET", "/api/mcp", None);
        assert_eq!(st, 200);
        let mcp_v: Value = serde_json::from_str(&body).unwrap();
        assert!(mcp_v.get("servers").is_some());
        assert!(mcp_v.get("total_eager_tokens_saved").is_some());

        let (st, body) = http_call(addr, "GET", "/api/skills", None);
        assert_eq!(st, 200);
        let sk_v: Value = serde_json::from_str(&body).unwrap();
        assert!(sk_v.get("skills").is_some());
        assert!(sk_v.get("digest").is_some());

        // Fork session
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/fork"),
            Some("{}"),
        );
        assert_eq!(st, 201);
        let fork_v: Value = serde_json::from_str(&body).unwrap();
        let forked_id = fork_v["id"].as_str().unwrap();
        assert_ne!(forked_id, sid);

        // Undo on session with no file edits still returns ok JSON
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/undo"),
            Some("{}"),
        );
        assert!(st == 200 || st == 400);
        let _ = serde_json::from_str::<Value>(&body).unwrap();

        server.shutdown();
        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn gui_inline_sse_prompt_endpoint() {
        let ws = temp_dir("gui-sse");
        let sessions_dir = ws.join("sessions");
        let (engine_url, engine_stop, engine_handle) = start_mock_engine();

        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir;

        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();
        let sid = server.state.active_session_id();

        let payload = r#"{"prompt":"hello gui"}"#;
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/prompt"),
            Some(payload),
        );
        assert_eq!(st, 200);
        assert!(body.contains("data: "), "expected SSE data lines, got: {body}");
        assert!(body.contains("content_delta"));
        assert!(body.contains("[DONE]"));

        server.shutdown();
        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn stale_telemetry_goes_offline_and_recovers() {
        let ws = temp_dir("stale-telemetry");
        let (engine_url, up, engine_stop, engine_handle) = start_toggleable_engine();
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = ws.join("sessions");
        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        let telemetry = || -> Value {
            let (st, body) = http_call(addr, "GET", "/api/telemetry", None);
            assert_eq!(st, 200);
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["ok"], true);
            v
        };

        let mut online = false;
        for _ in 0..20 {
            let v = telemetry();
            if v["engine_running"] == true && v["loaded"] == true {
                online = true;
                break;
            }
            thread::sleep(Duration::from_millis(50));
        }
        assert!(online, "telemetry should report engine online initially");

        up.store(false, Ordering::Relaxed);
        let mut offline: Option<Value> = None;
        for _ in 0..20 {
            let v = telemetry();
            if v["engine_running"] == false {
                offline = Some(v);
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        let offline = offline.expect("telemetry should detect engine offline within 1.5s");
        assert_eq!(offline["loaded"], false);
        assert_eq!(offline["state"], "offline");
        assert!(offline["request"].is_null());
        assert!(offline["context_breakdown"]["system"].as_u64().unwrap() > 0);

        up.store(true, Ordering::Relaxed);
        let mut recovered = false;
        for _ in 0..20 {
            let v = telemetry();
            if v["engine_running"] == true && v["loaded"] == true {
                recovered = true;
                break;
            }
            thread::sleep(Duration::from_millis(100));
        }
        assert!(recovered, "telemetry should detect engine recovery");

        server.shutdown();
        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn queue_routes_and_auto_drain_and_phase_field() {
        let ws = temp_dir("queue");
        let sessions_dir = ws.join("sessions");
        let (engine_url, engine_stop, engine_handle) = start_mock_engine();
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir;
        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        // Add queued prompt before any turn; then trigger a turn and verify auto-drain.
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/queue",
            Some(r#"{"text":"queued followup"}"#),
        );
        assert_eq!(st, 202, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let qid = v["item"]["id"].as_str().unwrap().to_string();
        assert!(qid.starts_with('q'));

        let (st, body) = http_call(addr, "GET", "/api/sessions/active/queue", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["count"], 1);

        // Remove + re-add flow.
        let (st, body) = http_call(
            addr,
            "DELETE",
            &format!("/api/sessions/active/queue/{qid}"),
            None,
        );
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["removed"], true);
        let (_, body) = http_call(addr, "GET", "/api/sessions/active/queue", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["count"], 0);

        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/queue",
            Some(r#"{"text":"queued followup 2"}"#),
        );
        assert_eq!(st, 202, "{body}");

        // Start first turn; after it completes the queued prompt should auto-drain.
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/prompt",
            Some(r#"{"text":"first turn"}"#),
        );
        assert_eq!(st, 202, "{body}");

        let mut drained = false;
        for _ in 0..80 {
            thread::sleep(Duration::from_millis(25));
            let (_, body) = http_call(addr, "GET", "/api/sessions/active/queue", None);
            let v: Value = serde_json::from_str(&body).unwrap();
            if v["count"] == 0 {
                drained = true;
                break;
            }
        }
        assert!(drained, "queued prompt was not drained");
        // Give the drained turn a moment to append its messages.
        let mut msgs = String::new();
        for _ in 0..40 {
            thread::sleep(Duration::from_millis(25));
            let (_, body) = http_call(addr, "GET", "/api/sessions/active/messages", None);
            msgs = body;
            if msgs.matches("queued followup 2").count() > 0 {
                break;
            }
        }
        assert!(msgs.contains("first turn"), "history: {msgs}");
        assert!(msgs.contains("queued followup 2"), "history: {msgs}");

        // Telemetry exposes phase and queue fields.
        let (st, body) = http_call(addr, "GET", "/api/telemetry", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["phase"].is_string(), "phase missing: {v}");
        assert!(v["queue"].is_array());
        assert_eq!(v["queue_len"], 0);

        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        drop(server);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn session_search_finds_user_and_assistant_messages() {
        let ws = temp_dir("search");
        let sessions_dir = ws.join("sessions");
        let (engine_url, engine_stop, engine_handle) = start_mock_engine();
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir;
        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/prompt",
            Some(r#"{"text":"find needle_token here"}"#),
        );
        assert_eq!(st, 202, "{body}");
        let mut found = false;
        for _ in 0..80 {
            thread::sleep(Duration::from_millis(25));
            let (st, body) = http_call(addr, "GET", "/api/sessions/search?q=needle_token", None);
            assert_eq!(st, 200);
            let v: Value = serde_json::from_str(&body).unwrap();
            if v["count"].as_u64().unwrap_or(0) >= 1 {
                let hit = &v["results"][0]["matches"][0]["text"];
                assert!(hit.as_str().unwrap_or("").contains("needle_token"), "hit={hit}");
                found = true;
                break;
            }
        }
        assert!(found, "search did not find the prompt text");

        // Assistant reply from mock engine is searchable too.
        let (st, body) = http_call(addr, "GET", "/api/sessions/search?q=Hello+from+mock", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["count"].as_u64().unwrap_or(0) >= 1, "assistant text not found: {body}");

        // No results for nonsense; empty query returns empty list.
        let (_, body) = http_call(addr, "GET", "/api/sessions/search?q=zzz_no_such_text", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["count"], 0);
        let (_, body) = http_call(addr, "GET", "/api/sessions/search", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["count"], 0);

        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        drop(server);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    #[test]
    fn session_cwd_switch_rebinds_active_workspace() {
        let ws_a = temp_dir("cwd-a");
        let ws_b = temp_dir("cwd-b");
        let sessions_dir = temp_dir("cwd-sessions");
        let (engine_url, engine_stop, engine_handle) = start_mock_engine();
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir;
        let mut server = start_daemon(cfg, ws_a.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        std::fs::write(ws_a.join("only-a.txt"), "a").unwrap();
        std::fs::write(ws_b.join("only-b.txt"), "b").unwrap();
        let canon_b = ws_b.canonicalize().unwrap();

        let (_, body) = http_call(addr, "GET", "/api/sessions", None);
        let list: Value = serde_json::from_str(&body).unwrap();
        let sid = list["sessions"][0]["id"].as_str().unwrap().to_string();

        let body_req = serde_json::json!({ "cwd": ws_b.to_string_lossy() }).to_string();
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/cwd"),
            Some(&body_req),
        );
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["ok"], true);
        assert_eq!(v["cwd"].as_str(), Some(canon_b.to_string_lossy().as_ref()));

        let (_, body) = http_call(addr, "GET", "/api/telemetry", None);
        let tel: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(tel["cwd"].as_str(), Some(canon_b.to_string_lossy().as_ref()));

        let (_, body) = http_call(addr, "GET", "/api/sessions", None);
        let list: Value = serde_json::from_str(&body).unwrap();
        let row = list["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .find(|s| s["id"] == sid)
            .unwrap();
        assert_eq!(row["cwd"].as_str(), Some(canon_b.to_string_lossy().as_ref()));

        let (_, body) = http_call(addr, "GET", "/api/files", None);
        let files: Value = serde_json::from_str(&body).unwrap();
        let names: Vec<&str> = files["files"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|f| f.as_str())
            .collect();
        assert!(names.contains(&"only-b.txt"), "{names:?}");
        assert!(!names.contains(&"only-a.txt"), "{names:?}");

        // Invalid target rejected without disturbing the active workspace.
        let (st, _) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{sid}/cwd"),
            Some(r#"{"cwd":"/definitely/not/a/real/dir"}"#),
        );
        assert_eq!(st, 400);

        // New sessions inherit the active workspace, and can pass an explicit cwd.
        let (st, body) = http_call(addr, "POST", "/api/sessions", Some(r#"{"title":"inherit"}"#));
        assert_eq!(st, 201, "{body}");
        let created: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            created["meta"]["cwd"].as_str(),
            Some(canon_b.to_string_lossy().as_ref())
        );
        let canon_a = ws_a.canonicalize().unwrap();
        let body_req = serde_json::json!({
            "title": "explicit",
            "cwd": ws_a.to_string_lossy(),
        })
        .to_string();
        let (st, body) = http_call(addr, "POST", "/api/sessions", Some(&body_req));
        assert_eq!(st, 201, "{body}");
        let created: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(
            created["meta"]["cwd"].as_str(),
            Some(canon_a.to_string_lossy().as_ref())
        );

        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        server.shutdown();
    }

    #[test]
    fn session_rename_delete_diff_and_rewind_routes() {
        let ws = temp_dir("lifecycle");
        let sessions_dir = ws.join("sessions");
        let (engine_url, engine_stop, engine_handle) = start_mock_engine();
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir.clone();
        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        let (st, body) = http_call(addr, "GET", "/api/sessions", None);
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let first_id = v["sessions"][0]["id"].as_str().unwrap().to_string();
        assert_eq!(v["active_session_id"].as_str(), Some(first_id.as_str()));

        // Workspace file index for @ mentions.
        std::fs::write(ws.join("note.txt"), "x").unwrap();
        std::fs::create_dir_all(ws.join("src")).unwrap();
        std::fs::write(ws.join("src/lib.rs"), "// lib").unwrap();
        let (st, body) = http_call(addr, "GET", "/api/files?q=note", None);
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["files"], serde_json::json!(["note.txt"]));
        let (_, body) = http_call(addr, "GET", "/api/files", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        let list: Vec<&str> = v["files"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|x| x.as_str())
            .collect();
        assert!(list.contains(&"note.txt") && list.contains(&"src/lib.rs"), "{list:?}");

        // Rename via PATCH /api/sessions/:id.
        let (st, body) = http_call(
            addr,
            "PATCH",
            &format!("/api/sessions/{first_id}"),
            Some(r#"{"title":"Renamed Session"}"#),
        );
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["title"], "Renamed Session");
        // Empty title rejected.
        let (st, _) = http_call(
            addr,
            "PATCH",
            &format!("/api/sessions/{first_id}"),
            Some(r#"{"title":"   "}"#),
        );
        assert_eq!(st, 400);
        // Rename via POST /rename alias.
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{first_id}/rename"),
            Some(r#"{"title":"Second Title"}"#),
        );
        assert_eq!(st, 200, "{body}");
        let (_, body) = http_call(addr, "GET", "/api/sessions", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["sessions"][0]["title"], "Second Title");

        // Structured diff on a fresh session is empty but well-formed.
        let (st, body) = http_call(addr, "GET", &format!("/api/sessions/{first_id}/diff"), None);
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["ok"], true);
        assert!(v["files"].as_array().unwrap().is_empty());

        // Rewind with nothing to undo.
        let (st, body) = http_call(
            addr,
            "POST",
            &format!("/api/sessions/{first_id}/rewind"),
            Some(r#"{"turns":1}"#),
        );
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["output"].as_str().unwrap().contains("Nothing to rewind"));

        // Create a second session (becomes active); deleting active is refused.
        let (st, body) = http_call(addr, "POST", "/api/sessions", Some(r#"{"title":"Keep Me"}"#));
        assert_eq!(st, 201, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let second_id = v["id"].as_str().unwrap().to_string();
        let (st, _) = http_call(addr, "DELETE", &format!("/api/sessions/{second_id}"), None);
        assert_eq!(st, 409);
        // Delete the inactive first session.
        let (st, body) = http_call(addr, "DELETE", &format!("/api/sessions/{first_id}"), None);
        assert_eq!(st, 200, "{body}");
        assert!(!sessions_dir.join(&first_id).exists());
        let (st, _) = http_call(addr, "DELETE", &format!("/api/sessions/{first_id}"), None);
        assert_eq!(st, 404);
        let (_, body) = http_call(addr, "GET", "/api/sessions", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        let ids: Vec<&str> = v["sessions"]
            .as_array()
            .unwrap()
            .iter()
            .filter_map(|s| s["id"].as_str())
            .collect();
        assert_eq!(ids, vec![second_id.as_str()]);

        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        drop(server);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn schedule_routes_create_fire_toggle_and_delete() {
        let ws = temp_dir("sched");
        let sessions_dir = ws.join("sessions");
        let (engine_url, engine_stop, engine_handle) = start_mock_engine();
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir;
        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        let (st, body) = http_call(addr, "GET", "/api/schedules", None);
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["count"], 0);

        // Validation errors.
        let (st, _) = http_call(
            addr,
            "POST",
            "/api/schedules",
            Some(r#"{"prompt":"x","every_ms":500,"at_ms":9999999999999}"#),
        );
        assert_eq!(st, 400);
        let (st, _) = http_call(
            addr,
            "POST",
            "/api/schedules",
            Some(r#"{"prompt":"x","every_ms":10}"#),
        );
        assert_eq!(st, 400);
        let (st, _) = http_call(
            addr,
            "POST",
            "/api/schedules",
            Some(r#"{"prompt":"  ","every_ms":1000}"#),
        );
        assert_eq!(st, 400);

        // Repeating schedule fires and sends its prompt to the active session.
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/schedules",
            Some(r#"{"prompt":"scheduled ping","every_ms":140}"#),
        );
        assert_eq!(st, 201, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let sched_id = v["schedule"]["id"].as_str().unwrap().to_string();
        assert_eq!(v["schedule"]["enabled"], true);

        let mut fired = false;
        let mut msgs = String::new();
        for _ in 0..120 {
            thread::sleep(Duration::from_millis(25));
            let (_, body) = http_call(addr, "GET", "/api/sessions/active/messages", None);
            msgs = body;
            if msgs.contains("scheduled ping") {
                fired = true;
                break;
            }
        }
        assert!(fired, "schedule did not fire: {msgs}");
        let (_, body) = http_call(addr, "GET", "/api/schedules", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["schedules"][0]["run_count"].as_u64().unwrap() >= 1);

        // Disable, confirm run_count stays stable, then delete.
        let (st, _) = http_call(
            addr,
            "PATCH",
            &format!("/api/schedules/{sched_id}"),
            Some(r#"{"enabled":false}"#),
        );
        assert_eq!(st, 200);
        let (_, body) = http_call(addr, "GET", "/api/schedules", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        let runs = v["schedules"][0]["run_count"].as_u64().unwrap();
        assert_eq!(v["schedules"][0]["enabled"], false);
        thread::sleep(Duration::from_millis(500));
        let (_, body) = http_call(addr, "GET", "/api/schedules", None);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["schedules"][0]["run_count"].as_u64().unwrap(), runs);
        let (st, _) = http_call(addr, "DELETE", &format!("/api/schedules/{sched_id}"), None);
        assert_eq!(st, 200);
        let (st, _) = http_call(addr, "DELETE", &format!("/api/schedules/{sched_id}"), None);
        assert_eq!(st, 404);

        // One-shot schedule fires once and disables itself.
        let at = now_ms() + 400;
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/schedules",
            Some(&format!(r#"{{"prompt":"oneshot ping","at_ms":{at}}}"#)),
        );
        assert_eq!(st, 201, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let one_id = v["schedule"]["id"].as_str().unwrap().to_string();
        let mut one_fired = false;
        for _ in 0..120 {
            thread::sleep(Duration::from_millis(25));
            let (_, body) = http_call(addr, "GET", "/api/schedules", None);
            let v: Value = serde_json::from_str(&body).unwrap();
            if v["schedules"][0]["run_count"].as_u64().unwrap_or(0) == 1
                && v["schedules"][0]["enabled"] == false
            {
                one_fired = true;
                break;
            }
        }
        assert!(one_fired, "one-shot schedule did not fire/disable");
        let (_, body) = http_call(addr, "GET", "/api/sessions/active/messages", None);
        assert!(body.contains("oneshot ping"), "one-shot prompt missing: {body}");
        let (st, _) = http_call(addr, "DELETE", &format!("/api/schedules/{one_id}"), None);
        assert_eq!(st, 200);

        engine_stop.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        drop(server);
        let _ = std::fs::remove_dir_all(&ws);
    }
    fn synthetic_request(
        method: &str,
        path: &str,
        remote: Option<&str>,
        headers: HashMap<String, String>,
        body: Vec<u8>,
    ) -> HttpRequest {
        let (path_only, query) = match path.split_once('?') {
            Some((p, q)) => (p.to_string(), q.to_string()),
            None => (path.to_string(), String::new()),
        };
        HttpRequest {
            method: method.to_string(),
            path: path_only,
            query,
            headers,
            body,
            remote_addr: remote.map(|r| r.parse().unwrap()),
        }
    }

    #[test]
    fn workflow_routes_list_get_run_and_runs() {
        let ws = temp_dir("workflow-routes");
        let workflows = ws.join(".apsis/workflows");
        std::fs::create_dir_all(&workflows).unwrap();
        std::fs::write(
            workflows.join("hello.toml"),
            r#"
name = "hello"
description = "workflow route test"
[[steps]]
id = "greet"
run = "printf 'hi-%s' '{{args.who}}'"
"#,
        )
        .unwrap();
        let mut cfg = Config::default();
        cfg.sessions_dir = ws.join("sessions");
        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        let (st, body) = http_call(addr, "GET", "/api/workflows", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["ok"], true);
        let list = v["workflows"].as_array().unwrap();
        assert_eq!(list.len(), 1);
        assert_eq!(list[0]["name"], "hello");
        assert_eq!(list[0]["step_count"], 1);
        assert_eq!(v["errors"].as_array().unwrap().len(), 0);

        let (st, body) = http_call(addr, "GET", "/api/workflows/hello", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["workflow"]["steps"][0]["id"], "greet");

        let (st, _) = http_call(addr, "GET", "/api/workflows/missing", None);
        assert_eq!(st, 404);

        let (st, body) = http_call(
            addr,
            "POST",
            "/api/workflows/hello/run",
            Some(r#"{"args":{"who":"world"}}"#),
        );
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["run"]["ok"], true);
        assert_eq!(v["run"]["workflow"], "hello");
        assert!(v["run"]["steps"][0]["stdout"].as_str().unwrap().contains("hi-world"));
        let run_id = v["run"]["id"].as_str().unwrap().to_string();

        let (st, body) = http_call(addr, "GET", "/api/workflows/runs?limit=5", None);
        assert_eq!(st, 200);
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["runs"][0]["id"], run_id);
        server.shutdown();
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn remote_auth_requires_bearer_token_for_non_loopback_peers() {
        let ws = temp_dir("remote-auth");
        let mut cfg = Config::default();
        cfg.sessions_dir = ws.join("sessions");
        cfg.remote.token = "secret-token-123".to_string();
        let mut server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let state = Arc::clone(&server.state);

        let req = synthetic_request("GET", "/api/health", Some("203.0.113.5:4567"), HashMap::new(), Vec::new());
        match state.handle_request(req) {
            HttpResponse::Fixed { status, .. } => assert_eq!(status, 401),
            _ => panic!("expected fixed 401"),
        }
        let req = synthetic_request("GET", "/api/health", Some("203.0.113.5:4567"), HashMap::new(), Vec::new());
        let _ = req;
        let mut headers = HashMap::new();
        headers.insert("authorization".to_string(), "Bearer wrong".to_string());
        let req = synthetic_request("GET", "/api/health", Some("203.0.113.5:4567"), headers, Vec::new());
        match state.handle_request(req) {
            HttpResponse::Fixed { status, .. } => assert_eq!(status, 401),
            _ => panic!("expected fixed 401"),
        }
        let mut headers = HashMap::new();
        headers.insert("authorization".to_string(), "Bearer secret-token-123".to_string());
        let req = synthetic_request("GET", "/api/health", Some("203.0.113.5:4567"), headers, Vec::new());
        match state.handle_request(req) {
            HttpResponse::Fixed { status, .. } => assert_eq!(status, 200),
            _ => panic!("expected fixed 200"),
        }
        // Query token also works (for EventSource/SSE clients).
        let req = synthetic_request(
            "GET",
            "/api/health?token=secret-token-123",
            Some("203.0.113.5:4567"),
            HashMap::new(),
            Vec::new(),
        );
        match state.handle_request(req) {
            HttpResponse::Fixed { status, .. } => assert_eq!(status, 200),
            _ => panic!("expected fixed 200"),
        }
        // Loopback peers stay trusted.
        let req = synthetic_request("GET", "/api/health", Some("127.0.0.1:5000"), HashMap::new(), Vec::new());
        match state.handle_request(req) {
            HttpResponse::Fixed { status, .. } => assert_eq!(status, 200),
            _ => panic!("expected fixed 200"),
        }
        server.shutdown();
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn durable_manual_queue_patch_plan_and_restart_persistence() {
        let ws = temp_dir("queue-plan");
        let sessions_dir = ws.join("sessions");
        let (engine_url, stop, handle) = start_mock_engine();
        let mut cfg = Config::default();
        cfg.engine_url = engine_url.clone();
        cfg.sessions_dir = sessions_dir.clone();
        let mut server = start_daemon(cfg.clone(), ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        // Manual queue item persists and is NOT auto-drained by the daemon.
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/queue",
            Some(r#"{"text":"gui queued prompt","manual":true}"#),
        );
        assert_eq!(st, 202, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        let qid = v["item"]["id"].as_str().unwrap().to_string();
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/prompt",
            Some(r#"{"text":"run without draining manual queue"}"#),
        );
        assert_eq!(st, 202, "{body}");
        for _ in 0..60 {
            thread::sleep(Duration::from_millis(25));
            let (_, body) = http_call(addr, "GET", "/api/sessions/active/queue", None);
            let v: Value = serde_json::from_str(&body).unwrap();
            assert_eq!(v["count"], 1, "manual item was auto-drained: {body}");
            if body.contains("gui queued prompt") { break; }
        }
        // PATCH edits the queued item.
        let (st, body) = http_call(
            addr,
            "PATCH",
            &format!("/api/sessions/active/queue/{qid}"),
            Some(r#"{"text":"edited prompt"}"#),
        );
        assert_eq!(st, 200, "{body}");
        assert!(body.contains("edited prompt"));
        // Plan artifact API.
        let (st, body) = http_call(
            addr,
            "PUT",
            "/api/sessions/active/plan",
            Some(r#"{"plan":"1. inspect\n2. fix"}"#),
        );
        assert_eq!(st, 200, "{body}");
        let (st, body) = http_call(addr, "GET", "/api/sessions/active/plan", None);
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert!(v["plan"].as_str().unwrap().contains("1. inspect"));
        let sid = v["session_id"].as_str().unwrap().to_string();

        // Restart daemon against the same sessions dir: queue survives.
        drop(server);
        let mut server2 = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr2 = server2.local_addr();
        let (st, body) = http_call(addr2, "GET", &format!("/api/sessions/{sid}/queue"), None);
        assert_eq!(st, 200, "{body}");
        let v: Value = serde_json::from_str(&body).unwrap();
        assert_eq!(v["count"], 1, "queue not restored: {body}");
        assert_eq!(v["items"][0]["text"], "edited prompt");
        let (st, body) = http_call(addr2, "GET", &format!("/api/sessions/{sid}/plan"), None);
        assert_eq!(st, 200, "{body}");
        assert!(body.contains("2. fix"));

        stop.store(true, Ordering::Relaxed);
        let _ = handle.join();
        drop(server2);
        let _ = std::fs::remove_dir_all(&ws);
    }

    #[test]
    fn steer_endpoint_injects_running_turn_and_prompt_steer_flag() {
        let ws = temp_dir("steer");
        let sessions_dir = ws.join("sessions");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let engine_addr = listener.local_addr().unwrap();
        listener.set_nonblocking(true).unwrap();
        let stop_engine = Arc::new(AtomicBool::new(false));
        let stop_bg = Arc::clone(&stop_engine);
        let captured: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
        let captured_bg = Arc::clone(&captured);
        let engine_handle = thread::spawn(move || {
            while !stop_bg.load(Ordering::Relaxed) {
                let (stream, _) = match listener.accept() {
                    Ok(v) => v,
                    Err(e) if e.kind() == std::io::ErrorKind::WouldBlock => {
                        thread::sleep(Duration::from_millis(10));
                        continue;
                    }
                    Err(_) => break,
                };
                stream.set_nonblocking(false).unwrap();
                let mut reader = BufReader::new(stream.try_clone().unwrap());
                let mut req_line = String::new();
                if reader.read_line(&mut req_line).unwrap_or(0) == 0 {
                    continue;
                }
                let mut content_length = 0usize;
                let mut line = String::new();
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap_or(0) == 0 || line.trim().is_empty() {
                        break;
                    }
                    if let Some((k, v)) = line.split_once(':') {
                        if k.trim().eq_ignore_ascii_case("content-length") {
                            content_length = v.trim().parse().unwrap_or(0);
                        }
                    }
                }
                let mut body = vec![0u8; content_length];
                if content_length > 0 {
                    let _ = reader.read_exact(&mut body);
                }
                let mut out = stream;
                if !req_line.contains("/chat/completions") {
                    let resp_body = if req_line.contains("/health") {
                        r#"{"status":"ok"}"#
                    } else {
                        r#"{"ok":true}"#
                    };
                    let _ = write!(
                        out,
                        "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{resp_body}",
                        resp_body.len()
                    );
                    let _ = out.flush();
                    continue;
                }
                let text = String::from_utf8_lossy(&body).to_string();
                captured_bg.lock().unwrap().push(text);
                thread::sleep(Duration::from_millis(350));
                let sse = concat!(
                    "data: {\"choices\":[{\"delta\":{\"content\":\"Slow mock reply.\"},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":1000,\"completion_tokens\":5,\"total_tokens\":1005,\"prompt_tokens_details\":{\"cached_tokens\":920}}}\n\n",
                    "data: [DONE]\n\n"
                );
                let _ = write!(
                    out,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nConnection: close\r\n\r\n{sse}"
                );
                let _ = out.flush();
            }
        });
        let engine_url = format!("http://{engine_addr}");
        let mut cfg = Config::default();
        cfg.engine_url = engine_url;
        cfg.sessions_dir = sessions_dir.clone();
        let server = start_daemon(cfg, ws.clone(), "127.0.0.1:0").unwrap();
        let addr = server.local_addr();

        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/prompt",
            Some(r#"{"text":"start slow turn"}"#),
        );
        assert_eq!(st, 202, "{body}");
        thread::sleep(Duration::from_millis(80));
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/steer",
            Some(r#"{"text":"focus on tests"}"#),
        );
        assert_eq!(st, 202, "{body}");
        assert!(body.contains("\"steered\":true"), "{body}");
        let (st, body) = http_call(
            addr,
            "POST",
            "/api/sessions/active/prompt",
            Some(r#"{"text":"also keep it concise","steer":true}"#),
        );
        assert_eq!(st, 202, "{body}");
        assert!(body.contains("\"steered\":true"), "{body}");

        let mut bodies: Vec<String> = Vec::new();
        for _ in 0..200 {
            bodies = captured.lock().unwrap().clone();
            if bodies.len() >= 2 {
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(bodies.len() >= 2, "expected a second model step: {}", bodies.len());
        assert!(bodies[1].contains("focus on tests"), "{}", bodies[1]);
        assert!(bodies[1].contains("also keep it concise"), "{}", bodies[1]);

        let mut persisted = false;
        for _ in 0..120 {
            let (_, body) = http_call(addr, "GET", "/api/sessions/active/messages", None);
            if body.contains("focus on tests") && body.contains("also keep it concise") {
                persisted = true;
                break;
            }
            thread::sleep(Duration::from_millis(25));
        }
        assert!(persisted, "steering messages must be persisted in session history");

        // Idle sessions reject /steer with 409.
        thread::sleep(Duration::from_millis(500));
        let (st, _) = http_call(
            addr,
            "POST",
            "/api/sessions/active/steer",
            Some(r#"{"text":"too late"}"#),
        );
        assert_eq!(st, 409);

        stop_engine.store(true, Ordering::Relaxed);
        let _ = engine_handle.join();
        drop(server);
        let _ = std::fs::remove_dir_all(&ws);
    }

}

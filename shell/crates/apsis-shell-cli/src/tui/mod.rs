//! Smooth, flicker-free 60fps alternate-screen raw-mode TUI built directly on `libc` termios.

pub mod modals;
pub mod theme;
pub mod widgets;

use crate::tui::modals::{
    filter_slash_commands, matching_commands, render_approval_overlay, render_autocomplete,
    render_help_overlay, render_palette_overlay, render_question_overlay, render_search_overlay,
    render_sessions_overlay, render_stats_overlay, PendingApproval, PendingQuestion,
};
use anyhow::Result;
use std::collections::{HashMap, VecDeque};
use std::io::{self, Read, Write};
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};
use apsis_shell_core::{
    prefix_stats, AgentEvent, AgentMode, AgentSession, CacheTier, Config, Effort, EngineClient,
    EngineStatsSnapshot, PermissionGuard, SessionMeta, SessionStore, StepMetric, TodoItem,
};

const FRAME_MS: u64 = 16; // ~60 fps target
const TOK_HISTORY_LEN: usize = 60;

/// RAII guard restoring terminal mode, alt-screen, mouse tracking, and cursor on drop/panic.
struct TermGuard {
    orig: libc::termios,
    active: bool,
}

impl TermGuard {
    fn enter() -> io::Result<Self> {
        let mut orig = unsafe { std::mem::zeroed::<libc::termios>() };
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
            return Err(io::Error::last_os_error());
        }
        let mut raw = orig;
        raw.c_iflag &= !(libc::BRKINT | libc::ICRNL | libc::INPCK | libc::ISTRIP | libc::IXON);
        raw.c_oflag &= !libc::OPOST;
        raw.c_cflag |= libc::CS8;
        raw.c_lflag &= !(libc::ECHO | libc::ICANON | libc::IEXTEN | libc::ISIG);
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 0;

        if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw) } != 0 {
            return Err(io::Error::last_os_error());
        }

        let mut out = io::stdout();
        // Enter alt screen, hide cursor, enable SGR mouse wheel reporting
        let _ = out.write_all(b"\x1b[?1049h\x1b[?25l\x1b[?1000h\x1b[?1006h\x1b[2J\x1b[H");
        let _ = out.flush();

        Ok(Self { orig, active: true })
    }

    fn restore(&mut self) {
        if !self.active {
            return;
        }
        self.active = false;
        let mut out = io::stdout();
        let _ = out.write_all(b"\x1b[?1006l\x1b[?1000l\x1b[?25h\x1b[0m\x1b[?1049l");
        let _ = out.flush();
        unsafe {
            libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &self.orig);
        }
    }
}

impl Drop for TermGuard {
    fn drop(&mut self) {
        self.restore();
    }
}

fn terminal_size() -> (usize, usize) {
    let mut ws = unsafe { std::mem::zeroed::<libc::winsize>() };
    let rc = unsafe { libc::ioctl(libc::STDOUT_FILENO, libc::TIOCGWINSZ, &mut ws) };
    if rc == 0 && ws.ws_col > 0 && ws.ws_row > 0 {
        (ws.ws_col as usize, ws.ws_row as usize)
    } else {
        (100, 30)
    }
}

#[derive(Debug)]
enum InputKey {
    Char(char),
    Enter,
    Backspace,
    Tab,
    Up,
    Down,
    PageUp,
    PageDown,
    F1,
    F2,
    CtrlB,
    CtrlC,
    CtrlF,
    CtrlG,
    CtrlK,
    CtrlL,
    CtrlP,
    CtrlR,
    CtrlS,
    CtrlT,
    CtrlU,
    CtrlW,
    CtrlSlash,
    ShiftTab,
    Esc,
    WheelUp,
    WheelDown,
}

fn poll_input(timeout_ms: i32) -> Vec<InputKey> {
    let mut pfd = libc::pollfd {
        fd: libc::STDIN_FILENO,
        events: libc::POLLIN,
        revents: 0,
    };
    let rc = unsafe { libc::poll(&mut pfd, 1, timeout_ms) };
    if rc <= 0 || (pfd.revents & libc::POLLIN) == 0 {
        return Vec::new();
    }
    let mut buf = [0u8; 256];
    let n = match io::stdin().read(&mut buf) {
        Ok(0) | Err(_) => return Vec::new(),
        Ok(n) => n,
    };
    parse_keys(&buf[..n])
}

fn parse_keys(bytes: &[u8]) -> Vec<InputKey> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        match b {
            0x02 => {
                out.push(InputKey::CtrlB);
                i += 1;
            }
            0x03 => {
                out.push(InputKey::CtrlC);
                i += 1;
            }
            0x06 => {
                out.push(InputKey::CtrlF);
                i += 1;
            }
            0x07 => {
                out.push(InputKey::CtrlG);
                i += 1;
            }
            0x0b => {
                out.push(InputKey::CtrlK);
                i += 1;
            }
            0x0c => {
                out.push(InputKey::CtrlL);
                i += 1;
            }
            0x10 => {
                out.push(InputKey::CtrlP);
                i += 1;
            }
            0x12 => {
                out.push(InputKey::CtrlR);
                i += 1;
            }
            0x13 => {
                out.push(InputKey::CtrlS);
                i += 1;
            }
            0x14 => {
                out.push(InputKey::CtrlT);
                i += 1;
            }
            0x15 => {
                out.push(InputKey::CtrlU);
                i += 1;
            }
            0x17 => {
                out.push(InputKey::CtrlW);
                i += 1;
            }
            0x1f => {
                out.push(InputKey::CtrlSlash);
                i += 1;
            }
            b'\r' | b'\n' => {
                out.push(InputKey::Enter);
                i += 1;
            }
            0x7f | 0x08 => {
                out.push(InputKey::Backspace);
                i += 1;
            }
            b'\t' => {
                out.push(InputKey::Tab);
                i += 1;
            }
            0x1b => {
                if i + 2 < bytes.len() && bytes[i + 1] == b'O' {
                    if bytes[i + 2] == b'P' {
                        out.push(InputKey::F1);
                        i += 3;
                    } else if bytes[i + 2] == b'Q' {
                        out.push(InputKey::F2);
                        i += 3;
                    } else {
                        out.push(InputKey::Esc);
                        i += 1;
                    }
                } else if i + 2 < bytes.len() && bytes[i + 1] == b'[' {
                    match bytes[i + 2] {
                        b'Z' => {
                            out.push(InputKey::ShiftTab);
                            i += 3;
                        }
                        b'A' => {
                            out.push(InputKey::Up);
                            i += 3;
                        }
                        b'B' => {
                            out.push(InputKey::Down);
                            i += 3;
                        }
                        b'5' if i + 3 < bytes.len() && bytes[i + 3] == b'~' => {
                            out.push(InputKey::PageUp);
                            i += 4;
                        }
                        b'6' if i + 3 < bytes.len() && bytes[i + 3] == b'~' => {
                            out.push(InputKey::PageDown);
                            i += 4;
                        }
                        b'1' if i + 4 < bytes.len()
                            && bytes[i + 3] == b'1'
                            && bytes[i + 4] == b'~' =>
                        {
                            out.push(InputKey::F1);
                            i += 5;
                        }
                        b'1' if i + 4 < bytes.len()
                            && bytes[i + 3] == b'2'
                            && bytes[i + 4] == b'~' =>
                        {
                            out.push(InputKey::F2);
                            i += 5;
                        }
                        b'<' => {
                            // SGR mouse wheel: \x1b[<64;x;yM or \x1b[<65;x;yM
                            let rest = &bytes[i + 3..];
                            let mut end = 0;
                            while end < rest.len() && rest[end] != b'M' && rest[end] != b'm' {
                                end += 1;
                            }
                            if end < rest.len() {
                                let seq = std::str::from_utf8(&rest[..end]).unwrap_or("");
                                if seq.starts_with("64;") {
                                    out.push(InputKey::WheelUp);
                                } else if seq.starts_with("65;") {
                                    out.push(InputKey::WheelDown);
                                }
                                i += 3 + end + 1;
                            } else {
                                out.push(InputKey::Esc);
                                i += 1;
                            }
                        }
                        _ => {
                            out.push(InputKey::Esc);
                            i += 1;
                        }
                    }
                } else {
                    out.push(InputKey::Esc);
                    i += 1;
                }
            }
            0x20..=0x7e => {
                out.push(InputKey::Char(b as char));
                i += 1;
            }
            _ => {
                // Multi-byte UTF-8 sequence
                if let Ok(s) = std::str::from_utf8(&bytes[i..]) {
                    if let Some(ch) = s.chars().next() {
                        out.push(InputKey::Char(ch));
                        i += ch.len_utf8();
                        continue;
                    }
                }
                i += 1;
            }
        }
    }
    out
}

enum TranscriptItem {
    User(String),
    Thinking(String),
    Assistant(String),
    Tool {
        call_id: String,
        name: String,
        summary: String,
        done: bool,
        is_error: bool,
        duration_ms: f64,
        added: usize,
        removed: usize,
        diffs: Vec<apsis_shell_core::DiffHunk>,
    },
    Notice {
        level: String,
        text: String,
    },
}

enum WorkerResult {
    Done,
}

#[derive(Debug, Clone, Default)]
struct PaletteState {
    query: String,
    selected: usize,
}

#[derive(Debug, Clone, Default)]
struct SearchState {
    query: String,
}

#[derive(Debug, Clone, Default)]
struct SessionsState {
    items: Vec<SessionMeta>,
    selected: usize,
}

/// Interactive Apsis TUI application state.
pub struct TuiApp {
    config: Config,
    workspace: PathBuf,
    agent: Arc<Mutex<AgentSession>>,
    cancel: Arc<AtomicBool>,
    approvals: Arc<Mutex<HashMap<String, mpsc::Sender<bool>>>>,
    approval_meta: Arc<Mutex<HashMap<String, (String, serde_json::Value)>>>,
    questions: Arc<Mutex<HashMap<String, mpsc::Sender<serde_json::Value>>>>,
    permissions: Arc<Mutex<PermissionGuard>>,
    ev_rx: mpsc::Receiver<AgentEvent>,
    worker_done_rx: Option<mpsc::Receiver<WorkerResult>>,
    stats_stop: Arc<AtomicBool>,
    engine_active: Arc<AtomicBool>,
    latest_stats: Arc<Mutex<Option<EngineStatsSnapshot>>>,
    tok_history: VecDeque<f32>,
    items: Vec<TranscriptItem>,
    todos: Vec<TodoItem>,
    step_metrics: Vec<StepMetric>,
    mode: AgentMode,
    effort: Effort,
    session_id: String,
    model_name: String,
    cache_tier: CacheTier,
    kv_hit_pct: f32,
    ttft_ms: f64,
    prefill_pct: f32,
    context_tokens: usize,
    busy: bool,
    thinking_expanded: bool,
    show_rail: bool,
    show_stats_modal: bool,
    show_help: bool,
    palette: Option<PaletteState>,
    search: Option<SearchState>,
    sessions_picker: Option<SessionsState>,
    transcript_filter: Option<String>,
    input_history: Vec<String>,
    history_idx: Option<usize>,
    history_draft: String,
    approval: Option<PendingApproval>,
    question: Option<PendingQuestion>,
    input: String,
    ac_selected: usize,
    scroll_offset: usize,
    prev_frame: Vec<String>,
    should_quit: bool,
}

impl TuiApp {
    pub fn new(config: Config, workspace: PathBuf) -> Result<Self> {
        let store = SessionStore::create(
            &config.sessions_dir,
            &workspace,
            &config.model,
            config.effort,
            None,
        )?;
        let session_id = store.id().to_string();
        let mut agent = AgentSession::new(config.clone(), workspace.clone(), store);
        let cancel = agent.cancel_handle();
        let approvals = agent.approval_handle();
        let approval_meta = agent.approval_meta_handle();
        let questions = agent.question_handle();
        let permissions = agent.permissions_handle();
        let ev_rx = agent.subscribe();
        let (mode, _) = agent.mode();
        let effort = agent.effort();
        let model_name = config.model.clone();

        let stats_stop = Arc::new(AtomicBool::new(false));
        let engine_active = Arc::new(AtomicBool::new(false));
        let latest_stats = Arc::new(Mutex::new(None));
        let stats_clone = Arc::clone(&latest_stats);
        let _poller = EngineClient::spawn_stats_poller(
            config.engine_url.clone(),
            250,
            1_000,
            Arc::clone(&stats_stop),
            Arc::clone(&engine_active),
            move |snap| {
                if let Ok(mut g) = stats_clone.lock() {
                    *g = Some(snap);
                }
            },
        );

        let pstats = prefix_stats();
        let intro = format!(
            "Ready · static prefix {} chars (~{} est tok, {} tools) · F1 help · Ctrl+P palette · F2 rail · Ctrl+T thinking · Esc cancel",
            pstats.total_chars, pstats.est_tokens, pstats.tool_count
        );

        Ok(Self {
            config,
            workspace,
            agent: Arc::new(Mutex::new(agent)),
            cancel,
            approvals,
            approval_meta,
            questions,
            permissions,
            ev_rx,
            worker_done_rx: None,
            stats_stop,
            engine_active,
            latest_stats,
            tok_history: VecDeque::with_capacity(TOK_HISTORY_LEN),
            items: vec![TranscriptItem::Notice {
                level: "info".to_string(),
                text: intro,
            }],
            todos: Vec::new(),
            step_metrics: Vec::new(),
            mode,
            effort,
            session_id,
            model_name,
            cache_tier: CacheTier::Cold,
            kv_hit_pct: 0.0,
            ttft_ms: 0.0,
            prefill_pct: 0.0,
            context_tokens: pstats.est_tokens,
            busy: false,
            thinking_expanded: false,
            show_rail: true,
            show_stats_modal: false,
            show_help: false,
            palette: None,
            search: None,
            sessions_picker: None,
            transcript_filter: None,
            input_history: Vec::new(),
            history_idx: None,
            history_draft: String::new(),
            approval: None,
            question: None,
            input: String::new(),
            ac_selected: 0,
            scroll_offset: 0,
            prev_frame: Vec::new(),
            should_quit: false,
        })
    }

    pub fn run(&mut self) -> Result<()> {
        let mut _guard = TermGuard::enter()?;
        let mut last_stats_sample = Instant::now();

        while !self.should_quit {
            self.drain_agent_events();
            self.poll_worker_done();

            if last_stats_sample.elapsed() >= Duration::from_millis(250) {
                last_stats_sample = Instant::now();
                self.pull_engine_stats();
            }

            let keys = poll_input(FRAME_MS as i32);
            for key in keys {
                self.handle_key(key);
                if self.should_quit {
                    break;
                }
            }

            self.render_frame()?;
        }

        self.stats_stop.store(true, Ordering::Relaxed);
        self.cancel.store(true, Ordering::Relaxed);
        if let Ok(mut agent) = self.agent.try_lock() {
            agent.shutdown();
        }
        Ok(())
    }

    fn pull_engine_stats(&mut self) {
        let snap = self.latest_stats.lock().ok().and_then(|g| g.clone());
        let Some(s) = snap else {
            return;
        };
        if let Some(req) = &s.request {
            if req.tok_s > 0.0 {
                self.push_tok_sample(req.tok_s as f32);
            }
            if req.prefill_percent > 0.0 {
                self.prefill_pct = req.prefill_percent as f32;
            }
            if req.ttft_ms > 0.0 {
                self.ttft_ms = req.ttft_ms;
            }
            if req.prompt_tokens > 0 {
                self.context_tokens = req.prompt_tokens;
            }
        } else if let Some(last) = &s.last {
            if last.tok_s > 0.0 && self.tok_history.is_empty() {
                self.push_tok_sample(last.tok_s as f32);
            }
            if last.ttft_ms > 0.0 && self.ttft_ms == 0.0 {
                self.ttft_ms = last.ttft_ms;
            }
        }
    }

    fn push_tok_sample(&mut self, v: f32) {
        if !v.is_finite() || v <= 0.0 {
            return;
        }
        if self.tok_history.len() >= TOK_HISTORY_LEN {
            self.tok_history.pop_front();
        }
        self.tok_history.push_back(v);
    }

    fn drain_agent_events(&mut self) {
        while let Ok(ev) = self.ev_rx.try_recv() {
            match ev {
                AgentEvent::TurnStarted { session_id, .. } => {
                    self.session_id = session_id;
                    self.busy = true;
                    self.engine_active.store(true, Ordering::Relaxed);
                }
                AgentEvent::StepStarted {
                    expected_tier,
                    est_prompt_tokens,
                    ..
                } => {
                    self.cache_tier = expected_tier;
                    self.context_tokens = est_prompt_tokens;
                    self.prefill_pct = 0.0;
                }
                AgentEvent::PrefillProgress {
                    percent,
                    total_tokens,
                    reused_tokens,
                    ..
                } => {
                    self.prefill_pct = percent;
                    if total_tokens > 0 {
                        self.context_tokens = total_tokens;
                        self.kv_hit_pct = (reused_tokens as f32 / total_tokens as f32 * 100.0).clamp(0.0, 100.0);
                    }
                }
                AgentEvent::ReasoningDelta { text } => {
                    if let Some(TranscriptItem::Thinking(buf)) = self.items.last_mut() {
                        buf.push_str(&text);
                    } else {
                        self.items.push(TranscriptItem::Thinking(text));
                    }
                }
                AgentEvent::ContentDelta { text } => {
                    if let Some(TranscriptItem::Assistant(buf)) = self.items.last_mut() {
                        buf.push_str(&text);
                    } else {
                        self.items.push(TranscriptItem::Assistant(text));
                    }
                }
                AgentEvent::ToolCallStarted { call } => {
                    let summary = compact_tool_summary(&call.name, &call.arguments);
                    self.items.push(TranscriptItem::Tool {
                        call_id: call.id,
                        name: call.name,
                        summary,
                        done: false,
                        is_error: false,
                        duration_ms: 0.0,
                        added: 0,
                        removed: 0,
                        diffs: Vec::new(),
                    });
                }
                AgentEvent::ToolCallFinished {
                    call_id,
                    is_error,
                    duration_ms,
                    meta,
                    ..
                } => {
                    for item in self.items.iter_mut().rev() {
                        if let TranscriptItem::Tool {
                            call_id: cid,
                            done,
                            is_error: err,
                            duration_ms: dms,
                            added,
                            removed,
                            diffs,
                            ..
                        } = item
                        {
                            if *cid == call_id {
                                *done = true;
                                *err = is_error;
                                *dms = duration_ms;
                                *added = meta.added_lines;
                                *removed = meta.removed_lines;
                                *diffs = meta.diffs;
                                break;
                            }
                        }
                    }
                }
                AgentEvent::ApprovalRequired {
                    request_id,
                    tool,
                    summary,
                    details,
                } => {
                    self.approval = Some(PendingApproval {
                        request_id,
                        tool,
                        summary,
                        details,
                    });
                }
                AgentEvent::ApprovalResolved { request_id, .. } => {
                    if self
                        .approval
                        .as_ref()
                        .map(|a| a.request_id == request_id)
                        .unwrap_or(false)
                    {
                        self.approval = None;
                    }
                }
                AgentEvent::StepFinished {
                    step_index,
                    usage,
                    ttft_ms,
                    decode_ms,
                    decode_tok_s,
                    cache_audit,
                    ..
                } => {
                    self.cache_tier = cache_audit.tier;
                    self.kv_hit_pct = cache_audit.hit_pct;
                    self.ttft_ms = ttft_ms;
                    self.context_tokens = cache_audit.prompt_tokens;
                    self.prefill_pct = 100.0;
                    if decode_tok_s > 0.0 {
                        self.push_tok_sample(decode_tok_s as f32);
                    }
                    self.step_metrics.push(StepMetric {
                        step_index,
                        timestamp_ms: SessionStore::now_ms(),
                        prompt_tokens: cache_audit.prompt_tokens,
                        reused_tokens: cache_audit.reused_tokens,
                        new_prefill_tokens: cache_audit.new_prefill_tokens,
                        hit_pct: cache_audit.hit_pct,
                        cache_tier: cache_audit.tier,
                        output_tokens: usage.completion_tokens,
                        ttft_ms,
                        decode_ms,
                        tok_s: decode_tok_s,
                        tool_ms: 0.0,
                        tool_count: 0,
                    });
                }
                AgentEvent::Compacted {
                    tokens_before,
                    tokens_after,
                    cache_reused_tokens,
                    ..
                } => {
                    self.items.push(TranscriptItem::Notice {
                        level: "info".to_string(),
                        text: format!(
                            "Compacted {tokens_before} -> {tokens_after} tok (reused {cache_reused_tokens} cached tok)"
                        ),
                    });
                }
                AgentEvent::TodoUpdated { todos } => {
                    self.todos = todos;
                }
                AgentEvent::ModeUpdated { mode, .. } => {
                    self.mode = mode;
                }
                AgentEvent::Notice { level, text } => {
                    self.items.push(TranscriptItem::Notice { level, text });
                }
                AgentEvent::TurnFinished {
                    cancelled, error, ..
                } => {
                    self.busy = false;
                    self.engine_active.store(false, Ordering::Relaxed);
                    if cancelled {
                        self.items.push(TranscriptItem::Notice {
                            level: "warn".to_string(),
                            text: "Turn cancelled.".to_string(),
                        });
                    } else if let Some(err) = error {
                        self.items.push(TranscriptItem::Notice {
                            level: "err".to_string(),
                            text: err,
                        });
                    }
                }
                AgentEvent::TelemetryTick { stats } => {
                    if let Ok(mut g) = self.latest_stats.lock() {
                        *g = Some(stats);
                    }
                }
                AgentEvent::QuestionRequired {
                    request_id,
                    questions,
                } => {
                    let mut question_text = String::new();
                    let mut options: Vec<String> = Vec::new();
                    if let Some(arr) = questions.as_array() {
                        if let Some(q0) = arr.first() {
                            if let Some(qt) = q0.get("question").and_then(|v| v.as_str()) {
                                question_text = qt.to_string();
                            }
                            if let Some(opts) = q0.get("options").and_then(|v| v.as_array()) {
                                for o in opts {
                                    if let Some(label) = o.get("label").and_then(|v| v.as_str()) {
                                        let desc = o
                                            .get("description")
                                            .and_then(|v| v.as_str())
                                            .filter(|d| !d.is_empty());
                                        match desc {
                                            Some(d) => options.push(format!("{label} — {d}")),
                                            None => options.push(label.to_string()),
                                        }
                                    }
                                }
                            }
                        }
                        for q in arr.iter().skip(1) {
                            if let Some(qt) = q.get("question").and_then(|v| v.as_str()) {
                                question_text.push_str("\n• ");
                                question_text.push_str(qt);
                            }
                        }
                    }
                    self.question = Some(PendingQuestion {
                        request_id,
                        question: question_text,
                        options,
                        selected: 0,
                    });
                }
                AgentEvent::QuestionResolved { request_id, .. } => {
                    if self
                        .question
                        .as_ref()
                        .map(|q| q.request_id == request_id)
                        .unwrap_or(false)
                    {
                        self.question = None;
                    }
                }
                AgentEvent::QueueUpdated { .. } => {}
                AgentEvent::ToolCallProgress { .. } => {}
            }
        }
    }

    fn poll_worker_done(&mut self) {
        let finished = self
            .worker_done_rx
            .as_ref()
            .and_then(|rx| rx.try_recv().ok())
            .is_some();
        if finished {
            self.worker_done_rx = None;
            self.busy = false;
            self.engine_active.store(false, Ordering::Relaxed);
            if let Ok(agent) = self.agent.try_lock() {
                self.mode = agent.mode().0;
                self.effort = agent.effort();
                self.session_id = agent.session().id().to_string();
                self.todos = agent.todos();
                self.step_metrics = agent.step_metrics();
            }
        }
    }

    fn resolve_active_approval(&mut self, approved: bool, always: bool) {
        let Some(req) = self.approval.take() else {
            return;
        };
        if approved && always {
            let meta = self
                .approval_meta
                .lock()
                .expect("lock approval_meta")
                .get(&req.request_id)
                .cloned();
            let rules = if let Some((tool, args)) = meta {
                apsis_shell_core::rules_for_always(&tool, &args, &self.workspace)
            } else {
                vec![apsis_shell_core::PermissionRule::from_tool(
                    apsis_shell_core::RuleEffect::Allow,
                    &req.tool,
                )]
            };
            if !rules.is_empty() {
                self.permissions
                    .lock()
                    .expect("lock permissions")
                    .add_rules(rules.clone());
                for rule in &rules {
                    let _ = apsis_shell_core::save_rule_persistent(&self.workspace, rule);
                }
            }
        }
        if let Some(tx) = self
            .approvals
            .lock()
            .expect("lock approvals")
            .remove(&req.request_id)
        {
            let _ = tx.send(approved);
        }
    }

    fn resolve_active_question(&mut self, answer_index: Option<usize>) {
        let Some(req) = self.question.take() else {
            return;
        };
        if let Some(idx) = answer_index {
            if let Some(selected) = req.options.get(idx) {
                // Strip the " — description" suffix when sending the answer.
                let label = selected
                    .split(" — ")
                    .next()
                    .unwrap_or(selected)
                    .to_string();
                let payload = serde_json::json!({
                    "answers": [{ "question": req.question, "selected": [label] }]
                });
                if let Some(tx) = self
                    .questions
                    .lock()
                    .expect("lock questions")
                    .remove(&req.request_id)
                {
                    let _ = tx.send(payload);
                }
            }
        } else {
            // Dropping the sender makes the blocked `question` tool return cancelled.
            self.questions
                .lock()
                .expect("lock questions")
                .remove(&req.request_id);
        }
    }

    fn open_palette(&mut self) {
        let query = if let Some(rest) = self.input.strip_prefix('/') {
            rest.trim().to_string()
        } else {
            String::new()
        };
        self.palette = Some(PaletteState { query, selected: 0 });
    }

    fn open_sessions(&mut self) {
        match SessionStore::list(&self.config.sessions_dir) {
            Ok(items) if items.is_empty() => {
                self.items.push(TranscriptItem::Notice {
                    level: "info".to_string(),
                    text: "No saved sessions to resume.".to_string(),
                });
            }
            Ok(items) => {
                self.sessions_picker = Some(SessionsState { items, selected: 0 });
            }
            Err(e) => {
                self.items.push(TranscriptItem::Notice {
                    level: "err".to_string(),
                    text: format!("Failed to list sessions: {e}"),
                });
            }
        }
    }

    fn history_prev(&mut self) {
        if self.input_history.is_empty() {
            return;
        }
        if self.history_idx.is_none() {
            self.history_draft = self.input.clone();
            self.history_idx = Some(self.input_history.len() - 1);
        } else if let Some(i) = self.history_idx {
            if i > 0 {
                self.history_idx = Some(i - 1);
            }
        }
        if let Some(i) = self.history_idx {
            if let Some(cmd) = self.input_history.get(i) {
                self.input = cmd.clone();
                self.ac_selected = 0;
            }
        }
    }

    fn history_next(&mut self) {
        let Some(i) = self.history_idx else {
            return;
        };
        if i + 1 < self.input_history.len() {
            self.history_idx = Some(i + 1);
            if let Some(cmd) = self.input_history.get(i + 1) {
                self.input = cmd.clone();
                self.ac_selected = 0;
            }
        } else {
            self.history_idx = None;
            self.input = self.history_draft.clone();
            self.ac_selected = 0;
        }
    }

    fn delete_last_word(&mut self) {
        let trimmed_len = self.input.trim_end().len();
        let trimmed = &self.input[..trimmed_len];
        let cut = trimmed
            .rfind(char::is_whitespace)
            .map(|i| i + 1)
            .unwrap_or(0);
        self.input.truncate(cut);
        self.ac_selected = 0;
        self.history_idx = None;
    }

    fn cycle_mode(&mut self) {
        if self.busy {
            self.items.push(TranscriptItem::Notice {
                level: "warn".to_string(),
                text: "Wait for current turn or press Esc to cancel before switching mode.".to_string(),
            });
            return;
        }
        let next_cmd = if matches!(self.mode, AgentMode::Plan) {
            "/build"
        } else {
            "/plan"
        };
        let (result, new_mode) = {
            let mut agent = self.agent.lock().expect("lock agent");
            let r = agent.run_command(next_cmd);
            let m = agent.mode().0;
            (r, m)
        };
        match result {
            Ok(msg) => {
                self.mode = new_mode;
                self.items.push(TranscriptItem::Notice {
                    level: "info".to_string(),
                    text: msg,
                });
            }
            Err(e) => {
                self.items.push(TranscriptItem::Notice {
                    level: "err".to_string(),
                    text: e.to_string(),
                });
            }
        }
    }

    fn handle_key(&mut self, key: InputKey) {
        // Question modal
        if self.question.is_some() {
            match key {
                InputKey::Up => {
                    if let Some(q) = self.question.as_mut() {
                        if q.selected > 0 {
                            q.selected -= 1;
                        }
                    }
                }
                InputKey::Down => {
                    if let Some(q) = self.question.as_mut() {
                        if q.selected + 1 < q.options.len() {
                            q.selected += 1;
                        }
                    }
                }
                InputKey::Enter => {
                    let idx = self.question.as_ref().map(|q| q.selected);
                    self.resolve_active_question(idx);
                }
                InputKey::Esc => {
                    self.resolve_active_question(None);
                }
                InputKey::CtrlC => {
                    self.resolve_active_question(None);
                    self.cancel.store(true, Ordering::Relaxed);
                }
                _ => {}
            }
            return;
        }
        // Approval modal takes top priority
        if self.approval.is_some() {
            match key {
                InputKey::Char('y') | InputKey::Char('Y') => {
                    self.resolve_active_approval(true, false);
                }
                InputKey::Char('a') | InputKey::Char('A') => {
                    self.resolve_active_approval(true, true);
                }
                InputKey::Char('n') | InputKey::Char('N') | InputKey::Esc => {
                    self.resolve_active_approval(false, false);
                }
                InputKey::CtrlC => {
                    self.resolve_active_approval(false, false);
                    self.cancel.store(true, Ordering::Relaxed);
                }
                _ => {}
            }
            return;
        }
        // Keyboard shortcut help
        if self.show_help {
            match key {
                InputKey::Esc
                | InputKey::Enter
                | InputKey::F1
                | InputKey::CtrlG
                | InputKey::CtrlSlash
                | InputKey::Char('q')
                | InputKey::Char('Q')
                | InputKey::CtrlC => self.show_help = false,
                _ => {}
            }
            return;
        }
        // Command palette
        if self.palette.is_some() {
            let mut close = false;
            let mut run: Option<String> = None;
            if let Some(p) = self.palette.as_mut() {
                match key {
                    InputKey::Esc | InputKey::CtrlC => close = true,
                    InputKey::Up => {
                        let n = filter_slash_commands(&p.query).len();
                        if n > 0 {
                            p.selected = if p.selected == 0 { n - 1 } else { p.selected - 1 };
                        }
                    }
                    InputKey::Down => {
                        let n = filter_slash_commands(&p.query).len();
                        if n > 0 {
                            p.selected = (p.selected + 1) % n;
                        }
                    }
                    InputKey::Enter => {
                        let matches = filter_slash_commands(&p.query);
                        if let Some((cmd, _)) = matches.get(p.selected) {
                            run = Some(format!("{cmd} "));
                        }
                        close = true;
                    }
                    InputKey::Backspace => {
                        p.query.pop();
                        p.selected = 0;
                    }
                    InputKey::Char(ch) => {
                        p.query.push(ch);
                        p.selected = 0;
                    }
                    _ => {}
                }
            }
            if close {
                self.palette = None;
            }
            if let Some(cmd) = run {
                self.input = cmd;
                self.history_idx = None;
                self.ac_selected = 0;
                self.submit_input();
            }
            return;
        }
        // Transcript filter input
        if self.search.is_some() {
            let mut close = false;
            let mut apply = false;
            if let Some(st) = self.search.as_mut() {
                match key {
                    InputKey::Esc | InputKey::CtrlC => close = true,
                    InputKey::Enter => {
                        apply = true;
                        close = true;
                    }
                    InputKey::Backspace => {
                        st.query.pop();
                    }
                    InputKey::Char(ch) => st.query.push(ch),
                    _ => {}
                }
            }
            if apply {
                let q = self
                    .search
                    .as_ref()
                    .map(|s| s.query.trim().to_string())
                    .unwrap_or_default();
                self.transcript_filter = if q.is_empty() { None } else { Some(q) };
                self.scroll_offset = 0;
            }
            if close {
                self.search = None;
            }
            return;
        }
        // Saved-session picker
        if self.sessions_picker.is_some() {
            let mut close = false;
            let mut chosen: Option<String> = None;
            if let Some(sp) = self.sessions_picker.as_mut() {
                match key {
                    InputKey::Esc | InputKey::CtrlC => close = true,
                    InputKey::Up => {
                        if sp.selected > 0 {
                            sp.selected -= 1;
                        }
                    }
                    InputKey::Down => {
                        if sp.selected + 1 < sp.items.len() {
                            sp.selected += 1;
                        }
                    }
                    InputKey::Enter => {
                        if let Some(meta) = sp.items.get(sp.selected) {
                            chosen = Some(meta.id.clone());
                        }
                        close = true;
                    }
                    _ => {}
                }
            }
            if close {
                self.sessions_picker = None;
            }
            if let Some(id) = chosen {
                self.input = format!("/resume {id}");
                self.history_idx = None;
                self.ac_selected = 0;
                self.submit_input();
            }
            return;
        }

        // /stats modal
        if self.show_stats_modal {
            match key {
                InputKey::Esc | InputKey::Enter | InputKey::Char('q') | InputKey::Char('Q') => {
                    self.show_stats_modal = false;
                }
                InputKey::CtrlC | InputKey::CtrlS => {
                    self.show_stats_modal = false;
                }
                _ => {}
            }
            return;
        }

        match key {
            InputKey::CtrlC => {
                if self.busy {
                    self.cancel.store(true, Ordering::Relaxed);
                } else {
                    self.should_quit = true;
                }
            }
            InputKey::Esc => {
                if self.busy {
                    self.cancel.store(true, Ordering::Relaxed);
                } else if self.transcript_filter.is_some() {
                    self.transcript_filter = None;
                }
            }
            InputKey::F1 | InputKey::CtrlG | InputKey::CtrlSlash => {
                self.show_help = true;
            }
            InputKey::CtrlP | InputKey::CtrlK => {
                self.open_palette();
            }
            InputKey::CtrlR => {
                self.open_sessions();
            }
            InputKey::CtrlF => {
                self.search = Some(SearchState {
                    query: self.transcript_filter.clone().unwrap_or_default(),
                });
            }
            InputKey::CtrlL => {
                self.items.clear();
                self.transcript_filter = None;
                self.scroll_offset = 0;
                self.items.push(TranscriptItem::Notice {
                    level: "info".to_string(),
                    text: "Transcript cleared (session preserved; /new starts a fresh session).".to_string(),
                });
            }
            InputKey::CtrlS => {
                self.show_stats_modal = true;
            }
            InputKey::F2 | InputKey::CtrlB => {
                self.show_rail = !self.show_rail;
            }
            InputKey::CtrlT => {
                self.thinking_expanded = !self.thinking_expanded;
            }
            InputKey::CtrlU => {
                self.input.clear();
                self.ac_selected = 0;
                self.history_idx = None;
            }
            InputKey::CtrlW => {
                self.delete_last_word();
            }
            InputKey::ShiftTab => {
                self.cycle_mode();
            }
            InputKey::PageUp | InputKey::WheelUp => {
                self.scroll_offset = self.scroll_offset.saturating_add(4);
            }
            InputKey::PageDown | InputKey::WheelDown => {
                self.scroll_offset = self.scroll_offset.saturating_sub(4);
            }
            InputKey::Up => {
                let matches = matching_commands(&self.input);
                if !matches.is_empty() {
                    self.ac_selected = self.ac_selected.saturating_sub(1);
                } else {
                    self.history_prev();
                }
            }
            InputKey::Down => {
                let matches = matching_commands(&self.input);
                if !matches.is_empty() {
                    self.ac_selected = (self.ac_selected + 1).min(matches.len().saturating_sub(1));
                } else {
                    self.history_next();
                }
            }
            InputKey::Tab => {
                let matches = matching_commands(&self.input);
                if let Some((cmd, _)) = matches.get(self.ac_selected) {
                    self.input = format!("{cmd} ");
                    self.ac_selected = 0;
                    self.history_idx = None;
                }
            }
            InputKey::Backspace => {
                self.input.pop();
                self.ac_selected = 0;
                self.history_idx = None;
            }
            InputKey::Char(ch) => {
                self.input.push(ch);
                self.ac_selected = 0;
                self.history_idx = None;
            }
            InputKey::Enter => {
                self.submit_input();
            }
        }
    }

    fn submit_input(&mut self) {
        let text = self.input.trim().to_string();
        if text.is_empty() {
            return;
        }
        if self.input_history.last().map(String::as_str) != Some(text.as_str()) {
            self.input_history.push(text.clone());
            if self.input_history.len() > 200 {
                self.input_history.remove(0);
            }
        }
        self.history_idx = None;
        self.history_draft.clear();
        self.input.clear();
        self.ac_selected = 0;
        self.scroll_offset = 0;

        if text == "/exit" || text == "/quit" {
            self.should_quit = true;
            return;
        }
        if text == "/stats" {
            self.show_stats_modal = true;
            return;
        }
        if text.starts_with('/') {
            if self.busy {
                self.items.push(TranscriptItem::Notice {
                    level: "warn".to_string(),
                    text: "Wait for current turn or press Esc to cancel.".to_string(),
                });
                return;
            }
            let out = self
                .agent
                .lock()
                .expect("lock agent")
                .run_command(&text);
            match out {
                Ok(msg) => {
                    if let Ok(a) = self.agent.try_lock() {
                        self.mode = a.mode().0;
                        self.effort = a.effort();
                        self.session_id = a.session().id().to_string();
                        self.todos = a.todos();
                        self.step_metrics = a.step_metrics();
                    }
                    if text == "/new" || text == "/clear" {
                        self.items.clear();
                        self.transcript_filter = None;
                    }
                    self.items.push(TranscriptItem::Notice {
                        level: "info".to_string(),
                        text: msg,
                    });
                }
                Err(e) => {
                    self.items.push(TranscriptItem::Notice {
                        level: "err".to_string(),
                        text: e.to_string(),
                    });
                }
            }
            return;
        }

        if self.busy {
            self.items.push(TranscriptItem::Notice {
                level: "warn".to_string(),
                text: "Agent is busy — press Esc to cancel the active turn.".to_string(),
            });
            return;
        }

        self.items.push(TranscriptItem::User(text.clone()));
        self.busy = true;
        self.engine_active.store(true, Ordering::Relaxed);
        self.cancel.store(false, Ordering::Relaxed);

        let (done_tx, done_rx) = mpsc::channel();
        self.worker_done_rx = Some(done_rx);
        let agent = Arc::clone(&self.agent);

        let _ = thread::Builder::new()
            .name("apsis-tui-worker".to_string())
            .spawn(move || {
                let mut g = agent.lock().expect("lock agent");
                let _ = g.run_prompt(&text);
                drop(g);
                let _ = done_tx.send(WorkerResult::Done);
            });
    }

    fn render_frame(&mut self) -> io::Result<()> {
        let (cols, rows) = terminal_size();
        if cols < 20 || rows < 8 {
            return Ok(());
        }

        let show_rail = self.show_rail && cols >= 88;
        let rail_w = if show_rail { 32 } else { 0 };
        let main_w = if show_rail {
            cols.saturating_sub(rail_w + 1)
        } else {
            cols
        };

        let mut frame: Vec<String> = Vec::with_capacity(rows);

        // Row 0: Header bar
        let badge = widgets::render_cache_badge(self.cache_tier, self.kv_hit_pct);
        let last_tok_s = self.tok_history.back().copied().unwrap_or(0.0);
        let header_left = format!(
            " {} {}  {} ({})  {}  {}",
            theme::style("◆ APSIS SHELL", theme::TEAL_HI, true),
            theme::style(env!("CARGO_PKG_VERSION"), theme::MUTE, false),
            theme::style(&self.model_name, theme::INK, false),
            theme::style(self.effort.as_str(), theme::SEC, false),
            badge,
            theme::style(&format!("{:.0}ms", self.ttft_ms), theme::SEC, false),
        );
        let header_right = format!(
            "{}  {} ",
            theme::style(&format!("{last_tok_s:.1} tok/s"), theme::TEAL_HI, true),
            theme::style(&format!("[{}]", self.mode.as_str()), theme::AMBER, false),
        );
        let pad_hdr = cols.saturating_sub(
            theme::visible_width(&header_left) + theme::visible_width(&header_right),
        );
        let header_line = format!(
            "{}{}{}{}",
            theme::bg(theme::SURFACE),
            header_left,
            " ".repeat(pad_hdr),
            header_right,
        );
        frame.push(theme::fit_width(&header_line, cols));

        // Row 1: Quiet divider
        let rule = if show_rail {
            format!(
                "{}{}{}",
                "─".repeat(main_w),
                "┬",
                "─".repeat(rail_w)
            )
        } else {
            "─".repeat(cols)
        };
        frame.push(theme::style(&rule, theme::RULE_FRAME, false));

        // Body rows (reserve header=2, divider=1, input=1, footer=1 -> 5 chrome rows)
        let ac_matches = matching_commands(&self.input);
        let ac_h = ac_matches.len().min(6);
        let body_h = rows.saturating_sub(5 + ac_h);

        let transcript = self.build_transcript_lines(main_w.saturating_sub(2));
        let total = transcript.len();
        let max_scroll = total.saturating_sub(body_h);
        if self.scroll_offset > max_scroll {
            self.scroll_offset = max_scroll;
        }
        let end = total.saturating_sub(self.scroll_offset);
        let start = end.saturating_sub(body_h);
        let visible_transcript = &transcript[start..end];

        let rail_lines = if show_rail {
            self.build_rail_lines(rail_w.saturating_sub(2), body_h)
        } else {
            Vec::new()
        };

        for r in 0..body_h {
            let left = visible_transcript
                .get(r)
                .map(String::as_str)
                .unwrap_or("");
            let left_cell = format!(" {}", theme::fit_width(left, main_w.saturating_sub(1)));
            if show_rail {
                let right = rail_lines.get(r).map(String::as_str).unwrap_or("");
                let right_cell =
                    format!(" {}", theme::fit_width(right, rail_w.saturating_sub(1)));
                frame.push(format!(
                    "{}{}{}",
                    left_cell,
                    theme::style("│", theme::RULE_FRAME, false),
                    right_cell
                ));
            } else {
                frame.push(left_cell);
            }
        }

        // Autocomplete popup rows above input bar
        if ac_h > 0 {
            for row in render_autocomplete(&ac_matches, self.ac_selected, cols) {
                frame.push(row);
            }
        }

        // Bottom rule
        let bottom_rule = if show_rail {
            format!(
                "{}{}{}",
                "─".repeat(main_w),
                "┴",
                "─".repeat(rail_w)
            )
        } else {
            "─".repeat(cols)
        };
        frame.push(theme::style(&bottom_rule, theme::RULE_FRAME, false));

        // Input line
        let prompt_glyph = if self.busy {
            theme::style(" ◉ ", theme::AMBER, true)
        } else {
            theme::style(" ▸ ", theme::TEAL_HI, true)
        };
        let input_vis = theme::truncate_plain(&self.input, cols.saturating_sub(6));
        let cursor = if self.busy { "" } else { "▌" };
        let input_row = format!(
            "{}{}{}{}",
            theme::bg(theme::WELL),
            prompt_glyph,
            theme::style(&input_vis, theme::INK, false),
            theme::style(cursor, theme::TEAL_HI, false),
        );
        frame.push(theme::fit_width(&input_row, cols));

        // Footer key hints
        let status = if self.busy {
            theme::style("STREAMING", theme::AMBER, true)
        } else {
            theme::style("IDLE", theme::TEAL, false)
        };
        let footer = format!(
            " {status} · {}  ·  {}  ·  {}  ·  {}  ·  {}  ·  {}",
            theme::style("F1 help", theme::MUTE, false),
            theme::style("Ctrl+P palette", theme::MUTE, false),
            theme::style("Ctrl+R sessions", theme::MUTE, false),
            theme::style("F2 rail", theme::MUTE, false),
            theme::style("Ctrl+T thinking", theme::MUTE, false),
            theme::style("Esc cancel / Ctrl+C quit", theme::MUTE, false),
        );
        let filter_note = self
            .transcript_filter
            .as_ref()
            .map(|q| format!("  ·  FILTER: {q} (Esc clears)"));
        let footer = match filter_note {
            Some(note) => format!("{}{}", footer, theme::style(&note, theme::AMBER, false)),
            None => footer,
        };
        frame.push(theme::fit_width(&footer, cols));

        // Overlay modals centered inside body region
        if let Some(req) = &self.approval {
            let overlay = render_approval_overlay(req, cols);
            Self::composite_overlay(&mut frame, &overlay, cols, rows);
        } else if let Some(q) = &self.question {
            let overlay = render_question_overlay(q, cols);
            Self::composite_overlay(&mut frame, &overlay, cols, rows);
        } else if self.show_help {
            let overlay = render_help_overlay(cols);
            Self::composite_overlay(&mut frame, &overlay, cols, rows);
        } else if let Some(pal) = &self.palette {
            let matches = filter_slash_commands(&pal.query);
            let overlay = render_palette_overlay(&matches, pal.selected, &pal.query, cols);
            Self::composite_overlay(&mut frame, &overlay, cols, rows);
        } else if let Some(st) = &self.search {
            let overlay = render_search_overlay(&st.query, cols);
            Self::composite_overlay(&mut frame, &overlay, cols, rows);
        } else if let Some(sp) = &self.sessions_picker {
            let overlay = render_sessions_overlay(&sp.items, sp.selected, cols);
            Self::composite_overlay(&mut frame, &overlay, cols, rows);
        } else if self.show_stats_modal {
            let snap = self.latest_stats.lock().ok().and_then(|g| g.clone());
            let overlay = render_stats_overlay(&self.step_metrics, snap.as_ref(), cols);
            Self::composite_overlay(&mut frame, &overlay, cols, rows);
        }

        // Line-diffed synchronized write for flicker-free 60fps updates
        let mut out = io::stdout();
        let mut buf = String::with_capacity(4096);
        buf.push_str("\x1b[?2026h");
        let max_rows = frame.len().min(rows);
        for (idx, line) in frame.iter().take(max_rows).enumerate() {
            if self.prev_frame.get(idx) != Some(line) {
                buf.push_str(&format!("\x1b[{};1H{}\x1b[K", idx + 1, line));
            }
        }
        buf.push_str("\x1b[?2026l");
        if buf.len() > "\x1b[?2026h\x1b[?2026l".len() {
            out.write_all(buf.as_bytes())?;
            out.flush()?;
        }
        self.prev_frame = frame;
        Ok(())
    }

    fn composite_overlay(frame: &mut [String], overlay: &[String], cols: usize, rows: usize) {
        let start_row = rows.saturating_sub(overlay.len()) / 2;
        for (i, line) in overlay.iter().enumerate() {
            let r = start_row + i;
            if r < frame.len() {
                let lw = theme::visible_width(line);
                let left_pad = cols.saturating_sub(lw) / 2;
                let composed = format!("{}{}", " ".repeat(left_pad), line);
                frame[r] = theme::fit_width(&composed, cols);
            }
        }
    }

    fn build_transcript_lines(&self, width: usize) -> Vec<String> {
        let mut out = Vec::new();
        for item in &self.items {
            match item {
                TranscriptItem::User(text) => {
                    out.push(String::new());
                    let wrapped = widgets::wrap_text(text, width.saturating_sub(4).max(12));
                    for (i, l) in wrapped.iter().enumerate() {
                        if i == 0 {
                            out.push(format!(
                                "{} {}",
                                theme::style("▸", theme::TEAL_HI, true),
                                theme::style(l, theme::INK, true)
                            ));
                        } else {
                            out.push(format!("  {}", theme::style(l, theme::INK, false)));
                        }
                    }
                }
                TranscriptItem::Thinking(text) => {
                    out.extend(widgets::render_thinking_block(
                        text,
                        self.thinking_expanded,
                        width,
                    ));
                }
                TranscriptItem::Assistant(text) => {
                    for l in widgets::wrap_text(text, width.saturating_sub(2).max(12)) {
                        out.push(theme::style(&l, theme::SEC, false));
                    }
                }
                TranscriptItem::Tool {
                    name,
                    summary,
                    done,
                    is_error,
                    duration_ms,
                    added,
                    removed,
                    diffs,
                    ..
                } => {
                    out.push(widgets::render_tool_card(
                        name,
                        summary,
                        *done,
                        *is_error,
                        *duration_ms,
                        *added,
                        *removed,
                        width,
                    ));
                    if !diffs.is_empty() {
                        out.extend(widgets::render_diff_lines(diffs, width, 12));
                    }
                }
                TranscriptItem::Notice { level, text } => {
                    let color = match level.as_str() {
                        "err" => theme::ERR,
                        "warn" => theme::AMBER,
                        _ => theme::MUTE,
                    };
                    for l in widgets::wrap_text(text, width.saturating_sub(2).max(12)) {
                        out.push(theme::style(&l, color, false));
                    }
                }
            }
        }
        if let Some(q) = &self.transcript_filter {
            let needle = q.to_ascii_lowercase();
            let filtered: Vec<String> = out
                .into_iter()
                .filter(|l| strip_ansi_plain(l).to_ascii_lowercase().contains(&needle))
                .collect();
            let mut res = Vec::with_capacity(filtered.len() + 1);
            res.push(theme::style(
                &format!(
                    "FILTER '{}' — {} matching line(s) · Esc clears",
                    q,
                    filtered.len()
                ),
                theme::AMBER,
                true,
            ));
            res.extend(filtered);
            return res;
        }
        out
    }

    fn build_rail_lines(&self, width: usize, _height: usize) -> Vec<String> {
        let mut out = Vec::new();
        let snap = self.latest_stats.lock().ok().and_then(|g| g.clone());

        // KV Cache
        out.push(theme::style("KV CACHE", theme::MUTE, true));
        out.push(widgets::render_cache_badge(self.cache_tier, self.kv_hit_pct));
        out.push(theme::style(
            &format!("TTFT {:.0}ms · {} steps", self.ttft_ms, self.step_metrics.len()),
            theme::SEC,
            false,
        ));
        out.push(String::new());

        // Sparkline (60 samples, 50 tok/s line)
        let samples: Vec<f32> = self.tok_history.iter().copied().collect();
        let cur_ts = samples.last().copied().unwrap_or(0.0);
        out.push(theme::style(
            &format!("THROUGHPUT  {cur_ts:.1} tok/s"),
            theme::MUTE,
            true,
        ));
        out.push(widgets::render_sparkline(&samples, width.min(28), 50.0));
        out.push(theme::style("target 50 tok/s", theme::MUTED, false));
        out.push(String::new());

        // Prefill progress (when active)
        if self.busy && self.prefill_pct > 0.0 && self.prefill_pct < 100.0 {
            out.push(theme::style(
                &format!("PREFILL  {:.0}%", self.prefill_pct),
                theme::AMBER,
                true,
            ));
            out.push(widgets::render_progress_bar(
                self.prefill_pct / 100.0,
                width.min(28),
                theme::AMBER,
            ));
            out.push(String::new());
        }

        // Context occupancy
        let ctx_max = self.config.context_window.max(1);
        let ctx_ratio = (self.context_tokens as f32 / ctx_max as f32).clamp(0.0, 1.0);
        let ctx_color = if ctx_ratio > 0.85 {
            theme::ERR
        } else if ctx_ratio > 0.65 {
            theme::AMBER
        } else {
            theme::TEAL
        };
        out.push(theme::style(
            &format!(
                "CONTEXT  {:.1}k / {:.0}k",
                self.context_tokens as f32 / 1000.0,
                ctx_max as f32 / 1000.0
            ),
            theme::MUTE,
            true,
        ));
        out.push(widgets::render_progress_bar(
            ctx_ratio,
            width.min(28),
            ctx_color,
        ));
        out.push(String::new());

        // VRAM / GPU
        if let Some(s) = &snap {
            let vram_gb = s.engine.vram_used as f64 / 1073741824.0;
            let budget_gb = s.engine.vram_budget as f64 / 1073741824.0;
            out.push(theme::style("ENGINE / GPU", theme::MUTE, true));
            out.push(theme::style(
                &format!("VRAM {vram_gb:.2}/{budget_gb:.2} GB"),
                theme::SEC,
                false,
            ));
            out.push(theme::style(
                &format!(
                    "slots {}/{} · hit {:.1}%",
                    s.engine.slots_used, s.engine.slots_total, s.engine.cache_hit_rate
                ),
                theme::SEC,
                false,
            ));
            out.push(String::new());
        }

        // Session info
        out.push(theme::style("WORKSPACE", theme::MUTE, true));
        let ws_name = self
            .workspace
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or(".");
        out.push(theme::style(
            &theme::truncate_plain(
                &format!("{ws_name} ({})", &self.session_id[..self.session_id.len().min(8)]),
                width,
            ),
            theme::SEC,
            false,
        ));
        out.push(String::new());

        // Active todos
        out.extend(widgets::render_todos(&self.todos, width));

        out
    }
}

fn strip_ansi_plain(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
            continue;
        }
        out.push(ch);
    }
    out
}

fn compact_tool_summary(name: &str, raw_args: &str) -> String {
    let Ok(v) = serde_json::from_str::<serde_json::Value>(raw_args) else {
        return raw_args.trim().to_string();
    };
    match name {
        "read" | "write" | "edit" | "view_image" | "lsp" => v
            .get("path")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        "workflow" => format!(
            "{} {}",
            v.get("action").and_then(|x| x.as_str()).unwrap_or(""),
            v.get("name").and_then(|x| x.as_str()).unwrap_or("")
        )
        .trim()
        .to_string(),
        "bash" => v
            .get("description")
            .or_else(|| v.get("command"))
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        "run_code" => v
            .get("code")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .lines()
            .next()
            .unwrap_or("")
            .trim()
            .to_string(),
        "search" => v
            .get("pattern")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        "skill" => v
            .get("name")
            .and_then(|x| x.as_str())
            .unwrap_or("")
            .to_string(),
        "mcp" => format!(
            "{} {}",
            v.get("action").and_then(|x| x.as_str()).unwrap_or(""),
            v.get("tool").and_then(|x| x.as_str()).unwrap_or("")
        )
        .trim()
        .to_string(),
        _ => raw_args.chars().take(40).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tui::modals::matching_commands;
    use crate::tui::theme::{fit_width, truncate_plain, visible_width};
    use crate::tui::widgets::{render_cache_badge, render_diff_lines, render_sparkline, wrap_text};
    use apsis_shell_core::{DiffHunk, DiffLine, DiffLineKind};

    #[test]
    fn parses_escape_control_sequences_and_utf8_keys() {
        let keys = parse_keys(
            b"\x1bOP\x1bOQ\x1b[Z\x1b[11~\x10\x0b\x06\x07\x12\x13\x0c\x15\x17\x1f\x14\x1b[5~\x1b[6~\x1b[<64;10;5M\x1b[<65;10;5M",
        );
        assert!(matches!(keys[0], InputKey::F1));
        assert!(matches!(keys[1], InputKey::F2));
        assert!(matches!(keys[2], InputKey::ShiftTab));
        assert!(matches!(keys[3], InputKey::F1));
        assert!(matches!(keys[4], InputKey::CtrlP));
        assert!(matches!(keys[5], InputKey::CtrlK));
        assert!(matches!(keys[6], InputKey::CtrlF));
        assert!(matches!(keys[7], InputKey::CtrlG));
        assert!(matches!(keys[8], InputKey::CtrlR));
        assert!(matches!(keys[9], InputKey::CtrlS));
        assert!(matches!(keys[10], InputKey::CtrlL));
        assert!(matches!(keys[11], InputKey::CtrlU));
        assert!(matches!(keys[12], InputKey::CtrlW));
        assert!(matches!(keys[13], InputKey::CtrlSlash));
        assert!(matches!(keys[14], InputKey::CtrlT));
        assert!(matches!(keys[15], InputKey::PageUp));
        assert!(matches!(keys[16], InputKey::PageDown));
        assert!(matches!(keys[17], InputKey::WheelUp));
        assert!(matches!(keys[18], InputKey::WheelDown));

        let cyr = parse_keys("привет".as_bytes());
        assert_eq!(cyr.len(), 6);
        assert!(matches!(cyr[0], InputKey::Char('п')));
    }

    #[test]
    fn palette_help_search_and_session_overlays_render() {
        let palette = filter_slash_commands("comp");
        assert!(palette.iter().any(|(c, _)| *c == "/compact"));
        assert!(filter_slash_commands("").len() == crate::tui::modals::SLASH_COMMANDS.len());
        let pal_lines = render_palette_overlay(&palette, 0, "comp", 100);
        assert!(pal_lines.iter().any(|l| strip_ansi_plain(l).contains("/compact")));

        let help = render_help_overlay(100);
        assert!(help
            .iter()
            .any(|l| strip_ansi_plain(l).contains("Ctrl+P / Ctrl+K")));
        assert!(help.iter().any(|l| strip_ansi_plain(l).contains("Shift+Tab")));

        let search = render_search_overlay("error", 100);
        assert!(search
            .iter()
            .any(|l| strip_ansi_plain(l).contains("/ error")));

        let meta = SessionMeta {
            id: "12345678-aaaa-bbbb-cccc-ddddeeeeffff".to_string(),
            cwd: PathBuf::from("/tmp"),
            model: "qwen4".to_string(),
            effort: Effort::High,
            title: "Demo session".to_string(),
            created_at_ms: 1,
            updated_at_ms: 2,
            event_count: 7,
            parent_id: None,
            root_session_id: "12345678-aaaa-bbbb-cccc-ddddeeeeffff".to_string(),
        };
        let sessions = render_sessions_overlay(&[meta], 0, 100);
        assert!(sessions
            .iter()
            .any(|l| strip_ansi_plain(l).contains("Demo session")));
        assert_eq!(strip_ansi_plain("\x1b[38;2;1;2;3mhi\x1b[0m"), "hi");
    }

    #[test]
    fn widgets_and_theme_handle_ansi_and_utf8() {
        let badge = render_cache_badge(CacheTier::Live, 99.1);
        assert!(badge.contains("LIVE"));
        assert!(badge.contains("99.1%"));
        assert_eq!(visible_width(&fit_width(&badge, 16)), 16);

        let spark = render_sparkline(&[40.0, 50.0, 62.4, 68.9], 10, 50.0);
        assert_eq!(visible_width(&spark), 10);

        assert_eq!(truncate_plain("abcdefgh", 5), "abcd…");
        assert_eq!(wrap_text("one two three four", 10).len(), 2);

        let hunk = DiffHunk {
            file: "a.rs".to_string(),
            old_start: 1,
            new_start: 1,
            lines: vec![
                DiffLine {
                    kind: DiffLineKind::Remove,
                    text: "old".to_string(),
                },
                DiffLine {
                    kind: DiffLineKind::Add,
                    text: "new".to_string(),
                },
            ],
        };
        let diff = render_diff_lines(&[hunk], 40, 10);
        assert_eq!(diff.len(), 3);

        let ac = matching_commands("/com");
        assert_eq!(ac.len(), 1);
        assert_eq!(ac[0].0, "/compact");
    }
}

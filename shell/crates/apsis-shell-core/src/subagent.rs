//! Cache-aware subagent manager supporting `spawn`, `fork`, `send`, `wait`, and `list`.
//!
//! Concurrency invariant:
//! - Single-slot local `apsis-core` (`has_secondary_engine == false`): runs subagents
//!   synchronously/serialized so they never interleave with the parent's active step and
//!   cleanly share the `base` KV-cache prefix.
//! - Dedicated secondary engine (`has_secondary_engine == true`): runs subagents on a
//!   background thread in parallel with the parent.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::BTreeMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const DEFAULT_WAIT_TIMEOUT_MS: u64 = 30_000;

/// Lifecycle state of a managed subagent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SubagentStatus {
    Running,
    Idle,
    Completed,
    Failed(String),
}

impl SubagentStatus {
    fn label(&self) -> String {
        match self {
            SubagentStatus::Running => "running".to_string(),
            SubagentStatus::Idle => "idle".to_string(),
            SubagentStatus::Completed => "completed".to_string(),
            SubagentStatus::Failed(err) => format!("failed: {err}"),
        }
    }

    fn is_running(&self) -> bool {
        matches!(self, SubagentStatus::Running)
    }
}

/// Public summary snapshot of a subagent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SubagentSummary {
    pub name: String,
    pub forked: bool,
    pub status: SubagentStatus,
    pub last_output: Option<String>,
    pub session_id: Option<String>,
    /// Elapsed milliseconds since the subagent started (frozen on completion).
    #[serde(default)]
    pub elapsed_ms: u64,
}

impl SubagentSummary {
    /// Status string for JSON consumers (`running|idle|completed|failed`).
    pub fn status_str(&self) -> &'static str {
        match &self.status {
            SubagentStatus::Running => "running",
            SubagentStatus::Idle => "idle",
            SubagentStatus::Completed => "completed",
            SubagentStatus::Failed(_) => "failed",
        }
    }

    /// Error text when the subagent failed.
    pub fn error(&self) -> Option<String> {
        match &self.status {
            SubagentStatus::Failed(err) => Some(err.clone()),
            _ => None,
        }
    }

    /// JSON-friendly representation used by `/api/telemetry` and `/api/sessions/:id`.
    pub fn to_json_value(&self) -> Value {
        serde_json::json!({
            "name": self.name,
            "forked": self.forked,
            "status": self.status_str(),
            "error": self.error(),
            "elapsed_ms": self.elapsed_ms,
            "session_id": self.session_id,
            "last_output": self.last_output,
        })
    }
}

/// Execution backend invoked to run a subagent task.
pub trait SubagentRunner: Send + Sync {
    /// Run a single prompt for subagent `name`, optionally forked from `forked_from`.
    /// Returns `(final_answer, session_id)`.
    fn run_task(
        &self,
        name: &str,
        prompt: &str,
        forked_from: Option<&str>,
        cancel: Arc<AtomicBool>,
    ) -> Result<(String, Option<String>), String>;
}

struct SubagentRecord {
    name: String,
    forked: bool,
    status: SubagentStatus,
    last_output: Option<String>,
    session_id: Option<String>,
    parent_session_id: Option<String>,
    pending_messages: Vec<String>,
    cancel: Arc<AtomicBool>,
    started_at: Instant,
    finished_elapsed_ms: Option<u64>,
}

impl SubagentRecord {
    fn summary(&self) -> SubagentSummary {
        let elapsed_ms = self
            .finished_elapsed_ms
            .unwrap_or_else(|| self.started_at.elapsed().as_millis() as u64);
        SubagentSummary {
            name: self.name.clone(),
            forked: self.forked,
            status: self.status.clone(),
            last_output: self.last_output.clone(),
            session_id: self.session_id.clone(),
            elapsed_ms,
        }
    }
}

struct SharedState {
    records: Mutex<BTreeMap<String, SubagentRecord>>,
    changed: Condvar,
    next_auto_id: Mutex<u64>,
}

impl SharedState {
    fn new() -> Self {
        Self {
            records: Mutex::new(BTreeMap::new()),
            changed: Condvar::new(),
            next_auto_id: Mutex::new(1),
        }
    }

    fn alloc_name(&self) -> String {
        let mut id = self.next_auto_id.lock().expect("lock next_auto_id");
        let name = format!("agent-{}", *id);
        *id += 1;
        name
    }

    fn finish(&self, name: &str, res: Result<(String, Option<String>), String>) {
        let mut records = self.records.lock().expect("lock records");
        if let Some(rec) = records.get_mut(name) {
            rec.finished_elapsed_ms = Some(rec.started_at.elapsed().as_millis() as u64);
            match res {
                Ok((answer, sid)) => {
                    rec.last_output = Some(answer);
                    if sid.is_some() {
                        rec.session_id = sid;
                    }
                    rec.status = SubagentStatus::Completed;
                }
                Err(err) => {
                    rec.last_output = Some(err.clone());
                    rec.status = SubagentStatus::Failed(err);
                }
            }
        }
        self.changed.notify_all();
    }
}

/// Manages subagent lifecycle and enforces serialized vs parallel execution policy.
pub struct SubagentManager {
    has_secondary_engine: bool,
    runner: Option<Arc<dyn SubagentRunner>>,
    state: Arc<SharedState>,
}

impl SubagentManager {
    /// Create a new manager. Set `has_secondary_engine` to `true` only when a dedicated
    /// secondary inference endpoint is available; otherwise subagents run serialized.
    pub fn new(has_secondary_engine: bool) -> Self {
        Self {
            has_secondary_engine,
            runner: None,
            state: Arc::new(SharedState::new()),
        }
    }

    /// Install the execution backend used for `spawn`, `fork`, and `send`.
    pub fn set_runner(&mut self, runner: Arc<dyn SubagentRunner>) {
        self.runner = Some(runner);
    }

    /// Execute a subagent tool action (`spawn`, `fork`, `send`, `wait`, `list`).
    pub fn handle_tool(&self, args: &Value, parent_session_id: &str) -> Result<String, String> {
        let action = match args.get("action").and_then(Value::as_str) {
            Some(a) => a,
            None if args.get("task").is_some() || args.get("prompt").is_some() => "spawn",
            None => return Err("missing required 'action' field".to_string()),
        };

        match action {
            "spawn" => self.action_spawn(args, parent_session_id, false),
            "fork" => self.action_spawn(args, parent_session_id, true),
            "send" => self.action_send(args),
            "wait" => self.action_wait(args),
            "list" => Ok(self.action_list()),
            other => Err(format!(
                "unknown subagent action '{other}' (expected spawn|fork|send|wait|list)"
            )),
        }
    }

    fn action_spawn(
        &self,
        args: &Value,
        parent_session_id: &str,
        forked: bool,
    ) -> Result<String, String> {
        let prompt = args
            .get("prompt")
            .or_else(|| args.get("task"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "spawn/fork requires non-empty 'prompt' (or 'task')".to_string())?
            .to_string();

        let name = args
            .get("name")
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .map(ToOwned::to_owned)
            .unwrap_or_else(|| self.state.alloc_name());

        let runner = self
            .runner
            .clone()
            .ok_or_else(|| "subagent runner is not configured".to_string())?;

        let forked_from = forked.then(|| parent_session_id.to_string());
        let cancel = Arc::new(AtomicBool::new(false));

        {
            let mut records = self.state.records.lock().expect("lock records");
            if let Some(existing) = records.get(&name) {
                if existing.status.is_running() {
                    return Err(format!("subagent '{name}' is already running"));
                }
            }
            records.insert(
                name.clone(),
                SubagentRecord {
                    name: name.clone(),
                    forked,
                    status: SubagentStatus::Running,
                    last_output: None,
                    session_id: None,
                    parent_session_id: forked_from.clone(),
                    pending_messages: Vec::new(),
                    cancel: Arc::clone(&cancel),
                    started_at: Instant::now(),
                    finished_elapsed_ms: None,
                },
            );
        }

        if self.has_secondary_engine {
            let state = Arc::clone(&self.state);
            let name_bg = name.clone();
            thread::spawn(move || {
                let res = runner.run_task(&name_bg, &prompt, forked_from.as_deref(), cancel);
                state.finish(&name_bg, res);
            });
            Ok(format!(
                "Subagent '{name}' ({}) started asynchronously.",
                if forked { "fork" } else { "spawn" }
            ))
        } else {
            let res = runner.run_task(&name, &prompt, forked_from.as_deref(), cancel);
            let out = match &res {
                Ok((answer, _)) => Ok(answer.clone()),
                Err(err) => Err(err.clone()),
            };
            self.state.finish(&name, res);
            out
        }
    }

    fn action_send(&self, args: &Value) -> Result<String, String> {
        let name = args
            .get("name")
            .and_then(Value::as_str)
            .ok_or_else(|| "send requires 'name'".to_string())?;
        let message = args
            .get("message")
            .or_else(|| args.get("prompt"))
            .or_else(|| args.get("task"))
            .and_then(Value::as_str)
            .filter(|s| !s.trim().is_empty())
            .ok_or_else(|| "send requires non-empty 'message'".to_string())?
            .to_string();

        let (message_to_run, forked_from, cancel) = {
            let mut records = self.state.records.lock().expect("lock records");
            let rec = records
                .get_mut(name)
                .ok_or_else(|| format!("subagent '{name}' not found"))?;
            if rec.status.is_running() {
                rec.pending_messages.push(message);
                (None, None, Arc::clone(&rec.cancel))
            } else {
                let from = rec
                    .session_id
                    .clone()
                    .or_else(|| rec.parent_session_id.clone());
                let cancel = Arc::new(AtomicBool::new(false));
                rec.cancel = Arc::clone(&cancel);
                rec.status = SubagentStatus::Running;
                rec.started_at = Instant::now();
                rec.finished_elapsed_ms = None;
                (Some(message), from, cancel)
            }
        };

        let Some(message) = message_to_run else {
            return Ok(format!("Message queued for running subagent '{name}'."));
        };

        let Some(runner) = self.runner.clone() else {
            let mut records = self.state.records.lock().expect("lock records");
            if let Some(rec) = records.get_mut(name) {
                rec.pending_messages.push(message);
                rec.status = SubagentStatus::Idle;
                rec.finished_elapsed_ms = Some(rec.started_at.elapsed().as_millis() as u64);
            }
            return Ok(format!("Message queued for subagent '{name}' (no runner configured)."));
        };

        if self.has_secondary_engine {
            let state = Arc::clone(&self.state);
            let name_bg = name.to_string();
            thread::spawn(move || {
                let res = runner.run_task(&name_bg, &message, forked_from.as_deref(), cancel);
                state.finish(&name_bg, res);
            });
            Ok(format!("Message dispatched to subagent '{name}'."))
        } else {
            let res = runner.run_task(name, &message, forked_from.as_deref(), cancel);
            let out = match &res {
                Ok((answer, _)) => Ok(answer.clone()),
                Err(err) => Err(err.clone()),
            };
            self.state.finish(name, res);
            out
        }
    }

    fn action_wait(&self, args: &Value) -> Result<String, String> {
        let target = args.get("name").and_then(Value::as_str);
        let timeout_ms = args
            .get("timeout_ms")
            .and_then(Value::as_u64)
            .unwrap_or(DEFAULT_WAIT_TIMEOUT_MS);
        let deadline = Instant::now() + Duration::from_millis(timeout_ms);

        let mut records = self.state.records.lock().expect("lock records");
        if let Some(name) = target {
            if !records.contains_key(name) {
                return Err(format!("subagent '{name}' not found"));
            }
        }

        loop {
            let still_running = match target {
                Some(name) => records
                    .get(name)
                    .map(|r| r.status.is_running())
                    .unwrap_or(false),
                None => records.values().any(|r| r.status.is_running()),
            };
            if !still_running {
                break;
            }
            let now = Instant::now();
            if now >= deadline {
                return Ok(match target {
                    Some(name) => format!("Timed out waiting for subagent '{name}' after {timeout_ms}ms."),
                    None => format!("Timed out waiting for running subagents after {timeout_ms}ms."),
                });
            }
            let (guard, timeout_res) = self
                .state
                .changed
                .wait_timeout(records, deadline - now)
                .expect("wait_timeout records");
            records = guard;
            if timeout_res.timed_out() {
                let done = match target {
                    Some(name) => records
                        .get(name)
                        .map(|r| !r.status.is_running())
                        .unwrap_or(true),
                    None => records.values().all(|r| !r.status.is_running()),
                };
                if !done {
                    return Ok(match target {
                        Some(name) => format!("Timed out waiting for subagent '{name}' after {timeout_ms}ms."),
                        None => format!("Timed out waiting for running subagents after {timeout_ms}ms."),
                    });
                }
                break;
            }
        }

        match target {
            Some(name) => {
                let rec = records.get(name).expect("checked existence");
                match &rec.status {
                    SubagentStatus::Completed => {
                        Ok(rec.last_output.clone().unwrap_or_default())
                    }
                    SubagentStatus::Failed(err) => Err(format!("subagent '{name}' failed: {err}")),
                    other => Ok(format!("subagent '{name}' status: {}", other.label())),
                }
            }
            None => {
                if records.is_empty() {
                    return Ok("No subagents.".to_string());
                }
                let lines: Vec<String> = records
                    .values()
                    .map(|r| format!("- {} [{}]", r.name, r.status.label()))
                    .collect();
                Ok(lines.join("\n"))
            }
        }
    }

    fn action_list(&self) -> String {
        let records = self.state.records.lock().expect("lock records");
        if records.is_empty() {
            return "No subagents.".to_string();
        }
        let mut lines = vec!["name | mode | status | session".to_string()];
        for rec in records.values() {
            let mode = if rec.forked { "fork" } else { "spawn" };
            let sid = rec.session_id.as_deref().unwrap_or("-");
            lines.push(format!("{} | {} | {} | {}", rec.name, mode, rec.status.label(), sid));
        }
        lines.join("\n")
    }

    /// Request cooperative cancellation for a named subagent.
    pub fn cancel(&self, name: &str) -> bool {
        let records = self.state.records.lock().expect("lock records");
        if let Some(rec) = records.get(name) {
            rec.cancel.store(true, Ordering::SeqCst);
            true
        } else {
            false
        }
    }

    /// Snapshot summaries of all subagents ordered alphabetically by name.
    pub fn summaries(&self) -> Vec<SubagentSummary> {
        let records = self.state.records.lock().expect("lock records");
        records.values().map(SubagentRecord::summary).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicUsize;

    struct MockRunner {
        delay_ms: u64,
        active: AtomicUsize,
        max_active: AtomicUsize,
    }

    impl MockRunner {
        fn new(delay_ms: u64) -> Self {
            Self {
                delay_ms,
                active: AtomicUsize::new(0),
                max_active: AtomicUsize::new(0),
            }
        }
    }

    impl SubagentRunner for MockRunner {
        fn run_task(
            &self,
            name: &str,
            prompt: &str,
            forked_from: Option<&str>,
            cancel: Arc<AtomicBool>,
        ) -> Result<(String, Option<String>), String> {
            let cur = self.active.fetch_add(1, Ordering::SeqCst) + 1;
            self.max_active.fetch_max(cur, Ordering::SeqCst);
            if self.delay_ms > 0 {
                thread::sleep(Duration::from_millis(self.delay_ms));
            }
            self.active.fetch_sub(1, Ordering::SeqCst);
            if cancel.load(Ordering::SeqCst) {
                return Err("cancelled".to_string());
            }
            let origin = forked_from.unwrap_or("fresh");
            Ok((
                format!("{name}({origin}): {prompt}"),
                Some(format!("sess-{name}")),
            ))
        }
    }

    #[test]
    fn local_single_slot_runs_serialized() {
        let runner = Arc::new(MockRunner::new(20));
        let mut mgr = SubagentManager::new(false);
        mgr.set_runner(runner.clone());

        let out = mgr
            .handle_tool(
                &json!({"action": "spawn", "name": "worker", "prompt": "audit"}),
                "parent-1",
            )
            .unwrap();
        assert_eq!(out, "worker(fresh): audit");
        assert_eq!(runner.max_active.load(Ordering::SeqCst), 1);

        let summaries = mgr.summaries();
        assert_eq!(summaries.len(), 1);
        assert_eq!(summaries[0].status, SubagentStatus::Completed);
        assert!(!summaries[0].forked);
        assert_eq!(summaries[0].session_id.as_deref(), Some("sess-worker"));

        let fork_out = mgr
            .handle_tool(
                &json!({"action": "fork", "name": "branch", "prompt": "explore"}),
                "parent-1",
            )
            .unwrap();
        assert_eq!(fork_out, "branch(parent-1): explore");

        let followup = mgr
            .handle_tool(
                &json!({"action": "send", "name": "worker", "message": "next step"}),
                "parent-1",
            )
            .unwrap();
        assert_eq!(followup, "worker(sess-worker): next step");
    }

    #[test]
    fn secondary_engine_runs_parallel_and_supports_wait_and_list() {
        let runner = Arc::new(MockRunner::new(40));
        let mut mgr = SubagentManager::new(true);
        mgr.set_runner(runner);

        let s1 = mgr
            .handle_tool(
                &json!({"action": "spawn", "name": "a", "prompt": "one"}),
                "p-root",
            )
            .unwrap();
        assert!(s1.contains("asynchronously"));

        let s2 = mgr
            .handle_tool(
                &json!({"action": "fork", "name": "b", "prompt": "two"}),
                "p-root",
            )
            .unwrap();
        assert!(s2.contains("asynchronously"));

        // Queue a message while 'a' is still running.
        let queued = mgr
            .handle_tool(
                &json!({"action": "send", "name": "a", "message": "extra"}),
                "p-root",
            )
            .unwrap();
        assert!(queued.contains("queued"));

        let wait_a = mgr
            .handle_tool(&json!({"action": "wait", "name": "a", "timeout_ms": 5000}), "p-root")
            .unwrap();
        assert_eq!(wait_a, "a(fresh): one");

        let wait_b = mgr
            .handle_tool(&json!({"action": "wait", "name": "b", "timeout_ms": 5000}), "p-root")
            .unwrap();
        assert_eq!(wait_b, "b(p-root): two");

        let table = mgr.handle_tool(&json!({"action": "list"}), "p-root").unwrap();
        assert!(table.contains("a | spawn | completed | sess-a"));
        assert!(table.contains("b | fork | completed | sess-b"));

        let summaries = mgr.summaries();
        assert_eq!(summaries.len(), 2);
        for s in &summaries {
            assert_eq!(s.status_str(), "completed");
            assert_eq!(s.error(), None);
            let j = s.to_json_value();
            assert_eq!(j["status"], "completed");
            assert_eq!(j["elapsed_ms"], s.elapsed_ms);
        }
    }

    #[test]
    fn summary_reports_elapsed_ms_and_json_error_status() {
        let runner = Arc::new(MockRunner::new(20));
        let mut mgr = SubagentManager::new(false);
        mgr.set_runner(runner);
        mgr.handle_tool(
            &json!({"action": "spawn", "name": "worker", "prompt": "audit"}),
            "parent-1",
        )
        .unwrap();
        let s = &mgr.summaries()[0];
        assert_eq!(s.status_str(), "completed");
        assert!(s.elapsed_ms >= 15, "elapsed_ms={}", s.elapsed_ms);
        let j = s.to_json_value();
        assert_eq!(j["name"], "worker");
        assert_eq!(j["forked"], false);
        assert_eq!(j["status"], "completed");
        assert!(j["error"].is_null());
        assert_eq!(j["session_id"], "sess-worker");

        let failed = SubagentSummary {
            name: "broken".into(),
            forked: true,
            status: SubagentStatus::Failed("boom".into()),
            last_output: Some("boom".into()),
            session_id: None,
            elapsed_ms: 7,
        };
        assert_eq!(failed.status_str(), "failed");
        let fj = failed.to_json_value();
        assert_eq!(fj["status"], "failed");
        assert_eq!(fj["error"], "boom");
        assert_eq!(fj["elapsed_ms"], 7);
        let native = serde_json::to_string(&failed).unwrap();
        let decoded: SubagentSummary = serde_json::from_str(&native).unwrap();
        assert_eq!(decoded, failed);
        let old_native = r#"{"name":"old","forked":false,"status":"completed","last_output":null,"session_id":null}"#;
        let old: SubagentSummary = serde_json::from_str(old_native).unwrap();
        assert_eq!(old.elapsed_ms, 0);
    }
}

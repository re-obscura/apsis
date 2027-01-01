//! Shell execution (`bash`) and background job management (`job`) with
//! secret-scrubbed environments, process-group isolation, and timeout-to-background promotion.

use crate::tools::fs::resolve_path;
use crate::tools::{ToolContext, ToolOutput};
use serde_json::Value;
use std::ffi::OsString;
use std::io::{BufReader, Read};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread;
use std::time::{Duration, Instant};

const MAX_JOB_OUTPUT_BYTES: usize = 4 * 1024 * 1024;
const MAX_JOB_HISTORY: usize = 64;
const MAX_WAIT_MS: u64 = 60_000;
const KILL_GRACE: Duration = Duration::from_millis(300);

/// Lifecycle status of a shell job.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum JobStatus {
    Running,
    Exited(i32),
    Killed,
}

impl JobStatus {
    pub fn as_str(self) -> String {
        match self {
            JobStatus::Running => "running".to_string(),
            JobStatus::Exited(code) => format!("exited({code})"),
            JobStatus::Killed => "killed".to_string(),
        }
    }
}

struct JobEntry {
    job_id: String,
    command: String,
    description: String,
    pid: u32,
    pgid: i32,
    output: Arc<Mutex<String>>,
    read_offset: usize,
    status: Arc<Mutex<JobStatus>>,
    started_at: Instant,
    exit_notify: Arc<(Mutex<bool>, Condvar)>,
}

/// Manages background and promoted foreground shell jobs.
pub struct JobManager {
    jobs: Mutex<Vec<JobEntry>>,
    next_id: AtomicU64,
}

impl Default for JobManager {
    fn default() -> Self {
        Self::new()
    }
}

impl Drop for JobManager {
    fn drop(&mut self) {
        self.shutdown();
    }
}

impl JobManager {
    pub fn new() -> Self {
        Self {
            jobs: Mutex::new(Vec::new()),
            next_id: AtomicU64::new(1),
        }
    }

    fn spawn(
        &self,
        command: &str,
        description: &str,
        workdir: &Path,
    ) -> Result<(String, u32, Arc<(Mutex<bool>, Condvar)>), String> {
        let mut cmd = Command::new("/bin/bash");
        cmd.arg("-lc").arg(command);
        cmd.current_dir(workdir);
        cmd.stdin(Stdio::null());
        cmd.stdout(Stdio::piped());
        cmd.stderr(Stdio::piped());

        // Secret-scrubbed environment.
        cmd.env_clear();
        for (k, v) in build_scrubbed_env() {
            cmd.env(k, v);
        }

        // Isolate child in its own process group/session so signals hit the whole tree.
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }

        let mut child = cmd
            .spawn()
            .map_err(|e| format!("failed to spawn /bin/bash: {e}"))?;

        let pid = child.id();
        let pgid = pid as i32;
        let output = Arc::new(Mutex::new(String::new()));
        let status = Arc::new(Mutex::new(JobStatus::Running));
        let exit_notify = Arc::new((Mutex::new(false), Condvar::new()));

        let stdout_handle = child.stdout.take().map(|out| {
            let buf = Arc::clone(&output);
            thread::spawn(move || drain_stream(out, buf))
        });
        let stderr_handle = child.stderr.take().map(|err| {
            let buf = Arc::clone(&output);
            thread::spawn(move || drain_stream(err, buf))
        });

        let wait_status = Arc::clone(&status);
        let wait_notify = Arc::clone(&exit_notify);
        thread::spawn(move || {
            let code = match child.wait() {
                Ok(st) => st.code().unwrap_or(-1),
                Err(_) => -1,
            };
            // Join readers before signaling exit so callers never miss tail bytes.
            if let Some(h) = stdout_handle {
                let _ = h.join();
            }
            if let Some(h) = stderr_handle {
                let _ = h.join();
            }
            {
                let mut st = wait_status.lock().unwrap();
                if *st == JobStatus::Running {
                    *st = JobStatus::Exited(code);
                }
            }
            let (lock, cvar) = &*wait_notify;
            *lock.lock().unwrap() = true;
            cvar.notify_all();
        });

        let id_num = self.next_id.fetch_add(1, Ordering::Relaxed);
        let job_id = format!("job_{id_num}");

        let entry = JobEntry {
            job_id: job_id.clone(),
            command: command.to_string(),
            description: description.to_string(),
            pid,
            pgid,
            output,
            read_offset: 0,
            status,
            started_at: Instant::now(),
            exit_notify: Arc::clone(&exit_notify),
        };

        let mut jobs = self.jobs.lock().unwrap();
        jobs.push(entry);
        prune_completed(&mut jobs);
        Ok((job_id, pid, exit_notify))
    }

    fn read_delta(&self, job_id: &str) -> Option<(String, JobStatus)> {
        let mut jobs = self.jobs.lock().unwrap();
        let entry = jobs.iter_mut().find(|j| j.job_id == job_id)?;
        let status = *entry.status.lock().unwrap();
        let buf = entry.output.lock().unwrap();
        let offset = entry.read_offset.min(buf.len());
        let delta = buf[offset..].to_string();
        entry.read_offset = buf.len();
        Some((delta, status))
    }

    fn get_notify(&self, job_id: &str) -> Option<Arc<(Mutex<bool>, Condvar)>> {
        let jobs = self.jobs.lock().unwrap();
        jobs.iter()
            .find(|j| j.job_id == job_id)
            .map(|j| Arc::clone(&j.exit_notify))
    }

    fn get_pgid_if_running(&self, job_id: &str) -> Option<Result<i32, JobStatus>> {
        let jobs = self.jobs.lock().unwrap();
        let entry = jobs.iter().find(|j| j.job_id == job_id)?;
        let status = *entry.status.lock().unwrap();
        if status == JobStatus::Running {
            Some(Ok(entry.pgid))
        } else {
            Some(Err(status))
        }
    }

    fn mark_killed(&self, job_id: &str) {
        let jobs = self.jobs.lock().unwrap();
        if let Some(entry) = jobs.iter().find(|j| j.job_id == job_id) {
            *entry.status.lock().unwrap() = JobStatus::Killed;
        }
    }

    pub fn kill_job(&self, job_id: &str) -> Result<String, String> {
        match self.get_pgid_if_running(job_id) {
            None => Err(format!("unknown job '{job_id}'")),
            Some(Err(status)) => Ok(format!("Job {job_id} is already {}.", status.as_str())),
            Some(Ok(pgid)) => {
                kill_process_group(pgid, KILL_GRACE);
                self.mark_killed(job_id);
                Ok(format!("Killed job {job_id} (pgid {pgid})."))
            }
        }
    }

    pub fn list_summary(&self) -> String {
        let jobs = self.jobs.lock().unwrap();
        if jobs.is_empty() {
            return "No background jobs.".to_string();
        }
        let mut lines = vec!["job_id | status | pid | elapsed_s | description".to_string()];
        for j in jobs.iter() {
            let st = j.status.lock().unwrap().as_str();
            let elapsed = j.started_at.elapsed().as_secs_f32();
            lines.push(format!(
                "{} | {} | {} | {:.1}s | {}",
                j.job_id,
                st,
                j.pid,
                elapsed,
                if j.description.is_empty() {
                    &j.command
                } else {
                    &j.description
                }
            ));
        }
        lines.join("\n")
    }

    /// Terminates all still-running background job process groups.
    pub fn shutdown(&self) {
        let running: Vec<(String, i32)> = {
            let jobs = self.jobs.lock().unwrap();
            jobs.iter()
                .filter(|j| *j.status.lock().unwrap() == JobStatus::Running)
                .map(|j| (j.job_id.clone(), j.pgid))
                .collect()
        };
        if running.is_empty() {
            return;
        }
        for (_, pgid) in &running {
            send_signal_group(*pgid, libc::SIGTERM);
        }
        let deadline = Instant::now() + Duration::from_millis(200);
        while Instant::now() < deadline {
            if running.iter().all(|(_, pgid)| !pgid_alive(*pgid)) {
                break;
            }
            thread::sleep(Duration::from_millis(20));
        }
        for (id, pgid) in running {
            if pgid_alive(pgid) {
                send_signal_group(pgid, libc::SIGKILL);
            }
            self.mark_killed(&id);
        }
    }
}

/// Executes `bash(description?, command, timeout_ms?, workdir?, background?)`.
pub fn bash(args: &Value, ctx: &ToolContext, jobs: &Arc<JobManager>) -> ToolOutput {
    let Some(command) = args["command"].as_str() else {
        return ToolOutput::err("missing required string parameter 'command'");
    };
    if command.trim().is_empty() {
        return ToolOutput::err("parameter 'command' must not be empty");
    }

    let description = args["description"]
        .as_str()
        .map(ToOwned::to_owned)
        .unwrap_or_else(|| {
            let single = command.lines().next().unwrap_or(command);
            single.chars().take(60).collect()
        });
    let timeout_ms = args["timeout_ms"].as_u64().unwrap_or(ctx.bash_timeout_ms);
    let background = args["background"].as_bool().unwrap_or(false);
    let workdir = match args["workdir"].as_str() {
        Some(p) if !p.is_empty() => resolve_path(&ctx.workspace, p),
        _ => ctx.workspace.clone(),
    };
    if !workdir.is_dir() {
        return ToolOutput::err(format!("working directory does not exist: {}", workdir.display()));
    }

    let (job_id, pid, exit_notify) = match jobs.spawn(command, &description, &workdir) {
        Ok(res) => res,
        Err(e) => return ToolOutput::err(e),
    };

    if background {
        let mut out = ToolOutput::ok(format!(
            "Started background job {job_id} (pid {pid}). Use job(action=\"output\", job_id=\"{job_id}\") to read output or job(action=\"kill\", job_id=\"{job_id}\") to stop."
        ));
        out.meta.job_id = Some(job_id);
        return out;
    }

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let (lock, cvar) = &*exit_notify;
    let poll = Duration::from_millis(40);

    loop {
        if ctx.cancel.load(Ordering::Relaxed) {
            let _ = jobs.kill_job(&job_id);
            thread::sleep(Duration::from_millis(30));
            let (partial, _) = jobs
                .read_delta(&job_id)
                .unwrap_or_else(|| (String::new(), JobStatus::Killed));
            let mut msg = if partial.is_empty() {
                format!("Command cancelled (job {job_id} killed).")
            } else {
                format!("{partial}\n\n[Command cancelled; job {job_id} killed.]")
            };
            if !msg.ends_with('\n') {
                msg.push('\n');
            }
            let mut out = ToolOutput::err(msg);
            out.meta.job_id = Some(job_id);
            return out;
        }

        let now = Instant::now();
        if now >= deadline {
            // Timeout-to-background promotion: keep the process alive!
            let (partial, status) = jobs
                .read_delta(&job_id)
                .unwrap_or_else(|| (String::new(), JobStatus::Running));
            if let JobStatus::Exited(code) = status {
                let mut out = format_completed_output(partial, code);
                out.meta.job_id = Some(job_id);
                return out;
            }
            let mut msg = String::new();
            if !partial.is_empty() {
                msg.push_str(&partial);
                if !msg.ends_with('\n') {
                    msg.push('\n');
                }
                msg.push('\n');
            }
            msg.push_str(&format!(
                "[Timed out after {timeout_ms}ms — promoted to background as {job_id} (still running). Use job(action=\"output\", job_id=\"{job_id}\") to check progress or job(action=\"kill\", job_id=\"{job_id}\") to terminate.]"
            ));
            let mut out = ToolOutput::ok(msg);
            out.meta.job_id = Some(job_id);
            return out;
        }

        let wait_for = (deadline - now).min(poll);
        let done = lock.lock().unwrap();
        if *done {
            break;
        }
        let (done_after, _) = cvar.wait_timeout(done, wait_for).unwrap();
        if *done_after {
            break;
        }
    }

    let (output, status) = jobs
        .read_delta(&job_id)
        .unwrap_or_else(|| (String::new(), JobStatus::Exited(-1)));
    let code = match status {
        JobStatus::Exited(c) => c,
        JobStatus::Killed => -9,
        JobStatus::Running => 0,
    };
    let mut out = format_completed_output(output, code);
    out.meta.job_id = Some(job_id);
    out
}

/// Manages background jobs: `job(action: "list"|"output"|"status"|"kill"|"start", job_id?|id?, wait_ms?, command?)`.
pub fn job(args: &Value, ctx: &ToolContext, jobs: &Arc<JobManager>) -> ToolOutput {
    let Some(action) = args["action"].as_str() else {
        return ToolOutput::err("missing required string parameter 'action'");
    };

    match action {
        "list" => ToolOutput::ok(jobs.list_summary()),
        "start" => {
            let Some(command) = args["command"].as_str() else {
                return ToolOutput::err("action 'start' requires string parameter 'command'");
            };
            let description = args["description"]
                .as_str()
                .map(ToOwned::to_owned)
                .unwrap_or_else(|| command.lines().next().unwrap_or(command).chars().take(60).collect());
            match jobs.spawn(command, &description, &ctx.workspace) {
                Ok((job_id, pid, _)) => {
                    let mut out = ToolOutput::ok(format!("Started background job {job_id} (pid {pid})."));
                    out.meta.job_id = Some(job_id);
                    out
                }
                Err(e) => ToolOutput::err(e),
            }
        }
        "output" | "status" => {
            let Some(job_id) = args["job_id"].as_str().or_else(|| args["id"].as_str()) else {
                return ToolOutput::err("action 'output' requires 'job_id' (or 'id')");
            };
            let wait_ms = args["wait_ms"].as_u64().unwrap_or(0).min(MAX_WAIT_MS);
            if wait_ms > 0 {
                if let Some(notify) = jobs.get_notify(job_id) {
                    let (lock, cvar) = &*notify;
                    let deadline = Instant::now() + Duration::from_millis(wait_ms);
                    loop {
                        let done = lock.lock().unwrap();
                        if *done {
                            break;
                        }
                        let now = Instant::now();
                        if now >= deadline {
                            break;
                        }
                        let (done_after, _) = cvar.wait_timeout(done, deadline - now).unwrap();
                        if *done_after {
                            break;
                        }
                    }
                }
            }
            let Some((delta, status)) = jobs.read_delta(job_id) else {
                return ToolOutput::err(format!("unknown job '{job_id}'"));
            };
            let text = if delta.is_empty() {
                format!("[job {job_id}: {} — no new output]", status.as_str())
            } else {
                let mut s = delta;
                if !s.ends_with('\n') {
                    s.push('\n');
                }
                s.push_str(&format!("[job {job_id}: {}]", status.as_str()));
                s
            };
            let mut out = ToolOutput::ok(text);
            out.meta.job_id = Some(job_id.to_string());
            if let JobStatus::Exited(code) = status {
                out.meta.exit_code = Some(code);
            }
            out
        }
        "kill" => {
            let Some(job_id) = args["job_id"].as_str().or_else(|| args["id"].as_str()) else {
                return ToolOutput::err("action 'kill' requires 'job_id' (or 'id')");
            };
            match jobs.kill_job(job_id) {
                Ok(msg) => {
                    let mut out = ToolOutput::ok(msg);
                    out.meta.job_id = Some(job_id.to_string());
                    out
                }
                Err(e) => ToolOutput::err(e),
            }
        }
        other => ToolOutput::err(format!(
            "invalid job action '{other}' (expected list|output|status|kill|start)"
        )),
    }
}

fn format_completed_output(output: String, code: i32) -> ToolOutput {
    let content = if output.is_empty() {
        format!("(no output, exit code {code})")
    } else if code != 0 {
        let mut s = output;
        if !s.ends_with('\n') {
            s.push('\n');
        }
        s.push_str(&format!("[exit code {code}]"));
        s
    } else {
        output
    };
    let mut out = ToolOutput {
        content,
        is_error: code != 0,
        ..Default::default()
    };
    out.meta.exit_code = Some(code);
    out
}

/// Returns `true` if the environment variable name looks like a secret.
pub(crate) fn is_env_secret(key: &str) -> bool {
    let upper = key.to_ascii_uppercase();
    upper.contains("KEY")
        || upper.contains("SECRET")
        || upper.contains("TOKEN")
        || upper.contains("PASSWORD")
}

pub(crate) fn build_scrubbed_env() -> Vec<(OsString, OsString)> {
    let mut env = Vec::new();
    for (k, v) in std::env::vars_os() {
        if let Some(ks) = k.to_str() {
            if is_env_secret(ks) {
                continue;
            }
        }
        env.push((k, v));
    }
    env.push((OsString::from("NO_COLOR"), OsString::from("1")));
    env.push((OsString::from("TERM"), OsString::from("dumb")));
    env.push((OsString::from("PAGER"), OsString::from("cat")));
    env.push((OsString::from("GIT_PAGER"), OsString::from("cat")));
    env
}

fn drain_stream<R: Read>(stream: R, out: Arc<Mutex<String>>) {
    let mut reader = BufReader::new(stream);
    let mut chunk = [0u8; 4096];
    loop {
        match reader.read(&mut chunk) {
            Ok(0) => break,
            Ok(n) => {
                let text = String::from_utf8_lossy(&chunk[..n]);
                let mut buf = out.lock().unwrap();
                if buf.len() < MAX_JOB_OUTPUT_BYTES {
                    let remaining = MAX_JOB_OUTPUT_BYTES - buf.len();
                    if text.len() <= remaining {
                        buf.push_str(&text);
                    } else {
                        let end = crate::spill::floor_char_boundary(&text, remaining);
                        buf.push_str(&text[..end]);
                    }
                }
            }
            Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
            Err(_) => break,
        }
    }
}

fn prune_completed(jobs: &mut Vec<JobEntry>) {
    while jobs.len() > MAX_JOB_HISTORY {
        if let Some(pos) = jobs
            .iter()
            .position(|j| *j.status.lock().unwrap() != JobStatus::Running)
        {
            jobs.remove(pos);
        } else {
            break;
        }
    }
}

fn send_signal_group(pgid: i32, sig: i32) {
    if pgid > 0 {
        unsafe {
            let _ = libc::kill(-pgid, sig);
        }
    }
}

fn pgid_alive(pgid: i32) -> bool {
    if pgid <= 0 {
        return false;
    }
    unsafe { libc::kill(-pgid, 0) == 0 }
}

fn kill_process_group(pgid: i32, grace: Duration) {
    send_signal_group(pgid, libc::SIGTERM);
    let deadline = Instant::now() + grace;
    while Instant::now() < deadline {
        if !pgid_alive(pgid) {
            return;
        }
        thread::sleep(Duration::from_millis(20));
    }
    if pgid_alive(pgid) {
        send_signal_group(pgid, libc::SIGKILL);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::sync::atomic::AtomicBool;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ctx(label: &str) -> ToolContext {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!("apsis-shell-{label}-{}-{nanos}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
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
    fn secret_env_scrubbing_filters_sensitive_vars() {
        assert!(is_env_secret("OPENAI_API_KEY"));
        assert!(is_env_secret("aws_secret_access_key"));
        assert!(is_env_secret("GITHUB_TOKEN"));
        assert!(is_env_secret("DB_PASSWORD"));
        assert!(!is_env_secret("PATH"));
        assert!(!is_env_secret("HOME"));
        assert!(!is_env_secret("CARGO_HOME"));
        assert!(!is_env_secret("RUSTUP_HOME"));

        // Ensure runtime env sets expected non-interactive defaults.
        let env = build_scrubbed_env();
        let has = |k: &str, v: &str| {
            env.iter()
                .any(|(ek, ev)| ek == k && ev == v)
        };
        assert!(has("NO_COLOR", "1"));
        assert!(has("TERM", "dumb"));
        assert!(has("PAGER", "cat"));
        assert!(has("GIT_PAGER", "cat"));
    }

    #[test]
    fn bash_timeout_promotes_to_background_and_job_reads_delta_then_kills() {
        let ctx = temp_ctx("promote");
        let jobs = Arc::new(JobManager::new());

        let res = bash(
            &json!({
                "description": "slow tick",
                "command": "echo first; sleep 3; echo second; sleep 30",
                "timeout_ms": 1500
            }),
            &ctx,
            &jobs,
        );
        assert!(!res.is_error, "promoted bash should not error: {}", res.content);
        let job_id = res.meta.job_id.clone().expect("must return job_id");
        assert!(res.content.contains("first"));
        assert!(res.content.contains("promoted to background"));

        // List shows the running job.
        let list = job(&json!({"action": "list"}), &ctx, &jobs);
        assert!(list.content.contains(&job_id));
        assert!(list.content.contains("running"));

        // Wait for "second" to be printed and verify incremental delta.
        let mut delta_content = String::new();
        for _ in 0..60 {
            thread::sleep(Duration::from_millis(100));
            let delta = job(&json!({"action": "output", "job_id": job_id}), &ctx, &jobs);
            delta_content.push_str(&delta.content);
            if delta_content.contains("second") {
                break;
            }
        }
        assert!(delta_content.contains("second"), "delta was: {delta_content}");
        assert!(!delta_content.contains("first"), "delta must not repeat 'first': {delta_content}");

        // Kill terminates it cleanly.
        let killed = job(&json!({"action": "kill", "job_id": job_id}), &ctx, &jobs);
        assert!(!killed.is_error);
        assert!(killed.content.contains("Killed"));

        let _ = std::fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn bash_cancel_kills_running_command() {
        let ctx = temp_ctx("cancel");
        let jobs = Arc::new(JobManager::new());
        let cancel = Arc::clone(&ctx.cancel);
        thread::spawn(move || {
            thread::sleep(Duration::from_millis(120));
            cancel.store(true, Ordering::Relaxed);
        });

        let res = bash(
            &json!({"command": "sleep 30", "timeout_ms": 10_000}),
            &ctx,
            &jobs,
        );
        assert!(res.is_error);
        assert!(res.content.contains("cancelled"));
        let _ = std::fs::remove_dir_all(&ctx.workspace);
    }
}

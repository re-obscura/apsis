//! Local DAG workflow engine (`.apsis/workflows/*.toml|*.json`).
//!
//! Workflows are deterministic dependency graphs of shell steps. Independent steps run in
//! parallel up to `max_parallel`; dependent steps render `{{steps.<id>.output}}` templates
//! from completed results. Each run is persisted as JSON under
//! `<workspace>/.apsis/workflows/runs/<run_id>.json` for history/inspection.

use crate::tools::{ToolContext, ToolOutput};
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Read;
use std::path::{Component, Path, PathBuf};
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

pub const DEFAULT_MAX_PARALLEL: usize = 4;
pub const MAX_PARALLEL_LIMIT: usize = 16;
pub const DEFAULT_STEP_TIMEOUT_MS: u64 = 300_000;
pub const MAX_STEP_TIMEOUT_MS: u64 = 3_600_000;
pub const MAX_STEP_OUTPUT_BYTES: usize = 64 * 1024;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Workflow {
    #[serde(default)]
    pub name: String,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_max_parallel")]
    pub max_parallel: usize,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    pub steps: Vec<WorkflowStep>,
}

fn default_max_parallel() -> usize {
    DEFAULT_MAX_PARALLEL
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct WorkflowStep {
    pub id: String,
    #[serde(alias = "command")]
    pub run: String,
    #[serde(default, alias = "needs")]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub env: BTreeMap<String, String>,
    #[serde(default)]
    pub cwd: Option<String>,
    #[serde(default)]
    pub timeout_ms: Option<u64>,
    #[serde(default)]
    pub continue_on_error: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum StepStatus {
    Success,
    Failed,
    Timeout,
    Skipped,
    Cancelled,
}

impl StepStatus {
    pub fn as_str(self) -> &'static str {
        match self {
            StepStatus::Success => "success",
            StepStatus::Failed => "failed",
            StepStatus::Timeout => "timeout",
            StepStatus::Skipped => "skipped",
            StepStatus::Cancelled => "cancelled",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StepResult {
    pub id: String,
    pub status: StepStatus,
    pub exit_code: Option<i32>,
    pub stdout: String,
    pub stderr: String,
    pub output_truncated: bool,
    pub duration_ms: u64,
    pub error: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowRun {
    pub id: String,
    pub workflow: String,
    pub ok: bool,
    pub started_at_ms: u64,
    pub finished_at_ms: u64,
    pub duration_ms: u64,
    pub args: BTreeMap<String, String>,
    pub steps: Vec<StepResult>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkflowSummary {
    pub name: String,
    pub description: String,
    pub max_parallel: usize,
    pub step_count: usize,
    pub steps: Vec<String>,
    pub file: String,
}

pub fn workflows_dir(workspace: &Path) -> PathBuf {
    workspace.join(".apsis").join("workflows")
}

pub fn runs_dir(workspace: &Path) -> PathBuf {
    workflows_dir(workspace).join("runs")
}

fn parse_workflow_text(text: &str, is_json: bool) -> Result<Workflow> {
    if is_json {
        serde_json::from_str::<Workflow>(text).context("parse workflow JSON")
    } else {
        toml::from_str::<Workflow>(text).context("parse workflow TOML")
    }
}

pub fn validate_workflow(workflow: &Workflow) -> Result<()> {
    if workflow.steps.is_empty() {
        bail!("workflow '{}' has no steps", workflow.name);
    }
    if workflow.max_parallel == 0 || workflow.max_parallel > MAX_PARALLEL_LIMIT {
        bail!(
            "workflow '{}': max_parallel must be 1..={}",
            workflow.name,
            MAX_PARALLEL_LIMIT
        );
    }
    if let Some(t) = workflow.timeout_ms {
        if t == 0 || t > MAX_STEP_TIMEOUT_MS {
            bail!("workflow '{}': timeout_ms must be 1..={}", workflow.name, MAX_STEP_TIMEOUT_MS);
        }
    }
    let mut ids: HashSet<&str> = HashSet::new();
    for step in &workflow.steps {
        if step.id.trim().is_empty() {
            bail!("workflow '{}': step id must not be empty", workflow.name);
        }
        if !step
            .id
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-')
        {
            bail!(
                "workflow '{}': step id '{}' may contain only letters, digits, '_' and '-'",
                workflow.name,
                step.id
            );
        }
        if !ids.insert(step.id.as_str()) {
            bail!("workflow '{}': duplicate step id '{}'", workflow.name, step.id);
        }
        if step.run.trim().is_empty() {
            bail!("workflow '{}': step '{}' has empty run command", workflow.name, step.id);
        }
        let t = step.timeout_ms.unwrap_or(DEFAULT_STEP_TIMEOUT_MS);
        if t == 0 || t > MAX_STEP_TIMEOUT_MS {
            bail!(
                "workflow '{}': step '{}' timeout_ms must be 1..={}",
                workflow.name,
                step.id,
                MAX_STEP_TIMEOUT_MS
            );
        }
        if let Some(cwd) = &step.cwd {
            validate_relative_inside(cwd)
                .with_context(|| format!("workflow '{}': step '{}' cwd", workflow.name, step.id))?;
        }
    }
    for step in &workflow.steps {
        let mut seen: HashSet<&str> = HashSet::new();
        for dep in &step.depends_on {
            if dep == &step.id {
                bail!("workflow '{}': step '{}' depends on itself", workflow.name, step.id);
            }
            if !ids.contains(dep.as_str()) {
                bail!(
                    "workflow '{}': step '{}' depends on unknown step '{}'",
                    workflow.name,
                    step.id,
                    dep
                );
            }
            if !seen.insert(dep.as_str()) {
                bail!(
                    "workflow '{}': step '{}' lists dependency '{}' twice",
                    workflow.name,
                    step.id,
                    dep
                );
            }
        }
    }
    // Kahn's algorithm for cycle detection.
    let mut indegree: HashMap<&str, usize> = workflow
        .steps
        .iter()
        .map(|s| (s.id.as_str(), s.depends_on.len()))
        .collect();
    let mut ready: Vec<&str> = workflow
        .steps
        .iter()
        .filter(|s| s.depends_on.is_empty())
        .map(|s| s.id.as_str())
        .collect();
    let mut visited = 0usize;
    let mut children: HashMap<&str, Vec<&str>> = HashMap::new();
    for step in &workflow.steps {
        for dep in &step.depends_on {
            children.entry(dep.as_str()).or_default().push(step.id.as_str());
        }
    }
    while let Some(id) = ready.pop() {
        visited += 1;
        if let Some(kids) = children.get(id) {
            for kid in kids {
                let e = indegree.get_mut(kid).expect("indegree");
                *e = e.saturating_sub(1);
                if *e == 0 {
                    ready.push(kid);
                }
            }
        }
    }
    if visited != workflow.steps.len() {
        bail!("workflow '{}': dependency cycle detected", workflow.name);
    }
    Ok(())
}

fn validate_relative_inside(raw: &str) -> Result<()> {
    let p = Path::new(raw);
    if p.is_absolute() || raw.starts_with('~') {
        bail!("cwd must be relative to the workspace: {raw}");
    }
    let mut depth = 0i32;
    for comp in p.components() {
        match comp {
            Component::CurDir => {}
            Component::Normal(_) => depth += 1,
            Component::ParentDir => {
                depth -= 1;
                if depth < 0 {
                    bail!("cwd escapes workspace: {raw}");
                }
            }
            _ => bail!("invalid cwd: {raw}"),
        }
    }
    Ok(())
}

/// Discovers all valid workflows plus per-file parse/validation errors.
pub fn discover_workflows(workspace: &Path) -> (Vec<(Workflow, PathBuf)>, Vec<String>) {
    let dir = workflows_dir(workspace);
    let mut workflows = Vec::new();
    let mut errors = Vec::new();
    let Ok(entries) = fs::read_dir(&dir) else {
        return (workflows, errors);
    };
    let mut paths: Vec<PathBuf> = entries
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file())
        .collect();
    paths.sort();
    for path in paths {
        let ext = path
            .extension()
            .and_then(|e| e.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if ext != "toml" && ext != "json" {
            continue;
        }
        let label = path.file_name().and_then(|n| n.to_str()).unwrap_or("?").to_string();
        let text = match fs::read_to_string(&path) {
            Ok(t) => t,
            Err(e) => {
                errors.push(format!("{label}: read failed: {e}"));
                continue;
            }
        };
        match parse_workflow_text(&text, ext == "json") {
            Ok(mut wf) => {
                if wf.name.trim().is_empty() {
                    wf.name = path
                        .file_stem()
                        .and_then(|s| s.to_str())
                        .unwrap_or("workflow")
                        .to_string();
                }
                if let Err(e) = validate_workflow(&wf) {
                    errors.push(format!("{label}: {e}"));
                    continue;
                }
                workflows.push((wf, path));
            }
            Err(e) => errors.push(format!("{label}: {e}")),
        }
    }
    (workflows, errors)
}

pub fn summary_of(wf: &Workflow, path: &Path) -> WorkflowSummary {
    WorkflowSummary {
        name: wf.name.clone(),
        description: wf.description.clone(),
        max_parallel: wf.max_parallel,
        step_count: wf.steps.len(),
        steps: wf.steps.iter().map(|s| s.id.clone()).collect(),
        file: path.display().to_string(),
    }
}

fn safe_workflow_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 64
        && name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || c == '_' || c == '-' || c == '.')
        && !name.starts_with('.')
}

pub fn load_workflow(workspace: &Path, name: &str) -> Result<Workflow> {
    if !safe_workflow_name(name) {
        bail!("invalid workflow name '{name}'");
    }
    let (all, _errs) = discover_workflows(workspace);
    for (wf, _path) in all {
        if wf.name == name {
            return Ok(wf);
        }
    }
    // Give a precise error for a matching but invalid file.
    let dir = workflows_dir(workspace);
    for ext in ["toml", "json"] {
        let path = dir.join(format!("{name}.{ext}"));
        if path.is_file() {
            let text = fs::read_to_string(&path)?;
            let wf = parse_workflow_text(&text, ext == "json")?;
            validate_workflow(&wf)?;
        }
    }
    bail!("workflow '{name}' not found in {}", dir.display())
}

fn render_template(
    template: &str,
    args: &BTreeMap<String, String>,
    results: &BTreeMap<String, StepResult>,
) -> Result<String> {
    let mut out = String::with_capacity(template.len());
    let bytes = template.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i..].starts_with(b"{{") {
            let Some(rel_end) = template[i + 2..].find("}}") else {
                bail!("unterminated template expression in '{template}'");
            };
            let expr = template[i + 2..i + 2 + rel_end].trim();
            i = i + 2 + rel_end + 2;
            let val = if let Some(key) = expr.strip_prefix("args.") {
                args.get(key)
                    .cloned()
                    .ok_or_else(|| anyhow::anyhow!("missing workflow arg '{key}'"))?
            } else if let Some(rest) = expr.strip_prefix("steps.") {
                let (id, field) = rest
                    .split_once('.')
                    .ok_or_else(|| anyhow::anyhow!("invalid template expression '{{{{{expr}}}}}' (use steps.<id>.output)"))?;
                let res = results
                    .get(id)
                    .ok_or_else(|| anyhow::anyhow!("step '{id}' has not completed for template '{{{{{expr}}}}}'"))?;
                match field {
                    "output" | "stdout" => res.stdout.clone(),
                    "stderr" => res.stderr.clone(),
                    "status" => res.status.as_str().to_string(),
                    "exit_code" => res
                        .exit_code
                        .map(|c| c.to_string())
                        .unwrap_or_else(|| "null".to_string()),
                    other => bail!("unknown step template field '{other}'"),
                }
            } else {
                bail!("unknown template expression '{{{{{expr}}}}}'");
            };
            out.push_str(&val);
        } else {
            let ch = template[i..].chars().next().unwrap();
            out.push(ch);
            i += ch.len_utf8();
        }
    }
    Ok(out)
}

pub fn render_workflow_template(
    template: &str,
    args: &BTreeMap<String, String>,
    results: &BTreeMap<String, StepResult>,
) -> Result<String> {
    render_template(template, args, results)
}

struct Captured {
    text: String,
    truncated: bool,
}

fn spawn_bounded_reader<R: Read + Send + 'static>(mut stream: R) -> thread::JoinHandle<Captured> {
    thread::spawn(move || {
        let mut buf = Vec::new();
        let mut chunk = [0u8; 8192];
        let mut truncated = false;
        loop {
            match stream.read(&mut chunk) {
                Ok(0) => break,
                Ok(n) => {
                    if buf.len() < MAX_STEP_OUTPUT_BYTES {
                        let room = MAX_STEP_OUTPUT_BYTES - buf.len();
                        if n <= room {
                            buf.extend_from_slice(&chunk[..n]);
                        } else {
                            buf.extend_from_slice(&chunk[..room]);
                            truncated = true;
                        }
                    } else {
                        truncated = true;
                    }
                }
                Err(_) => break,
            }
        }
        let mut text = String::from_utf8_lossy(&buf).into_owned();
        if truncated {
            text.push_str("\n... [step output truncated]");
        }
        Captured { text, truncated }
    })
}

fn now_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

pub fn execute_shell_step(
    id: &str,
    command: &str,
    cwd: &Path,
    env: &BTreeMap<String, String>,
    timeout_ms: u64,
    cancel: &AtomicBool,
) -> StepResult {
    let started = Instant::now();
    if cancel.load(Ordering::Relaxed) {
        return StepResult {
            id: id.to_string(),
            status: StepStatus::Cancelled,
            exit_code: None,
            stdout: String::new(),
            stderr: String::new(),
            output_truncated: false,
            duration_ms: 0,
            error: Some("cancelled".to_string()),
        };
    }
    let mut cmd = Command::new("sh");
    cmd.arg("-c")
        .arg(command)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd.env_clear();
    for (k, v) in crate::tools::shell::build_scrubbed_env() {
        cmd.env(k, v);
    }
    for (k, v) in env {
        cmd.env(k, v);
    }
    cmd.env("APSIS_WORKFLOW_STEP", id);
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        cmd.process_group(0);
    }
    let mut child = match cmd.spawn() {
        Ok(c) => c,
        Err(e) => {
            return StepResult {
                id: id.to_string(),
                status: StepStatus::Failed,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                output_truncated: false,
                duration_ms: started.elapsed().as_millis() as u64,
                error: Some(format!("failed to spawn shell: {e}")),
            };
        }
    };
    let pid = child.id() as i32;
    let stdout_handle = child.stdout.take().map(spawn_bounded_reader);
    let stderr_handle = child.stderr.take().map(spawn_bounded_reader);
    let deadline = Instant::now() + Duration::from_millis(timeout_ms.max(1));
    let mut status = StepStatus::Failed;
    let _ = status;
    let mut exit_code: Option<i32> = None;
    let mut error: Option<String> = None;
    loop {
        match child.try_wait() {
            Ok(Some(st)) => {
                exit_code = st.code();
                if st.success() {
                    status = StepStatus::Success;
                } else {
                    status = StepStatus::Failed;
                }
                break;
            }
            Ok(None) => {}
            Err(e) => {
                status = StepStatus::Failed;
                error = Some(format!("wait failed: {e}"));
                let _ = child.kill();
                let _ = child.wait();
                break;
            }
        }
        if cancel.load(Ordering::Relaxed) {
            status = StepStatus::Cancelled;
            error = Some("cancelled".to_string());
            #[cfg(unix)]
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
            break;
        }
        if Instant::now() >= deadline {
            status = StepStatus::Timeout;
            error = Some(format!("step timed out after {timeout_ms} ms"));
            #[cfg(unix)]
            unsafe {
                libc::kill(-pid, libc::SIGKILL);
            }
            let _ = child.kill();
            let _ = child.wait();
            break;
        }
        thread::sleep(Duration::from_millis(10));
    }
    let out = stdout_handle
        .and_then(|h| h.join().ok())
        .unwrap_or(Captured {
            text: String::new(),
            truncated: false,
        });
    let err = stderr_handle
        .and_then(|h| h.join().ok())
        .unwrap_or(Captured {
            text: String::new(),
            truncated: false,
        });
    StepResult {
        id: id.to_string(),
        status,
        exit_code,
        stdout: out.text,
        stderr: err.text,
        output_truncated: out.truncated || err.truncated,
        duration_ms: started.elapsed().as_millis() as u64,
        error,
    }
}

fn result_success(res: &StepResult) -> bool {
    res.status == StepStatus::Success
}

/// Executes a validated workflow DAG, writes the run record, and returns it.
pub fn run_workflow(
    workflow: &Workflow,
    workspace: &Path,
    args: &BTreeMap<String, String>,
    cancel: Arc<AtomicBool>,
    max_parallel_override: Option<usize>,
) -> Result<WorkflowRun> {
    validate_workflow(workflow)?;
    let ws = fs::canonicalize(workspace).unwrap_or_else(|_| workspace.to_path_buf());
    let started_at_ms = now_ms();
    let started = Instant::now();
    let max_parallel = max_parallel_override
        .unwrap_or(workflow.max_parallel)
        .clamp(1, MAX_PARALLEL_LIMIT);
    let overall_deadline = workflow
        .timeout_ms
        .map(|ms| started + Duration::from_millis(ms.max(1)));

    let mut pending: Vec<usize> = (0..workflow.steps.len()).collect();
    let mut done: BTreeMap<String, StepResult> = BTreeMap::new();
    let mut running: usize = 0;
    let (tx, rx) = mpsc::channel::<(usize, StepResult)>();

    while !pending.is_empty() || running > 0 {
        if let Some(dl) = overall_deadline {
            if Instant::now() >= dl && !cancel.load(Ordering::Relaxed) {
                cancel.store(true, Ordering::Relaxed);
            }
        }
        if cancel.load(Ordering::Relaxed) {
            while let Some(idx) = pending.pop() {
                let id = workflow.steps[idx].id.clone();
                done.insert(
                    id.clone(),
                    StepResult {
                        id,
                        status: StepStatus::Cancelled,
                        exit_code: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        output_truncated: false,
                        duration_ms: 0,
                        error: Some("cancelled".to_string()),
                    },
                );
            }
        }

        // Schedule all ready steps up to max_parallel.
        let mut i = 0usize;
        while i < pending.len() && !cancel.load(Ordering::Relaxed) {
            let idx = pending[i];
            let step = &workflow.steps[idx];
            let mut deps_done = true;
            let mut skip_reason: Option<String> = None;
            for dep in &step.depends_on {
                let Some(dep_res) = done.get(dep) else {
                    deps_done = false;
                    break;
                };
                if result_success(dep_res) {
                    continue;
                }
                let tolerated = matches!(dep_res.status, StepStatus::Failed)
                    && workflow
                        .steps
                        .iter()
                        .find(|s| &s.id == dep)
                        .map(|s| s.continue_on_error)
                        .unwrap_or(false);
                if !tolerated {
                    skip_reason = Some(format!(
                        "dependency '{dep}' ended with {}",
                        dep_res.status.as_str()
                    ));
                    break;
                }
            }
            if let Some(reason) = skip_reason {
                pending.remove(i);
                let id = step.id.clone();
                done.insert(
                    id.clone(),
                    StepResult {
                        id,
                        status: StepStatus::Skipped,
                        exit_code: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        output_truncated: false,
                        duration_ms: 0,
                        error: Some(reason),
                    },
                );
                continue;
            }
            if !deps_done {
                i += 1;
                continue;
            }
            if running >= max_parallel {
                break;
            }
            // Render command and env templates with completed dependency results.
            let rendered = match render_template(&step.run, args, &done) {
                Ok(v) => v,
                Err(e) => {
                    pending.remove(i);
                    let id = step.id.clone();
                    done.insert(
                        id.clone(),
                        StepResult {
                            id,
                            status: StepStatus::Failed,
                            exit_code: None,
                            stdout: String::new(),
                            stderr: String::new(),
                            output_truncated: false,
                            duration_ms: 0,
                            error: Some(format!("template error: {e}")),
                        },
                    );
                    continue;
                }
            };
            let mut step_env = workflow.env.clone();
            let mut env_err: Option<String> = None;
            for (k, v) in &step.env {
                match render_template(v, args, &done) {
                    Ok(rv) => {
                        step_env.insert(k.clone(), rv);
                    }
                    Err(e) => {
                        env_err = Some(format!("env template error for '{k}': {e}"));
                        break;
                    }
                }
            }
            if let Some(err) = env_err {
                pending.remove(i);
                let id = step.id.clone();
                done.insert(
                    id.clone(),
                    StepResult {
                        id,
                        status: StepStatus::Failed,
                        exit_code: None,
                        stdout: String::new(),
                        stderr: String::new(),
                        output_truncated: false,
                        duration_ms: 0,
                        error: Some(err),
                    },
                );
                continue;
            }
            pending.remove(i);
            let id = step.id.clone();
            let cwd_rel = step.cwd.clone();
            let timeout_ms = step.timeout_ms.unwrap_or(DEFAULT_STEP_TIMEOUT_MS);
            let ws_clone = ws.clone();
            let cancel_clone = Arc::clone(&cancel);
            let tx_clone = tx.clone();
            running += 1;
            thread::spawn(move || {
                let cwd = match cwd_rel {
                    Some(rel) => ws_clone.join(rel),
                    None => ws_clone,
                };
                let res = execute_shell_step(
                    &id,
                    &rendered,
                    &cwd,
                    &step_env,
                    timeout_ms,
                    &cancel_clone,
                );
                let _ = tx_clone.send((idx, res));
            });
        }

        if running > 0 {
            match rx.recv_timeout(Duration::from_millis(25)) {
                Ok((step_idx, res)) => {
                    running = running.saturating_sub(1);
                    done.insert(workflow.steps[step_idx].id.clone(), res);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {}
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        } else if !pending.is_empty() && !cancel.load(Ordering::Relaxed) {
            // No running work and nothing scheduled: unresolved dependency (defensive).
            let idx = pending.remove(0);
            let id = workflow.steps[idx].id.clone();
            done.insert(
                id.clone(),
                StepResult {
                    id,
                    status: StepStatus::Skipped,
                    exit_code: None,
                    stdout: String::new(),
                    stderr: String::new(),
                    output_truncated: false,
                    duration_ms: 0,
                    error: Some("unresolved dependencies".to_string()),
                },
            );
        }
    }
    while running > 0 {
        match rx.recv_timeout(Duration::from_secs(2)) {
            Ok((step_idx, res)) => {
                running -= 1;
                done.insert(workflow.steps[step_idx].id.clone(), res);
            }
            Err(_) => break,
        }
    }

    let steps: Vec<StepResult> = workflow
        .steps
        .iter()
        .map(|s| {
            done.remove(&s.id).unwrap_or_else(|| StepResult {
                id: s.id.clone(),
                status: StepStatus::Skipped,
                exit_code: None,
                stdout: String::new(),
                stderr: String::new(),
                output_truncated: false,
                duration_ms: 0,
                error: Some("step was not executed".to_string()),
            })
        })
        .collect();
    let ok = steps
        .iter()
        .all(|s| matches!(s.status, StepStatus::Success | StepStatus::Skipped))
        && steps.iter().any(|s| s.status == StepStatus::Success);
    let finished_at_ms = now_ms();
    let run = WorkflowRun {
        id: format!(
            "wf-{}-{}",
            finished_at_ms,
            &uuid::Uuid::new_v4().simple().to_string()[..8]
        ),
        workflow: workflow.name.clone(),
        ok,
        started_at_ms,
        finished_at_ms,
        duration_ms: started.elapsed().as_millis() as u64,
        args: args.clone(),
        steps,
    };
    let _ = save_run(workspace, &run);
    Ok(run)
}

pub fn save_run(workspace: &Path, run: &WorkflowRun) -> Result<PathBuf> {
    let dir = runs_dir(workspace);
    fs::create_dir_all(&dir)?;
    let path = dir.join(format!("{}.json", run.id));
    let body = serde_json::to_string_pretty(run)?;
    fs::write(&path, format!("{body}\n"))?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(&path, fs::Permissions::from_mode(0o600));
    }
    Ok(path)
}

pub fn list_runs(workspace: &Path, limit: usize) -> Vec<WorkflowRun> {
    let dir = runs_dir(workspace);
    let Ok(entries) = fs::read_dir(&dir) else {
        return Vec::new();
    };
    let mut runs: Vec<WorkflowRun> = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        if let Ok(text) = fs::read_to_string(&path) {
            if let Ok(run) = serde_json::from_str::<WorkflowRun>(&text) {
                runs.push(run);
            }
        }
    }
    runs.sort_by(|a, b| b.started_at_ms.cmp(&a.started_at_ms));
    if limit > 0 {
        runs.truncate(limit);
    }
    runs
}

pub fn format_run_summary(run: &WorkflowRun) -> String {
    let mut out = String::new();
    out.push_str(&format!(
        "Workflow '{}' run {} — {} ({} ms)\n",
        run.workflow,
        run.id,
        if run.ok { "OK" } else { "FAILED" },
        run.duration_ms
    ));
    for step in &run.steps {
        out.push_str(&format!(
            "- {}: {} ({} ms)",
            step.id,
            step.status.as_str(),
            step.duration_ms
        ));
        if let Some(code) = step.exit_code {
            out.push_str(&format!(" exit={code}"));
        }
        if let Some(err) = &step.error {
            out.push_str(&format!(" — {err}"));
        }
        out.push('\n');
        if !step.stdout.trim().is_empty() {
            let snippet: String = step.stdout.trim().chars().take(800).collect();
            out.push_str(&format!("  stdout: {snippet}\n"));
        }
        if !step.stderr.trim().is_empty() {
            let snippet: String = step.stderr.trim().chars().take(800).collect();
            out.push_str(&format!("  stderr: {snippet}\n"));
        }
    }
    out
}

/// Tool adapter for the canonical `workflow` tool (`list|validate|run`).
pub fn tool_execute(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let action = args["action"].as_str().unwrap_or("").trim().to_ascii_lowercase();
    match action.as_str() {
        "list" => {
            let (wfs, errs) = discover_workflows(&ctx.workspace);
            if wfs.is_empty() && errs.is_empty() {
                return ToolOutput::ok(format!(
                    "No workflows found in {} (create *.toml or *.json)",
                    workflows_dir(&ctx.workspace).display()
                ));
            }
            let mut out = String::new();
            for (wf, _) in &wfs {
                out.push_str(&format!(
                    "{} — {} ({} steps, max_parallel {}) [{}]\n",
                    wf.name,
                    if wf.description.is_empty() { "(no description)" } else { &wf.description },
                    wf.steps.len(),
                    wf.max_parallel,
                    wf.steps.iter().map(|s| s.id.as_str()).collect::<Vec<_>>().join(", ")
                ));
            }
            for e in &errs {
                out.push_str(&format!("error: {e}\n"));
            }
            ToolOutput::ok(out)
        }
        "validate" => {
            let Some(name) = args["name"].as_str().filter(|s| !s.trim().is_empty()) else {
                return ToolOutput::err("workflow validate: missing required 'name'");
            };
            match load_workflow(&ctx.workspace, name) {
                Ok(wf) => match validate_workflow(&wf) {
                    Ok(()) => ToolOutput::ok(format!(
                        "Workflow '{}' is valid: {} step(s), max_parallel {}{}",
                        wf.name,
                        wf.steps.len(),
                        wf.max_parallel,
                        if wf.description.is_empty() {
                            String::new()
                        } else {
                            format!(" — {}", wf.description)
                        }
                    )),
                    Err(e) => ToolOutput::err(format!("workflow validate: {e}")),
                },
                Err(e) => ToolOutput::err(format!("workflow validate: {e}")),
            }
        }
        "run" => {
            let Some(name) = args["name"].as_str().filter(|s| !s.trim().is_empty()) else {
                return ToolOutput::err("workflow run: missing required 'name'");
            };
            let wf = match load_workflow(&ctx.workspace, name) {
                Ok(w) => w,
                Err(e) => return ToolOutput::err(format!("workflow run: {e}")),
            };
            let mut wargs = BTreeMap::new();
            if let Some(obj) = args.get("args").and_then(Value::as_object) {
                for (k, v) in obj {
                    let s = match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    };
                    wargs.insert(k.clone(), s);
                }
            }
            let run = match run_workflow(&wf, &ctx.workspace, &wargs, Arc::clone(&ctx.cancel), None) {
                Ok(r) => r,
                Err(e) => return ToolOutput::err(format!("workflow run failed: {e}")),
            };
            let content = format_run_summary(&run);
            if run.ok {
                ToolOutput::ok(content)
            } else {
                ToolOutput::err(content)
            }
        }
        other => ToolOutput::err(format!(
            "workflow: unknown action '{other}' (expected list|validate|run)"
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;

    fn temp_ws(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "apsis-workflow-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(dir.join(".apsis/workflows")).unwrap();
        dir
    }

    #[test]
    fn parses_validates_and_detects_cycles_and_unknown_deps() {
        let wf: Workflow = toml::from_str(
            r#"
name = "ci"
description = "build then test"
max_parallel = 2
[env]
FOO = "bar"
[[steps]]
id = "build"
run = "echo build"
[[steps]]
id = "test"
run = "echo test {{steps.build.output}}"
depends_on = ["build"]
"#,
        )
        .unwrap();
        validate_workflow(&wf).unwrap();
        assert_eq!(wf.steps.len(), 2);
        assert_eq!(wf.steps[1].run, "echo test {{steps.build.output}}");

        let mut bad = wf.clone();
        bad.steps[0].depends_on = vec!["test".to_string()];
        let err = validate_workflow(&bad).unwrap_err().to_string();
        assert!(err.contains("cycle"), "{err}");

        let mut unknown = wf.clone();
        unknown.steps[1].depends_on = vec!["nope".to_string()];
        let err = validate_workflow(&unknown).unwrap_err().to_string();
        assert!(err.contains("unknown step"), "{err}");

        let mut dup = wf.clone();
        dup.steps[1].id = "build".to_string();
        assert!(validate_workflow(&dup).is_err());

        let mut escape = wf.clone();
        escape.steps[0].cwd = Some("../outside".to_string());
        assert!(validate_workflow(&escape).is_err());

        let json_wf = r#"{"name":"j","steps":[{"id":"a","run":"true"}]}"#;
        let parsed = parse_workflow_text(json_wf, true).unwrap();
        validate_workflow(&parsed).unwrap();
        assert_eq!(parsed.max_parallel, DEFAULT_MAX_PARALLEL);
    }

    #[test]
    fn runs_dag_with_templates_parallelism_and_skips_dependents_on_failure() {
        let ws = temp_ws("dag");
        let wf: Workflow = toml::from_str(
            r#"
name = "dag"
max_parallel = 4
[[steps]]
id = "a"
run = "printf 'alpha'"
[[steps]]
id = "b"
run = "printf 'beta'"
[[steps]]
id = "join"
run = "printf '%s+%s+%s' '{{steps.a.output}}' '{{steps.b.output}}' '{{args.tag}}'"
depends_on = ["a", "b"]
[[steps]]
id = "fail"
run = "echo boom >&2; exit 7"
[[steps]]
id = "after"
run = "echo never"
depends_on = ["fail"]
"#,
        )
        .unwrap();
        validate_workflow(&wf).unwrap();
        let mut args = BTreeMap::new();
        args.insert("tag".to_string(), "x".to_string());
        let run = run_workflow(
            &wf,
            &ws,
            &args,
            Arc::new(AtomicBool::new(false)),
            None,
        )
        .unwrap();
        assert!(!run.ok);
        let by_id: HashMap<&str, &StepResult> =
            run.steps.iter().map(|s| (s.id.as_str(), s)).collect();
        assert_eq!(by_id["a"].status, StepStatus::Success);
        assert_eq!(by_id["a"].stdout, "alpha");
        assert_eq!(by_id["b"].stdout, "beta");
        assert_eq!(by_id["join"].stdout, "alpha+beta+x");
        assert_eq!(by_id["fail"].status, StepStatus::Failed);
        assert_eq!(by_id["fail"].exit_code, Some(7));
        assert!(by_id["fail"].stderr.contains("boom"));
        assert_eq!(by_id["after"].status, StepStatus::Skipped);
        assert!(run.id.starts_with("wf-"));
        let saved = runs_dir(&ws).join(format!("{}.json", run.id));
        assert!(saved.is_file());
        let history = list_runs(&ws, 10);
        assert_eq!(history.len(), 1);
        assert_eq!(history[0].id, run.id);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn times_out_cancels_and_loads_by_name() {
        let ws = temp_ws("timeout");
        fs::write(
            workflows_dir(&ws).join("slow.toml"),
            r#"
[[steps]]
id = "sleep"
run = "sleep 5"
timeout_ms = 80
"#,
        )
        .unwrap();
        let wf = load_workflow(&ws, "slow").unwrap();
        let run = run_workflow(&wf, &ws, &BTreeMap::new(), Arc::new(AtomicBool::new(false)), None)
            .unwrap();
        assert!(!run.ok);
        assert_eq!(run.steps[0].status, StepStatus::Timeout);

        // Cancellation before start marks cancelled.
        let cancel = Arc::new(AtomicBool::new(true));
        let run2 = run_workflow(&wf, &ws, &BTreeMap::new(), cancel, None).unwrap();
        assert_eq!(run2.steps[0].status, StepStatus::Cancelled);

        // Discover/list APIs surface workflows and invalid files separately.
        fs::write(workflows_dir(&ws).join("broken.toml"), "[[steps]]\nid = \"x\"\n").unwrap();
        let (all, errs) = discover_workflows(&ws);
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].0.name, "slow");
        assert_eq!(errs.len(), 1);
        assert!(load_workflow(&ws, "missing").is_err());
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn tool_adapter_lists_validates_and_runs() {
        let ws = temp_ws("tool");
        fs::write(
            workflows_dir(&ws).join("hello.toml"),
            r#"
name = "hello"
description = "greets"
[[steps]]
id = "hi"
run = "printf 'hello-%s' '{{args.who}}'"
"#,
        )
        .unwrap();
        let ctx = ToolContext {
            workspace: ws.clone(),
            session_dir: ws.join("session"),
            seq: 1,
            read_default_lines: 300,
            read_max_bytes: 24_576,
            spill_max_bytes: 200_000,
            bash_timeout_ms: 5_000,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        let list = tool_execute(&serde_json::json!({"action": "list"}), &ctx);
        assert!(!list.is_error);
        assert!(list.content.contains("hello — greets (1 steps"), "{}", list.content);
        let validate = tool_execute(&serde_json::json!({"action": "validate", "name": "hello"}), &ctx);
        assert!(!validate.is_error, "{}", validate.content);
        let run = tool_execute(
            &serde_json::json!({"action": "run", "name": "hello", "args": {"who": "world"}}),
            &ctx,
        );
        assert!(!run.is_error, "{}", run.content);
        assert!(run.content.contains("hello-world"), "{}", run.content);
        assert!(run.content.contains("OK"), "{}", run.content);
        let _ = fs::remove_dir_all(&ws);
    }
}

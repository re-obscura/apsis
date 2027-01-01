//! Programmatic Tool Calling (Code Mode): execute a JavaScript program in an
//! external JS runtime (`node`/`bun`) and bridge `await tools.<name>(args)`
//! calls back to the shell's real tool pipeline (permissions, hooks, spill,
//! snapshots). Each program runs in a scrubbed environment with its own process
//! group, timeout, cancellation, output bounds, and a per-run tool-call cap.
//!
//! The canonical static prefix exposes this as the `run_code` tool when the
//! agent session invokes it; the bridge logic itself lives here so it can be
//! unit-tested with a plain callback.

use serde_json::{json, Value};
use std::fs;
use std::io::{BufRead, BufReader, Read, Write};
use std::os::unix::process::CommandExt;
use std::path::Path;
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant};

pub const DEFAULT_TIMEOUT_MS: u64 = 120_000;
pub const MAX_TIMEOUT_MS: u64 = 600_000;
pub const MIN_TIMEOUT_MS: u64 = 100;
pub const MAX_CODE_BYTES: usize = 64 * 1024;
pub const MAX_CALLS_PER_RUN: usize = 128;
const MAX_LOGS: usize = 200;
const MAX_RESULT_CHARS: usize = 48_000;
const MAX_RAW_LINES: usize = 100;
const KILL_GRACE: Duration = Duration::from_millis(300);

static SCRIPT_COUNTER: AtomicU64 = AtomicU64::new(0);

/// Result of one nested shell tool call made by a JS program.
#[derive(Debug, Clone)]
pub struct SubcallResult {
    pub content: String,
    pub is_error: bool,
    pub cancelled: bool,
}

/// Outcome of executing one `run_code` program.
#[derive(Debug, Clone)]
pub struct CodeModeResult {
    pub content: String,
    pub is_error: bool,
    pub cancelled: bool,
    pub calls: usize,
}

impl CodeModeResult {
    fn err(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            cancelled: false,
            calls: 0,
        }
    }

    fn cancelled(content: impl Into<String>) -> Self {
        Self {
            content: content.into(),
            is_error: true,
            cancelled: true,
            calls: 0,
        }
    }
}

/// Returns the configured/auto-detected JS runtime command name, if any.
pub fn detect_runtime() -> Option<String> {
    if let Ok(rt) = std::env::var("APSIS_JS_RUNTIME") {
        let rt = rt.trim();
        if !rt.is_empty() {
            return Some(rt.to_string());
        }
    }
    if which("node") {
        return Some("node".to_string());
    }
    None
}

fn which(program: &str) -> bool {
    let Some(paths) = std::env::var_os("PATH") else {
        return false;
    };
    for dir in std::env::split_paths(&paths) {
        let candidate = dir.join(program);
        if candidate.is_file() {
            return true;
        }
    }
    false
}

fn runtime_candidates() -> Vec<String> {
    if let Ok(rt) = std::env::var("APSIS_JS_RUNTIME") {
        let rt = rt.trim();
        if !rt.is_empty() {
            return vec![rt.to_string()];
        }
    }
    vec!["node".to_string()]
}

fn runtime_args(runtime: &str) -> Vec<String> {
    let is_node = Path::new(runtime)
        .file_name()
        .and_then(|s| s.to_str())
        .map(|name| name == "node")
        .unwrap_or(false)
        || runtime == "node";
    if is_node {
        // Node's permission model denies filesystem writes/reads outside the
        // entrypoint, child processes, workers, addons and WASI by default.
        vec!["--permission".to_string()]
    } else {
        Vec::new()
    }
}

/// Executes `code` as an async JS program. `on_call` is invoked synchronously
/// for every `await tools.<name>(args)` call from the script; its result is
/// returned to JS as a string (errors become thrown `Error`s).
pub fn execute(
    code: &str,
    timeout_ms: Option<u64>,
    cancel: &AtomicBool,
    workspace: &Path,
    temp_dir: &Path,
    mut on_call: impl FnMut(&str, &Value) -> SubcallResult,
) -> CodeModeResult {
    if code.trim().is_empty() {
        return CodeModeResult::err("run_code: 'code' must not be empty");
    }
    if code.len() > MAX_CODE_BYTES {
        return CodeModeResult::err(format!(
            "run_code: program too large ({} bytes; max {MAX_CODE_BYTES})",
            code.len()
        ));
    }
    let timeout_ms = timeout_ms
        .unwrap_or(DEFAULT_TIMEOUT_MS)
        .clamp(MIN_TIMEOUT_MS, MAX_TIMEOUT_MS);
    let n = SCRIPT_COUNTER.fetch_add(1, Ordering::Relaxed);
    let script_path = temp_dir.join(format!(
        "apsis-run-code-{}-{}-{n}.js",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    ));
    let script = build_script(code);
    if let Err(err) = fs::write(&script_path, script) {
        return CodeModeResult::err(format!(
            "run_code: failed to write temporary script {}: {err}",
            script_path.display()
        ));
    }
    let result = run_process(
        &script_path,
        timeout_ms,
        cancel,
        workspace,
        &mut on_call,
    );
    let _ = fs::remove_file(&script_path);
    result
}

fn build_script(code: &str) -> String {
    let code_json = serde_json::to_string(code).unwrap_or_else(|_| "\"\"".to_string());
    PRELUDE.replace("__TF_USER_CODE_JSON__", &code_json)
}

const PRELUDE: &str = r#""use strict";
const __tf_prefix = "@@TF@@";
const __tf_out = process.stdout;
const __tf_in = process.stdin;
let __tf_next_id = 1;
const __tf_pending = new Map();
let __tf_buf = "";
function __tf_emit(obj) {
  __tf_out.write(__tf_prefix + JSON.stringify(obj) + "\n");
}
__tf_in.setEncoding("utf8");
__tf_in.on("data", (chunk) => {
  __tf_buf += chunk;
  let idx;
  while ((idx = __tf_buf.indexOf("\n")) >= 0) {
    const line = __tf_buf.slice(0, idx);
    __tf_buf = __tf_buf.slice(idx + 1);
    if (!line.trim()) continue;
    let msg;
    try { msg = JSON.parse(line); } catch (_) { continue; }
    if (!msg || typeof msg.id !== "number") continue;
    const resolve = __tf_pending.get(msg.id);
    if (!resolve) continue;
    __tf_pending.delete(msg.id);
    resolve(msg);
  }
});
__tf_in.on("end", () => {
  for (const resolve of __tf_pending.values()) {
    resolve({ is_error: true, content: "run_code bridge closed", cancelled: true });
  }
  __tf_pending.clear();
});
// Hide host capabilities from model-authored JS. Filesystem/process access is
// also blocked by Node's --permission flag (defense in depth).
try { Object.defineProperty(globalThis, "process", { value: undefined, configurable: false, writable: false }); } catch (_) {}
for (const __tf_global of ["fetch", "WebSocket", "EventSource", "XMLHttpRequest"]) {
  try { Object.defineProperty(globalThis, __tf_global, { value: undefined, configurable: false, writable: false }); } catch (_) {}
}
function __tf_call(name, args) {
  return new Promise((resolve) => {
    const id = __tf_next_id++;
    __tf_pending.set(id, resolve);
    __tf_emit({ type: "call", id, name, args: args === undefined ? {} : args });
  });
}
async function __tf_invoke(name, args) {
  const res = await __tf_call(name, args);
  if (res && res.is_error) {
    const err = new Error(res.content || ("tool '" + name + "' failed"));
    err.tool = name;
    throw err;
  }
  return res && typeof res.content === "string" ? res.content : "";
}
const __tf_tools = new Proxy(Object.create(null), {
  get(_target, prop) {
    if (prop === "then" || prop === "toJSON" || typeof prop !== "string") return undefined;
    return async (args) => __tf_invoke(prop, args);
  },
});
const __tf_cua = new Proxy(Object.create(null), {
  get(_target, prop) {
    if (prop === "then" || prop === "toJSON" || typeof prop !== "string") return undefined;
    return async (args) => {
      const req = Object.assign({}, args || {});
      req.action = prop;
      return __tf_invoke("cua", req);
    };
  },
});
function __tf_format(v) {
  if (typeof v === "string") return v;
  if (v instanceof Error) return v.stack || v.message;
  try {
    const s = JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x));
    return s === undefined ? String(v) : s;
  } catch (_) {
    return String(v);
  }
}
function __tf_safe_value(v) {
  if (v === undefined) return null;
  try {
    const s = JSON.stringify(v, (_k, x) => (typeof x === "bigint" ? x.toString() : x));
    return s === undefined ? null : JSON.parse(s);
  } catch (_) {
    return String(v);
  }
}
const __tf_user_code = __TF_USER_CODE_JSON__;
(async () => {
  const logs = [];
  const push = (...args) => {
    if (logs.length >= 200) return;
    let s = args.map(__tf_format).join(" ");
    if (s.length > 2000) s = s.slice(0, 2000) + "…";
    logs.push(s);
  };
  const fakeConsole = { log: push, info: push, warn: push, error: push, debug: push };
  let fn;
  try {
    const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
    fn = new AsyncFunction(
      "tools",
      "console",
      "cua",
      "return await (async () => {\n" + __tf_user_code + "\n})()"
    );
  } catch (err) {
    __tf_emit({ type: "final", ok: false, error: "SyntaxError: " + __tf_format(err), logs });
    return;
  }
  try {
    const value = await fn(__tf_tools, fakeConsole, __tf_cua);
    __tf_emit({ type: "final", ok: true, value: __tf_safe_value(value), logs });
  } catch (err) {
    __tf_emit({ type: "final", ok: false, error: __tf_format(err), logs });
  }
})();
"#;

enum LineEvent {
    Stdout(String),
    Stderr(String),
    Eof,
}

fn run_process(
    script_path: &Path,
    timeout_ms: u64,
    cancel: &AtomicBool,
    workspace: &Path,
    on_call: &mut dyn FnMut(&str, &Value) -> SubcallResult,
) -> CodeModeResult {
    let mut last_err = String::new();
    let mut spawned: Option<(Child, String)> = None;
    for runtime in runtime_candidates() {
        let mut cmd = Command::new(&runtime);
        for arg in runtime_args(&runtime) {
            cmd.arg(arg);
        }
        cmd.arg(script_path);
        cmd.current_dir(workspace);
        cmd.stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        cmd.env_clear();
        for (k, v) in crate::tools::shell::build_scrubbed_env() {
            cmd.env(k, v);
        }
        unsafe {
            cmd.pre_exec(|| {
                if libc::setsid() == -1 {
                    return Err(std::io::Error::last_os_error());
                }
                Ok(())
            });
        }
        match cmd.spawn() {
            Ok(child) => {
                spawned = Some((child, runtime));
                break;
            }
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => {
                last_err = format!("runtime '{runtime}' not found");
                continue;
            }
            Err(err) => {
                return CodeModeResult::err(format!(
                    "run_code: failed to spawn JS runtime '{runtime}': {err}"
                ));
            }
        }
    }
    let Some((mut child, runtime)) = spawned else {
        return CodeModeResult::err(format!(
            "run_code requires Node.js or Bun (set APSIS_JS_RUNTIME); {last_err}"
        ));
    };

    let mut stdin = match child.stdin.take() {
        Some(s) => s,
        None => {
            terminate_child(&mut child);
            return CodeModeResult::err("run_code: failed to open JS runtime stdin");
        }
    };
    let stdout = match child.stdout.take() {
        Some(s) => s,
        None => {
            terminate_child(&mut child);
            return CodeModeResult::err("run_code: failed to open JS runtime stdout");
        }
    };
    let stderr = child.stderr.take();

    let (tx, rx) = mpsc::channel::<LineEvent>();
    let tx_out = tx.clone();
    let stdout_handle = thread::spawn(move || {
        let reader = BufReader::new(stdout);
        for line in reader.lines() {
            match line {
                Ok(line) => {
                    if tx_out.send(LineEvent::Stdout(line)).is_err() {
                        return;
                    }
                }
                Err(_) => break,
            }
        }
        let _ = tx_out.send(LineEvent::Eof);
    });
    let stderr_handle = stderr.map(|stderr| {
        let tx_err = tx.clone();
        thread::spawn(move || {
            let mut reader = BufReader::new(stderr);
            let mut buf = String::new();
            let _ = reader.read_to_string(&mut buf);
            if !buf.is_empty() {
                let _ = tx_err.send(LineEvent::Stderr(buf));
            }
        })
    });

    let deadline = Instant::now() + Duration::from_millis(timeout_ms);
    let mut calls = 0usize;
    let mut raw_lines: Vec<String> = Vec::new();
    let mut stderr_text = String::new();

    let final_result: CodeModeResult = loop {
        if cancel.load(Ordering::Relaxed) {
            terminate_child(&mut child);
            break CodeModeResult::cancelled("run_code cancelled");
        }
        if Instant::now() >= deadline {
            terminate_child(&mut child);
            break CodeModeResult::err(format!(
                "run_code timed out after {timeout_ms} ms"
            ));
        }
        match rx.recv_timeout(Duration::from_millis(40)) {
            Ok(LineEvent::Stdout(line)) => {
                if let Some(payload) = line.strip_prefix("@@TF@@") {
                    let msg: Value = match serde_json::from_str(payload) {
                        Ok(v) => v,
                        Err(_) => {
                            push_raw(&mut raw_lines, &line);
                            continue;
                        }
                    };
                    match msg.get("type").and_then(Value::as_str) {
                        Some("call") => {
                            let id = msg.get("id").and_then(Value::as_u64).unwrap_or(0);
                            let name = msg.get("name").and_then(Value::as_str).unwrap_or("");
                            let args = msg.get("args").cloned().unwrap_or_else(|| json!({}));
                            let response = if cancel.load(Ordering::Relaxed) {
                                json!({
                                    "id": id,
                                    "content": "cancelled",
                                    "is_error": true,
                                    "cancelled": true
                                })
                            } else if name.is_empty() {
                                json!({
                                    "id": id,
                                    "content": "run_code: missing tool name",
                                    "is_error": true
                                })
                            } else if name == "run_code" {
                                json!({
                                    "id": id,
                                    "content": "run_code: nested run_code is not allowed",
                                    "is_error": true
                                })
                            } else if calls >= MAX_CALLS_PER_RUN {
                                json!({
                                    "id": id,
                                    "content": format!("run_code: max tool calls per program exceeded ({MAX_CALLS_PER_RUN})"),
                                    "is_error": true
                                })
                            } else {
                                calls += 1;
                                let res = on_call(name, &args);
                                json!({
                                    "id": id,
                                    "content": res.content,
                                    "is_error": res.is_error,
                                    "cancelled": res.cancelled
                                })
                            };
                            if let Err(err) = write_line(&mut stdin, &response) {
                                terminate_child(&mut child);
                                break CodeModeResult::err(format!(
                                    "run_code: failed to reply to JS runtime: {err}"
                                ));
                            }
                            if response
                                .get("cancelled")
                                .and_then(Value::as_bool)
                                .unwrap_or(false)
                            {
                                terminate_child(&mut child);
                                break CodeModeResult::cancelled("run_code cancelled");
                            }
                        }
                        Some("final") => {
                            let ok = msg.get("ok").and_then(Value::as_bool).unwrap_or(false);
                            let logs = parse_logs(msg.get("logs"));
                            let value = msg.get("value").cloned().unwrap_or(Value::Null);
                            let error = msg
                                .get("error")
                                .and_then(Value::as_str)
                                .unwrap_or("unknown JS error")
                                .to_string();
                            drop(stdin);
                            wait_or_kill(&mut child);
                            let mut content = if ok {
                                format_success(&value, &logs, &raw_lines)
                            } else {
                                format_error(&error, &logs, &raw_lines, &stderr_text)
                            };
                            content = truncate_chars(&content, MAX_RESULT_CHARS);
                            break CodeModeResult {
                                content,
                                is_error: !ok,
                                cancelled: false,
                                calls,
                            };
                        }
                        _ => {
                            push_raw(&mut raw_lines, &line);
                        }
                    }
                } else {
                    push_raw(&mut raw_lines, &line);
                }
            }
            Ok(LineEvent::Stderr(chunk)) => {
                if stderr_text.len() < 16_000 {
                    let remaining = 16_000 - stderr_text.len();
                    if chunk.len() <= remaining {
                        stderr_text.push_str(&chunk);
                    } else {
                        let cut = floor_char_boundary_local(&chunk, remaining);
                        stderr_text.push_str(&chunk[..cut]);
                    }
                }
            }
            Ok(LineEvent::Eof) => {
                let status = wait_or_kill(&mut child);
                let code = status.and_then(|s| s.code());
                let mut result = format!(
                    "run_code: JS runtime '{runtime}' exited without a result{}",
                    code.map(|c| format!(" (exit code {c})")).unwrap_or_default()
                );
                if !stderr_text.trim().is_empty() {
                    result.push_str("\n[stderr]\n");
                    result.push_str(stderr_text.trim());
                }
                break CodeModeResult::err(result);
            }
            Err(mpsc::RecvTimeoutError::Timeout) => continue,
            Err(mpsc::RecvTimeoutError::Disconnected) => {
                let status = wait_or_kill(&mut child);
                let code = status.and_then(|s| s.code());
                break CodeModeResult::err(format!(
                    "run_code: JS runtime '{runtime}' disconnected{}",
                    code.map(|c| format!(" (exit code {c})")).unwrap_or_default()
                ));
            }
        }
    };

    let _ = stdout_handle.join();
    if let Some(h) = stderr_handle {
        let _ = h.join();
    }
    final_result
}

fn push_raw(raw_lines: &mut Vec<String>, line: &str) {
    if raw_lines.len() < MAX_RAW_LINES {
        raw_lines.push(line.to_string());
    }
}

fn write_line(stdin: &mut ChildStdin, value: &Value) -> Result<(), String> {
    let line = serde_json::to_string(value).map_err(|e| e.to_string())?;
    stdin.write_all(line.as_bytes()).map_err(|e| e.to_string())?;
    stdin.write_all(b"\n").map_err(|e| e.to_string())?;
    stdin.flush().map_err(|e| e.to_string())
}

fn parse_logs(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|arr| {
            arr.iter()
                .filter_map(|v| v.as_str().map(str::to_string))
                .take(MAX_LOGS)
                .collect()
        })
        .unwrap_or_default()
}

fn format_success(value: &Value, logs: &[String], raw_lines: &[String]) -> String {
    let mut out = match value {
        Value::Null => "(no return value)".to_string(),
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_else(|_| other.to_string()),
    };
    if out.is_empty() {
        out.push_str("(empty result)");
    }
    if !logs.is_empty() {
        out.push_str("\n[console]\n");
        out.push_str(&logs.join("\n"));
    }
    if !raw_lines.is_empty() {
        out.push_str("\n[stdout]\n");
        out.push_str(&raw_lines.join("\n"));
    }
    out
}

fn format_error(
    error: &str,
    logs: &[String],
    raw_lines: &[String],
    stderr_text: &str,
) -> String {
    let mut out = format!("run_code error: {error}");
    if !logs.is_empty() {
        out.push_str("\n[console]\n");
        out.push_str(&logs.join("\n"));
    }
    if !raw_lines.is_empty() {
        out.push_str("\n[stdout]\n");
        out.push_str(&raw_lines.join("\n"));
    }
    if !stderr_text.trim().is_empty() {
        out.push_str("\n[stderr]\n");
        out.push_str(stderr_text.trim());
    }
    out
}

fn truncate_chars(text: &str, max_chars: usize) -> String {
    let mut iter = text.chars();
    let mut collected: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() {
        collected.push_str("\n... [run_code output truncated]");
    }
    collected
}

fn floor_char_boundary_local(s: &str, max_bytes: usize) -> usize {
    if s.len() <= max_bytes {
        return s.len();
    }
    let mut i = max_bytes;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

fn terminate_child(child: &mut Child) {
    let pid = child.id() as i32;
    if pid > 0 {
        unsafe {
            libc::kill(-pid, libc::SIGTERM);
        }
    }
    let deadline = Instant::now() + KILL_GRACE;
    while Instant::now() < deadline {
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        thread::sleep(Duration::from_millis(15));
    }
    if pid > 0 {
        unsafe {
            libc::kill(-pid, libc::SIGKILL);
        }
    }
    let _ = child.kill();
    let _ = child.wait();
}

fn wait_or_kill(child: &mut Child) -> Option<std::process::ExitStatus> {
    let deadline = Instant::now() + Duration::from_millis(500);
    loop {
        match child.try_wait() {
            Ok(Some(status)) => return Some(status),
            Ok(None) if Instant::now() < deadline => thread::sleep(Duration::from_millis(15)),
            _ => {
                terminate_child(child);
                return child.try_wait().ok().flatten();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(label: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "apsis-code-mode-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn runs_js_and_bridges_tools_errors_and_console() {
        if detect_runtime().is_none() {
            return;
        }
        let dir = temp_dir("basic");
        let cancel = AtomicBool::new(false);
        let mut seen = Vec::new();
        let res = execute(
            r#"
            console.log("start", { n: 2 });
            const a = await tools.read({ path: "a.txt" });
            let b;
            try {
                await tools.fail({});
            } catch (e) {
                b = "caught:" + e.message;
            }
            return { a: a.trim(), b, sum: 2 + 2 };
            "#,
            Some(10_000),
            &cancel,
            &dir,
            &dir,
            |name, args| {
                seen.push((name.to_string(), args.clone()));
                if name == "read" {
                    SubcallResult {
                        content: "hello\n".to_string(),
                        is_error: false,
                        cancelled: false,
                    }
                } else {
                    SubcallResult {
                        content: "boom".to_string(),
                        is_error: true,
                        cancelled: false,
                    }
                }
            },
        );
        assert!(!res.is_error, "{}", res.content);
        assert_eq!(res.calls, 2);
        assert_eq!(seen.len(), 2);
        assert_eq!(seen[0].0, "read");
        assert!(res.content.contains("\"a\":\"hello\""), "{}", res.content);
        assert!(res.content.contains("caught:boom"), "{}", res.content);
        assert!(res.content.contains("[console]"), "{}", res.content);
        assert!(res.content.contains("start"), "{}", res.content);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn cua_proxy_routes_actions_through_bridge() {
        if detect_runtime().is_none() {
            return;
        }
        let dir = temp_dir("cua");
        let cancel = AtomicBool::new(false);
        let res = execute(
            r#"
            const help = await cua.help();
            try { await cua.click({ x: 1, y: 2 }); } catch (e) { return help + "|caught:" + e.message; }
            return help;
            "#,
            Some(10_000),
            &cancel,
            &dir,
            &dir,
            |name, args| {
                assert_eq!(name, "cua");
                match args["action"].as_str() {
                    Some("help") => SubcallResult {
                        content: "cua-help".to_string(),
                        is_error: false,
                        cancelled: false,
                    },
                    Some("click") => SubcallResult {
                        content: "no display".to_string(),
                        is_error: true,
                        cancelled: false,
                    },
                    other => SubcallResult {
                        content: format!("unexpected:{other:?}"),
                        is_error: true,
                        cancelled: false,
                    },
                }
            },
        );
        assert!(!res.is_error, "{}", res.content);
        assert_eq!(res.calls, 2);
        assert!(res.content.contains("cua-help|caught:no display"), "{}", res.content);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn direct_host_access_is_blocked_in_user_code() {
        if detect_runtime().is_none() {
            return;
        }
        let dir = temp_dir("sandbox");
        let cancel = AtomicBool::new(false);
        let res = execute(
            r#"
            let readDenied = "not-attempted";
            try {
                const fs = await import("node:fs");
                fs.readFileSync("/etc/hostname", "utf8");
                readDenied = "READ";
            } catch (e) {
                readDenied = "blocked:" + (e.code || e.message);
            }
            return {
                proc: typeof process,
                fetch: typeof fetch,
                req: typeof require,
                readDenied,
            };
            "#,
            Some(10_000),
            &cancel,
            &dir,
            &dir,
            |_, _| unreachable!(),
        );
        assert!(!res.is_error, "{}", res.content);
        assert!(res.content.contains("\"proc\":\"undefined\""), "{}", res.content);
        assert!(res.content.contains("\"fetch\":\"undefined\""), "{}", res.content);
        assert!(res.content.contains("\"req\":\"undefined\""), "{}", res.content);
        assert!(res.content.contains("blocked:"), "{}", res.content);
        assert!(!res.content.contains("\"READ\""), "{}", res.content);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn syntax_error_and_uncaught_tool_error_are_reported() {
        if detect_runtime().is_none() {
            return;
        }
        let dir = temp_dir("errors");
        let cancel = AtomicBool::new(false);
        let syntax = execute(
            "return (;",
            Some(10_000),
            &cancel,
            &dir,
            &dir,
            |_, _| unreachable!(),
        );
        assert!(syntax.is_error);
        assert!(syntax.content.contains("SyntaxError"), "{}", syntax.content);

        let failed = execute(
            "return await tools.write({ path: 'x' });",
            Some(10_000),
            &cancel,
            &dir,
            &dir,
            |_, _| SubcallResult {
                content: "denied".to_string(),
                is_error: true,
                cancelled: false,
            },
        );
        assert!(failed.is_error);
        assert!(failed.content.contains("denied"), "{}", failed.content);
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn timeout_cancel_nested_run_code_and_call_cap_work() {
        if detect_runtime().is_none() {
            return;
        }
        let dir = temp_dir("limits");
        let cancel = AtomicBool::new(false);
        let timed = execute(
            "await new Promise((r) => setTimeout(r, 5000)); return 1;",
            Some(400),
            &cancel,
            &dir,
            &dir,
            |_, _| unreachable!(),
        );
        assert!(timed.is_error);
        assert!(timed.content.contains("timed out"), "{}", timed.content);

        let nested = execute(
            "try { await tools.run_code({ code: 'return 1' }); } catch (e) { return e.message; }",
            Some(10_000),
            &cancel,
            &dir,
            &dir,
            |_, _| unreachable!(),
        );
        assert!(!nested.is_error, "{}", nested.content);
        assert!(nested.content.contains("nested run_code"), "{}", nested.content);

        let cancelled_flag = AtomicBool::new(true);
        let cancelled = execute(
            "return 1;",
            Some(10_000),
            &cancelled_flag,
            &dir,
            &dir,
            |_, _| unreachable!(),
        );
        assert!(cancelled.is_error && cancelled.cancelled);

        let mut calls = 0usize;
        let capped = execute(
            &format!(
                "let last = 'none'; for (let i = 0; i < {}; i++) {{ try {{ await tools.read({{}}); }} catch (e) {{ last = e.message; }} }} return last;",
                MAX_CALLS_PER_RUN + 2
            ),
            Some(20_000),
            &cancel,
            &dir,
            &dir,
            |_, _| {
                calls += 1;
                SubcallResult {
                    content: "x".to_string(),
                    is_error: false,
                    cancelled: false,
                }
            },
        );
        assert!(!capped.is_error, "{}", capped.content);
        assert_eq!(calls, MAX_CALLS_PER_RUN);
        assert!(capped.content.contains("max tool calls"), "{}", capped.content);
        let _ = fs::remove_dir_all(&dir);
    }
}

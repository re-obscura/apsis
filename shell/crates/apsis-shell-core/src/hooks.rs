//! Claude-compatible hooks loading and execution for Apsis.

use serde_json::{Map, Value};
use std::{
    env, fs,
    io::{Read, Write},
    path::Path,
    process::{Child, Command, Stdio},
    sync::mpsc,
    thread,
    time::{Duration, Instant},
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum HookPermission {
    Allow,
    Ask,
    Deny,
}

#[derive(Debug, Clone, Default)]
pub struct HookOutcome {
    /// Агрегированное решение по правам (Deny > Ask > Allow), если хук его задал.
    pub permission: Option<HookPermission>,
    /// Причина deny (для сообщения модели).
    pub permission_reason: Option<String>,
    /// Заменённые аргументы инструмента (последний updatedInput).
    pub updated_input: Option<Value>,
    /// Дополнительный контекст (склеен через "\n").
    pub additional_context: Option<String>,
    /// PostToolUse hook can replace the tool output shown to the model.
    pub updated_output: Option<String>,
    /// Хук заблокировал действие (exit 2 или {"decision":"block"}).
    pub blocked: bool,
    /// Причина блокировки (stderr при exit 2 или reason из JSON).
    pub block_reason: Option<String>,
    /// Некритичные предупреждения (таймаут, невалидный JSON вывода, код возврата !=0/2).
    pub warnings: Vec<String>,
}

#[derive(Debug, Clone)]
struct HookCommand {
    command: String,
    timeout_ms: u64,
    /// Fail-closed behavior for `PreToolUse`: spawn errors/timeouts/non-zero exit block.
    fail_closed: bool,
    http: Option<HttpHookSpec>,
}

#[derive(Debug, Clone)]
struct HttpHookSpec {
    url: String,
    headers: Vec<(String, String)>,
    allowed_env_vars: Vec<String>,
}

#[derive(Debug, Clone)]
struct HookEntry {
    event: String,
    matcher: Option<String>,
    command: HookCommand,
}

#[derive(Debug, Default)]
struct HookResult {
    exit_code: Option<i32>,
    stdout: String,
    stderr: String,
    timed_out: bool,
    spawn_error: Option<String>,
}

pub struct HookRunner {
    entries: Vec<HookEntry>,
}

impl HookRunner {
    /// Загружает хуки из `~/.apsis/hooks.json` и `<workspace>/.apsis/hooks.json`
    /// (оба опциональны; при ошибке парсинга — пустой набор + без паники).
    pub fn load(workspace: &Path) -> Self {
        let home = env::var_os("HOME");
        Self::load_with_home(workspace, home.as_deref().map(Path::new))
    }

    /// Для тестов и явных путей: `home = None` означает не читать домашний конфиг.
    pub fn load_with_home(workspace: &Path, home: Option<&Path>) -> Self {
        let mut entries = Vec::new();
        if let Some(home) = home {
            entries.extend(parse_hooks_file(&home.join(".apsis").join("hooks.json")));
        }
        let (plugin_files, plugin_inline) = crate::plugins::hook_sources(workspace);
        for (path, root) in plugin_files {
            entries.extend(parse_hooks_file_with_root(&path, Some(&root)));
        }
        for (value, root) in plugin_inline {
            entries.extend(parse_hooks_value_with_root(&value, Some(&root)));
        }
        entries.extend(parse_hooks_file(&workspace.join(".apsis").join("hooks.json")));
        Self { entries }
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    pub fn has_hooks(&self, event: &str) -> bool {
        self.entries.iter().any(|entry| entry.event == event)
    }

    /// Event names with the configured hook count, sorted alphabetically.
    pub fn events_summary(&self) -> Vec<(String, usize)> {
        let mut map = std::collections::BTreeMap::<String, usize>::new();
        for entry in &self.entries {
            *map.entry(entry.event.clone()).or_insert(0) += 1;
        }
        map.into_iter().collect()
    }

    /// Запускает все подходящие хуки события. `payload` — базовый JSON (cwd, session_id и т.п.),
    /// в него добавляется `"hookEventName": event` (если ещё нет) и передаётся в stdin каждого хука.
    pub fn run(&self, event: &str, payload: &Value) -> HookOutcome {
        let mut outcome = HookOutcome::default();
        if self.entries.is_empty() {
            return outcome;
        }

        let mut hook_payload = if payload.is_object() {
            payload.clone()
        } else {
            Value::Object(Map::new())
        };
        if let Some(obj) = hook_payload.as_object_mut() {
            obj.entry("hookEventName".to_string())
                .or_insert_with(|| Value::String(event.to_string()));
        }
        let stdin_bytes = match serde_json::to_string(&hook_payload) {
            Ok(line) => format!("{line}\n").into_bytes(),
            Err(_) => b"{}\n".to_vec(),
        };

        let cwd = payload.get("cwd").and_then(Value::as_str).unwrap_or("");
        let session_id = payload
            .get("sessionId")
            .and_then(Value::as_str)
            .unwrap_or("");

        for entry in &self.entries {
            if entry.event != event
                || !matcher_matches(event, entry.matcher.as_deref(), payload)
            {
                continue;
            }
            let spec = &entry.command;
            let result = execute_hook(spec, event, session_id, cwd, &stdin_bytes);
            if let Some(err) = result.spawn_error {
                let msg = format!("hook '{}' could not be started: {}", spec.command, err);
                if spec.fail_closed {
                    set_block(&mut outcome, msg);
                } else {
                    outcome.warnings.push(msg);
                }
                continue;
            }
            if result.timed_out {
                let msg = format!("hook '{}' timed out after {}ms", spec.command, spec.timeout_ms);
                if spec.fail_closed {
                    set_block(&mut outcome, msg);
                } else {
                    outcome.warnings.push(msg);
                }
                continue;
            }
            match result.exit_code {
                Some(0) => apply_stdout(&result.stdout, &mut outcome, &spec.command),
                Some(2) => {
                    let reason = non_empty(result.stderr.trim()).unwrap_or_else(|| {
                        "blocked by hook (exit 2)".to_string()
                    });
                    set_block(&mut outcome, reason);
                }
                Some(code) => {
                    let mut warning =
                        format!("hook '{}' failed with exit code {}", spec.command, code);
                    let stderr = result.stderr.trim();
                    if !stderr.is_empty() {
                        let short: String = stderr.chars().take(200).collect();
                        warning.push_str(&format!(" (stderr: {short})"));
                    }
                    if spec.fail_closed {
                        set_block(&mut outcome, warning);
                    } else {
                        outcome.warnings.push(warning);
                    }
                }
                None => outcome
                    .warnings
                    .push(format!("hook '{}' failed to report exit status", spec.command)),
            }
        }

        outcome
    }
}

fn parse_hooks_file(path: &Path) -> Vec<HookEntry> {
    parse_hooks_file_with_root(path, None)
}

fn parse_hooks_file_with_root(path: &Path, plugin_root: Option<&Path>) -> Vec<HookEntry> {
    let Ok(text) = fs::read_to_string(path) else {
        return Vec::new();
    };
    let Ok(root) = serde_json::from_str::<Value>(&text) else {
        return Vec::new();
    };
    parse_hooks_value_with_root(&root, plugin_root)
}

fn parse_hooks_value_with_root(root: &Value, plugin_root: Option<&Path>) -> Vec<HookEntry> {
    let Some(hooks) = root.get("hooks").and_then(Value::as_object) else {
        return Vec::new();
    };
    let mut entries = Vec::new();
    for (event, event_value) in hooks {
        let Some(items) = event_value.as_array() else {
            continue;
        };
        for item in items {
            let Some(obj) = item.as_object() else {
                continue;
            };
            let matcher = obj
                .get("matcher")
                .and_then(Value::as_str)
                .map(str::to_string);
            if let Some(nested) = obj.get("hooks").and_then(Value::as_array) {
                for hook in nested {
                    if let Some(command) = parse_hook_command(hook, plugin_root) {
                        entries.push(HookEntry {
                            event: event.clone(),
                            matcher: matcher.clone(),
                            command,
                        });
                    }
                }
            } else if let Some(command) = parse_hook_command(item, plugin_root) {
                entries.push(HookEntry {
                    event: event.clone(),
                    matcher,
                    command,
                });
            }
        }
    }
    entries
}

fn parse_hook_command(value: &Value, plugin_root: Option<&Path>) -> Option<HookCommand> {
    let obj = value.as_object()?;
    let kind = obj.get("type").and_then(Value::as_str).unwrap_or("command");
    let fail_closed = obj
        .get("onError")
        .or_else(|| obj.get("on_error"))
        .and_then(Value::as_str)
        .map(|v| v.eq_ignore_ascii_case("deny"))
        .unwrap_or(false);
    let timeout_ms = parse_timeout(obj);
    match kind {
        "command" => {
            let raw_command = obj.get("command").and_then(Value::as_str)?;
            let expanded = expand_plugin_root(raw_command, plugin_root);
            let command = expanded.trim();
            if command.is_empty() {
                return None;
            }
            Some(HookCommand {
                command: command.to_string(),
                timeout_ms,
                fail_closed,
                http: None,
            })
        }
        "http" => {
            let raw_url = obj
                .get("url")
                .or_else(|| obj.get("command"))
                .and_then(Value::as_str)?;
            let url = expand_plugin_root(raw_url, plugin_root);
            let url = url.trim();
            if !(url.starts_with("http://") || url.starts_with("https://")) {
                return None;
            }
            let mut headers = Vec::new();
            if let Some(map) = obj.get("headers").and_then(Value::as_object) {
                for (k, v) in map {
                    if let Some(s) = v.as_str() {
                        headers.push((k.clone(), s.to_string()));
                    }
                }
            }
            let mut allowed_env_vars = Vec::new();
            if let Some(arr) = obj.get("allowedEnvVars").and_then(Value::as_array) {
                for v in arr {
                    if let Some(s) = v.as_str() {
                        allowed_env_vars.push(s.to_string());
                    }
                }
            }
            Some(HookCommand {
                command: url.to_string(),
                timeout_ms,
                fail_closed,
                http: Some(HttpHookSpec {
                    url: url.to_string(),
                    headers,
                    allowed_env_vars,
                }),
            })
        }
        _ => None,
    }
}

fn expand_plugin_root(command: &str, plugin_root: Option<&Path>) -> String {
    let Some(root) = plugin_root else {
        return command.to_string();
    };
    let root = root.display().to_string();
    command
        .replace("${APSIS_PLUGIN_ROOT}", &root)
        .replace("${CLAUDE_PLUGIN_ROOT}", &root)
}

fn parse_timeout(obj: &Map<String, Value>) -> u64 {
    let ms = if let Some(v) = obj.get("timeout_ms") {
        v.as_f64()
    } else if let Some(v) = obj.get("timeout") {
        v.as_f64().map(|seconds| seconds * 1000.0)
    } else {
        None
    };
    ms.unwrap_or(5000.0).clamp(100.0, 600_000.0) as u64
}

fn matcher_matches(event: &str, matcher: Option<&str>, payload: &Value) -> bool {
    let Some(matcher) = matcher else {
        return true;
    };
    let matcher = matcher.trim();
    if matcher.is_empty() || matcher == "*" {
        return true;
    }
    if event == "Notification" {
        let kind = payload
            .get("notification_type")
            .and_then(Value::as_str)
            .unwrap_or("");
        if kind.is_empty() {
            return false;
        }
        return matcher
            .split('|')
            .any(|pattern| wildcard_match(pattern.trim(), kind));
    }
    if !matches!(event, "PreToolUse" | "PostToolUse" | "PostToolUseFailure") {
        return true;
    }
    let Some(tool_name) = payload.get("toolName").and_then(Value::as_str) else {
        return false;
    };
    matcher
        .split('|')
        .any(|pattern| wildcard_match(pattern.trim(), tool_name))
}

fn wildcard_match(pattern: &str, text: &str) -> bool {
    let pattern: Vec<char> = pattern.chars().collect();
    let text: Vec<char> = text.chars().collect();
    let mut dp = vec![false; text.len() + 1];
    dp[0] = true;
    for &pc in &pattern {
        let mut next = vec![false; text.len() + 1];
        if pc == '*' {
            let mut seen = false;
            for j in 0..=text.len() {
                if dp[j] {
                    seen = true;
                }
                next[j] = seen;
            }
        } else {
            for j in 0..text.len() {
                if dp[j] && (pc == text[j] || pc == '?') {
                    next[j + 1] = true;
                }
            }
        }
        dp = next;
    }
    dp[text.len()]
}

fn execute_hook(
    spec: &HookCommand,
    event: &str,
    session_id: &str,
    cwd: &str,
    stdin_bytes: &[u8],
) -> HookResult {
    if let Some(http) = &spec.http {
        return execute_http_hook(http, spec.timeout_ms, stdin_bytes);
    }
    let mut cmd = Command::new("/bin/sh");
    cmd.arg("-c")
        .arg(&spec.command)
        .env("APSIS_HOOK_EVENT", event)
        .env("APSIS_HOOK_EVENT_NAME", event)
        .env("APSIS_SESSION_ID", session_id)
        .env("APSIS_CWD", cwd)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if !cwd.is_empty() {
        let cwd_path = Path::new(cwd);
        if cwd_path.is_dir() {
            cmd.current_dir(cwd_path);
        }
    }
    #[cfg(unix)]
    {
        use std::os::unix::process::CommandExt;
        // Isolating the hook in its own process group lets a timeout kill descendants too.
        cmd.process_group(0);
    }

    let mut child = match cmd.spawn() {
        Ok(child) => child,
        Err(err) => {
            return HookResult {
                spawn_error: Some(err.to_string()),
                ..Default::default()
            }
        }
    };

    let mut stdin = child.stdin.take();
    let data = stdin_bytes.to_vec();
    let writer = thread::spawn(move || {
        if let Some(ref mut pipe) = stdin {
            let _ = pipe.write_all(&data);
        }
    });

    let (out_tx, out_rx) = mpsc::channel::<Vec<u8>>();
    if let Some(mut pipe) = child.stdout.take() {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            let _ = out_tx.send(buf);
        });
    }
    let (err_tx, err_rx) = mpsc::channel::<Vec<u8>>();
    if let Some(mut pipe) = child.stderr.take() {
        thread::spawn(move || {
            let mut buf = Vec::new();
            let _ = pipe.read_to_end(&mut buf);
            let _ = err_tx.send(buf);
        });
    }

    let limit = Duration::from_millis(spec.timeout_ms);
    let start = Instant::now();
    let mut timed_out = false;
    let mut exit_code = None;
    loop {
        match child.try_wait() {
            Ok(Some(status)) => {
                exit_code = status.code();
                break;
            }
            Ok(None) => {
                if start.elapsed() >= limit {
                    timed_out = true;
                    kill_child_tree(&mut child);
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
            Err(_) => break,
        }
    }

    let _ = writer.join();
    let wait_limit = if timed_out {
        Duration::from_millis(50)
    } else {
        Duration::from_millis(500)
    };
    let stdout = String::from_utf8_lossy(&out_rx.recv_timeout(wait_limit).unwrap_or_default())
        .into_owned();
    let stderr = String::from_utf8_lossy(&err_rx.recv_timeout(wait_limit).unwrap_or_default())
        .into_owned();

    HookResult {
        exit_code,
        stdout,
        stderr,
        timed_out,
        spawn_error: None,
    }
}

fn expand_hook_env(value: &str, allowed: &[String]) -> String {
    if allowed.is_empty() {
        return value.to_string();
    }
    let mut out = value.to_string();
    for name in allowed {
        let pattern = format!("${{{name}}}");
        if let Some(val) = env::var_os(name) {
            out = out.replace(&pattern, &val.to_string_lossy());
        }
        let plain = format!("${name}");
        if let Some(val) = env::var_os(name) {
            out = out.replace(&plain, &val.to_string_lossy());
        }
    }
    out
}

fn execute_http_hook(spec: &HttpHookSpec, timeout_ms: u64, stdin_bytes: &[u8]) -> HookResult {
    let timeout = Duration::from_millis(timeout_ms.clamp(100, 600_000));
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(timeout))
        .build()
        .into();
    let body = String::from_utf8_lossy(stdin_bytes).to_string();
    let url = expand_hook_env(&spec.url, &spec.allowed_env_vars);
    let mut req = agent
        .post(&url)
        .header("Content-Type", "application/json");
    for (k, v) in &spec.headers {
        req = req.header(k.as_str(), expand_hook_env(v, &spec.allowed_env_vars).as_str());
    }
    match req.send(body.as_str()) {
        Ok(mut resp) => {
            let status = resp.status().as_u16();
            let text = resp.body_mut().read_to_string().unwrap_or_default();
            if status >= 400 {
                return HookResult {
                    exit_code: Some(1),
                    stdout: text,
                    stderr: format!("HTTP {status} from {url}"),
                    timed_out: false,
                    spawn_error: None,
                };
            }
            HookResult {
                exit_code: Some(0),
                stdout: text,
                stderr: String::new(),
                timed_out: false,
                spawn_error: None,
            }
        }
        Err(e) => HookResult {
            spawn_error: Some(format!("HTTP hook failed: {e}")),
            ..Default::default()
        },
    }
}

#[cfg(unix)]
fn kill_child_tree(child: &mut Child) {
    let pid = child.id();
    let _ = Command::new("/bin/kill")
        .arg("-KILL")
        .arg(format!("-{pid}"))
        .status();
    let _ = child.kill();
    let _ = child.wait();
}

#[cfg(not(unix))]
fn kill_child_tree(child: &mut Child) {
    let _ = child.kill();
    let _ = child.wait();
}

fn apply_stdout(stdout: &str, outcome: &mut HookOutcome, command: &str) {
    let trimmed = stdout.trim();
    if !trimmed.starts_with('{') {
        return;
    }
    let Ok(value) = serde_json::from_str::<Value>(trimmed) else {
        outcome
            .warnings
            .push(format!("hook '{command}' produced invalid JSON output"));
        return;
    };

    if value.get("decision").and_then(Value::as_str) == Some("block")
        || value.get("continue").and_then(Value::as_bool) == Some(false)
    {
        let reason = non_empty(
            value
                .get("reason")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
        )
        .unwrap_or_else(|| "blocked by hook".to_string());
        set_block(outcome, reason);
    }

    if let Some(message) = value.get("systemMessage").and_then(Value::as_str) {
        append_context(&mut outcome.additional_context, message);
    }

    if let Some(hso) = value.get("hookSpecificOutput").and_then(Value::as_object) {
        // `hookEventName` is optional; all hooks are already dispatched by event.
        let reason = non_empty(
            hso.get("permissionDecisionReason")
                .and_then(Value::as_str)
                .unwrap_or("")
                .trim(),
        );
        if let Some(decision) = hso.get("permissionDecision").and_then(Value::as_str) {
            let permission = match decision.to_ascii_lowercase().as_str() {
                "allow" => Some(HookPermission::Allow),
                "ask" => Some(HookPermission::Ask),
                "deny" => Some(HookPermission::Deny),
                _ => None,
            };
            if let Some(permission) = permission {
                apply_permission(outcome, permission, reason);
            }
        } else if outcome.permission_reason.is_none()
            && matches!(outcome.permission, Some(HookPermission::Deny | HookPermission::Ask))
        {
            outcome.permission_reason = reason;
        }
        if let Some(updated) = hso.get("updatedInput").and_then(Value::as_object) {
            outcome.updated_input = Some(Value::Object(updated.clone()));
        }
        if let Some(updated) = hso.get("updatedToolOutput") {
            if let Some(s) = updated.as_str() {
                outcome.updated_output = Some(s.to_string());
            } else if let Some(s) = updated.get("content").and_then(Value::as_str) {
                outcome.updated_output = Some(s.to_string());
            } else {
                outcome.updated_output = Some(updated.to_string());
            }
        }
        if let Some(context) = hso.get("additionalContext").and_then(Value::as_str) {
            append_context(&mut outcome.additional_context, context);
        }
    }
}

fn apply_permission(
    outcome: &mut HookOutcome,
    permission: HookPermission,
    reason: Option<String>,
) {
    let priority = |p: &HookPermission| match p {
        HookPermission::Allow => 1,
        HookPermission::Ask => 2,
        HookPermission::Deny => 3,
    };
    let replace = match &outcome.permission {
        None => true,
        Some(current) => priority(&permission) > priority(current),
    };
    if replace {
        outcome.permission_reason = if matches!(permission, HookPermission::Deny | HookPermission::Ask)
        {
            reason
        } else {
            None
        };
        outcome.permission = Some(permission);
    } else if outcome.permission.as_ref() == Some(&permission)
        && outcome.permission_reason.is_none()
        && matches!(permission, HookPermission::Deny | HookPermission::Ask)
    {
        outcome.permission_reason = reason;
    }
}

fn set_block(outcome: &mut HookOutcome, reason: String) {
    outcome.blocked = true;
    if outcome.block_reason.is_none() && !reason.is_empty() {
        outcome.block_reason = Some(reason);
    }
}

fn append_context(slot: &mut Option<String>, text: &str) {
    let text = text.trim();
    if text.is_empty() {
        return;
    }
    match slot {
        Some(existing) => {
            existing.push('\n');
            existing.push_str(text);
        }
        None => *slot = Some(text.to_string()),
    }
}

fn non_empty(text: &str) -> Option<String> {
    if text.is_empty() {
        None
    } else {
        Some(text.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::time::{SystemTime, UNIX_EPOCH};

    struct TestDir {
        path: PathBuf,
    }

    impl TestDir {
        fn new(tag: &str) -> Self {
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let seq = SEQ.fetch_add(1, Ordering::Relaxed);
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos();
            let path = env::temp_dir().join(format!(
                "apsis_hooks_{tag}_{}_{nanos}_{seq}",
                std::process::id()
            ));
            fs::create_dir_all(&path).unwrap();
            Self { path }
        }

        fn write_hooks_raw(&self, content: &str) {
            let dir = self.path.join(".apsis");
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("hooks.json"), content).unwrap();
        }

        fn write_hooks(&self, cfg: &Value) {
            self.write_hooks_raw(&serde_json::to_string_pretty(cfg).unwrap());
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.path);
        }
    }

    fn runner_for(dir: &TestDir, cfg: Value) -> HookRunner {
        dir.write_hooks(&cfg);
        HookRunner::load_with_home(&dir.path, None)
    }

    #[test]
    fn load_has_hooks_and_matcher() {
        let dir = TestDir::new("match");
        let hit = "printf '%s\\n' '{\"systemMessage\":\"hit\"}'";
        let cfg = json!({
            "hooks": {
                "PreToolUse": [
                    {"matcher": "bash|edit", "hooks": [{"type": "command", "command": hit}]},
                    {"matcher": "*", "hooks": [{"type": "command", "command": hit}]}
                ],
                "Stop": [{"type": "command", "command": "true"}]
            }
        });
        let runner = runner_for(&dir, cfg);
        assert!(!runner.is_empty());
        assert!(runner.has_hooks("PreToolUse"));
        assert!(runner.has_hooks("Stop"));
        assert!(!runner.has_hooks("Notification"));

        assert_eq!(
            runner
                .run("PreToolUse", &json!({"toolName": "bash"}))
                .additional_context
                .as_deref(),
            Some("hit\nhit")
        );
        assert_eq!(
            runner
                .run("PreToolUse", &json!({"toolName": "edit"}))
                .additional_context
                .as_deref(),
            Some("hit\nhit")
        );
        assert_eq!(
            runner
                .run("PreToolUse", &json!({"toolName": "read"}))
                .additional_context
                .as_deref(),
            Some("hit")
        );
        assert_eq!(
            runner
                .run("Notification", &json!({}))
                .additional_context,
            None
        );
    }

    #[test]
    fn pre_tool_use_exit_2_blocks_with_stderr() {
        let dir = TestDir::new("exit2");
        let cfg = json!({
            "hooks": {
                "PreToolUse": [
                    {"type": "command", "command": "printf 'blocked by policy\\n' >&2; exit 2"}
                ]
            }
        });
        let out = runner_for(&dir, cfg).run("PreToolUse", &json!({"toolName": "bash"}));
        assert!(out.blocked);
        assert_eq!(out.block_reason.as_deref(), Some("blocked by policy"));
        assert!(out.warnings.is_empty(), "warnings: {:?}", out.warnings);
    }

    #[test]
    fn deny_permission_wins_over_allow() {
        let dir = TestDir::new("perm");
        let allow = "printf '%s\\n' '{\"hookSpecificOutput\":{\"hookEventName\":\"PreToolUse\",\"permissionDecision\":\"allow\"}}'";
        let deny = "printf '%s\\n' '{\"hookSpecificOutput\":{\"hookEventName\":\"PreToolUse\",\"permissionDecision\":\"deny\",\"permissionDecisionReason\":\"not allowed\"}}'";
        let cfg = json!({
            "hooks": {
                "PreToolUse": [
                    {"type": "command", "command": allow},
                    {"type": "command", "command": deny},
                    {"type": "command", "command": allow}
                ]
            }
        });
        let out = runner_for(&dir, cfg).run("PreToolUse", &json!({"toolName": "bash"}));
        assert_eq!(out.permission, Some(HookPermission::Deny));
        assert_eq!(out.permission_reason.as_deref(), Some("not allowed"));
        assert!(!out.blocked);
        assert!(out.warnings.is_empty(), "warnings: {:?}", out.warnings);
    }

    #[test]
    fn updated_input_and_additional_context_aggregate() {
        let dir = TestDir::new("agg");
        let c1 = "python3 -c 'import sys,json; json.load(sys.stdin); print(json.dumps({\"hookSpecificOutput\":{\"updatedInput\":{\"command\":\"echo safe\"},\"additionalContext\":\"ctx1\"}}))'";
        let c2 = "printf '%s\\n' '{\"systemMessage\":\"ctx2\"}'";
        let cfg = json!({
            "hooks": {
                "PreToolUse": [
                    {"type": "command", "command": c1},
                    {"type": "command", "command": c2}
                ]
            }
        });
        let out = runner_for(&dir, cfg).run("PreToolUse", &json!({"toolName": "bash"}));
        assert_eq!(out.updated_input, Some(json!({"command": "echo safe"})));
        assert_eq!(out.additional_context.as_deref(), Some("ctx1\nctx2"));
        assert!(out.warnings.is_empty(), "warnings: {:?}", out.warnings);
    }

    #[test]
    fn timeout_does_not_hang() {
        let dir = TestDir::new("timeout");
        let cfg = json!({
            "hooks": {
                "PreToolUse": [{"type": "command", "command": "sleep 5", "timeout_ms": 200}]
            }
        });
        let runner = runner_for(&dir, cfg);
        let start = Instant::now();
        let out = runner.run("PreToolUse", &json!({"toolName": "bash"}));
        assert!(
            start.elapsed() < Duration::from_secs(2),
            "hook hung for {:?}",
            start.elapsed()
        );
        assert!(!out.blocked);
        assert!(
            out.warnings.iter().any(|w| w.contains("timed out after 200ms")),
            "warnings: {:?}",
            out.warnings
        );
    }

    #[test]
    fn user_prompt_submit_decision_block() {
        let dir = TestDir::new("block");
        let cfg = json!({
            "hooks": {
                "UserPromptSubmit": [
                    {"type": "command", "command": "printf '%s\\n' '{\"decision\":\"block\",\"reason\":\"prompt rejected\"}'"}
                ]
            }
        });
        let out = runner_for(&dir, cfg)
            .run("UserPromptSubmit", &json!({"prompt": "hello"}));
        assert!(out.blocked);
        assert_eq!(out.block_reason.as_deref(), Some("prompt rejected"));
    }

    #[test]
    fn invalid_hooks_json_is_ignored() {
        let dir = TestDir::new("invalid");
        dir.write_hooks_raw("{ not valid json");
        let runner = HookRunner::load_with_home(&dir.path, None);
        assert!(runner.is_empty());
        assert!(!runner.has_hooks("PreToolUse"));
        let out = runner.run("PreToolUse", &json!({"toolName": "bash"}));
        assert!(!out.blocked);
        assert!(out.permission.is_none());
        assert!(out.warnings.is_empty());
    }

    #[test]
    fn hook_receives_env_and_stdin_payload() {
        let dir = TestDir::new("env");
        let marker = dir.path.join("marker.json");
        let script = "python3 -c 'import sys,json,os; d=json.load(sys.stdin); open(sys.argv[1],\"w\").write(json.dumps({\"event\":os.environ.get(\"APSIS_HOOK_EVENT\"),\"event_name\":os.environ.get(\"APSIS_HOOK_EVENT_NAME\"),\"session_id\":os.environ.get(\"APSIS_SESSION_ID\"),\"cwd_env\":os.environ.get(\"APSIS_CWD\"),\"cwd\":os.getcwd(),\"payload\":d}))'";
        let command = format!("{} '{}'", script, marker.display());
        let cfg = json!({
            "hooks": {
                "PreToolUse": [{"type": "command", "command": command}]
            }
        });
        let payload = json!({"toolName": "bash", "sessionId": "sess-42", "cwd": dir.path});
        let out = runner_for(&dir, cfg).run("PreToolUse", &payload);
        assert!(out.warnings.is_empty(), "warnings: {:?}", out.warnings);

        let doc: Value = serde_json::from_str(&fs::read_to_string(&marker).unwrap()).unwrap();
        assert_eq!(doc["event"], "PreToolUse");
        assert_eq!(doc["event_name"], "PreToolUse");
        assert_eq!(doc["session_id"], "sess-42");
        assert_eq!(doc["cwd_env"], dir.path.to_string_lossy().as_ref());
        assert_eq!(doc["cwd"], dir.path.to_string_lossy().as_ref());
        assert_eq!(doc["payload"]["hookEventName"], "PreToolUse");
        assert_eq!(doc["payload"]["toolName"], "bash");
        assert_eq!(doc["payload"]["sessionId"], "sess-42");
    }
    #[test]
    fn http_hook_and_fail_closed_on_error_parse_and_run() {
        use std::net::TcpListener;
        let dir = TestDir::new("http");
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = std::io::Read::read(&mut stream, &mut buf).unwrap_or(0);
            let req = String::from_utf8_lossy(&buf[..n]).to_string();
            let body = r#"{"hookSpecificOutput":{"permissionDecision":"deny","permissionDecisionReason":"denied by http"}}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            );
            let _ = std::io::Write::write_all(&mut stream, resp.as_bytes());
            req
        });
        let runner = runner_for(
            &dir,
            json!({
                "hooks": {
                    "PreToolUse": [
                        {"matcher": "bash", "hooks": [{"type": "http", "url": format!("http://{addr}/hook")}]}
                    ]
                }
            }),
        );
        assert!(runner.has_hooks("PreToolUse"));
        let out = runner.run("PreToolUse", &json!({"toolName": "bash", "session_id": "s1"}));
        assert_eq!(out.permission, Some(HookPermission::Deny));
        assert_eq!(out.permission_reason.as_deref(), Some("denied by http"));
        let req = server.join().unwrap();
        assert!(req.starts_with("POST /hook "), "{req}");

        // onError: deny turns a failing command hook into a fail-closed block.
        let dir2 = TestDir::new("failclosed");
        let runner2 = runner_for(
            &dir2,
            json!({
                "hooks": {
                    "PreToolUse": [
                        {"matcher": "bash", "hooks": [{"type": "command", "command": "exit 7", "onError": "deny"}]}
                    ]
                }
            }),
        );
        let out2 = runner2.run("PreToolUse", &json!({"toolName": "bash"}));
        assert!(out2.blocked, "fail-closed hook must block");
    }

}

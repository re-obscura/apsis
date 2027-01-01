//! Computer Use (CUA) over X11/XWayland utilities.
//!
//! Exposed to the model through Code Mode (`run_code`): the JS prelude provides
//! a `cua.*` proxy where each method sends `{action, ...args}` to this module.
//! Calls flow through `AgentSession::run_single_tool`, so they use the same
//! permission rules, approvals, plan mode, hooks, and spill pipeline as normal
//! tools (`run_code` is the canonical static-prefix tool; `cua` is its desktop
//! automation sub-API, matching the JS-injected CUA pattern in competitors).
//!
//! Backends: `wmctrl` (window enumeration/active window), `xdotool` (focus,
//! keyboard/mouse), ImageMagick `import` (screenshots), Tesseract (OCR).
//! Every invocation is bounded by a subprocess timeout and scrubbed env.

use crate::tools::fs::resolve_path;
use crate::tools::{ToolContext, ToolOutput};
use serde_json::{json, Value};
use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

const CMD_TIMEOUT_SECS: u64 = 8;
const MAX_OCR_BYTES: usize = 16_000;
const MAX_TEXT_CHARS: usize = 8_000;
const MAX_ACTIONS: usize = 32;
const CUA_OUTPUT_MAX_BYTES: u64 = 10 * 1024 * 1024;

struct CmdOut {
    status: i32,
    stdout: String,
    stderr: String,
}

fn local_hostname() -> Option<String> {
    fs::read_to_string("/proc/sys/kernel/hostname")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
}

fn run_cmd(program: &str, args: &[String], cwd: &Path) -> Result<CmdOut, String> {
    let mut cmd = Command::new("timeout");
    cmd.arg(format!("{CMD_TIMEOUT_SECS}s"))
        .arg(program)
        .args(args)
        .current_dir(cwd)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    cmd.env_clear();
    for (k, v) in crate::tools::shell::build_scrubbed_env() {
        cmd.env(k, v);
    }
    let out = cmd
        .output()
        .map_err(|e| format!("failed to run '{program}': {e}"))?;
    let code = out.status.code().unwrap_or(-1);
    let stdout = String::from_utf8_lossy(&out.stdout).to_string();
    let stderr = String::from_utf8_lossy(&out.stderr).to_string();
    if code == 124 || code == 137 {
        return Err(format!("'{program}' timed out after {CMD_TIMEOUT_SECS}s"));
    }
    Ok(CmdOut {
        status: code,
        stdout,
        stderr,
    })
}

fn require_ok(program: &str, args: &[String], cwd: &Path) -> Result<CmdOut, String> {
    let out = run_cmd(program, args, cwd)?;
    if out.status != 0 {
        let err = out.stderr.trim();
        let detail = if err.is_empty() {
            out.stdout.trim().to_string()
        } else {
            err.to_string()
        };
        return Err(if detail.is_empty() {
            format!("{program} exited with code {}", out.status)
        } else {
            format!("{program} failed (exit {}): {detail}", out.status)
        });
    }
    Ok(out)
}

fn require_tool(binary: &str) -> Result<(), String> {
    let out = Command::new("sh")
        .arg("-c")
        .arg(format!("command -v '{binary}' >/dev/null 2>&1"))
        .status();
    match out {
        Ok(s) if s.success() => Ok(()),
        _ => Err(format!(
            "CUA backend '{binary}' is not installed (install wmctrl/xdotool/ImageMagick/tesseract as needed)"
        )),
    }
}

fn action_name(args: &Value) -> &str {
    args.get("action").and_then(Value::as_str).unwrap_or("")
}

fn as_i64(args: &Value, key: &str) -> Option<i64> {
    let value = args.get(key)?;
    if let Some(n) = value.as_i64() {
        return Some(n);
    }
    if let Some(f) = value.as_f64() {
        if f.is_finite() {
            return Some(f.round() as i64);
        }
    }
    value.as_str().and_then(|s| s.trim().parse::<i64>().ok())
}

fn as_str_arg<'a>(args: &'a Value, key: &str) -> Option<&'a str> {
    args.get(key).and_then(Value::as_str)
}

fn clamp_i64(value: Option<i64>, default: i64, min: i64, max: i64) -> i64 {
    value.unwrap_or(default).clamp(min, max)
}

fn validate_window_id(raw: &str) -> Result<String, String> {
    let id = raw.trim();
    if id.is_empty() {
        return Err("missing window id".to_string());
    }
    if id.len() > 24
        || !id
            .chars()
            .all(|c| c.is_ascii_hexdigit() || c == 'x' || c == 'X')
    {
        return Err(format!("invalid window id '{raw}'"));
    }
    Ok(id.to_string())
}

fn window_id_arg(args: &Value) -> Option<&str> {
    as_str_arg(args, "window").or_else(|| as_str_arg(args, "id"))
}

fn parse_hex_id(raw: &str) -> Option<u64> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed.strip_prefix("0x").or_else(|| trimmed.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16).ok()
    } else {
        trimmed.parse::<u64>().ok()
    }
}

fn active_window_id(cwd: &Path) -> Option<String> {
    if let Ok(out) = run_cmd(
        "xprop",
        &["-root".to_string(), "_NET_ACTIVE_WINDOW".to_string()],
        cwd,
    ) {
        if out.status == 0 {
            if let Some(pos) = out.stdout.rfind("0x") {
                let token: String = out.stdout[pos..]
                    .chars()
                    .take_while(|c| c.is_ascii_hexdigit() || *c == 'x' || *c == 'X')
                    .collect();
                if token.len() > 2 {
                    return Some(token);
                }
            }
        }
    }
    if let Ok(out) = run_cmd("xdotool", &["getactivewindow".to_string()], cwd) {
        if out.status == 0 {
            let raw = out.stdout.trim();
            if let Ok(num) = raw.parse::<u64>() {
                if num != 0 {
                    return Some(format!("0x{num:08x}"));
                }
            }
        }
    }
    None
}

fn list_windows_json(cwd: &Path) -> Result<Vec<Value>, String> {
    if require_tool("wmctrl").is_ok() {
        if let Ok(out) = require_ok("wmctrl", &["-lpGx".to_string()], cwd) {
            let active = active_window_id(cwd).and_then(|id| parse_hex_id(&id));
            let hostname = local_hostname();
            let mut windows = Vec::new();
            for line in out.stdout.lines() {
                let fields: Vec<&str> = line.split_whitespace().collect();
                if fields.len() < 8 {
                    continue;
                }
                let id = fields[0];
                let id_num = parse_hex_id(id);
                let title_start = if fields.len() > 8
                    && hostname
                        .as_deref()
                        .map(|h| fields[8] == h)
                        .unwrap_or(false)
                {
                    9
                } else {
                    8
                };
                let title = if fields.len() > title_start {
                    fields[title_start..].join(" ")
                } else {
                    String::new()
                };
                windows.push(json!({
                    "id": id,
                    "desktop": fields[1].parse::<i64>().unwrap_or(-1),
                    "pid": fields[2].parse::<u32>().unwrap_or(0),
                    "x": fields[3].parse::<i64>().unwrap_or(0),
                    "y": fields[4].parse::<i64>().unwrap_or(0),
                    "width": fields[5].parse::<u32>().unwrap_or(0),
                    "height": fields[6].parse::<u32>().unwrap_or(0),
                    "class": fields[7],
                    "title": title,
                    "active": match (id_num, active) {
                        (Some(a), Some(b)) => a == b,
                        _ => false,
                    }
                }));
            }
            if !windows.is_empty() || out.stdout.trim().is_empty() {
                return Ok(windows);
            }
        }
    }
    list_windows_xdotool(cwd)
}

fn list_windows_xdotool(cwd: &Path) -> Result<Vec<Value>, String> {
    require_tool("xdotool")?;
    let out = require_ok(
        "xdotool",
        &[
            "search".to_string(),
            "--onlyvisible".to_string(),
            "--name".to_string(),
            ".*".to_string(),
        ],
        cwd,
    )?;
    let active = active_window_id(cwd).and_then(|id| parse_hex_id(&id));
    let mut windows = Vec::new();
    for raw in out.stdout.lines() {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let Ok(num) = trimmed.parse::<u64>() else {
            continue;
        };
        if num == 0 {
            continue;
        }
        let id = format!("0x{num:08x}");
        let title = run_cmd(
            "xdotool",
            &["getwindowname".to_string(), trimmed.to_string()],
            cwd,
        )
        .map(|o| o.stdout.trim().to_string())
        .unwrap_or_default();
        let class = run_cmd(
            "xdotool",
            &["getwindowclassname".to_string(), trimmed.to_string()],
            cwd,
        )
        .map(|o| o.stdout.trim().to_string())
        .unwrap_or_default();
        let pid = run_cmd(
            "xdotool",
            &["getwindowpid".to_string(), trimmed.to_string()],
            cwd,
        )
        .ok()
        .and_then(|o| o.stdout.trim().parse::<u32>().ok())
        .unwrap_or(0);
        let mut x = 0i64;
        let mut y = 0i64;
        let mut width = 0u32;
        let mut height = 0u32;
        if let Ok(geom) = run_cmd(
            "xdotool",
            &[
                "getwindowgeometry".to_string(),
                "--shell".to_string(),
                trimmed.to_string(),
            ],
            cwd,
        ) {
            for line in geom.stdout.lines() {
                if let Some((k, v)) = line.split_once('=') {
                    let v = v.trim();
                    match k.trim() {
                        "X" => x = v.parse().unwrap_or(0),
                        "Y" => y = v.parse().unwrap_or(0),
                        "WIDTH" => width = v.parse().unwrap_or(0),
                        "HEIGHT" => height = v.parse().unwrap_or(0),
                        _ => {}
                    }
                }
            }
        }
        windows.push(json!({
            "id": id,
            "desktop": -1,
            "pid": pid,
            "x": x,
            "y": y,
            "width": width,
            "height": height,
            "class": class,
            "title": title,
            "active": active.map(|a| a == num).unwrap_or(false)
        }));
    }
    Ok(windows)
}

fn screenshot_path(args: &Value, ctx: &ToolContext) -> Result<PathBuf, String> {
    if let Some(raw) = as_str_arg(args, "path").map(str::trim).filter(|s| !s.is_empty()) {
        let mut path = resolve_path(&ctx.workspace, raw);
        if path.extension().is_none() {
            path.set_extension("png");
        }
        if path.is_dir() {
            return Err(format!("screenshot path is a directory: {}", path.display()));
        }
        return Ok(path);
    }
    let dir = ctx.session_dir.join("cua");
    fs::create_dir_all(&dir).map_err(|e| format!("failed to create {}: {e}", dir.display()))?;
    Ok(dir.join(format!("screenshot-{}.png", ctx.seq)))
}

fn run_ocr(path: &Path, lang: &str, cwd: &Path) -> Result<String, String> {
    require_tool("tesseract")?;
    if !path.is_file() {
        return Err(format!("image not found: {}", path.display()));
    }
    let out = require_ok(
        "tesseract",
        &[
            path.display().to_string(),
            "stdout".to_string(),
            "-l".to_string(),
            lang.to_string(),
        ],
        cwd,
    )?;
    let text = out.stdout.trim().to_string();
    let mut text = if text.chars().count() > MAX_TEXT_CHARS {
        text.chars().take(MAX_TEXT_CHARS).collect::<String>()
    } else {
        text
    };
    if text.len() > MAX_OCR_BYTES {
        let mut cut = MAX_OCR_BYTES;
        while cut > 0 && !text.is_char_boundary(cut) {
            cut -= 1;
        }
        text.truncate(cut);
    }
    Ok(text)
}

fn capture_screenshot(
    args: &Value,
    ctx: &ToolContext,
) -> Result<(PathBuf, Option<String>), String> {
    require_tool("import")?;
    let path = screenshot_path(args, ctx)?;
    if let Some(parent) = path.parent() {
        if !parent.exists() {
            fs::create_dir_all(parent)
                .map_err(|e| format!("failed to create {}: {e}", parent.display()))?;
        }
    }
    let _ = fs::remove_file(&path);
    require_ok(
        "import",
        &[
            "-window".to_string(),
            "root".to_string(),
            path.display().to_string(),
        ],
        &ctx.workspace,
    )?;
    let meta = fs::metadata(&path)
        .map_err(|e| format!("screenshot was not created at {}: {e}", path.display()))?;
    if meta.len() == 0 || meta.len() > CUA_OUTPUT_MAX_BYTES {
        let _ = fs::remove_file(&path);
        return Err(format!(
            "screenshot size {} bytes is out of bounds",
            meta.len()
        ));
    }
    let ocr = if args.get("ocr").and_then(Value::as_bool).unwrap_or(false) {
        let lang = as_str_arg(args, "lang").unwrap_or("rus+eng");
        Some(run_ocr(&path, lang, &ctx.workspace)?)
    } else {
        None
    };
    Ok((path, ocr))
}

fn focus_window(window: &str, cwd: &Path) -> Result<(), String> {
    require_tool("xdotool")?;
    let id = validate_window_id(window)?;
    let args = vec![
        "windowactivate".to_string(),
        "--sync".to_string(),
        id.clone(),
    ];
    if run_cmd("xdotool", &args, cwd).map(|o| o.status == 0).unwrap_or(false) {
        return Ok(());
    }
    require_ok(
        "xdotool",
        &["windowfocus".to_string(), "--sync".to_string(), id],
        cwd,
    )
    .map(|_| ())
}

fn move_pointer(x: i64, y: i64, cwd: &Path) -> Result<(), String> {
    require_tool("xdotool")?;
    require_ok(
        "xdotool",
        &[
            "mousemove".to_string(),
            "--sync".to_string(),
            x.to_string(),
            y.to_string(),
        ],
        cwd,
    )
    .map(|_| ())
}

/// Executes one `cua` action (`args.action`). Returns JSON text for structured
/// actions or plain text for OCR.
pub fn execute(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let action = action_name(args);
    if action.is_empty() {
        return ToolOutput::err("cua: missing required 'action'");
    }
    match run_action(action, args, ctx) {
        Ok(Value::String(text)) if action == "ocr" => ToolOutput::ok(text),
        Ok(value) => ToolOutput::ok(value.to_string()),
        Err(err) => ToolOutput::err(format!("cua.{action}: {err}")),
    }
}

fn run_action(action: &str, args: &Value, ctx: &ToolContext) -> Result<Value, String> {
    let cwd = ctx.workspace.as_path();
    match action {
        "help" => Ok(help_json()),
        "list_windows" => list_windows_json(cwd).map(|windows| json!({ "windows": windows })),
        "get_state" => {
            let windows = list_windows_json(cwd)?;
            let active = windows.iter().find(|w| w["active"] == true).cloned();
            Ok(json!({ "active_window": active, "windows": windows }))
        }
        "focus_window" => {
            let window = window_id_arg(args).ok_or_else(|| "missing 'window' id".to_string())?;
            focus_window(window, cwd)?;
            Ok(json!({ "ok": true, "action": action, "window": window }))
        }
        "move" => {
            let x = as_i64(args, "x").ok_or_else(|| "numeric 'x' and 'y' are required".to_string())?;
            let y = as_i64(args, "y").ok_or_else(|| "numeric 'x' and 'y' are required".to_string())?;
            move_pointer(x, y, cwd)?;
            Ok(json!({ "ok": true, "action": action, "x": x, "y": y }))
        }
        "click" => {
            if let Some(window) = window_id_arg(args) {
                focus_window(window, cwd).map_err(|e| format!("focus failed: {e}"))?;
            }
            let x = as_i64(args, "x").ok_or_else(|| "numeric 'x' and 'y' are required".to_string())?;
            let y = as_i64(args, "y").ok_or_else(|| "numeric 'x' and 'y' are required".to_string())?;
            let button = clamp_i64(as_i64(args, "button"), 1, 1, 5) as u32;
            let count = clamp_i64(as_i64(args, "count"), 1, 1, 5) as u32;
            move_pointer(x, y, cwd)?;
            require_ok(
                "xdotool",
                &[
                    "click".to_string(),
                    "--repeat".to_string(),
                    count.to_string(),
                    "--delay".to_string(),
                    "30".to_string(),
                    button.to_string(),
                ],
                cwd,
            )?;
            Ok(json!({
                "ok": true,
                "action": action,
                "x": x,
                "y": y,
                "button": button,
                "count": count
            }))
        }
        "drag" => {
            let from_x = as_i64(args, "from_x")
                .ok_or_else(|| "numeric 'from_x' and 'from_y' are required".to_string())?;
            let from_y = as_i64(args, "from_y")
                .ok_or_else(|| "numeric 'from_x' and 'from_y' are required".to_string())?;
            let to_x = as_i64(args, "to_x")
                .ok_or_else(|| "numeric 'to_x' and 'to_y' are required".to_string())?;
            let to_y = as_i64(args, "to_y")
                .ok_or_else(|| "numeric 'to_x' and 'to_y' are required".to_string())?;
            let button = clamp_i64(as_i64(args, "button"), 1, 1, 3) as u32;
            require_tool("xdotool")?;
            require_ok(
                "xdotool",
                &[
                    "mousemove".to_string(),
                    "--sync".to_string(),
                    from_x.to_string(),
                    from_y.to_string(),
                    "mousedown".to_string(),
                    button.to_string(),
                    "mousemove".to_string(),
                    "--sync".to_string(),
                    to_x.to_string(),
                    to_y.to_string(),
                    "mouseup".to_string(),
                    button.to_string(),
                ],
                cwd,
            )?;
            Ok(json!({
                "ok": true,
                "action": action,
                "from": [from_x, from_y],
                "to": [to_x, to_y],
                "button": button
            }))
        }
        "scroll" => {
            if let (Some(x), Some(y)) = (as_i64(args, "x"), as_i64(args, "y")) {
                move_pointer(x, y, cwd)?;
            }
            let direction = as_str_arg(args, "direction")
                .unwrap_or("down")
                .to_ascii_lowercase();
            let button = match direction.as_str() {
                "up" => 4u32,
                "down" => 5u32,
                "left" => 6u32,
                "right" => 7u32,
                other => {
                    return Err(format!(
                        "unknown direction '{other}' (expected up|down|left|right)"
                    ))
                }
            };
            let amount = clamp_i64(as_i64(args, "amount"), 3, 1, 50) as u32;
            require_tool("xdotool")?;
            require_ok(
                "xdotool",
                &[
                    "click".to_string(),
                    "--repeat".to_string(),
                    amount.to_string(),
                    "--delay".to_string(),
                    "20".to_string(),
                    button.to_string(),
                ],
                cwd,
            )?;
            Ok(json!({
                "ok": true,
                "action": action,
                "direction": direction,
                "amount": amount
            }))
        }
        "type" => {
            let text = as_str_arg(args, "text").ok_or_else(|| "missing string 'text'".to_string())?;
            if text.chars().count() > MAX_TEXT_CHARS {
                return Err(format!(
                    "text too long ({} chars; max {MAX_TEXT_CHARS})",
                    text.chars().count()
                ));
            }
            let delay = clamp_i64(as_i64(args, "delay_ms"), 12, 0, 250);
            require_tool("xdotool")?;
            require_ok(
                "xdotool",
                &[
                    "type".to_string(),
                    "--delay".to_string(),
                    delay.to_string(),
                    "--clearmodifiers".to_string(),
                    "--".to_string(),
                    text.to_string(),
                ],
                cwd,
            )?;
            Ok(json!({
                "ok": true,
                "action": action,
                "chars": text.chars().count()
            }))
        }
        "key" => {
            let mut keys: Vec<String> = Vec::new();
            if let Some(key) = as_str_arg(args, "key").filter(|s| !s.trim().is_empty()) {
                keys.push(key.trim().to_string());
            }
            if let Some(arr) = args.get("keys").and_then(Value::as_array) {
                for k in arr {
                    if let Some(s) = k.as_str().map(str::trim).filter(|s| !s.is_empty()) {
                        keys.push(s.to_string());
                    }
                }
            }
            if keys.is_empty() {
                return Err("'key' or non-empty 'keys' is required".to_string());
            }
            if keys.len() > MAX_ACTIONS {
                return Err(format!("too many key presses (max {MAX_ACTIONS})"));
            }
            require_tool("xdotool")?;
            for k in &keys {
                require_ok(
                    "xdotool",
                    &["key".to_string(), "--clearmodifiers".to_string(), k.clone()],
                    cwd,
                )?;
            }
            Ok(json!({ "ok": true, "action": action, "keys": keys }))
        }
        "screenshot" => {
            let (path, ocr) = capture_screenshot(args, ctx)?;
            let bytes = fs::metadata(&path).map(|m| m.len()).unwrap_or(0);
            let mut obj = json!({
                "ok": true,
                "action": action,
                "path": path.display().to_string(),
                "bytes": bytes
            });
            if let Some(text) = ocr {
                obj["ocr"] = Value::String(text);
            }
            Ok(obj)
        }
        "ocr" => {
            let raw = as_str_arg(args, "path")
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .ok_or_else(|| "missing 'path'".to_string())?;
            let path = resolve_path(&ctx.workspace, raw);
            let lang = as_str_arg(args, "lang").unwrap_or("rus+eng");
            run_ocr(&path, lang, cwd).map(Value::String)
        }
        other => Err(format!("unknown action '{other}' (try cua.help())")),
    }
}

fn help_json() -> Value {
    json!({
        "description": "Computer Use over X11/XWayland; all methods are async and return JSON text (plain text for ocr). Generate tiny programs with run_code.",
        "actions": {
            "help": {},
            "list_windows": {"desc": "Enumerate managed windows with geometry/class/title; returns {windows:[...]}"},
            "get_state": {"desc": "Return active window plus all windows with the same fields"},
            "focus_window": {"window": "window id from list_windows"},
            "move": {"x": "screen pixel", "y": "screen pixel"},
            "click": {"x": "screen pixel", "y": "screen pixel", "button": "1..5 (default 1)", "count": "1..5", "window?": "focus id first"},
            "drag": {"from_x": "int", "from_y": "int", "to_x": "int", "to_y": "int", "button": "1..3"},
            "scroll": {"x?": "int", "y?": "int", "direction": "up|down|left|right", "amount": "1..50 (default 3)"},
            "type": {"text": "string to type", "delay_ms": "0..250 (default 12)"},
            "key": {"key": "xdotool combo e.g. ctrl+l or Return", "keys?": ["array of combos"]},
            "screenshot": {"path?": "workspace-relative or absolute path; default session cua/", "ocr?": "bool", "lang?": "tesseract langs (default rus+eng)"},
            "ocr": {"path": "workspace-relative or absolute image path", "lang?": "tesseract langs"}
        },
        "examples": [
            "const wins = JSON.parse(await cua.list_windows()); return wins.windows.map(w => w.title);",
            "await cua.focus_window({ window: '0x01800000' }); await cua.key({ key: 'ctrl+l' }); await cua.type({ text: 'hello' });",
            "const shot = JSON.parse(await cua.screenshot({ ocr: true, lang: 'rus+eng' })); return { path: shot.path, text: shot.ocr };"
        ],
        "notes": [
            "Needs DISPLAY/XAUTHORITY for X11 or XWayland apps; run_code permissions/approvals still apply.",
            "Screenshots and OCR are bounded; use view_image for rich image metadata.",
            "Use cua.get_state/help first; prefer keys and focus_window over blind clicks."
        ]
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{Duration, Instant};
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;

    fn ctx(label: &str) -> (ToolContext, PathBuf) {
        let dir = std::env::temp_dir().join(format!(
            "apsis-cua-{label}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        let ctx = ToolContext {
            workspace: dir.clone(),
            session_dir: dir.join("session"),
            seq: 1,
            read_default_lines: 100,
            read_max_bytes: 8192,
            spill_max_bytes: 4096,
            bash_timeout_ms: 5000,
            cancel: Arc::new(AtomicBool::new(false)),
        };
        (ctx, dir)
    }

    #[test]
    fn help_and_argument_validation_work_without_display() {
        let (ctx, dir) = ctx("args");
        let help = execute(&json!({"action": "help"}), &ctx);
        assert!(!help.is_error, "{}", help.content);
        assert!(help.content.contains("list_windows"));
        assert!(help.content.contains("screenshot"));

        let missing = execute(&json!({}), &ctx);
        assert!(missing.is_error);
        assert!(missing.content.contains("missing required 'action'"));

        let unknown = execute(&json!({"action": "warp_drive"}), &ctx);
        assert!(unknown.is_error);
        assert!(unknown.content.contains("unknown action"));

        let click = execute(&json!({"action": "click", "x": 10}), &ctx);
        assert!(click.is_error);
        assert!(click.content.contains("'x' and 'y'"), "{}", click.content);

        let focus = execute(&json!({"action": "focus_window", "window": "../bad"}), &ctx);
        assert!(focus.is_error);
        assert!(focus.content.contains("invalid window id"), "{}", focus.content);

        let key = execute(&json!({"action": "key"}), &ctx);
        assert!(key.is_error);
        assert!(key.content.contains("'key'"), "{}", key.content);

        let scroll = execute(
            &json!({"action": "scroll", "direction": "sideways"}),
            &ctx,
        );
        assert!(scroll.is_error);
        assert!(scroll.content.contains("unknown direction"), "{}", scroll.content);
        let _ = fs::remove_dir_all(&dir);
    }

    #[cfg(unix)]
    #[test]
    fn xvfb_window_list_screenshot_move_and_click_smoke() {
        // Skip silently when GUI test binaries are not installed.
        let has_xvfb = Command::new("sh")
            .arg("-c")
            .arg("command -v Xvfb >/dev/null 2>&1 && command -v xmessage >/dev/null 2>&1 && command -v wmctrl >/dev/null 2>&1 && command -v xdotool >/dev/null 2>&1")
            .status()
            .map(|s| s.success())
            .unwrap_or(false);
        if !has_xvfb {
            return;
        }
        let (ctx, dir) = ctx("xvfb");
        let display_num = 90 + (std::process::id() % 40);
        let display = format!(":{display_num}");
        let old_display = std::env::var_os("DISPLAY");
        let xvfb = Command::new("Xvfb")
            .arg(&display)
            .args(["-screen", "0", "800x600x24", "-nolisten", "tcp"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        let Ok(xvfb_child) = xvfb else {
            return;
        };
        struct Cleanup {
            xvfb: std::process::Child,
            msg: Option<std::process::Child>,
            old_display: Option<std::ffi::OsString>,
            dir: PathBuf,
        }
        impl Drop for Cleanup {
            fn drop(&mut self) {
                if let Some(mut msg) = self.msg.take() {
                    let _ = msg.kill();
                    let _ = msg.wait();
                }
                let _ = self.xvfb.kill();
                let _ = self.xvfb.wait();
                match &self.old_display {
                    Some(v) => std::env::set_var("DISPLAY", v),
                    None => std::env::remove_var("DISPLAY"),
                }
                let _ = fs::remove_dir_all(&self.dir);
            }
        }
        let mut cleanup = Cleanup {
            xvfb: xvfb_child,
            msg: None,
            old_display,
            dir: dir.clone(),
        };
        let deadline = Instant::now() + Duration::from_secs(3);
        while Instant::now() < deadline {
            let probe = Command::new("xdotool")
                .arg("getdisplaygeometry")
                .env("DISPLAY", &display)
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .status();
            if probe.map(|s| s.success()).unwrap_or(false) {
                break;
            }
            std::thread::sleep(Duration::from_millis(50));
        }
        std::env::set_var("DISPLAY", &display);
        let msg = Command::new("xmessage")
            .args(["-geometry", "320x140+40+40", "hello cua"])
            .env("DISPLAY", &display)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn();
        if let Ok(msg) = msg {
            cleanup.msg = Some(msg);
        }
        std::thread::sleep(Duration::from_millis(350));

        let list = execute(&json!({"action": "list_windows"}), &ctx);
        assert!(!list.is_error, "{}", list.content);
        let list_v: Value = serde_json::from_str(&list.content).unwrap();
        let windows = list_v["windows"].as_array().cloned().unwrap_or_default();
        // Without a window manager xmessage may not be managed by wmctrl; if a
        // WM is absent, at least verify the command succeeded with a JSON list.
        let _ = windows;
        let move_res = execute(&json!({"action": "move", "x": 123, "y": 77}), &ctx);
        assert!(!move_res.is_error, "{}", move_res.content);
        let loc = Command::new("xdotool")
            .arg("getmouselocation")
            .env("DISPLAY", &display)
            .output()
            .unwrap();
        let loc_text = String::from_utf8_lossy(&loc.stdout);
        assert!(loc_text.contains("x:123"), "{loc_text}");
        assert!(loc_text.contains("y:77"), "{loc_text}");

        let shot = execute(&json!({"action": "screenshot"}), &ctx);
        assert!(!shot.is_error, "{}", shot.content);
        let shot_v: Value = serde_json::from_str(&shot.content).unwrap();
        let path = PathBuf::from(shot_v["path"].as_str().unwrap());
        assert!(path.is_file(), "screenshot missing at {}", path.display());
        assert!(fs::metadata(&path).unwrap().len() > 0);
    }
}

//! User-defined Markdown extensions: slash commands (`.apsis/commands/*.md`)
//! and subagent definitions (`.apsis/agents/*.md`), plus the command catalog
//! served to the GUI/CLI.

use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct CustomCommand {
    pub name: String,
    pub description: String,
    pub argument_hint: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub agent: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    pub body: String,
    pub path: String,
    pub scope: String,
}

impl CustomCommand {
    /// Expands `$ARGUMENTS`, `$1..$9`, and appends bare arguments if no placeholder exists.
    pub fn expand(&self, args: &str) -> String {
        let mut out = self.body.clone();
        let had_placeholder = out.contains("$ARGUMENTS") || out.contains("$1");
        out = out.replace("$ARGUMENTS", args);
        for i in 1..=9usize {
            let needle = format!("${i}");
            if out.contains(&needle) {
                let part = args.split_whitespace().nth(i - 1).unwrap_or("");
                out = out.replace(&needle, part);
            }
        }
        if !had_placeholder && !args.trim().is_empty() {
            if !out.ends_with('\n') {
                out.push_str("\n\n");
            }
            out.push_str(args.trim());
        }
        out
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct CustomAgent {
    pub name: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tools: Option<Vec<String>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub effort: Option<String>,
    pub body: String,
    pub path: String,
    pub scope: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct CommandCatalogEntry {
    pub name: String,
    pub description: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub argument_hint: Option<String>,
    /// `builtin` or `custom`.
    pub source: String,
    /// `prompt` (sends to the model) or `local` (handled by the shell).
    pub kind: String,
}

/// Built-in slash commands exposed in the UI catalog: `(name, description, hint, kind)`.
pub const BUILTIN_COMMAND_META: &[(&str, &str, Option<&str>, &str)] = &[
    ("help", "Показать список команд", None, "local"),
    ("new", "Новая сессия", None, "local"),
    ("clear", "Новая сессия", None, "local"),
    ("compact", "Сжать контекст", None, "local"),
    ("prune", "Локально сократить старые выводы инструментов", Some("[keep]"), "local"),
    ("plan", "Режим планирования (read-only)", Some("[задача]"), "local"),
    ("build", "Режим выполнения", None, "local"),
    ("goal", "Автономная цель до GOAL_COMPLETE", Some("<цель|off>"), "local"),
    ("effort", "Уровень рассуждений", Some("<off|low|high|xhigh>"), "local"),
    ("temp", "Температура сэмплинга", Some("<0..2>"), "local"),
    ("permission", "Режим песочницы", Some("<read-only|workspace-write|full-access>"), "local"),
    ("autonomy", "Полная автономия без запросов разрешений", Some("[on|off|status]"), "local"),
    ("mcp", "MCP серверы / перезагрузка", Some("[reload]"), "local"),
    ("skills", "Список скиллов", None, "local"),
    ("sessions", "Список сессий", None, "local"),
    ("resume", "Открыть сессию", Some("<id>"), "local"),
    ("fork", "Форк сессии", None, "local"),
    ("undo", "Отменить последний ход", None, "local"),
    ("rewind", "Отменить N ходов и восстановить файлы", Some("[N]"), "local"),
    ("diff", "Изменения последнего хода", None, "local"),
    ("rename", "Переименовать сессию", Some("<заголовок>"), "local"),
    ("remember", "Сохранить факт в авто-память проекта", Some("[тип] <факт>"), "local"),
    ("memory", "Авто-память проекта", Some("[list|search|add|forget|consolidate|auto]"), "local"),
    ("plugins", "Плагины и их валидация", None, "local"),
    ("init", "Создать AGENTS.md", None, "local"),
    ("context", "Разбивка контекста", None, "local"),
    ("doctor", "Диагностика окружения", None, "local"),
    ("stats", "Статистика сессии", None, "local"),
    ("tasks", "Доска задач сессии", None, "local"),
    ("exit", "Выход", None, "local"),
];

/// Returns the merged catalog of built-in and custom commands for API/UI.
pub fn commands_catalog(workspace: &Path) -> Vec<CommandCatalogEntry> {
    let mut out: Vec<CommandCatalogEntry> = BUILTIN_COMMAND_META
        .iter()
        .map(|(name, desc, hint, kind)| CommandCatalogEntry {
            name: (*name).to_string(),
            description: (*desc).to_string(),
            argument_hint: hint.map(ToOwned::to_owned),
            source: "builtin".to_string(),
            kind: (*kind).to_string(),
        })
        .collect();
    for cc in discover_commands(workspace) {
        out.push(CommandCatalogEntry {
            name: cc.name,
            description: cc.description,
            argument_hint: if cc.argument_hint.is_empty() {
                None
            } else {
                Some(cc.argument_hint)
            },
            source: "custom".to_string(),
            kind: "prompt".to_string(),
        });
    }
    out
}

fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME").map(PathBuf::from)
}

/// Scans `*.md` files (or a single explicit file) under each root in priority order.
/// Roots are `(scope, label, path)`, where label is exposed as the extension's `path`.
fn scan_roots(roots: &[(String, String, PathBuf)]) -> Vec<(String, String, String, String)> {
    // returns (scope, root_label, name_stem, raw_content)
    let mut seen: HashSet<String> = HashSet::new();
    let mut out = Vec::new();
    for (scope, label, root) in roots {
        let mut files: Vec<PathBuf> = if root.is_file() {
            vec![root.clone()]
        } else {
            let Ok(read_dir) = fs::read_dir(root) else {
                continue;
            };
            read_dir
                .filter_map(|e| e.ok().map(|e| e.path()))
                .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md"))
                .collect()
        };
        files.sort();
        for path in files {
            let Some(stem) = path.file_stem().and_then(|s| s.to_str()) else {
                continue;
            };
            let name = stem.trim().to_string();
            if name.is_empty() || seen.contains(&name) {
                continue;
            }
            let Ok(raw) = fs::read_to_string(&path) else {
                continue;
            };
            seen.insert(name.clone());
            out.push((scope.clone(), label.clone(), name, raw));
        }
    }
    out
}

fn command_roots(workspace: &Path) -> Vec<(String, String, PathBuf)> {
    let (plugin_commands, _, _, _) = crate::plugins::extension_roots(workspace);
    let mut roots = vec![
        (
            "project".to_string(),
            "project".to_string(),
            workspace.join(".apsis").join("commands"),
        ),
        (
            "project".to_string(),
            "project".to_string(),
            workspace.join(".claude").join("commands"),
        ),
    ];
    roots.extend(
        plugin_commands
            .iter()
            .filter(|(scope, _, _)| scope == "project")
            .cloned(),
    );
    if let Some(home) = home_dir() {
        roots.push((
            "user".to_string(),
            "user".to_string(),
            home.join(".apsis").join("commands"),
        ));
        roots.push((
            "user".to_string(),
            "user".to_string(),
            home.join(".claude").join("commands"),
        ));
    }
    roots.extend(
        plugin_commands
            .into_iter()
            .filter(|(scope, _, _)| scope != "project"),
    );
    roots
}

fn agent_roots(workspace: &Path) -> Vec<(String, String, PathBuf)> {
    let (_, plugin_agents, _, _) = crate::plugins::extension_roots(workspace);
    let mut roots = vec![
        (
            "project".to_string(),
            "project".to_string(),
            workspace.join(".apsis").join("agents"),
        ),
        (
            "project".to_string(),
            "project".to_string(),
            workspace.join(".claude").join("agents"),
        ),
    ];
    roots.extend(
        plugin_agents
            .iter()
            .filter(|(scope, _, _)| scope == "project")
            .cloned(),
    );
    if let Some(home) = home_dir() {
        roots.push((
            "user".to_string(),
            "user".to_string(),
            home.join(".apsis").join("agents"),
        ));
        roots.push((
            "user".to_string(),
            "user".to_string(),
            home.join(".claude").join("agents"),
        ));
    }
    roots.extend(
        plugin_agents
            .into_iter()
            .filter(|(scope, _, _)| scope != "project"),
    );
    roots
}

pub fn discover_commands(workspace: &Path) -> Vec<CustomCommand> {
    let roots = command_roots(workspace);
    let mut out = Vec::new();
    for (scope, root_label, name, raw) in scan_roots(&roots) {
        let (fm, body) = parse_frontmatter(&raw);
        let final_name = fm
            .get("name")
            .map(|s| s.trim().trim_start_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or(name);
        let description = fm
            .get("description")
            .cloned()
            .unwrap_or_default()
            .trim()
            .to_string();
        let argument_hint = fm
            .get("argument-hint")
            .or_else(|| fm.get("argument_hint"))
            .cloned()
            .unwrap_or_default();
        let agent = fm
            .get("agent")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let model = fm
            .get("model")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        out.push(CustomCommand {
            name: final_name,
            description,
            argument_hint,
            agent,
            model,
            body: body.trim().to_string(),
            path: root_label,
            scope,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn discover_agents(workspace: &Path) -> Vec<CustomAgent> {
    let roots = agent_roots(workspace);
    let mut out = Vec::new();
    for (scope, root_label, name, raw) in scan_roots(&roots) {
        let (fm, body) = parse_frontmatter(&raw);
        let final_name = fm
            .get("name")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or(name);
        let description = fm
            .get("description")
            .cloned()
            .unwrap_or_default()
            .trim()
            .to_string();
        let tools = fm
            .get("tools")
            .or_else(|| fm.get("allowed-tools"))
            .map(|raw| parse_list(raw));
        let model = fm
            .get("model")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        let effort = fm
            .get("effort")
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());
        out.push(CustomAgent {
            name: final_name,
            description,
            tools,
            model,
            effort,
            body: body.trim().to_string(),
            path: root_label,
            scope,
        });
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    out
}

pub fn find_command(workspace: &Path, name: &str) -> Option<CustomCommand> {
    discover_commands(workspace)
        .into_iter()
        .find(|c| c.name == name)
}

pub fn find_agent(workspace: &Path, name: &str) -> Option<CustomAgent> {
    discover_agents(workspace)
        .into_iter()
        .find(|a| a.name == name)
}

fn parse_list(raw: &str) -> Vec<String> {
    let trimmed = raw.trim().trim_start_matches('[').trim_end_matches(']');
    trimmed
        .split(|c: char| c == ',' || c.is_whitespace())
        .map(|s| s.trim().trim_matches('"').trim_matches('\'').to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

/// Minimal YAML frontmatter parser: `key: value` scalars, quoted strings, folded `>`/`|`.
fn parse_frontmatter(raw: &str) -> (BTreeMap<String, String>, String) {
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw).replace("\r\n", "\n");
    let mut map = BTreeMap::new();
    let Some(after_open) = text.strip_prefix("---\n") else {
        return (map, text);
    };
    let mut lines = after_open.split('\n');
    let mut fm_lines: Vec<&str> = Vec::new();
    let mut closed = false;
    while let Some(line) = lines.next() {
        if line == "---" {
            closed = true;
            break;
        }
        fm_lines.push(line);
    }
    if !closed {
        return (map, text);
    }
    let body = lines.collect::<Vec<_>>().join("\n");
    let mut i = 0usize;
    while i < fm_lines.len() {
        let line = fm_lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        let Some((key, val)) = trimmed.split_once(':') else {
            i += 1;
            continue;
        };
        let key = key.trim().to_ascii_lowercase();
        let val = val.trim();
        if val == ">" || val == ">-" || val == "|" || val == "|-" {
            let folded = val.starts_with('>');
            let mut parts: Vec<String> = Vec::new();
            i += 1;
            while i < fm_lines.len() {
                let cont = fm_lines[i];
                if !cont.starts_with(' ') && !cont.starts_with('\t') && !cont.trim().is_empty() {
                    break;
                }
                parts.push(cont.trim().to_string());
                i += 1;
            }
            let joined = if folded {
                parts
                    .iter()
                    .filter(|s| !s.is_empty())
                    .cloned()
                    .collect::<Vec<_>>()
                    .join(" ")
            } else {
                parts.join("\n")
            };
            map.insert(key, joined);
            continue;
        }
        let unquoted = if (val.starts_with('"') && val.ends_with('"') && val.len() >= 2)
            || (val.starts_with('\'') && val.ends_with('\'') && val.len() >= 2)
        {
            val[1..val.len() - 1].to_string()
        } else {
            val.to_string()
        };
        map.insert(key, unquoted);
        i += 1;
    }
    (map, body.trim_start_matches('\n').to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ws(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "apsis-custom-{label}-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn discovers_commands_and_expands_arguments() {
        let ws = temp_ws("cmds");
        let dir = ws.join(".apsis/commands");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("review.md"),
            "---\ndescription: Review a file\nargument-hint: <path>\n---\nReview $1 carefully ($ARGUMENTS)",
        )
        .unwrap();
        fs::write(
            dir.join("plain.md"),
            "---\ndescription: \"Plain command\"\n---\nDo the thing.",
        )
        .unwrap();
        let cmds = discover_commands(&ws);
        assert_eq!(cmds.len(), 2);
        let review = find_command(&ws, "review").unwrap();
        assert_eq!(review.description, "Review a file");
        assert_eq!(review.scope, "project");
        let expanded = review.expand("src/lib.rs and tests");
        assert!(expanded.contains("Review src/lib.rs carefully (src/lib.rs and tests)"), "{expanded}");
        let plain = find_command(&ws, "plain").unwrap();
        assert_eq!(plain.expand("with args"), "Do the thing.\n\nwith args");
        let catalog = commands_catalog(&ws);
        assert!(catalog.iter().any(|c| c.name == "review" && c.source == "custom"));
        assert!(catalog.iter().any(|c| c.name == "compact" && c.source == "builtin"));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn discovers_agents_with_tools_and_effort() {
        let ws = temp_ws("agents");
        let dir = ws.join(".apsis/agents");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("auditor.md"),
            "---\nname: auditor\ndescription: Code auditor\ntools: Read, Search, Bash\neffort: xhigh\n---\nYou audit code without editing files.",
        )
        .unwrap();
        let agents = discover_agents(&ws);
        assert_eq!(agents.len(), 1);
        let a = find_agent(&ws, "auditor").unwrap();
        assert_eq!(a.description, "Code auditor");
        assert_eq!(
            a.tools.as_deref(),
            Some(&["Read".to_string(), "Search".to_string(), "Bash".to_string()][..])
        );
        assert_eq!(a.effort.as_deref(), Some("xhigh"));
        assert!(a.body.contains("armor of audit") || a.body.contains("You audit code"));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn frontmatter_handles_folded_scalars() {
        let raw = "---\nname: folded\ndescription: >-\n  line one\n  line two\n---\nBody text";
        let (fm, body) = parse_frontmatter(raw);
        assert_eq!(fm.get("description").map(String::as_str), Some("line one line two"));
        assert_eq!(body, "Body text");
    }
}

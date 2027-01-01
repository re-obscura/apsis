//! Unified plugin manifests for Apsis.
//!
//! A plugin is a directory under `<workspace>/.apsis/plugins/<name>/`,
//! `<workspace>/.claude/plugins/<name>/`, `~/.apsis/plugins/<name>/` or
//! `~/.claude/plugins/<name>/`. A manifest lives at `plugin.json`,
//! `.apsis-plugin.json` or `.claude-plugin/plugin.json` and wires existing
//! extension mechanisms together:
//!
//! ```json
//! {
//!   "name": "team-pack",
//!   "version": "1.0.0",
//!   "description": "Team commands, skills, hooks and MCP servers",
//!   "commands": ["commands"],
//!   "agents": ["agents"],
//!   "skills": ["skills"],
//!   "hooks": "hooks.json",
//!   "mcp": ".mcp.json",
//!   "instructions": ["instructions.md"]
//! }
//! ```
//!
//! Missing component fields fall back to conventional paths (`commands/`,
//! `agents/`, `skills/`, `hooks.json`, `.mcp.json`, `instructions.md`) when
//! present. Explicit paths must stay inside the plugin directory. Violations
//! and missing paths are reported as validation issues instead of panicking.

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::HashSet;
use std::env;
use std::fs;
use std::path::{Component, Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct PluginIssue {
    pub path: String,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct PluginInfo {
    pub name: String,
    pub version: Option<String>,
    pub description: String,
    pub author: Option<String>,
    pub scope: String,
    pub root: String,
    pub manifest: String,
    pub commands: usize,
    pub agents: usize,
    pub skills: usize,
    pub hooks: usize,
    pub mcp_servers: usize,
    pub instructions: usize,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub errors: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Plugin {
    pub name: String,
    pub version: Option<String>,
    pub description: String,
    pub author: Option<String>,
    pub scope: String,
    pub root: PathBuf,
    pub manifest_path: PathBuf,
    pub commands: Vec<PathBuf>,
    pub agents: Vec<PathBuf>,
    pub skills: Vec<PathBuf>,
    pub hook_files: Vec<PathBuf>,
    pub inline_hooks: Vec<Value>,
    pub mcp_files: Vec<PathBuf>,
    pub inline_mcp: Vec<Value>,
    pub instructions: Vec<PathBuf>,
    pub errors: Vec<String>,
}

#[derive(Debug, Clone, Default)]
pub struct PluginDiscovery {
    pub plugins: Vec<Plugin>,
    pub errors: Vec<PluginIssue>,
}

#[derive(Debug, Deserialize)]
#[serde(untagged)]
enum OneOrMany {
    One(String),
    Many(Vec<String>),
}

impl OneOrMany {
    fn into_vec(self) -> Vec<String> {
        match self {
            OneOrMany::One(s) => vec![s],
            OneOrMany::Many(v) => v,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
struct RawManifest {
    name: Option<String>,
    version: Option<Value>,
    description: Option<String>,
    author: Option<Value>,
    commands: Option<OneOrMany>,
    agents: Option<OneOrMany>,
    skills: Option<OneOrMany>,
    hooks: Option<Value>,
    mcp: Option<Value>,
    #[serde(rename = "mcpServers")]
    mcp_servers: Option<Value>,
    instructions: Option<OneOrMany>,
}

#[derive(Debug, Clone, Serialize)]
pub struct MarketplaceEntry {
    pub name: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub version: Option<String>,
    pub description: String,
    pub source: String,
    /// `project` or `user` catalog scope.
    pub scope: String,
}

/// Loads local plugin marketplace catalogs (`~/.apsis/marketplace.json` and
/// `<workspace>/.apsis/marketplace.json`). Format: `{"plugins": [...]}` or a
/// bare array of entries with `name` and `source`/`path`/`url`.
pub fn marketplace_entries(workspace: &Path) -> Vec<MarketplaceEntry> {
    let mut paths: Vec<(String, PathBuf)> = Vec::new();
    if let Some(home) = env::var_os("HOME") {
        paths.push((
            "user".to_string(),
            PathBuf::from(home).join(".apsis").join("marketplace.json"),
        ));
    }
    paths.push((
        "project".to_string(),
        workspace.join(".apsis").join("marketplace.json"),
    ));
    let mut by_name: std::collections::BTreeMap<String, MarketplaceEntry> =
        std::collections::BTreeMap::new();
    for (scope, path) in paths {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(value) = serde_json::from_str::<Value>(&raw) else {
            continue;
        };
        let items: Vec<&Value> = if let Some(arr) = value.as_array() {
            arr.iter().collect()
        } else if let Some(arr) = value.get("plugins").and_then(Value::as_array) {
            arr.iter().collect()
        } else {
            continue;
        };
        for item in items {
            let Some(name) = item
                .get("name")
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                continue;
            };
            let source = item
                .get("source")
                .or_else(|| item.get("path"))
                .or_else(|| item.get("url"))
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let Some(source) = source else {
                continue;
            };
            by_name.insert(
                name.to_string(),
                MarketplaceEntry {
                    name: name.to_string(),
                    version: item
                        .get("version")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    description: item
                        .get("description")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim()
                        .to_string(),
                    source: source.to_string(),
                    scope: scope.clone(),
                },
            );
        }
    }
    by_name.into_values().collect()
}

#[derive(Debug, Clone, Serialize)]
pub struct PluginActionResult {
    pub ok: bool,
    pub name: String,
    pub path: String,
    pub message: String,
}

fn safe_plugin_dir_name(raw: &str) -> Result<String, String> {
    let name = raw.trim();
    if name.is_empty()
        || name == "."
        || name == ".."
        || name.len() > 96
        || !name
            .chars()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-'))
    {
        return Err(format!(
            "invalid plugin name '{raw}' (use letters, digits, '.', '_' or '-')"
        ));
    }
    Ok(name.to_string())
}

fn inspect_plugin_root(root: &Path) -> Result<(String, String), String> {
    let manifest_path = find_manifest(root)
        .ok_or_else(|| format!("no plugin manifest in {}", root.display()))?;
    let raw = fs::read_to_string(&manifest_path)
        .map_err(|e| format!("cannot read {}: {e}", manifest_path.display()))?;
    let mut manifest: RawManifest =
        serde_json::from_str(&raw).map_err(|e| format!("invalid plugin manifest JSON: {e}"))?;
    let fallback = root
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("plugin")
        .to_string();
    let name = manifest
        .name
        .take()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .unwrap_or(fallback);
    let mut plugin = Plugin {
        name: name.clone(),
        version: manifest.version.take().map(value_to_string),
        description: manifest
            .description
            .take()
            .unwrap_or_default()
            .trim()
            .to_string(),
        author: manifest.author.take().and_then(parse_author),
        scope: "project".to_string(),
        root: root.to_path_buf(),
        manifest_path,
        commands: Vec::new(),
        agents: Vec::new(),
        skills: Vec::new(),
        hook_files: Vec::new(),
        inline_hooks: Vec::new(),
        mcp_files: Vec::new(),
        inline_mcp: Vec::new(),
        instructions: Vec::new(),
        errors: Vec::new(),
    };
    resolve_manifest_components(&mut plugin, manifest);
    if !plugin.errors.is_empty() {
        return Err(plugin.errors.join("; "));
    }
    Ok((plugin.name, plugin.description))
}

fn copy_plugin_tree(src: &Path, dst: &Path) -> Result<(), String> {
    fs::create_dir_all(dst).map_err(|e| format!("cannot create {}: {e}", dst.display()))?;
    let rd = fs::read_dir(src).map_err(|e| format!("cannot read {}: {e}", src.display()))?;
    for entry in rd {
        let entry = entry.map_err(|e| e.to_string())?;
        let name = entry.file_name();
        let name_str = name.to_string_lossy();
        if matches!(
            name_str.as_ref(),
            ".git" | "target" | "node_modules" | "__pycache__" | ".DS_Store"
        ) {
            continue;
        }
        let path = entry.path();
        let meta = fs::symlink_metadata(&path).map_err(|e| e.to_string())?;
        let out = dst.join(&name);
        if meta.file_type().is_symlink() {
            continue;
        }
        if meta.is_dir() {
            copy_plugin_tree(&path, &out)?;
        } else if meta.is_file() {
            fs::copy(&path, &out)
                .map_err(|e| format!("cannot copy {}: {e}", path.display()))?;
        }
    }
    Ok(())
}

fn looks_like_git_source(source: &str) -> bool {
    source.starts_with("http://")
        || source.starts_with("https://")
        || source.starts_with("ssh://")
        || source.starts_with("git@")
        || source.ends_with(".git")
}

struct TempGuard(PathBuf);
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

/// Installs a plugin from a local directory or git URL (or a marketplace entry
/// name) into `<workspace>/.apsis/plugins/<name>/`.
pub fn install_plugin(
    workspace: &Path,
    source: &str,
    name_override: Option<&str>,
    force: bool,
) -> Result<PluginActionResult, String> {
    let source = source.trim();
    if source.is_empty() {
        return Err("missing plugin source".to_string());
    }
    let resolved = marketplace_entries(workspace)
        .into_iter()
        .find(|e| e.name == source)
        .map(|e| e.source)
        .unwrap_or_else(|| source.to_string());
    let plugins_root = workspace.join(".apsis").join("plugins");
    fs::create_dir_all(&plugins_root)
        .map_err(|e| format!("cannot create {}: {e}", plugins_root.display()))?;
    let stamp = format!(
        "{}-{}",
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0)
    );
    let mut temp_guard: Option<TempGuard> = None;
    let source_dir = if looks_like_git_source(&resolved) {
        let clone_dir = plugins_root.join(format!(".clone-{stamp}"));
        let status = std::process::Command::new("git")
            .arg("clone")
            .arg("--depth")
            .arg("1")
            .arg(&resolved)
            .arg(&clone_dir)
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::piped())
            .output()
            .map_err(|e| format!("failed to run git clone: {e}"))?;
        if !status.status.success() {
            let err = String::from_utf8_lossy(&status.stderr);
            let _ = fs::remove_dir_all(&clone_dir);
            return Err(format!("git clone failed: {}", err.trim()));
        }
        temp_guard = Some(TempGuard(clone_dir.clone()));
        clone_dir
    } else {
        let candidate = Path::new(&resolved);
        let path = if candidate.is_absolute() {
            candidate.to_path_buf()
        } else if workspace.join(candidate).is_dir() {
            workspace.join(candidate)
        } else if candidate.is_dir() {
            candidate.to_path_buf()
        } else if let Some(stripped) = resolved.strip_prefix("file://") {
            PathBuf::from(stripped)
        } else {
            return Err(format!(
                "plugin source not found: '{resolved}' (expected a directory, git URL, or marketplace entry name)"
            ));
        };
        if !path.is_dir() {
            return Err(format!("plugin source is not a directory: {}", path.display()));
        }
        path
    };
    let (manifest_name, description) = inspect_plugin_root(&source_dir)?;
    let target_name = safe_plugin_dir_name(name_override.unwrap_or(&manifest_name))?;
    let target = plugins_root.join(&target_name);
    if target.exists() && !force {
        return Err(format!(
            "plugin '{}' is already installed at {} (use --force to replace)",
            target_name,
            target.display()
        ));
    }
    let staging = plugins_root.join(format!(".install-{}-{stamp}", target_name));
    if let Err(err) = copy_plugin_tree(&source_dir, &staging) {
        let _ = fs::remove_dir_all(&staging);
        return Err(err);
    }
    if target.exists() {
        if let Err(err) = fs::remove_dir_all(&target) {
            let _ = fs::remove_dir_all(&staging);
            return Err(format!("cannot replace {}: {err}", target.display()));
        }
    }
    if let Err(err) = fs::rename(&staging, &target) {
        let _ = fs::remove_dir_all(&staging);
        return Err(format!("cannot install to {}: {err}", target.display()));
    }
    drop(temp_guard);
    let desc = if description.is_empty() {
        String::new()
    } else {
        format!(" — {description}")
    };
    Ok(PluginActionResult {
        ok: true,
        name: manifest_name,
        path: target.display().to_string(),
        message: format!("Installed plugin '{}' -> {}{desc}", target_name, target.display()),
    })
}

/// Removes a project plugin by manifest name or directory name.
pub fn remove_plugin(workspace: &Path, name: &str) -> Result<PluginActionResult, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("missing plugin name".to_string());
    }
    let plugins_root = workspace.join(".apsis").join("plugins");
    let Ok(rd) = fs::read_dir(&plugins_root) else {
        return Err(format!("no project plugins directory at {}", plugins_root.display()));
    };
    let mut dirs: Vec<PathBuf> = rd
        .filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_dir())
        .collect();
    dirs.sort();
    for dir in dirs {
        let Some(dir_name) = dir.file_name().and_then(|s| s.to_str()) else {
            continue;
        };
        if dir_name.starts_with('.') {
            continue;
        }
        let manifest_name = find_manifest(&dir).and_then(|mp| {
            fs::read_to_string(mp)
                .ok()
                .and_then(|raw| serde_json::from_str::<RawManifest>(&raw).ok())
                .and_then(|m| m.name)
        });
        let matches = dir_name == name
            || manifest_name
                .as_deref()
                .map(|n| n.trim() == name)
                .unwrap_or(false);
        if matches {
            fs::remove_dir_all(&dir)
                .map_err(|e| format!("cannot remove {}: {e}", dir.display()))?;
            return Ok(PluginActionResult {
                ok: true,
                name: name.to_string(),
                path: dir.display().to_string(),
                message: format!("Removed plugin '{}' ({})", name, dir.display()),
            });
        }
    }
    Err(format!("plugin '{name}' is not installed in this workspace"))
}

/// Creates a ready-to-edit plugin skeleton under `.apsis/plugins/<name>/`.
pub fn scaffold_plugin(workspace: &Path, name: &str) -> Result<PluginActionResult, String> {
    let name = safe_plugin_dir_name(name)?;
    let plugins_root = workspace.join(".apsis").join("plugins");
    let root = plugins_root.join(&name);
    if root.exists() {
        return Err(format!("plugin directory already exists: {}", root.display()));
    }
    for sub in ["commands", "agents", "skills/example"] {
        fs::create_dir_all(root.join(sub))
            .map_err(|e| format!("cannot create {}: {e}", root.join(sub).display()))?;
    }
    let manifest = serde_json::json!({
        "name": name,
        "version": "0.1.0",
        "description": format!("{name} plugin for Apsis Shell"),
        "commands": ["commands"],
        "agents": ["agents"],
        "skills": ["skills"],
        "instructions": ["instructions.md"]
    });
    fs::write(
        root.join("plugin.json"),
        serde_json::to_string_pretty(&manifest).unwrap_or_default(),
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        root.join("commands/hello.md"),
        "---
description: Say hello from this plugin
argument-hint: [name]
---
Say hello to $ARGUMENTS using the plugin instructions.
",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        root.join("agents/reviewer.md"),
        "---
name: reviewer
description: Review changes for this plugin
effort: high
---
Review the requested changes carefully and report concrete findings.
",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        root.join("skills/example/SKILL.md"),
        "---
name: example
description: Example plugin skill
---
Use this skill when the task matches the plugin domain.
",
    )
    .map_err(|e| e.to_string())?;
    fs::write(
        root.join("instructions.md"),
        format!("# {name}

Plugin-specific instructions for the agent.
"),
    )
    .map_err(|e| e.to_string())?;
    Ok(PluginActionResult {
        ok: true,
        name: name.clone(),
        path: root.display().to_string(),
        message: format!(
            "Scaffolded plugin '{name}' at {} (edit plugin.json and add hooks/MCP as needed)",
            root.display()
        ),
    })
}

/// Format marketplace entries as a simple table.
pub fn format_marketplace(entries: &[MarketplaceEntry]) -> String {
    if entries.is_empty() {
        return "Marketplace is empty. Add ~/.apsis/marketplace.json or <workspace>/.apsis/marketplace.json with a plugins array of {name, source} entries.\n".to_string();
    }
    let mut out = format!(
        "{:<20} {:<8} {:<8} {:<36} DESCRIPTION
",
        "NAME", "VERSION", "SCOPE", "SOURCE"
    );
    for e in entries {
        out.push_str(&format!(
            "{:<20} {:<8} {:<8} {:<36} {}
",
            e.name,
            e.version.as_deref().unwrap_or("-"),
            e.scope,
            e.source,
            e.description
        ));
    }
    out
}

/// Discovers all plugin manifests in project and user roots (project roots first,
/// earlier roots win on duplicate plugin names).
pub fn discover(workspace: &Path) -> PluginDiscovery {
    let home = env::var_os("HOME").map(PathBuf::from);
    discover_with_home(workspace, home.as_deref())
}

/// Testable variant with an explicit home directory (`None` disables user roots).
pub fn discover_with_home(workspace: &Path, home: Option<&Path>) -> PluginDiscovery {
    let mut roots: Vec<(String, &'static str, PathBuf)> = vec![
        (
            "project".to_string(),
            ".apsis",
            workspace.join(".apsis").join("plugins"),
        ),
        (
            "project".to_string(),
            ".claude",
            workspace.join(".claude").join("plugins"),
        ),
    ];
    if let Some(home) = home {
        roots.push((
            "user".to_string(),
            "~/.apsis",
            home.join(".apsis").join("plugins"),
        ));
        roots.push((
            "user".to_string(),
            "~/.claude",
            home.join(".claude").join("plugins"),
        ));
    }

    let mut discovery = PluginDiscovery::default();
    let mut seen_names: HashSet<String> = HashSet::new();

    for (scope, _label, root) in roots {
        let Ok(read_dir) = fs::read_dir(&root) else {
            continue;
        };
        let mut dirs: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| p.is_dir())
            .collect();
        dirs.sort();

        for dir in dirs {
            let Some(manifest_path) = find_manifest(&dir) else {
                continue;
            };
            let raw = match fs::read_to_string(&manifest_path) {
                Ok(raw) => raw,
                Err(err) => {
                    discovery.errors.push(PluginIssue {
                        path: manifest_path.display().to_string(),
                        message: format!("cannot read manifest: {err}"),
                    });
                    continue;
                }
            };
            let mut manifest: RawManifest = match serde_json::from_str(&raw) {
                Ok(m) => m,
                Err(err) => {
                    discovery.errors.push(PluginIssue {
                        path: manifest_path.display().to_string(),
                        message: format!("invalid plugin manifest JSON: {err}"),
                    });
                    continue;
                }
            };
            let fallback_name = dir
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("plugin")
                .to_string();
            let name = manifest
                .name
                .take()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .unwrap_or(fallback_name);
            if seen_names.contains(&name) {
                discovery.errors.push(PluginIssue {
                    path: manifest_path.display().to_string(),
                    message: format!("duplicate plugin name '{name}' (earlier definition wins)"),
                });
                continue;
            }
            seen_names.insert(name.clone());

            let mut plugin = Plugin {
                name,
                version: manifest.version.take().map(value_to_string),
                description: manifest.description.take().unwrap_or_default().trim().to_string(),
                author: manifest.author.take().and_then(parse_author),
                scope: scope.clone(),
                root: dir.clone(),
                manifest_path: manifest_path.clone(),
                commands: Vec::new(),
                agents: Vec::new(),
                skills: Vec::new(),
                hook_files: Vec::new(),
                inline_hooks: Vec::new(),
                mcp_files: Vec::new(),
                inline_mcp: Vec::new(),
                instructions: Vec::new(),
                errors: Vec::new(),
            };

            resolve_manifest_components(&mut plugin, manifest);
            for err in &plugin.errors {
                discovery.errors.push(PluginIssue {
                    path: manifest_path.display().to_string(),
                    message: err.clone(),
                });
            }
            discovery.plugins.push(plugin);
        }
    }
    discovery
}

fn find_manifest(dir: &Path) -> Option<PathBuf> {
    for rel in [
        "plugin.json",
        ".apsis-plugin.json",
        ".claude-plugin/plugin.json",
    ] {
        let candidate = dir.join(rel);
        if candidate.is_file() {
            return Some(candidate);
        }
    }
    None
}

fn value_to_string(value: Value) -> String {
    match value {
        Value::String(s) => s,
        other => other.to_string(),
    }
}

fn parse_author(value: Value) -> Option<String> {
    match value {
        Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Value::Object(obj) => obj
            .get("name")
            .and_then(Value::as_str)
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty()),
        _ => None,
    }
}

fn resolve_manifest_components(plugin: &mut Plugin, manifest: RawManifest) {
    let explicit_commands = manifest.commands.is_some();
    let explicit_agents = manifest.agents.is_some();
    let explicit_skills = manifest.skills.is_some();
    let explicit_instructions = manifest.instructions.is_some();
    let explicit_hooks = manifest.hooks.is_some();
    let explicit_mcp = manifest.mcp.is_some() || manifest.mcp_servers.is_some();

    if let Some(list) = manifest.commands {
        for raw in list.into_vec() {
            if let Some(path) = resolve_plugin_path(plugin, "commands", &raw) {
                plugin.commands.push(path);
            }
        }
    } else if !explicit_commands {
        let default = plugin.root.join("commands");
        if default.exists() {
            plugin.commands.push(default);
        }
    }

    if let Some(list) = manifest.agents {
        for raw in list.into_vec() {
            if let Some(path) = resolve_plugin_path(plugin, "agents", &raw) {
                plugin.agents.push(path);
            }
        }
    } else if !explicit_agents {
        let default = plugin.root.join("agents");
        if default.exists() {
            plugin.agents.push(default);
        }
    }

    if let Some(list) = manifest.skills {
        for raw in list.into_vec() {
            if let Some(path) = resolve_plugin_path(plugin, "skills", &raw) {
                if let Some(root) = skill_root_for(&path) {
                    plugin.skills.push(root);
                } else {
                    plugin
                        .errors
                        .push(format!("skills path '{}' does not contain skills", path.display()));
                }
            }
        }
    } else if !explicit_skills {
        let default = plugin.root.join("skills");
        if default.exists() {
            if let Some(root) = skill_root_for(&default) {
                plugin.skills.push(root);
            }
        }
    }

    match manifest.hooks {
        Some(Value::String(rel)) => {
            if let Some(path) = resolve_plugin_path(plugin, "hooks", &rel) {
                if path.is_file() {
                    plugin.hook_files.push(path);
                } else {
                    plugin
                        .errors
                        .push(format!("hooks file '{}' does not exist", path.display()));
                }
            }
        }
        Some(Value::Object(obj)) => {
            plugin.inline_hooks.push(Value::Object(obj));
        }
        Some(_) => plugin
            .errors
            .push("hooks must be a relative file path or an inline hooks object".to_string()),
        None if !explicit_hooks => {
            for rel in ["hooks.json", "hooks/hooks.json"] {
                let candidate = plugin.root.join(rel);
                if candidate.is_file() {
                    plugin.hook_files.push(candidate);
                    break;
                }
            }
        }
        None => {}
    }

    let mcp_value = manifest.mcp.or(manifest.mcp_servers);
    match mcp_value {
        Some(Value::String(rel)) => {
            if let Some(path) = resolve_plugin_path(plugin, "mcp", &rel) {
                if path.is_file() {
                    plugin.mcp_files.push(path);
                } else {
                    plugin
                        .errors
                        .push(format!("MCP file '{}' does not exist", path.display()));
                }
            }
        }
        Some(Value::Object(obj)) => {
            // Accept both {"mcpServers": {...}} and a bare map of server names.
            let value = if obj.contains_key("mcpServers") {
                Value::Object(obj)
            } else {
                let mut wrapped = serde_json::Map::new();
                wrapped.insert("mcpServers".to_string(), Value::Object(obj));
                Value::Object(wrapped)
            };
            plugin.inline_mcp.push(value);
        }
        Some(_) => plugin
            .errors
            .push("mcp must be a relative file path or an inline MCP config object".to_string()),
        None if !explicit_mcp => {
            for rel in [".mcp.json", "mcp.json"] {
                let candidate = plugin.root.join(rel);
                if candidate.is_file() {
                    plugin.mcp_files.push(candidate);
                    break;
                }
            }
        }
        None => {}
    }

    if let Some(list) = manifest.instructions {
        for raw in list.into_vec() {
            if let Some(path) = resolve_plugin_path(plugin, "instructions", &raw) {
                if path.is_dir() {
                    if let Ok(rd) = fs::read_dir(&path) {
                        let mut files: Vec<PathBuf> = rd
                            .filter_map(|e| e.ok().map(|e| e.path()))
                            .filter(|p| {
                                p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md")
                            })
                            .collect();
                        files.sort();
                        plugin.instructions.extend(files);
                    }
                } else {
                    plugin.instructions.push(path);
                }
            }
        }
    } else if !explicit_instructions {
        for rel in ["instructions.md", "INSTRUCTIONS.md"] {
            let candidate = plugin.root.join(rel);
            if candidate.is_file() {
                plugin.instructions.push(candidate);
                break;
            }
        }
    }
}

fn resolve_plugin_path(plugin: &mut Plugin, field: &str, raw: &str) -> Option<PathBuf> {
    let rel = Path::new(raw);
    if rel.is_absolute()
        || rel.components().any(|c| {
            matches!(
                c,
                Component::ParentDir | Component::RootDir | Component::Prefix(_)
            )
        })
    {
        plugin.errors.push(format!(
            "{field} path '{raw}' must be relative and stay inside the plugin directory"
        ));
        return None;
    }
    let path = plugin.root.join(rel);
    if !path.exists() {
        plugin
            .errors
            .push(format!("{field} path '{}' does not exist", path.display()));
        return None;
    }
    Some(path)
}

/// Normalizes a skill path into a directory that the skill scanner can scan:
/// a directory of `<skill>/SKILL.md` folders, a skill directory itself, or a
/// single `.md` skill file.
fn skill_root_for(path: &Path) -> Option<PathBuf> {
    if path.is_file() {
        let parent = path.parent()?;
        if path.file_name().and_then(|s| s.to_str()) == Some("SKILL.md") {
            return parent.parent().map(Path::to_path_buf);
        }
        return Some(parent.to_path_buf());
    }
    if path.is_dir() {
        if path.join("SKILL.md").is_file() {
            return path.parent().map(Path::to_path_buf);
        }
        return Some(path.to_path_buf());
    }
    None
}

/// Resolved plugin command definitions as `(scope, label, path)` roots for the
/// command/agent scanners. Project plugins come before user plugins.
pub fn extension_roots(
    workspace: &Path,
) -> (
    Vec<(String, String, PathBuf)>,
    Vec<(String, String, PathBuf)>,
    Vec<(String, String, PathBuf)>,
    Vec<PathBuf>,
) {
    let discovery = discover(workspace);
    let mut project: Vec<&Plugin> = Vec::new();
    let mut user: Vec<&Plugin> = Vec::new();
    for p in &discovery.plugins {
        if p.scope == "project" {
            project.push(p);
        } else {
            user.push(p);
        }
    }
    let mut commands = Vec::new();
    let mut agents = Vec::new();
    let mut skills = Vec::new();
    let mut instructions = Vec::new();
    for p in project.into_iter().chain(user.into_iter()) {
        let label = format!("plugin:{}", p.name);
        for path in &p.commands {
            commands.push((p.scope.clone(), label.clone(), path.clone()));
        }
        for path in &p.agents {
            agents.push((p.scope.clone(), label.clone(), path.clone()));
        }
        for path in &p.skills {
            skills.push((p.scope.clone(), label.clone(), path.clone()));
        }
        instructions.extend(p.instructions.iter().cloned());
    }
    (commands, agents, skills, instructions)
}

pub fn hook_sources(workspace: &Path) -> (Vec<(PathBuf, PathBuf)>, Vec<(Value, PathBuf)>) {
    let discovery = discover(workspace);
    let mut files = Vec::new();
    let mut inline = Vec::new();
    // Load user plugins first, then project plugins (higher precedence).
    for p in discovery.plugins.iter().rev() {
        for file in &p.hook_files {
            files.push((file.clone(), p.root.clone()));
        }
        for value in &p.inline_hooks {
            inline.push((value.clone(), p.root.clone()));
        }
    }
    (files, inline)
}

#[derive(Debug, Clone)]
pub enum McpSource {
    File(PathBuf),
    Inline(Value),
}

/// MCP config sources from plugins in merge order (user plugins first, then
/// project plugins; workspace `.mcp.json` / `.apsis/mcp.json` are merged
/// after these by `mcp::load_configs`).
pub fn mcp_sources(workspace: &Path) -> Vec<McpSource> {
    let discovery = discover(workspace);
    let mut out = Vec::new();
    for p in discovery.plugins.iter().rev() {
        for path in &p.mcp_files {
            out.push(McpSource::File(path.clone()));
        }
        for value in &p.inline_mcp {
            out.push(McpSource::Inline(value.clone()));
        }
    }
    out
}

pub fn plugin_root_for_manifest(workspace: &Path, plugin_name: &str) -> Option<PathBuf> {
    discover(workspace)
        .plugins
        .into_iter()
        .find(|p| p.name == plugin_name)
        .map(|p| p.root)
}

/// Summaries for `tf plugins` and `/plugins`: resolved component counts plus
/// validation errors. Also includes top-level discovery errors.
pub fn summaries(workspace: &Path) -> (Vec<PluginInfo>, Vec<PluginIssue>) {
    let discovery = discover(workspace);
    let infos = discovery
        .plugins
        .iter()
        .map(|p| PluginInfo {
            name: p.name.clone(),
            version: p.version.clone(),
            description: p.description.clone(),
            author: p.author.clone(),
            scope: p.scope.clone(),
            root: p.root.display().to_string(),
            manifest: p.manifest_path.display().to_string(),
            commands: p.commands.iter().map(|path| count_md(path)).sum(),
            agents: p.agents.iter().map(|path| count_md(path)).sum(),
            skills: p.skills.iter().map(|path| count_skills(path)).sum(),
            hooks: p
                .hook_files
                .iter()
                .map(|path| {
                    fs::read_to_string(path)
                        .ok()
                        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                        .map(|v| count_hook_entries(&v))
                        .unwrap_or(0)
                })
                .sum::<usize>()
                + p.inline_hooks.iter().map(count_hook_entries).sum::<usize>(),
            mcp_servers: p
                .mcp_files
                .iter()
                .map(|path| {
                    fs::read_to_string(path)
                        .ok()
                        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
                        .map(|v| count_mcp_servers(&v))
                        .unwrap_or(0)
                })
                .sum::<usize>()
                + p.inline_mcp.iter().map(count_mcp_servers).sum::<usize>(),
            instructions: p.instructions.len(),
            errors: p.errors.clone(),
        })
        .collect();
    (infos, discovery.errors)
}

fn count_md(path: &Path) -> usize {
    if path.is_file() {
        return usize::from(path.extension().and_then(|e| e.to_str()) == Some("md"));
    }
    let Ok(rd) = fs::read_dir(path) else {
        return 0;
    };
    rd.filter_map(|e| e.ok().map(|e| e.path()))
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("md"))
        .count()
}

fn count_skills(root: &Path) -> usize {
    let Ok(rd) = fs::read_dir(root) else {
        return 0;
    };
    let mut n = 0;
    for entry in rd.filter_map(|e| e.ok().map(|e| e.path())) {
        if entry.is_dir() {
            if entry.join("SKILL.md").is_file() {
                n += 1;
            }
        } else if entry.extension().and_then(|e| e.to_str()) == Some("md") {
            n += 1;
        }
    }
    n
}

fn count_hook_entries(root: &Value) -> usize {
    let Some(hooks) = root.get("hooks").and_then(Value::as_object) else {
        return 0;
    };
    let mut n = 0;
    for items in hooks.values().filter_map(Value::as_array) {
        for item in items {
            if let Some(nested) = item.get("hooks").and_then(Value::as_array) {
                n += nested.len();
            } else {
                n += 1;
            }
        }
    }
    n
}

fn count_mcp_servers(root: &Value) -> usize {
    root.get("mcpServers")
        .and_then(Value::as_object)
        .map(|m| m.len())
        .unwrap_or(0)
}

/// Compact multiline listing for CLI and `/plugins`.
pub fn format_listing(info: &[PluginInfo], errors: &[PluginIssue]) -> String {
    let mut out = String::new();
    if info.is_empty() {
        out.push_str("No plugins discovered.\n");
        out.push_str("Place manifests in .apsis/plugins/<name>/plugin.json or ~/.apsis/plugins/<name>/plugin.json.\n");
    } else {
        out.push_str(&format!(
            "{:<20} {:<9} {:<8} {:<6} {:>4} {:>4} {:>4} {:>4} {:>4}  DESCRIPTION\n",
            "NAME", "VERSION", "SCOPE", "ROOT", "CMD", "AGT", "SKL", "HOOK", "MCP"
        ));
        for p in info {
            let root = Path::new(&p.root)
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or(&p.root);
            out.push_str(&format!(
                "{:<20} {:<9} {:<8} {:<6} {:>4} {:>4} {:>4} {:>4} {:>4}  {}\n",
                p.name,
                p.version.as_deref().unwrap_or("-"),
                p.scope,
                root,
                p.commands,
                p.agents,
                p.skills,
                p.hooks,
                p.mcp_servers,
                p.description
            ));
            for err in &p.errors {
                out.push_str(&format!("  error: {err}\n"));
            }
        }
    }
    for issue in errors {
        out.push_str(&format!("plugin error [{}]: {}\n", issue.path, issue.message));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let dir = env::temp_dir().join(format!(
            "apsis-plugins-{label}-{}-{}",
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
    fn discovers_manifest_components_and_conventional_defaults() {
        let ws = temp_dir("ws");
        let home = temp_dir("home");
        let root = ws.join(".apsis/plugins/team-pack");
        fs::create_dir_all(root.join("commands")).unwrap();
        fs::create_dir_all(root.join("agents")).unwrap();
        fs::create_dir_all(root.join("skills/reviewer")).unwrap();
        fs::write(root.join("commands/check.md"), "---\ndescription: Check\n---\nCheck $ARGUMENTS").unwrap();
        fs::write(root.join("agents/auditor.md"), "---\ndescription: Auditor\n---\nAudit.").unwrap();
        fs::write(
            root.join("skills/reviewer/SKILL.md"),
            "---\nname: reviewer\ndescription: Review code\n---\nReview body.",
        )
        .unwrap();
        fs::write(
            root.join("hooks.json"),
            json!({"hooks": {"PreToolUse": [{"matcher": "bash", "hooks": [{"type": "command", "command": "${APSIS_PLUGIN_ROOT}/hook.sh"}]}]}}).to_string(),
        )
        .unwrap();
        fs::write(
            root.join(".mcp.json"),
            json!({"mcpServers": {"demo": {"command": "echo", "args": ["hi"]}}}).to_string(),
        )
        .unwrap();
        fs::write(root.join("instructions.md"), "Plugin instructions.").unwrap();
        fs::write(
            root.join("plugin.json"),
            json!({
                "name": "team-pack",
                "version": "1.2.3",
                "description": "Team plugin",
                "author": {"name": "Apsis"},
            })
            .to_string(),
        )
        .unwrap();

        // User plugin root should be discovered too, project precedence first.
        let user_root = home.join(".apsis/plugins/user-pack");
        fs::create_dir_all(&user_root).unwrap();
        fs::write(
            user_root.join("plugin.json"),
            json!({"name": "user-pack", "description": "User plugin"}).to_string(),
        )
        .unwrap();

        let found = discover_with_home(&ws, Some(&home));
        assert!(found.errors.is_empty(), "{:?}", found.errors);
        assert_eq!(found.plugins.len(), 2);
        let team = &found.plugins[0];
        assert_eq!(team.name, "team-pack");
        assert_eq!(team.version.as_deref(), Some("1.2.3"));
        assert_eq!(team.author.as_deref(), Some("Apsis"));
        assert_eq!(team.scope, "project");
        assert_eq!(team.commands.len(), 1);
        assert_eq!(team.agents.len(), 1);
        assert_eq!(team.skills.len(), 1);
        assert_eq!(team.hook_files.len(), 1);
        assert_eq!(team.mcp_files.len(), 1);
        assert_eq!(team.instructions.len(), 1);
        assert_eq!(found.plugins[1].name, "user-pack");
        assert_eq!(found.plugins[1].scope, "user");

        let (infos, errors) = summaries(&ws);
        // `summaries` uses real HOME, so the test workspace plugin is still found.
        let team_info = infos.iter().find(|p| p.name == "team-pack").expect("team info");
        assert_eq!(team_info.commands, 1);
        assert_eq!(team_info.agents, 1);
        assert_eq!(team_info.skills, 1);
        assert_eq!(team_info.hooks, 1);
        assert_eq!(team_info.mcp_servers, 1);
        assert!(errors.is_empty(), "{errors:?}");
        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn rejects_parent_paths_inline_hooks_and_inline_mcp_are_supported() {
        let ws = temp_dir("escape");
        let root = ws.join(".apsis/plugins/inline-pack");
        fs::create_dir_all(&root).unwrap();
        fs::write(
            root.join("plugin.json"),
            json!({
                "name": "inline-pack",
                "commands": ["../outside"],
                "hooks": {"hooks": {"Stop": [{"type": "command", "command": "true"}]}},
                "mcp": {"demo": {"command": "echo"}},
            })
            .to_string(),
        )
        .unwrap();

        let found = discover_with_home(&ws, None);
        assert_eq!(found.plugins.len(), 1);
        let p = &found.plugins[0];
        assert!(p.commands.is_empty());
        assert!(p.errors.iter().any(|e| e.contains("must be relative")), "{:?}", p.errors);
        assert_eq!(p.inline_hooks.len(), 1);
        assert_eq!(p.inline_mcp.len(), 1);
        assert_eq!(p.inline_mcp[0]["mcpServers"]["demo"]["command"], "echo");
        assert_eq!(found.errors.len(), 1);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn plugin_components_are_loaded_by_existing_registries() {
        let ws = temp_dir("integration");
        let root = ws.join(".apsis/plugins/team-pack");
        fs::create_dir_all(root.join("commands")).unwrap();
        fs::create_dir_all(root.join("agents")).unwrap();
        fs::create_dir_all(root.join("skills/reviewer")).unwrap();
        fs::write(root.join("commands/check.md"), "---\ndescription: Check\n---\nCheck $ARGUMENTS").unwrap();
        fs::write(root.join("agents/auditor.md"), "---\ndescription: Auditor\n---\nAudit.").unwrap();
        fs::write(
            root.join("skills/reviewer/SKILL.md"),
            "---\nname: reviewer\ndescription: Review code\n---\nReview body.",
        )
        .unwrap();
        let root_abs = root.canonicalize().unwrap().display().to_string();
        fs::write(
            root.join("hooks.json"),
            json!({"hooks": {"Stop": [{"type": "command", "command": format!("test \"${{APSIS_PLUGIN_ROOT}}\" = \"{root_abs}\"")}]}}).to_string(),
        )
        .unwrap();
        fs::write(
            root.join(".mcp.json"),
            json!({"mcpServers": {"plugin-srv": {"url": "http://127.0.0.1:9/mcp", "oauth": {"client_id": "x"}}}}).to_string(),
        )
        .unwrap();
        fs::write(root.join("instructions.md"), "Plugin rule: be concise.").unwrap();
        fs::write(
            root.join("plugin.json"),
            json!({"name": "team-pack"}).to_string(),
        )
        .unwrap();

        let cmds = crate::custom::discover_commands(&ws);
        let check = cmds.iter().find(|c| c.name == "check").expect("plugin command");
        assert_eq!(check.path, "plugin:team-pack");
        assert_eq!(check.scope, "project");
        let agents = crate::custom::discover_agents(&ws);
        let auditor = agents.iter().find(|a| a.name == "auditor").expect("plugin agent");
        assert_eq!(auditor.path, "plugin:team-pack");
        let skills = crate::skills::SkillRegistry::discover(&ws, &[]);
        let reviewer = skills.find_entry("reviewer").expect("plugin skill");
        assert_eq!(reviewer.root_label, "plugin:team-pack");

        let hooks = crate::hooks::HookRunner::load_with_home(&ws, None);
        assert!(hooks.has_hooks("Stop"));
        let outcome = hooks.run("Stop", &json!({}));
        assert!(!outcome.blocked, "{:?}", outcome);
        assert!(outcome.warnings.is_empty(), "{:?}", outcome.warnings);

        let oauth_names = crate::mcp::oauth_server_names(&ws);
        assert!(oauth_names.iter().any(|n| n == "plugin-srv"), "{oauth_names:?}");

        let discovered = discover_with_home(&ws, None);
        assert_eq!(discovered.plugins.len(), 1);
        assert_eq!(discovered.plugins[0].instructions.len(), 1);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn marketplace_install_remove_and_scaffold_roundtrip() {
        let ws = temp_dir("market-ws");
        let src = temp_dir("market-src");
        let home = temp_dir("market-home");
        fs::create_dir_all(src.join("commands")).unwrap();
        fs::write(
            src.join("plugin.json"),
            json!({
                "name": "demo-pack",
                "version": "1.0.0",
                "description": "Demo marketplace plugin",
                "commands": ["commands"]
            })
            .to_string(),
        )
        .unwrap();
        fs::write(
            src.join("commands/hi.md"),
            "---\ndescription: Hi\n---\nSay hi $ARGUMENTS",
        )
        .unwrap();
        fs::create_dir_all(ws.join(".apsis")).unwrap();
        fs::write(
            ws.join(".apsis/marketplace.json"),
            json!({
                "plugins": [{
                    "name": "demo-pack",
                    "version": "1.0.0",
                    "description": "Demo marketplace plugin",
                    "source": src.display().to_string()
                }]
            })
            .to_string(),
        )
        .unwrap();

        let entries = marketplace_entries(&ws);
        assert_eq!(entries.len(), 1);
        assert_eq!(entries[0].name, "demo-pack");
        assert_eq!(entries[0].scope, "project");
        assert!(format_marketplace(&entries).contains("demo-pack"));
        assert_eq!(safe_plugin_dir_name("../bad").unwrap_err().contains("invalid plugin name"), true);

        let installed = install_plugin(&ws, "demo-pack", None, false).unwrap();
        assert_eq!(installed.name, "demo-pack");
        assert!(Path::new(&installed.path).join("plugin.json").is_file());
        let found = discover_with_home(&ws, Some(&home));
        assert_eq!(found.plugins.len(), 1);
        assert_eq!(found.plugins[0].name, "demo-pack");
        assert!(install_plugin(&ws, "demo-pack", None, false).is_err());
        assert!(install_plugin(&ws, "demo-pack", None, true).is_ok());
        let removed = remove_plugin(&ws, "demo-pack").unwrap();
        assert!(removed.ok);
        assert!(discover_with_home(&ws, Some(&home)).plugins.is_empty());
        assert!(remove_plugin(&ws, "demo-pack").is_err());

        let scaffolded = scaffold_plugin(&ws, "starter-pack").unwrap();
        assert!(Path::new(&scaffolded.path).join("skills/example/SKILL.md").is_file());
        let found2 = discover_with_home(&ws, Some(&home));
        assert_eq!(found2.plugins.len(), 1);
        assert_eq!(found2.plugins[0].name, "starter-pack");
        assert!(found2.plugins[0].errors.is_empty(), "{:?}", found2.plugins[0].errors);
        assert!(scaffold_plugin(&ws, "starter-pack").is_err());

        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&src);
        let _ = fs::remove_dir_all(&home);
    }

    #[test]
    fn duplicate_names_and_invalid_manifest_are_reported() {
        let ws = temp_dir("dupe");
        let home = temp_dir("dupe-home");
        for (base, name) in [(&ws, "a"), (&home, "b")] {
            let dir = base.join(".apsis/plugins").join(name);
            fs::create_dir_all(&dir).unwrap();
            fs::write(dir.join("plugin.json"), json!({"name": "same"}).to_string()).unwrap();
        }
        let bad = ws.join(".claude/plugins/broken");
        fs::create_dir_all(&bad).unwrap();
        fs::write(bad.join("plugin.json"), "{not json").unwrap();
        let found = discover_with_home(&ws, Some(&home));
        assert_eq!(found.plugins.len(), 1);
        assert_eq!(found.plugins[0].scope, "project");
        assert!(found.errors.iter().any(|e| e.message.contains("duplicate plugin name")), "{:?}", found.errors);
        assert!(found.errors.iter().any(|e| e.message.contains("invalid plugin manifest JSON")), "{:?}", found.errors);
        let _ = fs::remove_dir_all(&ws);
        let _ = fs::remove_dir_all(&home);
    }
}

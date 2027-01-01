//! Multi-root skill discovery, zero-dependency YAML frontmatter parsing,
//! digest-gated catalog formatting, live reload, and `/skill-name` gesture expansion.

use crate::cache_guard::sha256_hex;
use serde_json::Value;
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

/// Metadata for a discovered skill file.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkillEntry {
    pub name: String,
    pub description: String,
    pub when_to_use: Option<String>,
    pub path: PathBuf,
    pub root_label: String,
    pub user_invocable: bool,
    pub model_invocable: bool,
    /// Tool allow-list from `allowed-tools` frontmatter (pre-approved while the skill runs).
    pub allowed_tools: Vec<String>,
    /// Optional file globs where this skill is relevant (`paths:` frontmatter).
    pub paths: Vec<String>,
    /// Optional execution context (`context: fork` runs the skill in an isolated subagent).
    pub context: Option<String>,
}

/// Registry of discovered skills across the 6 canonical roots plus configured `extra_dirs`.
#[derive(Debug, Clone)]
pub struct SkillRegistry {
    workspace: PathBuf,
    extra_dirs: Vec<PathBuf>,
    include_home_agents: bool,
    entries: Vec<SkillEntry>,
    digest: String,
}

impl SkillRegistry {
    /// Discover skills across all 6 canonical roots (plus `extra_dirs`).
    /// Earlier roots win on duplicate skill name; scans 1 level deep only.
    pub fn discover(workspace: &Path, extra_dirs: &[PathBuf]) -> Self {
        Self::discover_with(workspace, extra_dirs, true)
    }

    /// Like `discover`, with control over the shared `~/.agents/skills`
    /// compatibility root (which also holds skills installed for other agents).
    pub fn discover_with(
        workspace: &Path,
        extra_dirs: &[PathBuf],
        include_home_agents: bool,
    ) -> Self {
        let mut reg = Self {
            workspace: workspace.to_path_buf(),
            extra_dirs: extra_dirs.to_vec(),
            include_home_agents,
            entries: Vec::new(),
            digest: String::new(),
        };
        reg.reload();
        reg
    }

    /// Test helper: discovers only workspace-local roots (ignores the real `$HOME`).
    #[cfg(test)]
    fn discover_isolated(workspace: &Path) -> Self {
        let mut reg = Self {
            workspace: workspace.to_path_buf(),
            extra_dirs: Vec::new(),
            include_home_agents: true,
            entries: Vec::new(),
            digest: String::new(),
        };
        let roots = vec![
            ("workspace/.apsis".to_string(), workspace.join(".apsis/skills")),
            ("workspace/.agents".to_string(), workspace.join(".agents/skills")),
            ("workspace/.opencode".to_string(), workspace.join(".opencode/skills")),
            ("workspace/.dsh".to_string(), workspace.join(".dsh/skills")),
        ];
        reg.entries = scan_roots(&roots);
        reg.digest = compute_digest(&reg.entries);
        reg
    }

    /// Re-scan all discovery roots and refresh the alphabetical entry list and digest.
    pub fn reload(&mut self) {
        let roots = discovery_roots(
            &self.workspace,
            &self.extra_dirs,
            self.include_home_agents,
        );
        self.entries = scan_roots(&roots);
        self.digest = compute_digest(&self.entries);
    }

    /// Discovered skill entries sorted alphabetically by `name`.
    pub fn entries(&self) -> &[SkillEntry] {
        &self.entries
    }

    /// SHA-256 hex digest of the canonical `(name, description, path)` list.
    pub fn digest(&self) -> String {
        self.digest.clone()
    }

    /// Compact `<available_skills>` listing (1 line per model-invocable skill).
    /// Returns `None` if there are no model-invocable skills.
    pub fn format_catalog(&self, max_desc_chars: usize) -> Option<String> {
        let mut lines = Vec::new();
        for entry in &self.entries {
            if !entry.model_invocable {
                continue;
            }
            let desc = truncate_single_line(&entry.description, max_desc_chars);
            let when = entry
                .when_to_use
                .as_deref()
                .map(str::trim)
                .filter(|w| !w.is_empty())
                .map(|w| truncate_single_line(w, 100));
            if desc.is_empty() && when.is_none() {
                lines.push(format!("- {}", entry.name));
            } else if let Some(when) = when {
                if desc.is_empty() {
                    lines.push(format!("- {}: use when {when}", entry.name));
                } else {
                    lines.push(format!("- {}: {desc} (use when: {when})", entry.name));
                }
            } else {
                lines.push(format!("- {}: {desc}", entry.name));
            }
        }
        if lines.is_empty() {
            return None;
        }
        Some(format!(
            "<available_skills>\n{}\n</available_skills>",
            lines.join("\n")
        ))
    }

    /// Digest-gated catalog helper: returns `Some((new_digest, catalog))` only when the
    /// digest differs from `last_digest` and there is at least one model-invocable skill.
    pub fn format_catalog_if_changed(&self, last_digest: Option<&str>) -> Option<(String, String)> {
        if last_digest == Some(self.digest.as_str()) {
            return None;
        }
        let catalog = self.format_catalog(120)?;
        Some((self.digest.clone(), catalog))
    }

    /// Returns the pre-approved tool patterns declared by a skill's `allowed-tools` frontmatter.
    pub fn allowed_tools_for(&self, name: &str) -> Vec<String> {
        self.entries
            .iter()
            .find(|e| e.name == name)
            .map(|e| e.allowed_tools.clone())
            .unwrap_or_default()
    }

    /// Looks up a discovered skill entry by name.
    pub fn find_entry(&self, name: &str) -> Option<&SkillEntry> {
        self.entries.iter().find(|e| e.name == name)
    }

    /// Re-read a skill's live file body from disk, stripping YAML frontmatter.
    pub fn load_body(&self, name: &str) -> Result<String, String> {
        let entry = self
            .entries
            .iter()
            .find(|e| e.name == name)
            .ok_or_else(|| format!("skill '{name}' not found"))?;
        let raw = fs::read_to_string(&entry.path)
            .map_err(|e| format!("failed to read skill '{}' at {}: {e}", name, entry.path.display()))?;
        let (_, body) = parse_frontmatter(&raw);
        Ok(body)
    }

    /// Match explicit `/skill-name` user gestures against `user_invocable` skills,
    /// ignoring path-like tokens (`/usr/bin`), fractions (`5/8`), and `foo/bar`.
    pub fn expand_user_gestures(&self, user_text: &str) -> Vec<(String, String)> {
        let mut seen = HashSet::new();
        let mut out = Vec::new();
        for token in user_text.split_whitespace() {
            let Some(name) = token.strip_prefix('/') else {
                continue;
            };
            if !is_valid_skill_gesture_name(name) {
                continue;
            }
            if !seen.insert(name.to_string()) {
                continue;
            }
            let Some(entry) = self
                .entries
                .iter()
                .find(|e| e.name == name && e.user_invocable)
            else {
                continue;
            };
            if let Ok(body) = self.load_body(&entry.name) {
                out.push((
                    entry.name.clone(),
                    format!("<skill_content name=\"{}\">\n{body}\n</skill_content>", entry.name),
                ));
            }
        }
        out
    }

    /// Handle the `skill` tool call (`action: "list" | "load"`, or `{ name }` shorthand).
    pub fn handle_tool(&self, args: &Value) -> Result<String, String> {
        let action = match args.get("action").and_then(Value::as_str) {
            Some(a) => a,
            None if args.get("name").and_then(Value::as_str).is_some() => "load",
            None => "list",
        };
        match action {
            "list" => Ok(self
                .format_catalog(120)
                .unwrap_or_else(|| "No skills available.".to_string())),
            "load" => {
                let name = args
                    .get("name")
                    .and_then(Value::as_str)
                    .ok_or_else(|| "skill load requires 'name'".to_string())?;
                let body = self.load_body(name)?;
                Ok(format!("<skill_content name=\"{name}\">\n{body}\n</skill_content>"))
            }
            other => Err(format!("unknown skill action '{other}' (expected list|load)")),
        }
    }
}

fn discovery_roots(
    workspace: &Path,
    extra_dirs: &[PathBuf],
    include_home_agents: bool,
) -> Vec<(String, PathBuf)> {
    let home = env::var_os("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    let mut roots = vec![
        ("workspace/.apsis".to_string(), workspace.join(".apsis/skills")),
        ("workspace/.agents".to_string(), workspace.join(".agents/skills")),
        ("workspace/.opencode".to_string(), workspace.join(".opencode/skills")),
        ("workspace/.dsh".to_string(), workspace.join(".dsh/skills")),
    ];
    let (_, _, plugin_skills, _) = crate::plugins::extension_roots(workspace);
    for (scope, label, path) in plugin_skills.iter().filter(|(scope, _, _)| scope == "project") {
        let _ = scope;
        roots.push((label.clone(), path.clone()));
    }
    roots.push(("home/.apsis".to_string(), home.join(".apsis/skills")));
    if include_home_agents {
        roots.push(("home/.agents".to_string(), home.join(".agents/skills")));
    }
    for dir in extra_dirs {
        roots.push((format!("extra:{}", dir.display()), dir.clone()));
    }
    for (_scope, label, path) in plugin_skills.into_iter().filter(|(scope, _, _)| scope != "project") {
        roots.push((label, path));
    }
    roots
}

fn scan_roots(roots: &[(String, PathBuf)]) -> Vec<SkillEntry> {
    let mut by_name: BTreeMap<String, SkillEntry> = BTreeMap::new();

    for (label, root) in roots {
        let Ok(read_dir) = fs::read_dir(root) else {
            continue;
        };
        let mut children: Vec<PathBuf> = read_dir
            .filter_map(|e| e.ok().map(|e| e.path()))
            .collect();
        children.sort();

        for child in children {
            let (default_name, skill_file) = if child.is_dir() {
                let candidate = child.join("SKILL.md");
                if !candidate.is_file() {
                    continue;
                }
                let Some(stem) = child.file_name().and_then(|s| s.to_str()) else {
                    continue;
                };
                (stem.to_string(), candidate)
            } else if child.is_file() && child.extension().and_then(|e| e.to_str()) == Some("md") {
                let Some(stem) = child.file_stem().and_then(|s| s.to_str()) else {
                    continue;
                };
                (stem.to_string(), child)
            } else {
                continue;
            };

            let Ok(raw) = fs::read_to_string(&skill_file) else {
                continue;
            };
            let (fm, _) = parse_frontmatter(&raw);
            let name = fm.name.unwrap_or(default_name);
            if name.trim().is_empty() || by_name.contains_key(&name) {
                continue;
            }
            by_name.insert(
                name.clone(),
                SkillEntry {
                    name,
                    description: fm.description.unwrap_or_default(),
                    when_to_use: fm.when_to_use,
                    path: skill_file,
                    root_label: label.clone(),
                    user_invocable: fm.user_invocable,
                    model_invocable: !fm.disable_model_invocation,
                    allowed_tools: fm.allowed_tools,
                    paths: fm.paths,
                    context: fm.context,
                },
            );
        }
    }

    by_name.into_values().collect()
}

fn compute_digest(entries: &[SkillEntry]) -> String {
    let mut canonical = String::new();
    for e in entries {
        canonical.push_str(&e.name);
        canonical.push('\0');
        canonical.push_str(&e.description);
        canonical.push('\0');
        canonical.push_str(&e.path.to_string_lossy());
        canonical.push('\n');
    }
    sha256_hex(&canonical)
}

#[derive(Debug, Default)]
struct Frontmatter {
    name: Option<String>,
    description: Option<String>,
    when_to_use: Option<String>,
    paths: Vec<String>,
    context: Option<String>,
    user_invocable: bool,
    disable_model_invocation: bool,
    allowed_tools: Vec<String>,
}

impl Frontmatter {
    fn defaults() -> Self {
        Self {
            name: None,
            description: None,
            when_to_use: None,
            paths: Vec::new(),
            context: None,
            user_invocable: true,
            disable_model_invocation: false,
            allowed_tools: Vec::new(),
        }
    }
}

fn parse_frontmatter(raw: &str) -> (Frontmatter, String) {
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let normalized = text.replace("\r\n", "\n");
    let Some(after_open) = normalized
        .strip_prefix("---\n")
        .or_else(|| (normalized == "---").then_some(""))
    else {
        return (Frontmatter::defaults(), normalized);
    };

    let mut fm_lines = Vec::new();
    let mut body_start = None;
    let mut offset = 0usize;
    for line in after_open.split('\n') {
        if line == "---" {
            body_start = Some((offset + line.len()).min(after_open.len()));
            break;
        }
        fm_lines.push(line);
        offset += line.len() + 1;
    }

    let Some(idx) = body_start else {
        return (Frontmatter::defaults(), normalized);
    };

    let body_slice = &after_open[idx..];
    let body = body_slice
        .strip_prefix('\n')
        .unwrap_or(body_slice)
        .trim_start_matches('\n')
        .to_string();

    let mut fm = Frontmatter::defaults();
    let mut i = 0;
    while i < fm_lines.len() {
        let line = fm_lines[i];
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            i += 1;
            continue;
        }
        let Some((key, rest)) = line.split_once(':') else {
            i += 1;
            continue;
        };
        let key = key.trim();
        let val_raw = rest.trim();

        let mut list_values: Vec<String> = Vec::new();
        let value = if matches!(val_raw, ">" | ">-" | "|" | "|-") {
            let fold = val_raw.starts_with('>');
            let mut block = Vec::new();
            i += 1;
            while i < fm_lines.len() {
                let next = fm_lines[i];
                if next.starts_with(' ') || next.starts_with('\t') {
                    block.push(next.trim());
                    i += 1;
                } else if next.trim().is_empty() {
                    block.push("");
                    i += 1;
                } else {
                    break;
                }
            }
            while block.last() == Some(&"") {
                block.pop();
            }
            if fold {
                block.join(" ")
            } else {
                block.join("\n")
            }
        } else if val_raw.is_empty() {
            // Support indented YAML block sequences:
            // allowed-tools:
            //   - Read
            //   - Bash(git *)
            let mut j = i + 1;
            let mut items: Vec<String> = Vec::new();
            while j < fm_lines.len() {
                let ln = fm_lines[j];
                let tl = ln.trim();
                if tl.is_empty() {
                    j += 1;
                    continue;
                }
                if ln.starts_with(' ') || ln.starts_with('\t') {
                    if let Some(item) = tl.strip_prefix("- ").or_else(|| tl.strip_prefix("-\t")) {
                        let parsed = unquote_yaml(item);
                        if !parsed.is_empty() {
                            items.push(parsed);
                        }
                        j += 1;
                        continue;
                    }
                }
                break;
            }
            i = j;
            list_values = items;
            String::new()
        } else {
            i += 1;
            unquote_yaml(val_raw)
        };

        match key {
            "name" if !value.is_empty() => fm.name = Some(value),
            "description" if !value.is_empty() => fm.description = Some(value),
            "whenToUse" | "when_to_use" if !value.is_empty() => fm.when_to_use = Some(value),
            "user-invocable" => {
                if let Some(b) = parse_bool(&value) {
                    fm.user_invocable = b;
                }
            }
            "disable-model-invocation" => {
                if let Some(b) = parse_bool(&value) {
                    fm.disable_model_invocation = b;
                }
            }
            "paths" => {
                if !list_values.is_empty() {
                    fm.paths = list_values;
                } else if !value.is_empty() {
                    fm.paths = value
                        .trim_start_matches('[')
                        .trim_end_matches(']')
                        .split(',')
                        .map(|v| unquote_yaml(v.trim()))
                        .filter(|v| !v.is_empty())
                        .collect();
                }
            }
            "context" => {
                if !value.is_empty() {
                    fm.context = Some(value.clone());
                }
            }
            "allowed-tools" | "allowed_tools" => {
                if !list_values.is_empty() {
                    fm.allowed_tools = list_values;
                } else if !value.is_empty() {
                    fm.allowed_tools = split_tool_list(&value);
                }
            }
            _ => {}
        }
    }

    (fm, body)
}

/// Splits an inline `allowed-tools` value into tokens: commas separate entries, or
/// whitespace outside parentheses (so `Bash(git *)` stays intact).
fn split_tool_list(raw: &str) -> Vec<String> {
    let mut parts: Vec<String> = Vec::new();
    if raw.contains(',') {
        for p in raw.split(',') {
            let t = p.trim();
            if !t.is_empty() {
                parts.push(t.to_string());
            }
        }
        return parts;
    }
    let mut cur = String::new();
    let mut depth = 0usize;
    for ch in raw.chars() {
        match ch {
            '(' => {
                depth += 1;
                cur.push(ch);
            }
            ')' => {
                depth = depth.saturating_sub(1);
                cur.push(ch);
            }
            c if c.is_whitespace() && depth == 0 => {
                if !cur.is_empty() {
                    parts.push(std::mem::take(&mut cur));
                }
            }
            c => cur.push(c),
        }
    }
    if !cur.is_empty() {
        parts.push(cur);
    }
    parts
}

fn unquote_yaml(s: &str) -> String {
    let t = s.trim();
    if t.len() >= 2 && ((t.starts_with('"') && t.ends_with('"')) || (t.starts_with('\'') && t.ends_with('\''))) {
        t[1..t.len() - 1].to_string()
    } else {
        t.to_string()
    }
}

fn parse_bool(s: &str) -> Option<bool> {
    match s.trim().to_ascii_lowercase().as_str() {
        "true" | "yes" | "1" => Some(true),
        "false" | "no" | "0" => Some(false),
        _ => None,
    }
}

fn is_valid_skill_gesture_name(name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    let mut prev_hyphen = true; // disallow leading hyphen
    for b in name.bytes() {
        if b.is_ascii_lowercase() || b.is_ascii_digit() {
            prev_hyphen = false;
        } else if b == b'-' {
            if prev_hyphen {
                return false;
            }
            prev_hyphen = true;
        } else {
            return false;
        }
    }
    !prev_hyphen
}

fn truncate_single_line(text: &str, max_chars: usize) -> String {
    let first = text
        .lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .unwrap_or("");
    let mut iter = first.chars();
    let head: String = iter.by_ref().take(max_chars).collect();
    if iter.next().is_some() && max_chars > 3 {
        let trimmed: String = head.chars().take(max_chars - 3).collect();
        format!("{trimmed}...")
    } else {
        head
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = env::temp_dir().join(format!(
            "apsis-shell-core-skills-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&dir).unwrap();
        dir
    }

    #[test]
    fn root_priority_and_depth_limit() {
        let ws = temp_dir("priority");
        let r1 = ws.join(".apsis/skills/alpha");
        let r2 = ws.join(".agents/skills/alpha");
        let r2_flat = ws.join(".agents/skills");
        let nested = ws.join(".apsis/skills/group/deep");
        fs::create_dir_all(&r1).unwrap();
        fs::create_dir_all(&r2).unwrap();
        fs::create_dir_all(&nested).unwrap();

        fs::write(
            r1.join("SKILL.md"),
            "---\nname: alpha\ndescription: \"From apsis\"\n---\nBody 1",
        )
        .unwrap();
        fs::write(
            r2.join("SKILL.md"),
            "---\nname: alpha\ndescription: From agents\n---\nBody 2",
        )
        .unwrap();
        fs::write(
            r2_flat.join("beta.md"),
            "---\ndescription: Beta flat skill\nwhenToUse: debugging\ndisable-model-invocation: true\n---\nBeta body",
        )
        .unwrap();
        // Depth 2 must be ignored.
        fs::write(nested.join("SKILL.md"), "---\nname: deep\n---\nNope").unwrap();

        let reg = SkillRegistry::discover_isolated(&ws);
        assert_eq!(reg.entries().len(), 2);
        assert_eq!(reg.entries()[0].name, "alpha");
        assert_eq!(reg.entries()[0].description, "From apsis");
        assert_eq!(reg.entries()[0].root_label, "workspace/.apsis");
        assert!(reg.entries()[0].model_invocable);
        assert!(reg.entries()[0].user_invocable);

        assert_eq!(reg.entries()[1].name, "beta");
        assert_eq!(reg.entries()[1].when_to_use.as_deref(), Some("debugging"));
        assert!(!reg.entries()[1].model_invocable);
        assert!(reg.entries()[1].user_invocable);

        let catalog = reg.format_catalog(120).unwrap();
        assert!(catalog.contains("<available_skills>"));
        assert!(catalog.contains("- alpha: From apsis"));
        assert!(!catalog.contains("beta"));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn frontmatter_folded_scalar_and_digest_gating_and_reload() {
        let ws = temp_dir("reload");
        let skill_dir = ws.join(".apsis/skills/rust-perf");
        fs::create_dir_all(&skill_dir).unwrap();
        let file = skill_dir.join("SKILL.md");
        fs::write(
            &file,
            "---\nname: rust-perf\ndescription: >-\n  Optimize Rust\n  hot loops\nuser-invocable: false\n---\nFirst body.",
        )
        .unwrap();

        let mut reg = SkillRegistry::discover_isolated(&ws);
        assert_eq!(reg.entries()[0].description, "Optimize Rust hot loops");
        assert!(!reg.entries()[0].user_invocable);

        let (d1, cat1) = reg.format_catalog_if_changed(None).unwrap();
        assert!(cat1.contains("Optimize Rust hot loops"));
        assert!(reg.format_catalog_if_changed(Some(&d1)).is_none());

        // Live body edit without reload is immediately visible via load_body.
        fs::write(
            &file,
            "---\nname: rust-perf\ndescription: Updated desc\nuser-invocable: true\n---\nUpdated body.",
        )
        .unwrap();
        assert_eq!(reg.load_body("rust-perf").unwrap(), "Updated body.");

        // After reload, digest changes.
        reg.reload();
        let (d2, cat2) = reg.format_catalog_if_changed(Some(&d1)).unwrap();
        assert_ne!(d1, d2);
        assert!(cat2.contains("Updated desc"));

        let tool_out = reg
            .handle_tool(&json!({"action": "load", "name": "rust-perf"}))
            .unwrap();
        assert!(tool_out.contains("<skill_content name=\"rust-perf\">"));
        assert!(tool_out.contains("Updated body."));

        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn gesture_matching_and_rejecting_paths_and_fractions() {
        let ws = temp_dir("gestures");
        let dir = ws.join(".apsis/skills");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("review-pr.md"),
            "---\ndescription: Review a PR\n---\nChecklist here.",
        )
        .unwrap();
        fs::write(
            dir.join("hidden.md"),
            "---\ndescription: Hidden\nuser-invocable: false\n---\nSecret.",
        )
        .unwrap();
        fs::write(
            dir.join("deploy.md"),
            "---\ndescription: Deploy\n---\nRun deploy.",
        )
        .unwrap();

        let reg = SkillRegistry::discover_isolated(&ws);
        let expanded = reg.expand_user_gestures(
            "check /usr/bin and 5/8 and foo/bar then /review-pr /deploy /review-pr /hidden",
        );
        assert_eq!(expanded.len(), 2);
        assert_eq!(expanded[0].0, "review-pr");
        assert!(expanded[0].1.contains("<skill_content name=\"review-pr\">"));
        assert!(expanded[0].1.contains("Checklist here."));
        assert_eq!(expanded[1].0, "deploy");
        assert!(expanded[1].1.contains("Run deploy."));

        assert!(reg.expand_user_gestures("/usr/bin/env 5/8 foo/bar").is_empty());
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn parses_allowed_tools_inline_and_block_list() {
        let ws = temp_dir("allowed");
        let dir = ws.join(".apsis/skills");
        fs::create_dir_all(dir.join("reader")).unwrap();
        fs::create_dir_all(dir.join("writer")).unwrap();
        fs::write(
            dir.join("reader/SKILL.md"),
            "---\nname: reader\ndescription: Read only\nallowed-tools: Read, Grep, Bash(git status *)\n---\nRead body",
        )
        .unwrap();
        fs::write(
            dir.join("writer/SKILL.md"),
            "---\nname: writer\ndescription: Writer\nallowed-tools:\n  - Read\n  - Edit(src/**)\n  - \"Bash(cargo test *)\"\n---\nWrite body",
        )
        .unwrap();
        let reg = SkillRegistry::discover_isolated(&ws);
        assert_eq!(
            reg.allowed_tools_for("reader"),
            vec!["Read", "Grep", "Bash(git status *)"]
        );
        assert_eq!(
            reg.allowed_tools_for("writer"),
            vec!["Read", "Edit(src/**)", "Bash(cargo test *)"]
        );
        assert!(reg.allowed_tools_for("missing").is_empty());
        // Inline whitespace-separated entries keep parenthesised patterns intact.
        assert_eq!(
            split_tool_list("Read Write Bash(git *)"),
            vec!["Read", "Write", "Bash(git *)"]
        );
        let _ = fs::remove_dir_all(&ws);
    }
    #[test]
    fn when_to_use_paths_and_context_frontmatter() {
        let ws = temp_dir("when-paths");
        let dir = ws.join(".apsis/skills/rust-review");
        fs::create_dir_all(&dir).unwrap();
        fs::write(
            dir.join("SKILL.md"),
            "---\nname: rust-review\ndescription: Review Rust changes\nwhen_to_use: after modifying unsafe code\npaths:\n  - src/**/*.rs\n  - crates/**/*.rs\ncontext: fork\n---\nBody.",
        )
        .unwrap();
        let reg = SkillRegistry::discover_isolated(&ws);
        let e = &reg.entries()[0];
        assert_eq!(e.paths, vec!["src/**/*.rs".to_string(), "crates/**/*.rs".to_string()]);
        assert_eq!(e.context.as_deref(), Some("fork"));
        let catalog = reg.format_catalog(120).unwrap();
        assert!(catalog.contains("use when: after modifying unsafe code"), "{catalog}");
        assert!(catalog.contains("Review Rust changes"));
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn discovery_roots_skip_shared_home_agents_when_disabled() {
        let ws = temp_dir("roots");
        let extra = vec![PathBuf::from("/tmp/extra-skills")];
        let with = discovery_roots(&ws, &extra, true);
        let without = discovery_roots(&ws, &extra, false);
        assert!(with.iter().any(|(label, _)| label == "home/.agents"));
        assert!(!without.iter().any(|(label, _)| label == "home/.agents"));
        assert!(without.iter().any(|(label, _)| label == "home/.apsis"));
        assert!(without.iter().any(|(label, _)| label == "workspace/.apsis"));
        let _ = fs::remove_dir_all(&ws);
    }
}

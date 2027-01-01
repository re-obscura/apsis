//! Persistent project auto-memory with deterministic consolidation.
//!
//! Memories are stored as human-editable Markdown topic files under
//! `<workspace>/.apsis/memory/`:
//!
//! - `user.md`, `feedback.md`, `project.md`, `reference.md`
//! - `MEMORY.md` — generated index of all entries
//!
//! Each entry is a single bullet line: `- [m-1a2b3c4d] fact text`. A stable id is
//! derived from the kind and normalized text so repeated facts deduplicate.
//! Consolidation removes duplicates, caps per-kind/total entries, and rewrites
//! the index. It is deterministic and never calls a model, so it is safe to run
//! automatically on session start, after `/remember` and on shutdown.

use crate::cache_guard::sha256_hex;
use crate::spill::floor_char_boundary;
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

pub const MAX_MEMORY_ENTRIES: usize = 64;
pub const MAX_ENTRIES_PER_KIND: usize = 24;
/// Automatic consolidation triggers once the store exceeds this many entries.
pub const AUTO_CONSOLIDATE_TRIGGER: usize = 48;
const MAX_FACT_CHARS: usize = 600;
const PROMPT_MAX_BYTES: usize = 3072;
const PROMPT_MAX_FACT_CHARS: usize = 240;
const PROMPT_MAX_ENTRIES: usize = 32;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum MemoryKind {
    User,
    Feedback,
    Project,
    Reference,
}

impl MemoryKind {
    pub const ALL: [MemoryKind; 4] = [
        MemoryKind::User,
        MemoryKind::Feedback,
        MemoryKind::Project,
        MemoryKind::Reference,
    ];

    pub const fn as_str(self) -> &'static str {
        match self {
            MemoryKind::User => "user",
            MemoryKind::Feedback => "feedback",
            MemoryKind::Project => "project",
            MemoryKind::Reference => "reference",
        }
    }

    pub const fn title(self) -> &'static str {
        match self {
            MemoryKind::User => "User",
            MemoryKind::Feedback => "Feedback",
            MemoryKind::Project => "Project",
            MemoryKind::Reference => "Reference",
        }
    }

    pub fn parse(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "user" => Some(MemoryKind::User),
            "feedback" => Some(MemoryKind::Feedback),
            "project" => Some(MemoryKind::Project),
            "reference" => Some(MemoryKind::Reference),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryEntry {
    pub id: String,
    pub kind: MemoryKind,
    pub text: String,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemoryStore {
    pub entries: Vec<MemoryEntry>,
}

impl MemoryStore {
    pub fn count(&self, kind: MemoryKind) -> usize {
        self.entries.iter().filter(|e| e.kind == kind).count()
    }

    pub fn by_kind(&self, kind: MemoryKind) -> Vec<&MemoryEntry> {
        self.entries.iter().filter(|e| e.kind == kind).collect()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AddOutcome {
    Added { id: String, total: usize },
    Existing { id: String },
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ConsolidationReport {
    pub before: usize,
    pub after: usize,
    pub duplicates_removed: usize,
    pub pruned: usize,
    pub changed: bool,
}

impl ConsolidationReport {
    pub fn summary(&self) -> String {
        if !self.changed {
            format!(
                "Auto-memory already consolidated: {} entries, 0 duplicates, 0 pruned.",
                self.after
            )
        } else {
            format!(
                "Auto-memory consolidated: {} -> {} entries ({} duplicates removed, {} pruned).",
                self.before, self.after, self.duplicates_removed, self.pruned
            )
        }
    }
}

pub fn memory_dir(workspace: &Path) -> PathBuf {
    workspace.join(".apsis").join("memory")
}

pub fn index_path(workspace: &Path) -> PathBuf {
    memory_dir(workspace).join("MEMORY.md")
}

fn topic_path(workspace: &Path, kind: MemoryKind) -> PathBuf {
    memory_dir(workspace).join(format!("{}.md", kind.as_str()))
}

/// Loads all topic files. Order matches `MemoryKind::ALL`, and within a file the
/// original order is preserved (new entries are appended at the end).
pub fn load(workspace: &Path) -> MemoryStore {
    let dir = memory_dir(workspace);
    let mut entries = Vec::new();
    for kind in MemoryKind::ALL {
        let path = dir.join(format!("{}.md", kind.as_str()));
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let mut parsed = parse_topic_file(&raw, kind);
        entries.append(&mut parsed);
    }
    MemoryStore { entries }
}

fn parse_topic_file(raw: &str, kind: MemoryKind) -> Vec<MemoryEntry> {
    let mut out = Vec::new();
    let mut in_frontmatter = false;
    let mut seen_frontmatter = false;
    let mut existing_ids: HashSet<String> = HashSet::new();
    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed == "---" {
            if !seen_frontmatter {
                seen_frontmatter = true;
                in_frontmatter = true;
                continue;
            }
            if in_frontmatter {
                in_frontmatter = false;
                continue;
            }
        }
        if in_frontmatter {
            continue;
        }
        let rest = if let Some(r) = trimmed.strip_prefix("- ") {
            r
        } else if let Some(r) = trimmed.strip_prefix("* ") {
            r
        } else {
            continue;
        };
        let rest = rest.trim();
        if rest.is_empty() {
            continue;
        }
        let (mut id, text) = if rest.starts_with('[') {
            if let Some(end) = rest.find(']') {
                let id = rest[1..end].trim().to_string();
                let text = rest[end + 1..].trim().to_string();
                if !id.is_empty() && !text.is_empty() {
                    (id, text)
                } else {
                    let text = rest.to_string();
                    let id = generate_id(kind, &text, &existing_ids);
                    (id, text)
                }
            } else {
                let text = rest.to_string();
                let id = generate_id(kind, &text, &existing_ids);
                (id, text)
            }
        } else {
            let text = rest.to_string();
            let id = generate_id(kind, &text, &existing_ids);
            (id, text)
        };
        if existing_ids.contains(&id) {
            id = generate_id(kind, &text, &existing_ids);
        }
        existing_ids.insert(id.clone());
        out.push(MemoryEntry { id, kind, text });
    }
    out
}

fn generate_id(kind: MemoryKind, text: &str, existing: &HashSet<String>) -> String {
    let normalized = normalize_key(text);
    for len in [8usize, 12, 16, 24] {
        let digest = sha256_hex(&format!("{}\0{}", kind.as_str(), normalized));
        let id = format!("m-{}", &digest[..len]);
        if !existing.contains(&id) {
            return id;
        }
    }
    let digest = sha256_hex(&format!(
        "{}\0{}\0{}",
        kind.as_str(),
        normalized,
        existing.len()
    ));
    format!("m-{}", &digest[..12])
}

fn normalize_key(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    collapsed
        .to_lowercase()
        .trim()
        .trim_end_matches(['.', '!', ';', '。'])
        .to_string()
}

fn clean_fact(text: &str) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim();
    if trimmed.chars().count() <= MAX_FACT_CHARS {
        trimmed.to_string()
    } else {
        let cut = trim_to_chars(trimmed, MAX_FACT_CHARS);
        format!("{cut}…")
    }
}

fn trim_to_chars(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Returns true if the two entries represent the same fact.
fn same_fact(a_kind: MemoryKind, a_text: &str, b_kind: MemoryKind, b_text: &str) -> bool {
    a_kind == b_kind && normalize_key(a_text) == normalize_key(b_text)
}

/// Adds a memory entry (deduplicating by kind + normalized text) and refreshes
/// the index. Limits are enforced by `auto_maintain`/`consolidate`.
pub fn remember(workspace: &Path, kind: MemoryKind, text: &str) -> std::io::Result<AddOutcome> {
    let text = clean_fact(text);
    if text.is_empty() {
        return Ok(AddOutcome::Existing {
            id: String::new(),
        });
    }
    let mut store = load(workspace);
    if let Some(existing) = store
        .entries
        .iter()
        .find(|e| same_fact(e.kind, &e.text, kind, &text))
    {
        let id = existing.id.clone();
        return Ok(AddOutcome::Existing { id });
    }
    let existing_ids: HashSet<String> = store.entries.iter().map(|e| e.id.clone()).collect();
    let id = generate_id(kind, &text, &existing_ids);
    store.entries.push(MemoryEntry {
        id: id.clone(),
        kind,
        text,
    });
    save_store(workspace, &store)?;
    let total = store.entries.len();
    Ok(AddOutcome::Added { id, total })
}

/// Removes the entry matching an exact id, a unique id prefix, an exact
/// normalized fact, or a unique text substring.
pub fn forget(workspace: &Path, key: &str) -> std::io::Result<Option<MemoryEntry>> {
    let key = key.trim();
    if key.is_empty() {
        return Ok(None);
    }
    let mut store = load(workspace);
    let key_norm = normalize_key(key);
    let mut idx = store.entries.iter().position(|e| e.id == key);
    if idx.is_none() {
        let prefix_matches: Vec<usize> = store
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.id.starts_with(key))
            .map(|(i, _)| i)
            .collect();
        if prefix_matches.len() == 1 {
            idx = Some(prefix_matches[0]);
        }
    }
    if idx.is_none() {
        let exact: Vec<usize> = store
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| normalize_key(&e.text) == key_norm)
            .map(|(i, _)| i)
            .collect();
        if exact.len() == 1 {
            idx = Some(exact[0]);
        }
    }
    if idx.is_none() {
        let lower = key.to_lowercase();
        let contains: Vec<usize> = store
            .entries
            .iter()
            .enumerate()
            .filter(|(_, e)| e.text.to_lowercase().contains(&lower))
            .map(|(i, _)| i)
            .collect();
        if contains.len() == 1 {
            idx = Some(contains[0]);
        }
    }
    let Some(idx) = idx else {
        return Ok(None);
    };
    let removed = store.entries.remove(idx);
    save_store(workspace, &store)?;
    Ok(Some(removed))
}

pub fn search(workspace: &Path, query: &str) -> Vec<MemoryEntry> {
    let q = query.trim().to_lowercase();
    if q.is_empty() {
        return Vec::new();
    }
    load(workspace)
        .entries
        .into_iter()
        .filter(|e| e.text.to_lowercase().contains(&q) || e.kind.as_str().contains(&q))
        .collect()
}

/// Explicit deterministic consolidation with default limits.
pub fn consolidate(workspace: &Path) -> std::io::Result<ConsolidationReport> {
    consolidate_with_limits(workspace, MAX_MEMORY_ENTRIES, MAX_ENTRIES_PER_KIND)
}

/// Consolidation with explicit limits (used by tests and `auto_maintain`).
pub fn consolidate_with_limits(
    workspace: &Path,
    max_entries: usize,
    max_per_kind: usize,
) -> std::io::Result<ConsolidationReport> {
    let store = load(workspace);
    let before = store.entries.len();
    let mut seen: HashSet<(MemoryKind, String)> = HashSet::new();
    let mut deduped: Vec<MemoryEntry> = Vec::new();
    for entry in store.entries {
        let key = (entry.kind, normalize_key(&entry.text));
        if seen.insert(key) {
            deduped.push(entry);
        }
    }
    let duplicates_removed = before.saturating_sub(deduped.len());

    // Cap per kind by keeping the newest entries (appended at the end).
    let mut per_kind: HashMap<MemoryKind, Vec<MemoryEntry>> = HashMap::new();
    for entry in deduped {
        per_kind.entry(entry.kind).or_default().push(entry);
    }
    let mut pruned = 0usize;
    for kind in MemoryKind::ALL {
        if let Some(list) = per_kind.get_mut(&kind) {
            if list.len() > max_per_kind {
                let drop_n = list.len() - max_per_kind;
                list.drain(0..drop_n);
                pruned += drop_n;
            }
        }
    }
    let mut total: usize = per_kind.values().map(Vec::len).sum();
    // Enforce the global cap by dropping oldest entries round-robin from the
    // front of non-empty kinds, preserving recency within every kind.
    while total > max_entries {
        let mut dropped_any = false;
        for kind in MemoryKind::ALL {
            if total <= max_entries {
                break;
            }
            if let Some(list) = per_kind.get_mut(&kind) {
                if !list.is_empty() {
                    list.remove(0);
                    pruned += 1;
                    total -= 1;
                    dropped_any = true;
                }
            }
        }
        if !dropped_any {
            break;
        }
    }
    let mut next = MemoryStore { entries: Vec::new() };
    for kind in MemoryKind::ALL {
        if let Some(mut list) = per_kind.remove(&kind) {
            next.entries.append(&mut list);
        }
    }
    let after = next.entries.len();
    let index_would_change = build_index(&next) != fs::read_to_string(index_path(workspace)).unwrap_or_default();
    let changed = duplicates_removed > 0 || pruned > 0 || index_would_change;
    if changed {
        save_store(workspace, &next)?;
    }
    let _ = fs::create_dir_all(memory_dir(workspace));
    if index_would_change {
        let _ = fs::write(index_path(workspace), build_index(&next));
    }
    Ok(ConsolidationReport {
        before,
        after,
        duplicates_removed,
        pruned,
        changed,
    })
}

/// Runs consolidation automatically when the store has duplicates, exceeds the
/// auto-consolidation threshold, or lacks an up-to-date index.
pub fn auto_maintain(workspace: &Path) -> std::io::Result<ConsolidationReport> {
    let store = load(workspace);
    let mut seen = HashSet::new();
    let has_duplicates = store
        .entries
        .iter()
        .any(|e| !seen.insert((e.kind, normalize_key(&e.text))));
    let over_trigger = store.entries.len() > AUTO_CONSOLIDATE_TRIGGER;
    let over_kind_limit = MemoryKind::ALL
        .iter()
        .any(|k| store.count(*k) > MAX_ENTRIES_PER_KIND);
    let index_current = fs::read_to_string(index_path(workspace))
        .map(|raw| raw == build_index(&store))
        .unwrap_or(false);
    if has_duplicates || over_trigger || over_kind_limit || !index_current {
        consolidate(workspace)
    } else {
        Ok(ConsolidationReport {
            before: store.entries.len(),
            after: store.entries.len(),
            duplicates_removed: 0,
            pruned: 0,
            changed: false,
        })
    }
}

fn save_store(workspace: &Path, store: &MemoryStore) -> std::io::Result<()> {
    let dir = memory_dir(workspace);
    fs::create_dir_all(&dir)?;
    let date = today_iso();
    for kind in MemoryKind::ALL {
        let entries = store.by_kind(kind);
        let path = topic_path(workspace, kind);
        if entries.is_empty() {
            if path.is_file() {
                let _ = fs::remove_file(&path);
            }
            continue;
        }
        let mut out = String::new();
        out.push_str("---\n");
        out.push_str(&format!("type: {}\n", kind.as_str()));
        out.push_str(&format!("updated: {date}\n"));
        out.push_str("---\n\n");
        out.push_str(&format!("# {} memory\n\n", kind.title()));
        for entry in entries {
            out.push_str(&format!("- [{}] {}\n", entry.id, entry.text));
        }
        fs::write(&path, out)?;
    }
    fs::write(index_path(workspace), build_index(store))?;
    Ok(())
}

fn build_index(store: &MemoryStore) -> String {
    let mut out = String::new();
    out.push_str("# Auto memory\n\n");
    out.push_str("Generated Apsis auto-memory index. Edit topic files or use `/memory`.\n\n");
    out.push_str(&format!("- total: {}\n", store.entries.len()));
    for kind in MemoryKind::ALL {
        out.push_str(&format!("- {}: {}\n", kind.as_str(), store.count(kind)));
    }
    for kind in MemoryKind::ALL {
        let entries = store.by_kind(kind);
        if entries.is_empty() {
            continue;
        }
        out.push_str(&format!("\n## {}\n", kind.as_str()));
        for entry in entries {
            out.push_str(&format!("- [{}] {}\n", entry.id, entry.text));
        }
    }
    out
}

/// Compact auto-memory context injected into project instructions. Returns
/// `None` when no memories exist. Bounded in bytes and entries so it cannot
/// crowd out AGENTS.md or rules.
pub fn render_context(workspace: &Path) -> Option<String> {
    let store = load(workspace);
    if store.entries.is_empty() {
        return None;
    }
    let total = store.entries.len();
    let skip = total.saturating_sub(PROMPT_MAX_ENTRIES);
    let selected: Vec<&MemoryEntry> = store.entries.iter().skip(skip).collect();
    let mut out = String::new();
    out.push_str(
        "<auto_memory>\nPersisted facts from .apsis/memory. Memory can be stale — verify against the current workspace before relying on it, and trust what you observe over old memory.\n",
    );
    let mut shown = 0usize;
    let mut truncated = 0usize;
    for kind in MemoryKind::ALL {
        let entries: Vec<&&MemoryEntry> = selected.iter().filter(|e| e.kind == kind).collect();
        if entries.is_empty() {
            continue;
        }
        let heading = format!("## {}\n", kind.as_str());
        if out.len() + heading.len() > PROMPT_MAX_BYTES {
            truncated += entries.len();
            continue;
        }
        out.push_str(&heading);
        for entry in entries {
            let fact = if entry.text.chars().count() > PROMPT_MAX_FACT_CHARS {
                let cut = trim_to_chars(&entry.text, PROMPT_MAX_FACT_CHARS);
                format!("{cut}…")
            } else {
                entry.text.clone()
            };
            let line = format!("- [{}] {}\n", entry.id, fact);
            if out.len() + line.len() + 80 > PROMPT_MAX_BYTES {
                truncated += 1;
                continue;
            }
            out.push_str(&line);
            shown += 1;
        }
    }
    if truncated > 0 || total > shown {
        let omitted = total.saturating_sub(shown);
        out.push_str(&format!(
            "({omitted} more in .apsis/memory/MEMORY.md)\n"
        ));
    }
    out.push_str("</auto_memory>");
    Some(out)
}

pub fn format_list(store: &MemoryStore, workspace: &Path) -> String {
    if store.entries.is_empty() {
        return "No persisted memories. Use `/remember <fact>` or `/memory add <type> <fact>`.".to_string();
    }
    let mut out = format!(
        "Auto-memory: {} entries ({})\n",
        store.entries.len(),
        MemoryKind::ALL
            .iter()
            .map(|k| format!("{} {}", k.as_str(), store.count(*k)))
            .collect::<Vec<_>>()
            .join(", ")
    );
    for kind in MemoryKind::ALL {
        let entries = store.by_kind(kind);
        if entries.is_empty() {
            continue;
        }
        out.push_str(&format!("[{}]\n", kind.as_str()));
        for entry in entries {
            out.push_str(&format!("  {}  {}\n", entry.id, entry.text));
        }
    }
    out.push_str(&format!("Index: {}", index_path(workspace).display()));
    out
}

pub fn format_search(entries: &[MemoryEntry], query: &str) -> String {
    if entries.is_empty() {
        return format!("No memories matching '{query}'.");
    }
    let mut out = format!("{} memory match(es) for '{query}':\n", entries.len());
    for entry in entries {
        out.push_str(&format!(
            "  {}  [{}] {}\n",
            entry.id,
            entry.kind.as_str(),
            entry.text
        ));
    }
    out
}

/// Parses an optional leading memory kind (`user|feedback|project|reference`)
/// from a fact string. Defaults to `project` when no kind prefix is present.
pub fn parse_kind_prefixed(text: &str) -> (MemoryKind, String) {
    let trimmed = text.trim();
    let mut parts = trimmed.splitn(2, char::is_whitespace);
    let first = parts.next().unwrap_or("");
    let rest = parts.next().unwrap_or("").trim();
    if let Some(kind) = MemoryKind::parse(first) {
        if !rest.is_empty() {
            return (kind, rest.to_string());
        }
    }
    (MemoryKind::Project, trimmed.to_string())
}

/// Extracts an explicit long-term fact from a user message such as
/// `Remember that ...` / `Запомни: ...`. Task-like `remember to ...` messages
/// are ignored.
pub fn extract_explicit_memory(text: &str) -> Option<(MemoryKind, String)> {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return None;
    }
    let lower = trimmed.to_lowercase();
    const PREFIXES: &[&str] = &[
        "please remember that ",
        "please remember: ",
        "please remember, ",
        "please remember ",
        "remember this: ",
        "remember that ",
        "remember: ",
        "remember, ",
        "remember ",
        "пожалуйста, запомни, что ",
        "пожалуйста, запомни: ",
        "пожалуйста, запомни ",
        "запомни это: ",
        "запомни, что ",
        "запомни: ",
        "запомни, ",
        "запомни ",
    ];
    let mut fact = None;
    for prefix in PREFIXES {
        if lower.starts_with(prefix) {
            let rest: String = trimmed
                .chars()
                .skip(prefix.chars().count())
                .collect::<String>();
            fact = Some(rest);
            break;
        }
    }
    let fact = fact?;
    let fact = fact
        .trim()
        .trim_start_matches(|c: char| matches!(c, ':' | ',' | '-' | '—' | ' '))
        .trim();
    let fact = fact
        .trim_matches(|c| c == '"' || c == '\'' || c == '«' || c == '»')
        .trim();
    if fact.is_empty() {
        return None;
    }
    let fact_lower = fact.to_lowercase();
    if fact_lower.starts_with("to ")
        || fact_lower.starts_with("что ")
        || fact_lower.ends_with('?')
        || fact_lower == "that"
    {
        return None;
    }
    let chars = fact.chars().count();
    if !(4..=MAX_FACT_CHARS).contains(&chars) {
        return None;
    }
    let kind = classify_fact(&fact_lower);
    Some((kind, fact.to_string()))
}

fn classify_fact(lower: &str) -> MemoryKind {
    if lower.contains("i prefer")
        || lower.contains("i like")
        || lower.contains("i use")
        || lower.contains("я предпочитаю")
        || lower.starts_with("я использую")
        || lower.starts_with("мне нравится")
    {
        return MemoryKind::User;
    }
    if lower.starts_with("never ")
        || lower.starts_with("always ")
        || lower.starts_with("don't ")
        || lower.starts_with("do not ")
        || lower.starts_with("не делай")
        || lower.starts_with("не используй")
        || lower.starts_with("всегда ")
        || lower.starts_with("никогда ")
    {
        return MemoryKind::Feedback;
    }
    if lower.contains("http://")
        || lower.contains("https://")
        || lower.contains("docs at")
        || lower.contains("documentation at")
        || lower.contains("дашборд")
        || lower.contains("трекер")
        || lower.contains("документация")
    {
        return MemoryKind::Reference;
    }
    MemoryKind::Project
}

/// Simple ISO-8601 UTC date helper without external time crates.
pub fn today_iso() -> String {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let days = (secs / 86_400) as i64;
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let y = if m <= 2 { y + 1 } else { y };
    format!("{y:04}-{m:02}-{d:02}")
}

/// Truncates to a valid char boundary at or below `max_bytes`.
pub fn truncate_bytes(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    &text[..floor_char_boundary(text, max_bytes)]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_ws(label: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!(
            "apsis-memory-{label}-{}-{}",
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
    fn remember_dedupes_and_maintains_markdown_index() {
        let ws = temp_ws("remember");
        let outcome = remember(&ws, MemoryKind::Project, "Build with cargo test --workspace").unwrap();
        let id = match outcome {
            AddOutcome::Added { id, total } => {
                assert_eq!(total, 1);
                id
            }
            _ => panic!("expected added"),
        };
        assert!(id.starts_with("m-"));
        let topic = fs::read_to_string(ws.join(".apsis/memory/project.md")).unwrap();
        assert!(topic.contains("type: project"));
        assert!(topic.contains("Build with cargo test --workspace"));
        let index = fs::read_to_string(index_path(&ws)).unwrap();
        assert!(index.contains("Build with cargo test --workspace"));
        assert!(index.contains("project: 1"));

        // Same fact with different casing/spacing/punctuation deduplicates.
        let again = remember(&ws, MemoryKind::Project, "  build with   cargo test --workspace! ").unwrap();
        assert_eq!(again, AddOutcome::Existing { id: id.clone() });
        assert_eq!(load(&ws).entries.len(), 1);

        // Different kind is a separate entry.
        remember(&ws, MemoryKind::User, "I prefer tabs").unwrap();
        assert_eq!(load(&ws).entries.len(), 2);

        let rendered = render_context(&ws).expect("context");
        assert!(rendered.contains("<auto_memory>"));
        assert!(rendered.contains("Build with cargo test"));
        assert!(rendered.contains("I prefer tabs"));
        assert!(rendered.contains("verify against the current workspace"));

        let removed = forget(&ws, &id).unwrap().expect("removed");
        assert_eq!(removed.id, id);
        assert_eq!(load(&ws).entries.len(), 1);
        assert!(search(&ws, "tabs").len() == 1);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn consolidation_dedupes_caps_and_rebuilds_index() {
        let ws = temp_ws("consolidate");
        let dir = ws.join(".apsis/memory");
        fs::create_dir_all(&dir).unwrap();
        // Hand-edited topic file with duplicate bullets and plain bullets (ids assigned on load).
        fs::write(
            dir.join("project.md"),
            "---\ntype: project\n---\n# Project memory\n\n- [m-a] Fact one\n- [m-b] fact one.\n- Fact two\n- [m-c] Fact three\n- [m-d] Fact four\n",
        )
        .unwrap();
        fs::write(
            dir.join("user.md"),
            "- Prefer dark theme\n- [m-u] prefer DARK theme!\n",
        )
        .unwrap();
        let report = consolidate_with_limits(&ws, 4, 2).unwrap();
        assert_eq!(report.before, 7);
        assert_eq!(report.after, 3);
        assert_eq!(report.duplicates_removed, 2);
        assert_eq!(report.pruned, 2);
        assert!(report.changed);
        let store = load(&ws);
        assert_eq!(store.entries.len(), 3);
        assert!(store.count(MemoryKind::Project) <= 2);
        assert!(store.count(MemoryKind::User) <= 2);
        let index = fs::read_to_string(index_path(&ws)).unwrap();
        assert!(index.contains("total: 3"));
        // Second pass is a no-op.
        let second = consolidate_with_limits(&ws, 4, 2).unwrap();
        assert!(!second.changed);
        assert_eq!(second.after, 3);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn auto_maintain_enforces_trigger_and_missing_index() {
        let ws = temp_ws("auto");
        for i in 0..AUTO_CONSOLIDATE_TRIGGER + 1 {
            remember(&ws, MemoryKind::Reference, &format!("Reference fact number {i}")).unwrap();
        }
        assert_eq!(load(&ws).entries.len(), AUTO_CONSOLIDATE_TRIGGER + 1);
        let _ = fs::remove_file(index_path(&ws));
        let report = auto_maintain(&ws).unwrap();
        assert!(report.changed);
        assert_eq!(load(&ws).entries.len(), MAX_ENTRIES_PER_KIND);
        assert!(index_path(&ws).is_file());
        // Forcing duplicates causes maintenance to consolidate.
        let mut raw = fs::read_to_string(ws.join(".apsis/memory/reference.md")).unwrap();
        raw.push_str("- [dup] duplicate fact\n- [dup2] duplicate fact!\n");
        fs::write(ws.join(".apsis/memory/reference.md"), raw).unwrap();
        let report = auto_maintain(&ws).unwrap();
        assert!(report.changed);
        assert_eq!(report.duplicates_removed, 1);
        assert_eq!(report.pruned, 1);
        let _ = fs::remove_dir_all(&ws);
    }

    #[test]
    fn extraction_patterns_ignore_tasks_and_classify_kinds() {
        assert_eq!(
            extract_explicit_memory("Remember that I prefer snake_case in Rust files"),
            Some((MemoryKind::User, "I prefer snake_case in Rust files".to_string()))
        );
        assert_eq!(
            extract_explicit_memory("Запомни: всегда запускай cargo test перед коммитом"),
            Some((
                MemoryKind::Feedback,
                "всегда запускай cargo test перед коммитом".to_string()
            ))
        );
        assert_eq!(
            extract_explicit_memory("remember that docs live at https://example.com/docs"),
            Some((
                MemoryKind::Reference,
                "docs live at https://example.com/docs".to_string()
            ))
        );
        assert!(extract_explicit_memory("remember to run tests").is_none());
        assert!(extract_explicit_memory("remember this?").is_none());
        assert!(extract_explicit_memory("what is the build command?").is_none());
    }

    #[test]
    fn context_is_bounded_and_formatted_list_and_search_work() {
        let ws = temp_ws("bounded");
        for i in 0..40 {
            remember(
                &ws,
                MemoryKind::Project,
                &format!("Long project fact #{i} {}", "x".repeat(300)),
            )
            .unwrap();
        }
        let ctx = render_context(&ws).unwrap();
        assert!(ctx.len() <= PROMPT_MAX_BYTES + 400, "len={}", ctx.len());
        assert!(ctx.contains("more in .apsis/memory/MEMORY.md"));
        let store = load(&ws);
        let list = format_list(&store, &ws);
        assert!(list.contains("Auto-memory: 40 entries"));
        let found = search(&ws, "#39");
        assert_eq!(found.len(), 1);
        assert!(format_search(&found, "#39").contains("match"));
        let _ = fs::remove_dir_all(&ws);
    }
}

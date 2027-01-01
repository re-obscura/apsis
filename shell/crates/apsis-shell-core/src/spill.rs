//! Output spilling and UTF-8 char-boundary truncation helpers.

use std::fs;
use std::path::{Path, PathBuf};

/// Result of checking a tool output against `max_bytes` and optionally spilling to disk.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpillResult {
    pub content: String,
    pub spilled_path: Option<PathBuf>,
    pub omitted_bytes: usize,
}

/// Largest byte index `<= idx` that lies on a UTF-8 char boundary in `s`.
pub fn floor_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i > 0 && !s.is_char_boundary(i) {
        i -= 1;
    }
    i
}

/// Smallest byte index `>= idx` that lies on a UTF-8 char boundary in `s`.
pub fn ceil_char_boundary(s: &str, idx: usize) -> usize {
    if idx >= s.len() {
        return s.len();
    }
    let mut i = idx;
    while i < s.len() && !s.is_char_boundary(i) {
        i += 1;
    }
    i
}

fn sanitize_tool_name(name: &str) -> String {
    let mut out = String::with_capacity(name.len());
    for ch in name.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '-' {
            out.push(ch);
        } else {
            out.push('_');
        }
    }
    if out.is_empty() {
        "tool".to_string()
    } else {
        out
    }
}

/// If `text.len() > max_bytes`, writes the full output to
/// `<session_dir>/spill/<seq>-<safe_tool>.txt` and returns a UTF-8-safe
/// `50% head + omission marker + 50% tail` view.
pub fn maybe_spill(
    session_dir: &Path,
    seq: u64,
    tool_name: &str,
    text: &str,
    max_bytes: usize,
) -> SpillResult {
    if text.len() <= max_bytes {
        return SpillResult {
            content: text.to_string(),
            spilled_path: None,
            omitted_bytes: 0,
        };
    }

    let safe_tool = sanitize_tool_name(tool_name);
    let spill_dir = session_dir.join("spill");
    let spill_path = spill_dir.join(format!("{seq}-{safe_tool}.txt"));

    let persisted_path = match fs::create_dir_all(&spill_dir).and_then(|_| fs::write(&spill_path, text))
    {
        Ok(()) => Some(spill_path.clone()),
        Err(_) => None,
    };

    let head_budget = max_bytes / 2;
    let tail_budget = max_bytes - head_budget;

    let head_end = floor_char_boundary(text, head_budget);
    let tail_start_raw = text.len().saturating_sub(tail_budget);
    let mut tail_start = ceil_char_boundary(text, tail_start_raw);
    if tail_start < head_end {
        tail_start = head_end;
    }

    let head = &text[..head_end];
    let tail = &text[tail_start..];
    let omitted_bytes = tail_start.saturating_sub(head_end);

    let marker = match &persisted_path {
        Some(path) => format!(
            "\n\n[... omitted {omitted_bytes} bytes; full output saved to {} — use read(path, offset, limit) ...]\n\n",
            path.display()
        ),
        None => format!(
            "\n\n[... omitted {omitted_bytes} bytes; failed to persist full output to {} ...]\n\n",
            spill_path.display()
        ),
    };

    let mut content = String::with_capacity(head.len() + marker.len() + tail.len());
    content.push_str(head);
    content.push_str(&marker);
    content.push_str(tail);

    SpillResult {
        content,
        spilled_path: persisted_path,
        omitted_bytes,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("apsis-shell-core-spill-{label}-{}-{nanos}", std::process::id()))
    }

    #[test]
    fn no_spill_when_within_limit() {
        let dir = temp_dir("nos");
        let text = "hello world";
        let res = maybe_spill(&dir, 1, "bash", text, 100);
        assert_eq!(res.content, text);
        assert!(res.spilled_path.is_none());
        assert_eq!(res.omitted_bytes, 0);
        assert!(!dir.exists());
    }

    #[test]
    fn spills_large_ascii_and_preserves_full_file() {
        let dir = temp_dir("ascii");
        let text = (0..1000).map(|i| format!("line-{i:04}\n")).collect::<String>();
        let res = maybe_spill(&dir, 42, "bash/run", &text, 400);
        let path = res.spilled_path.expect("should spill to disk");
        assert!(path.ends_with("spill/42-bash_run.txt"));
        assert_eq!(fs::read_to_string(&path).unwrap(), text);
        assert!(res.omitted_bytes > 0);
        assert!(res.content.contains("omitted"));
        assert!(res.content.contains("read(path, offset, limit)"));
        assert!(res.content.starts_with("line-0000\n"));
        assert!(res.content.ends_with("line-0999\n"));
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn spills_multibyte_utf8_cyrillic_and_emoji_without_panic() {
        let dir = temp_dir("utf8");
        let chunk = "Привет мир 🚀🦀🔥 проверка границы UTF-8! ";
        let text = chunk.repeat(40);
        for limit in [17usize, 31, 63, 100, 127, 255] {
            let res = maybe_spill(&dir, limit as u64, "read", &text, limit);
            assert!(res.spilled_path.is_some());
            assert!(res.omitted_bytes > 0);
            assert!(std::str::from_utf8(res.content.as_bytes()).is_ok());
            assert_eq!(
                fs::read_to_string(res.spilled_path.unwrap()).unwrap(),
                text
            );
        }
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn boundary_helpers_handle_edges() {
        let s = "aб🦀z"; // bytes: a(0..1), б(1..3), 🦀(3..7), z(7..8)
        assert_eq!(floor_char_boundary(s, 0), 0);
        assert_eq!(floor_char_boundary(s, 2), 1);
        assert_eq!(floor_char_boundary(s, 5), 3);
        assert_eq!(floor_char_boundary(s, 99), s.len());
        assert_eq!(ceil_char_boundary(s, 0), 0);
        assert_eq!(ceil_char_boundary(s, 2), 3);
        assert_eq!(ceil_char_boundary(s, 4), 7);
        assert_eq!(ceil_char_boundary(s, 99), s.len());
    }
}

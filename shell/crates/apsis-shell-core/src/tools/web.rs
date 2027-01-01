//! Web tools: `web_fetch` (HTTP GET with HTML→text/markdown conversion) and
//! `web_search` (DuckDuckGo HTML endpoint parser). No external crates beyond `ureq`.

use super::{ToolContext, ToolOutput};
use serde_json::Value;
use std::time::Duration;
use ureq::{Agent, ResponseExt};

const FETCH_DEFAULT_TIMEOUT_MS: u64 = 30_000;
const FETCH_MAX_TIMEOUT_MS: u64 = 120_000;
const FETCH_MAX_BODY_BYTES: u64 = 2 * 1024 * 1024;
const SEARCH_DEFAULT_RESULTS: usize = 8;
const SEARCH_MAX_RESULTS: usize = 20;
const SEARCH_ENDPOINT: &str = "https://html.duckduckgo.com/html/";

pub fn web_fetch(args: &Value, _ctx: &ToolContext) -> ToolOutput {
    let Some(url) = args["url"].as_str().map(str::trim).filter(|u| !u.is_empty()) else {
        return ToolOutput::err("missing required string parameter 'url'");
    };
    if !(url.starts_with("http://") || url.starts_with("https://")) {
        return ToolOutput::err("url must start with http:// or https://");
    }
    let format = args["format"].as_str().unwrap_or("markdown").to_ascii_lowercase();
    let timeout_ms = args["timeout_ms"]
        .as_u64()
        .unwrap_or(FETCH_DEFAULT_TIMEOUT_MS)
        .clamp(1_000, FETCH_MAX_TIMEOUT_MS);

    let agent: Agent = Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_millis(timeout_ms)))
        .max_redirects(10)
        .user_agent("ApsisShell/0.1 (+local)")
        .build()
        .into();

    let mut resp = match agent
        .get(url)
        .header("Accept", "text/html,application/xhtml+xml,text/plain;q=0.9,*/*;q=0.5")
        .call()
    {
        Ok(r) => r,
        Err(e) => return ToolOutput::err(format!("web_fetch failed for {url}: {e}")),
    };
    let status = resp.status().as_u16();
    let final_url = resp.get_uri().to_string();
    let content_type = resp
        .headers()
        .get("content-type")
        .and_then(|v| v.to_str().ok())
        .unwrap_or("")
        .to_ascii_lowercase();
    let body = match resp.body_mut().with_config().limit(FETCH_MAX_BODY_BYTES).read_to_string() {
        Ok(s) => s,
        Err(e) => return ToolOutput::err(format!("web_fetch failed reading {url}: {e}")),
    };
    if status >= 400 {
        let snippet: String = body.chars().take(400).collect();
        return ToolOutput::err(format!("HTTP {status} from {url}: {}", snippet.trim()));
    }
    let is_html = content_type.contains("html") || body.trim_start().to_ascii_lowercase().starts_with("<!doctype html")
        || body.trim_start().to_ascii_lowercase().starts_with("<html");
    let rendered = match format.as_str() {
        "html" => body.clone(),
        "text" => {
            if is_html {
                html_to_text(&body)
            } else {
                body.clone()
            }
        }
        _ => {
            if is_html {
                html_to_markdown(&body)
            } else {
                body.clone()
            }
        }
    };
    let truncated = rendered.chars().count() > 200_000;
    let mut out = String::new();
    out.push_str(&format!("URL: {final_url}\nStatus: {status}\nContent-Type: {content_type}\n\n"));
    if truncated {
        let cut: String = rendered.chars().take(200_000).collect();
        out.push_str(&cut);
        out.push_str("\n\n[web_fetch truncated at 200000 chars]");
    } else {
        out.push_str(&rendered);
    }
    ToolOutput::ok(out)
}

pub fn web_search(args: &Value, _ctx: &ToolContext) -> ToolOutput {
    let Some(query) = args["query"].as_str().map(str::trim).filter(|q| !q.is_empty()) else {
        return ToolOutput::err("missing required string parameter 'query'");
    };
    let max_results = args["max_results"]
        .as_u64()
        .unwrap_or(SEARCH_DEFAULT_RESULTS as u64)
        .clamp(1, SEARCH_MAX_RESULTS as u64) as usize;

    let agent: Agent = Agent::config_builder()
        .http_status_as_error(false)
        .timeout_global(Some(Duration::from_secs(20)))
        .max_redirects(5)
        .user_agent("Mozilla/5.0 (X11; Linux x86_64) ApsisShell/0.1")
        .build()
        .into();
    let encoded = url_encode(query);
    let url = format!("{SEARCH_ENDPOINT}?q={encoded}");
    let mut resp = match agent.get(&url).header("Accept", "text/html").call() {
        Ok(r) => r,
        Err(e) => return ToolOutput::err(format!("web_search failed: {e}")),
    };
    let status = resp.status().as_u16();
    let body = match resp.body_mut().with_config().limit(2 * 1024 * 1024).read_to_string() {
        Ok(s) => s,
        Err(e) => return ToolOutput::err(format!("web_search read failed: {e}")),
    };
    if status >= 400 {
        return ToolOutput::err(format!("web_search HTTP {status}: {}", body.chars().take(200).collect::<String>()));
    }
    let results = parse_ddg_results(&body, max_results);
    if results.is_empty() {
        return ToolOutput::ok(format!(
            "No results parsed for '{query}'. The search endpoint may have blocked or changed markup (HTTP {status})."
        ));
    }
    let mut out = format!("Search results for '{query}':\n");
    for (i, r) in results.iter().enumerate() {
        out.push_str(&format!("{}. {}\n   {}\n", i + 1, r.title, r.url));
        if !r.snippet.is_empty() {
            out.push_str(&format!("   {}\n", r.snippet));
        }
    }
    ToolOutput::ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct SearchResult {
    title: String,
    url: String,
    snippet: String,
}

fn parse_ddg_results(html: &str, max: usize) -> Vec<SearchResult> {
    let mut out = Vec::new();
    // Each organic result has `result__a` anchor followed by `result__snippet`.
    let mut rest = html;
    while out.len() < max {
        let Some(a_pos) = rest.find("result__a") else { break };
        let anchor_seg = &rest[a_pos..];
        let Some(href_at) = anchor_seg.find("href=\"") else {
            rest = &anchor_seg[1..];
            continue;
        };
        let after_href = &anchor_seg[href_at + 6..];
        let Some(href_end) = after_href.find('"') else { break };
        let href = &after_href[..href_end];
        let Some(tag_end) = after_href.find('>') else { break };
        let title_html = &after_href[tag_end + 1..];
        let Some(title_end) = title_html.find("</a>") else { break };
        let title = decode_entities(&strip_tags(&title_html[..title_end]));
        let title = title.trim().to_string();
        let url = extract_result_url(href);
        let after_anchor = &title_html[title_end + 4..];
        // Snippet is within the next result block (before the next `result__a`).
        let block_end = after_anchor.find("result__a").unwrap_or(after_anchor.len());
        let block = &after_anchor[..block_end];
        let snippet = if let Some(s_pos) = block.find("result__snippet") {
            let seg = &block[s_pos..];
            if let Some(gt) = seg.find('>') {
                let inner = &seg[gt + 1..];
                let close = inner.find("</a>").or_else(|| inner.find("</div>")).unwrap_or(inner.len());
                decode_entities(&strip_tags(&inner[..close])).trim().to_string()
            } else {
                String::new()
            }
        } else {
            String::new()
        };
        if !url.is_empty() && !title.is_empty() {
            out.push(SearchResult { title, url, snippet });
        }
        if block_end == 0 {
            rest = &after_anchor[1..];
        } else {
            rest = &after_anchor[block_end..];
        }
    }
    out
}

fn extract_result_url(href: &str) -> String {
    let decoded = decode_entities(href);
    if let Some(idx) = decoded.find("uddg=") {
        let rest = &decoded[idx + 5..];
        let end = rest.find('&').unwrap_or(rest.len());
        return url_decode(&rest[..end]);
    }
    if let Some(idx) = decoded.find("u=") {
        if decoded.starts_with("//duckduckgo.com/l/") || decoded.starts_with("/l/") {
            let rest = &decoded[idx + 2..];
            let end = rest.find('&').unwrap_or(rest.len());
            return url_decode(&rest[..end]);
        }
    }
    if decoded.starts_with("//") {
        format!("https:{decoded}")
    } else if decoded.starts_with('/') {
        format!("https://duckduckgo.com{decoded}")
    } else {
        decoded
    }
}

fn url_encode(s: &str) -> String {
    let mut out = String::new();
    for b in s.bytes() {
        match b {
            b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'-' | b'_' | b'.' | b'~' => out.push(b as char),
            b' ' => out.push('+'),
            _ => out.push_str(&format!("%{b:02X}")),
        }
    }
    out
}

fn url_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out: Vec<u8> = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'+' => {
                out.push(b' ');
                i += 1;
            }
            b'%' if i + 2 < bytes.len() => {
                let hex = std::str::from_utf8(&bytes[i + 1..i + 3]).unwrap_or("");
                if let Ok(v) = u8::from_str_radix(hex, 16) {
                    out.push(v);
                    i += 3;
                } else {
                    out.push(b'%');
                    i += 1;
                }
            }
            b => {
                out.push(b);
                i += 1;
            }
        }
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn decode_entities(s: &str) -> String {
    s.replace("&nbsp;", " ")
        .replace("&amp;", "&")
        .replace("&lt;", "<")
        .replace("&gt;", ">")
        .replace("&quot;", "\"")
        .replace("&#39;", "'")
        .replace("&apos;", "'")
        .replace("&#x27;", "'")
        .replace("&mdash;", "—")
        .replace("&ndash;", "–")
        .replace("&hellip;", "…")
        .replace("&rsquo;", "’")
        .replace("&lsquo;", "‘")
        .replace("&ldquo;", "“")
        .replace("&rdquo;", "”")
}

fn strip_tags(html: &str) -> String {
    let mut out = String::new();
    let mut in_tag = false;
    for ch in html.chars() {
        match ch {
            '<' => in_tag = true,
            '>' => in_tag = false,
            _ if !in_tag => out.push(ch),
            _ => {}
        }
    }
    out
}


/// Very small HTML→text renderer: drops scripts/styles/tags, preserves line breaks.
pub fn html_to_text(html: &str) -> String {
    let cleaned = remove_blocks(html, "script");
    let cleaned = remove_blocks(&cleaned, "style");
    let cleaned = remove_blocks(&cleaned, "noscript");
    let mut out = String::new();
    let mut in_tag = false;
    let mut last_was_space = false;
    let lower = cleaned.to_ascii_lowercase();
    let bytes = cleaned.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        let ch = cleaned[i..].chars().next().unwrap();
        let clen = ch.len_utf8();
        if ch == '<' {
            in_tag = true;
            // block-level closing/opening tags produce a newline-ish separator
            let tail = &lower[i..];
            for bt in ["<br", "</p", "</div", "</li", "</tr", "</h1", "</h2", "</h3", "</h4", "</h5", "</h6", "<p", "<div", "<li", "<tr", "<h1", "<h2", "<h3", "<h4", "<h5", "<h6"] {
                if tail.starts_with(bt) {
                    out.push('\n');
                    break;
                }
            }
            i += clen;
            continue;
        }
        if ch == '>' {
            in_tag = false;
            i += clen;
            continue;
        }
        if in_tag {
            i += clen;
            continue;
        }
        if ch.is_whitespace() {
            if !last_was_space && !out.ends_with('\n') {
                out.push(' ');
                last_was_space = true;
            }
        } else {
            out.push(ch);
            last_was_space = false;
        }
        i += clen;
    }
    let decoded = decode_entities(&out);
    normalize_blank_lines(&decoded)
}

pub fn html_to_markdown(html: &str) -> String {
    // Lightweight conversion: headings, links, list items, paragraphs, then text cleanup.
    let cleaned = remove_blocks(html, "script");
    let cleaned = remove_blocks(&cleaned, "style");
    let cleaned = remove_blocks(&cleaned, "noscript");
    let mut out = String::new();
    let mut i = 0usize;
    let lower = cleaned.to_ascii_lowercase();
    let bytes = cleaned.as_bytes();
    while i < bytes.len() {
        if cleaned.as_bytes()[i] == b'<' {
            let tail = &lower[i..];
            let mut handled = false;
            // Headings
            for level in 1..=6 {
                let open = format!("<h{level}");
                if tail.starts_with(&open) {
                    if let Some(gt) = cleaned[i..].find('>') {
                        let content_start = i + gt + 1;
                        let close_tag = format!("</h{level}>");
                        if let Some(rel_end) = lower[content_start..].find(&close_tag) {
                            let text = decode_entities(&strip_tags(&cleaned[content_start..content_start + rel_end]));
                            let text = text.trim();
                            for _ in 0..level {
                                out.push('#');
                            }
                            out.push(' ');
                            out.push_str(text);
                            out.push_str("\n\n");
                            i = content_start + rel_end + close_tag.len();
                            handled = true;
                            break;
                        }
                    }
                }
            }
            if handled {
                continue;
            }
            if tail.starts_with("<a ") || tail.starts_with("<a>") {
                if let Some(gt) = cleaned[i..].find('>') {
                    let tag = &cleaned[i..i + gt + 1];
                    let href = tag
                        .find("href=\"")
                        .or_else(|| tag.find("href='"))
                        .map(|p| {
                            let quote = tag.as_bytes()[p + 5] as char;
                            let rest = &tag[p + 6..];
                            rest.split(quote).next().unwrap_or("").to_string()
                        })
                        .unwrap_or_default();
                    let content_start = i + gt + 1;
                    if let Some(rel_end) = lower[content_start..].find("</a>") {
                        let text = decode_entities(&strip_tags(&cleaned[content_start..content_start + rel_end]));
                        let text = text.trim();
                        if href.is_empty() || href.starts_with('#') || href.to_ascii_lowercase().starts_with("javascript:") {
                            out.push_str(text);
                        } else if text.is_empty() {
                            out.push_str(&href);
                        } else {
                            out.push_str(&format!("[{text}]({href})"));
                        }
                        i = content_start + rel_end + 4;
                        continue;
                    }
                }
            }
            if tail.starts_with("<li") {
                if let Some(gt) = cleaned[i..].find('>') {
                    out.push_str("\n- ");
                    i += gt + 1;
                    continue;
                }
            }
            if tail.starts_with("<br") {
                if let Some(gt) = cleaned[i..].find('>') {
                    out.push('\n');
                    i += gt + 1;
                    continue;
                }
            }
            for bt in ["</p>", "</div>", "</li>", "</tr>", "</ul>", "</ol>", "</table>"] {
                if tail.starts_with(bt) {
                    out.push_str("\n");
                    if bt == "</p>" || bt == "</div>" {
                        out.push('\n');
                    }
                    i += bt.len();
                    handled = true;
                    break;
                }
            }
            if handled {
                continue;
            }
            if let Some(gt) = cleaned[i..].find('>') {
                if tail.starts_with("<p") || tail.starts_with("<div") || tail.starts_with("<tr") || tail.starts_with("<table") {
                    out.push('\n');
                }
                i += gt + 1;
                continue;
            }
        }
        let ch = cleaned[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }
    let decoded = decode_entities(&out);
    // Collapse spaces but preserve line breaks / list items.
    let mut lines: Vec<String> = Vec::new();
    for raw in decoded.lines() {
        let collapsed = raw.split_whitespace().collect::<Vec<_>>().join(" ");
        lines.push(collapsed.trim_end().to_string());
    }
    normalize_blank_lines(&lines.join("\n"))
}

fn remove_blocks(html: &str, tag: &str) -> String {
    let open = format!("<{tag}");
    let close = format!("</{tag}>");
    let mut out = String::new();
    let mut rest = html;
    loop {
        let lower = rest.to_ascii_lowercase();
        let Some(start) = lower.find(&open) else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..start]);
        let after = &rest[start..];
        let after_lower = after.to_ascii_lowercase();
        let Some(end) = after_lower.find(&close) else {
            // Unclosed block: drop the rest.
            break;
        };
        rest = &after[end + close.len()..];
    }
    out
}

fn normalize_blank_lines(text: &str) -> String {
    let mut out = String::new();
    let mut blank_run = 0usize;
    for line in text.lines() {
        let trimmed = line.trim_end();
        if trimmed.trim().is_empty() {
            blank_run += 1;
            if blank_run > 1 {
                continue;
            }
            out.push('\n');
        } else {
            blank_run = 0;
            out.push_str(trimmed);
            out.push('\n');
        }
    }
    out.trim().to_string()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn dummy_ctx() -> ToolContext {
        ToolContext {
            workspace: std::env::temp_dir(),
            session_dir: std::env::temp_dir(),
            seq: 1,
            read_default_lines: 200,
            read_max_bytes: 24576,
            spill_max_bytes: 12288,
            bash_timeout_ms: 1000,
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    #[test]
    fn html_to_markdown_keeps_structure_and_links() {
        let html = r#"<html><head><script>alert(1)</script><style>p{}</style></head>
<body><h1>Title &amp; More</h1><p>Hello <a href="https://example.com/x">world</a>.</p>
<ul><li>One</li><li>Two <b>bold</b></li></ul></body></html>"#;
        let md = html_to_markdown(html);
        assert!(md.contains("# Title & More"), "md={md}");
        assert!(md.contains("[world](https://example.com/x)"), "md={md}");
        assert!(md.contains("- One"), "md={md}");
        assert!(md.contains("- Two bold"), "md={md}");
        assert!(!md.contains("alert(1)"), "script must be removed: {md}");
        assert!(!md.contains("p{}"), "style must be removed: {md}");

        let txt = html_to_text(html);
        assert!(txt.contains("Title & More"));
        assert!(!txt.contains("<b>"));
    }

    #[test]
    fn parse_ddg_results_extracts_urls_and_snippets() {
        let html = r##"
<div class="result results_links results_links_deep web-result">
  <h2 class="result__title"><a rel="nofollow" class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fexample.com%2Fa%3Fb%3D1&amp;rut=xyz">First &amp; Best</a></h2>
  <a class="result__snippet" href="#">Snippet <b>one</b> here.</a>
</div>
<div class="result results_links">
  <h2><a rel="nofollow" class="result__a" href="https://rust-lang.org/">Rust</a></h2>
  <a class="result__snippet">Second snippet.</a>
</div>"##;
        let results = parse_ddg_results(html, 10);
        assert_eq!(results.len(), 2, "results={results:?}");
        assert_eq!(results[0].title, "First & Best");
        assert_eq!(results[0].url, "https://example.com/a?b=1");
        assert!(results[0].snippet.contains("Snippet one here"), "snip={}", results[0].snippet);
        assert_eq!(results[1].url, "https://rust-lang.org/");
        assert_eq!(results[1].snippet, "Second snippet.");

        let limited = parse_ddg_results(html, 1);
        assert_eq!(limited.len(), 1);
    }

    #[test]
    fn url_encode_decode_roundtrip() {
        let q = "rust async skill: bots & боты";
        let enc = url_encode(q);
        assert!(!enc.contains(' '));
        assert_eq!(url_decode(&enc), q);
    }

    #[test]
    fn web_fetch_validates_url_and_web_search_validates_query() {
        let ctx = dummy_ctx();
        let out = web_fetch(&json!({"url": "ftp://bad"}), &ctx);
        assert!(out.is_error);
        let out = web_fetch(&json!({}), &ctx);
        assert!(out.is_error);
        let out = web_search(&json!({}), &ctx);
        assert!(out.is_error);
    }
}

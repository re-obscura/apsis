//! `view_image` tool: inspect raster/vector image metadata and extract text with Tesseract.
//!
//! The local apsis-core accepts text-only chat requests (multimodal `image_url` parts are
//! rejected), so this tool provides the text-observable view of an image: format, dimensions,
//! byte size, PNG/WebP/BMP colour details, JPEG EXIF orientation, plus optional OCR (rus/eng).

use crate::spill::floor_char_boundary;
use crate::tools::fs::{display_rel_path, resolve_path};
use crate::tools::{ToolContext, ToolOutput};
use serde_json::Value;
use std::fs;
use std::path::Path;
use std::process::Command;
use std::sync::OnceLock;

const HEAD_READ_MAX_BYTES: usize = 8 * 1024 * 1024;
const OCR_OUTPUT_MAX_BYTES: usize = 16_000;
const PDF_TEXT_MAX_BYTES: usize = 32_000;
const PDF_MAX_PAGES: usize = 8;
const PDF_RENDER_DPI: u32 = 150;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ImageKind {
    Png,
    Jpeg,
    Gif,
    Webp,
    Bmp,
    Tiff,
    Svg,
}

impl ImageKind {
    fn name(self) -> &'static str {
        match self {
            ImageKind::Png => "PNG",
            ImageKind::Jpeg => "JPEG",
            ImageKind::Gif => "GIF",
            ImageKind::Webp => "WebP",
            ImageKind::Bmp => "BMP",
            ImageKind::Tiff => "TIFF",
            ImageKind::Svg => "SVG",
        }
    }

    fn can_ocr(self) -> bool {
        !matches!(self, ImageKind::Svg)
    }
}

#[derive(Debug, Clone)]
struct ImageMetadata {
    kind: ImageKind,
    width: Option<u32>,
    height: Option<u32>,
    detail: String,
    orientation: Option<u16>,
}

/// Inspects an image file: dimensions/format/orders/OCR text.
pub fn view_image(args: &Value, ctx: &ToolContext) -> ToolOutput {
    let Some(raw_path) = args["path"].as_str() else {
        return ToolOutput::err("missing required string parameter 'path'");
    };
    if raw_path.trim().is_empty() {
        return ToolOutput::err("parameter 'path' must not be empty");
    }
    let path = resolve_path(&ctx.workspace, raw_path);
    if !path.exists() {
        return ToolOutput::err(format!("path does not exist: {}", path.display()));
    }
    if path.is_dir() {
        return ToolOutput::err(format!(
            "path is a directory, not an image: {}",
            path.display()
        ));
    }
    let size = match fs::metadata(&path) {
        Ok(m) => m.len(),
        Err(e) => return ToolOutput::err(format!("failed to stat {}: {e}", path.display())),
    };
    if size == 0 {
        return ToolOutput::err(format!("empty file: {}", path.display()));
    }

    let bytes = match fs::read(&path) {
        Ok(b) => b,
        Err(e) => return ToolOutput::err(format!("failed to read {}: {e}", path.display())),
    };
    if bytes.starts_with(b"%PDF-") {
        return view_pdf(args, &path, size, ctx);
    }
    let meta = match parse_image(&bytes) {
        Some(m) => m,
        None => {
            return ToolOutput::err(format!(
                "unsupported image format: {} (supported: PNG, JPEG, GIF, WebP, BMP, TIFF, SVG, PDF)",
                display_rel_path(&ctx.workspace, &path)
            ));
        }
    };

    let mut out = String::new();
    out.push_str(&format!(
        "Image: {}\n",
        display_rel_path(&ctx.workspace, &path)
    ));
    out.push_str(&format!("Format: {}", meta.kind.name()));
    match (meta.width, meta.height) {
        (Some(w), Some(h)) => out.push_str(&format!(", {w}x{h} px\n")),
        _ => out.push_str("\n"),
    }
    out.push_str(&format!("Bytes: {} ({})\n", size, format_bytes(size)));
    if !meta.detail.is_empty() {
        out.push_str(&format!("Details: {}\n", meta.detail));
    }
    if let Some(orientation) = meta.orientation {
        if orientation != 1 {
            out.push_str(&format!(
                "EXIF orientation: {orientation} ({})\n",
                orientation_label(orientation)
            ));
        }
    }

    let ocr_enabled = args["ocr"].as_bool().unwrap_or(true);
    if ocr_enabled {
        if !meta.kind.can_ocr() {
            out.push_str("OCR: skipped (vector image)\n");
        } else {
            let requested = args["lang"].as_str().map(str::trim).unwrap_or("");
            let lang = match resolve_lang(requested) {
                Ok(lang) => lang,
                Err(err) => {
                    out.push_str(&format!("OCR: skipped ({err})\n"));
                    return ToolOutput::ok(out);
                }
            };
            match run_tesseract(&path, &lang) {
                Ok(text) if text.trim().is_empty() => {
                    out.push_str(&format!("OCR ({lang}): no text detected\n"));
                }
                Ok(text) => {
                    let trimmed = limit_text(text.trim(), OCR_OUTPUT_MAX_BYTES);
                    out.push_str(&format!("OCR ({lang}):\n{trimmed}\n"));
                }
                Err(err) => {
                    out.push_str(&format!("OCR unavailable: {err}\n"));
                }
            }
        }
    }

    ToolOutput::ok(out)
}

fn format_bytes(n: u64) -> String {
    if n >= 1024 * 1024 {
        format!("{:.2} MiB", n as f64 / (1024.0 * 1024.0))
    } else if n >= 1024 {
        format!("{:.1} KiB", n as f64 / 1024.0)
    } else {
        format!("{n} B")
    }
}

#[derive(Debug, Clone, Default)]
struct PdfInfo {
    pages: u32,
    page_size: Option<String>,
    title: Option<String>,
}

fn parse_pdf_info(stdout: &str) -> PdfInfo {
    let mut info = PdfInfo::default();
    for line in stdout.lines() {
        let Some((key, value)) = line.split_once(':') else {
            continue;
        };
        let value = value.trim();
        if value.is_empty() {
            continue;
        }
        match key.trim().to_ascii_lowercase().as_str() {
            "pages" => {
                if let Ok(n) = value.split_whitespace().next().unwrap_or("").parse::<u32>() {
                    info.pages = n;
                }
            }
            "page size" => info.page_size = Some(value.to_string()),
            "title" => info.title = Some(value.chars().take(160).collect()),
            _ => {}
        }
    }
    info
}

fn parse_page_token(token: &str, total: u32) -> Result<Vec<u32>, String> {
    let t = token.trim();
    if t.is_empty() {
        return Err("empty page token".to_string());
    }
    if let Some((a, b)) = t.split_once('-') {
        let start: u32 = a
            .trim()
            .parse()
            .map_err(|_| format!("invalid page number '{}'", a.trim()))?;
        let end: u32 = b
            .trim()
            .parse()
            .map_err(|_| format!("invalid page number '{}'", b.trim()))?;
        if start == 0 || end == 0 || start > end || end > total {
            return Err(format!(
                "invalid page range '{t}' (document has {total} pages, 1-based)"
            ));
        }
        return Ok((start..=end).collect());
    }
    let page: u32 = t
        .parse()
        .map_err(|_| format!("invalid page number '{t}'"))?;
    if page == 0 || page > total {
        return Err(format!(
            "page {page} out of range (document has {total} pages, 1-based)"
        ));
    }
    Ok(vec![page])
}

/// Parses a 1-based page selection such as `"1-3,5"`. Returns the selected pages
/// (deduplicated, in request order) and whether selection was truncated to `PDF_MAX_PAGES`.
fn parse_page_selection(spec: Option<&str>, total: u32) -> Result<(Vec<u32>, bool), String> {
    if total == 0 {
        return Err("PDF has no pages".to_string());
    }
    let explicit = spec.map(str::trim).filter(|s| !s.is_empty()).is_some();
    let raw = match spec.map(str::trim).filter(|s| !s.is_empty()) {
        Some(s) => s.to_string(),
        None => format!("1-{}", total.min(PDF_MAX_PAGES as u32)),
    };
    let mut pages: Vec<u32> = Vec::new();
    for token in raw.split(',') {
        for p in parse_page_token(token, total)? {
            if !pages.contains(&p) {
                pages.push(p);
            }
        }
    }
    if pages.is_empty() {
        return Err("page selection is empty".to_string());
    }
    let truncated = pages.len() > PDF_MAX_PAGES || (!explicit && total > PDF_MAX_PAGES as u32);
    if truncated {
        pages.truncate(PDF_MAX_PAGES);
    }
    Ok((pages, truncated))
}

fn pdf_tool_output(program: &str, args: &[String], timeout_secs: u64) -> Result<String, String> {
    let out = Command::new("timeout")
        .arg(format!("{timeout_secs}s"))
        .arg(program)
        .args(args)
        .output()
        .map_err(|e| format!("failed to run {program}: {e}"))?;
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if out.status.success() {
        return Ok(stdout);
    }
    let code = out.status.code().unwrap_or(-1);
    if code == 124 {
        return Err(format!("{program} timed out after {timeout_secs}s"));
    }
    if code == 127 || stderr.contains("No such file or directory") {
        return Err(format!("{program} is not installed"));
    }
    let msg = stderr
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .take(3)
        .collect::<Vec<_>>()
        .join(" | ");
    Err(if msg.is_empty() {
        format!("{program} exited with status {code}")
    } else {
        format!("{program}: {msg}")
    })
}

fn format_page_ranges(pages: &[u32]) -> String {
    let mut parts: Vec<String> = Vec::new();
    let mut i = 0;
    while i < pages.len() {
        let start = pages[i];
        let mut end = start;
        while i + 1 < pages.len() && pages.get(i + 1) == Some(&(end + 1)) {
            i += 1;
            end = pages[i];
        }
        if start == end {
            parts.push(start.to_string());
        } else {
            parts.push(format!("{start}-{end}"));
        }
        i += 1;
    }
    parts.join(",")
}

fn view_pdf(args: &Value, path: &Path, size: u64, ctx: &ToolContext) -> ToolOutput {
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let abs_arg = abs.display().to_string();
    let info_out = match pdf_tool_output("pdfinfo", &[abs_arg.clone()], 10) {
        Ok(s) => s,
        Err(err) => {
            return ToolOutput::err(format!(
                "PDF: {}\nPDF info unavailable: {err} (install poppler-utils: pdfinfo/pdftotext/pdftoppm)",
                display_rel_path(&ctx.workspace, path)
            ));
        }
    };
    let info = parse_pdf_info(&info_out);
    if info.pages == 0 {
        return ToolOutput::err(format!(
            "PDF: {}\nPDF info unavailable: pdfinfo reported no pages",
            display_rel_path(&ctx.workspace, path)
        ));
    }
    let (pages, truncated) = match parse_page_selection(args["pages"].as_str(), info.pages) {
        Ok(v) => v,
        Err(err) => {
            return ToolOutput::err(format!(
                "PDF: {}\nInvalid pages selection: {err}",
                display_rel_path(&ctx.workspace, path)
            ));
        }
    };

    let mut out = String::new();
    out.push_str(&format!("PDF: {}\n", display_rel_path(&ctx.workspace, path)));
    out.push_str("Format: PDF\n");
    out.push_str(&format!("Bytes: {} ({})\n", size, format_bytes(size)));
    let mut meta_bits = vec![format!("{} page(s)", info.pages)];
    if let Some(ps) = &info.page_size {
        meta_bits.push(format!("page size {ps}"));
    }
    if let Some(title) = &info.title {
        meta_bits.push(format!("title: {title}"));
    }
    out.push_str(&format!("Info: {}\n", meta_bits.join(", ")));
    out.push_str(&format!(
        "Pages: {} of {} (max {}{})\n",
        format_page_ranges(&pages),
        info.pages,
        PDF_MAX_PAGES,
        if truncated { ", truncated" } else { "" }
    ));

    // 1) Embedded text layer (fast, no OCR).
    let mut text_blocks: Vec<(u32, String)> = Vec::new();
    let mut text_err: Option<String> = None;
    for page in &pages {
        let page_arg = page.to_string();
        let args_text = vec![
            "-layout".to_string(),
            "-enc".to_string(),
            "UTF-8".to_string(),
            "-f".to_string(),
            page_arg.clone(),
            "-l".to_string(),
            page_arg,
            abs_arg.clone(),
            "-".to_string(),
        ];
        match pdf_tool_output("pdftotext", &args_text, 15) {
            Ok(text) => {
                let trimmed = text.trim_end_matches(['\n', '\r', '\x0c']).to_string();
                if !trimmed.trim().is_empty() {
                    text_blocks.push((*page, trimmed));
                }
            }
            Err(err) => {
                if text_err.is_none() {
                    text_err = Some(err);
                }
                break;
            }
        }
    }
    if !text_blocks.is_empty() {
        out.push_str("Text (pdftotext):\n");
        let mut text_budget = PDF_TEXT_MAX_BYTES;
        for (page, text) in &text_blocks {
            let header = format!("--- page {page} ---\n");
            out.push_str(&header);
            let limited = limit_text(text, text_budget);
            out.push_str(&limited);
            out.push('\n');
            text_budget = text_budget.saturating_sub(limited.len().min(text_budget));
            if text_budget == 0 {
                out.push_str("[PDF text truncated]\n");
                break;
            }
        }
    } else if let Some(err) = text_err {
        out.push_str(&format!("Text unavailable: {err}\n"));
    } else {
        out.push_str("Text: no embedded text layer detected\n");
    }

    // 2) OCR: automatic for scanned PDFs, forced by `ocr: true`, disabled by `ocr: false`.
    let ocr_arg = args.get("ocr").and_then(Value::as_bool);
    let want_ocr = match ocr_arg {
        Some(false) => false,
        Some(true) => true,
        None => text_blocks.is_empty(),
    };
    if !want_ocr {
        if !text_blocks.is_empty() && ocr_arg.is_none() {
            out.push_str("OCR: skipped (embedded text; pass ocr=true to force)\n");
        } else if ocr_arg == Some(false) {
            out.push_str("OCR: disabled\n");
        }
    } else {
        let requested = args["lang"].as_str().map(str::trim).unwrap_or("");
        let lang = match resolve_lang(requested) {
            Ok(l) => l,
            Err(err) => {
                out.push_str(&format!("OCR: skipped ({err})\n"));
                return ToolOutput::ok(out);
            }
        };
        out.push_str(&format!("OCR (pdftoppm {PDF_RENDER_DPI} dpi + tesseract {lang}):\n"));
        let nonce = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_dir = std::env::temp_dir().join(format!(
            "apsis-pdf-{}-{nonce}",
            std::process::id()
        ));
        if let Err(e) = fs::create_dir_all(&tmp_dir) {
            out.push_str(&format!("OCR unavailable: failed to create temp dir: {e}\n"));
            return ToolOutput::ok(out);
        }
        let mut ocred = 0usize;
        let mut ocr_err: Option<String> = None;
        for page in &pages {
            let prefix = tmp_dir.join(format!("page-{page}"));
            let page_arg = page.to_string();
            let args_render = vec![
                "-r".to_string(),
                PDF_RENDER_DPI.to_string(),
                "-f".to_string(),
                page_arg.clone(),
                "-l".to_string(),
                page_arg.clone(),
                "-png".to_string(),
                "-singlefile".to_string(),
                abs_arg.clone(),
                prefix.display().to_string(),
            ];
            if let Err(err) = pdf_tool_output("pdftoppm", &args_render, 25) {
                ocr_err = Some(err);
                break;
            }
            let png = prefix.with_extension("png");
            match run_tesseract(&png, &lang) {
                Ok(text) => {
                    let trimmed = text.trim().to_string();
                    out.push_str(&format!("--- page {page} ---\n"));
                    if trimmed.is_empty() {
                        out.push_str("(no text detected)\n");
                    } else {
                        out.push_str(&limit_text(&trimmed, OCR_OUTPUT_MAX_BYTES));
                        out.push('\n');
                    }
                    ocred += 1;
                }
                Err(err) => {
                    ocr_err = Some(err);
                    break;
                }
            }
        }
        let _ = fs::remove_dir_all(&tmp_dir);
        if let Some(err) = ocr_err {
            if ocred == 0 {
                out.push_str(&format!("OCR unavailable: {err}\n"));
            } else {
                out.push_str(&format!("OCR stopped after {ocred} page(s): {err}\n"));
            }
        }
    }

    ToolOutput::ok(out)
}

fn limit_text(text: &str, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    let cut = floor_char_boundary(text, max_bytes);
    format!("{}... [truncated]", &text[..cut])
}

fn orientation_label(code: u16) -> &'static str {
    match code {
        2 => "flip horizontal",
        3 => "rotate 180",
        4 => "flip vertical",
        5 => "transpose",
        6 => "rotate 90 CW",
        7 => "transverse",
        8 => "rotate 90 CCW",
        _ => "unknown",
    }
}

fn resolve_lang(requested: &str) -> Result<String, String> {
    if !requested.is_empty() {
        if requested.len() > 64
            || !requested
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b == b'+' || b == b'_' || b == b'-')
        {
            return Err("invalid lang parameter".to_string());
        }
        return Ok(requested.to_string());
    }
    let langs = tesseract_languages();
    let has = |name: &str| langs.iter().any(|l| l == name);
    if has("rus") && has("eng") {
        Ok("rus+eng".to_string())
    } else if has("rus") {
        Ok("rus".to_string())
    } else if has("eng") {
        Ok("eng".to_string())
    } else if let Some(first) = langs.first() {
        Ok(first.clone())
    } else {
        Ok("eng".to_string())
    }
}

fn tesseract_languages() -> &'static Vec<String> {
    static CACHE: OnceLock<Vec<String>> = OnceLock::new();
    CACHE.get_or_init(|| {
        let Ok(out) = Command::new("tesseract").arg("--list-langs").output() else {
            return Vec::new();
        };
        if !out.status.success() {
            return Vec::new();
        }
        let text = String::from_utf8_lossy(&out.stdout);
        text.lines()
            .skip(1)
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .map(ToOwned::to_owned)
            .collect()
    })
}

fn run_tesseract(path: &Path, lang: &str) -> Result<String, String> {
    // Resolve to an absolute path so a leading dash in a relative name cannot be parsed as a flag.
    let abs = fs::canonicalize(path).unwrap_or_else(|_| path.to_path_buf());
    let output = Command::new("tesseract")
        .arg(&abs)
        .arg("stdout")
        .arg("-l")
        .arg(lang)
        .output();
    let output = match output {
        Ok(out) => out,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err("tesseract is not installed".to_string());
        }
        Err(e) => return Err(format!("failed to run tesseract: {e}")),
    };
    if !output.status.success() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let msg = stderr
            .lines()
            .map(str::trim)
            .filter(|l| !l.is_empty())
            .take(3)
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(if msg.is_empty() {
            format!("tesseract exited with {}", output.status)
        } else {
            msg
        });
    }
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

fn parse_image(bytes: &[u8]) -> Option<ImageMetadata> {
    let head = &bytes[..bytes.len().min(HEAD_READ_MAX_BYTES)];
    if head.starts_with(b"\x89PNG\r\n\x1a\n") {
        return parse_png(head);
    }
    if head.starts_with(&[0xFF, 0xD8]) {
        return parse_jpeg(head);
    }
    if head.starts_with(b"GIF87a") || head.starts_with(b"GIF89a") {
        return parse_gif(head);
    }
    if head.len() >= 16 && &head[0..4] == b"RIFF" && &head[8..12] == b"WEBP" {
        return parse_webp(head);
    }
    if head.starts_with(b"BM") {
        return parse_bmp(head);
    }
    if head.starts_with(b"II*\x00") || head.starts_with(b"MM\x00*") {
        return parse_tiff(head);
    }
    if looks_like_svg(head) {
        return parse_svg(head);
    }
    None
}

fn parse_png(b: &[u8]) -> Option<ImageMetadata> {
    if b.len() < 24 || &b[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes([b[16], b[17], b[18], b[19]]);
    let height = u32::from_be_bytes([b[20], b[21], b[22], b[23]]);
    let mut detail = String::new();
    if b.len() > 25 {
        let color = match b[25] {
            0 => "grayscale",
            2 => "RGB",
            3 => "palette",
            4 => "grayscale+alpha",
            6 => "RGBA",
            _ => "unknown color type",
        };
        detail = format!("color: {color}");
        if b.len() > 24 && (b[24] == 16 || b[24] == 8) {
            detail.push_str(&format!(", bit depth: {}", b[24]));
        }
    }
    Some(ImageMetadata {
        kind: ImageKind::Png,
        width: Some(width),
        height: Some(height),
        detail,
        orientation: None,
    })
}

fn parse_jpeg(b: &[u8]) -> Option<ImageMetadata> {
    let mut pos = 2usize;
    let mut width = None;
    let mut height = None;
    let mut detail = String::new();
    let mut orientation = None;
    while pos + 3 < b.len() {
        if b[pos] != 0xFF {
            pos += 1;
            continue;
        }
        let mut marker_pos = pos + 1;
        while marker_pos < b.len() && b[marker_pos] == 0xFF {
            marker_pos += 1;
        }
        if marker_pos >= b.len() {
            break;
        }
        let marker = b[marker_pos];
        pos = marker_pos + 1;
        if marker == 0xD8 || marker == 0xD9 || marker == 0x01 || (0xD0..=0xD7).contains(&marker) {
            continue;
        }
        if pos + 2 > b.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([b[pos], b[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > b.len() {
            break;
        }
        let payload = &b[pos + 2..pos + seg_len];
        if matches!(
            marker,
            0xC0 | 0xC1
                | 0xC2
                | 0xC3
                | 0xC5
                | 0xC6
                | 0xC7
                | 0xC9
                | 0xCA
                | 0xCB
                | 0xCD
                | 0xCE
                | 0xCF
        ) && payload.len() >= 5
        {
            let precision = payload[0];
            height = Some(u16::from_be_bytes([payload[1], payload[2]]) as u32);
            width = Some(u16::from_be_bytes([payload[3], payload[4]]) as u32);
            let components = payload.get(5).copied().unwrap_or(0);
            detail = format!("precision: {precision} bit, components: {components}");
        } else if marker == 0xE1 && orientation.is_none() {
            if let Some(o) = parse_exif_orientation(payload) {
                orientation = Some(o);
            }
        } else if marker == 0xDA {
            // Start of scan: headers are done.
            break;
        }
        pos += seg_len;
    }
    Some(ImageMetadata {
        kind: ImageKind::Jpeg,
        width,
        height,
        detail,
        orientation,
    })
}

fn parse_exif_orientation(payload: &[u8]) -> Option<u16> {
    if payload.len() < 14 || &payload[0..6] != b"Exif\0\0" {
        return None;
    }
    let tiff = &payload[6..];
    if tiff.len() < 8 {
        return None;
    }
    let little = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let u16_at = |at: usize| -> Option<u16> {
        let slice = tiff.get(at..at + 2)?;
        Some(if little {
            u16::from_le_bytes([slice[0], slice[1]])
        } else {
            u16::from_be_bytes([slice[0], slice[1]])
        })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let slice = tiff.get(at..at + 4)?;
        Some(if little {
            u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]])
        } else {
            u32::from_be_bytes([slice[0], slice[1], slice[2], slice[3]])
        })
    };
    let ifd_offset = u32_at(4)? as usize;
    let count = u16_at(ifd_offset)? as usize;
    for i in 0..count.min(64) {
        let entry = ifd_offset + 2 + i * 12;
        let tag = u16_at(entry)?;
        if tag == 0x0112 {
            return u16_at(entry + 8);
        }
    }
    None
}

fn parse_gif(b: &[u8]) -> Option<ImageMetadata> {
    if b.len() < 10 {
        return None;
    }
    let width = u16::from_le_bytes([b[6], b[7]]) as u32;
    let height = u16::from_le_bytes([b[8], b[9]]) as u32;
    let version = if b[3] == b'9' { "89a" } else { "87a" };
    Some(ImageMetadata {
        kind: ImageKind::Gif,
        width: Some(width),
        height: Some(height),
        detail: format!("version: GIF{version}"),
        orientation: None,
    })
}

fn read_u24_le(b: &[u8], at: usize) -> Option<u32> {
    let s = b.get(at..at + 3)?;
    Some(s[0] as u32 | (s[1] as u32) << 8 | (s[2] as u32) << 16)
}

fn parse_webp(b: &[u8]) -> Option<ImageMetadata> {
    if b.len() < 16 {
        return None;
    }
    let chunk = &b[12..16];
    let (width, height, detail) = if chunk == b"VP8X" && b.len() >= 30 {
        let w = read_u24_le(b, 24)? + 1;
        let h = read_u24_le(b, 27)? + 1;
        let flags = b[20];
        let mut bits = Vec::new();
        if flags & 0x10 != 0 {
            bits.push("alpha");
        }
        if flags & 0x02 != 0 {
            bits.push("animation");
        }
        let detail = if bits.is_empty() {
            "extended VP8X".to_string()
        } else {
            format!("extended VP8X ({})", bits.join(", "))
        };
        (Some(w), Some(h), detail)
    } else if chunk == b"VP8 " && b.len() >= 30 {
        let w = u16::from_le_bytes([b[26], b[27]]) as u32 & 0x3FFF;
        let h = u16::from_le_bytes([b[28], b[29]]) as u32 & 0x3FFF;
        (Some(w), Some(h), "lossy VP8".to_string())
    } else if chunk == b"VP8L" && b.len() >= 25 {
        let bits = u32::from_le_bytes([b[21], b[22], b[23], b[24]]);
        let w = (bits & 0x3FFF) + 1;
        let h = ((bits >> 14) & 0x3FFF) + 1;
        (Some(w), Some(h), "lossless VP8L".to_string())
    } else {
        (None, None, "unknown WebP chunk".to_string())
    };
    Some(ImageMetadata {
        kind: ImageKind::Webp,
        width,
        height,
        detail,
        orientation: None,
    })
}

fn parse_bmp(b: &[u8]) -> Option<ImageMetadata> {
    if b.len() < 30 {
        return None;
    }
    let width = i32::from_le_bytes([b[18], b[19], b[20], b[21]]).unsigned_abs();
    let height_raw = i32::from_le_bytes([b[22], b[23], b[24], b[25]]);
    let height = height_raw.unsigned_abs();
    let bpp = u16::from_le_bytes([b[28], b[29]]);
    let mut detail = format!("bits per pixel: {bpp}");
    if height_raw < 0 {
        detail.push_str(", top-down");
    }
    Some(ImageMetadata {
        kind: ImageKind::Bmp,
        width: Some(width),
        height: Some(height),
        detail,
        orientation: None,
    })
}

fn parse_tiff(b: &[u8]) -> Option<ImageMetadata> {
    if b.len() < 8 {
        return None;
    }
    let little = b[0] == b'I';
    let u16_at = |at: usize| -> Option<u16> {
        let s = b.get(at..at + 2)?;
        Some(if little {
            u16::from_le_bytes([s[0], s[1]])
        } else {
            u16::from_be_bytes([s[0], s[1]])
        })
    };
    let u32_at = |at: usize| -> Option<u32> {
        let s = b.get(at..at + 4)?;
        Some(if little {
            u32::from_le_bytes([s[0], s[1], s[2], s[3]])
        } else {
            u32::from_be_bytes([s[0], s[1], s[2], s[3]])
        })
    };
    let ifd_offset = u32_at(4)? as usize;
    let count = u16_at(ifd_offset)? as usize;
    let mut width = None;
    let mut height = None;
    let mut orientation = None;
    for i in 0..count.min(128) {
        let entry = ifd_offset + 2 + i * 12;
        let tag = u16_at(entry)?;
        let field_type = u16_at(entry + 2)?;
        let value_count = u32_at(entry + 4)?;
        if value_count == 0 {
            continue;
        }
        let value = match field_type {
            3 => u16_at(entry + 8).map(|v| v as u32),
            4 => u32_at(entry + 8),
            _ => continue,
        };
        match tag {
            256 => width = value,
            257 => height = value,
            274 => orientation = value.map(|v| v as u16),
            _ => {}
        }
    }
    Some(ImageMetadata {
        kind: ImageKind::Tiff,
        width,
        height,
        detail: "TIFF IFD0".to_string(),
        orientation,
    })
}

fn looks_like_svg(b: &[u8]) -> bool {
    let probe = &b[..b.len().min(512)];
    let text = String::from_utf8_lossy(probe);
    let lower = text.to_ascii_lowercase();
    let trimmed = lower.trim_start();
    trimmed.starts_with("<svg") || (trimmed.starts_with("<?xml") && lower.contains("<svg"))
}

fn parse_svg(b: &[u8]) -> Option<ImageMetadata> {
    let text = String::from_utf8_lossy(&b[..b.len().min(16_384)]);
    let open_end = text.find("<svg")?;
    let close = text[open_end..].find('>').map(|i| open_end + i)?;
    let tag = &text[open_end..close];
    let width = parse_svg_length(find_attr(tag, "width"));
    let height = parse_svg_length(find_attr(tag, "height"));
    let mut detail = String::from("vector");
    if let Some(view_box) = find_attr(tag, "viewBox").or_else(|| find_attr(tag, "viewbox")) {
        detail.push_str(&format!(", viewBox: {}", view_box.trim()));
    }
    Some(ImageMetadata {
        kind: ImageKind::Svg,
        width,
        height,
        detail,
        orientation: None,
    })
}

fn find_attr<'a>(tag: &'a str, name: &str) -> Option<&'a str> {
    let lower = tag.to_ascii_lowercase();
    let needle = format!("{name}=\"");
    let idx = lower.find(&needle)?;
    let start = idx + needle.len();
    let end = tag[start..].find('"')?;
    Some(&tag[start..start + end])
}

fn parse_svg_length(raw: Option<&str>) -> Option<u32> {
    let value = raw?.trim();
    let digits: String = value
        .chars()
        .take_while(|c| c.is_ascii_digit() || *c == '.')
        .collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<f64>().ok().map(|v| v.round() as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn temp_ctx(label: &str) -> ToolContext {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = std::env::temp_dir().join(format!(
            "apsis-image-{label}-{}-{nanos}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        ToolContext {
            workspace: dir.clone(),
            session_dir: dir.join("session"),
            seq: 1,
            read_default_lines: 300,
            read_max_bytes: 24_576,
            spill_max_bytes: 200_000,
            bash_timeout_ms: 5_000,
            cancel: std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    fn png_header(width: u32, height: u32) -> Vec<u8> {
        let mut b = vec![0x89, b'P', b'N', b'G', 0x0D, 0x0A, 0x1A, 0x0A];
        b.extend_from_slice(&[0, 0, 0, 13]);
        b.extend_from_slice(b"IHDR");
        b.extend_from_slice(&width.to_be_bytes());
        b.extend_from_slice(&height.to_be_bytes());
        b.extend_from_slice(&[8, 6, 0, 0, 0]);
        b
    }

    #[test]
    fn parses_png_gif_bmp_webp_tiff_svg_headers() {
        let png = parse_image(&png_header(1440, 900)).unwrap();
        assert_eq!(png.kind, ImageKind::Png);
        assert_eq!((png.width, png.height), (Some(1440), Some(900)));
        assert!(png.detail.contains("RGBA"));

        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&(320u16).to_le_bytes());
        gif.extend_from_slice(&(200u16).to_le_bytes());
        let g = parse_image(&gif).unwrap();
        assert_eq!((g.kind, g.width, g.height), (ImageKind::Gif, Some(320), Some(200)));

        let mut bmp = vec![0u8; 54];
        bmp[0] = b'B';
        bmp[1] = b'M';
        bmp[18..22].copy_from_slice(&64i32.to_le_bytes());
        bmp[22..26].copy_from_slice(&48i32.to_le_bytes());
        bmp[28..30].copy_from_slice(&24u16.to_le_bytes());
        let m = parse_image(&bmp).unwrap();
        assert_eq!((m.kind, m.width, m.height), (ImageKind::Bmp, Some(64), Some(48)));
        assert!(m.detail.contains("24"));

        let mut webp = Vec::new();
        webp.extend_from_slice(b"RIFF");
        webp.extend_from_slice(&[0u8; 4]);
        webp.extend_from_slice(b"WEBP");
        webp.extend_from_slice(b"VP8X");
        webp.extend_from_slice(&[0u8; 4]);
        webp.extend_from_slice(&[0u8; 4]); // flags + reserved
        webp.extend_from_slice(&[99, 0, 0]); // width - 1
        webp.extend_from_slice(&[59, 0, 0]); // height - 1
        let w = parse_image(&webp).unwrap();
        assert_eq!((w.width, w.height), (Some(100), Some(60)));

        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II*\0");
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&2u16.to_le_bytes());
        tiff.extend_from_slice(&256u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&640u32.to_le_bytes());
        tiff.extend_from_slice(&257u16.to_le_bytes());
        tiff.extend_from_slice(&4u16.to_le_bytes());
        tiff.extend_from_slice(&1u32.to_le_bytes());
        tiff.extend_from_slice(&480u32.to_le_bytes());
        let t = parse_image(&tiff).unwrap();
        assert_eq!((t.kind, t.width, t.height), (ImageKind::Tiff, Some(640), Some(480)));

        let svg = br#"<svg xmlns="http://www.w3.org/2000/svg" width="120" height="80" viewBox="0 0 120 80"></svg>"#;
        let s = parse_image(svg).unwrap();
        assert_eq!((s.kind, s.width, s.height), (ImageKind::Svg, Some(120), Some(80)));
    }

    #[test]
    fn parses_jpeg_dimensions_and_exif_orientation() {
        // Minimal JPEG: SOI, APP1 EXIF orientation=6, SOF0 800x600, EOI.
        let mut exif_payload = b"Exif\0\0II*\0".to_vec();
        exif_payload.extend_from_slice(&8u32.to_le_bytes()); // IFD0 offset
        exif_payload.extend_from_slice(&1u16.to_le_bytes()); // 1 entry
        exif_payload.extend_from_slice(&0x0112u16.to_le_bytes());
        exif_payload.extend_from_slice(&3u16.to_le_bytes());
        exif_payload.extend_from_slice(&1u32.to_le_bytes());
        exif_payload.extend_from_slice(&6u16.to_le_bytes());
        exif_payload.extend_from_slice(&[0u8; 2]);
        exif_payload.extend_from_slice(&0u32.to_le_bytes()); // next IFD

        let mut jpeg = vec![0xFF, 0xD8];
        jpeg.push(0xFF);
        jpeg.push(0xE1);
        let app1_len = (exif_payload.len() + 2) as u16;
        jpeg.extend_from_slice(&app1_len.to_be_bytes());
        jpeg.extend_from_slice(&exif_payload);
        // SOF0: len=17, precision=8, height=600, width=800, components=3 + 3*3 bytes.
        jpeg.extend_from_slice(&[0xFF, 0xC0]);
        jpeg.extend_from_slice(&17u16.to_be_bytes());
        jpeg.push(8);
        jpeg.extend_from_slice(&600u16.to_be_bytes());
        jpeg.extend_from_slice(&800u16.to_be_bytes());
        jpeg.push(3);
        jpeg.extend_from_slice(&[1, 0x22, 0, 2, 0x11, 1, 3, 0x11, 1]);
        jpeg.extend_from_slice(&[0xFF, 0xD9]);

        let m = parse_image(&jpeg).unwrap();
        assert_eq!(m.kind, ImageKind::Jpeg);
        assert_eq!((m.width, m.height), (Some(800), Some(600)));
        assert_eq!(m.orientation, Some(6));
        assert!(m.detail.contains("components: 3"));
    }

    #[test]
    fn view_image_reports_errors_and_ocr_without_tesseract_crash() {
        let ctx = temp_ctx("view");
        let img = ctx.workspace.join("tiny.png");
        fs::write(&img, png_header(16, 8)).unwrap();

        let out = view_image(&json!({"path": "tiny.png", "ocr": false}), &ctx);
        assert!(!out.is_error);
        assert!(out.content.contains("Format: PNG, 16x8 px"));
        assert!(!out.content.contains("OCR"));

        let missing = view_image(&json!({"path": "nope.png"}), &ctx);
        assert!(missing.is_error);

        let not_image = ctx.workspace.join("notes.txt");
        fs::write(&not_image, b"plain text").unwrap();
        let bad = view_image(&json!({"path": "notes.txt"}), &ctx);
        assert!(bad.is_error);
        assert!(bad.content.contains("unsupported image format"));

        let bad_lang = view_image(&json!({"path": "tiny.png", "lang": "eng; rm -rf /"}), &ctx);
        assert!(!bad_lang.is_error);
        assert!(bad_lang.content.contains("OCR: skipped"));

        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    #[test]
    fn ocr_extracts_text_when_imagemagick_and_tesseract_exist() {
        let have_tools = Command::new("tesseract").arg("--version").output().is_ok()
            && Command::new("magick").arg("-version").output().is_ok();
        if !have_tools {
            return;
        }
        let ctx = temp_ctx("ocr");
        let img = ctx.workspace.join("hello.png");
        let status = Command::new("magick")
            .args([
                "-size",
                "640x140",
                "xc:white",
                "-font",
                "DejaVu-Sans",
                "-pointsize",
                "72",
                "-fill",
                "black",
                "-gravity",
                "center",
                "-annotate",
                "+0+0",
                "HELLO APSIS",
            ])
            .arg(&img)
            .status();
        let Ok(status) = status else {
            return;
        };
        if !status.success() {
            let _ = fs::remove_dir_all(&ctx.workspace);
            return;
        }
        let out = view_image(&json!({"path": "hello.png", "lang": "eng"}), &ctx);
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("Format: PNG"), "{}", out.content);
        assert!(out.content.contains("HELLO"), "{}", out.content);
        let _ = fs::remove_dir_all(&ctx.workspace);
    }

    fn minimal_pdf(pages: &[&str]) -> Vec<u8> {
        let mut objects: Vec<Vec<u8>> = Vec::new();
        objects.push(b"<< /Type /Catalog /Pages 2 0 R >>".to_vec());
        let kids: Vec<String> = (0..pages.len())
            .map(|i| format!("{} 0 R", 4 + i * 2))
            .collect();
        objects.push(
            format!(
                "<< /Type /Pages /Kids [{}] /Count {} >>",
                kids.join(" "),
                pages.len()
            )
            .into_bytes(),
        );
        objects.push(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>".to_vec());
        for (i, text) in pages.iter().enumerate() {
            let content_obj = 5 + i * 2;
            objects.push(format!("<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Resources << /Font << /F1 3 0 R >> >> /Contents {content_obj} 0 R >>").into_bytes());
            let escaped = text.replace('\\', "\\\\").replace('(', "\\(").replace(')', "\\)");
            let stream = format!("BT /F1 36 Tf 60 700 Td ({escaped}) Tj ET");
            objects.push(
                format!("<< /Length {} >>\nstream\n{}\nendstream", stream.len(), stream)
                    .into_bytes(),
            );
        }
        let mut out = b"%PDF-1.4\n%\xE2\xE3\xCF\xD3\n".to_vec();
        let mut offsets = vec![0usize; objects.len() + 1];
        for (i, obj) in objects.iter().enumerate() {
            offsets[i + 1] = out.len();
            out.extend_from_slice(format!("{} 0 obj\n", i + 1).as_bytes());
            out.extend_from_slice(obj);
            out.extend_from_slice(b"\nendobj\n");
        }
        let xref = out.len();
        out.extend_from_slice(format!("xref\n0 {}\n", objects.len() + 1).as_bytes());
        out.extend_from_slice(b"0000000000 65535 f \n");
        for off in &offsets[1..] {
            out.extend_from_slice(format!("{off:010} 00000 n \n").as_bytes());
        }
        out.extend_from_slice(
            format!(
                "trailer\n<< /Size {} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n",
                objects.len() + 1
            )
            .as_bytes(),
        );
        out
    }

    #[test]
    fn parses_pdf_page_selection_and_info() {
        let (pages, truncated) = parse_page_selection(Some("1-2,4,2"), 5).unwrap();
        assert_eq!(pages, vec![1, 2, 4]);
        assert!(!truncated);
        let (default_pages, truncated) = parse_page_selection(None, 12).unwrap();
        assert_eq!(default_pages, (1..=PDF_MAX_PAGES as u32).collect::<Vec<_>>());
        assert!(truncated);
        let (all, truncated) = parse_page_selection(None, 3).unwrap();
        assert_eq!(all, vec![1, 2, 3]);
        assert!(!truncated);
        assert!(parse_page_selection(Some("0"), 3).is_err());
        assert!(parse_page_selection(Some("4"), 3).is_err());
        assert!(parse_page_selection(Some("3-1"), 3).is_err());
        assert!(parse_page_selection(Some("a-b"), 3).is_err());

        let info = parse_pdf_info(
            "Title:          Demo Doc\nPages:          4\nPage size:      595 x 842 pts (A4)\n",
        );
        assert_eq!(info.pages, 4);
        assert_eq!(info.title.as_deref(), Some("Demo Doc"));
        assert_eq!(info.page_size.as_deref(), Some("595 x 842 pts (A4)"));
    }

    #[test]
    fn view_image_extracts_pdf_text_and_pages() {
        let have_pdf = Command::new("pdfinfo").arg("-v").output().is_ok();
        if !have_pdf {
            return;
        }
        let ctx = temp_ctx("pdf");
        let pdf = ctx.workspace.join("sample.pdf");
        fs::write(&pdf, minimal_pdf(&["Hello Apsis PDF", "Second page only"])).unwrap();

        let out = view_image(&json!({"path": "sample.pdf"}), &ctx);
        assert!(!out.is_error, "{}", out.content);
        assert!(out.content.contains("PDF: sample.pdf"), "{}", out.content);
        assert!(out.content.contains("Format: PDF"), "{}", out.content);
        assert!(out.content.contains("2 page(s)"), "{}", out.content);
        assert!(out.content.contains("Pages: 1-2 of 2"), "{}", out.content);
        assert!(out.content.contains("Hello Apsis PDF"), "{}", out.content);
        assert!(out.content.contains("Second page only"), "{}", out.content);
        assert!(
            out.content.contains("OCR: skipped (embedded text; pass ocr=true to force)"),
            "{}",
            out.content
        );

        let second = view_image(&json!({"path": "sample.pdf", "pages": "2"}), &ctx);
        assert!(!second.is_error, "{}", second.content);
        assert!(second.content.contains("Pages: 2 of 2"), "{}", second.content);
        assert!(!second.content.contains("Hello Apsis PDF"), "{}", second.content);
        assert!(second.content.contains("Second page only"), "{}", second.content);

        let bad = view_image(&json!({"path": "sample.pdf", "pages": "9"}), &ctx);
        assert!(bad.is_error);
        assert!(bad.content.contains("Invalid pages selection"), "{}", bad.content);

        // Forced OCR path when poppler render + tesseract are available.
        if Command::new("pdftoppm").arg("-v").output().is_ok()
            && Command::new("tesseract").arg("--version").output().is_ok()
        {
            let ocr = view_image(
                &json!({"path": "sample.pdf", "pages": "1", "ocr": true, "lang": "eng"}),
                &ctx,
            );
            assert!(!ocr.is_error, "{}", ocr.content);
            assert!(ocr.content.contains("OCR (pdftoppm 150 dpi + tesseract eng):"), "{}", ocr.content);
            assert!(
                !ocr.content.contains("OCR unavailable"),
                "OCR should run: {}",
                ocr.content
            );
        }
        let _ = fs::remove_dir_all(&ctx.workspace);
    }
}

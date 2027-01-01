//! Exact Apsis true-color ANSI palette synchronized with `gui/theme.blood`.

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rgb(pub u8, pub u8, pub u8);

pub const VOID: Rgb = Rgb(5, 8, 7);          // #050807
pub const SURFACE: Rgb = Rgb(8, 13, 11);     // #080D0B
pub const WELL: Rgb = Rgb(10, 16, 14);       // #0A100E
pub const TEAL: Rgb = Rgb(60, 168, 135);     // #3CA887
pub const TEAL_HI: Rgb = Rgb(98, 198, 166);  // #62C6A6
#[allow(dead_code)]
pub const TEAL_DEEP: Rgb = Rgb(21, 88, 67);  // #155843
pub const AMBER: Rgb = Rgb(217, 155, 38);    // #D99B26
pub const ERR: Rgb = Rgb(217, 83, 79);       // #D9534F
pub const INK: Rgb = Rgb(241, 245, 244);     // #F1F5F4
pub const SEC: Rgb = Rgb(168, 181, 176);     // #A8B5B0
pub const MUTE: Rgb = Rgb(117, 132, 126);    // #75847E
pub const MUTED: Rgb = Rgb(95, 110, 104);    // #5F6E68
pub const WHISPER: Rgb = Rgb(56, 67, 63);    // #38433F
#[allow(dead_code)]
pub const RULE_QUIET: Rgb = Rgb(20, 29, 26); // #141D1A
#[allow(dead_code)]
pub const RULE_FRAME: Rgb = Rgb(28, 36, 33); // #1C2421

pub const RESET: &str = "\x1b[0m";

pub fn fg(c: Rgb) -> String {
    format!("\x1b[38;2;{};{};{}m", c.0, c.1, c.2)
}

pub fn bg(c: Rgb) -> String {
    format!("\x1b[48;2;{};{};{}m", c.0, c.1, c.2)
}

pub fn style(text: &str, color: Rgb, bold: bool) -> String {
    if bold {
        format!("\x1b[1;38;2;{};{};{}m{text}{RESET}", color.0, color.1, color.2)
    } else {
        format!("\x1b[38;2;{};{};{}m{text}{RESET}", color.0, color.1, color.2)
    }
}

pub fn style_on(text: &str, color: Rgb, back: Rgb, bold: bool) -> String {
    if bold {
        format!(
            "\x1b[1;38;2;{};{};{};48;2;{};{};{}m{text}{RESET}",
            color.0, color.1, color.2, back.0, back.1, back.2
        )
    } else {
        format!(
            "\x1b[38;2;{};{};{};48;2;{};{};{}m{text}{RESET}",
            color.0, color.1, color.2, back.0, back.1, back.2
        )
    }
}

/// Approximate visible terminal column width (ignoring ANSI CSI escape sequences).
pub fn visible_width(s: &str) -> usize {
    let mut width = 0usize;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            let _ = chars.next();
            for c in chars.by_ref() {
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
            continue;
        }
        width += char_width(ch);
    }
    width
}

/// Pad or truncate a styled string to exact visible width (simple ANSI-aware truncation).
pub fn fit_width(s: &str, max_width: usize) -> String {
    let mut out = String::with_capacity(s.len() + 8);
    let mut width = 0usize;
    let mut saw_esc = false;
    let mut chars = s.chars().peekable();
    while let Some(ch) = chars.next() {
        if ch == '\x1b' && chars.peek() == Some(&'[') {
            saw_esc = true;
            out.push(ch);
            out.push(chars.next().unwrap());
            for c in chars.by_ref() {
                out.push(c);
                if ('@'..='~').contains(&c) {
                    break;
                }
            }
            continue;
        }
        let cw = char_width(ch);
        if width + cw > max_width {
            break;
        }
        out.push(ch);
        width += cw;
    }
    if width < max_width {
        for _ in 0..(max_width - width) {
            out.push(' ');
        }
    }
    if saw_esc {
        out.push_str(RESET);
    }
    out
}

/// Truncate plain text cleanly on char boundary to `max_width` columns.
pub fn truncate_plain(s: &str, max_width: usize) -> String {
    if max_width == 0 {
        return String::new();
    }
    if visible_width(s) <= max_width {
        return s.to_string();
    }
    if max_width == 1 {
        return "…".to_string();
    }
    let target = max_width - 1;
    let mut out = String::new();
    let mut w = 0usize;
    for ch in s.chars() {
        let cw = char_width(ch);
        if w + cw > target {
            break;
        }
        out.push(ch);
        w += cw;
    }
    out.push('…');
    out
}

/// Basic East Asian wide char handling so box borders stay aligned.
pub fn char_width(ch: char) -> usize {
    if ch.is_control() {
        return 0;
    }
    let cp = ch as u32;
    if (0x1100..=0x115F).contains(&cp)
        || (0x2E80..=0xA4CF).contains(&cp)
        || (0xAC00..=0xD7A3).contains(&cp)
        || (0xF900..=0xFAFF).contains(&cp)
        || (0xFE10..=0xFE19).contains(&cp)
        || (0xFE30..=0xFE6F).contains(&cp)
        || (0xFF00..=0xFF60).contains(&cp)
        || (0xFFE0..=0xFFE6).contains(&cp)
        || (0x1F300..=0x1FAFF).contains(&cp)
    {
        2
    } else {
        1
    }
}

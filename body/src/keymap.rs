//! US layout characters and XKB key names -> Linux evdev keycodes.
//! Non-ASCII printable characters fall back to GTK/Wayland Ctrl+Shift+U hex entry
//! so we never clobber the user's clipboard and stay inside the guarded key path.

pub const SHIFT: u32 = 42;
pub const CTRL: u32 = 29;
pub const KEY_U: u32 = 22;
pub const KEY_SPACE: u32 = 57;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KeyStroke {
    pub code: u32,
    pub shift: bool,
}

const fn k(code: u32, shift: bool) -> Option<KeyStroke> {
    Some(KeyStroke { code, shift })
}

const LETTERS: [u32; 26] = [
    30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45, 21, 44,
];
const DIGITS: [u32; 10] = [11, 2, 3, 4, 5, 6, 7, 8, 9, 10];

pub fn char_key(c: char) -> Option<KeyStroke> {
    match c {
        'a'..='z' => k(LETTERS[c as usize - 'a' as usize], false),
        'A'..='Z' => k(LETTERS[c as usize - 'A' as usize], true),
        '0'..='9' => k(DIGITS[c as usize - '0' as usize], false),
        ' ' => k(57, false),
        '\n' => k(28, false),
        '\t' => k(15, false),
        '-' => k(12, false),
        '_' => k(12, true),
        '=' => k(13, false),
        '+' => k(13, true),
        '[' => k(26, false),
        '{' => k(26, true),
        ']' => k(27, false),
        '}' => k(27, true),
        ';' => k(39, false),
        ':' => k(39, true),
        '\'' => k(40, false),
        '"' => k(40, true),
        '`' => k(41, false),
        '~' => k(41, true),
        '\\' => k(43, false),
        '|' => k(43, true),
        ',' => k(51, false),
        '<' => k(51, true),
        '.' => k(52, false),
        '>' => k(52, true),
        '/' => k(53, false),
        '?' => k(53, true),
        '!' => k(2, true),
        '@' => k(3, true),
        '#' => k(4, true),
        '$' => k(5, true),
        '%' => k(6, true),
        '^' => k(7, true),
        '&' => k(8, true),
        '*' => k(9, true),
        '(' => k(10, true),
        ')' => k(11, true),
        _ => None,
    }
}

pub fn key_by_name(name: &str) -> Option<KeyStroke> {
    let mut chars = name.chars();
    if let (Some(c), None) = (chars.next(), chars.next()) {
        if c.is_ascii_alphabetic() {
            return char_key(c.to_ascii_lowercase());
        }
        if let Some(ks) = char_key(c) {
            return Some(ks);
        }
    }
    let n = name.to_ascii_lowercase();
    if let Some(num) = n.strip_prefix('f').and_then(|d| d.parse::<u32>().ok()) {
        return match num {
            1..=10 => k(58 + num, false),
            11 => k(87, false),
            12 => k(88, false),
            _ => None,
        };
    }
    match n.as_str() {
        "ctrl" | "control" | "control_l" | "ctrl_l" => k(29, false),
        "control_r" | "ctrl_r" => k(97, false),
        "shift" | "shift_l" => k(42, false),
        "shift_r" => k(54, false),
        "alt" | "alt_l" => k(56, false),
        "alt_r" | "altgr" => k(100, false),
        "super" | "super_l" | "win" | "meta" | "meta_l" | "cmd" | "command" => k(125, false),
        "super_r" | "meta_r" => k(126, false),
        "caps_lock" | "capslock" => k(58, false),
        "return" | "enter" | "kp_enter" => k(28, false),
        "escape" | "esc" => k(1, false),
        "backspace" | "back_space" => k(14, false),
        "tab" => k(15, false),
        "space" | "spacebar" => k(57, false),
        "delete" | "del" => k(111, false),
        "insert" | "ins" => k(110, false),
        "home" => k(102, false),
        "end" => k(107, false),
        "page_up" | "pageup" | "prior" => k(104, false),
        "page_down" | "pagedown" | "next" => k(109, false),
        "up" | "arrowup" | "arrow_up" => k(103, false),
        "down" | "arrowdown" | "arrow_down" => k(108, false),
        "left" | "arrowleft" | "arrow_left" => k(105, false),
        "right" | "arrowright" | "arrow_right" => k(106, false),
        "plus" => k(13, true),
        "minus" => k(12, false),
        "underscore" => k(12, true),
        "equal" => k(13, false),
        "comma" => k(51, false),
        "less" => k(51, true),
        "period" | "dot" => k(52, false),
        "greater" => k(52, true),
        "slash" => k(53, false),
        "question" => k(53, true),
        "backslash" => k(43, false),
        "bar" | "pipe" => k(43, true),
        "bracketleft" | "leftbracket" => k(26, false),
        "braceleft" => k(26, true),
        "bracketright" | "rightbracket" => k(27, false),
        "braceright" => k(27, true),
        "semicolon" => k(39, false),
        "colon" => k(39, true),
        "apostrophe" | "quote" | "quoteright" => k(40, false),
        "quotedbl" => k(40, true),
        "grave" | "backtick" | "quoteleft" => k(41, false),
        "asciitilde" | "tilde" => k(41, true),
        "exclam" => k(2, true),
        "at" => k(3, true),
        "numbersign" | "hash" => k(4, true),
        "dollar" => k(5, true),
        "percent" => k(6, true),
        "asciicircum" | "caret" => k(7, true),
        "ampersand" => k(8, true),
        "asterisk" => k(9, true),
        "parenleft" => k(10, true),
        "parenright" => k(11, true),
        "kp_add" => k(78, false),
        "kp_subtract" => k(74, false),
        "print" | "printscreen" | "print_screen" | "prtsc" | "sysrq" => k(99, false),
        _ => None,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TypedChar {
    Key(KeyStroke),
    Unicode(u32),
    Skipped,
}

/// Expand common typographic Unicode punctuation & fractions into clean ASCII so typing
/// recipes/webpages/docs never triggers fragile GTK4 Ctrl+Shift+U pre-edit mode.
fn ascii_fallback(ch: char) -> Option<&'static str> {
    match ch {
        '\u{2022}' | '\u{2023}' | '\u{25E6}' | '\u{25AA}' | '\u{25AB}' | '\u{2043}' => Some("-"),
        '\u{00BC}' => Some("1/4"),
        '\u{00BD}' => Some("1/2"),
        '\u{00BE}' => Some("3/4"),
        '\u{2153}' => Some("1/3"),
        '\u{2154}' => Some("2/3"),
        '\u{215B}' => Some("1/8"),
        '\u{215C}' => Some("3/8"),
        '\u{215D}' => Some("5/8"),
        '\u{215E}' => Some("7/8"),
        '\u{2018}' | '\u{2019}' | '\u{2032}' => Some("'"),
        '\u{201C}' | '\u{201D}' | '\u{2033}' => Some("\""),
        '\u{2013}' | '\u{2014}' | '\u{2212}' => Some("-"),
        '\u{2026}' => Some("..."),
        '\u{00B0}' => Some(" deg"),
        '\u{00D7}' => Some("x"),
        '\u{00F7}' => Some("/"),
        '\u{00A0}' | '\u{2009}' | '\u{202F}' | '\u{2007}' => Some(" "),
        _ => None,
    }
}

pub fn plan_text(text: &str) -> Vec<TypedChar> {
    let norm = text.replace("\r\n", "\n").replace('\r', "\n");
    let mut out = Vec::with_capacity(norm.len());
    for ch in norm.chars() {
        if let Some(ks) = char_key(ch) {
            out.push(TypedChar::Key(ks));
        } else if let Some(rep) = ascii_fallback(ch) {
            for rch in rep.chars() {
                if let Some(ks) = char_key(rch) {
                    out.push(TypedChar::Key(ks));
                }
            }
        } else if ch.is_control() {
            out.push(TypedChar::Skipped);
        } else {
            out.push(TypedChar::Unicode(ch as u32));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn punctuation_key_names_resolve() {
        assert_eq!(key_by_name("comma"), k(51, false));
        assert_eq!(key_by_name("period"), k(52, false));
        assert_eq!(key_by_name("bracketleft"), k(26, false));
        assert_eq!(key_by_name("bracketright"), k(27, false));
        assert_eq!(key_by_name("slash"), k(53, false));
        assert_eq!(key_by_name("backslash"), k(43, false));
        assert_eq!(key_by_name("semicolon"), k(39, false));
        assert_eq!(key_by_name("apostrophe"), k(40, false));
        assert_eq!(key_by_name("grave"), k(41, false));
        assert_eq!(key_by_name("Comma"), k(51, false));
        assert_eq!(key_by_name("print"), k(99, false));
        assert_eq!(key_by_name("PrintScreen"), k(99, false));
        assert_eq!(key_by_name("ArrowLeft"), k(105, false));
        assert_eq!(key_by_name("ArrowRight"), k(106, false));
        assert_eq!(key_by_name("ArrowUp"), k(103, false));
        assert_eq!(key_by_name("ArrowDown"), k(108, false));
        assert_eq!(key_by_name("Spacebar"), k(57, false));
        assert_eq!(key_by_name("CapsLock"), k(58, false));
    }

    #[test]
    fn typographic_bullets_and_fractions_normalize_to_ascii_keys() {
        let plan = plan_text("• 1 ¼ cups — “good”");
        assert!(
            plan.iter().all(|t| matches!(t, TypedChar::Key(_))),
            "common typographic chars must not fall back to Ctrl+Shift+U: {plan:?}"
        );
    }
}

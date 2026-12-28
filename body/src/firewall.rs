//! Kernel Safety Firewall (Layer 1): deterministic, unbypassable invariants
//! enforced inside the Rust body process before any input event is emitted.
//!
//! No LLM or prompt text can disable these rules:
//! - Hands must be Free at the expected epoch.
//! - Screen must not be locked and no Shell auth/keyring/polkit modal may be open.
//! - Pointer coordinates must stay inside the controlled monitor and outside Yeet's own UI.
//! - Keyboard input requires known focus on the controlled monitor, not in an auth/password window.
//! - Payment card numbers (Luhn-valid 13-19 digits, even typed in chunks or with invisible/fullwidth chars) are never typed.
//! - Hard-risk actions require a valid, single-use, screen-state-bound Approval token.

use crate::hands::Hands;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Point {
    pub x: f64,
    pub y: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Default, Serialize, Deserialize)]
pub struct Rect {
    pub x: f64,
    pub y: f64,
    pub w: f64,
    pub h: f64,
}

impl Rect {
    pub fn contains(&self, p: Point) -> bool {
        self.w > 0.0
            && self.h > 0.0
            && p.x >= self.x
            && p.y >= self.y
            && p.x <= self.x + self.w
            && p.y <= self.y + self.h
    }
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct WindowFact {
    pub id: u64,
    pub app_id: String,
    pub title: String,
    pub monitor: String,
    pub focused: bool,
    pub rect: Rect,
    #[serde(default)]
    pub pid: u32,
    #[serde(default)]
    pub kind: String,
    #[serde(default)]
    pub minimized: bool,
    #[serde(default)]
    pub stack: Option<u32>,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ShellModal {
    pub kind: String,
    #[serde(default)]
    pub title: String,
}

#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct ShellFacts {
    pub windows: Vec<WindowFact>,
    pub locked: bool,
    #[serde(default)]
    pub monitors: Vec<(String, Rect)>,
    #[serde(default)]
    pub modal: Option<ShellModal>,
    #[serde(default)]
    pub bar_rect: Option<Rect>,
    #[serde(default)]
    pub pointer: Option<Point>,
}

impl ShellFacts {
    pub fn focused_window(&self) -> Option<&WindowFact> {
        self.windows.iter().find(|w| w.focused)
    }

    pub fn keys_allowed_on(&self, connector: &str) -> bool {
        if self.locked || self.modal.is_some() {
            return false;
        }
        let Some(w) = self.focused_window() else {
            return false;
        };
        w.monitor == connector && !is_auth_window(&w.app_id, &w.title) && !is_own_app(&w.app_id)
    }

    /// Stable security-context hash for approval binding: changes on window switch,
    /// title change, lock, or modal dialog, without breaking on clock ticks, cursor blinks,
    /// or Yeet's own approval banner appearing/disappearing.
    pub fn focus_context_hash(&self) -> u64 {
        use std::hash::{Hash, Hasher};
        let mut h = std::collections::hash_map::DefaultHasher::new();
        self.locked.hash(&mut h);
        self.modal.as_ref().map(|m| (&m.kind, &m.title)).hash(&mut h);
        if let Some(w) = self.focused_window() {
            w.id.hash(&mut h);
            w.app_id.hash(&mut h);
            w.title.hash(&mut h);
        }
        h.finish()
    }
}

pub fn is_own_app(app_id: &str) -> bool {
    let a = app_id.to_ascii_lowercase();
    a.contains("yeet")
}

pub fn is_money_window(title: &str) -> bool {
    let t = fold(title).to_ascii_lowercase();
    const MONEY_WORDS: &[&str] = &[
        "checkout",
        "check out",
        "payment",
        "payments",
        "billing",
        "place order",
        "place your order",
        "confirm order",
        "paypal",
        "venmo",
        "stripe",
        "coinbase",
        "brokerage",
        "online banking",
        "wire transfer",
        "bank of",
        "chase.com",
    ];
    MONEY_WORDS.iter().any(|k| t.contains(k))
}

pub fn is_auth_window(app_id: &str, title: &str) -> bool {
    let a = app_id.to_ascii_lowercase();
    let t = fold(title).to_ascii_lowercase();
    const AUTH_APPS: &[&str] = &[
        "polkit",
        "gcr-prompter",
        "pinentry",
        "gnome-keyring",
        "ssh-askpass",
        "kdesu",
        "pkexec",
        "seahorse",
        "xdg-desktop-portal",
    ];
    if AUTH_APPS.iter().any(|k| a.contains(k)) {
        return true;
    }
    const AUTH_TITLES: &[&str] = &[
        "authentication required",
        "authentication needed",
        "unlock login keyring",
        "unlock keyring",
        "enter password",
        "administrator password",
        "polkit",
    ];
    AUTH_TITLES.iter().any(|k| t.contains(k))
}

// --- Text folding & Luhn card detection ---

fn is_invisible(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{115F}'
            | '\u{1160}'
            | '\u{17B4}'
            | '\u{17B5}'
            | '\u{180B}'..='\u{180F}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{3164}'
            | '\u{FE00}'..='\u{FE0F}'
            | '\u{FEFF}'
            | '\u{FFA0}'
            | '\u{FFF9}'..='\u{FFFB}'
    )
}

pub fn fold(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        if is_invisible(c) {
            continue;
        }
        match c {
            '\u{FF01}'..='\u{FF5E}' => out.push(char::from_u32(c as u32 - 0xFEE0).unwrap_or(c)),
            '\u{2010}'..='\u{2015}' | '\u{2212}' => out.push('-'),
            c if c.is_whitespace() => out.push(' '),
            c => out.push(c),
        }
    }
    out
}

pub fn luhn_valid(digits: &[u8]) -> bool {
    if digits.is_empty() {
        return false;
    }
    let mut sum = 0u32;
    for (i, d) in digits.iter().rev().enumerate() {
        if !d.is_ascii_digit() {
            return false;
        }
        let mut v = u32::from(d - b'0');
        if i % 2 == 1 {
            v *= 2;
            if v > 9 {
                v -= 9;
            }
        }
        sum += v;
    }
    sum.is_multiple_of(10)
}

fn is_card_sep(c: char) -> bool {
    matches!(c, ' ' | '.' | '-' | '_' | '\u{00B7}' | '\u{2022}' | ',')
}

/// True if `s` contains a 13..=19 digit Luhn-valid payment card number.
pub fn contains_card_number(s: &str) -> bool {
    let f: Vec<char> = fold(s).chars().collect();
    let check = |run: &[u8]| (13..=19).contains(&run.len()) && luhn_valid(run);
    let mut run: Vec<u8> = Vec::new();
    let mut i = 0;
    while i < f.len() {
        let c = f[i];
        if c.is_ascii_digit() {
            run.push(c as u8);
            i += 1;
            continue;
        }
        let mut j = i;
        while j < f.len() && j - i < 3 && is_card_sep(f[j]) {
            j += 1;
        }
        if !run.is_empty() && j > i && f.get(j).is_some_and(char::is_ascii_digit) {
            i = j;
            continue;
        }
        if check(&run) {
            return true;
        }
        run.clear();
        i += 1;
    }
    check(&run)
}

// --- Single-use, action + screen-state bound Approvals ---

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ApprovalError {
    Unknown,
    NotGranted,
    Expired,
    ActionMismatch,
    ScreenChanged,
}

impl std::fmt::Display for ApprovalError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Unknown => "unknown, used, or denied approval",
            Self::NotGranted => "approval not granted yet",
            Self::Expired => "approval expired",
            Self::ActionMismatch => "approval was for a different action",
            Self::ScreenChanged => "screen changed since approval was requested",
        })
    }
}

struct ApprovalEntry {
    action_digest: String,
    screen_hash: u64,
    asked: Instant,
    granted: Option<Instant>,
}

pub struct Approvals {
    next: u64,
    items: HashMap<String, ApprovalEntry>,
    pub ask_ttl: Duration,
    pub use_ttl: Duration,
}

impl Default for Approvals {
    fn default() -> Self {
        Self {
            next: 1,
            items: HashMap::new(),
            ask_ttl: Duration::from_secs(120),
            use_ttl: Duration::from_secs(20),
        }
    }
}

impl Approvals {
    pub fn request(&mut self, action_digest: String, screen_hash: u64) -> String {
        let id = format!("yeet-appr-{}", self.next);
        self.next += 1;
        self.items.insert(
            id.clone(),
            ApprovalEntry {
                action_digest,
                screen_hash,
                asked: Instant::now(),
                granted: None,
            },
        );
        id
    }

    pub fn grant(&mut self, id: &str) -> Result<(), ApprovalError> {
        let now = Instant::now();
        let e = self.items.get_mut(id).ok_or(ApprovalError::Unknown)?;
        if now.saturating_duration_since(e.asked) > self.ask_ttl {
            self.items.remove(id);
            return Err(ApprovalError::Expired);
        }
        e.granted = Some(now);
        Ok(())
    }

    pub fn deny(&mut self, id: &str) {
        self.items.remove(id);
    }

    pub fn take(
        &mut self,
        id: &str,
        action_digest: &str,
        screen_hash: u64,
    ) -> Result<(), ApprovalError> {
        let now = Instant::now();
        let e = self.items.get(id).ok_or(ApprovalError::Unknown)?;
        let Some(granted) = e.granted else {
            return Err(ApprovalError::NotGranted);
        };
        let err = if now.saturating_duration_since(granted) > self.use_ttl {
            Some(ApprovalError::Expired)
        } else if e.action_digest != action_digest {
            Some(ApprovalError::ActionMismatch)
        } else if e.screen_hash != screen_hash {
            Some(ApprovalError::ScreenChanged)
        } else {
            None
        };
        self.items.remove(id);
        err.map_or(Ok(()), Err)
    }

    pub fn clear(&mut self) {
        self.items.clear();
    }
}

// --- Firewall Gate ---

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Risk {
    None,
    Reversible,
    Hard,
}

#[derive(Debug, Clone)]
pub enum CheckError {
    Halted,
    Locked,
    ShellModal(String),
    OutsideMonitor(Point),
    OnOwnUi(Point),
    KeysFocusUnsafe(String),
    PasswordField,
    CardNumber,
    ApprovalRequired(String),
}

impl std::fmt::Display for CheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Halted => write!(f, "hands halted or stale epoch"),
            Self::Locked => write!(f, "screen is locked"),
            Self::ShellModal(k) => write!(f, "system modal dialog open ({k})"),
            Self::OutsideMonitor(p) => write!(f, "point ({:.0},{:.0}) is outside controlled monitor", p.x, p.y),
            Self::OnOwnUi(p) => write!(f, "point ({:.0},{:.0}) is inside Yeet's own bar", p.x, p.y),
            Self::KeysFocusUnsafe(why) => write!(f, "keyboard focus unsafe: {why}"),
            Self::PasswordField => write!(f, "refusing to type into a password field"),
            Self::CardNumber => write!(f, "refusing to type a payment card number"),
            Self::ApprovalRequired(why) => write!(f, "approval required: {why}"),
        }
    }
}

pub struct Firewall {
    pub connector: String,
    pub monitor: Rect,
    pub approvals: Mutex<Approvals>,
    recent_typed: Mutex<String>,
}

impl Firewall {
    pub fn new(connector: String, monitor: Rect) -> Self {
        Self {
            connector,
            monitor,
            approvals: Mutex::new(Approvals::default()),
            recent_typed: Mutex::new(String::new()),
        }
    }

    pub fn check_common(
        &self,
        hands: &Hands,
        epoch: u64,
        facts: &ShellFacts,
    ) -> Result<(), CheckError> {
        if !hands.may_act(epoch) {
            return Err(CheckError::Halted);
        }
        if facts.locked {
            return Err(CheckError::Locked);
        }
        if let Some(m) = &facts.modal {
            return Err(CheckError::ShellModal(m.kind.clone()));
        }
        Ok(())
    }

    pub fn check_point(&self, p: Point, facts: &ShellFacts) -> Result<(), CheckError> {
        if !p.x.is_finite()
            || !p.y.is_finite()
            || p.x < 0.0
            || p.y < 0.0
            || p.x >= self.monitor.w
            || p.y >= self.monitor.h
        {
            return Err(CheckError::OutsideMonitor(p));
        }
        if let Some(bar) = facts.bar_rect
            && bar.contains(p)
        {
            return Err(CheckError::OnOwnUi(p));
        }
        Ok(())
    }

    pub fn check_keys(
        &self,
        facts: &ShellFacts,
        text: Option<&str>,
        in_password_field: bool,
    ) -> Result<(), CheckError> {
        if in_password_field {
            return Err(CheckError::PasswordField);
        }
        if !facts.keys_allowed_on(&self.connector) {
            let why = match facts.focused_window() {
                None => "no focused window".to_string(),
                Some(w) if w.monitor != self.connector => {
                    format!("focused window '{}' is on {}, not {}", w.title, w.monitor, self.connector)
                }
                Some(w) if is_auth_window(&w.app_id, &w.title) => {
                    format!("focused window '{}' is an authentication dialog", w.title)
                }
                Some(w) => format!("focused window '{}' is Yeet's own UI", w.title),
            };
            return Err(CheckError::KeysFocusUnsafe(why));
        }
        if let Some(t) = text {
            let mut buf = self.recent_typed.lock();
            let combined = format!("{buf}{t}");
            if contains_card_number(t) || contains_card_number(&combined) {
                return Err(CheckError::CardNumber);
            }
            buf.push_str(t);
            if buf.len() > 64 {
                let drop_n = buf.len() - 64;
                let idx = buf.ceil_char_boundary(drop_n);
                buf.drain(..idx);
            }
        }
        Ok(())
    }

    pub fn check_approval(
        &self,
        risk: Risk,
        facts: &ShellFacts,
        is_mutating_act: bool,
        approval_id: Option<&str>,
        action_digest: &str,
        screen_hash: u64,
    ) -> Result<(), CheckError> {
        // Defense-in-depth: even if a compromised Brain sends Risk::None, Rust independently
        // upgrades clicks/keys on payment/checkout/banking windows to Hard approval.
        let effective_risk = if is_mutating_act
            && facts
                .focused_window()
                .is_some_and(|w| is_money_window(&w.title))
        {
            Risk::Hard
        } else {
            risk
        };
        if effective_risk != Risk::Hard {
            return Ok(());
        }
        let Some(id) = approval_id else {
            return Err(CheckError::ApprovalRequired(
                "missing approval token (hard risk or payment window)".into(),
            ));
        };
        self.approvals
            .lock()
            .take(id, action_digest, screen_hash)
            .map_err(|e| CheckError::ApprovalRequired(e.to_string()))
    }

    pub fn clear_state(&self) {
        self.approvals.lock().clear();
        self.recent_typed.lock().clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_facts(monitor: &str) -> ShellFacts {
        ShellFacts {
            windows: vec![WindowFact {
                id: 1,
                app_id: "org.gnome.TextEditor".into(),
                title: "Notes".into(),
                monitor: monitor.into(),
                focused: true,
                rect: Rect { x: 0.0, y: 0.0, w: 1000.0, h: 800.0 },
                ..Default::default()
            }],
            locked: false,
            monitors: vec![(monitor.into(), Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 })],
            modal: None,
            bar_rect: Some(Rect { x: 10.0, y: 10.0, w: 300.0, h: 50.0 }),
            pointer: None,
        }
    }

    #[test]
    fn blocks_lock_modal_own_bar_and_wrong_monitor() {
        let fw = Firewall::new("HDMI-1".into(), Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 });
        let h = Hands::new();
        let e = h.epoch();

        let mut f = sample_facts("HDMI-1");
        assert!(fw.check_common(&h, e, &f).is_ok());
        assert!(fw.check_point(Point { x: 500.0, y: 500.0 }, &f).is_ok());
        assert!(matches!(fw.check_point(Point { x: 50.0, y: 20.0 }, &f), Err(CheckError::OnOwnUi(_))));
        assert!(matches!(fw.check_point(Point { x: 2000.0, y: 500.0 }, &f), Err(CheckError::OutsideMonitor(_))));

        f.locked = true;
        assert!(matches!(fw.check_common(&h, e, &f), Err(CheckError::Locked)));

        f.locked = false;
        f.modal = Some(ShellModal { kind: "KeyringDialog".into(), title: "Unlock".into() });
        assert!(matches!(fw.check_common(&h, e, &f), Err(CheckError::ShellModal(_))));

        let other = sample_facts("DP-2");
        assert!(matches!(fw.check_keys(&other, Some("hello"), false), Err(CheckError::KeysFocusUnsafe(_))));
    }

    #[test]
    fn blocks_split_and_obfuscated_card_numbers_and_passwords() {
        let fw = Firewall::new("HDMI-1".into(), Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 });
        let f = sample_facts("HDMI-1");
        assert!(matches!(fw.check_keys(&f, Some("secret"), true), Err(CheckError::PasswordField)));
        // Luhn-valid Visa test number split across two calls
        assert!(fw.check_keys(&f, Some("4111 1111 "), false).is_ok());
        assert!(matches!(fw.check_keys(&f, Some("1111\u{200B}1111"), false), Err(CheckError::CardNumber)));
        // Fullwidth digits
        assert!(contains_card_number("４１１１-１１１１-１１１１-１１１１"));
    }

    #[test]
    fn hard_risk_requires_single_use_screen_bound_approval() {
        let fw = Firewall::new("HDMI-1".into(), Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 });
        let f = sample_facts("HDMI-1");
        assert!(fw.check_approval(Risk::Hard, &f, true, None, "click:send", 99).is_err());

        let id = fw.approvals.lock().request("click:send".into(), 99);
        // Not granted yet
        assert!(fw.check_approval(Risk::Hard, &f, true, Some(&id), "click:send", 99).is_err());

        fw.approvals.lock().grant(&id).unwrap();
        // Wrong screen hash burns the token
        assert!(fw.check_approval(Risk::Hard, &f, true, Some(&id), "click:send", 100).is_err());
        assert!(fw.check_approval(Risk::Hard, &f, true, Some(&id), "click:send", 99).is_err());

        let id2 = fw.approvals.lock().request("click:send".into(), 99);
        fw.approvals.lock().grant(&id2).unwrap();
        assert!(fw.check_approval(Risk::Hard, &f, true, Some(&id2), "click:send", 99).is_ok());
        // Single-use: second use fails
        assert!(fw.check_approval(Risk::Hard, &f, true, Some(&id2), "click:send", 99).is_err());
    }

    #[test]
    fn payment_window_enforces_approval_even_when_brain_claims_risk_none() {
        let fw = Firewall::new("HDMI-1".into(), Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 });
        let mut f = sample_facts("HDMI-1");
        f.windows[0].title = "Secure Checkout - PayPal".into();
        // Brain claims Risk::None -> Rust firewall still refuses without approval token!
        assert!(matches!(
            fw.check_approval(Risk::None, &f, true, None, "click:pay", 77),
            Err(CheckError::ApprovalRequired(_))
        ));
        let id = fw.approvals.lock().request("click:pay".into(), 77);
        fw.approvals.lock().grant(&id).unwrap();
        assert!(fw.check_approval(Risk::None, &f, true, Some(&id), "click:pay", 77).is_ok());
    }
}

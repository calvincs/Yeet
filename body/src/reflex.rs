//! Dedicated real-time reflex motor thread.
//! Checks `Hands::may_act(epoch)` before EVERY event, enforces monitor bounds,
//! checks `keys_allowed` before every key-down, and releases all held buttons
//! and keys on halt, cancel, drop, or panic.

use crate::firewall::{Point, Rect};
use crate::hands::Hands;
use crate::keymap::{CTRL, KEY_SPACE, KEY_U, SHIFT, TypedChar, key_by_name, plan_text};
use anyhow::{Result, bail};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering::SeqCst};
use std::sync::mpsc::{self, Receiver, Sender};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Button {
    Left,
    Right,
    Middle,
}

impl Button {
    pub fn evdev_code(self) -> u32 {
        match self {
            Button::Left => 0x110,
            Button::Right => 0x111,
            Button::Middle => 0x112,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub enum InputEvent {
    MoveTo(Point),
    Button { button: Button, down: bool },
    Key { code: u32, down: bool },
    Scroll { dx: f64, dy: f64 },
}

pub trait InputSink: Send {
    fn send(&mut self, ev: InputEvent) -> Result<()>;
}

/// Recording mock sink for unit tests and `--mode mock`.
#[derive(Default)]
pub struct MockSink {
    pub log: Arc<Mutex<Vec<InputEvent>>>,
}

impl MockSink {
    pub fn new(log: Arc<Mutex<Vec<InputEvent>>>) -> Self {
        Self { log }
    }
}

impl InputSink for MockSink {
    fn send(&mut self, ev: InputEvent) -> Result<()> {
        self.log.lock().push(ev);
        Ok(())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case")]
pub enum MotorOp {
    MoveTo { x: f64, y: f64, #[serde(default = "default_move_ms")] duration_ms: u64 },
    Click { x: f64, y: f64, #[serde(default = "default_btn")] button: Button, #[serde(default = "default_one")] count: u32 },
    DragPath { points: Vec<Point>, #[serde(default = "default_btn")] button: Button, #[serde(default = "default_drag_ms")] duration_ms: u64 },
    Scroll { x: Option<f64>, y: Option<f64>, dx: f64, dy: f64 },
    Glide { dx_px_s: f64, dy_px_s: f64, #[serde(default = "default_glide_ms")] max_ms: u64 },
    Type { text: String },
    KeyCombo { keys: Vec<String> },
    KeySequence { keys: Vec<String>, #[serde(default)] interval_ms: Option<u64> },
}

fn default_move_ms() -> u64 { 140 }
fn default_drag_ms() -> u64 { 450 }
fn default_glide_ms() -> u64 { 8000 }
fn default_btn() -> Button { Button::Left }
fn default_one() -> u32 { 1 }

pub const MAX_TYPE_CHARS: usize = 8192;
pub const MAX_DRAG_POINTS: usize = 512;
pub const MAX_DRAG_DURATION_MS: u64 = 15_000;

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MotorEnd {
    Completed,
    Halted,
    KeysBlocked,
    Error(String),
}

pub type KeysGuard = Arc<dyn Fn() -> bool + Send + Sync>;

enum Cmd {
    Run {
        epoch: u64,
        op: MotorOp,
        reply: Sender<MotorEnd>,
    },
    ReleaseAll,
}

pub struct Reflex {
    tx: Option<Sender<Cmd>>,
    shutdown: Arc<AtomicBool>,
    glide_stop: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
    pub pointer: Arc<Mutex<Option<Point>>>,
}

impl Reflex {
    pub fn spawn(
        sink: Box<dyn InputSink>,
        hands: Hands,
        monitor: Rect,
        keys_guard: KeysGuard,
    ) -> Self {
        let (tx, rx) = mpsc::channel();
        let shutdown = Arc::new(AtomicBool::new(false));
        let sd = shutdown.clone();
        let glide_stop = Arc::new(AtomicBool::new(false));
        let gs = glide_stop.clone();
        let pointer = Arc::new(Mutex::new(None));
        let ptr_clone = pointer.clone();
        let thread = std::thread::Builder::new()
            .name("yeet-reflex".into())
            .spawn(move || {
                let mut runner = MotorRunner {
                    sink,
                    hands,
                    monitor,
                    keys_guard,
                    glide_stop: gs,
                    held_buttons: BTreeSet::new(),
                    held_keys: BTreeSet::new(),
                    pos: None,
                    shared_pos: ptr_clone,
                };
                runner.serve(rx, sd);
            })
            .expect("spawn yeet-reflex thread");
        Self {
            tx: Some(tx),
            shutdown,
            glide_stop,
            thread: Some(thread),
            pointer,
        }
    }

    pub fn execute(&self, epoch: u64, op: MotorOp) -> MotorEnd {
        self.glide_stop.store(false, SeqCst);
        let (rtx, rrx) = mpsc::channel();
        if let Some(tx) = &self.tx {
            if tx.send(Cmd::Run { epoch, op, reply: rtx }).is_err() {
                return MotorEnd::Error("reflex thread stopped".into());
            }
            rrx.recv().unwrap_or(MotorEnd::Error("reflex channel closed".into()))
        } else {
            MotorEnd::Error("reflex shut down".into())
        }
    }

    pub fn stop_glide(&self) {
        self.glide_stop.store(true, SeqCst);
    }

    pub fn release_all(&self) {
        self.glide_stop.store(true, SeqCst);
        if let Some(tx) = &self.tx {
            let _ = tx.send(Cmd::ReleaseAll);
        }
    }
}

impl Drop for Reflex {
    fn drop(&mut self) {
        self.shutdown.store(true, SeqCst);
        self.tx = None;
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

struct MotorRunner {
    sink: Box<dyn InputSink>,
    hands: Hands,
    monitor: Rect,
    keys_guard: KeysGuard,
    glide_stop: Arc<AtomicBool>,
    held_buttons: BTreeSet<u32>,
    held_keys: BTreeSet<u32>,
    pos: Option<Point>,
    shared_pos: Arc<Mutex<Option<Point>>>,
}

impl MotorRunner {
    fn serve(&mut self, rx: Receiver<Cmd>, shutdown: Arc<AtomicBool>) {
        while !shutdown.load(SeqCst) {
            match rx.recv_timeout(Duration::from_millis(10)) {
                Ok(Cmd::ReleaseAll) => self.release_all(),
                Ok(Cmd::Run { epoch, op, reply }) => {
                    let res = catch_unwind(AssertUnwindSafe(|| self.run_op(epoch, &op)));
                    let end = match res {
                        Ok(e) => e,
                        Err(_) => {
                            self.release_all();
                            MotorEnd::Error("reflex panic".into())
                        }
                    };
                    if end != MotorEnd::Completed {
                        self.release_all();
                    }
                    let _ = reply.send(end);
                }
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if (!self.held_buttons.is_empty() || !self.held_keys.is_empty())
                        && self.hands.state() != crate::hands::HandsState::Free
                    {
                        self.release_all();
                    }
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => break,
            }
        }
        self.release_all();
    }

    fn clamp(&self, p: Point) -> Point {
        Point {
            x: p.x.clamp(0.0, (self.monitor.w - 1.0).max(0.0)),
            y: p.y.clamp(0.0, (self.monitor.h - 1.0).max(0.0)),
        }
    }

    fn emit(&mut self, epoch: u64, ev: InputEvent) -> Result<(), MotorEnd> {
        if !self.hands.may_act(epoch) {
            return Err(MotorEnd::Halted);
        }
        match ev {
            InputEvent::MoveTo(p) => {
                let cp = self.clamp(p);
                self.sink.send(InputEvent::MoveTo(cp)).map_err(|e| MotorEnd::Error(e.to_string()))?;
                self.pos = Some(cp);
                *self.shared_pos.lock() = Some(cp);
            }
            InputEvent::Button { button, down } => {
                self.sink.send(InputEvent::Button { button, down }).map_err(|e| MotorEnd::Error(e.to_string()))?;
                let code = button.evdev_code();
                if down { self.held_buttons.insert(code); } else { self.held_buttons.remove(&code); }
            }
            InputEvent::Key { code, down } => {
                if down && !(self.keys_guard)() {
                    return Err(MotorEnd::KeysBlocked);
                }
                self.sink.send(InputEvent::Key { code, down }).map_err(|e| MotorEnd::Error(e.to_string()))?;
                if down { self.held_keys.insert(code); } else { self.held_keys.remove(&code); }
            }
            InputEvent::Scroll { dx, dy } => {
                self.sink.send(InputEvent::Scroll { dx, dy }).map_err(|e| MotorEnd::Error(e.to_string()))?;
            }
        }
        Ok(())
    }

    fn sleep_checked(&self, epoch: u64, d: Duration) -> Result<(), MotorEnd> {
        let end = Instant::now() + d;
        while Instant::now() < end {
            if !self.hands.may_act(epoch) {
                return Err(MotorEnd::Halted);
            }
            let left = end.saturating_duration_since(Instant::now());
            std::thread::sleep(left.min(Duration::from_millis(2)));
        }
        Ok(())
    }

    /// Smooth minimum-jerk trajectory at ~120 Hz.
    fn smooth_move(&mut self, epoch: u64, to: Point, dur_ms: u64) -> Result<(), MotorEnd> {
        let to = self.clamp(to);
        let from = self.pos.unwrap_or(to);
        let dist = ((to.x - from.x).powi(2) + (to.y - from.y).powi(2)).sqrt();
        if dist < 2.0 || dur_ms == 0 {
            return self.emit(epoch, InputEvent::MoveTo(to));
        }
        let steps = ((dur_ms as f64 / 8.0).round() as usize).clamp(4, 90);
        let step_d = Duration::from_millis(dur_ms) / steps as u32;
        for i in 1..=steps {
            let t = i as f64 / steps as f64;
            // Minimum-jerk polynomial: 10t^3 - 15t^4 + 6t^5
            let s = t * t * t * (10.0 + t * (-15.0 + 6.0 * t));
            let p = Point {
                x: from.x + (to.x - from.x) * s,
                y: from.y + (to.y - from.y) * s,
            };
            self.emit(epoch, InputEvent::MoveTo(p))?;
            if i < steps {
                self.sleep_checked(epoch, step_d)?;
            }
        }
        Ok(())
    }

    fn tap_key_fast(&mut self, epoch: u64, code: u32, shift: bool, fast: bool) -> Result<(), MotorEnd> {
        let hold = Duration::from_millis(if fast { 2 } else { 6 });
        // Keep 4ms modifier gap even in fast mode for Wayland/IBus Shift ordering stability.
        let mod_gap = Duration::from_millis(4);
        if shift {
            self.emit(epoch, InputEvent::Key { code: SHIFT, down: true })?;
            self.sleep_checked(epoch, mod_gap)?;
        }
        self.emit(epoch, InputEvent::Key { code, down: true })?;
        self.sleep_checked(epoch, hold)?;
        self.emit(epoch, InputEvent::Key { code, down: false })?;
        if shift {
            self.sleep_checked(epoch, mod_gap)?;
            self.emit(epoch, InputEvent::Key { code: SHIFT, down: false })?;
        }
        Ok(())
    }

    fn tap_key(&mut self, epoch: u64, code: u32, shift: bool) -> Result<(), MotorEnd> {
        self.tap_key_fast(epoch, code, shift, false)
    }

    fn type_unicode(&mut self, epoch: u64, cp: u32) -> Result<(), MotorEnd> {
        self.emit(epoch, InputEvent::Key { code: CTRL, down: true })?;
        self.emit(epoch, InputEvent::Key { code: SHIFT, down: true })?;
        self.emit(epoch, InputEvent::Key { code: KEY_U, down: true })?;
        self.sleep_checked(epoch, Duration::from_millis(6))?;
        self.emit(epoch, InputEvent::Key { code: KEY_U, down: false })?;
        self.emit(epoch, InputEvent::Key { code: SHIFT, down: false })?;
        self.emit(epoch, InputEvent::Key { code: CTRL, down: false })?;
        self.sleep_checked(epoch, Duration::from_millis(8))?;
        for ch in format!("{cp:x}").chars() {
            if let Some(ks) = crate::keymap::char_key(ch) {
                self.tap_key(epoch, ks.code, false)?;
                self.sleep_checked(epoch, Duration::from_millis(4))?;
            }
        }
        self.tap_key(epoch, KEY_SPACE, false)?;
        Ok(())
    }

    fn run_op(&mut self, epoch: u64, op: &MotorOp) -> MotorEnd {
        let res = match op {
            MotorOp::MoveTo { x, y, duration_ms } => self.smooth_move(epoch, Point { x: *x, y: *y }, *duration_ms),
            MotorOp::Click { x, y, button, count } => (|| {
                self.smooth_move(epoch, Point { x: *x, y: *y }, 45)?;
                self.sleep_checked(epoch, Duration::from_millis(10))?;
                let n = (*count).clamp(1, 3);
                for i in 0..n {
                    self.emit(epoch, InputEvent::Button { button: *button, down: true })?;
                    self.sleep_checked(epoch, Duration::from_millis(12))?;
                    self.emit(epoch, InputEvent::Button { button: *button, down: false })?;
                    if i + 1 < n {
                        self.sleep_checked(epoch, Duration::from_millis(45))?;
                    }
                }
                Ok(())
            })(),
            MotorOp::DragPath { points, button, duration_ms } => (|| {
                if points.len() < 2 {
                    return Err(MotorEnd::Error("drag_path needs at least 2 points".into()));
                }
                if points.len() > MAX_DRAG_POINTS {
                    return Err(MotorEnd::Error(format!(
                        "drag_path exceeds point limit ({} > {MAX_DRAG_POINTS})",
                        points.len()
                    )));
                }
                let capped_duration_ms = (*duration_ms).min(MAX_DRAG_DURATION_MS);
                self.smooth_move(epoch, points[0], 100)?;
                self.sleep_checked(epoch, Duration::from_millis(15))?;
                self.emit(epoch, InputEvent::Button { button: *button, down: true })?;
                self.sleep_checked(epoch, Duration::from_millis(20))?;
                let seg_ms = (capped_duration_ms / (points.len() - 1) as u64).max(12);
                for &pt in &points[1..] {
                    self.smooth_move(epoch, pt, seg_ms)?;
                }
                self.sleep_checked(epoch, Duration::from_millis(15))?;
                self.emit(epoch, InputEvent::Button { button: *button, down: false })?;
                Ok(())
            })(),
            MotorOp::Scroll { x, y, dx, dy } => (|| {
                if let (Some(px), Some(py)) = (x, y) {
                    self.smooth_move(epoch, Point { x: *px, y: *py }, 90)?;
                    self.sleep_checked(epoch, Duration::from_millis(10))?;
                }
                self.emit(epoch, InputEvent::Scroll { dx: *dx, dy: *dy })
            })(),
            MotorOp::Glide { dx_px_s, dy_px_s, max_ms } => (|| {
                let mut cur = self.pos.unwrap_or(Point { x: self.monitor.w / 2.0, y: self.monitor.h / 2.0 });
                let deadline = Instant::now() + Duration::from_millis((*max_ms).min(20_000));
                let tick = Duration::from_millis(16); // ~60 Hz smooth glide
                let dt = 0.016;
                while Instant::now() < deadline {
                    if self.glide_stop.load(SeqCst) {
                        return Ok(());
                    }
                    cur = self.clamp(Point { x: cur.x + dx_px_s * dt, y: cur.y + dy_px_s * dt });
                    self.emit(epoch, InputEvent::MoveTo(cur))?;
                    self.sleep_checked(epoch, tick)?;
                }
                Ok(())
            })(),
            MotorOp::Type { text } => (|| {
                let char_count = text.chars().count();
                if char_count > MAX_TYPE_CHARS {
                    return Err(MotorEnd::Error(format!(
                        "type text exceeds limit ({char_count} > {MAX_TYPE_CHARS} chars)"
                    )));
                }
                let fast = char_count > 12;
                let gap = Duration::from_millis(if fast { 2 } else { 5 });
                for item in plan_text(text) {
                    match item {
                        TypedChar::Key(ks) => self.tap_key_fast(epoch, ks.code, ks.shift, fast)?,
                        TypedChar::Unicode(cp) => self.type_unicode(epoch, cp)?,
                        TypedChar::Skipped => continue,
                    }
                    self.sleep_checked(epoch, gap)?;
                }
                Ok(())
            })(),
            MotorOp::KeyCombo { keys } => (|| {
                if keys.is_empty() {
                    return Err(MotorEnd::Error("empty key combo".into()));
                }
                let mut strokes = Vec::with_capacity(keys.len());
                for k in keys {
                    match key_by_name(k) {
                        Some(ks) => strokes.push(ks),
                        None => return Err(MotorEnd::Error(format!("unknown key '{k}'"))),
                    }
                }
                let mut down_codes = Vec::new();
                for ks in &strokes {
                    if ks.shift && !down_codes.contains(&SHIFT) {
                        self.emit(epoch, InputEvent::Key { code: SHIFT, down: true })?;
                        down_codes.push(SHIFT);
                    }
                    self.emit(epoch, InputEvent::Key { code: ks.code, down: true })?;
                    down_codes.push(ks.code);
                    self.sleep_checked(epoch, Duration::from_millis(6))?;
                }
                self.sleep_checked(epoch, Duration::from_millis(12))?;
                for &code in down_codes.iter().rev() {
                    let _ = self.sink.send(InputEvent::Key { code, down: false });
                    self.held_keys.remove(&code);
                }
                Ok(())
            })(),
            MotorOp::KeySequence { keys, interval_ms } => (|| {
                if keys.is_empty() {
                    return Err(MotorEnd::Error("empty key sequence".into()));
                }
                let mut strokes = Vec::with_capacity(keys.len());
                for k in keys {
                    match key_by_name(k) {
                        Some(ks) => strokes.push(ks),
                        None => return Err(MotorEnd::Error(format!("unknown key '{k}'"))),
                    }
                }
                let delay = Duration::from_millis(interval_ms.unwrap_or(35).min(200));
                for (i, ks) in strokes.iter().enumerate() {
                    self.tap_key(epoch, ks.code, ks.shift)?;
                    if i + 1 < strokes.len() && !delay.is_zero() {
                        self.sleep_checked(epoch, delay)?;
                    }
                }
                Ok(())
            })(),
        };
        match res {
            Ok(()) => MotorEnd::Completed,
            Err(e) => e,
        }
    }

    fn release_all(&mut self) {
        for bcode in std::mem::take(&mut self.held_buttons) {
            let button = match bcode {
                0x111 => Button::Right,
                0x112 => Button::Middle,
                _ => Button::Left,
            };
            let _ = self.sink.send(InputEvent::Button { button, down: false });
        }
        for code in std::mem::take(&mut self.held_keys) {
            let _ = self.sink.send(InputEvent::Key { code, down: false });
        }
    }
}

#[allow(dead_code)]
fn _assert_bail_used() -> Result<()> {
    bail!("unused")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn halts_mid_drag_and_releases_button() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hands = Hands::new();
        let reflex = Reflex::spawn(
            Box::new(MockSink::new(log.clone())),
            hands.clone(),
            Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 },
            Arc::new(|| true),
        );
        let ep = hands.epoch();
        let h2 = hands.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(35));
            h2.stop();
        });
        let end = reflex.execute(
            ep,
            MotorOp::DragPath {
                points: vec![Point { x: 10.0, y: 10.0 }, Point { x: 800.0, y: 600.0 }],
                button: Button::Left,
                duration_ms: 400,
            },
        );
        assert_eq!(end, MotorEnd::Halted);
        let events = log.lock();
        let downs = events.iter().filter(|e| matches!(e, InputEvent::Button { down: true, .. })).count();
        let ups = events.iter().filter(|e| matches!(e, InputEvent::Button { down: false, .. })).count();
        assert_eq!(downs, ups, "every pressed button must be released on halt");
    }

    #[test]
    fn blocks_keys_when_focus_guard_false() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hands = Hands::new();
        let reflex = Reflex::spawn(
            Box::new(MockSink::new(log.clone())),
            hands.clone(),
            Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 },
            Arc::new(|| false),
        );
        let end = reflex.execute(hands.epoch(), MotorOp::Type { text: "hello".into() });
        assert_eq!(end, MotorEnd::KeysBlocked);
        assert!(log.lock().is_empty());
    }

    #[test]
    fn glide_stops_promptly_on_there() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hands = Hands::new();
        let reflex = Arc::new(Reflex::spawn(
            Box::new(MockSink::new(log.clone())),
            hands.clone(),
            Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 },
            Arc::new(|| true),
        ));
        let r2 = reflex.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(55));
            r2.stop_glide();
        });
        let t0 = Instant::now();
        let end = reflex.execute(hands.epoch(), MotorOp::Glide { dx_px_s: 200.0, dy_px_s: 0.0, max_ms: 5000 });
        assert_eq!(end, MotorEnd::Completed);
        assert!(t0.elapsed() < Duration::from_millis(400));
        assert!(!log.lock().is_empty());
    }

    #[test]
    fn fast_click_smooth_moves_and_presses_button() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hands = Hands::new();
        let reflex = Reflex::spawn(
            Box::new(MockSink::new(log.clone())),
            hands.clone(),
            Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 },
            Arc::new(|| true),
        );
        // Seed initial pointer position so smooth_move travels across distance.
        assert_eq!(
            reflex.execute(hands.epoch(), MotorOp::MoveTo { x: 10.0, y: 10.0, duration_ms: 0 }),
            MotorEnd::Completed
        );
        log.lock().clear();

        let t0 = Instant::now();
        let end = reflex.execute(
            hands.epoch(),
            MotorOp::Click { x: 500.0, y: 400.0, button: Button::Left, count: 1 },
        );
        let elapsed = t0.elapsed();
        assert_eq!(end, MotorEnd::Completed);
        assert!(elapsed < Duration::from_millis(250), "click took {elapsed:?}");

        let events = log.lock();
        let moves = events.iter().filter(|e| matches!(e, InputEvent::MoveTo(_))).count();
        assert!(moves >= 4, "expected smooth minimum-jerk trajectory, got {moves} move events");
        assert!(events.contains(&InputEvent::Button { button: Button::Left, down: true }));
        assert!(events.contains(&InputEvent::Button { button: Button::Left, down: false }));
    }

    #[test]
    fn fast_type_text_over_12_chars_preserves_shift_and_completes_quickly() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hands = Hands::new();
        let reflex = Reflex::spawn(
            Box::new(MockSink::new(log.clone())),
            hands.clone(),
            Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 },
            Arc::new(|| true),
        );
        let text = "https://example.com/Path?a=1";
        assert!(text.len() > 12);
        let t0 = Instant::now();
        let end = reflex.execute(hands.epoch(), MotorOp::Type { text: text.into() });
        let elapsed = t0.elapsed();
        assert_eq!(end, MotorEnd::Completed);
        assert!(elapsed < Duration::from_millis(600), "fast type_text took {elapsed:?}");

        let events = log.lock();
        let shift_downs = events.iter().filter(|e| matches!(e, InputEvent::Key { code, down: true } if *code == SHIFT)).count();
        let shift_ups = events.iter().filter(|e| matches!(e, InputEvent::Key { code, down: false } if *code == SHIFT)).count();
        assert!(shift_downs >= 3, "expected shifted chars (: P ?), got {shift_downs}");
        assert_eq!(shift_downs, shift_ups, "every SHIFT press must be released");
    }

    #[test]
    fn key_sequence_taps_keys_and_halts_promptly() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hands = Hands::new();
        let reflex = Reflex::spawn(
            Box::new(MockSink::new(log.clone())),
            hands.clone(),
            Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 },
            Arc::new(|| true),
        );

        let end = reflex.execute(
            hands.epoch(),
            MotorOp::KeySequence {
                keys: vec!["Tab".into(), "Return".into()],
                interval_ms: Some(10),
            },
        );
        assert_eq!(end, MotorEnd::Completed);
        {
            let events = log.lock();
            assert_eq!(
                *events,
                vec![
                    InputEvent::Key { code: 15, down: true },
                    InputEvent::Key { code: 15, down: false },
                    InputEvent::Key { code: 28, down: true },
                    InputEvent::Key { code: 28, down: false },
                ]
            );
        }

        // Verify hands.stop() aborts mid-sequence immediately and leaves no stuck keys.
        log.lock().clear();
        let ep = hands.epoch();
        let h2 = hands.clone();
        std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(30));
            h2.stop();
        });
        let t0 = Instant::now();
        let end = reflex.execute(
            ep,
            MotorOp::KeySequence {
                keys: vec!["Tab".into(), "Tab".into(), "Tab".into(), "Tab".into(), "Return".into()],
                interval_ms: Some(60),
            },
        );
        assert_eq!(end, MotorEnd::Halted);
        assert!(t0.elapsed() < Duration::from_millis(180), "halt took {:?}", t0.elapsed());
        let events = log.lock();
        let downs = events.iter().filter(|e| matches!(e, InputEvent::Key { down: true, .. })).count();
        let ups = events.iter().filter(|e| matches!(e, InputEvent::Key { down: false, .. })).count();
        assert_eq!(downs, ups, "every pressed key must be released on halt");
        assert!(downs < 5, "sequence should have aborted before all 5 keys, got {downs}");
    }

    #[test]
    fn type_and_drag_enforce_safety_caps() {
        let log = Arc::new(Mutex::new(Vec::new()));
        let hands = Hands::new();
        let reflex = Reflex::spawn(
            Box::new(MockSink::new(log.clone())),
            hands.clone(),
            Rect { x: 0.0, y: 0.0, w: 1920.0, h: 1080.0 },
            Arc::new(|| true),
        );

        let too_long = "a".repeat(MAX_TYPE_CHARS + 1);
        let end = reflex.execute(hands.epoch(), MotorOp::Type { text: too_long });
        assert!(matches!(end, MotorEnd::Error(ref msg) if msg.contains("exceeds limit")), "got {end:?}");
        assert!(log.lock().is_empty());

        let too_many_pts: Vec<Point> = (0..=MAX_DRAG_POINTS)
            .map(|i| Point { x: i as f64, y: i as f64 })
            .collect();
        let end = reflex.execute(
            hands.epoch(),
            MotorOp::DragPath {
                points: too_many_pts,
                button: Button::Left,
                duration_ms: 1000,
            },
        );
        assert!(matches!(end, MotorEnd::Error(ref msg) if msg.contains("exceeds point limit")), "got {end:?}");
        assert!(log.lock().is_empty());
    }
}

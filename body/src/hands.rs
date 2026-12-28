//! Lock-free atomic Hands switch: checked before every input event.
//! `epoch` increments on every freeze or stop so work planned before a halt
//! is immediately recognized as stale.

use std::sync::{
    Arc,
    atomic::{AtomicU8, AtomicU64, Ordering::SeqCst},
};

#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HandsState {
    Free = 0,
    Frozen = 1,
    Stopped = 2,
}

#[derive(Debug, Clone, Default)]
pub struct Hands {
    state: Arc<AtomicU8>,
    epoch: Arc<AtomicU64>,
}

impl Hands {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn state(&self) -> HandsState {
        match self.state.load(SeqCst) {
            0 => HandsState::Free,
            1 => HandsState::Frozen,
            _ => HandsState::Stopped,
        }
    }

    pub fn epoch(&self) -> u64 {
        self.epoch.load(SeqCst)
    }

    /// True only when hands are free and no freeze/stop happened since `epoch`.
    pub fn may_act(&self, epoch: u64) -> bool {
        self.state() == HandsState::Free && self.epoch() == epoch
    }

    /// Free -> Frozen (e.g. user starts speaking). Never weakens Stopped.
    pub fn freeze(&self) {
        if self.state.compare_exchange(0, 1, SeqCst, SeqCst).is_ok() {
            self.epoch.fetch_add(1, SeqCst);
        }
    }

    /// Frozen -> Free. No-op if Stopped.
    pub fn unfreeze(&self) -> bool {
        self.state.compare_exchange(1, 0, SeqCst, SeqCst).is_ok()
    }

    /// Hard stop (takeover, stop shortcut, voice "stop", fault). Sticky until `user_continue`.
    pub fn stop(&self) {
        self.state.store(2, SeqCst);
        self.epoch.fetch_add(1, SeqCst);
    }

    /// Leave Stopped only on explicit user "continue" or a fresh user request.
    pub fn user_continue(&self) {
        self.state.store(0, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stop_is_sticky_and_invalidates_old_epoch() {
        let h = Hands::new();
        let e = h.epoch();
        assert!(h.may_act(e));
        h.stop();
        assert_eq!(h.state(), HandsState::Stopped);
        h.freeze();
        assert!(!h.unfreeze());
        assert_eq!(h.state(), HandsState::Stopped);
        h.user_continue();
        assert!(!h.may_act(e), "pre-stop epoch must remain stale");
        assert!(h.may_act(h.epoch()));
    }

    #[test]
    fn freeze_unfreeze_bumps_epoch() {
        let h = Hands::new();
        let e = h.epoch();
        h.freeze();
        assert!(!h.may_act(e));
        assert!(h.unfreeze());
        assert!(!h.may_act(e));
        assert!(h.may_act(h.epoch()));
    }
}

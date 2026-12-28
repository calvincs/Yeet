// Pure input classification & anti-spoof policy (zero GNOME/GI dependencies, unit-testable).

export const KIND = Object.freeze({
    POINTER: 'pointer',
    BUTTON: 'button',
    SCROLL: 'scroll',
    KEY: 'key',
    TOUCH: 'touch',
    AWAY: 'away',
    OTHER: 'other',
});

/**
 * Classifies Clutter input devices into:
 * - physical hardware (has a /dev/input/* node) -> ALWAYS user
 * - claimed virtual device (created inside yeet-body's EIS claim window) -> ALWAYS injected
 * - unclaimed virtual device -> user (e.g. human remote desktop or OSK)
 */
export class InputPolicy {
    constructor(addedMap = new Map()) {
        this._added = addedMap; // device key -> { ms, name }
        this._own = new Set();  // claimed virtual device keys
        this._ownNames = new Set(); // claimed virtual device names
    }

    deviceAdded(dev, nowMs) {
        if (!dev || dev.node)
            return; // Physical devices have kernel nodes and are never virtual
        this._added.set(dev.key, {ms: nowMs, name: dev.name ?? 'virtual'});
    }

    forgetDevice(key) {
        this._added.delete(key);
        this._own.delete(key);
    }

    /** Mark virtual devices that appeared in [fromMs, toMs] as Yeet's own EIS devices. */
    claimWindow(fromMs, toMs) {
        this._own.clear();
        this._ownNames.clear();
        const claimed = [];
        for (const [key, info] of this._added.entries()) {
            if (info.ms >= fromMs && info.ms <= toMs) {
                this._own.add(key);
                if (info.name)
                    this._ownNames.add(info.name);
                claimed.push(info.name);
            }
        }
        return claimed;
    }

    /** True iff this device is Yeet's own claimed virtual device. */
    isInjected(dev) {
        if (!dev)
            return false;
        if (dev.node)
            return false; // Kernel hardware device is ALWAYS the human user
        if (this._own.has(dev.key))
            return true;
        // If Mutter re-exposes a virtual seat device with the same name as a claimed EIS device,
        // treat it as injected too (physical devices always have `dev.node` and return false above).
        if (dev.name && this._ownNames?.has(dev.name))
            return true;
        return false;
    }

    /** True iff an event from `dev` with `kind` represents genuine human takeover input.
     *
     * Unlike `mayApprove` (which fails closed on null/unknown devices), synthetic compositor/IME
     * events (null source device, IM_PREEDIT/IM_COMMIT/ENTER/LEAVE -> KIND.OTHER) must NEVER
     * trigger a false-positive emergency halt of Hands.
     */
    isUserTakeover(dev, kind) {
        if (!dev)
            return false;
        if (kind === KIND.OTHER || kind === KIND.AWAY)
            return false;
        if (this.isInjected(dev))
            return false;
        return true;
    }

    /** Only genuine non-injected input may click Approval Yes/No or settings. */
    mayApprove(dev) {
        if (!dev)
            return false;
        return !this.isInjected(dev);
    }
}

export class DoubleTap {
    constructor(windowMs = 400) {
        this._windowMs = windowMs;
        this._lastMs = -Infinity;
    }

    tap(nowMs) {
        const hit = (nowMs - this._lastMs) <= this._windowMs;
        this._lastMs = hit ? -Infinity : nowMs;
        return hit;
    }
}

export class RateLimiter {
    constructor(intervalMs, onEmit, scheduleFn, cancelFn) {
        this._interval = intervalMs;
        this._onEmit = onEmit;
        this._schedule = scheduleFn;
        this._cancel = cancelFn;
        this._last = -Infinity;
        this._pending = null;
        this._timer = 0;
    }

    push(kind, nowMs) {
        // Real takeover input always overrides 'away'
        if (this._pending && this._pending !== KIND.AWAY && kind === KIND.AWAY)
            return;
        if (nowMs - this._last >= this._interval && !this._timer) {
            this._last = nowMs;
            this._onEmit(kind);
            return;
        }
        this._pending = kind;
        if (!this._timer) {
            const wait = Math.max(1, this._interval - (nowMs - this._last));
            this._timer = this._schedule(wait, () => {
                this._timer = 0;
                const next = this._pending;
                this._pending = null;
                if (next !== null) {
                    this._last = nowMs + wait;
                    this._onEmit(next);
                }
            });
        }
    }

    destroy() {
        if (this._timer) {
            this._cancel(this._timer);
            this._timer = 0;
        }
        this._pending = null;
    }
}

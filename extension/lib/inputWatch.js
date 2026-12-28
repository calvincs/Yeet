// Mutter 50 hardware-vs-injected input watcher using core idle monitor user-active watch.
// Sees every non-synthetic event before Wayland client delivery without grabbing or consuming it.

import Clutter from 'gi://Clutter';
import GLib from 'gi://GLib';
import {InputPolicy, DoubleTap, RateLimiter, KIND} from './inputPolicy.js';

const ET = Clutter.EventType;
const nowMs = () => GLib.get_monotonic_time() / 1000;
const addedAt = new Map();
const POINTER_DEADZONE_PX = 15;
const POINTER_DEADZONE_WINDOW_MS = 250;

function kindOf(type) {
    switch (type) {
    case ET.MOTION: return KIND.POINTER;
    case ET.BUTTON_PRESS:
    case ET.BUTTON_RELEASE: return KIND.BUTTON;
    case ET.SCROLL:
    case ET.TOUCHPAD_SWIPE:
    case ET.TOUCHPAD_PINCH: return KIND.SCROLL;
    case ET.KEY_PRESS:
    case ET.KEY_RELEASE: return KIND.KEY;
    case ET.TOUCH_BEGIN:
    case ET.TOUCH_UPDATE:
    case ET.TOUCH_END: return KIND.TOUCH;
    default: return KIND.OTHER;
    }
}

export function deviceInfo(dev) {
    if (!dev)
        return null;
    return {key: dev, node: dev.get_device_node(), name: dev.get_device_name()};
}

export class InputWatch {
    constructor({onUserInput, onDoubleEscape, onApprovalEscape, doubleEscapeEnabled, isOwnUi, isApprovalOpen}) {
        this._onDoubleEscape = onDoubleEscape;
        this._onApprovalEscape = onApprovalEscape;
        this._doubleEscapeEnabled = doubleEscapeEnabled;
        this._isOwnUi = isOwnUi ?? (() => false);
        this._isApprovalOpen = isApprovalOpen ?? (() => false);
        this._motionLast = null;
        this._motionSamples = [];
        this.policy = new InputPolicy(addedAt);
        this._esc = new DoubleTap(400);
        this._limiter = new RateLimiter(
            50,
            onUserInput,
            (ms, fn) => GLib.timeout_add(GLib.PRIORITY_HIGH, ms, () => {
                fn();
                return GLib.SOURCE_REMOVE;
            }),
            id => GLib.source_remove(id),
        );
        this._monitor = global.backend.get_core_idle_monitor();
        this._watchId = 0;
        this._active = false;

        this._seat = Clutter.get_default_backend().get_default_seat();
        this._addedId = this._seat.connect('device-added', (_s, dev) =>
            this.policy.deviceAdded(deviceInfo(dev), nowMs()));
        this._removedId = this._seat.connect('device-removed', (_s, dev) =>
            this.policy.forgetDevice(dev));
    }

    setActive(active) {
        if (active === this._active)
            return;
        this._active = active;
        if (active)
            this._arm();
        else
            this._disarm();
    }

    claimOwnDevices(fromMs, toMs) {
        return this.policy.claimWindow(fromMs, toMs);
    }

    currentEventMayApprove() {
        const ev = Clutter.get_current_event();
        if (!ev)
            return false;
        return this.policy.mayApprove(deviceInfo(ev.get_source_device()));
    }

    _arm() {
        if (this._watchId === 0)
            this._watchId = this._monitor.add_user_active_watch(() => this._fired());
    }

    _disarm() {
        this._resetMotionDeadzone();
        if (this._watchId !== 0) {
            this._monitor.remove_watch(this._watchId);
            this._watchId = 0;
        }
    }

    _resetMotionDeadzone() {
        this._motionLast = null;
        this._motionSamples = [];
    }

    _passedMotionDeadzone(x, y, t) {
        const cutoff = t - POINTER_DEADZONE_WINDOW_MS;
        while (this._motionSamples.length > 0 && this._motionSamples[0].t < cutoff)
            this._motionSamples.shift();
        if (!this._motionLast || (t - this._motionLast.t) > POINTER_DEADZONE_WINDOW_MS) {
            this._motionLast = {x, y, t};
            return false;
        }
        const d = Math.hypot(x - this._motionLast.x, y - this._motionLast.y);
        this._motionLast = {x, y, t};
        if (d > 0)
            this._motionSamples.push({t, d});
        let sum = 0;
        for (const s of this._motionSamples)
            sum += s.d;
        if (sum >= POINTER_DEADZONE_PX) {
            this._resetMotionDeadzone();
            return true;
        }
        return false;
    }

    _fired() {
        this._watchId = 0;
        if (this._active)
            this._arm();
        const ev = Clutter.get_current_event();
        if (!ev)
            return;
        const synFlag = Clutter.EventFlags?.FLAG_SYNTHETIC ?? Clutter.EventFlags?.SYNTHETIC ?? 0;
        if (synFlag && (ev.get_flags?.() & synFlag))
            return;
        const type = ev.type();
        const rawKind = kindOf(type);
        const dev = deviceInfo(ev.get_source_device());
        if (!this.policy.isUserTakeover(dev, rawKind))
            return;
        const t = nowMs();
        const approvalOpen = this._isApprovalOpen();

        if (type === ET.KEY_PRESS && ev.get_key_symbol() === Clutter.KEY_Escape) {
            if (approvalOpen) {
                this._resetMotionDeadzone();
                this._onApprovalEscape?.();
                this._limiter.push(KIND.KEY, t);
                return;
            }
            if (this._doubleEscapeEnabled() && this._esc.tap(t)) {
                this._resetMotionDeadzone();
                this._onDoubleEscape();
                return;
            }
        }

        // While an approval prompt is open, moving the pointer toward Allow/Deny must never cancel it.
        if (approvalOpen && rawKind === KIND.POINTER) {
            this._resetMotionDeadzone();
            this._limiter.push(KIND.AWAY, t);
            return;
        }

        if (this._isOwnUi(ev)) {
            if (rawKind === KIND.POINTER)
                this._resetMotionDeadzone();
            this._limiter.push(KIND.AWAY, t);
            return;
        }

        // Require >= 15px cumulative displacement within 250ms for motion events so a 1px desk bump
        // never aborts a running task (clicks, scroll, touch, and keys remain instant).
        if (rawKind === KIND.POINTER) {
            const [x, y] = ev.get_coords();
            if (!this._passedMotionDeadzone(x, y, t))
                return;
        } else {
            this._resetMotionDeadzone();
        }

        this._limiter.push(rawKind, t);
    }

    destroy() {
        this.setActive(false);
        this._limiter.destroy();
        if (this._addedId)
            this._seat.disconnect(this._addedId);
        if (this._removedId)
            this._seat.disconnect(this._removedId);
    }
}

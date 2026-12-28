// Floating status bar, hardware-guarded approval prompt, and temporary overlay drawings.

import Clutter from 'gi://Clutter';
import GLib from 'gi://GLib';
import GObject from 'gi://GObject';
import St from 'gi://St';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import * as PanelMenu from 'resource:///org/gnome/shell/ui/panelMenu.js';
import * as PopupMenu from 'resource:///org/gnome/shell/ui/popupMenu.js';
import {connectorMap, monitorIndexFor} from './facts.js';

export class FloatingBar {
    constructor({getConnector, mayApprove, onStop, onContinue, onApproval, onLayoutChanged}) {
        this._getConnector = getConnector;
        this._mayApprove = mayApprove;
        this._onStop = onStop;
        this._onContinue = onContinue;
        this._onApproval = onApproval;
        this._onLayoutChanged = onLayoutChanged ?? (() => {});
        this._destroyed = false;
        this._approvalId = null;
        this._state = 'not-running';
        this._visualState = 'not-running';
        this._corner = 'top-right';
        this._hovered = false;
        this._leaveTimer = 0;
        this._pulseTimer = 0;
        this._pulseHigh = true;
        this._placeIdle = 0;
        this._progressText = '';
        this._detailText = '';
        this._bgCount = 0;

        this.actor = new St.BoxLayout({style_class: 'yeet-bar', vertical: true, reactive: true});
        this.actor.connect('destroy', () => {
            this._destroyed = true;
            if (this._leaveTimer) {
                GLib.source_remove(this._leaveTimer);
                this._leaveTimer = 0;
            }
            if (this._pulseTimer) {
                GLib.source_remove(this._pulseTimer);
                this._pulseTimer = 0;
            }
            if (this._placeIdle) {
                GLib.source_remove(this._placeIdle);
                this._placeIdle = 0;
            }
        });
        const top = new St.BoxLayout({style_class: 'yeet-row', x_expand: true});
        this._dot = new St.Widget({style_class: 'yeet-dot yeet-dot-not-running', y_align: Clutter.ActorAlign.CENTER});
        this._title = new St.Label({style_class: 'yeet-title', text: 'Yeet', y_align: Clutter.ActorAlign.CENTER});
        this._stopBtn = new St.Button({style_class: 'yeet-btn yeet-btn-stop', label: 'Stop'});
        this._contBtn = new St.Button({style_class: 'yeet-btn', label: 'Continue'});
        this._stopBtn.hide();
        this._contBtn.hide();

        this._stopBtn.connect('clicked', () => {
            if (this._mayApprove()) this._onStop();
        });
        this._contBtn.connect('clicked', () => {
            if (this._mayApprove()) this._onContinue();
        });

        top.add_child(this._dot);
        top.add_child(this._title);
        top.add_child(this._contBtn);
        top.add_child(this._stopBtn);
        this.actor.add_child(top);

        // Hover-revealed detail drawer (hidden in compact mode so stats never obstruct or confuse the model)
        this._detailBox = new St.BoxLayout({vertical: true, style: 'spacing: 3px;'});
        this._progress = new St.Label({style_class: 'yeet-progress', text: ''});
        this._progress.hide();
        this._text = new St.Label({style_class: 'yeet-text', text: ''});
        this._text.clutter_text.line_wrap = true;
        this._detailBox.add_child(this._progress);
        this._detailBox.add_child(this._text);
        this._detailBox.hide();
        this.actor.add_child(this._detailBox);

        this._apprBox = new St.BoxLayout({style_class: 'yeet-approval-box', vertical: true});
        this._apprLabel = new St.Label({style_class: 'yeet-text'});
        this._apprLabel.clutter_text.line_wrap = true;
        const btns = new St.BoxLayout({style_class: 'yeet-row'});
        this._yesBtn = new St.Button({style_class: 'yeet-btn yeet-btn-yes', label: 'Allow'});
        this._noBtn = new St.Button({style_class: 'yeet-btn', label: 'Deny'});
        this._yesBtn.connect('clicked', () => this._replyApproval(true));
        this._noBtn.connect('clicked', () => this._replyApproval(false));
        btns.add_child(this._yesBtn);
        btns.add_child(this._noBtn);
        this._apprBox.add_child(this._apprLabel);
        this._apprBox.add_child(btns);
        this._apprBox.hide();
        this.actor.add_child(this._apprBox);

        this.actor.connect('enter-event', () => {
            if (this._destroyed) return Clutter.EVENT_PROPAGATE;
            if (this._leaveTimer) {
                GLib.source_remove(this._leaveTimer);
                this._leaveTimer = 0;
            }
            if (!this._hovered) {
                this._hovered = true;
                this._syncVisuals();
            }
            return Clutter.EVENT_PROPAGATE;
        });
        this.actor.connect('leave-event', () => {
            if (this._destroyed) return Clutter.EVENT_PROPAGATE;
            if (this._leaveTimer) GLib.source_remove(this._leaveTimer);
            this._leaveTimer = GLib.timeout_add(GLib.PRIORITY_DEFAULT, 220, () => {
                this._leaveTimer = 0;
                if (!this._destroyed && this._hovered) {
                    this._hovered = false;
                    this._syncVisuals();
                }
                return GLib.SOURCE_REMOVE;
            });
            return Clutter.EVENT_PROPAGATE;
        });

        Main.layoutManager.addTopChrome(this.actor, {trackFullscreen: false});
        this._syncVisuals();
    }

    _targetMonitorGeometry() {
        const ctl = this._getConnector();
        const cmap = connectorMap();
        const n = global.display.get_n_monitors();
        let idx = 0;
        // Prefer a monitor other than the controlled monitor when 2+ monitors exist.
        for (let i = 0; i < n; i++) {
            if (cmap.get(i) !== ctl) {
                idx = i;
                break;
            }
        }
        return global.display.get_monitor_geometry(idx);
    }

    _place() {
        if (this._destroyed)
            return;
        try {
            const g = this._targetMonitorGeometry();
            const [, natW] = this.actor.get_preferred_width(-1);
            const [, natH] = this.actor.get_preferred_height(natW);
            const w = Math.max(84, Math.ceil(natW || 110));
            const h = Math.max(26, Math.ceil(natH || 30));
            const margin = 14;
            const topY = g.y + 42;
            const botY = g.y + g.height - h - margin;
            const leftX = g.x + margin;
            const rightX = g.x + g.width - w - margin;

            let px = rightX;
            let py = topY;
            if (this._corner === 'bottom-left') {
                px = leftX;
                py = botY;
            } else if (this._corner === 'top-left') {
                px = leftX;
                py = topY;
            } else if (this._corner === 'bottom-right') {
                px = rightX;
                py = botY;
            }
            this.actor.set_position(Math.round(px), Math.round(py));
            this._onLayoutChanged();
        } catch (_e) {
            // Actor may be disposed during GNOME Shell shutdown.
        }
    }

    _schedulePlace() {
        if (this._destroyed || this._placeIdle)
            return;
        this._placeIdle = GLib.idle_add(GLib.PRIORITY_DEFAULT_IDLE, () => {
            this._placeIdle = 0;
            this._place();
            return GLib.SOURCE_REMOVE;
        });
    }

    reposition() {
        this._place();
        this._schedulePlace();
    }

    _updatePulse() {
        if (this._destroyed)
            return;
        const vst = this._approvalId ? 'approval' : this._visualState;
        const shouldPulse = ['acting', 'thinking', 'approval'].includes(vst);
        if (!shouldPulse) {
            if (this._pulseTimer) {
                GLib.source_remove(this._pulseTimer);
                this._pulseTimer = 0;
            }
            try {
                this._dot.remove_all_transitions?.();
                this._dot.opacity = 255;
            } catch (_e) {}
            return;
        }
        if (this._pulseTimer)
            return;
        this._pulseHigh = true;
        this._pulseTimer = GLib.timeout_add(GLib.PRIORITY_DEFAULT, 620, () => {
            if (this._destroyed) {
                this._pulseTimer = 0;
                return GLib.SOURCE_REMOVE;
            }
            this._pulseHigh = !this._pulseHigh;
            try {
                this._dot.ease({
                    opacity: this._pulseHigh ? 255 : 95,
                    duration: 480,
                    mode: Clutter.AnimationMode.EASE_IN_OUT_QUAD,
                });
            } catch (_e) {
                this._pulseTimer = 0;
                return GLib.SOURCE_REMOVE;
            }
            return GLib.SOURCE_CONTINUE;
        });
    }

    _syncVisuals() {
        if (this._destroyed)
            return;
        try {
            const hasApproval = Boolean(this._approvalId);
            const expanded = this._hovered || hasApproval;
            const vst = hasApproval ? 'approval' : this._visualState;

            const barClasses = ['yeet-bar'];
            if (expanded) barClasses.push('yeet-bar-expanded');
            if (['listening', 'acting', 'thinking', 'stopped', 'approval'].includes(vst))
                barClasses.push(`yeet-bar-${vst}`);
            this.actor.style_class = barClasses.join(' ');
            this._dot.style_class = `yeet-dot yeet-dot-${vst}`;

            const baseLabel = {
                'not-running': 'Yeet',
                idle: 'Yeet',
                listening: 'Listening',
                acting: 'Working',
                thinking: 'Thinking',
                stopped: 'Stopped',
                approval: 'Confirm',
            }[vst] ?? 'Yeet';
            const bgBadge = this._bgCount > 0 ? ` · ${this._bgCount} bg` : '';
            const compactLabel = `${baseLabel}${bgBadge}`;
            this._title.text = expanded && baseLabel !== 'Yeet' ? `Yeet · ${compactLabel}` : compactLabel;

            // Show action buttons ONLY on hover (or Continue when stopped & hovered)
            this._stopBtn.visible = expanded && (this._state === 'acting' || this._state === 'listening');
            this._contBtn.visible = expanded && this._state === 'stopped';

            // Show stats/details ONLY when hovered (keeps screen clean and prevents model reading HUD text!)
            const hasDetail = Boolean(this._progressText || this._detailText);
            this._detailBox.visible = this._hovered && !hasApproval && hasDetail;
            if (this._progressText) {
                this._progress.text = this._progressText;
                this._progress.show();
            } else {
                this._progress.hide();
            }
            this._text.text = this._detailText;
            this._text.visible = Boolean(this._detailText);

            this._updatePulse();
            this._place();
            this._schedulePlace();
        } catch (_e) {
            // Actor may already be disposed during GNOME Shell session teardown.
        }
    }

    rectOnControlled() {
        if (this._destroyed)
            return null;
        try {
            const ctl = this._getConnector();
            const idx = monitorIndexFor(ctl);
            if (idx < 0 || !this.actor.visible)
                return null;
            const g = global.display.get_monitor_geometry(idx);
            const [ax, ay] = this.actor.get_transformed_position();
            const [aw, ah] = this.actor.get_transformed_size();
            const x0 = Math.max(ax, g.x) - g.x;
            const y0 = Math.max(ay, g.y) - g.y;
            const x1 = Math.min(ax + aw, g.x + g.width) - g.x;
            const y1 = Math.min(ay + ah, g.y + g.height) - g.y;
            if (x1 <= x0 || y1 <= y0)
                return null;
            return {x: x0, y: y0, w: x1 - x0, h: y1 - y0};
        } catch (_e) {
            return null;
        }
    }

    setState(payload) {
        this.setModel(payload);
    }

    setModel(m) {
        if (this._destroyed || !m)
            return;
        if (typeof m.corner === 'string' && ['top-right', 'bottom-left', 'top-left', 'bottom-right'].includes(m.corner))
            this._corner = m.corner;
        if (typeof m.state === 'string') {
            this._state = m.state;
            this._visualState = (m.state === 'acting' && m.waiting) ? 'thinking' : m.state;
            if (m.state === 'not-running')
                this._bgCount = 0;
        }
        if (m.bg_count !== undefined && m.bg_count !== null) {
            const n = Number(m.bg_count || 0);
            this._bgCount = Number.isFinite(n) && n > 0 ? Math.floor(n) : 0;
        }
        if (typeof m.progress === 'string')
            this._progressText = m.progress;
        else if (m.progress === null || this._state === 'idle' || this._state === 'listening' || this._state === 'not-running')
            this._progressText = '';
        if (typeof m.text === 'string')
            this._detailText = m.text;
        this._syncVisuals();
    }

    showApproval(id, ask) {
        if (this._destroyed)
            return;
        try {
            this._approvalId = id;
            const q = ask.question ?? 'Allow this action?';
            const d = ask.detail ? `\n${ask.detail}` : '';
            this._apprLabel.text = `${q}${d}`;
            this._yesBtn.label = ask.yes ?? 'Allow';
            this._noBtn.label = ask.no ?? 'Deny';
            this._apprBox.show();
            this._syncVisuals();
        } catch (_e) {}
    }

    hideApproval(id) {
        if (this._destroyed)
            return;
        if (!id || this._approvalId === id) {
            this._approvalId = null;
            try {
                this._apprBox.hide();
            } catch (_e) {}
            this._syncVisuals();
        }
    }

    _replyApproval(yes) {
        // Anti-spoof invariant: reject any click originating from Yeet's own virtual device!
        if (this._destroyed || !this._mayApprove())
            return;
        const id = this._approvalId;
        if (!id)
            return;
        this._approvalId = null;
        try {
            this._apprBox.hide();
        } catch (_e) {}
        this._syncVisuals();
        this._onApproval(id, yes);
    }

    containsPoint(x, y) {
        if (this._destroyed)
            return false;
        try {
            if (!this.actor.visible)
                return false;
            const [ax, ay] = this.actor.get_transformed_position();
            const [aw, ah] = this.actor.get_transformed_size();
            return x >= ax && y >= ay && x <= ax + aw && y <= ay + ah;
        } catch (_e) {
            return false;
        }
    }

    destroy() {
        this._destroyed = true;
        if (this._leaveTimer) {
            GLib.source_remove(this._leaveTimer);
            this._leaveTimer = 0;
        }
        if (this._pulseTimer) {
            GLib.source_remove(this._pulseTimer);
            this._pulseTimer = 0;
        }
        if (this._placeIdle) {
            GLib.source_remove(this._placeIdle);
            this._placeIdle = 0;
        }
        try {
            Main.layoutManager.removeChrome(this.actor);
            this.actor.destroy();
        } catch (_e) {}
    }
}

export class Overlay {
    constructor({getConnector} = {}) {
        this._getConnector = getConnector ?? (() => '');
        this._destroyed = false;
        this._group = new Clutter.Actor({reactive: false});
        this._timer = 0;
        this._transient = false;
        this._group.connect('destroy', () => {
            this._destroyed = true;
            this._group = null;
            if (this._timer) {
                GLib.source_remove(this._timer);
                this._timer = 0;
            }
        });
        Main.uiGroup.add_child(this._group);
    }

    draw(spec) {
        if (this._destroyed || !this._group)
            return;
        if (!spec.append)
            this.clear();
        const idx = monitorIndexFor(spec.connector || this._getConnector());
        if (idx < 0)
            return;
        const g = global.display.get_monitor_geometry(idx);
        const shapes = Array.isArray(spec.shapes) ? spec.shapes.slice(0, 200) : [];
        for (const s of shapes) {
            if (s.kind === 'badge' || s.kind === 'label') {
                const lbl = new St.Label({style_class: 'yeet-badge', text: String(s.text ?? '')});
                lbl.set_position(g.x + (s.x ?? 0), g.y + (s.y ?? 0));
                this._group.add_child(lbl);
            } else if (s.kind === 'box') {
                const box = new St.Widget({
                    style: `border: 2px solid ${s.color ?? '#f97316'}; border-radius: 4px;`,
                    x: g.x + (s.x ?? 0),
                    y: g.y + (s.y ?? 0),
                    width: Math.max(4, s.w ?? 20),
                    height: Math.max(4, s.h ?? 20),
                });
                this._group.add_child(box);
            }
        }
        this._transient = Boolean(spec.transient);
        if (spec.ttl_ms > 0) {
            const ttl = Math.min(Math.max(spec.ttl_ms, 100), 300000);
            if (this._timer) {
                GLib.source_remove(this._timer);
                this._timer = 0;
            }
            this._timer = GLib.timeout_add(GLib.PRIORITY_DEFAULT, ttl, () => {
                this._timer = 0;
                this.clear();
                return GLib.SOURCE_REMOVE;
            });
        }
    }

    onUserInput() {
        if (this._transient)
            this.clear();
    }

    clear() {
        if (this._timer) {
            GLib.source_remove(this._timer);
            this._timer = 0;
        }
        this._transient = false;
        if (this._destroyed || !this._group)
            return;
        try {
            this._group.destroy_all_children();
        } catch (_e) {}
    }

    destroy() {
        if (this._timer) {
            GLib.source_remove(this._timer);
            this._timer = 0;
        }
        if (this._destroyed || !this._group)
            return;
        this.clear();
        const group = this._group;
        this._destroyed = true;
        this._group = null;
        try {
            Main.uiGroup.remove_child(group);
        } catch (_e) {}
        try {
            group.destroy();
        } catch (_e) {}
    }
}

export const PanelIndicator = GObject.registerClass(
class PanelIndicator extends PanelMenu.Button {
    _init({mayApprove, onStop, onContinue, onListen, onUndo, onToggleBar, onCare}) {
        super._init(0.0, 'Yeet');
        this._mayApprove = mayApprove;
        this._destroyed = false;
        this.connect('destroy', () => {
            this._destroyed = true;
        });

        const box = new St.BoxLayout({style_class: 'panel-status-menu-box'});
        this._icon = new St.Icon({icon_name: 'audio-input-microphone-symbolic', style_class: 'system-status-icon'});
        this._stateLbl = new St.Label({text: 'Yeet', y_align: Clutter.ActorAlign.CENTER});
        box.add_child(this._icon);
        box.add_child(this._stateLbl);
        this.add_child(box);

        this._micSwitch = new PopupMenu.PopupSwitchMenuItem('Listening', false);
        this._micSwitch.connect('toggled', (_item, state) => {
            if (this._mayApprove()) onListen(state);
        });
        this.menu.addMenuItem(this._micSwitch);

        this._stopItem = new PopupMenu.PopupMenuItem('Stop');
        this._stopItem.connect('activate', () => {
            if (this._mayApprove()) onStop();
        });
        this.menu.addMenuItem(this._stopItem);

        this._contItem = new PopupMenu.PopupMenuItem('Continue');
        this._contItem.connect('activate', () => {
            if (this._mayApprove()) onContinue();
        });
        this.menu.addMenuItem(this._contItem);

        this._undoItem = new PopupMenu.PopupMenuItem('Undo last change');
        this._undoItem.connect('activate', () => {
            if (this._mayApprove()) onUndo();
        });
        this.menu.addMenuItem(this._undoItem);

        this.menu.addMenuItem(new PopupMenu.PopupSeparatorMenuItem());

        this._barSwitch = new PopupMenu.PopupSwitchMenuItem('Show floating bar', true);
        this._barSwitch.connect('toggled', (_item, state) => {
            if (this._mayApprove()) onToggleBar(state);
        });
        this.menu.addMenuItem(this._barSwitch);

        this._careSwitch = new PopupMenu.PopupSwitchMenuItem('Careful mode (ask every mutation)', false);
        this._careSwitch.connect('toggled', (_item, state) => {
            if (this._mayApprove()) onCare(state);
        });
        this.menu.addMenuItem(this._careSwitch);
    }

    setState(st, mic) {
        if (this._destroyed)
            return;
        const tag = {
            'not-running': 'Yeet · off',
            idle: 'Yeet',
            listening: 'Yeet · mic',
            acting: 'Yeet · work',
            stopped: 'Yeet · stop',
            approval: 'Yeet · ?',
        }[st] ?? 'Yeet';
        try {
            if (this._stateLbl)
                this._stateLbl.text = tag;
            if (typeof mic === 'boolean' && this._micSwitch)
                this._micSwitch.setToggleState(mic);
        } catch (_e) {
            // Actor may already be disposed during GNOME Shell session teardown.
        }
    }

    setBarVisible(vis) {
        if (this._destroyed)
            return;
        try {
            if (this._barSwitch)
                this._barSwitch.setToggleState(vis);
        } catch (_e) {
            // Actor may already be disposed during GNOME Shell session teardown.
        }
    }
});

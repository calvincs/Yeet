// Live GNOME Shell 50 facts: windows, monitors, lock state, and Shell modal dialogs.

import GLib from 'gi://GLib';
import Meta from 'gi://Meta';
import Shell from 'gi://Shell';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';

export function isLocked() {
    return Boolean(Main.sessionMode?.isLocked || Main.screenShield?.locked);
}

export function connectorMap() {
    const map = new Map();
    const mm = global.backend.get_monitor_manager();
    for (const lm of mm.get_logical_monitors()) {
        const monitors = lm.get_monitors();
        if (monitors.length > 0)
            map.set(lm.get_number(), monitors[0].get_connector());
    }
    return map;
}

export function monitorIndexFor(connector) {
    return global.backend.get_monitor_manager().get_monitor_for_connector(connector);
}

function detectShellModal() {
    const stack = Main.modalActorFocusStack;
    if (!Array.isArray(stack) || stack.length === 0)
        return null;
    for (let i = stack.length - 1; i >= 0; i--) {
        const actor = stack[i]?.actor;
        if (!actor)
            continue;
        const name = actor.constructor?.name ?? '';
        if (/(Keyring|Authentication|Polkit|Password|NetworkSecret|EndSession|ModalDialog)/i.test(name)) {
            return {kind: name, title: actor.title ?? ''};
        }
    }
    return null;
}

const _TRANSIENT_WINDOW_TYPES = new Set([
    Meta.WindowType?.POPUP_MENU,
    Meta.WindowType?.DROPDOWN_MENU,
    Meta.WindowType?.MENU,
    Meta.WindowType?.TOOLTIP,
    Meta.WindowType?.COMBO,
    Meta.WindowType?.DND,
    Meta.WindowType?.SPLASHSCREEN,
    Meta.WindowType?.OVERRIDE_OTHER,
].filter(t => t !== undefined));

function windowKind(w) {
    const WT = Meta.WindowType;
    switch (w.get_window_type()) {
    case WT.NORMAL: return 'normal';
    case WT.DIALOG: return 'dialog';
    case WT.MODAL_DIALOG: return 'modal_dialog';
    case WT.POPUP_MENU: return 'popup_menu';
    case WT.DROPDOWN_MENU: return 'dropdown_menu';
    case WT.UTILITY: return 'utility';
    default: return 'other';
    }
}

export class FactsWatcher {
    constructor(getConnector, onChanged, getBarRect) {
        this._getConnector = getConnector;
        this._onChanged = onChanged;
        this._getBarRect = getBarRect;
        this._tracker = Shell.WindowTracker.get_default();
        this._timer = 0;
        this._sigIds = [];
        this._destroyingActors = new WeakSet();

        const d = global.display;
        this._sigIds.push([d, d.connect('notify::focus-window', () => this.dirty())]);
        this._sigIds.push([d, d.connect('window-created', () => this.dirty())]);
        this._sigIds.push([d, d.connect('restacked', () => this.dirty())]);
        const wm = global.window_manager;
        if (wm) {
            this._sigIds.push([wm, wm.connect('destroy', (_wm, actor) => {
                if (actor)
                    this._destroyingActors.add(actor);
                this.dirty();
            })]);
            this._sigIds.push([wm, wm.connect('map', () => this.dirty())]);
            this._sigIds.push([wm, wm.connect('size-changed', () => this.dirty())]);
            this._sigIds.push([wm, wm.connect('minimize', () => this.dirty())]);
            this._sigIds.push([wm, wm.connect('unminimize', () => this.dirty())]);
        }
        if (Main.screenShield)
            this._sigIds.push([Main.screenShield, Main.screenShield.connect('locked-changed', () => this.dirty())]);
    }

    dirty() {
        if (this._timer)
            return;
        this._timer = GLib.timeout_add(GLib.PRIORITY_DEFAULT, 40, () => {
            this._timer = 0;
            this._onChanged(this.json());
            return GLib.SOURCE_REMOVE;
        });
    }

    snapshot() {
        const cmap = connectorMap();
        const n = global.display.get_n_monitors();
        const monitors = [];
        for (let i = 0; i < n; i++) {
            const c = cmap.get(i) ?? `Monitor-${i}`;
            const g = global.display.get_monitor_geometry(i);
            monitors.push([c, {x: g.x, y: g.y, w: g.width, h: g.height}]);
        }
        const focusWin = global.display.get_focus_window();
        const windows = [];
        const actors = global.get_window_actors();
        let stackIdx = 0;
        for (const a of actors) {
            if (this._destroyingActors.has(a) || a.is_destroyed?.())
                continue;
            const w = a.meta_window;
            if (!w || w.is_override_redirect())
                continue;
            if (_TRANSIENT_WINDOW_TYPES.has(w.get_window_type?.()))
                continue;
            if (w.get_client_type && w.get_client_type() === Meta.WindowClientType.WAYLAND && !w.mapped)
                continue;
            const app = this._tracker.get_window_app(w);
            const appId = (app && !app.is_window_backed())
                ? app.get_id().replace(/\.desktop$/, '')
                : (w.get_wm_class() ?? (app ? app.get_id().replace(/\.desktop$/, '') : ''));
            const mi = w.get_monitor();
            const mon = mi >= 0 ? (cmap.get(mi) ?? '') : '';
            const r = w.get_frame_rect();
            windows.push({
                id: w.get_id(),
                app_id: appId,
                title: w.get_title() ?? '',
                monitor: mon,
                focused: Boolean(focusWin && w.get_id() === focusWin.get_id()),
                rect: {x: r.x, y: r.y, w: r.width, h: r.height},
                pid: w.get_pid(),
                kind: windowKind(w),
                can_close: typeof w.can_close === 'function' ? Boolean(w.can_close()) : true,
                minimized: Boolean(w.minimized),
                stack: stackIdx++,
            });
        }
        const [px, py] = global.get_pointer();
        return {
            windows,
            locked: isLocked(),
            monitors,
            modal: detectShellModal(),
            bar_rect: this._getBarRect ? this._getBarRect() : null,
            pointer: {x: px, y: py},
        };
    }

    json() {
        return JSON.stringify(this.snapshot());
    }

    destroy() {
        if (this._timer) {
            GLib.source_remove(this._timer);
            this._timer = 0;
        }
        for (const [obj, id] of this._sigIds) {
            try { obj.disconnect(id); } catch {}
        }
        this._sigIds = [];
    }
}

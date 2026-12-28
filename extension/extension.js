// Thin GNOME Shell 50 extension for Yeet.
// No LLM logic, no network, no decisions — only hardware input watch, window/modal facts,
// floating status bar, hardware-guarded approvals, and temporary overlays.

import Gio from 'gi://Gio';
import GLib from 'gi://GLib';
import Meta from 'gi://Meta';
import * as Main from 'resource:///org/gnome/shell/ui/main.js';
import {Extension} from 'resource:///org/gnome/shell/extensions/extension.js';

import {FactsWatcher, isLocked, monitorIndexFor} from './lib/facts.js';
import {InputWatch} from './lib/inputWatch.js';
import {FloatingBar, Overlay, PanelIndicator} from './lib/ui.js';

const BUS_NAME = 'org.yeet.Shell';
const OBJECT_PATH = '/org/yeet/Shell';
const IFACE = 'org.yeet.Shell1';
const BODY_NAME = 'org.yeet.Body';

const IFACE_XML = `
<node>
  <interface name="${IFACE}">
    <method name="GetFacts"><arg type="s" direction="out" name="json"/></method>
    <method name="SetConnector"><arg type="s" direction="in" name="connector"/></method>
    <method name="SetBar"><arg type="s" direction="in" name="json"/></method>
    <method name="AskApproval">
      <arg type="s" direction="in" name="id"/><arg type="s" direction="in" name="text_json"/>
    </method>
    <method name="CancelApproval"><arg type="s" direction="in" name="id"/></method>
    <method name="Draw"><arg type="s" direction="in" name="json"/></method>
    <method name="ClearDrawings"/>
    <method name="FocusWindow"><arg type="t" direction="in" name="id"/></method>
    <method name="MoveToMonitor">
      <arg type="t" direction="in" name="id"/><arg type="s" direction="in" name="connector"/>
    </method>
    <method name="MaximizeWindow">
      <arg type="t" direction="in" name="id"/><arg type="b" direction="in" name="on"/>
    </method>
    <method name="TileWindow">
      <arg type="u" direction="in" name="id"/><arg type="s" direction="in" name="side"/>
      <arg type="b" direction="out" name="ok"/>
    </method>
    <method name="CloseWindow"><arg type="t" direction="in" name="id"/></method>
    <method name="ClaimDevices">
      <arg type="t" direction="in" name="from_us"/><arg type="t" direction="in" name="to_us"/>
      <arg type="as" direction="out" name="names"/>
    </method>
    <method name="Repaint"/>
    <signal name="FactsChanged"><arg type="s" name="json"/></signal>
    <signal name="UserInput"><arg type="s" name="kind"/></signal>
    <signal name="StopPressed"/>
    <signal name="ContinuePressed"/>
    <signal name="ListenPressed"><arg type="b" name="on"/></signal>
    <signal name="UndoPressed"/>
    <signal name="CareToggled"><arg type="b" name="careful"/></signal>
    <signal name="Approval"><arg type="s" name="id"/><arg type="b" name="yes"/></signal>
  </interface>
</node>`;

const IFACE_INFO = Gio.DBusNodeInfo.new_for_xml(IFACE_XML).interfaces[0];

const _NON_CLOSABLE_TYPES = new Set([
    Meta.WindowType?.POPUP_MENU,
    Meta.WindowType?.DROPDOWN_MENU,
    Meta.WindowType?.MENU,
    Meta.WindowType?.TOOLTIP,
    Meta.WindowType?.COMBO,
    Meta.WindowType?.DND,
    Meta.WindowType?.SPLASHSCREEN,
    Meta.WindowType?.OVERRIDE_OTHER,
].filter(t => t !== undefined));

function findWindow(id) {
    for (const a of global.get_window_actors()) {
        if (a.is_destroyed?.())
            continue;
        const w = a.meta_window;
        if (!w || w.get_id() !== id)
            continue;
        if (w.get_client_type && w.get_client_type() === Meta.WindowClientType.WAYLAND && !w.mapped)
            return null;
        return w;
    }
    return null;
}

export default class YeetExtension extends Extension {
    enable() {
        this._destroyed = false;
        this._settings = this.getSettings();
        this._conn = Gio.DBus.session;
        this._bodyOwner = null;
        this._sessionConnector = '';
        const connector = () => this._sessionConnector || this._settings.get_string('controlled-connector');

        const mayApprove = () => !isLocked() && this._input.currentEventMayApprove();
        this._overlay = new Overlay({getConnector: connector});
        this._bar = new FloatingBar({
            getConnector: connector,
            mayApprove,
            onStop: () => this._emit('StopPressed'),
            onContinue: () => this._emit('ContinuePressed'),
            onApproval: (id, yes) => this._emit('Approval', '(sb)', [id, yes]),
            onLayoutChanged: () => this._facts?.dirty(),
        });
        this._indicator = new PanelIndicator({
            mayApprove,
            onStop: () => this._emit('StopPressed'),
            onContinue: () => this._emit('ContinuePressed'),
            onListen: on => this._emit('ListenPressed', '(b)', [on]),
            onUndo: () => this._emit('UndoPressed'),
            onToggleBar: vis => {
                this._settings.set_boolean('bar-hidden', !vis);
                this._bar.actor.visible = vis;
                this._facts?.dirty();
            },
            onCare: careful => this._emit('CareToggled', '(b)', [careful]),
        });
        Main.panel.addToStatusArea(this.uuid, this._indicator);
        if (this._settings.get_boolean('bar-hidden')) {
            this._bar.actor.hide();
            this._indicator.setBarVisible(false);
        }

        this._input = new InputWatch({
            onUserInput: kind => {
                this._overlay.onUserInput();
                this._emit('UserInput', '(s)', [kind]);
            },
            onDoubleEscape: () => this._emit('StopPressed'),
            onApprovalEscape: () => this._bar?._replyApproval(false),
            doubleEscapeEnabled: () => this._settings.get_boolean('double-escape-stop'),
            isApprovalOpen: () => Boolean(this._bar?._approvalId),
            isOwnUi: ev => {
                const [x, y] = ev.get_coords();
                if (this._bar.containsPoint(x, y))
                    return true;
                if (this._indicator?.menu?.isOpen)
                    return true;
                return false;
            },
        });

        this._facts = new FactsWatcher(
            connector,
            json => this._emit('FactsChanged', '(s)', [json]),
            () => this._bar.rectOnControlled(),
        );

        const handlers = {
            GetFacts: () => this._destroyed ? '{}' : this._facts.json(),
            SetConnector: ([conn]) => {
                if (this._destroyed)
                    return;
                this._sessionConnector = typeof conn === 'string' ? conn.trim() : '';
                this._bar?.reposition();
                this._facts?.dirty();
            },
            SetBar: ([json]) => {
                if (this._destroyed)
                    return;
                const m = JSON.parse(json);
                this._bar.setModel(m);
                this._indicator?.setState(m.state ?? 'idle', m.mic);
                if (m.state === 'approval' || m.state === 'stopped')
                    this._bar.actor.show();
            },
            AskApproval: ([id, textJson]) => {
                if (this._destroyed)
                    return;
                this._bar.actor.show();
                this._bar.showApproval(id, JSON.parse(textJson));
                this._indicator?.setState('approval');
            },
            CancelApproval: ([id]) => {
                if (!this._destroyed)
                    this._bar.hideApproval(id);
            },
            Draw: ([json]) => {
                if (isLocked())
                    throw new Error('screen is locked');
                this._overlay.draw(JSON.parse(json));
            },
            ClearDrawings: () => this._overlay.clear(),
            FocusWindow: ([id]) => {
                const w = findWindow(Number(id));
                if (!w) throw new Error(`no window ${id}`);
                Main.activateWindow(w, global.get_current_time());
                this._facts?.dirty();
            },
            MoveToMonitor: ([id, conn]) => {
                const w = findWindow(Number(id));
                if (!w) throw new Error(`no window ${id}`);
                const idx = monitorIndexFor(conn);
                if (idx < 0)
                    throw new Error(`no monitor ${conn}`);
                w.move_to_monitor(idx);
                this._facts?.dirty();
            },
            MaximizeWindow: ([id, on]) => {
                const w = findWindow(Number(id));
                if (!w) throw new Error(`no window ${id}`);
                const flags = Meta.MaximizeFlags?.BOTH;
                if (on)
                    (w.maximize.length > 0 && flags !== undefined) ? w.maximize(flags) : w.maximize();
                else
                    (w.unmaximize.length > 0 && flags !== undefined) ? w.unmaximize(flags) : w.unmaximize();
                this._facts?.dirty();
            },
            TileWindow: ([id, side]) => {
                if (side !== 'left' && side !== 'right')
                    throw new Error(`invalid tile side '${side}' (expected 'left' or 'right')`);
                const w = findWindow(Number(id));
                if (!w) throw new Error(`no window ${id}`);
                if (_NON_CLOSABLE_TYPES.has(w.get_window_type?.()))
                    throw new Error(`window ${id} is a popup/transient window and cannot be tiled`);
                if (typeof w.allows_move === 'function' && !w.allows_move())
                    throw new Error(`window ${id} cannot be moved`);
                if (typeof w.allows_resize === 'function' && !w.allows_resize())
                    throw new Error(`window ${id} cannot be resized`);
                const flags = Meta.MaximizeFlags?.BOTH;
                if (typeof w.unmaximize === 'function')
                    (w.unmaximize.length > 0 && flags !== undefined) ? w.unmaximize(flags) : w.unmaximize();
                const wa = Main.layoutManager.getWorkAreaForMonitor(w.get_monitor());
                const half = Math.floor(wa.width / 2);
                if (side === 'left')
                    w.move_resize_frame(true, wa.x, wa.y, half, wa.height);
                else
                    w.move_resize_frame(true, wa.x + half, wa.y, wa.width - half, wa.height);
                Main.activateWindow(w, global.get_current_time());
                this._facts?.dirty();
                return true;
            },
            CloseWindow: ([id]) => {
                const w = findWindow(Number(id));
                if (!w) throw new Error(`no window ${id}`);
                if (typeof w.can_close === 'function' && !w.can_close())
                    throw new Error(`window ${id} cannot be closed`);
                if (_NON_CLOSABLE_TYPES.has(w.get_window_type?.()))
                    throw new Error(`window ${id} is a popup/transient window and cannot be closed`);
                const ts = global.display?.get_current_time_roundtrip
                    ? global.display.get_current_time_roundtrip()
                    : global.get_current_time();
                w.delete(ts);
                this._facts?.dirty();
            },
            ClaimDevices: ([fromUs, toUs]) =>
                this._input.claimOwnDevices(Number(fromUs) / 1000, Number(toUs) / 1000),
            Repaint: () => global.stage.queue_redraw(),
        };

        const jsObj = {};
        for (const m of IFACE_INFO.methods) {
            jsObj[`${m.name}Async`] = (args, inv) => this._handleCall(inv, m.name, args, handlers[m.name]);
        }
        this._impl = Gio.DBusExportedObject.wrapJSObject(IFACE_INFO, jsObj);
        this._impl.export(this._conn, OBJECT_PATH);
        this._ownId = Gio.bus_own_name_on_connection(this._conn, BUS_NAME, Gio.BusNameOwnerFlags.NONE, null, null);
        this._watchId = Gio.bus_watch_name_on_connection(
            this._conn,
            BODY_NAME,
            Gio.BusNameWatcherFlags.NONE,
            (_c, _n, owner) => this._setBody(owner),
            () => this._setBody(null),
        );
    }

    _setBody(owner) {
        if (this._destroyed)
            return;
        this._bodyOwner = owner;
        this._input.setActive(Boolean(owner));
        if (!owner) {
            this._sessionConnector = '';
            this._overlay.clear();
            this._bar.hideApproval();
            this._bar.reposition();
            this._bar.setModel({state: 'not-running', text: 'Body daemon disconnected'});
            this._indicator?.setState('not-running', false);
        } else {
            this._bar.setModel({state: 'idle', text: 'Connected'});
            this._indicator?.setState('idle');
        }
    }

    _handleCall(inv, method, args, fn) {
        const sender = inv.get_sender();
        const run = () => {
            try {
                const out = fn(args);
                const sig = IFACE_INFO.lookup_method(method).out_args.map(a => a.signature).join('');
                inv.return_value(sig ? new GLib.Variant(`(${sig})`, [out]) : null);
            } catch (e) {
                inv.return_dbus_error('org.yeet.Shell.Error.Failed', String(e.message ?? e));
            }
        };
        if (sender && sender === this._bodyOwner) {
            run();
            return;
        }
        this._conn.call(
            'org.freedesktop.DBus', '/org/freedesktop/DBus', 'org.freedesktop.DBus', 'GetNameOwner',
            new GLib.Variant('(s)', [BODY_NAME]), new GLib.VariantType('(s)'),
            Gio.DBusCallFlags.NONE, 1000, null,
            (c, res) => {
                let owner = null;
                try { [owner] = c.call_finish(res).deepUnpack(); } catch { owner = null; }
                if (owner && owner === sender) {
                    this._setBody(owner);
                    run();
                } else {
                    inv.return_dbus_error('org.freedesktop.DBus.Error.AccessDenied', `only ${BODY_NAME} may call ${IFACE}`);
                }
            },
        );
    }

    _emit(signal, sig = null, values = null) {
        if (!this._bodyOwner)
            return;
        const body = sig ? new GLib.Variant(sig, values) : null;
        this._conn.emit_signal(this._bodyOwner, OBJECT_PATH, IFACE, signal, body);
    }

    disable() {
        this._destroyed = true;
        if (this._watchId) Gio.bus_unwatch_name(this._watchId);
        if (this._ownId) Gio.bus_unown_name(this._ownId);
        this._impl?.unexport();
        this._facts?.destroy();
        this._input?.destroy();
        this._overlay?.destroy();
        this._bar?.destroy();
        this._indicator?.destroy();
        this._sessionConnector = '';
        this._settings = null;
    }
}

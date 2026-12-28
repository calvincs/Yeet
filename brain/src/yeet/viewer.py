"""Loopback-only live MJPEG viewer (`127.0.0.1`) for the isolated virtual desktop sandbox.

Features:
- Streams live frames from `yeet-body`'s `capture` RPC only while a viewer tab is open (0% overhead when closed).
- Live controls right in the browser header: Mic ON/Mute, Open-Mic vs Wake-Word toggle, TTS Quiet/Questions/All
  toggle, STOP (halts in its tracks), Continue, inline Approval Yes/No banner, and a crisp live status label.
"""

from __future__ import annotations

import asyncio
import base64
import html
import json
import time
from typing import Any

from yeet.config import DEFAULT_MODEL_PRESET, MODEL_PRESETS

_HTML = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>Yeet — Virtual Desktop</title>
<style>
  :root { color-scheme: dark; }
  body { margin: 0; background: #0f1115; color: #e6e8ec; font: 13px/1.4 system-ui, sans-serif; display: flex; flex-direction: column; height: 100vh; }
  header { display: flex; align-items: center; gap: 8px; padding: 8px 14px; background: #181b22; border-bottom: 1px solid #282d38; flex-wrap: wrap; }
  .pill { padding: 3px 9px; border-radius: 999px; background: #232834; font-size: 12px; }
  .pill.free { background: #163a28; color: #7ee787; }
  .pill.stopped { background: #4a1919; color: #ff7b72; }
  .pill.frozen { background: #453312; color: #f2cc60; }
  .pill.hybrid { background: #1e2d4d; color: #79c0ff; border: 1px solid #388bfd55; }
  .pill.heavy { background: #3b244d; color: #d2a8ff; border: 1px solid #a371f755; }
  .pill.disconnected { display: none; background: #4a1919; border: 1px solid #f8514988; color: #ffa198; font-weight: 600; }
  .pill.disconnected.show { display: inline-block; }
  #hint-bar { display: flex; align-items: center; gap: 10px; padding: 4px 14px; background: #151922; border-bottom: 1px solid #232834; font-size: 11px; color: #9ea7b3; }
  #last-contact { color: #7d8590; font-variant-numeric: tabular-nums; }
  #action-toast { display: none; align-items: center; gap: 10px; padding: 7px 14px; background: #441b1e; border-bottom: 1px solid #f85149; color: #ffd7d5; font-size: 12px; font-weight: 600; }
  #action-toast.show { display: flex; }
  .mdl-lbl { display: inline-flex; align-items: center; gap: 4px; font-size: 12px; color: #9ea7b3; }
  select { border: 1px solid #323949; border-radius: 6px; padding: 4px 7px; background: #232834; color: #e6e8ec; font-size: 12px; font-weight: 600; cursor: pointer; }
  select:disabled { opacity: 0.6; cursor: wait; }
  button { border: 1px solid #323949; border-radius: 6px; padding: 5px 11px; font-weight: 600; cursor: pointer; background: #232834; color: #e6e8ec; font-size: 12px; }
  button:hover { filter: brightness(1.12); }
  #btn-mic.on { background: #164e2e; border-color: #2ea043; color: #7ee787; }
  #btn-mic.off { background: #3b2025; border-color: #8b3340; color: #ffa198; }
  #btn-wake.open { background: #1d3557; border-color: #457b9d; color: #a8dadc; }
  #btn-stop { background: #d93838; border-color: #f85149; color: #fff; }
  #btn-cont { background: #2d6cdf; border-color: #58a6ff; color: #fff; }
  .spacer { flex: 1; }
  #status-bar { display: flex; align-items: center; gap: 12px; padding: 6px 14px; background: #13161c; border-bottom: 1px solid #232834; font-size: 12px; color: #c5ccd8; min-height: 20px; }
  #status-text { flex: 1; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  #wins { color: #8b949e; max-width: 40%; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  #bg-strip { display: none; align-items: center; gap: 8px; padding: 6px 14px; background: #141923; border-bottom: 1px solid #263042; flex-wrap: wrap; font-size: 12px; }
  #bg-strip.show { display: flex; }
  .bg-pill { display: inline-flex; align-items: center; gap: 6px; padding: 3px 9px; border-radius: 999px; background: #1d2433; border: 1px solid #303a4f; color: #dbe2ee; max-width: 100%; }
  .bg-pill.running { background: #1a2740; border-color: #388bfd66; color: #9ecbff; }
  .bg-pill.done { background: #153323; border-color: #2ea04366; color: #8ce99a; }
  .bg-pill.conflict { background: #3f2f12; border-color: #d2992266; color: #f2cc60; }
  .bg-pill.failed, .bg-pill.cancelled, .bg-pill.discarded { background: #3d1b1e; border-color: #f8514966; color: #ffa198; }
  .bg-ico { font-weight: 700; }
  .bg-goal { max-width: 300px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bg-files { color: #9ea7b3; font-family: ui-monospace, monospace; font-size: 11px; max-width: 180px; overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
  .bg-meta { color: #9ea7b3; font-size: 11px; }
  .bg-act { border: 1px solid #414d63; border-radius: 999px; padding: 1px 7px; font-size: 11px; font-weight: 600; background: #262e3f; color: #e6e8ec; cursor: pointer; }
  .bg-act.cancel { border-color: #f8514988; color: #ffa198; }
  .bg-act.undo { border-color: #58a6ff88; color: #a5d6ff; }
  .bg-act.apply { border-color: #2ea04388; color: #8ce99a; }
  .bg-act.discard { border-color: #f8514988; color: #ffa198; }
  #crash-banner { display: none; align-items: center; gap: 10px; padding: 10px 14px; background: #5a1212; border-bottom: 1px solid #f85149; color: #ffd7d5; font-size: 13px; font-weight: 600; }
  #approval-bar { display: none; align-items: center; gap: 10px; padding: 8px 14px; background: #3b2a10; border-bottom: 1px solid #8a6421; color: #ffe7a8; font-size: 13px; }
  #approval-bar.show { display: flex; }
  #btn-yes { background: #238636; border-color: #2ea043; color: #fff; }
  #btn-no { background: #6e2b2b; border-color: #a13d3d; color: #fff; }
  main { flex: 1; display: grid; place-items: center; overflow: hidden; padding: 8px; }
  img { max-width: 100%; max-height: 100%; border-radius: 6px; border: 1px solid #2a303c; box-shadow: 0 8px 32px rgba(0,0,0,.5); background: #000; }
</style>
</head>
<body>
<header>
  <strong>Yeet</strong>
  <span id="hands" class="pill">connecting...</span>
  <span id="browser" class="pill">browser: auto</span>
  <button id="btn-mic" class="off" onclick="toggleMic()">Mic: ...</button>
  <button id="btn-wake" onclick="toggleWake()">Open Mic</button>
  <button id="btn-tts" onclick="cycleTts()">Voice: Questions</button>
  <label class="mdl-lbl">Model <select id="sel-model" onchange="switchModel()">
__MODEL_OPTIONS__
  </select></label>
  <span id="model-pill" class="pill">local</span>
  <span id="conn-pill" class="pill disconnected">Disconnected — retrying...</span>
  <span class="spacer"></span>
  <button id="btn-stop" onclick="ctrl('stop')">STOP</button>
  <button id="btn-cont" onclick="ctrl('continue')">Continue</button>
</header>
<div id="hint-bar">
  <span>Type requests in the terminal that started Yeet — or speak if voice is enabled.</span>
  <span class="spacer"></span>
  <span id="last-contact"></span>
</div>
<div id="action-toast" role="status" aria-live="polite">
  <span id="toast-msg"></span>
  <span class="spacer"></span>
  <button class="bg-act" onclick="clearToast()">Dismiss</button>
</div>
<div id="status-bar">
  <span id="status-text">Ready</span>
  <span id="wins"></span>
</div>
<div id="bg-strip"></div>
<div id="crash-banner"></div>
<div id="approval-bar">
  <strong id="appr-q"></strong>
  <span class="spacer"></span>
  <button id="btn-yes" onclick="answerAppr(true)">Yes</button>
  <button id="btn-no" onclick="answerAppr(false)">No</button>
</div>
<main>
  <img id="screen" src="/stream.mjpeg" alt="Virtual desktop live stream">
</main>
<script>
let state = {};
let switchingModels = false;
let modelNotice = '';
let modelNoticeUntil = 0;
let lastPresetsSig = '';
let lastBgSig = '';
let toastTimer = null;
let pollTimer = null;
let pollInFlight = false;
let lastContactAt = 0;
let disconnected = false;
function showToast(msg) {
  const el = document.getElementById('action-toast');
  const txt = document.getElementById('toast-msg');
  if (!el || !txt) return;
  txt.textContent = String(msg || 'Action failed');
  el.className = 'show';
  if (toastTimer) clearTimeout(toastTimer);
  toastTimer = setTimeout(clearToast, 6000);
}
function clearToast() {
  const el = document.getElementById('action-toast');
  if (el) el.className = '';
  if (toastTimer) {
    clearTimeout(toastTimer);
    toastTimer = null;
  }
}
function formatAge(ms) {
  const sec = Math.max(0, Math.round(ms / 1000));
  if (sec < 60) return sec + 's ago';
  const m = Math.floor(sec / 60);
  const s = sec % 60;
  return m + 'm ' + s + 's ago';
}
function updateConnPill() {
  const pill = document.getElementById('conn-pill');
  const lc = document.getElementById('last-contact');
  const lastStr = lastContactAt
    ? ('Last contact: ' + new Date(lastContactAt).toLocaleTimeString() + ' (' + formatAge(Date.now() - lastContactAt) + ')')
    : 'Never connected';
  if (disconnected) {
    if (pill) {
      pill.textContent = 'Disconnected — retrying...';
      pill.className = 'pill disconnected show';
      pill.title = lastStr;
    }
    if (lc) lc.textContent = lastStr;
  } else {
    if (pill) {
      pill.textContent = '';
      pill.className = 'pill disconnected';
    }
    if (lc) lc.textContent = lastContactAt ? ('Last contact: ' + new Date(lastContactAt).toLocaleTimeString()) : '';
  }
}
function syncModelOptions(sel, presets) {
  if (!sel || !Array.isArray(presets) || !presets.length) return;
  const sig = presets.map(p => String(p.id || '') + ':' + String(p.label || '')).join('|');
  if (sig === lastPresetsSig) return;
  lastPresetsSig = sig;
  const curVal = sel.value;
  sel.textContent = '';
  for (const p of presets) {
    const opt = document.createElement('option');
    opt.value = String(p.id || '');
    opt.textContent = String(p.label || p.id || '');
    sel.appendChild(opt);
  }
  if (curVal && Array.from(sel.options).some(o => o.value === curVal)) {
    sel.value = curVal;
  }
}
function syncSelect(sel, val) {
  if (!sel || val === undefined || val === null || val === '') return;
  const v = String(val);
  let opt = Array.from(sel.options).find(o => o.value === v);
  if (!opt) {
    let custom = Array.from(sel.options).find(o => o.dataset && o.dataset.custom === '1');
    if (!custom) {
      custom = document.createElement('option');
      custom.dataset.custom = '1';
      sel.appendChild(custom);
    }
    custom.value = v;
    custom.textContent = v.length > 28 ? (v.slice(0, 26) + '…') : v;
  }
  if (!switchingModels && document.activeElement !== sel) {
    sel.value = v;
  }
}
async function switchModel() {
  const mSel = document.getElementById('sel-model');
  const prevM = state.model || state.primary_model || 'local';
  switchingModels = true;
  mSel.disabled = true;
  document.getElementById('status-text').textContent = 'Switching model...';
  try {
    const r = await fetch('/api/models', {
      method: 'POST',
      headers: {'Content-Type': 'application/json'},
      body: JSON.stringify({ model: mSel.value })
    });
    const res = await r.json();
    if (!res.ok) {
      mSel.value = prevM;
      modelNotice = res.error || 'Model switch failed';
      modelNoticeUntil = Date.now() + 6000;
      document.getElementById('status-text').textContent = modelNotice;
    } else {
      if (res.model || res.primary) mSel.value = res.model || res.primary;
      modelNotice = '';
      modelNoticeUntil = 0;
    }
  } catch (e) {
    mSel.value = prevM;
    modelNotice = 'Model switch error: ' + e;
    modelNoticeUntil = Date.now() + 6000;
    document.getElementById('status-text').textContent = modelNotice;
  } finally {
    mSel.disabled = false;
    switchingModels = false;
    pollNow();
  }
}
async function post(path, body) {
  try {
    const r = await fetch(path, {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: body ? JSON.stringify(body) : '{}'
    });
    let data = null;
    try {
      data = await r.json();
    } catch (_) {}
    if (!r.ok) {
      const msg = (data && (data.error || data.reason || data.message)) || ('Action failed (HTTP ' + r.status + ')');
      showToast(msg);
      return data;
    }
    if (data && data.ok === false) {
      const msg = data.error || data.reason || data.message || ('Action rejected: ' + path);
      showToast(msg);
      return data;
    }
    clearToast();
    return data;
  } catch (e) {
    showToast('Request failed (' + path + '): ' + (e && e.message ? e.message : e));
    return null;
  } finally {
    pollNow();
  }
}
function ctrl(cmd) { post('/api/' + cmd); }
function toggleMic() { post('/api/mic', { on: !state.listening }); }
function toggleWake() { post('/api/wake', { open_mic: !state.open_mic }); }
function cycleTts() {
  const order = ['questions', 'off', 'all'];
  const cur = state.speak_mode || 'questions';
  const next = order[(order.indexOf(cur) + 1) % order.length];
  post('/api/tts', { mode: next });
}
function answerAppr(yes) { post('/api/approve', { yes }); }
function cancelBg(taskId) { post('/api/bg/cancel', { task_id: taskId }); }
function undoBg(taskId) { post('/api/bg/undo', { task_id: taskId }); }
function applyBg(taskId) { post('/api/bg/apply', { task_id: taskId }); }
function discardBg(taskId) { post('/api/bg/discard', { task_id: taskId }); }
function baseName(p) {
  const s = String(p || '');
  const idx = Math.max(s.lastIndexOf('/'), s.lastIndexOf('\\\\'));
  return idx >= 0 ? s.slice(idx + 1) : s;
}
function bgTasksSig(list) {
  return list.map(t => {
    const st = String(t.status || 'running').toLowerCase();
    const isActive = (st === 'queued' || st === 'running' || st === 'applying');
    const rawFiles = Array.isArray(t.target_paths) ? t.target_paths : (Array.isArray(t.files) ? t.files : []);
    const elapsed = isActive ? Math.max(0, Math.round(Number(t.elapsed_s ?? t.elapsed ?? 0) || 0)) : '';
    return [
      String(t.task_id || t.id || ''),
      st,
      String(t.goal || t.summary || ''),
      rawFiles.join(','),
      String(elapsed),
      String(t.diff_summary || ''),
      String(t.error || ''),
    ].join('\x1f');
  }).join('\x1e');
}
function renderBgStrip(tasks) {
  const strip = document.getElementById('bg-strip');
  if (!strip) return;
  const list = Array.isArray(tasks) ? tasks : [];
  const sig = bgTasksSig(list);
  if (sig === lastBgSig) return;
  lastBgSig = sig;
  if (!list.length) {
    strip.className = '';
    strip.textContent = '';
    return;
  }
  strip.className = 'show';
  strip.textContent = '';
  for (const t of list) {
    const st = String(t.status || 'running').toLowerCase();
    const isActive = (st === 'queued' || st === 'running' || st === 'applying');
    const tid = String(t.task_id || t.id || '');
    const pill = document.createElement('span');
    pill.className = 'bg-pill ' + (isActive ? 'running' : (st === 'review' ? 'conflict' : st));

    const ico = document.createElement('span');
    ico.className = 'bg-ico';
    ico.textContent = isActive ? '⚙' : (st === 'done' ? '✓' : ((st === 'conflict' || st === 'review') ? '⚠' : '✕'));
    pill.appendChild(ico);

    const goal = document.createElement('span');
    goal.className = 'bg-goal';
    goal.textContent = String(t.goal || t.summary || ('Task #' + tid));
    goal.title = String(t.summary || t.goal || '');
    pill.appendChild(goal);

    const rawFiles = Array.isArray(t.target_paths) ? t.target_paths : (Array.isArray(t.files) ? t.files : []);
    if (rawFiles.length) {
      const fEl = document.createElement('span');
      fEl.className = 'bg-files';
      const names = rawFiles.map(baseName).filter(Boolean);
      fEl.textContent = names.slice(0, 3).join(', ') + (names.length > 3 ? (' +' + (names.length - 3)) : '');
      fEl.title = rawFiles.join(', ');
      pill.appendChild(fEl);
    }

    const meta = document.createElement('span');
    meta.className = 'bg-meta';
    if (isActive) {
      const elapsed = Number(t.elapsed_s ?? t.elapsed ?? 0);
      meta.textContent = (Number.isFinite(elapsed) ? Math.max(0, Math.round(elapsed)) : 0) + 's';
    } else if ((st === 'done' || st === 'conflict' || st === 'review') && t.diff_summary) {
      meta.textContent = String(t.diff_summary);
    } else if (t.error) {
      meta.textContent = String(t.error).slice(0, 60);
    } else {
      meta.textContent = st;
    }
    pill.appendChild(meta);

    if (isActive && tid) {
      const btn = document.createElement('button');
      btn.className = 'bg-act cancel';
      btn.textContent = 'Cancel';
      btn.onclick = () => cancelBg(tid);
      pill.appendChild(btn);
    } else if ((st === 'review' || st === 'conflict') && tid) {
      const applyBtn = document.createElement('button');
      applyBtn.className = 'bg-act apply';
      applyBtn.textContent = 'Apply';
      applyBtn.onclick = () => applyBg(tid);
      pill.appendChild(applyBtn);

      const discardBtn = document.createElement('button');
      discardBtn.className = 'bg-act discard';
      discardBtn.textContent = 'Discard';
      discardBtn.onclick = () => discardBg(tid);
      pill.appendChild(discardBtn);
    } else if (st === 'done' && tid) {
      const btn = document.createElement('button');
      btn.className = 'bg-act undo';
      btn.textContent = 'Undo';
      btn.onclick = () => undoBg(tid);
      pill.appendChild(btn);
    }

    strip.appendChild(pill);
  }
}
async function poll() {
  if (pollInFlight) return;
  pollInFlight = true;
  try {
    const r = await fetch('/api/status');
    if (!r.ok) throw new Error('HTTP ' + r.status);
    const s = await r.json();
    lastContactAt = Date.now();
    disconnected = false;
    updateConnPill();
    state = s;
    const h = document.getElementById('hands');
    h.textContent = 'hands: ' + (s.hands || '?');
    h.className = 'pill ' + (s.hands || '');
    document.getElementById('browser').textContent = 'browser: ' + (s.active_browser || 'auto');

    const mic = document.getElementById('btn-mic');
    mic.textContent = s.listening ? 'Mic: ON (Mute)' : 'Mic: MUTED (Enable)';
    mic.className = s.listening ? 'on' : 'off';

    const wk = document.getElementById('btn-wake');
    if (s.open_mic) {
      wk.textContent = 'Open Mic';
      wk.className = 'open';
      wk.title = 'Click to require wake word';
    } else if (s.listening && Number(s.wake_window_s || 0) > 0) {
      wk.textContent = 'Listening (' + Math.ceil(s.wake_window_s) + 's)';
      wk.className = 'open';
      wk.title = 'Click to switch to permanent Open Mic';
    } else {
      wk.textContent = 'Wake: "' + (s.wake_word || 'computer') + '"';
      wk.className = '';
      wk.title = 'Click to switch to permanent Open Mic';
    }

    const tts = document.getElementById('btn-tts');
    const labels = { off: 'Voice: Silent', questions: 'Voice: Questions Only', all: 'Voice: Speak All' };
    tts.textContent = labels[s.speak_mode] || ('Voice: ' + s.speak_mode);

    const mSel = document.getElementById('sel-model');
    syncModelOptions(mSel, s.model_presets);
    syncSelect(mSel, s.model || s.primary_model);
    const mp = document.getElementById('model-pill');
    mp.textContent = s.model_id || s.model || s.primary_model || 'local';
    mp.title = s.model_id || '';

    const stEl = document.getElementById('status-text');
    if (switchingModels) {
      stEl.textContent = 'Switching models...';
    } else if (modelNotice && Date.now() < modelNoticeUntil) {
      stEl.textContent = modelNotice;
    } else {
      modelNotice = '';
      stEl.textContent = s.status_text || 'Ready';
    }
    document.getElementById('wins').textContent = (s.windows || []).join(' | ');
    renderBgStrip(s.bg_tasks);

    const cb = document.getElementById('crash-banner');
    if (s.compositor_lost) {
      cb.textContent = 'Virtual desktop compositor crashed (' + s.compositor_lost + ') — restart sandbox-test.sh to start a fresh session.';
      cb.style.display = 'flex';
    } else {
      cb.style.display = 'none';
    }

    const ab = document.getElementById('approval-bar');
    if (s.approval) {
      document.getElementById('appr-q').textContent = s.approval.question + (s.approval.reason ? ' — ' + s.approval.reason : '');
      document.getElementById('btn-yes').textContent = s.approval.yes_label || 'Yes';
      document.getElementById('btn-no').textContent = s.approval.no_label || 'No';
      ab.className = 'show';
    } else {
      ab.className = '';
    }
  } catch (e) {
    disconnected = true;
    updateConnPill();
  } finally {
    pollInFlight = false;
  }
}
async function pollLoop() {
  if (pollTimer) {
    clearTimeout(pollTimer);
    pollTimer = null;
  }
  await poll();
  pollTimer = setTimeout(pollLoop, disconnected ? 1500 : 800);
}
function pollNow() {
  if (pollInFlight) return;
  pollLoop();
}
pollLoop();
</script>
</body>
</html>
"""


class DesktopViewer:
    """Tiny asyncio HTTP + MJPEG server bound strictly to 127.0.0.1."""

    def __init__(self, daemon: Any, *, port: int = 8765, fps: float = 10.0) -> None:
        self.daemon = daemon
        self.port = port
        self.fps = max(1.0, min(20.0, fps))
        self._server: asyncio.AbstractServer | None = None
        self._closing = asyncio.Event()
        self._clients: set[tuple[asyncio.Task[Any], asyncio.StreamWriter]] = set()
        self._mjpeg_subs: set[asyncio.Queue[bytes]] = set()
        self._producer_task: asyncio.Task[None] | None = None
        self._latest_frame: bytes | None = None
        self._latest_frame_at: float = 0.0
        self._last_frame_id: int | None = None
        self._hands_paused: bool = False
        self.bound_port: int = port

    async def start(self) -> int:
        self._closing.clear()
        self._server = await asyncio.start_server(self._handle, host="127.0.0.1", port=self.port)
        sockets = self._server.sockets or []
        if sockets:
            self.bound_port = int(sockets[0].getsockname()[1])
        return self.bound_port

    async def stop(self) -> None:
        self._closing.set()
        if self._producer_task is not None:
            self._producer_task.cancel()
            await asyncio.gather(self._producer_task, return_exceptions=True)
            self._producer_task = None
        self._mjpeg_subs.clear()
        for task, writer in list(self._clients):
            try:
                writer.close()
            except Exception:
                pass
            task.cancel()
        if self._clients:
            await asyncio.gather(*(t for t, _ in list(self._clients)), return_exceptions=True)
            self._clients.clear()
        if self._server:
            self._server.close()
            try:
                await asyncio.wait_for(self._server.wait_closed(), timeout=1.0)
            except Exception:
                pass
            self._server = None

    def _subscribe_mjpeg(self) -> asyncio.Queue[bytes]:
        q: asyncio.Queue[bytes] = asyncio.Queue(maxsize=1)
        self._mjpeg_subs.add(q)
        if self._latest_frame is not None and (time.monotonic() - self._latest_frame_at) <= max(0.5, 2.0 / self.fps):
            try:
                q.put_nowait(self._latest_frame)
            except asyncio.QueueFull:
                pass
        if self._producer_task is None or self._producer_task.done():
            self._producer_task = asyncio.create_task(self._stream_producer())
        return q

    def _unsubscribe_mjpeg(self, q: asyncio.Queue[bytes]) -> None:
        self._mjpeg_subs.discard(q)
        if not self._mjpeg_subs and self._producer_task is not None:
            task = self._producer_task
            self._producer_task = None
            if not task.done():
                task.cancel()

    async def _stream_producer(self) -> None:
        """Single shared capture loop fanning out latest JPEG frames to all active MJPEG subscribers."""
        interval = 1.0 / self.fps
        last_b64: str | None = None
        last_age_ms: int = 0
        last_repaint_at: float = 0.0
        try:
            while not self._closing.is_set() and self._mjpeg_subs:
                t0 = time.monotonic()
                is_paused = bool(
                    self._hands_paused
                    or getattr(self.daemon, "paused", False)
                    or getattr(self.daemon, "_paused", False)
                )
                need_repaint = (
                    self._last_frame_id is None
                    or (not is_paused and last_age_ms >= 1000 and (t0 - last_repaint_at) >= 1.0)
                )
                if need_repaint:
                    last_repaint_at = t0
                    try:
                        await self.daemon.body.call("repaint", timeout=1.5)
                    except Exception:
                        pass
                if self._closing.is_set() or not self._mjpeg_subs:
                    break
                try:
                    cap = await self.daemon.body.call("capture", {"max_width": 1280, "quality": 76}, timeout=2.0)
                    b64 = str(cap["jpeg_b64"])
                    fid_raw = cap.get("frame_id")
                    fid = int(fid_raw) if isinstance(fid_raw, int) else 0
                    age_raw = cap.get("age_ms")
                    last_age_ms = int(age_raw) if isinstance(age_raw, (int, float)) else 0
                    if fid > 0 and fid == self._last_frame_id and b64 == last_b64 and self._latest_frame is not None:
                        jpg = self._latest_frame
                    else:
                        jpg = base64.b64decode(b64)
                        last_b64 = b64
                    self._last_frame_id = fid if fid > 0 else self._last_frame_id
                    self._latest_frame = jpg
                    self._latest_frame_at = time.monotonic()
                except asyncio.CancelledError:
                    raise
                except Exception:
                    self._last_frame_id = None
                    if self._closing.is_set() or not self._mjpeg_subs:
                        break
                    await asyncio.sleep(0.25)
                    continue

                for sub in list(self._mjpeg_subs):
                    if sub.full():
                        try:
                            sub.get_nowait()
                        except asyncio.QueueEmpty:
                            pass
                    try:
                        sub.put_nowait(jpg)
                    except asyncio.QueueFull:
                        pass

                remaining = max(0.005, interval - (time.monotonic() - t0))
                try:
                    await asyncio.wait_for(self._closing.wait(), timeout=remaining)
                    break
                except asyncio.TimeoutError:
                    pass
        except asyncio.CancelledError:
            pass
        finally:
            if self._producer_task is asyncio.current_task():
                self._producer_task = None

    async def _send_response(
        self,
        writer: asyncio.StreamWriter,
        status: str,
        content_type: str,
        body: bytes,
    ) -> None:
        hdr = (
            f"HTTP/1.1 {status}\r\n"
            f"Content-Type: {content_type}\r\n"
            f"Content-Length: {len(body)}\r\n"
            "Cache-Control: no-store\r\n"
            "Connection: close\r\n\r\n"
        ).encode("ascii")
        writer.write(hdr + body)
        await writer.drain()

    def _render_html(self) -> bytes:
        presets = MODEL_PRESETS
        cfg = getattr(self.daemon, "cfg", None)
        model_cfg = getattr(cfg, "model", None) if cfg is not None else None
        if model_cfg is not None and hasattr(model_cfg, "all_presets"):
            presets = model_cfg.all_presets()
        opts = "\n".join(
            f'    <option value="{html.escape(str(pid), quote=True)}">'
            f'{html.escape(str(pdata.get("label") or pid))}</option>'
            for pid, pdata in presets.items()
        )
        active = str(getattr(model_cfg, "primary", DEFAULT_MODEL_PRESET) or DEFAULT_MODEL_PRESET)
        rendered = _HTML.replace("__MODEL_OPTIONS__", opts).replace(
            '<span id="model-pill" class="pill">local</span>',
            f'<span id="model-pill" class="pill">{html.escape(active)}</span>',
            1,
        )
        return rendered.encode("utf-8")

    async def _handle(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        cur = asyncio.current_task()
        entry = (cur, writer) if cur is not None else None
        if entry is not None:
            self._clients.add(entry)
        try:
            req_line = await asyncio.wait_for(reader.readline(), timeout=3.0)
            if not req_line:
                return
            parts = req_line.decode("latin-1", errors="replace").split()
            method = parts[0] if len(parts) > 0 else "GET"
            path = (parts[1] if len(parts) > 1 else "/").split("?", 1)[0]
            content_len = 0
            while True:
                h = await asyncio.wait_for(reader.readline(), timeout=2.0)
                if not h or h in (b"\r\n", b"\n"):
                    break
                hs = h.decode("latin-1", errors="replace")
                if hs.lower().startswith("content-length:"):
                    try:
                        content_len = min(16384, int(hs.split(":", 1)[1].strip()))
                    except ValueError:
                        content_len = 0
            req_json: dict[str, Any] = {}
            if content_len > 0:
                raw_body = await asyncio.wait_for(reader.readexactly(content_len), timeout=2.0)
                try:
                    parsed_json = json.loads(raw_body.decode("utf-8", errors="replace"))
                    req_json = parsed_json if isinstance(parsed_json, dict) else {}
                except Exception:
                    req_json = {}

            if method == "GET" and path == "/":
                await self._send_response(writer, "200 OK", "text/html; charset=utf-8", self._render_html())
                return

            if method == "GET" and path == "/api/status":
                hs = await self.daemon.body.call("hands_state")
                if isinstance(hs, dict):
                    self._hands_paused = hs.get("state") in ("stopped", "frozen")
                facts = await self.daemon.body.call("get_facts")
                if isinstance(facts, dict):
                    self.daemon._last_facts = facts
                wins = [
                    f"{'*' if w.get('focused') else ''}{w.get('app_id')}: {str(w.get('title', ''))[:40]}"
                    for w in (facts.get("windows") or [])
                    if w.get("app_id") != "mock.app"
                ]
                eis_lost = str(hs.get("eis_lost") or hs.get("capture_lost") or "") if isinstance(hs, dict) else ""
                payload = json.dumps(
                    self.daemon.status_dict(hands=hs.get("state"), windows=wins, compositor_lost=eis_lost)
                ).encode("utf-8")
                await self._send_response(writer, "200 OK", "application/json", payload)
                return

            if method == "POST" and path == "/api/stop":
                self._hands_paused = True
                await self.daemon.stop_all("Stopped from viewer.")
                await self._send_response(writer, "200 OK", "application/json", b'{"ok":true}')
                return

            if method == "POST" and path == "/api/continue":
                res = await self.daemon.user_continue(source="viewer")
                if isinstance(res, dict) and res.get("ok", True):
                    self._hands_paused = False
                await self._send_response(writer, "200 OK", "application/json", json.dumps(res).encode("utf-8"))
                return

            if method == "POST" and path == "/api/mic":
                want = bool(req_json.get("on", not self.daemon._listening))
                ok = await self.daemon.set_listening(want)
                await self._send_response(
                    writer, "200 OK", "application/json", json.dumps({"ok": ok, "listening": self.daemon._listening}).encode()
                )
                return

            if method == "POST" and path == "/api/wake":
                want_open = bool(req_json.get("open_mic", not self.daemon.cfg.voice.open_mic))
                self.daemon.set_open_mic(want_open)
                await self._send_response(
                    writer, "200 OK", "application/json", json.dumps({"ok": True, "open_mic": want_open}).encode()
                )
                return

            if method == "POST" and path == "/api/tts":
                mode = str(req_json.get("mode") or "questions")
                self.daemon.set_speak_mode(mode)
                await self._send_response(
                    writer, "200 OK", "application/json", json.dumps({"ok": True, "speak_mode": self.daemon.cfg.voice.speak_mode}).encode()
                )
                return

            if method == "POST" and path in ("/api/models", "/api/model"):
                res = await self.daemon.set_model(
                    model=req_json.get("model") or req_json.get("primary"),
                    think=req_json.get("think"),
                )
                await self._send_response(
                    writer, "200 OK", "application/json", json.dumps(res).encode("utf-8")
                )
                return

            if method == "POST" and path == "/api/approve":
                yes = bool(req_json.get("yes"))
                guidance = str(req_json.get("guidance") or "").strip()
                hit = self.daemon.resolve_approval_by_words(yes, guidance=guidance)
                await self._send_response(writer, "200 OK", "application/json", json.dumps({"ok": hit}).encode())
                return

            if method == "POST" and path == "/api/bg/cancel":
                tid = str(req_json.get("task_id") or "").strip()
                ok = bool(self.daemon.cancel_bg_task(tid)) if tid else False
                res_obj: dict[str, Any] = {"ok": ok, "task_id": tid}
                if not ok:
                    res_obj["error"] = f"Task #{tid or '?'} could not be cancelled."
                await self._send_response(
                    writer,
                    "200 OK",
                    "application/json",
                    json.dumps(res_obj).encode("utf-8"),
                )
                return

            if method == "POST" and path == "/api/bg/undo":
                tid = str(req_json.get("task_id") or "").strip()
                undone = self.daemon.undo_bg_task(tid) if tid else []
                res_obj = {"ok": bool(undone), "task_id": tid, "undone": undone}
                if not undone:
                    res_obj["error"] = f"Nothing to undo for task #{tid or '?'}."
                await self._send_response(
                    writer,
                    "200 OK",
                    "application/json",
                    json.dumps(res_obj).encode("utf-8"),
                )
                return

            if method == "POST" and path == "/api/bg/apply":
                tid = str(req_json.get("task_id") or "").strip()
                raw: Any = None
                if tid:
                    if hasattr(self.daemon, "apply_bg_task"):
                        raw = self.daemon.apply_bg_task(tid)
                    elif getattr(self.daemon, "bg_tasks", None) is not None and hasattr(self.daemon.bg_tasks, "apply_staged"):
                        raw = self.daemon.bg_tasks.apply_staged(tid)
                if isinstance(raw, dict):
                    res_obj = {"task_id": tid, **raw}
                    res_obj["ok"] = bool(res_obj.get("ok"))
                else:
                    applied = list(raw) if isinstance(raw, (list, tuple)) else ([tid] if raw else [])
                    res_obj = {"ok": bool(applied), "task_id": tid, "applied": applied}
                if not res_obj.get("ok") and not res_obj.get("error"):
                    res_obj["error"] = f"No staged changes could be applied for task #{tid or '?'}."
                await self._send_response(
                    writer,
                    "200 OK",
                    "application/json",
                    json.dumps(res_obj).encode("utf-8"),
                )
                return

            if method == "POST" and path == "/api/bg/discard":
                tid = str(req_json.get("task_id") or "").strip()
                raw = None
                if tid:
                    if hasattr(self.daemon, "discard_bg_task"):
                        raw = self.daemon.discard_bg_task(tid)
                    elif getattr(self.daemon, "bg_tasks", None) is not None and hasattr(self.daemon.bg_tasks, "discard_staged"):
                        raw = self.daemon.bg_tasks.discard_staged(tid)
                if isinstance(raw, dict):
                    res_obj = {"task_id": tid, **raw}
                    res_obj["ok"] = bool(res_obj.get("ok"))
                else:
                    discarded = list(raw) if isinstance(raw, (list, tuple)) else ([tid] if raw else [])
                    res_obj = {"ok": bool(discarded), "task_id": tid, "discarded": discarded}
                if not res_obj.get("ok") and not res_obj.get("error"):
                    res_obj["error"] = f"No staged changes to discard for task #{tid or '?'}."
                await self._send_response(
                    writer,
                    "200 OK",
                    "application/json",
                    json.dumps(res_obj).encode("utf-8"),
                )
                return

            if method == "GET" and path == "/frame.jpg":
                cap = await self.daemon.body.call("capture", {"max_width": 1280, "quality": 78})
                jpg = base64.b64decode(cap["jpeg_b64"])
                await self._send_response(writer, "200 OK", "image/jpeg", jpg)
                return

            if method == "GET" and path == "/stream.mjpeg":
                boundary = "yeetframe"
                hdr = (
                    "HTTP/1.1 200 OK\r\n"
                    f"Content-Type: multipart/x-mixed-replace; boundary={boundary}\r\n"
                    "Cache-Control: no-store\r\n"
                    "Connection: close\r\n\r\n"
                ).encode("ascii")
                writer.write(hdr)
                await writer.drain()
                sub = self._subscribe_mjpeg()
                eof_task = asyncio.create_task(reader.read(1))
                try:
                    while not self._closing.is_set() and not writer.is_closing() and not eof_task.done():
                        get_task = asyncio.create_task(sub.get())
                        done, _ = await asyncio.wait(
                            {get_task, eof_task},
                            timeout=1.0,
                            return_when=asyncio.FIRST_COMPLETED,
                        )
                        if not done:
                            get_task.cancel()
                            await asyncio.gather(get_task, return_exceptions=True)
                            continue
                        if eof_task in done:
                            if not get_task.done():
                                get_task.cancel()
                                await asyncio.gather(get_task, return_exceptions=True)
                            break
                        jpg = get_task.result()
                        part = (
                            f"--{boundary}\r\n"
                            "Content-Type: image/jpeg\r\n"
                            f"Content-Length: {len(jpg)}\r\n\r\n"
                        ).encode("ascii") + jpg + b"\r\n"
                        if self._closing.is_set() or writer.is_closing() or eof_task.done():
                            break
                        writer.write(part)
                        await asyncio.wait_for(writer.drain(), timeout=2.0)
                finally:
                    if not eof_task.done():
                        eof_task.cancel()
                        await asyncio.gather(eof_task, return_exceptions=True)
                    self._unsubscribe_mjpeg(sub)
                return

            await self._send_response(writer, "404 Not Found", "text/plain", b"not found")
        except (asyncio.CancelledError, BrokenPipeError, ConnectionResetError, OSError, asyncio.TimeoutError):
            pass
        finally:
            if entry is not None:
                self._clients.discard(entry)
            if not writer.is_closing():
                writer.close()
            try:
                await asyncio.wait_for(writer.wait_closed(), timeout=0.5)
            except Exception:
                pass

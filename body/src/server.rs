//! Local Unix-socket JSON-RPC server (`$XDG_RUNTIME_DIR/yeet/body.sock`, mode 0600).
//!
//! Every mutating RPC passes through the Rust Kernel Firewall before reaching `Reflex`.
//! If a client that issued motor RPCs disconnects, `yeet-body` immediately halts and releases all held keys/buttons.

use crate::firewall::{Firewall, Point, Risk, ShellFacts};
use crate::hands::Hands;
use crate::reflex::{MotorEnd, MotorOp, Reflex};
use crate::screen::Frame;
use anyhow::Result;
use base64::Engine;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::os::unix::fs::PermissionsExt;
use std::path::Path;
use std::sync::Arc;
use tokio::io::{AsyncBufReadExt, AsyncWriteExt, BufReader};
use tokio::net::{UnixListener, UnixStream};
use tokio::sync::broadcast;

pub enum ScreenBackend {
    Mock(Arc<RwLock<Frame>>),
    #[cfg(feature = "portal")]
    Portal(Arc<crate::portal::ScreenCapture>),
}

impl ScreenBackend {
    pub fn is_mock(&self) -> bool {
        matches!(self, Self::Mock(_))
    }

    pub fn capture_lost(&self) -> Option<String> {
        match self {
            Self::Mock(_) => None,
            #[cfg(feature = "portal")]
            Self::Portal(c) => c.lost_reason(),
        }
    }

    pub fn eis_lost(&self) -> Option<String> {
        match self {
            Self::Mock(_) => None,
            #[cfg(feature = "portal")]
            Self::Portal(c) => c.eis_lost_reason(),
        }
    }

    pub fn latest(&self) -> Option<Frame> {
        match self {
            Self::Mock(f) => Some(f.read().clone()),
            #[cfg(feature = "portal")]
            Self::Portal(c) => c.latest(),
        }
    }

    pub async fn fresh(&self, after_id: u64, timeout: std::time::Duration) -> Option<Frame> {
        match self {
            Self::Mock(f) => {
                #[cfg(not(feature = "portal"))]
                let _ = (after_id, timeout);
                Some(f.read().clone())
            }
            #[cfg(feature = "portal")]
            Self::Portal(c) => c.next_after(after_id, timeout).await.or_else(|| c.latest()),
        }
    }
}

/// Regions ignored during visual change detection: GNOME top panel (clock/Yeet status)
/// and the Yeet floating HUD bar (padded for drop shadow) so HUD text updates never
/// masquerade as application/webpage movement.
fn hud_exclude_rects(frame: &Frame, facts: &ShellFacts) -> Vec<(u32, u32, u32, u32)> {
    let mut rects = Vec::with_capacity(2);
    // GNOME top bar strip (~32-36px)
    let top_h = 38u32.min(frame.height);
    if top_h > 0 {
        rects.push((0, 0, frame.width, top_h));
    }
    if let Some(bar) = facts.bar_rect {
        let pad = 16.0;
        let x0 = (bar.x - pad).max(0.0) as u32;
        let y0 = (bar.y - pad).max(0.0) as u32;
        let x1 = ((bar.x + bar.w + pad).ceil() as u32).min(frame.width);
        let y1 = ((bar.y + bar.h + pad).ceil() as u32).min(frame.height);
        if x1 > x0 && y1 > y0 {
            rects.push((x0, y0, x1 - x0, y1 - y0));
        }
    }
    rects
}

const JPEG_CACHE_CAP: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
struct JpegCacheKey {
    frame_id: u64,
    crop: Option<(u32, u32, u32, u32)>,
    max_width: u32,
    quality: u8,
}

struct JpegCacheEntry {
    key: JpegCacheKey,
    b64_jpeg: Arc<String>,
    out_w: u32,
    out_h: u32,
}

#[derive(Default)]
pub struct JpegCache {
    entries: parking_lot::Mutex<Vec<JpegCacheEntry>>,
}

impl JpegCache {
    fn get(&self, key: JpegCacheKey) -> Option<(Arc<String>, u32, u32)> {
        let mut guard = self.entries.lock();
        if let Some(pos) = guard.iter().position(|e| e.key == key) {
            let entry = guard.remove(pos);
            let out = (entry.b64_jpeg.clone(), entry.out_w, entry.out_h);
            guard.push(entry);
            Some(out)
        } else {
            None
        }
    }

    fn put(&self, key: JpegCacheKey, b64_jpeg: Arc<String>, out_w: u32, out_h: u32) {
        let mut guard = self.entries.lock();
        if let Some(pos) = guard.iter().position(|e| e.key == key) {
            guard.remove(pos);
        }
        while guard.len() >= JPEG_CACHE_CAP {
            guard.remove(0);
        }
        guard.push(JpegCacheEntry { key, b64_jpeg, out_w, out_h });
    }
}

pub struct BodyState {
    pub hands: Hands,
    pub firewall: Arc<Firewall>,
    pub reflex: Arc<Reflex>,
    pub screen: ScreenBackend,
    pub facts: Arc<RwLock<ShellFacts>>,
    #[cfg(feature = "portal")]
    pub shell: Option<Arc<crate::shell::ShellLink>>,
    pub events: broadcast::Sender<Value>,
    pub jpeg_cache: JpegCache,
}

#[derive(Deserialize)]
struct RpcReq {
    id: u64,
    method: String,
    #[serde(default)]
    params: Value,
}

#[derive(Serialize)]
struct RpcResp {
    id: u64,
    #[serde(skip_serializing_if = "Option::is_none")]
    result: Option<Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    error: Option<String>,
}

pub async fn serve(sock_path: &Path, state: Arc<BodyState>) -> Result<()> {
    if let Some(parent) = sock_path.parent() {
        std::fs::create_dir_all(parent)?;
        std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o700))?;
    }
    let _ = std::fs::remove_file(sock_path);
    let listener = UnixListener::bind(sock_path)?;
    std::fs::set_permissions(sock_path, std::fs::Permissions::from_mode(0o600))?;
    tracing::info!("yeet-body listening on {}", sock_path.display());

    loop {
        let (stream, _) = listener.accept().await?;
        let st = state.clone();
        tokio::spawn(async move {
            let mut used_motor = false;
            if let Err(e) = handle_client(stream, st.clone(), &mut used_motor).await {
                tracing::warn!("client ended: {e}");
            }
            // Safety invariant: if this client issued motor RPCs, disconnect halts in-flight
            // motor ops and releases all held input immediately. Read-only clients (e.g.
            // `yeet doctor`) must not stop a running job on disconnect.
            if used_motor {
                st.hands.stop();
                st.reflex.release_all();
            }
        });
    }
}

async fn handle_client(stream: UnixStream, state: Arc<BodyState>, used_motor: &mut bool) -> Result<()> {
    let (r, w) = stream.into_split();
    let writer = Arc::new(tokio::sync::Mutex::new(w));
    let mut reader = BufReader::new(r).lines();
    let mut ev_rx = state.events.subscribe();

    loop {
        tokio::select! {
            line = reader.next_line() => {
                let Some(line) = line? else { break };
                if line.trim().is_empty() { continue; }
                let st = state.clone();
                let wr = writer.clone();
                let parsed = serde_json::from_str::<RpcReq>(&line);
                if let Ok(ref req) = parsed
                    && matches!(req.method.as_str(), "act" | "glide" | "stop_glide")
                {
                    *used_motor = true;
                }
                // Spawn per-request so control calls (`stop`, `freeze`, `stop_glide`)
                // execute immediately without blocking behind a long-running `act` / `glide`.
                tokio::spawn(async move {
                    let resp = match parsed {
                        Ok(req) => dispatch(req, &st).await,
                        Err(e) => RpcResp { id: 0, result: None, error: Some(format!("bad json: {e}")) },
                    };
                    if let Ok(mut out) = serde_json::to_string(&resp) {
                        out.push('\n');
                        let mut guard = wr.lock().await;
                        let _ = guard.write_all(out.as_bytes()).await;
                    }
                });
            }
            ev = ev_rx.recv() => {
                if let Ok(v) = ev {
                    let mut out = serde_json::to_string(&v)?;
                    out.push('\n');
                    let mut guard = writer.lock().await;
                    guard.write_all(out.as_bytes()).await?;
                }
            }
        }
    }
    Ok(())
}

async fn dispatch(req: RpcReq, st: &Arc<BodyState>) -> RpcResp {
    let id = req.id;
    let res = dispatch_inner(&req.method, req.params, st).await;
    match res {
        Ok(v) => RpcResp { id, result: Some(v), error: None },
        Err(e) => RpcResp { id, result: None, error: Some(e) },
    }
}

async fn dispatch_inner(method: &str, params: Value, st: &Arc<BodyState>) -> std::result::Result<Value, String> {
    match method {
        "ping" => {
            #[cfg(feature = "portal")]
            let shell_connected = st.shell.as_ref().map(|s| s.is_connected()).unwrap_or(false);
            #[cfg(not(feature = "portal"))]
            let shell_connected = false;
            Ok(json!({
                "ok": true,
                "hands": st.hands.state(),
                "epoch": st.hands.epoch(),
                "connector": st.firewall.connector,
                "monitor": st.firewall.monitor,
                "pointer": *st.reflex.pointer.lock(),
                "shell_connected": shell_connected,
                "eis_lost": st.screen.eis_lost(),
                "capture_lost": st.screen.capture_lost(),
            }))
        }
        "hands_state" => Ok(json!({
            "state": st.hands.state(),
            "epoch": st.hands.epoch(),
            "eis_lost": st.screen.eis_lost(),
            "capture_lost": st.screen.capture_lost(),
        })),
        "freeze" => {
            st.hands.freeze();
            st.reflex.release_all();
            Ok(json!({"state": st.hands.state(), "epoch": st.hands.epoch()}))
        }
        "unfreeze" => {
            let ok = st.hands.unfreeze();
            Ok(json!({"ok": ok, "state": st.hands.state(), "epoch": st.hands.epoch()}))
        }
        "stop" => {
            st.hands.stop();
            st.reflex.release_all();
            st.firewall.clear_state();
            Ok(json!({"state": st.hands.state(), "epoch": st.hands.epoch()}))
        }
        "user_continue" => {
            st.hands.user_continue();
            Ok(json!({"state": st.hands.state(), "epoch": st.hands.epoch()}))
        }
        "get_facts" => {
            let f = st.facts.read().clone();
            serde_json::to_value(f).map_err(|e| e.to_string())
        }
        "set_mock_facts" => {
            // Only effective in mock mode when no Shell extension is connected.
            let parsed: ShellFacts = serde_json::from_value(params).map_err(|e| e.to_string())?;
            *st.facts.write() = parsed;
            Ok(json!({"ok": true}))
        }
        "stop_glide" => {
            st.reflex.stop_glide();
            Ok(json!({"ok": true}))
        }
        "wait_frame" => {
            let is_mock = st.screen.is_mock();
            let snapshot_now = params.get("snapshot_now").and_then(|v| v.as_bool()).unwrap_or(false);
            let after_id = params.get("after_frame_id").and_then(|v| v.as_u64()).unwrap_or(0);
            let timeout_ms = params.get("timeout_ms").and_then(|v| v.as_u64()).unwrap_or(450).min(5000);
            let min_wait_ms = params.get("min_wait_ms").and_then(|v| v.as_u64()).unwrap_or(0).min(2000);
            let quiesce_ms = params.get("quiesce_ms").and_then(|v| v.as_u64()).unwrap_or(0).min(600);
            let wait_for_change = params.get("wait_for_change").and_then(|v| v.as_bool()).unwrap_or(false);

            if snapshot_now && timeout_ms == 0 && min_wait_ms == 0 {
                return match st.screen.latest() {
                    Some(f) => {
                        let facts = st.facts.read().clone();
                        let ex = hud_exclude_rects(&f, &facts);
                        let new_hash = f.content_hash_excluding(&ex);
                        Ok(json!({
                            "changed": false,
                            "frame_id": f.id,
                            "screen_hash": new_hash.to_string(),
                            "mock": is_mock,
                        }))
                    }
                    None => Ok(json!({"changed": false, "frame_id": after_id, "mock": is_mock})),
                };
            }

            let prev_hash = params
                .get("prev_hash")
                .and_then(|v| v.as_str())
                .and_then(|s| s.parse::<u64>().ok());

            let baseline_hash = prev_hash.or_else(|| {
                if after_id == 0 && !snapshot_now {
                    return None;
                }
                let facts = st.facts.read().clone();
                st.screen.latest().map(|f| {
                    let ex = hud_exclude_rects(&f, &facts);
                    f.content_hash_excluding(&ex)
                })
            });

            let start = std::time::Instant::now();

            // Optional async-UI settle window (e.g. web cart buttons / URL navigation) skipped in mock mode.
            if min_wait_ms > 0 && !is_mock {
                tokio::time::sleep(std::time::Duration::from_millis(min_wait_ms)).await;
            }
            // If compositor ALREADY delivered a newer frame during the settle window, use it immediately
            // instead of burning timeout waiting for an idle screen.
            let already_fresh = st.screen.latest().filter(|f| f.id > after_id);
            let mut frame = if let Some(f) = already_fresh {
                Some(f)
            } else {
                #[cfg(feature = "portal")]
                if let Some(sh) = &st.shell {
                    let _ = sh.repaint().await;
                }
                let rem_budget = timeout_ms.saturating_sub(start.elapsed().as_millis() as u64);
                let rem_ms = if wait_for_change && !is_mock {
                    rem_budget.max(80)
                } else {
                    rem_budget.clamp(80, 350)
                };
                st.screen.fresh(after_id, std::time::Duration::from_millis(rem_ms)).await
            };

            // If caller wants wait_for_change and the first frame had identical pixels, poll until pixels change or budget expires.
            if wait_for_change
                && !is_mock
                && let Some(bh) = baseline_hash
            {
                loop {
                    let elapsed = start.elapsed().as_millis() as u64;
                    if elapsed >= timeout_ms {
                        break;
                    }
                    if let Some(ref f) = frame {
                        let facts = st.facts.read().clone();
                        let ex = hud_exclude_rects(f, &facts);
                        if f.content_hash_excluding(&ex) != bh {
                            break;
                        }
                    }
                    let step = (timeout_ms - elapsed).min(120);
                    tokio::time::sleep(std::time::Duration::from_millis(step)).await;
                    if let Some(latest) = st.screen.latest() {
                        frame = Some(latest);
                    }
                }
            }

            // Optional pixel quiescence: wait until two HUD-excluded hashes `quiesce_ms` apart match (page done painting).
            if quiesce_ms > 0
                && !is_mock
                && let Some(mut cur_f) = frame.take()
            {
                let facts = st.facts.read().clone();
                let mut cur_hash = cur_f.content_hash_excluding(&hud_exclude_rects(&cur_f, &facts));
                loop {
                    let elapsed = start.elapsed().as_millis() as u64;
                    if elapsed >= timeout_ms {
                        break;
                    }
                    let nap = quiesce_ms.min(timeout_ms - elapsed);
                    if nap < 40 {
                        break;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(nap)).await;
                    if let Some(next_f) = st.screen.latest() {
                        let facts2 = st.facts.read().clone();
                        let next_hash = next_f.content_hash_excluding(&hud_exclude_rects(&next_f, &facts2));
                        cur_f = next_f;
                        if next_hash == cur_hash {
                            break;
                        }
                        cur_hash = next_hash;
                    } else {
                        break;
                    }
                }
                frame = Some(cur_f);
            }

            match frame {
                Some(f) => {
                    let facts = st.facts.read().clone();
                    let ex = hud_exclude_rects(&f, &facts);
                    let new_hash = f.content_hash_excluding(&ex);
                    let pixels_changed = match baseline_hash {
                        Some(bh) => new_hash != bh,
                        None => f.id > after_id,
                    };
                    Ok(json!({
                        "changed": pixels_changed,
                        "frame_id": f.id,
                        "screen_hash": new_hash.to_string(),
                        "mock": is_mock,
                    }))
                }
                None => Ok(json!({"changed": false, "frame_id": after_id, "mock": is_mock})),
            }
        }
        "capture" => {
            if let Some(reason) = st.screen.eis_lost() {
                return Err(format!("compositor lost: {reason}"));
            }
            let max_width = params.get("max_width").and_then(|v| v.as_u64()).unwrap_or(1280) as u32;
            let quality = params.get("quality").and_then(|v| v.as_u64()).unwrap_or(82) as u8;
            let crop = params.get("crop").and_then(|c| {
                Some((
                    c.get("x")?.as_u64()? as u32,
                    c.get("y")?.as_u64()? as u32,
                    c.get("w")?.as_u64()? as u32,
                    c.get("h")?.as_u64()? as u32,
                ))
            });
            let after_id = params.get("after_frame_id").and_then(|v| v.as_u64());
            let frame = match after_id {
                Some(aid) => st.screen.fresh(aid, std::time::Duration::from_millis(600)).await,
                None => st.screen.latest(),
            }
            .ok_or_else(|| {
                if let Some(reason) = st.screen.capture_lost() {
                    format!("capture lost: {reason}")
                } else {
                    "no screen frame available".to_string()
                }
            })?;
            let facts = st.facts.read().clone();
            let ex = hud_exclude_rects(&frame, &facts);
            let age_ms = frame.at.elapsed().as_millis() as u64;
            let frame_id = frame.id;
            let monitor_w = frame.width;
            let monitor_h = frame.height;
            let cache_key = JpegCacheKey { frame_id, crop, max_width, quality };
            let (hash, b64, out_w, out_h) = if frame_id > 0
                && let Some((cached_b64, out_w, out_h)) = st.jpeg_cache.get(cache_key)
            {
                let hash = frame.content_hash_excluding(&ex);
                (hash, cached_b64, out_w, out_h)
            } else {
                let (hash, b64, out_w, out_h) = tokio::task::spawn_blocking(move || {
                    let hash = frame.content_hash_excluding(&ex);
                    let (jpeg, out_w, out_h) = frame.encode_jpeg(crop, max_width, quality)?;
                    let b64 = Arc::new(base64::engine::general_purpose::STANDARD.encode(&jpeg));
                    Ok::<_, anyhow::Error>((hash, b64, out_w, out_h))
                })
                .await
                .map_err(|e| e.to_string())?
                .map_err(|e| e.to_string())?;
                if frame_id > 0 {
                    st.jpeg_cache.put(cache_key, b64.clone(), out_w, out_h);
                }
                (hash, b64, out_w, out_h)
            };
            Ok(json!({
                "frame_id": frame_id,
                "age_ms": age_ms,
                "screen_hash": hash.to_string(),
                "monitor_w": monitor_w,
                "monitor_h": monitor_h,
                "width": out_w,
                "height": out_h,
                "jpeg_b64": b64.as_str(),
            }))
        }
        "request_approval" => {
            let digest = params.get("action_digest").and_then(|v| v.as_str()).ok_or("missing action_digest")?;
            let question = params.get("question").cloned().unwrap_or_else(|| json!({"question": "Allow this action?"}));
            let hash = st.facts.read().focus_context_hash();
            let aid = st.firewall.approvals.lock().request(digest.to_string(), hash);
            #[cfg(feature = "portal")]
            if let Some(sh) = &st.shell {
                let _ = sh.ask_approval(&aid, &question).await;
            }
            let _ = question;
            Ok(json!({"approval_id": aid, "screen_hash": hash.to_string()}))
        }
        "grant_approval" => {
            // Allowed only for explicit human approval (e.g. CLI/voice/viewer "yes" verified by session controller)
            let aid = params.get("approval_id").and_then(|v| v.as_str()).ok_or("missing approval_id")?;
            st.firewall.approvals.lock().grant(aid).map_err(|e| e.to_string())?;
            #[cfg(feature = "portal")]
            if let Some(sh) = &st.shell {
                let _ = sh.cancel_approval(aid).await;
            }
            Ok(json!({"ok": true}))
        }
        "deny_approval" => {
            let aid = params.get("approval_id").and_then(|v| v.as_str()).ok_or("missing approval_id")?;
            st.firewall.approvals.lock().deny(aid);
            #[cfg(feature = "portal")]
            if let Some(sh) = &st.shell {
                let _ = sh.cancel_approval(aid).await;
            }
            Ok(json!({"ok": true}))
        }
        "act" => {
            let op: MotorOp = serde_json::from_value(params.get("motor").cloned().unwrap_or(Value::Null))
                .map_err(|e| format!("bad motor op: {e}"))?;
            let risk: Risk = params
                .get("risk")
                .and_then(|v| serde_json::from_value(v.clone()).ok())
                .unwrap_or(Risk::None);
            let approval_id = params.get("approval_id").and_then(|v| v.as_str());
            let action_digest = params.get("action_digest").and_then(|v| v.as_str()).unwrap_or("");
            let in_password_field = params.get("in_password_field").and_then(|v| v.as_bool()).unwrap_or(false);
            let epoch = params.get("epoch").and_then(|v| v.as_u64()).unwrap_or_else(|| st.hands.epoch());

            let facts = st.facts.read().clone();
            let context_hash = facts.focus_context_hash();

            // 1. Common firewall checks (Hands, Lock screen, Shell modal)
            st.firewall.check_common(&st.hands, epoch, &facts).map_err(|e| e.to_string())?;

            // 2. Op-specific firewall checks
            match &op {
                MotorOp::MoveTo { x, y, .. } | MotorOp::Click { x, y, .. } => {
                    st.firewall.check_point(Point { x: *x, y: *y }, &facts).map_err(|e| e.to_string())?;
                }
                MotorOp::DragPath { points, .. } => {
                    for &pt in points {
                        st.firewall.check_point(pt, &facts).map_err(|e| e.to_string())?;
                    }
                }
                MotorOp::Scroll { x: Some(x), y: Some(y), .. } => {
                    st.firewall.check_point(Point { x: *x, y: *y }, &facts).map_err(|e| e.to_string())?;
                }
                MotorOp::Scroll { .. } | MotorOp::Glide { .. } => {}
                MotorOp::Type { text } => {
                    st.firewall.check_keys(&facts, Some(text), in_password_field).map_err(|e| e.to_string())?;
                }
                MotorOp::KeyCombo { .. } | MotorOp::KeySequence { .. } => {
                    st.firewall.check_keys(&facts, None, in_password_field).map_err(|e| e.to_string())?;
                }
            }

            // 3. Hard-risk single-use approval check (also independently checks payment/bank window titles)
            let is_mutating = !matches!(op, MotorOp::MoveTo { .. } | MotorOp::Scroll { .. } | MotorOp::Glide { .. });
            st.firewall
                .check_approval(risk, &facts, is_mutating, approval_id, action_digest, context_hash)
                .map_err(|e| e.to_string())?;

            // 4. Execute on dedicated real-time Reflex thread
            let reflex = st.reflex.clone();
            let end = tokio::task::spawn_blocking(move || reflex.execute(epoch, op))
                .await
                .map_err(|e| e.to_string())?;

            match end {
                MotorEnd::Completed => Ok(json!({"end": "completed", "epoch": st.hands.epoch()})),
                other => Err(format!("motor ended: {other:?}")),
            }
        }
        "tile_window" => {
            let wid = params
                .get("id")
                .and_then(|v| v.as_u64())
                .and_then(|v| u32::try_from(v).ok())
                .ok_or("missing or invalid id")?;
            let side = params.get("side").and_then(|v| v.as_str()).ok_or("missing side")?;
            if side != "left" && side != "right" {
                return Err(format!("invalid side '{side}' (expected 'left' or 'right')"));
            }
            #[cfg(feature = "portal")]
            if let Some(sh) = &st.shell {
                return match sh.tile_window(wid, side).await {
                    Ok(ok) => Ok(json!({"ok": ok})),
                    Err(e) if crate::shell::is_shell_absent(&e) => Err(
                        "GNOME Shell extension (yeet@local) is not installed/enabled".to_string(),
                    ),
                    Err(e) => Err(e.to_string()),
                };
            }
            #[cfg(not(feature = "portal"))]
            let _ = (wid, side);
            Ok(json!({"ok": true, "mock": true}))
        }
        "set_bar" | "draw" | "clear_drawings" | "focus_window" | "move_to_monitor" | "maximize_window" | "close_window" | "repaint" => {
            #[cfg(feature = "portal")]
            if let Some(sh) = &st.shell {
                let call_res = match method {
                    "set_bar" => sh.set_bar(&params).await,
                    "draw" => sh.draw(&params).await,
                    "clear_drawings" => sh.clear_drawings().await,
                    "repaint" => sh.repaint().await,
                    "focus_window" => {
                        let wid = params.get("id").and_then(|v| v.as_u64()).ok_or("missing id")?;
                        sh.focus_window(wid).await
                    }
                    "move_to_monitor" => {
                        let wid = params.get("id").and_then(|v| v.as_u64()).ok_or("missing id")?;
                        let conn = params.get("connector").and_then(|v| v.as_str()).ok_or("missing connector")?;
                        sh.move_to_monitor(wid, conn).await
                    }
                    "maximize_window" => {
                        let wid = params.get("id").and_then(|v| v.as_u64()).ok_or("missing id")?;
                        let on = params.get("on").and_then(|v| v.as_bool()).unwrap_or(true);
                        sh.maximize_window(wid, on).await
                    }
                    "close_window" => {
                        let wid = params.get("id").and_then(|v| v.as_u64()).ok_or("missing id")?;
                        sh.close_window(wid).await
                    }
                    _ => Ok(()),
                };
                match call_res {
                    Ok(()) => return Ok(json!({"ok": true})),
                    Err(e) if crate::shell::is_shell_absent(&e) => {
                        let advisory = matches!(method, "set_bar" | "draw" | "clear_drawings" | "repaint");
                        if advisory {
                            return Ok(json!({"ok": true, "shell_absent": true}));
                        }
                        return Err(
                            "GNOME Shell extension (yeet@local) is not installed/enabled".to_string(),
                        );
                    }
                    Err(e) => return Err(e.to_string()),
                }
            }
            Ok(json!({"ok": true, "mock": true}))
        }
        other => Err(format!("unknown method '{other}'")),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::firewall::{Firewall, Rect, ShellFacts};
    use crate::hands::Hands;
    use crate::reflex::{MockSink, Reflex};
    use parking_lot::Mutex;

    fn make_state(screen: ScreenBackend) -> Arc<BodyState> {
        let monitor = Rect { x: 0.0, y: 0.0, w: 64.0, h: 64.0 };
        let hands = Hands::new();
        let firewall = Arc::new(Firewall::new("HDMI-1".into(), monitor));
        let facts = Arc::new(RwLock::new(ShellFacts::default()));
        let (events, _) = broadcast::channel(16);
        let sink = Box::new(MockSink::new(Arc::new(Mutex::new(Vec::new()))));
        let reflex = Arc::new(Reflex::spawn(sink, hands.clone(), monitor, Arc::new(|| true)));
        Arc::new(BodyState {
            hands,
            firewall,
            reflex,
            screen,
            facts,
            #[cfg(feature = "portal")]
            shell: None,
            events,
            jpeg_cache: JpegCache::default(),
        })
    }

    #[tokio::test]
    async fn mock_mode_health_and_capture() {
        let screen = ScreenBackend::Mock(Arc::new(RwLock::new(Frame::solid(1, 64, 64, [10, 20, 30]))));
        let st = make_state(screen);

        let ping = dispatch_inner("ping", json!({}), &st).await.unwrap();
        assert_eq!(ping["shell_connected"], false);
        assert!(ping["eis_lost"].is_null());
        assert!(ping["capture_lost"].is_null());

        let hs = dispatch_inner("hands_state", json!({}), &st).await.unwrap();
        assert!(hs["eis_lost"].is_null());
        assert!(hs["capture_lost"].is_null());

        let cap = dispatch_inner("capture", json!({}), &st).await.unwrap();
        assert_eq!(cap["frame_id"], 1);
        // Second capture with identical frame_id & params hits JPEG cache and returns identical base64.
        let cap2 = dispatch_inner("capture", json!({}), &st).await.unwrap();
        assert_eq!(cap2["frame_id"], 1);
        assert_eq!(cap2["jpeg_b64"], cap["jpeg_b64"]);
        assert_eq!(st.jpeg_cache.entries.lock().len(), 1);
        // Bounded LRU eviction at JPEG_CACHE_CAP (4 entries).
        for q in [60u8, 65, 70, 75, 80] {
            let _ = dispatch_inner("capture", json!({"quality": q}), &st).await.unwrap();
        }
        assert_eq!(st.jpeg_cache.entries.lock().len(), JPEG_CACHE_CAP);
    }

    #[tokio::test]
    async fn tile_window_and_key_sequence_in_mock_mode() {
        let screen = ScreenBackend::Mock(Arc::new(RwLock::new(Frame::solid(1, 64, 64, [10, 20, 30]))));
        let st = make_state(screen);

        let left = dispatch_inner("tile_window", json!({"id": 42, "side": "left"}), &st)
            .await
            .unwrap();
        assert_eq!(left, json!({"ok": true, "mock": true}));

        let right = dispatch_inner("tile_window", json!({"id": 42, "side": "right"}), &st)
            .await
            .unwrap();
        assert_eq!(right, json!({"ok": true, "mock": true}));

        assert!(dispatch_inner("tile_window", json!({"id": 42, "side": "top"}), &st).await.is_err());

        // Seed a focused window on the controlled monitor so firewall allows key_sequence.
        st.facts.write().windows.push(crate::firewall::WindowFact {
            id: 42,
            app_id: "org.gnome.TextEditor".into(),
            title: "Notes".into(),
            monitor: "HDMI-1".into(),
            focused: true,
            rect: Rect { x: 0.0, y: 0.0, w: 64.0, h: 64.0 },
            ..Default::default()
        });
        let res = dispatch_inner(
            "act",
            json!({"motor": {"op": "key_sequence", "keys": ["Tab", "Return"], "interval_ms": 5}}),
            &st,
        )
        .await
        .unwrap();
        assert_eq!(res["end"], "completed");
    }

    #[cfg(feature = "portal")]
    #[tokio::test]
    async fn portal_eis_and_capture_loss_reported_and_fails_capture() {
        let frame = Frame::solid(7, 64, 64, [10, 20, 30]);
        let (tx, rx) = tokio::sync::watch::channel(crate::portal::FrameSlot {
            frame: Some(frame),
            lost: None,
        });
        let eis_lost = Arc::new(Mutex::new(None));
        let cap = Arc::new(crate::portal::ScreenCapture::for_test(rx, Some(eis_lost.clone())));
        let st = make_state(ScreenBackend::Portal(cap));

        // Healthy initially: capture works, ping/hands_state report null.
        let ping = dispatch_inner("ping", json!({}), &st).await.unwrap();
        assert_eq!(ping["shell_connected"], false);
        assert!(ping["eis_lost"].is_null());
        assert!(ping["capture_lost"].is_null());
        assert_eq!(dispatch_inner("capture", json!({}), &st).await.unwrap()["frame_id"], 7);

        // EIS dies -> ping & hands_state expose eis_lost, and capture returns explicit error.
        *eis_lost.lock() = Some("EIS stream ended".into());
        let ping = dispatch_inner("ping", json!({}), &st).await.unwrap();
        assert_eq!(ping["eis_lost"], "EIS stream ended");
        let hs = dispatch_inner("hands_state", json!({}), &st).await.unwrap();
        assert_eq!(hs["eis_lost"], "EIS stream ended");
        let err = dispatch_inner("capture", json!({}), &st).await.unwrap_err();
        assert!(err.contains("compositor lost: EIS stream ended"), "got: {err}");

        // Clear eis_lost and simulate PipeWire Unconnected -> capture_lost exposed and capture errors.
        *eis_lost.lock() = None;
        let _ = tx.send(crate::portal::FrameSlot {
            frame: None,
            lost: Some("PipeWire stream unconnected".into()),
        });
        let ping = dispatch_inner("ping", json!({}), &st).await.unwrap();
        assert_eq!(ping["capture_lost"], "PipeWire stream unconnected");
        let hs = dispatch_inner("hands_state", json!({}), &st).await.unwrap();
        assert_eq!(hs["capture_lost"], "PipeWire stream unconnected");
        let err = dispatch_inner("capture", json!({}), &st).await.unwrap_err();
        assert!(err.contains("capture lost: PipeWire stream unconnected"), "got: {err}");
    }

    #[tokio::test]
    async fn read_only_client_disconnect_does_not_stop_hands() {
        let screen = ScreenBackend::Mock(Arc::new(RwLock::new(Frame::solid(1, 64, 64, [10, 20, 30]))));
        let st = make_state(screen);
        let initial_epoch = st.hands.epoch();

        let sock_dir = std::env::temp_dir().join(format!(
            "yeet-body-r4-test-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let sock_path = sock_dir.join("body.sock");

        let server_sock = sock_path.clone();
        let server_st = st.clone();
        let server_task = tokio::spawn(async move {
            let _ = serve(&server_sock, server_st).await;
        });

        // Wait for Unix socket listener to bind.
        let mut client1 = None;
        for _ in 0..100 {
            match UnixStream::connect(&sock_path).await {
                Ok(stream) => {
                    client1 = Some(stream);
                    break;
                }
                Err(_) => tokio::time::sleep(std::time::Duration::from_millis(10)).await,
            }
        }
        let client1 = client1.expect("failed to connect client 1 to test socket");

        // Client 1: read-only "ping", then disconnect.
        {
            let (r, mut w) = client1.into_split();
            let mut lines = BufReader::new(r).lines();
            w.write_all(b"{\"id\":1,\"method\":\"ping\",\"params\":{}}\n").await.unwrap();
            w.flush().await.unwrap();
            let resp_line = lines.next_line().await.unwrap().expect("ping response");
            let resp: Value = serde_json::from_str(&resp_line).unwrap();
            assert_eq!(resp["result"]["ok"], true);
            assert_eq!(resp["result"]["hands"], "free");
        }

        // Allow server task to process Client 1 EOF.
        tokio::time::sleep(std::time::Duration::from_millis(50)).await;
        assert_eq!(st.hands.state(), crate::hands::HandsState::Free);
        assert_eq!(st.hands.epoch(), initial_epoch);
        let hs = dispatch_inner("hands_state", json!({}), &st).await.unwrap();
        assert_eq!(hs["state"], "free");

        // Client 2: send a motor "act" (MoveTo in mock mode), then disconnect.
        let client2 = UnixStream::connect(&sock_path).await.expect("failed to connect client 2");
        {
            let (r, mut w) = client2.into_split();
            let mut lines = BufReader::new(r).lines();
            w.write_all(
                b"{\"id\":2,\"method\":\"act\",\"params\":{\"motor\":{\"op\":\"move_to\",\"x\":10.0,\"y\":10.0,\"duration_ms\":5}}}\n",
            )
            .await
            .unwrap();
            w.flush().await.unwrap();
            let resp_line = lines.next_line().await.unwrap().expect("act response");
            let resp: Value = serde_json::from_str(&resp_line).unwrap();
            assert_eq!(resp["result"]["end"], "completed");
        }

        // Poll until server task processes Client 2 EOF and transitions hands to "stopped".
        let mut stopped = false;
        for _ in 0..100 {
            if st.hands.state() == crate::hands::HandsState::Stopped {
                stopped = true;
                break;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
        assert!(stopped, "expected hands_state to transition to stopped after motor client disconnect");
        let hs = dispatch_inner("hands_state", json!({}), &st).await.unwrap();
        assert_eq!(hs["state"], "stopped");

        server_task.abort();
        let _ = std::fs::remove_dir_all(&sock_dir);
    }
}

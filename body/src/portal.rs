//! Wayland desktop backend: XDG RemoteDesktop + ScreenCast portals (production)
//! and Mutter-direct backend (private headless test sessions ONLY, behind `mutter-direct`).
//!
//! Uses PipeWire (`pipewire` 0.10) for BGRx ScreenCast frames (cursor hidden) and
//! `libei` (`reis` 0.7) for low-latency absolute pointer, button, wheel, and key injection.

use crate::firewall::Point;
use crate::reflex::{InputEvent, InputSink};
use crate::screen::Frame;
use anyhow::{Context as _, Result, anyhow, bail};
use futures_util::StreamExt as _;
use parking_lot::{Condvar, Mutex};
use pipewire as pw;
use pw::spa;
use reis::ei;
use reis::event::{DeviceCapability, EiEvent};
use std::collections::{BTreeSet, HashMap};
use std::os::fd::OwnedFd;
use std::os::unix::net::UnixStream;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::thread::JoinHandle;
use std::time::{Duration, Instant};
use tokio::sync::watch;

pub fn now_monotonic_us() -> u64 {
    let ts = rustix::time::clock_gettime(rustix::time::ClockId::Monotonic);
    (ts.tv_sec as u64) * 1_000_000 + (ts.tv_nsec as u64) / 1_000
}

#[derive(Debug, Clone)]
pub struct MonitorSpec {
    pub connector: String,
    pub x: i32,
    pub y: i32,
    pub width: u32,
    pub height: u32,
}

#[derive(Debug, Clone)]
pub struct RegionTarget {
    pub mapping_id: Option<String>,
    pub x: u32,
    pub y: u32,
    pub width: u32,
    pub height: u32,
    pub width_px: u32,
    pub height_px: u32,
}

#[derive(Debug, Clone)]
struct RegionInfo {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
    mapping_id: Option<String>,
}

// --- PipeWire Frame Capture ---

#[derive(Clone, Default)]
pub struct FrameSlot {
    pub frame: Option<Frame>,
    pub lost: Option<String>,
}

pub struct ScreenCapture {
    rx: watch::Receiver<FrameSlot>,
    quit: Mutex<Option<pw::channel::Sender<()>>>,
    thread: Mutex<Option<JoinHandle<()>>>,
    eis_lost: Option<Arc<Mutex<Option<String>>>>,
}

impl ScreenCapture {
    pub fn start(
        remote_fd: Option<OwnedFd>,
        node_id: u32,
        size: (u32, u32),
        timeout: Duration,
    ) -> Result<Self> {
        let (slot_tx, slot_rx) = watch::channel(FrameSlot::default());
        let (quit_tx, quit_rx) = pw::channel::channel::<()>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
        let thread = std::thread::Builder::new()
            .name("yeet-capture".into())
            .spawn(move || {
                if let Err(e) = pw_thread(remote_fd, node_id, size, slot_tx.clone(), quit_rx, ready_tx) {
                    let _ = slot_tx.send(FrameSlot { frame: None, lost: Some(e.to_string()) });
                }
            })
            .context("spawn PipeWire capture thread")?;
        match ready_rx.recv_timeout(timeout) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => return Err(e),
            Err(_) => bail!("PipeWire stream did not deliver ready state within {timeout:?}"),
        }
        Ok(Self {
            rx: slot_rx,
            quit: Mutex::new(Some(quit_tx)),
            thread: Mutex::new(Some(thread)),
            eis_lost: None,
        })
    }

    #[cfg(test)]
    pub fn for_test(rx: watch::Receiver<FrameSlot>, eis_lost: Option<Arc<Mutex<Option<String>>>>) -> Self {
        Self {
            rx,
            quit: Mutex::new(None),
            thread: Mutex::new(None),
            eis_lost,
        }
    }

    pub fn attach_eis(&mut self, eis: &EisSink) {
        self.eis_lost = Some(eis.inner.lost.clone());
    }

    pub fn lost_reason(&self) -> Option<String> {
        self.rx.borrow().lost.clone()
    }

    pub fn eis_lost_reason(&self) -> Option<String> {
        self.eis_lost.as_ref().and_then(|l| l.lock().clone())
    }

    pub fn latest(&self) -> Option<Frame> {
        let s = self.rx.borrow();
        if s.lost.is_some() { None } else { s.frame.clone() }
    }

    pub async fn next_after(&self, after_id: u64, timeout: Duration) -> Option<Frame> {
        let deadline = tokio::time::Instant::now() + timeout;
        let mut rx = self.rx.clone();
        loop {
            {
                let s = rx.borrow_and_update();
                if s.lost.is_some() {
                    return None;
                }
                if let Some(f) = &s.frame
                    && f.id > after_id
                {
                    return Some(f.clone());
                }
            }
            if tokio::time::timeout_at(deadline, rx.changed()).await.is_err() {
                return None;
            }
        }
    }
}

impl Drop for ScreenCapture {
    fn drop(&mut self) {
        if let Some(q) = self.quit.lock().take() {
            let _ = q.send(());
        }
        if let Some(t) = self.thread.lock().take() {
            let _ = t.join();
        }
    }
}

fn pw_thread(
    remote_fd: Option<OwnedFd>,
    node_id: u32,
    want: (u32, u32),
    slot_tx: watch::Sender<FrameSlot>,
    quit_rx: pw::channel::Receiver<()>,
    ready_tx: std::sync::mpsc::Sender<Result<()>>,
) -> Result<()> {
    pw::init();
    let mainloop = pw::main_loop::MainLoopRc::new(None).context("pw mainloop")?;
    let context = pw::context::ContextRc::new(&mainloop, None).context("pw context")?;
    let core = match remote_fd {
        Some(fd) => context.connect_fd_rc(fd, None).context("pw connect_fd")?,
        None => context.connect_rc(None).context("pw connect")?,
    };
    let ml_quit = mainloop.clone();
    let _quit_attach = quit_rx.attach(mainloop.loop_(), move |_| {
        ml_quit.quit();
    });

    let props = pw::properties::properties! {
        *pw::keys::MEDIA_TYPE => "Video",
        *pw::keys::MEDIA_CATEGORY => "Capture",
        *pw::keys::MEDIA_ROLE => "Screen",
    };
    let stream = pw::stream::StreamBox::new(&core, "yeet-capture", props).context("pw stream")?;

    struct Ud {
        format: spa::param::video::VideoInfoRaw,
        negotiated: bool,
        was_streaming: bool,
        next_id: u64,
        last: Option<Arc<[u8]>>,
        slot_tx: watch::Sender<FrameSlot>,
        ready_tx: Option<std::sync::mpsc::Sender<Result<()>>>,
    }
    let ud = Ud {
        format: spa::param::video::VideoInfoRaw::default(),
        negotiated: false,
        was_streaming: false,
        next_id: 1,
        last: None,
        slot_tx,
        ready_tx: Some(ready_tx),
    };

    let _listener = stream
        .add_local_listener_with_user_data(ud)
        .state_changed(|_, ud, _old, new| {
            if matches!(new, pw::stream::StreamState::Streaming) {
                ud.was_streaming = true;
                if let Some(tx) = ud.ready_tx.take() {
                    let _ = tx.send(Ok(()));
                }
            }
            if let pw::stream::StreamState::Error(msg) = new {
                let err = format!("PipeWire stream error: {msg}");
                if let Some(tx) = ud.ready_tx.take() {
                    let _ = tx.send(Err(anyhow!(err.clone())));
                }
                let _ = ud.slot_tx.send(FrameSlot { frame: None, lost: Some(err) });
            } else if ud.was_streaming && matches!(new, pw::stream::StreamState::Unconnected) {
                let err = "PipeWire stream unconnected".to_string();
                let _ = ud.slot_tx.send(FrameSlot { frame: None, lost: Some(err) });
            }
        })
        .param_changed(|stream, ud, id, param| {
            if id == spa::sys::SPA_PARAM_Format
                && let Some(p) = param
                && ud.format.parse(p).is_ok()
            {
                let size = ud.format.size();
                if size.width > 0 && size.height > 0 {
                    if let Ok(buf_pod) = memfd_buffers_pod((size.width * 4) as i32, size.height as i32)
                        && let Some(bp) = spa::pod::Pod::from_bytes(&buf_pod)
                    {
                        let _ = stream.update_params(&mut [bp]);
                    }
                    ud.negotiated = true;
                }
            }
        })
        .process(|stream, ud| {
            let Some(mut buf) = stream.dequeue_buffer() else {
                return;
            };
            if !ud.negotiated {
                return;
            }
            let datas = buf.datas_mut();
            let Some(d) = datas.first_mut() else {
                return;
            };
            let chunk = d.chunk();
            let size = chunk.size() as usize;
            let stride = chunk.stride().max(0) as u32;
            let w = ud.format.size().width;
            let h = ud.format.size().height;
            if size == 0 || w == 0 || h == 0 {
                return;
            }
            let Some(slice) = d.data() else {
                return;
            };
            let need = (stride as usize * h as usize).min(slice.len());
            let raw = &slice[..need];
            if ud.last.as_deref() == Some(raw) {
                return;
            }
            let copied: Arc<[u8]> = Arc::from(raw);
            ud.last = Some(copied.clone());
            let frame = Frame {
                id: ud.next_id,
                at: Instant::now(),
                width: w,
                height: h,
                stride,
                data: copied,
            };
            ud.next_id += 1;
            let _ = ud.slot_tx.send(FrameSlot { frame: Some(frame), lost: None });
        })
        .register()
        .context("pw listener")?;

    let pod_bytes = enum_format_pod(want)?;
    let pod = spa::pod::Pod::from_bytes(&pod_bytes).ok_or_else(|| anyhow!("invalid format pod"))?;
    stream
        .connect(
            spa::utils::Direction::Input,
            Some(node_id),
            pw::stream::StreamFlags::AUTOCONNECT | pw::stream::StreamFlags::MAP_BUFFERS,
            &mut [pod],
        )
        .context("pw stream connect")?;

    mainloop.run();
    Ok(())
}

fn enum_format_pod(want: (u32, u32)) -> Result<Vec<u8>> {
    use spa::param::format::{FormatProperties as F, MediaSubtype, MediaType};
    use spa::param::video::VideoFormat;
    use spa::pod::{ChoiceValue, Object, Property, PropertyFlags, Value};
    use spa::utils::{Choice, ChoiceEnum, ChoiceFlags, Fraction, Id, Rectangle};

    let prop = |key: u32, value: Value| Property { key, flags: PropertyFlags::empty(), value };
    let size = Rectangle { width: want.0, height: want.1 };
    let obj = Object {
        type_: spa::sys::SPA_TYPE_OBJECT_Format,
        id: spa::sys::SPA_PARAM_EnumFormat,
        properties: vec![
            prop(F::MediaType.as_raw(), Value::Id(Id(MediaType::Video.as_raw()))),
            prop(F::MediaSubtype.as_raw(), Value::Id(Id(MediaSubtype::Raw.as_raw()))),
            prop(
                F::VideoFormat.as_raw(),
                Value::Choice(ChoiceValue::Id(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Enum {
                        default: Id(VideoFormat::BGRx.as_raw()),
                        alternatives: vec![Id(VideoFormat::BGRx.as_raw()), Id(VideoFormat::BGRA.as_raw())],
                    },
                ))),
            ),
            prop(
                F::VideoSize.as_raw(),
                Value::Choice(ChoiceValue::Rectangle(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: size,
                        min: Rectangle { width: 1, height: 1 },
                        max: Rectangle { width: 16384, height: 16384 },
                    },
                ))),
            ),
            prop(
                F::VideoFramerate.as_raw(),
                Value::Choice(ChoiceValue::Fraction(Choice(
                    ChoiceFlags::empty(),
                    ChoiceEnum::Range {
                        default: Fraction { num: 60, denom: 1 },
                        min: Fraction { num: 0, denom: 1 },
                        max: Fraction { num: 240, denom: 1 },
                    },
                ))),
            ),
        ],
    };
    Ok(spa::pod::serialize::PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &Value::Object(obj))
        .map_err(|e| anyhow!("pod serialize: {e:?}"))?
        .0
        .into_inner())
}

fn memfd_buffers_pod(stride: i32, height: i32) -> Result<Vec<u8>> {
    use spa::pod::{Object, Property, PropertyFlags, Value};
    let prop = |key: u32, value: Value| Property { key, flags: PropertyFlags::empty(), value };
    let obj = Object {
        type_: spa::sys::SPA_TYPE_OBJECT_ParamBuffers,
        id: spa::sys::SPA_PARAM_Buffers,
        properties: vec![
            prop(spa::sys::SPA_PARAM_BUFFERS_size, Value::Int(stride * height)),
            prop(spa::sys::SPA_PARAM_BUFFERS_stride, Value::Int(stride)),
            prop(spa::sys::SPA_PARAM_BUFFERS_dataType, Value::Int(1 << spa::sys::SPA_DATA_MemFd)),
        ],
    };
    Ok(spa::pod::serialize::PodSerializer::serialize(std::io::Cursor::new(Vec::new()), &Value::Object(obj))
        .map_err(|e| anyhow!("buf pod serialize: {e:?}"))?
        .0
        .into_inner())
}

// --- libei (EIS) Input Sink ---

const WANT_CAPS: &[DeviceCapability] = &[
    DeviceCapability::PointerAbsolute,
    DeviceCapability::Button,
    DeviceCapability::Scroll,
    DeviceCapability::Keyboard,
];

struct EisDev {
    dev: reis::event::Device,
    resumed: bool,
    emulating: bool,
}

struct EisState {
    conn: reis::event::Connection,
    devices: Vec<EisDev>,
    sequence: u32,
}

impl EisState {
    fn find(&self, cap: DeviceCapability) -> Option<&EisDev> {
        self.devices.iter().find(|d| d.resumed && d.dev.has_capability(cap))
    }
}

struct EisInner {
    st: Mutex<EisState>,
    lost: Arc<Mutex<Option<String>>>,
    changed: Condvar,
}

impl EisInner {
    fn set_lost(&self, reason: String) {
        *self.lost.lock() = Some(reason);
        self.changed.notify_all();
    }

    fn lost_reason(&self) -> Option<String> {
        self.lost.lock().clone()
    }
}

pub struct EisSink {
    inner: Arc<EisInner>,
    socket: UnixStream,
    thread: Option<JoinHandle<()>>,
    pub start_us: u64,
    pub ready_us: u64,
    target: RegionTarget,
    region: RegionInfo,
    held_buttons: BTreeSet<u32>,
    held_keys: BTreeSet<u32>,
}

impl EisSink {
    pub fn connect(fd: OwnedFd, target: RegionTarget, timeout: Duration) -> Result<Self> {
        let start_us = now_monotonic_us();
        let stream = UnixStream::from(fd);
        let shutdown_handle = stream.try_clone().context("clone EIS socket")?;
        let ctx = ei::Context::new(stream).context("create libei context")?;

        let (tx, rx) = std::sync::mpsc::channel::<Result<Arc<EisInner>>>();
        let thread = std::thread::Builder::new()
            .name("yeet-eis".into())
            .spawn(move || eis_reader(ctx, tx))
            .context("spawn EIS reader thread")?;
        let inner = match rx.recv_timeout(timeout) {
            Ok(r) => r?,
            Err(_) => {
                let _ = shutdown_handle.shutdown(std::net::Shutdown::Both);
                bail!("EIS handshake timed out after {timeout:?}");
            }
        };

        let deadline = Instant::now() + timeout;
        let region = {
            let mut st = inner.st.lock();
            loop {
                if let Some(l) = inner.lost_reason() {
                    bail!("EIS lost during setup: {l}");
                }
                if WANT_CAPS.iter().all(|c| st.find(*c).is_some()) {
                    let abs = st.find(DeviceCapability::PointerAbsolute).unwrap();
                    let regions: Vec<RegionInfo> = abs
                        .dev
                        .regions()
                        .iter()
                        .map(|r| RegionInfo {
                            x: r.x,
                            y: r.y,
                            width: r.width,
                            height: r.height,
                            mapping_id: r.mapping_id.clone(),
                        })
                        .collect();
                    let chosen = regions
                        .iter()
                        .find(|r| target.mapping_id.is_some() && r.mapping_id == target.mapping_id)
                        .or_else(|| {
                            regions.iter().find(|r| {
                                (r.x, r.y, r.width, r.height) == (target.x, target.y, target.width, target.height)
                            })
                        })
                        .or_else(|| regions.first())
                        .ok_or_else(|| anyhow!("no EIS pointer regions available"))?;
                    break chosen.clone();
                }
                let left = deadline.saturating_duration_since(Instant::now());
                if left.is_zero() {
                    bail!("EIS devices did not become ready within {timeout:?}");
                }
                inner.changed.wait_for(&mut st, left);
            }
        };
        let ready_us = now_monotonic_us();
        // GNOME 50 needs ~50ms after device resume before first click delivers enter/motion.
        std::thread::sleep(Duration::from_millis(120));
        Ok(Self {
            inner,
            socket: shutdown_handle,
            thread: Some(thread),
            start_us,
            ready_us,
            target,
            region,
            held_buttons: BTreeSet::new(),
            held_keys: BTreeSet::new(),
        })
    }

    #[allow(dead_code)]
    pub fn lost_reason(&self) -> Option<String> {
        self.inner.lost_reason()
    }

    fn emit(&self, f: impl FnOnce(&mut EisState) -> Result<ei::Device>) -> Result<()> {
        let mut st = self.inner.st.lock();
        if let Some(l) = self.inner.lost_reason() {
            bail!("EIS connection lost: {l}");
        }
        let dev = f(&mut st)?;
        dev.frame(st.conn.serial(), now_monotonic_us());
        match st.conn.flush() {
            Ok(()) | Err(rustix::io::Errno::AGAIN) => Ok(()),
            Err(e) => {
                let why = format!("EIS write failed: {e}");
                self.inner.set_lost(why.clone());
                Err(anyhow!(why))
            }
        }
    }
}

impl InputSink for EisSink {
    fn send(&mut self, ev: InputEvent) -> Result<()> {
        match ev {
            InputEvent::MoveTo(Point { x, y }) => {
                let sx = f64::from(self.region.width) / f64::from(self.target.width_px.max(1));
                let sy = f64::from(self.region.height) / f64::from(self.target.height_px.max(1));
                let dx = (f64::from(self.region.x) + x * sx) as f32;
                let dy = (f64::from(self.region.y) + y * sy) as f32;
                self.emit(|st| {
                    let d = st.find(DeviceCapability::PointerAbsolute).ok_or_else(|| anyhow!("no pointer"))?;
                    d.dev
                        .interface::<ei::PointerAbsolute>()
                        .ok_or_else(|| anyhow!("no PointerAbsolute interface"))?
                        .motion_absolute(dx, dy);
                    Ok(d.dev.device().clone())
                })
            }
            InputEvent::Button { button, down } => {
                let code = button.evdev_code();
                self.emit(|st| {
                    let d = st.find(DeviceCapability::Button).ok_or_else(|| anyhow!("no button"))?;
                    d.dev
                        .interface::<ei::Button>()
                        .ok_or_else(|| anyhow!("no Button interface"))?
                        .button(
                            code,
                            if down { ei::button::ButtonState::Press } else { ei::button::ButtonState::Released },
                        );
                    Ok(d.dev.device().clone())
                })?;
                if down { self.held_buttons.insert(code); } else { self.held_buttons.remove(&code); }
                Ok(())
            }
            InputEvent::Key { code, down } => {
                self.emit(|st| {
                    let d = st.find(DeviceCapability::Keyboard).ok_or_else(|| anyhow!("no keyboard"))?;
                    d.dev
                        .interface::<ei::Keyboard>()
                        .ok_or_else(|| anyhow!("no Keyboard interface"))?
                        .key(
                            code,
                            if down { ei::keyboard::KeyState::Press } else { ei::keyboard::KeyState::Released },
                        );
                    Ok(d.dev.device().clone())
                })?;
                if down { self.held_keys.insert(code); } else { self.held_keys.remove(&code); }
                Ok(())
            }
            InputEvent::Scroll { dx, dy } => self.emit(|st| {
                let d = st.find(DeviceCapability::Scroll).ok_or_else(|| anyhow!("no scroll"))?;
                let sc = d.dev.interface::<ei::Scroll>().ok_or_else(|| anyhow!("no Scroll interface"))?;
                sc.scroll_discrete((dx * 120.0).round() as i32, (dy * 120.0).round() as i32);
                Ok(d.dev.device().clone())
            }),
        }
    }
}

impl Drop for EisSink {
    fn drop(&mut self) {
        let _ = self.socket.shutdown(std::net::Shutdown::Both);
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

fn eis_reader(ctx: ei::Context, tx: std::sync::mpsc::Sender<Result<Arc<EisInner>>>) {
    let (conn, events) = match ctx.handshake_blocking("yeet", ei::handshake::ContextType::Sender) {
        Ok(x) => x,
        Err(e) => {
            let _ = tx.send(Err(anyhow!("EIS handshake failed: {e}")));
            return;
        }
    };
    let inner = Arc::new(EisInner {
        st: Mutex::new(EisState { conn, devices: Vec::new(), sequence: 1 }),
        lost: Arc::new(Mutex::new(None)),
        changed: Condvar::new(),
    });
    let _ = tx.send(Ok(inner.clone()));

    for item in events {
        let ev = match item {
            Ok(ev) => ev,
            Err(e) => {
                inner.set_lost(format!("EIS error: {e}"));
                return;
            }
        };
        let mut st = inner.st.lock();
        match ev {
            EiEvent::SeatAdded(s) => {
                s.seat.bind_capabilities(WANT_CAPS.iter().copied().collect());
                let _ = st.conn.flush();
            }
            EiEvent::DeviceAdded(d) => {
                st.devices.push(EisDev { dev: d.device, resumed: false, emulating: false });
            }
            EiEvent::DeviceRemoved(d) => {
                st.devices.retain(|x| x.dev != d.device);
            }
            EiEvent::DeviceResumed(d) => {
                let serial = st.conn.serial();
                let seq = st.sequence;
                st.sequence = st.sequence.wrapping_add(1);
                if let Some(dev) = st.devices.iter_mut().find(|x| x.dev == d.device) {
                    dev.resumed = true;
                    if !dev.emulating {
                        dev.dev.device().start_emulating(serial, seq);
                        dev.emulating = true;
                    }
                }
                let _ = st.conn.flush();
            }
            EiEvent::DevicePaused(d) => {
                if let Some(dev) = st.devices.iter_mut().find(|x| x.dev == d.device) {
                    dev.resumed = false;
                }
            }
            EiEvent::Disconnected(_) => {
                inner.set_lost("compositor disconnected EIS".into());
                return;
            }
            _ => {}
        }
        inner.changed.notify_all();
    }
    inner.set_lost("EIS stream ended".into());
}

// --- Production XDG Portal Backend ---

pub struct DesktopSession {
    pub capture: ScreenCapture,
    pub eis: EisSink,
    pub claim_window: (u64, u64),
    _keep: Box<dyn Send + Sync>,
}

fn load_token(path: &Path) -> Option<String> {
    std::fs::read_to_string(path).ok().map(|s| s.trim().to_string()).filter(|s| !s.is_empty())
}

fn save_token(path: &Path, tok: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    use std::os::unix::fs::PermissionsExt;
    let tmp = path.with_extension("tmp");
    std::fs::write(&tmp, tok)?;
    std::fs::set_permissions(&tmp, std::fs::Permissions::from_mode(0o600))?;
    std::fs::rename(&tmp, path)?;
    Ok(())
}

pub async fn open_xdg_portal(spec: &MonitorSpec, token_path: Option<PathBuf>) -> Result<DesktopSession> {
    use ashpd::desktop::remote_desktop::{ConnectToEISOptions, DeviceType, RemoteDesktop, SelectDevicesOptions, StartOptions};
    use ashpd::desktop::screencast::{CursorMode, OpenPipeWireRemoteOptions, Screencast, SelectSourcesOptions, SourceType};
    use ashpd::desktop::{CreateSessionOptions, PersistMode};

    let conn = zbus::Connection::session().await.context("connect session bus")?;
    let rd = RemoteDesktop::with_connection(conn.clone()).await.context("RemoteDesktop portal")?;
    let sc = Screencast::with_connection(conn.clone()).await.context("ScreenCast portal")?;
    let saved = token_path.as_deref().and_then(load_token);

    let session = rd.create_session(CreateSessionOptions::default()).await?;
    rd.select_devices(
        &session,
        SelectDevicesOptions::default()
            .set_devices(DeviceType::KEYBOARD | DeviceType::POINTER)
            .set_persist_mode(PersistMode::ExplicitlyRevoked)
            .set_restore_token(saved.as_deref()),
    )
    .await?
    .response()?;
    sc.select_sources(
        &session,
        SelectSourcesOptions::default()
            .set_cursor_mode(CursorMode::HIDDEN)
            .set_sources(SourceType::MONITOR)
            .set_multiple(false),
    )
    .await?
    .response()?;
    let started = rd.start(&session, None, StartOptions::default()).await?.response()?;
    if let (Some(p), Some(tok)) = (token_path.as_deref(), started.restore_token()) {
        let _ = save_token(p, tok);
    }
    let streams = started.streams();
    let st = streams.first().ok_or_else(|| anyhow!("empty portal stream list"))?;
    let node_id = st.pipe_wire_node_id();
    let pw_fd = sc.open_pipe_wire_remote(&session, OpenPipeWireRemoteOptions::default()).await?;
    let eis_fd = rd.connect_to_eis(&session, ConnectToEISOptions::default()).await?;

    let (pos_x, pos_y) = st.position().unwrap_or((spec.x, spec.y));
    let (lw, lh) = st.size().unwrap_or((spec.width as i32, spec.height as i32));
    let mut capture = ScreenCapture::start(Some(pw_fd), node_id, (spec.width, spec.height), Duration::from_secs(10))?;
    let target = RegionTarget {
        mapping_id: st.mapping_id().map(str::to_string),
        x: pos_x.max(0) as u32,
        y: pos_y.max(0) as u32,
        width: lw.max(1) as u32,
        height: lh.max(1) as u32,
        width_px: spec.width,
        height_px: spec.height,
    };
    let eis = EisSink::connect(eis_fd, target, Duration::from_secs(10))?;
    capture.attach_eis(&eis);
    let claim_window = (eis.start_us, eis.ready_us + 100_000);

    struct Keep(#[allow(dead_code)] Arc<ashpd::desktop::Session<RemoteDesktop>>);
    Ok(DesktopSession {
        capture,
        eis,
        claim_window,
        _keep: Box::new(Keep(Arc::new(session))),
    })
}

// --- Private Headless GNOME 50 Test Backend (mutter-direct) ---

#[cfg(feature = "mutter-direct")]
mod mutter_dbus {
    use std::collections::HashMap;
    use zbus::{OwnedObjectPath, Variant as Value};

    #[zbus::proxy(interface = "org.gnome.Mutter.RemoteDesktop", default_service = "org.gnome.Mutter.RemoteDesktop", default_path = "/org/gnome/Mutter/RemoteDesktop")]
    pub trait MutterRd {
        fn create_session(&self) -> zbus::Result<OwnedObjectPath>;
    }

    #[zbus::proxy(interface = "org.gnome.Mutter.RemoteDesktop.Session", default_service = "org.gnome.Mutter.RemoteDesktop")]
    pub trait MutterRdSession {
        fn start(&self) -> zbus::Result<()>;
        fn stop(&self) -> zbus::Result<()>;
        #[zbus(name = "ConnectToEIS")]
        fn connect_to_eis(&self, options: HashMap<&str, Value<'_>>) -> zbus::Result<zbus::OwnedFd>;
        #[zbus(property)]
        fn session_id(&self) -> zbus::Result<String>;
    }

    #[zbus::proxy(interface = "org.gnome.Mutter.ScreenCast", default_service = "org.gnome.Mutter.ScreenCast", default_path = "/org/gnome/Mutter/ScreenCast")]
    pub trait MutterSc {
        fn create_session(&self, properties: HashMap<&str, Value<'_>>) -> zbus::Result<OwnedObjectPath>;
    }

    #[zbus::proxy(interface = "org.gnome.Mutter.ScreenCast.Session", default_service = "org.gnome.Mutter.ScreenCast")]
    pub trait MutterScSession {
        fn start(&self) -> zbus::Result<()>;
        fn record_monitor(&self, connector: &str, properties: HashMap<&str, Value<'_>>) -> zbus::Result<OwnedObjectPath>;
    }

    #[zbus::proxy(interface = "org.gnome.Mutter.ScreenCast.Stream", default_service = "org.gnome.Mutter.ScreenCast")]
    pub trait MutterScStream {
        #[zbus(signal)]
        fn pipe_wire_stream_added(&self, node_id: u32) -> zbus::Result<()>;
    }
}

#[cfg(feature = "mutter-direct")]
pub async fn open_mutter_private(spec: &MonitorSpec) -> Result<DesktopSession> {
    use mutter_dbus::*;
    use zbus::Variant as Value;

    if std::env::var("YEET_PRIVATE_SESSION").as_deref() != Ok("1") {
        bail!("mutter-direct requires YEET_PRIVATE_SESSION=1 inside an isolated headless GNOME session");
    }
    let rt = std::env::var("XDG_RUNTIME_DIR").unwrap_or_default();
    let bus = std::env::var("DBUS_SESSION_BUS_ADDRESS").unwrap_or_default();
    if rt.starts_with("/run/user/") || bus.contains("/run/user/") {
        bail!("REFUSED: XDG_RUNTIME_DIR or DBUS_SESSION_BUS_ADDRESS points at a live desktop session!");
    }

    let conn = zbus::Connection::session().await.context("private session bus")?;
    let rd_path = MutterRdProxy::new(&conn).await?.create_session().await?;
    let rd = MutterRdSessionProxy::builder(&conn).path(rd_path).build().await?;
    let sid = rd.session_id().await?;
    let sc_path = MutterScProxy::new(&conn)
        .await?
        .create_session(HashMap::from([("remote-desktop-session-id", Value::from(sid.as_str()))]))
        .await?;
    let sc = MutterScSessionProxy::builder(&conn).path(sc_path).build().await?;
    let st_path = sc
        .record_monitor(&spec.connector, HashMap::from([("cursor-mode", Value::from(0u32))]))
        .await?;
    let stream = MutterScStreamProxy::builder(&conn).path(st_path).build().await?;
    let mut added = stream.receive_pipe_wire_stream_added().await?;
    // Attached ScreenCast session starts automatically with RemoteDesktop.Start
    rd.start().await?;
    let sig = tokio::time::timeout(Duration::from_secs(10), added.next())
        .await
        .context("timeout waiting for PipeWireStreamAdded")?
        .ok_or_else(|| anyhow!("PipeWireStreamAdded stream ended"))?;
    let node_id = sig.args()?.node_id;
    let eis_fd: OwnedFd = rd.connect_to_eis(HashMap::new()).await?.into();

    let mut capture = ScreenCapture::start(None, node_id, (spec.width, spec.height), Duration::from_secs(10))?;
    let target = RegionTarget {
        mapping_id: None,
        x: spec.x.max(0) as u32,
        y: spec.y.max(0) as u32,
        width: spec.width,
        height: spec.height,
        width_px: spec.width,
        height_px: spec.height,
    };
    let eis = EisSink::connect(eis_fd, target, Duration::from_secs(10))?;
    capture.attach_eis(&eis);
    let claim_window = (eis.start_us, eis.ready_us + 100_000);
    struct Keep(#[allow(dead_code)] MutterRdSessionProxy<'static>);
    Ok(DesktopSession {
        capture,
        eis,
        claim_window,
        _keep: Box::new(Keep(rd)),
    })
}

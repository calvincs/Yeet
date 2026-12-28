//! D-Bus link to the thin GNOME Shell 50 extension (`org.yeet.Shell`).
//!
//! Critical invariant: `UserInput` signals from physical devices call `hands.stop()`
//! IMMEDIATELY inside Rust — never waiting for the Python Brain.

use crate::firewall::ShellFacts;
use crate::hands::Hands;
use anyhow::Result;
use futures_util::StreamExt as _;
use parking_lot::RwLock;
use serde_json::{Value, json};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use tokio::sync::broadcast;

#[zbus::proxy(
    interface = "org.yeet.Shell1",
    default_service = "org.yeet.Shell",
    default_path = "/org/yeet/Shell"
)]
pub trait Shell1 {
    fn get_facts(&self) -> zbus::Result<String>;
    fn set_connector(&self, connector: &str) -> zbus::Result<()>;
    fn set_bar(&self, json: &str) -> zbus::Result<()>;
    fn ask_approval(&self, id: &str, text_json: &str) -> zbus::Result<()>;
    fn cancel_approval(&self, id: &str) -> zbus::Result<()>;
    fn draw(&self, json: &str) -> zbus::Result<()>;
    fn clear_drawings(&self) -> zbus::Result<()>;
    fn focus_window(&self, id: u64) -> zbus::Result<()>;
    fn move_to_monitor(&self, id: u64, connector: &str) -> zbus::Result<()>;
    fn maximize_window(&self, id: u64, on: bool) -> zbus::Result<()>;
    fn tile_window(&self, id: u32, side: &str) -> zbus::Result<bool>;
    fn close_window(&self, id: u64) -> zbus::Result<()>;
    fn claim_devices(&self, from_us: u64, to_us: u64) -> zbus::Result<Vec<String>>;
    fn repaint(&self) -> zbus::Result<()>;

    #[zbus(signal)]
    fn facts_changed(&self, json: String) -> zbus::Result<()>;
    #[zbus(signal)]
    fn user_input(&self, kind: String) -> zbus::Result<()>;
    #[zbus(signal)]
    fn stop_pressed(&self) -> zbus::Result<()>;
    #[zbus(signal)]
    fn continue_pressed(&self) -> zbus::Result<()>;
    #[zbus(signal)]
    fn listen_pressed(&self, on: bool) -> zbus::Result<()>;
    #[zbus(signal)]
    fn undo_pressed(&self) -> zbus::Result<()>;
    #[zbus(signal)]
    fn care_toggled(&self, careful: bool) -> zbus::Result<()>;
    #[zbus(signal)]
    fn approval(&self, id: String, yes: bool) -> zbus::Result<()>;
}

pub type ApprovalCallback = Arc<dyn Fn(&str, bool) + Send + Sync>;

pub struct ShellLink {
    conn: zbus::Connection,
    proxy: Shell1Proxy<'static>,
    facts: Arc<RwLock<ShellFacts>>,
    events: broadcast::Sender<Value>,
    connected: Arc<AtomicBool>,
}

impl ShellLink {
    pub async fn connect(
        hands: Hands,
        facts: Arc<RwLock<ShellFacts>>,
        events: broadcast::Sender<Value>,
        approvals_cb: ApprovalCallback,
    ) -> Result<Self> {
        let conn = zbus::Connection::session().await?;
        conn.request_name("org.yeet.Body").await?;
        let proxy = Shell1Proxy::new(&conn).await?;
        let connected = Arc::new(AtomicBool::new(false));

        match proxy.get_facts().await {
            Ok(raw) => {
                connected.store(true, Ordering::SeqCst);
                if let Ok(parsed) = serde_json::from_str::<ShellFacts>(&raw) {
                    *facts.write() = parsed;
                }
                tracing::info!("connected to GNOME Shell extension org.yeet.Shell");
            }
            Err(e) => {
                connected.store(false, Ordering::SeqCst);
                let msg = e.to_string();
                if msg.contains("ServiceUnknown") || msg.contains("NameHasNoOwner") {
                    tracing::info!(
                        "GNOME Shell extension org.yeet.Shell not active; running in no-plugin mode"
                    );
                } else {
                    tracing::warn!("initial org.yeet.Shell get_facts failed: {msg}");
                }
            }
        }

        // Spawn signal listeners — UserInput and StopPressed halt Hands in Rust immediately.
        {
            let p = proxy.clone();
            let f = facts.clone();
            let ev = events.clone();
            let conn_flag = connected.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_facts_changed().await {
                    while let Some(sig) = s.next().await {
                        if let Ok(args) = sig.args()
                            && let Ok(parsed) = serde_json::from_str::<ShellFacts>(&args.json)
                        {
                            conn_flag.store(true, Ordering::SeqCst);
                            *f.write() = parsed;
                            let _ = ev.send(json!({"event": "facts_changed"}));
                        }
                    }
                }
            });
        }
        {
            let p = proxy.clone();
            let h = hands.clone();
            let ev = events.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_user_input().await {
                    while let Some(sig) = s.next().await {
                        if let Ok(args) = sig.args() {
                            if args.kind != "away" {
                                tracing::warn!("GNOME Shell UserInput(kind={}) -> halting Hands immediately", args.kind);
                                h.stop();
                            }
                            let _ = ev.send(json!({"event": "user_input", "kind": args.kind}));
                        }
                    }
                }
            });
        }
        {
            let p = proxy.clone();
            let h = hands.clone();
            let ev = events.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_stop_pressed().await {
                    while s.next().await.is_some() {
                        tracing::info!("GNOME Shell StopPressed -> halting Hands immediately");
                        h.stop();
                        let _ = ev.send(json!({"event": "stop_pressed"}));
                    }
                }
            });
        }
        {
            let p = proxy.clone();
            let h = hands.clone();
            let ev = events.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_continue_pressed().await {
                    while s.next().await.is_some() {
                        h.user_continue();
                        let _ = ev.send(json!({"event": "continue_pressed"}));
                    }
                }
            });
        }
        {
            let p = proxy.clone();
            let ev = events.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_approval().await {
                    while let Some(sig) = s.next().await {
                        if let Ok(args) = sig.args() {
                            approvals_cb(&args.id, args.yes);
                            let _ = ev.send(json!({"event": "approval", "id": args.id, "yes": args.yes}));
                        }
                    }
                }
            });
        }
        {
            let p = proxy.clone();
            let ev = events.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_listen_pressed().await {
                    while let Some(sig) = s.next().await {
                        if let Ok(args) = sig.args() {
                            let _ = ev.send(json!({"event": "listen_pressed", "on": args.on}));
                        }
                    }
                }
            });
        }
        {
            let p = proxy.clone();
            let ev = events.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_undo_pressed().await {
                    while s.next().await.is_some() {
                        let _ = ev.send(json!({"event": "undo_pressed"}));
                    }
                }
            });
        }
        {
            let p = proxy.clone();
            let ev = events.clone();
            tokio::spawn(async move {
                if let Ok(mut s) = p.receive_care_toggled().await {
                    while let Some(sig) = s.next().await {
                        if let Ok(args) = sig.args() {
                            let _ = ev.send(json!({"event": "care_toggled", "careful": args.careful}));
                        }
                    }
                }
            });
        }

        Ok(Self {
            conn,
            proxy,
            facts,
            events,
            connected,
        })
    }

    pub fn is_connected(&self) -> bool {
        self.connected.load(Ordering::SeqCst)
    }

    /// Watch D-Bus `NameOwnerChanged` for `org.yeet.Shell`:
    /// - When owner disappears, mark disconnected.
    /// - When owner appears (or restarts), mark connected, sync connector, re-claim EIS devices, and refresh facts.
    pub fn spawn_owner_watcher(&self, claim_window: (u64, u64), connector: String) {
        let conn = self.conn.clone();
        let proxy = self.proxy.clone();
        let facts = self.facts.clone();
        let events = self.events.clone();
        let connected = self.connected.clone();
        tokio::spawn(async move {
            let Ok(dbus) = zbus::fdo::DBusProxy::new(&conn).await else {
                tracing::warn!("failed to create DBusProxy for NameOwnerChanged watcher");
                return;
            };
            let Ok(mut stream) = dbus
                .receive_name_owner_changed_with_args(&[(0, "org.yeet.Shell")])
                .await
            else {
                tracing::warn!("failed to subscribe to NameOwnerChanged for org.yeet.Shell");
                return;
            };
            while let Some(sig) = stream.next().await {
                let Ok(args) = sig.args() else { continue };
                let new_owner = args.new_owner.as_ref().map(|s| s.as_str()).unwrap_or("");
                if new_owner.is_empty() {
                    connected.store(false, Ordering::SeqCst);
                    tracing::info!("GNOME Shell extension org.yeet.Shell disconnected");
                } else {
                    connected.store(true, Ordering::SeqCst);
                    tracing::info!(
                        "GNOME Shell extension org.yeet.Shell appeared (owner={new_owner}); syncing connector, reclaiming devices & refreshing facts"
                    );
                    if let Err(e) = proxy.set_connector(&connector).await {
                        let msg = e.to_string();
                        if !msg.contains("UnknownMethod") && !msg.contains("ServiceUnknown") && !msg.contains("NameHasNoOwner") {
                            tracing::warn!("set_connector after reconnect failed: {msg}");
                        }
                    }
                    match proxy.claim_devices(claim_window.0, claim_window.1).await {
                        Ok(names) => tracing::info!("reclaimed own virtual input devices: {names:?}"),
                        Err(e) => tracing::warn!("reclaim_devices after reconnect failed: {e}"),
                    }
                    match proxy.get_facts().await {
                        Ok(raw) => {
                            if let Ok(parsed) = serde_json::from_str::<ShellFacts>(&raw) {
                                *facts.write() = parsed;
                                let _ = events.send(json!({"event": "facts_changed"}));
                            }
                        }
                        Err(e) => {
                            let msg = e.to_string();
                            if msg.contains("ServiceUnknown") || msg.contains("NameHasNoOwner") {
                                connected.store(false, Ordering::SeqCst);
                            }
                            tracing::warn!("refresh get_facts after reconnect failed: {msg}");
                        }
                    }
                }
            }
        });
    }

    pub async fn set_connector(&self, connector: &str) -> Result<()> {
        match self.proxy.set_connector(connector).await {
            Ok(()) => Ok(()),
            Err(e) => {
                let msg = e.to_string();
                if msg.contains("UnknownMethod")
                    || msg.contains("ServiceUnknown")
                    || msg.contains("NameHasNoOwner")
                {
                    tracing::debug!("SetConnector not supported or shell absent ({msg}); ignoring");
                    Ok(())
                } else {
                    Err(e.into())
                }
            }
        }
    }
    pub async fn set_bar(&self, v: &Value) -> Result<()> {
        Ok(self.proxy.set_bar(&v.to_string()).await?)
    }
    pub async fn ask_approval(&self, id: &str, v: &Value) -> Result<()> {
        Ok(self.proxy.ask_approval(id, &v.to_string()).await?)
    }
    pub async fn cancel_approval(&self, id: &str) -> Result<()> {
        Ok(self.proxy.cancel_approval(id).await?)
    }
    pub async fn draw(&self, v: &Value) -> Result<()> {
        Ok(self.proxy.draw(&v.to_string()).await?)
    }
    pub async fn clear_drawings(&self) -> Result<()> {
        Ok(self.proxy.clear_drawings().await?)
    }
    pub async fn focus_window(&self, id: u64) -> Result<()> {
        Ok(self.proxy.focus_window(id).await?)
    }
    pub async fn move_to_monitor(&self, id: u64, connector: &str) -> Result<()> {
        Ok(self.proxy.move_to_monitor(id, connector).await?)
    }
    pub async fn maximize_window(&self, id: u64, on: bool) -> Result<()> {
        Ok(self.proxy.maximize_window(id, on).await?)
    }
    pub async fn tile_window(&self, id: u32, side: &str) -> Result<bool> {
        Ok(self.proxy.tile_window(id, side).await?)
    }
    pub async fn close_window(&self, id: u64) -> Result<()> {
        Ok(self.proxy.close_window(id).await?)
    }
    pub async fn claim_devices(&self, from_us: u64, to_us: u64) -> Result<Vec<String>> {
        Ok(self.proxy.claim_devices(from_us, to_us).await?)
    }
    pub async fn repaint(&self) -> Result<()> {
        Ok(self.proxy.repaint().await?)
    }
}

pub fn is_shell_absent(err: &anyhow::Error) -> bool {
    let s = err.to_string();
    s.contains("ServiceUnknown") || s.contains("NameHasNoOwner")
}

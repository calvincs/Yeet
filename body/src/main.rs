//! yeet-body: Yeet real-time desktop body daemon & kernel safety firewall.
//!
//! Usage:
//!   yeet-body [--mode mock|private|portal] [--socket PATH] [--connector NAME] [--size WxH] [--pos X,Y] [--no-extension]

mod firewall;
mod hands;
mod keymap;
#[cfg(feature = "portal")]
mod portal;
mod reflex;
mod screen;
mod server;
#[cfg(feature = "portal")]
mod shell;

use anyhow::{Result, bail};
use firewall::{Firewall, Rect, ShellFacts, WindowFact};
use hands::Hands;
use parking_lot::{Mutex, RwLock};
use reflex::{MockSink, Reflex};
use screen::Frame;
use server::{BodyState, JpegCache, ScreenBackend};
use std::path::PathBuf;
use std::sync::Arc;
use tokio::sync::broadcast;

fn default_socket() -> PathBuf {
    let rt = std::env::var("XDG_RUNTIME_DIR").unwrap_or_else(|_| "/tmp".into());
    PathBuf::from(rt).join("yeet/body.sock")
}

fn parse_size(s: &str) -> Result<(u32, u32)> {
    let (w, h) = s.split_once('x').ok_or_else(|| anyhow::anyhow!("expected WxH, got {s}"))?;
    Ok((w.parse()?, h.parse()?))
}

async fn serve_with_shutdown(sock: &std::path::Path, state: Arc<BodyState>) -> Result<()> {
    let shutdown = async {
        let ctrl_c = async {
            let _ = tokio::signal::ctrl_c().await;
        };
        #[cfg(unix)]
        let terminate = async {
            match tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate()) {
                Ok(mut sig) => {
                    sig.recv().await;
                }
                Err(_) => std::future::pending::<()>().await,
            }
        };
        #[cfg(not(unix))]
        let terminate = std::future::pending::<()>();
        tokio::select! {
            () = ctrl_c => tracing::info!("received SIGINT; halting hands and releasing input"),
            () = terminate => tracing::info!("received SIGTERM; halting hands and releasing input"),
        }
    };

    tokio::select! {
        res = server::serve(sock, state.clone()) => res,
        () = shutdown => {
            state.hands.stop();
            state.reflex.release_all();
            tokio::time::sleep(std::time::Duration::from_millis(30)).await;
            let _ = std::fs::remove_file(sock);
            Ok(())
        }
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let mut mode = "portal".to_string();
    let mut sock = default_socket();
    let mut connector = "HDMI-1".to_string();
    let mut width = 1920u32;
    let mut height = 1080u32;
    let mut pos_x = 0i32;
    let mut pos_y = 0i32;
    let mut no_extension = false;

    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--mode" => mode = args.next().ok_or_else(|| anyhow::anyhow!("--mode needs value"))?,
            "--socket" => sock = PathBuf::from(args.next().ok_or_else(|| anyhow::anyhow!("--socket needs value"))?),
            "--connector" => connector = args.next().ok_or_else(|| anyhow::anyhow!("--connector needs value"))?,
            "--size" => {
                let s = args.next().ok_or_else(|| anyhow::anyhow!("--size needs WxH"))?;
                (width, height) = parse_size(&s)?;
            }
            "--pos" => {
                let s = args.next().ok_or_else(|| anyhow::anyhow!("--pos needs X,Y"))?;
                let (x, y) = s.split_once(',').ok_or_else(|| anyhow::anyhow!("expected X,Y"))?;
                pos_x = x.parse()?;
                pos_y = y.parse()?;
            }
            "--no-extension" => no_extension = true,
            "-h" | "--help" => {
                eprintln!("yeet-body [--mode mock|private|portal] [--socket PATH] [--connector NAME] [--size WxH] [--pos X,Y] [--no-extension]");
                return Ok(());
            }
            other => bail!("unknown arg: {other}"),
        }
    }

    #[cfg(not(feature = "portal"))]
    let _ = (pos_x, pos_y);

    let monitor = Rect { x: 0.0, y: 0.0, w: f64::from(width), h: f64::from(height) };
    let hands = Hands::new();
    let firewall = Arc::new(Firewall::new(connector.clone(), monitor));
    let initial_facts = if mode == "mock" || no_extension {
        ShellFacts {
            windows: vec![WindowFact {
                id: 1,
                app_id: "mock.app".into(),
                title: "Mock Window".into(),
                monitor: connector.clone(),
                focused: true,
                rect: monitor,
                ..Default::default()
            }],
            monitors: vec![(connector.clone(), monitor)],
            ..Default::default()
        }
    } else {
        ShellFacts {
            monitors: vec![(connector.clone(), monitor)],
            ..Default::default()
        }
    };
    let facts = Arc::new(RwLock::new(initial_facts));
    let (events, _) = broadcast::channel(128);

    let keys_facts = facts.clone();
    let keys_conn = connector.clone();
    let keys_guard: reflex::KeysGuard = Arc::new(move || keys_facts.read().keys_allowed_on(&keys_conn));

    match mode.as_str() {
        "mock" => {
            let sink = Box::new(MockSink::new(Arc::new(Mutex::new(Vec::new()))));
            let reflex = Arc::new(Reflex::spawn(sink, hands.clone(), monitor, keys_guard));
            let screen = ScreenBackend::Mock(Arc::new(RwLock::new(Frame::solid(1, width, height, [36, 32, 28]))));
            let state = Arc::new(BodyState {
                hands,
                firewall,
                reflex,
                screen,
                facts,
                #[cfg(feature = "portal")]
                shell: None,
                events,
                jpeg_cache: JpegCache::default(),
            });
            serve_with_shutdown(&sock, state).await
        }
        #[cfg(feature = "portal")]
        "portal" | "private" => {
            let spec = portal::MonitorSpec { connector: connector.clone(), x: pos_x, y: pos_y, width, height };
            let session = if mode == "private" {
                #[cfg(feature = "mutter-direct")]
                {
                    portal::open_mutter_private(&spec).await?
                }
                #[cfg(not(feature = "mutter-direct"))]
                {
                    bail!("rebuild yeet-body with --features mutter-direct for --mode private");
                }
            } else {
                let state_home = std::env::var("XDG_STATE_HOME")
                    .map(PathBuf::from)
                    .unwrap_or_else(|_| PathBuf::from(std::env::var("HOME").unwrap_or_default()).join(".local/state"));
                portal::open_xdg_portal(&spec, Some(state_home.join("yeet/portal-restore-token"))).await?
            };

            let claim_window = session.claim_window;
            let fw_appr = firewall.clone();
            let shell = match shell::ShellLink::connect(
                hands.clone(),
                facts.clone(),
                events.clone(),
                Arc::new(move |id, yes| {
                    if yes {
                        let _ = fw_appr.approvals.lock().grant(id);
                    } else {
                        fw_appr.approvals.lock().deny(id);
                    }
                }),
            )
            .await
            {
                Ok(sh) => {
                    if let Err(e) = sh.set_connector(&connector).await {
                        tracing::warn!("failed to sync connector '{connector}' to GNOME Shell extension: {e}");
                    }
                    if let Ok(names) = sh.claim_devices(claim_window.0, claim_window.1).await {
                        tracing::info!("claimed own virtual input devices: {names:?}");
                    }
                    sh.spawn_owner_watcher(claim_window, connector.clone());
                    Some(Arc::new(sh))
                }
                Err(e) => {
                    tracing::warn!("GNOME Shell extension not connected ({e}); running without bar/facts");
                    None
                }
            };

            let reflex = Arc::new(Reflex::spawn(Box::new(session.eis), hands.clone(), monitor, keys_guard));
            let screen = ScreenBackend::Portal(Arc::new(session.capture));
            let state = Arc::new(BodyState {
                hands,
                firewall,
                reflex,
                screen,
                facts,
                shell,
                events,
                jpeg_cache: JpegCache::default(),
            });
            serve_with_shutdown(&sock, state).await
        }
        other => bail!("unsupported mode '{other}' (use mock, private, or portal)"),
    }
}

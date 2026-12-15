//! Native in-process Rust engine link (`saltmere-engine`).
//!
//! Runs the 30 Hz neural NPC simulation + System-1 GRU/Bridge + System-2 llama.cpp directly inside
//! this binary on dedicated background threads, communicating over `crossbeam_channel`: zero Python,
//! zero child processes, zero sockets, zero pipes.

use crate::protocol::{NetEvent, ServerMsg};
use bevy::prelude::*;
use crossbeam_channel::{Receiver, Sender, unbounded};
use saltmere_engine::game::engine::{
    NativeEngineConfig, NativeEngineHandle, discover_repo_root, spawn_native_engine,
};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex, OnceLock};
use std::thread;
use std::time::Instant;

/// Process-wide monotonic epoch so the engine thread and render loop share one clock.
static EPOCH: OnceLock<Instant> = OnceLock::new();

pub fn mono_ms() -> f64 {
    EPOCH.get_or_init(Instant::now).elapsed().as_secs_f64() * 1000.0
}

/// How to configure the native Rust engine.
#[derive(Debug, Clone)]
pub struct EngineConfig {
    /// `live` (native Rust GRU+Bridge S1 + llama.cpp GGUF S2) or `fast-mock`.
    pub backend: String,
    pub python: Option<PathBuf>,
    pub bridge_script: Option<PathBuf>,
    pub seed: Option<u64>,
    pub model: Option<String>,
    pub persona_bank: Option<String>,
    pub compile_decode: bool,
    pub verbose: bool,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            backend: "live".into(),
            python: None,
            bridge_script: None,
            seed: None,
            model: None,
            persona_bank: None,
            compile_decode: false,
            verbose: false,
        }
    }
}

/// Shared ownership of the in-process native engine handle so shutdown is idempotent across
/// `Drop`, `AppExit`, and the end of `main`.
#[derive(Default)]
pub struct EngineProcess {
    handle: Mutex<Option<NativeEngineHandle>>,
    shut_down: AtomicBool,
}

impl EngineProcess {
    pub fn pid(&self) -> Option<u32> {
        // In-process native engine (no child process).
        None
    }

    pub fn shutdown(&self) {
        if self.shut_down.swap(true, Ordering::SeqCst) {
            return;
        }
        if let Ok(mut g) = self.handle.lock() {
            if let Some(mut h) = g.take() {
                h.shutdown();
            }
        }
    }
}

#[derive(Resource)]
pub struct NetLink {
    pub rx: Receiver<NetEvent>,
    pub tx: Sender<String>,
    /// Short human label, e.g. `live native rust engine`.
    pub engine_label: String,
    pub connected: bool,
    pub last_error: String,
    #[allow(dead_code)]
    pub log_path: Option<PathBuf>,
    pub engine: Arc<EngineProcess>,
}

impl NetLink {
    /// Queue a JSON command to the native engine thread; returns immediately.
    pub fn send(&self, json: String) {
        if self.connected {
            let _ = self.tx.send(json);
        }
    }

    pub fn shutdown_engine(&self) {
        self.engine.shutdown();
    }
}

impl Drop for NetLink {
    fn drop(&mut self) {
        self.engine.shutdown();
    }
}

/// Bevy system: stop the native engine as soon as the app is asked to exit.
pub fn shutdown_engine_on_exit(mut exits: MessageReader<AppExit>, net: Option<Res<NetLink>>) {
    if exits.read().next().is_some() {
        if let Some(net) = net {
            net.shutdown_engine();
        }
    }
}

/// Parse one protocol line. Blank lines, unknown message types and garbage yield `None`.
pub fn parse_line(line: &str) -> Option<ServerMsg> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    match serde_json::from_str::<ServerMsg>(line) {
        Ok(ServerMsg::Unknown) => None,
        Ok(msg) => Some(msg),
        Err(e) => {
            eprintln!("[saltmere-net] ignoring unparsable engine line ({e}): {}", clip(line, 120));
            None
        }
    }
}

fn clip(s: &str, n: usize) -> String {
    if s.chars().count() <= n {
        s.to_string()
    } else {
        s.chars().take(n).collect::<String>() + "..."
    }
}

pub fn resolve_repo_root() -> Result<PathBuf, String> {
    if let Ok(exe) = std::env::current_exe() {
        if let Some(r) = discover_repo_root(&exe) {
            return Ok(r);
        }
    }
    let manifest = Path::new(env!("CARGO_MANIFEST_DIR"));
    if let Some(r) = discover_repo_root(manifest) {
        return Ok(r);
    }
    if let Ok(cwd) = std::env::current_dir() {
        if let Some(r) = discover_repo_root(&cwd) {
            return Ok(r);
        }
    }
    Err("could not locate game/assets/runtime/saltmere_canon.json in repo root".into())
}

/// Start the native in-process Rust engine and its protocol forwarder thread.
pub fn spawn_engine(cfg: EngineConfig) -> NetLink {
    let _ = mono_ms();
    let (in_tx, in_rx) = unbounded::<NetEvent>();
    let engine = Arc::new(EngineProcess::default());

    let repo_root = match resolve_repo_root() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[saltmere] ERROR: {e}");
            let _ = in_tx.send(NetEvent::Disconnected(e));
            let (dummy_tx, _) = unbounded();
            return NetLink {
                rx: in_rx,
                tx: dummy_tx,
                engine_label: format!("{} native rust engine", cfg.backend),
                connected: false,
                last_error: String::new(),
                log_path: None,
                engine,
            };
        }
    };

    let native_cfg = NativeEngineConfig {
        backend: cfg.backend.clone(),
        repo_root: repo_root.clone(),
        seed: cfg.seed.unwrap_or(42),
        model_path: cfg.model.as_deref().map(PathBuf::from),
        persona_bank_path: cfg.persona_bank.as_deref().map(PathBuf::from),
        style_alpha: 0.5,
    };

    println!(
        "[saltmere] engine: native Rust in-process (backend={}, root={})",
        native_cfg.backend,
        repo_root.display()
    );

    let handle = spawn_native_engine(native_cfg);
    let out_tx = handle.cmd_tx.clone();
    let msg_rx = handle.msg_rx.clone();
    *engine.handle.lock().expect("engine handle lock") = Some(handle);

    let fwd_engine = engine.clone();
    thread::Builder::new()
        .name("saltmere-engine-rx".into())
        .spawn(move || {
            let mut connected = false;
            while let Ok(val) = msg_rx.recv() {
                let recv_ms = mono_ms();
                match serde_json::from_value::<ServerMsg>(val) {
                    Ok(ServerMsg::Unknown) => {}
                    Ok(msg) => {
                        if !connected {
                            connected = true;
                            if in_tx.send(NetEvent::Connected).is_err() {
                                return;
                            }
                        }
                        if in_tx.send(NetEvent::Msg { msg, recv_ms }).is_err() {
                            return;
                        }
                    }
                    Err(e) => {
                        eprintln!("[saltmere-net] skipping invalid native message: {e}");
                    }
                }
            }
            if !fwd_engine.shut_down.load(Ordering::SeqCst) {
                let _ = in_tx.send(NetEvent::Disconnected("native engine thread stopped".into()));
            }
        })
        .expect("spawn native engine rx forwarder");

    NetLink {
        rx: in_rx,
        tx: out_tx,
        engine_label: format!("{} native rust engine", cfg.backend),
        connected: false,
        last_error: String::new(),
        log_path: None,
        engine,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn parse_line_skips_blank_unknown_and_garbage() {
        assert!(parse_line("").is_none());
        assert!(parse_line("   \n").is_none());
        assert!(parse_line("Loading checkpoint shards: 100%").is_none());
        assert!(parse_line(r#"{"type":"brand_new_event"}"#).is_none());
        assert!(matches!(
            parse_line("{\"type\":\"toast\",\"kind\":\"info\",\"text\":\"hi\"}\n"),
            Some(ServerMsg::Toast(_))
        ));
    }

    #[test]
    fn spawns_native_rust_fast_mock_engine_streams_frames_and_shuts_down_cleanly() {
        let mut link = spawn_engine(EngineConfig {
            backend: "fast-mock".into(),
            ..Default::default()
        });
        assert!(link.engine.pid().is_none(), "native engine runs in-process (no child process)");

        let deadline = Instant::now() + Duration::from_secs(10);
        let (mut got_connected, mut got_meta, mut got_state, mut got_beat) = (false, false, false, false);
        let mut first_beat: Option<String> = None;
        while Instant::now() < deadline && !(got_connected && got_meta && got_state && got_beat) {
            match link.rx.recv_timeout(Duration::from_millis(100)) {
                Ok(NetEvent::Connected) => {
                    got_connected = true;
                    link.connected = true;
                }
                Ok(NetEvent::Msg { msg: ServerMsg::WorldMeta(wm), recv_ms }) => {
                    assert!(got_connected && recv_ms >= 0.0);
                    assert_eq!(wm.layout.world_id, "saltmere_wharf");
                    got_meta = true;
                }
                Ok(NetEvent::Msg { msg: ServerMsg::State(f), .. }) => {
                    assert_eq!(f.npcs.len(), 16);
                    got_state = true;
                    match &first_beat {
                        None => {
                            first_beat = Some(f.beat.clone());
                            link.send(crate::protocol::cmd_shift_beat());
                        }
                        Some(b0) => got_beat |= &f.beat != b0,
                    }
                }
                Ok(NetEvent::Disconnected(e)) => panic!("native engine stopped unexpectedly: {e}"),
                _ => {}
            }
        }
        assert!(got_connected && got_meta && got_state && got_beat, "missing native frames");
        let t0 = Instant::now();
        drop(link);
        assert!(t0.elapsed() < Duration::from_secs(2));
    }
}

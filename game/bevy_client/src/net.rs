//! Native in-process Rust engine link (`nameless-engine`).
//!
//! Runs the 30 Hz neural NPC simulation + System-1 GRU/Bridge + System-2 llama.cpp directly inside
//! this binary on dedicated background threads, communicating over `crossbeam_channel`: zero Python,
//! zero child processes, zero sockets, zero pipes.

use crate::protocol::{NetEvent, ServerMsg};
use bevy::prelude::*;
use crossbeam_channel::{Receiver, Sender, unbounded};
use nameless_engine::game::engine::{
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
    /// World content directory (`--content-dir`, default `game/content`).
    pub content_dir: Option<PathBuf>,
    pub seed: Option<u64>,
    pub model: Option<String>,
    pub persona_bank: Option<String>,
    /// System-1 contract version (`auto` default: v3 when its checkpoint exists, else `v2`).
    pub s1_version: String,
    /// Explicit S1 checkpoint (`.onnx` / `.bin`).
    pub s1_model: Option<String>,
    /// OpenAI-compatible local endpoint for `--backend openai`.
    pub s2_endpoint: Option<String>,
    pub s2_model: Option<String>,
    /// llama.cpp / endpoint context cap.
    pub n_ctx: u32,
    /// S2 decoding overrides (`None` = engine defaults 0.65 / 0.90 / 1.12).
    pub s2_temperature: Option<f32>,
    pub s2_top_p: Option<f32>,
    pub s2_repeat_penalty: Option<f32>,
    /// Max anti-loop / contradiction retries per S2 turn (`None` = engine default 2).
    pub s2_retries: Option<u32>,
}

impl Default for EngineConfig {
    fn default() -> Self {
        Self {
            backend: "live".into(),
            content_dir: None,
            seed: None,
            model: None,
            persona_bank: None,
            s1_version: "auto".into(),
            s1_model: None,
            s2_endpoint: None,
            s2_model: None,
            n_ctx: 8192,
            s2_temperature: None,
            s2_top_p: None,
            s2_repeat_penalty: None,
            s2_retries: None,
        }
    }
}

/// Engine S2 options from the launcher config (CLI overrides on top of the engine defaults).
pub fn s2_options(cfg: &EngineConfig) -> nameless_engine::game::s2_worker::S2Options {
    let mut o = nameless_engine::game::s2_worker::S2Options {
        n_ctx: cfg.n_ctx,
        endpoint: cfg.s2_endpoint.clone(),
        endpoint_model: cfg.s2_model.clone().unwrap_or_else(|| "local-s2".into()),
        ..Default::default()
    };
    if let Some(t) = cfg.s2_temperature {
        o.sampling.temperature = t;
    }
    if let Some(p) = cfg.s2_top_p {
        o.sampling.top_p = p;
    }
    if let Some(r) = cfg.s2_repeat_penalty {
        o.sampling.repeat_penalty = r;
    }
    if let Some(n) = cfg.s2_retries {
        o.anti_loop_retries = n;
    }
    o
}

/// Shared ownership of the in-process native engine handle so shutdown is idempotent across
/// `Drop`, `AppExit`, and the end of `main`.
#[derive(Default)]
pub struct EngineProcess {
    handle: Mutex<Option<NativeEngineHandle>>,
    shut_down: AtomicBool,
}

impl EngineProcess {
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
#[cfg(test)]
pub fn parse_line(line: &str) -> Option<ServerMsg> {
    let line = line.trim();
    if line.is_empty() {
        return None;
    }
    match serde_json::from_str::<ServerMsg>(line) {
        Ok(ServerMsg::Unknown) => None,
        Ok(msg) => Some(msg),
        Err(e) => {
            eprintln!("[nameless-net] ignoring unparsable engine line ({e}): {}", clip(line, 120));
            None
        }
    }
}

#[cfg(test)]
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
    Err("could not locate game/content/world.json in a repo root".into())
}

/// `auto` (or anything unparsable) picks v3 when a v3 checkpoint is on disk, else frozen v2.
pub fn resolve_s1_version(requested: &str, repo_root: &Path) -> nameless_engine::contract::S1Version {
    use nameless_engine::contract::S1Version;
    let v = S1Version::parse(requested).unwrap_or_else(|| S1Version::auto_detect(repo_root));
    println!("[nameless] System-1 contract: {} (requested {requested})", v.as_str());
    v
}

/// Start the native in-process Rust engine and its protocol forwarder thread.
pub fn spawn_engine(cfg: EngineConfig) -> NetLink {
    let _ = mono_ms();
    let (in_tx, in_rx) = unbounded::<NetEvent>();
    let engine = Arc::new(EngineProcess::default());

    let repo_root = match resolve_repo_root() {
        Ok(r) => r,
        Err(e) => {
            eprintln!("[nameless] ERROR: {e}");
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
        content_dir: cfg.content_dir.clone(),
        seed: cfg.seed.unwrap_or(42),
        model_path: cfg.model.as_deref().map(PathBuf::from),
        persona_bank_path: cfg.persona_bank.as_deref().map(PathBuf::from),
        style_alpha: 0.5,
        s1_version: resolve_s1_version(&cfg.s1_version, &repo_root),
        s1_model_path: cfg.s1_model.as_deref().map(PathBuf::from),
        s2: s2_options(&cfg),
    };

    println!(
        "[nameless] engine: native Rust in-process (backend={}, root={})",
        native_cfg.backend,
        repo_root.display()
    );

    let handle = spawn_native_engine(native_cfg);
    let out_tx = handle.cmd_tx.clone();
    let msg_rx = handle.msg_rx.clone();
    *engine.handle.lock().expect("engine handle lock") = Some(handle);

    let fwd_engine = engine.clone();
    thread::Builder::new()
        .name("nameless-engine-rx".into())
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
                        eprintln!("[nameless-net] skipping invalid native message: {e}");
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
        let deadline = Instant::now() + Duration::from_secs(10);
        let (mut got_connected, mut got_meta, mut got_state, mut got_beat, mut got_zone) =
            (false, false, false, false, false);
        let mut first_beat: Option<String> = None;
        while Instant::now() < deadline && !(got_connected && got_meta && got_state && got_beat && got_zone) {
            match link.rx.recv_timeout(Duration::from_millis(100)) {
                Ok(NetEvent::Connected) => {
                    got_connected = true;
                    link.connected = true;
                }
                Ok(NetEvent::Msg { msg: ServerMsg::WorldMeta(wm), recv_ms }) => {
                    assert!(got_connected && recv_ms >= 0.0);
                    assert_eq!(wm.layout.world_id, "oakwood_village");
                    got_meta = true;
                }
                Ok(NetEvent::Msg { msg: ServerMsg::ZoneChange(z), .. }) => {
                    assert_eq!((z.zone.as_str(), z.zone_id.as_str(), z.banner.as_str()), ("town_safe", "oakwood_village", "OAKWOOD VILLAGE"));
                    got_zone = true;
                }
                Ok(NetEvent::Msg { msg: ServerMsg::State(f), .. }) => {
                    assert_eq!(f.npcs.len(), 11);
                    assert_eq!(f.rpg.zone_id, "oakwood_village");
                    assert_eq!(f.rpg.zone_name, "Oakwood Village");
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
        assert!(got_connected && got_meta && got_state && got_beat && got_zone, "missing native frames");
        let t0 = Instant::now();
        drop(link);
        assert!(t0.elapsed() < Duration::from_secs(2));
    }
}

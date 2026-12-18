//! Live replay of the WP2.7 regression transcript (Wenna Thorne x3, Brannoc Tull x4) through the
//! real engine + an OpenAI-compatible S2 endpoint (`game/run_game.sh --local` / llama-server).
//!
//! ```text
//! S2_DUMP_DIR=/tmp/dump cargo run --release --example replay_transcript -- \
//!     [--endpoint http://127.0.0.1:8080/v1] [--gap-steps 90] [--json out.json] [--backend openai|fast-mock]
//! ```
//! `S2_DUMP_DIR` (optional) captures every raw request/response body. Prints one line per turn:
//! spoken text, `game_action`, patience/stress deltas and wall-clock latency.

use nameless_engine::contract::S1Version;
use nameless_engine::game::engine::{NativeEngineConfig, GameEngine};
use nameless_engine::game::s2_worker::S2Options;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::time::{Duration, Instant};

const TURNS: [(&str, &str); 7] = [
    ("oak_m_cassius", "what are you doing"),
    ("oak_m_cassius", "what do you sell"),
    ("oak_m_cassius", "nice"),
    ("oak_c_tobin", "hi"),
    ("oak_c_tobin", "who are you"),
    ("oak_c_tobin", "what do you do"),
    ("oak_c_tobin", "fuck you"),
];

fn arg(name: &str) -> Option<String> {
    let a: Vec<String> = std::env::args().collect();
    a.iter().position(|x| x == name).and_then(|i| a.get(i + 1).cloned())
}

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..").canonicalize().unwrap()
}

fn internal(eng: &GameEngine, nid: &str) -> (f32, f32, f32) {
    let ag = &eng.built.agents[nid];
    (ag.internal.patience, ag.internal.stress, ag.rel_player().trust)
}

fn main() {
    let backend = arg("--backend").unwrap_or_else(|| "openai".into());
    let endpoint = arg("--endpoint").unwrap_or_else(|| "http://127.0.0.1:8080/v1".into());
    let gap_steps: usize = arg("--gap-steps").and_then(|s| s.parse().ok()).unwrap_or(90);
    let root = repo_root();
    let mut eng = GameEngine::new(NativeEngineConfig {
        backend: backend.clone(),
        repo_root: root.clone(),
        seed: 42,
        s1_version: S1Version::auto_detect(&root),
        s2: S2Options {
            endpoint: Some(endpoint),
            endpoint_model: "qwen35_4b_rpg_dpo_cal065_q4km".into(),
            ..Default::default()
        },
        ..Default::default()
    })
    .expect("engine init");
    eprintln!("S1 {} | S2 {}", eng.s1_label, eng.s2_worker.load_status);
    // Let the harbor come alive for a few seconds (ambient barks/social pairs start) like a real session.
    for _ in 0..240 {
        eng.step_once();
    }
    let mut rows = Vec::new();
    for (i, (npc, text)) in TURNS.iter().enumerate() {
        let p = eng.built.world.bodies[*npc].pos();
        {
            let pb = eng.built.world.bodies.get_mut("player").unwrap();
            pb.x = p[0] - 1.2;
            pb.y = p[1];
            pb.facing = 0.0; // facing the NPC (+x), like a player who walked up to talk
            pb.cmd_facing = 0.0;
        }
        let (p0, s0, t0r) = internal(&eng, npc);
        eng.outbox.clear();
        let t0 = Instant::now();
        eng.handle_command(&json!({"type": "chat", "text": text, "target_npc_id": npc}));
        let mut got: Option<Value> = None;
        // Real-time 30 Hz pacing (the live client's rate) so mood recovery and turn TTLs match play.
        for _ in 0..(30 * 40) {
            std::thread::sleep(Duration::from_millis(33));
            eng.step_once();
            for ev in eng.outbox.drain(..) {
                if ev["type"] == "speech" && ev["npc_id"] == *npc && ev["ambient"] == false {
                    got = Some(ev);
                }
            }
            if got.is_some() {
                break;
            }
        }
        let ms = t0.elapsed().as_secs_f64() * 1000.0;
        let (p1, s1, t1r) = internal(&eng, npc);
        let ev = got.unwrap_or_else(|| json!({"text": "<no reply>", "game_action": {"cmd": "?"}}));
        let say = ev["text"].as_str().unwrap_or("").to_string();
        let cmd = ev["game_action"]["cmd"].as_str().unwrap_or("none").to_string();
        let name = eng.built.cards_by_npc[*npc].name.clone();
        println!(
            "T{} {name:<14} | Kael: {text:<20} -> \"{say}\" [{cmd}] | patience {p0:.2}->{p1:.2} stress {s0:.2}->{s1:.2} trust {t0r:+.2}->{t1r:+.2} | {ms:.0} ms",
            i + 1
        );
        rows.push(json!({
            "turn": i + 1, "npc": npc, "name": name, "heard": text, "say": say, "cmd": cmd,
            "thought": ev["thought"], "patience": [p0, p1], "stress": [s0, s1], "trust": [t0r, t1r], "ms": ms,
        }));
        // Typing gap: the world keeps running (ambient chatter) between Kael's lines.
        for _ in 0..gap_steps {
            eng.step_once();
        }
    }
    let d = &eng.rpg.diag;
    eprintln!(
        "diag: talk_without_action={} talk_retries={} anti_loop_retries={} actions_applied={} actions_rejected={} | S2 EMA {:.0} ms over {} calls",
        d.talk_without_action, d.talk_retries, d.anti_loop_retries, d.actions_applied, d.actions_rejected, eng.s2_worker.s2_ms_ema, eng.s2_worker.s2_calls
    );
    if let Some(out) = arg("--json") {
        std::fs::write(&out, serde_json::to_string_pretty(&json!({"backend": backend, "turns": rows})).unwrap()).unwrap();
        eprintln!("wrote {out}");
    }
}

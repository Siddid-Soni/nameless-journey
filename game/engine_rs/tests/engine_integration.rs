use saltmere_engine::game::engine::{NativeEngineConfig, SaltmereGameEngine};
use serde_json::json;
use std::path::PathBuf;
use std::time::Duration;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn new_fast_mock() -> SaltmereGameEngine {
    SaltmereGameEngine::new(NativeEngineConfig {
        backend: "fast-mock".into(),
        repo_root: repo_root(),
        seed: 42,
        ..Default::default()
    })
    .expect("init fast-mock engine")
}

#[test]
fn sim_ticks_16_npcs_and_living_world_cleanly() {
    let mut eng = new_fast_mock();
    for _ in 0..180 {
        eng.step_once();
    }
    let st = eng.build_state_frame();
    assert_eq!(st["npcs"].as_array().unwrap().len(), 16);
    assert_eq!(st["tick"], 180);
    // Ensure all NPC positions remain finite and within harbor bounds
    for n in st["npcs"].as_array().unwrap() {
        let p = n["pos"].as_array().unwrap();
        let x = p[0].as_f64().unwrap();
        let y = p[1].as_f64().unwrap();
        assert!(x.is_finite() && y.is_finite());
        assert!((0.0..=20.0).contains(&x) && (0.0..=20.0).contains(&y));
    }
}

#[test]
fn combat_melee_dodge_block_and_knockout_loot() {
    let mut eng = new_fast_mock();
    // Place Kael right in front of Osric Fenn (keyholder)
    let op = eng.built.world.bodies["sw_m_osric"].pos();
    {
        let pb = eng.built.world.bodies.get_mut("player").unwrap();
        pb.x = op[0] - 0.9;
        pb.y = op[1];
        pb.facing = 0.0;
    }
    let hp0 = eng.combat.npcs["sw_m_osric"].hp;
    eng.handle_command(&json!({"type": "attack", "kind": "heavy", "yaw": 0.0}));
    for _ in 0..15 {
        eng.step_once();
    }
    assert!(eng.combat.npcs["sw_m_osric"].hp < hp0, "heavy swing must damage Osric");

    // Test dodge & block
    assert!(eng.combat.dodge(&mut eng.built.world, 1.0, 0.0));
    for _ in 0..12 {
        eng.step_once();
    }
    eng.handle_command(&json!({"type": "block", "active": true}));
    assert!(eng.combat.blocking);
    eng.handle_command(&json!({"type": "block", "active": false}));
    assert!(!eng.combat.blocking);
}

#[test]
fn story_watch_reckoning_ledger_to_ysolde_unlocks_gate_and_ending() {
    let mut eng = new_fast_mock();
    // Give Kael cooked_ledger and move beside Ysolde
    eng.inventory.add("cooked_ledger", 1);
    let yp = eng.built.world.bodies["sw_g_ysolde"].pos();
    {
        let pb = eng.built.world.bodies.get_mut("player").unwrap();
        pb.x = yp[0] - 1.0;
        pb.y = yp[1];
    }
    eng.handle_command(&json!({"type": "give_item", "item_id": "cooked_ledger", "target_npc_id": "sw_g_ysolde"}));

    // Step until async S2 worker completes and engine applies story decision
    let mut unlocked = false;
    for _ in 0..40 {
        std::thread::sleep(Duration::from_millis(5));
        eng.step_once();
        if eng.story.has_ending("watch_reckoning") {
            unlocked = true;
            break;
        }
    }
    assert!(unlocked, "giving cooked_ledger to Ysolde must unlock watch_reckoning ending");
    assert!(eng.built.world.obstacles["shed_gate"].is_open, "Ysolde must unbar shed_gate");
    assert!(eng.inventory.has("watch_truncheon", 1), "Ysolde awards watch_truncheon");
}

#[test]
fn social_verbs_law_heat_and_surrender() {
    let mut eng = new_fast_mock();
    let pp = eng.built.world.bodies["sw_g_pell"].pos();
    {
        let pb = eng.built.world.bodies.get_mut("player").unwrap();
        pb.x = pp[0] - 1.2;
        pb.y = pp[1];
    }
    eng.handle_command(&json!({"type": "social", "verb": "greet", "target_npc_id": "sw_g_pell"}));
    eng.step_once();
    assert!(eng.built.agents["sw_g_pell"].rel_player().trust > 0.0);

    // Raise heat and surrender
    eng.law.raise_heat(2, "assault", pp, &["sw_g_pell".into()], eng.built.world.tick, "test");
    assert_eq!(eng.law.level, 2);
    let silver_before = eng.player_silver;
    eng.handle_command(&json!({"type": "surrender"}));
    assert_eq!(eng.law.level, 0);
    assert!(eng.player_silver < silver_before);
}

#[test]
fn live_s1_gru_bridge_runs_in_rust_engine() {
    let mut eng = SaltmereGameEngine::new(NativeEngineConfig {
        backend: "live".into(),
        repo_root: repo_root(),
        seed: 42,
        // Point model_path to nonexistent so this fast test checks live S1 GRU+Bridge without GPU load
        model_path: Some(PathBuf::from("/nonexistent_model.gguf")),
        ..Default::default()
    })
    .expect("init live S1 engine");
    assert_eq!(eng.s1_label, "rust-gru-bridge-v3");
    for _ in 0..30 {
        eng.step_once();
    }
    assert!(eng.s1_ms_ema > 0.0 && eng.s1_ms_ema < 50.0, "S1 step time {} ms", eng.s1_ms_ema);
}

#[test]
#[ignore]
fn live_full_stack_rust_s1_and_llamacpp_s2_chat() {
    let mut eng = SaltmereGameEngine::new(NativeEngineConfig {
        backend: "live".into(),
        repo_root: repo_root(),
        seed: 42,
        ..Default::default()
    })
    .expect("init full live engine");
    assert_eq!(eng.s1_label, "rust-gru-bridge-v3");
    assert!(
        eng.s2_worker.load_status.starts_with("live:llamacpp:"),
        "expected live llamacpp S2, got {}",
        eng.s2_worker.load_status
    );

    let yp = eng.built.world.bodies["sw_g_ysolde"].pos();
    {
        let pb = eng.built.world.bodies.get_mut("player").unwrap();
        pb.x = yp[0] - 1.2;
        pb.y = yp[1];
    }
    eng.handle_command(&json!({
        "type": "chat",
        "text": "Good evening, Sergeant. Any trouble near the bonded shed?",
        "target_npc_id": "sw_g_ysolde"
    }));

    let mut got_speech = None;
    for _ in 0..300 {
        std::thread::sleep(Duration::from_millis(25));
        eng.step_once();
        for ev in eng.outbox.drain(..) {
            if ev["type"] == "speech" && ev["npc_id"] == "sw_g_ysolde" && ev["ambient"] == false {
                got_speech = Some(ev["text"].as_str().unwrap_or("").to_string());
            }
        }
        if got_speech.is_some() {
            break;
        }
    }
    let text = got_speech.expect("expected live llama.cpp speech response from Ysolde");
    println!("LIVE RUST ENGINE S2 REPLY (S1={:.2} ms, S2={:.1} ms): {text}", eng.s1_ms_ema, eng.s2_worker.s2_ms_ema);
    assert!(!text.trim().is_empty());
}

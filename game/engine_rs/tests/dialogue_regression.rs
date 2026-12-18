//! Regression tests for the WP2.7 live-dialogue collapse (original harbor transcript, now replayed on the data-driven cast):
//! `"none"` always legal + in the GBNF, generous verbs gated by the turn, rolling L3
//! `recent_dialogue`, insult -> patience/stress/trust hit, ambient chatter isolated from active
//! 1-on-1 talks, L0/L1/L2 byte invariance, and the anti-loop retry against a mock endpoint.

use nameless_engine::game::engine::{NativeEngineConfig, GameEngine};
use nameless_engine::game::s2_worker::S2Options;
use nameless_engine::ml::openai_rt::{Sampling, build_compact_gbnf};
use serde_json::{Value, json};
use std::collections::HashSet;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};
use std::time::Duration;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn engine_with(backend: &str, s2: S2Options) -> GameEngine {
    GameEngine::new(NativeEngineConfig { backend: backend.into(), repo_root: repo_root(), seed: 42, s2, ..Default::default() }).expect("engine")
}

fn mock() -> GameEngine {
    engine_with("fast-mock", S2Options::default())
}

/// Put Kael 1.2 m from `nid`, facing it.
fn stand_by(eng: &mut GameEngine, nid: &str) {
    let p = eng.built.world.bodies[nid].pos();
    let target = eng.built.nav.nearest_walkable([p[0] - 1.2, p[1]]);
    let pb = eng.built.world.bodies.get_mut("player").unwrap();
    pb.x = target[0];
    pb.y = target[1];
    let f = (p[1] - target[1]).atan2(p[0] - target[0]);
    pb.facing = f;
    pb.cmd_facing = f;
}

/// Send one chat line and pump until `nid` answers (non-ambient speech).
fn say(eng: &mut GameEngine, nid: &str, text: &str) -> Value {
    stand_by(eng, nid);
    eng.outbox.clear();
    eng.handle_command(&json!({"type": "chat", "text": text, "target_npc_id": nid}));
    for _ in 0..1500 {
        eng.step_once();
        stand_by(eng, nid);
        if let Some(m) = eng.outbox.drain(..).find(|m| m["type"] == "speech" && m["npc_id"] == nid && m["ambient"] == false) {
            return m;
        }
        std::thread::sleep(Duration::from_millis(2));
    }
    panic!("{nid} never answered {text:?}");
}

#[test]
fn none_is_always_legal_and_in_the_gbnf() {
    let mut eng = mock();
    for _ in 0..20 {
        eng.step_once();
    }
    for nid in eng.built.cast.clone() {
        let nid = nid.as_str();
        stand_by(&mut eng, nid);
        let legal = eng.live_legal_game_actions(nid);
        assert_eq!(legal.first().map(String::as_str), Some("none"), "{nid}: {legal:?}");
        let refs: Vec<&str> = legal.iter().map(String::as_str).collect();
        let g = build_compact_gbnf(&refs, &["converse"]);
        let cmd_rule = g.lines().find(|l| l.starts_with("cmd ::= ")).unwrap();
        assert!(cmd_rule.starts_with(r#"cmd ::= "\"none\"""#), "{nid}: {cmd_rule}");
    }
    // Even with nothing legal the grammar still admits "none".
    assert!(build_compact_gbnf(&[], &[]).contains(r#"cmd ::= "\"none\"""#));
}

#[test]
fn generous_verbs_withheld_on_stranger_greetings_and_insults() {
    let mut eng = mock();
    for _ in 0..10 {
        eng.step_once();
    }
    for (nid, line) in [("oak_c_tobin", "hi"), ("oak_c_tobin", "who are you"), ("oak_m_cassius", "what are you doing"), ("oak_m_cassius", "nice")] {
        stand_by(&mut eng, nid);
        eng.handle_command(&json!({"type": "chat", "text": line, "target_npc_id": nid}));
        let legal = eng.live_legal_game_actions(nid);
        for v in ["offer_favor", "give_reward", "report_crime", "close_shop", "shove_or_brawl"] {
            assert!(!legal.contains(&v.to_string()), "{nid} {line:?}: {v} must be withheld, got {legal:?}");
        }
        let (pb, _) = eng.build_s2_prompt(nid, line).unwrap();
        assert!(pb.l3_private_tail.contains("cmd=none, no deal or favor"), "{nid}: neutral cue missing\n{}", pb.l3_private_tail);
        for _ in 0..400 {
            eng.step_once(); // let the turn expire and the mock reply land
        }
    }
    // Cassius is a merchant: "what do you sell" opens the trade path, never a free favor.
    stand_by(&mut eng, "oak_m_cassius");
    eng.handle_command(&json!({"type": "chat", "text": "what do you sell", "target_npc_id": "oak_m_cassius"}));
    let legal = eng.live_legal_game_actions("oak_m_cassius");
    assert!(legal.contains(&"open_trade".to_string()) && !legal.contains(&"offer_favor".to_string()), "{legal:?}");
    for _ in 0..400 {
        eng.step_once();
    }
    // Insult: even a familiar NPC with a reward pouch exposes no generous verb.
    eng.built.agents.get_mut("oak_m_tilda").unwrap().relationships.get_mut("player").unwrap().trust = 0.6;
    stand_by(&mut eng, "oak_m_tilda");
    eng.handle_command(&json!({"type": "chat", "text": "fuck you", "target_npc_id": "oak_m_tilda"}));
    let legal = eng.live_legal_game_actions("oak_m_tilda");
    assert!(!legal.contains(&"give_reward".to_string()) && !legal.contains(&"offer_favor".to_string()) && !legal.contains(&"open_trade".to_string()), "{legal:?}");
    assert!(legal.contains(&"refuse_service".to_string()), "a merchant can refuse an insulting customer: {legal:?}");
}

#[test]
fn multi_turn_l3_grows_insult_hits_mood_and_prefix_stays_invariant() {
    let mut eng = mock();
    for _ in 0..10 {
        eng.step_once();
    }
    let nid = "oak_c_tobin";
    let mut l0 = HashSet::new();
    let mut l2 = HashSet::new();
    let (p0, s0, t0) = {
        let a = &eng.built.agents[nid];
        (a.internal.patience, a.internal.stress, a.rel_player().trust)
    };
    for (i, line) in ["hi", "who are you", "what do you do"].iter().enumerate() {
        say(&mut eng, nid, line);
        let hist = &eng.s2_worker.recent_dialogue[nid];
        assert_eq!(hist.len(), i + 1, "recent_dialogue must grow every turn");
        let (pb, _) = eng.build_s2_prompt(nid, "").unwrap();
        assert!(pb.l3_private_tail.contains(&format!("Turn {} | Them: \"{line}\"", i + 1)), "{}", pb.l3_private_tail);
        for blk in [&pb.l0_global, &pb.l1_shared_scene, &pb.l2_archetype] {
            assert!(!blk.contains("| Them: ") && !blk.contains(&format!("\"{line}\"")), "dialogue leaked above L3");
        }
        l0.insert(pb.l0_global.clone());
        l2.insert(pb.l2_archetype.clone());
    }
    assert_eq!((l0.len(), l2.len()), (1, 1), "L0/L2 byte-identical across turns");
    // Heard is always the last line of L3 (the model answers Kael, not ambient text).
    let (pb, _) = eng.build_s2_prompt(nid, "what do you do").unwrap();
    assert!(pb.l3_private_tail.trim_end().lines().last().unwrap().starts_with("heard: "), "{}", pb.l3_private_tail);

    stand_by(&mut eng, nid);
    eng.handle_command(&json!({"type": "chat", "text": "fuck you", "target_npc_id": nid}));
    let a = &eng.built.agents[nid];
    assert!(a.internal.patience <= p0 - 0.25, "patience {} -> {}", p0, a.internal.patience);
    assert!(a.internal.stress >= s0 + 0.1, "stress {} -> {}", s0, a.internal.stress);
    assert!(a.rel_player().trust < t0, "trust hit");
    let (pb, legal) = eng.build_s2_prompt(nid, "fuck you").unwrap();
    assert!(pb.l3_private_tail.contains("insulted you to your face"), "{}", pb.l3_private_tail);
    assert!(!legal.contains(&"offer_favor".to_string()));
    assert!(legal.contains(&"shove_or_brawl".to_string()), "the brawling woodcutter may escalate: {legal:?}");
    assert!(pb.l3_private_tail.contains("heard: Stranger says: \"fuck you\""), "an unmet NPC does not know Kael's name");
    // Asking the same thing twice costs patience too.
    let p_before = eng.built.agents[nid].internal.patience;
    for _ in 0..400 {
        eng.step_once();
    }
    let p_mid = eng.built.agents[nid].internal.patience;
    say(&mut eng, nid, "what do you do");
    assert!(eng.built.agents[nid].internal.patience < p_mid - 0.05, "repeat question: {p_before} / {p_mid} -> {}", eng.built.agents[nid].internal.patience);
}

#[test]
fn ambient_chatter_does_not_leak_into_an_active_one_on_one() {
    let mut eng = mock();
    for _ in 0..10 {
        eng.step_once();
    }
    let nid = "oak_c_tobin";
    stand_by(&mut eng, nid);
    let t = eng.built.world.tick;
    let q = eng.social.overheard.entry(nid.to_string()).or_default();
    q.push_back((t, "oak_g_mira".into(), "Rules are rules, eh? Unless somebody else pays.".into()));
    // Not talking to Kael: background chatter is part of the NPC's world.
    let (idle, _) = eng.build_s2_prompt(nid, "").unwrap();
    assert!(idle.l3_private_tail.contains("You overheard Mira"), "{}", idle.l3_private_tail);
    // Mid-conversation: filtered out; Mira's words cannot hijack a reply to "hi".
    eng.handle_command(&json!({"type": "chat", "text": "hi", "target_npc_id": nid}));
    let (talk, _) = eng.build_s2_prompt(nid, "hi").unwrap();
    assert!(!talk.l3_private_tail.contains("Rules are rules") && !talk.l3_private_tail.contains("You overheard"), "{}", talk.l3_private_tail);
    assert!(!talk.l3_private_tail.contains("Overhearing you now:"), "bystander names are not repeated in the story block");
    assert!(talk.l3_private_tail.contains("intent_options: ") && talk.l3_private_tail.contains("converse"), "an addressed NPC can always converse");
    // Tier-4 emergencies still get through.
    let q = eng.social.overheard.get_mut(nid).unwrap();
    q.push_back((eng.built.world.tick, "oak_m_cassius".into(), "Stop, thief! He stole my purse!".into()));
    let (emerg, _) = eng.build_s2_prompt(nid, "hi").unwrap();
    assert!(emerg.l3_private_tail.contains("Stop, thief!"), "{}", emerg.l3_private_tail);
    // KV invariance: L0/L1 identical for the talking NPC and an idle one, L2 within archetype.
    let (other, _) = eng.build_s2_prompt("oak_c_bertram", "").unwrap();
    assert_eq!(talk.l0_global, other.l0_global);
    assert_eq!(talk.l1_shared_scene, other.l1_shared_scene);
    assert_eq!(talk.l2_archetype, other.l2_archetype);
}

// ---------------------------------------------------------------------------------------------
// Anti-loop retry against a local mock OpenAI-compatible endpoint
// ---------------------------------------------------------------------------------------------

fn reply_json(say: &str, cmd: &str) -> String {
    json!({
        "reasoning": "I keep it short.",
        "mode": "speak",
        "intent": "converse",
        "stance": {"fear": 0.1, "trust": 0.3, "urgency": 0.2, "aggression": 0.2},
        "target_id": "player",
        "game_action": {"cmd": cmd, "target": if cmd == "none" { "" } else { "player" }, "value": 0.0},
        "say": say,
    })
    .to_string()
}

/// Serves `replies` in order (one per connection) and records every request body.
fn mock_endpoint(replies: Vec<String>) -> (u16, Arc<Mutex<Vec<Value>>>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let seen_bg = seen.clone();
    let h = std::thread::spawn(move || {
        for content in replies {
            let (mut sock, _) = listener.accept().unwrap();
            let mut got = Vec::new();
            let mut buf = vec![0u8; 65536];
            loop {
                let n = sock.read(&mut buf).unwrap();
                got.extend_from_slice(&buf[..n]);
                if let Some(p) = got.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&got[..p]).to_string();
                    let cl: usize = head.lines().find_map(|l| l.strip_prefix("Content-Length: ").map(|v| v.trim().parse().unwrap())).unwrap();
                    if got.len() >= p + 4 + cl {
                        seen_bg.lock().unwrap().push(serde_json::from_slice(&got[p + 4..p + 4 + cl]).unwrap());
                        break;
                    }
                }
            }
            let body = json!({"choices": [{"message": {"content": content}, "finish_reason": "stop"}]}).to_string();
            let resp = format!("HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{body}", body.len());
            sock.write_all(resp.as_bytes()).unwrap();
        }
    });
    (port, seen, h)
}

#[test]
fn dedup_retry_recovers_from_a_duplicate_line_with_ephemeral_l3_note() {
    let dup = "Storms hit hard; I need grain for the crew now.";
    let (port, seen, server) = mock_endpoint(vec![
        reply_json(dup, "none"),                                  // turn 1
        reply_json(dup, "none"),                                  // turn 2: verbatim lockup
        reply_json("Who's asking? Brannoc. I run the hook-gangs.", "none"), // retry 1
    ]);
    let mut eng = engine_with(
        "openai",
        S2Options { endpoint: Some(format!("http://127.0.0.1:{port}/v1")), endpoint_model: "mock".into(), ..Default::default() },
    );
    assert_eq!(eng.s2_worker.active_backend, "openai");
    let nid = "oak_c_tobin";
    assert_eq!(say(&mut eng, nid, "hi")["text"], dup);
    let second = say(&mut eng, nid, "who are you");
    assert_eq!(second["text"], "Who's asking? Brannoc. I run the hook-gangs.", "the retry replaces the duplicate");
    server.join().unwrap();
    assert_eq!(eng.rpg.diag.anti_loop_retries, 1);

    let reqs = seen.lock().unwrap().clone();
    assert_eq!(reqs.len(), 3);
    let temp = |r: &Value| r["temperature"].as_f64().unwrap();
    assert!((temp(&reqs[0]) - Sampling::default().temperature as f64).abs() < 1e-6, "interactive default temperature");
    assert!((temp(&reqs[2]) - temp(&reqs[1]) - 0.15).abs() < 1e-4, "retry bumps temperature by 0.15");
    assert!((reqs[1]["repeat_penalty"].as_f64().unwrap() - 1.12).abs() < 1e-6);
    let user = |r: &Value| r["messages"][1]["content"].as_str().unwrap().to_string();
    let (u1, u2) = (user(&reqs[1]), user(&reqs[2]));
    assert!(!u1.contains("retry_note") && u2.contains("retry_note"), "note only on the retry");
    // The note lives strictly inside L3 and before `heard:`; L0 + L1/L2 prefix are byte-identical.
    assert_eq!(reqs[1]["messages"][0], reqs[2]["messages"][0], "L0 unchanged");
    let l3 = |u: &str| u.find("[L3_PRIVATE_TAIL]").unwrap();
    assert_eq!(&u1[..l3(&u1)], &u2[..l3(&u2)], "L1/L2 prefix unchanged by the retry");
    assert!(u2.find("retry_note").unwrap() > l3(&u2) && u2.find("retry_note").unwrap() < u2.rfind("heard: ").unwrap());
    // Ephemeral: the note never reaches recent_dialogue or the next prompt.
    let hist = &eng.s2_worker.recent_dialogue[nid];
    assert_eq!(hist.len(), 2);
    assert!(hist.iter().all(|(t, m)| !t.contains("retry_note") && !m.contains("retry_note")));
    let (pb, _) = eng.build_s2_prompt(nid, "").unwrap();
    assert!(!pb.l3_private_tail.contains("retry_note"));
}

#[test]
fn contradiction_retry_rejects_free_giveaway_with_open_trade() {
    let (port, seen, server) = mock_endpoint(vec![
        reply_json("I'll give you a herring for free, no chit needed! Come quick!", "open_trade"),
        reply_json("Herring's two silver, love. Have a look.", "open_trade"),
    ]);
    let mut eng = engine_with(
        "openai",
        S2Options { endpoint: Some(format!("http://127.0.0.1:{port}/v1")), endpoint_model: "mock".into(), ..Default::default() },
    );
    let sp = say(&mut eng, "oak_m_cassius", "what do you sell");
    server.join().unwrap();
    assert_eq!(sp["text"], "Herring's two silver, love. Have a look.");
    assert_eq!(sp["game_action"]["cmd"], "open_trade");
    assert_eq!(seen.lock().unwrap().len(), 2);
    assert_eq!(eng.rpg.diag.anti_loop_retries, 1);
}

#[test]
fn engine_l0_is_byte_identical_to_the_trained_rpg_v3_prompt() {
    let data = repo_root().join("data/s2_rpg_dpo_train.jsonl");
    let Ok(text) = std::fs::read_to_string(&data) else {
        eprintln!("skip: {} not present", data.display());
        return;
    };
    let row: Value = serde_json::from_str(text.lines().next().unwrap()).unwrap();
    let trained = row["prompt"][0]["content"].as_str().unwrap();
    assert_eq!(nameless_engine::sim::prompt::LEAN_L0_V3, trained, "engine L0 drifted from the checkpoint's training prompt");
    assert!(trained.contains("for casual banter, refusals where no verb fits"), "the none-clause is the point");
}

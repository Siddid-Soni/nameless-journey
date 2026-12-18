//! Cross-language contract emission + validation.
//!
//! Regenerates `contracts/s1_v3_rpg_contract.json` and `contracts/s1_v3_parity_fixture.json` from
//! the Rust source of truth and fails on drift. Files are (re)written when missing or when
//! `NPC_BENCH_REGEN_CONTRACTS=1`.

use nameless_engine::contract::{
    self, ActivityKind, COND_DIM_V3, CONTRACT_VERSION, OBS_DIM_V3, build_contract_json, contract_path, parity_fixture_path,
    write_json_file,
};
use nameless_engine::content::Content;
use nameless_engine::game::world_builder::build_zone_world;
use nameless_engine::sim::obs_encoder_v3::{ObsGathererV3, ObsInputsV3, V3Extras, encode_obs_v2_from_inputs, encode_obs_v3};
use serde_json::{Value, json};
use std::collections::HashMap;


fn regen() -> bool {
    std::env::var("NPC_BENCH_REGEN_CONTRACTS").is_ok_and(|v| v == "1")
}

fn check_or_write(path: &std::path::Path, value: &Value) {
    if regen() || !path.is_file() {
        write_json_file(path, value).expect("write contract file");
        eprintln!("wrote {}", path.display());
        return;
    }
    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).expect("valid JSON on disk");
    // Canonicalise through text so f32 -> f64 widening cannot cause false drift.
    let generated: Value = serde_json::from_str(&contract::to_pretty(value)).unwrap();
    assert_eq!(
        on_disk,
        generated,
        "{} drifted from the Rust source of truth; rerun with NPC_BENCH_REGEN_CONTRACTS=1 and hand the diff to Neon",
        path.display()
    );
}

#[test]
fn contract_files_match_rust() {
    let c = build_contract_json();
    assert_eq!(c["s1"]["OBS_DIM_V3"], OBS_DIM_V3);
    assert_eq!(c["s1"]["COND_DIM_V3"], COND_DIM_V3);
    assert_eq!(c["game_action"]["cmds"].as_array().unwrap().len(), 28);
    assert_eq!(c["s1"]["actions_v3"]["names"].as_array().unwrap().len(), 16);
    check_or_write(&contract_path(), &c);
    println!(
        "LOCKED CONTRACT {CONTRACT_VERSION}: OBS_DIM_V3={} COND_DIM_V3={} (v2 {}/{})",
        c["s1"]["OBS_DIM_V3"], c["s1"]["COND_DIM_V3"], contract::OBS_DIM_V2, contract::COND_DIM_V2
    );
}

/// The locked parity fixture's `inputs` are the cross-language source of truth: re-encode every
/// stored snapshot with the Rust encoder and require the stored v3/v2 vectors back. This never
/// depends on which world is loaded, so rewriting game content cannot drift the locked fixture.
#[test]
fn parity_fixture_reencodes_exactly_from_locked_inputs() {
    let path = parity_fixture_path();
    let on_disk: Value = serde_json::from_str(&std::fs::read_to_string(&path).expect("locked parity fixture present")).unwrap();
    assert_eq!(on_disk["contract"], CONTRACT_VERSION);
    assert_eq!(on_disk["obs_dim_v3"], OBS_DIM_V3);
    assert_eq!(on_disk["cond_dim_v3"], COND_DIM_V3);
    let snaps = on_disk["snapshots"].as_array().unwrap();
    assert_eq!(snaps.len(), 3);
    let close = |a: &[f32], b: &Value, what: &str| {
        let b = b.as_array().unwrap();
        assert_eq!(a.len(), b.len(), "{what}: length");
        for (k, (x, y)) in a.iter().zip(b.iter()).enumerate() {
            let y = y.as_f64().unwrap();
            assert!((*x as f64 - y).abs() < 1e-6, "{what}[{k}]: rust {x} vs fixture {y}");
        }
    };
    let mut rebuilt = Vec::new();
    for snap in snaps {
        let name = snap["name"].as_str().unwrap();
        let inp: ObsInputsV3 = serde_json::from_value(snap["inputs"].clone()).expect("fixture inputs deserialize");
        let (obs, cond) = encode_obs_v3(&inp);
        let (v2, _) = encode_obs_v2_from_inputs(&inp);
        assert!(obs.iter().chain(cond.iter()).all(|v| v.is_finite()), "{name}: NaN/inf in v3 encode");
        assert_eq!(&obs[contract::COND_OFFSET_IN_OBS..], &cond[..], "{name}: cond must be obs tail");
        close(&obs, &snap["obs_v3"], &format!("{name}.obs_v3"));
        close(&cond, &snap["cond_v3"], &format!("{name}.cond_v3"));
        close(&v2, &snap["obs_v2"], &format!("{name}.obs_v2"));
        rebuilt.push(json!({"name": name, "description": snap["description"], "inputs": inp, "obs_v3": obs.to_vec(), "cond_v3": cond.to_vec(), "obs_v2": v2.to_vec()}));
    }
    // The stale-intent snapshot must exercise the v3 fallback (v2 zeros, v3 valid).
    let c = &snaps[2];
    assert_eq!(c["obs_v2"][contract::OFF_TARGET_VEC + 3].as_f64().unwrap(), 0.0);
    assert_eq!(c["obs_v3"][contract::OFF_TARGET_VEC + 3].as_f64().unwrap(), 1.0);
    if regen() {
        let fixture = json!({
            "contract": CONTRACT_VERSION, "obs_dim_v3": OBS_DIM_V3, "cond_dim_v3": COND_DIM_V3, "max_abs_diff": 1e-5,
            "how_to_use": on_disk["how_to_use"], "snapshots": rebuilt,
        });
        check_or_write(&path, &fixture);
    }
}

/// Live gather on the data-driven world is deterministic and finite (no world-specific values).
#[test]
fn live_gather_on_content_world_is_deterministic() {
    let content = Content::load_repo_default().unwrap();
    let snap = || {
        let mut b = build_zone_world(&content, &content.world.start_zone, 42, content.world.clock.start_minute).unwrap();
        let nid = b.cast[0].clone();
        let empty: HashMap<String, Vec<&nameless_engine::sim::types::ActivitySpot>> = HashMap::new();
        let (gx, gy, gf) = {
            let g = &b.world.bodies[&nid];
            (g.x, g.y, g.facing)
        };
        {
            let p = b.world.bodies.get_mut("player").unwrap();
            p.x = gx + 2.0 * gf.cos();
            p.y = gy + 2.0 * gf.sin();
        }
        let ag = b.agents.get_mut(&nid).unwrap();
        ag.step_perception_and_routine(&b.world, &empty, None, false, false);
        let ex = V3Extras { activity_kind: Some(ActivityKind::Patrol), guard_post: Some([1.0, 1.0]), safe_exit: Some([2.0, 2.0]), zone_danger: 0.0, minutes_of_day: 900.0 };
        let mut g = ObsGathererV3::default();
        g.gather(&b.agents[&nid], &b.world, &ex).clone()
    };
    let (a, b) = (snap(), snap());
    assert_eq!(a, b);
    let (obs, cond) = encode_obs_v3(&a);
    assert!(obs.iter().chain(cond.iter()).all(|v| v.is_finite()));
}

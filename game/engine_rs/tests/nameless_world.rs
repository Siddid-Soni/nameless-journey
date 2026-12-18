//! The Nameless Journey world rules, end to end on the data-driven content:
//! schema validity, the multi-zone gate graph + Tier-3 hydration, the town-safe hard invariant
//! across full day/night cycles, the Adventurer's Guild loop over all 4 contract types, the 4
//! guild social groups living peacefully, and wilderness melee / loot / defeat recovery.

use nameless_engine::content::{CONTRACT_KINDS, Content};
use nameless_engine::game::engine::{DEFEAT_RECOVERY_TICKS, GameEngine, NativeEngineConfig};
use nameless_engine::rpg::clock::is_night;
use nameless_engine::rpg::zones::ZoneType;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::path::PathBuf;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn mock() -> GameEngine {
    GameEngine::new(NativeEngineConfig { backend: "fast-mock".into(), repo_root: repo_root(), seed: 42, ..Default::default() }).expect("engine")
}

fn place(eng: &mut GameEngine, p: [f64; 2], facing: f64) {
    let pb = eng.built.world.bodies.get_mut("player").unwrap();
    pb.x = p[0];
    pb.y = p[1];
    pb.facing = facing;
    pb.cmd_facing = facing;
}

fn travel_to(eng: &mut GameEngine, zone: &str) {
    let g = eng.rpg.geom.gates.iter().find(|g| g.to_zone == zone).unwrap_or_else(|| panic!("no gate to {zone} from {}", eng.built.zone_id)).clone();
    place(eng, g.pos, 0.0);
    eng.handle_command(&json!({"type": "travel"}));
    assert_eq!(eng.built.zone_id, zone);
}

fn steps(eng: &mut GameEngine, n: usize) {
    for _ in 0..n {
        eng.step_once();
        eng.outbox.clear();
    }
}

fn modal_option(eng: &mut GameEngine, option: &str) {
    let id = eng.rpg.modal.as_ref().expect("modal open").modal_id;
    eng.handle_command(&json!({"type": "rpg_option", "modal_id": id, "option": option}));
}

/// Kill `n` freshly spawned `kind` monsters right in front of the knight with sword swings.
fn kill_monsters(eng: &mut GameEngine, kind: &str, n: usize) {
    for _ in 0..n {
        let p = eng.built.world.bodies["player"].pos();
        let t = eng.built.world.tick;
        let id = eng.rpg.wilds.spawn_monster(ZoneType::Wilderness, kind, [p[0] + 1.0, p[1]], t).unwrap();
        for _ in 0..300 {
            if !eng.rpg.wilds.monsters.iter().any(|m| m.id == id) {
                break;
            }
            if let Some(m) = eng.rpg.wilds.monsters.iter_mut().find(|m| m.id == id) {
                m.pos = [p[0] + 1.0, p[1]];
            }
            eng.combat.stamina = eng.combat.max_stamina;
            eng.combat.hp = eng.combat.max_hp;
            place(eng, p, 0.0);
            eng.handle_command(&json!({"type": "attack", "kind": "light", "yaw": 0.0}));
            steps(eng, 3);
        }
        assert!(!eng.rpg.wilds.monsters.iter().any(|m| m.id == id), "{kind} should die to sword swings");
    }
}

// =============================================================================================
// content_schema_valid
// =============================================================================================

#[test]
fn content_schema_valid() {
    let c = Content::load(&Content::default_dir(&repo_root())).expect("game/content parses with zero dangling references");
    assert!(c.validate().is_empty());
    assert_eq!(c.world.title, "The Nameless Journey");
    assert_eq!(c.world.start_zone, "oakwood_village");
    for z in ["oakwood_village", "wilderness", "guild_town"] {
        assert!(c.zone(z).is_some(), "zone {z}");
    }
    assert!(c.zone("oakwood_village").unwrap().is_town() && c.zone("guild_town").unwrap().is_town() && !c.zone("wilderness").unwrap().is_town());
    // Bidirectional gate graph oakwood <-> wilderness <-> guild_town.
    assert_eq!(c.neighbors("oakwood_village"), vec!["wilderness".to_string()]);
    assert_eq!(c.neighbors("guild_town"), vec!["wilderness".to_string()]);
    let mut wn = c.neighbors("wilderness");
    wn.sort();
    assert_eq!(wn, vec!["guild_town".to_string(), "oakwood_village".to_string()]);
    // Cast sizes per the v0.1 draft.
    let oak = c.cast_of("oakwood_village").len();
    let gt = c.cast_of("guild_town").len();
    assert!((10..=12).contains(&oak), "oakwood cast {oak}");
    assert!((10..=13).contains(&gt), "guild town cast {gt}");
    // All 4 contract types and the 4 required monsters exist.
    for k in CONTRACT_KINDS {
        assert!(c.contracts.contracts.iter().any(|x| x.kind == k), "contract type {k}");
    }
    for (m, night) in [("wolf", false), ("wild_boar", false), ("shadow_stalker", true), ("ruin_wraith", true)] {
        let d = c.monster(m).unwrap_or_else(|| panic!("monster {m}"));
        assert_eq!(matches!(d.time_window, nameless_engine::content::TimeWindow::Night), night);
    }
    // A broken copy is rejected with readable errors.
    let mut broken = c.clone();
    broken.npcs[0].zone = "atlantis".into();
    broken.contracts.contracts[0].objective.item = Some("unobtainium".into());
    broken.zones[0].props[0].prop = "missing_prop".into();
    let errs = broken.validate();
    assert!(errs.iter().any(|e| e.contains("atlantis")) && errs.iter().any(|e| e.contains("unobtainium")) && errs.iter().any(|e| e.contains("missing_prop")), "{errs:?}");
}

// =============================================================================================
// Multi-zone gate travel (O) + Tier-3 offline hydration
// =============================================================================================

#[test]
fn gate_graph_travel_and_tier3_across_three_zones() {
    let mut eng = mock();
    steps(&mut eng, 5);
    let total = eng.content.npcs.len();
    // O away from any gate does nothing.
    let p = eng.built.spot_pos("oak_well").unwrap();
    place(&mut eng, p, 0.0);
    eng.handle_command(&json!({"type": "travel"}));
    assert_eq!(eng.built.zone_id, "oakwood_village");
    let route = ["wilderness", "guild_town", "wilderness", "oakwood_village"];
    for z in route {
        let u0 = eng.rpg.tier3.updates;
        travel_to(&mut eng, z);
        assert_eq!(eng.rpg.player_zone, if z == "wilderness" { ZoneType::Wilderness } else { ZoneType::TownSafe });
        let active = eng.built.cast.len();
        assert_eq!(eng.parked.values().map(|b| b.cast.len()).sum::<usize>() + active, total);
        steps(&mut eng, 320);
        assert!(eng.rpg.tier3.updates > u0, "parked zones keep stepping at 0.1 Hz");
        assert!(eng.rpg.tier3.offline_count() >= total - active, "every non-active resident is offline");
        for bw in eng.parked.values() {
            assert!(eng.built.world.tick - bw.world.tick < 300, "parked clocks follow the 0.1 Hz Tier-3 step");
        }
    }
    assert!(eng.story.chapter_number() >= 3, "entering Guild Town starts chapter 3");
}

// =============================================================================================
// Town-safe hard invariant
// =============================================================================================

#[test]
fn towns_never_hold_monsters_across_full_day_night_cycles_and_nights_are_deadlier() {
    let mut eng = mock();
    for zone in ["oakwood_village", "guild_town"] {
        if eng.built.zone_id != zone {
            travel_to(&mut eng, "wilderness");
            travel_to(&mut eng, zone);
        }
        let s0 = (eng.rpg.wilds.spawned_day, eng.rpg.wilds.spawned_night);
        for _ in 0..8 {
            eng.handle_command(&json!({"type": "shift_beat"}));
            for _ in 0..240 {
                eng.step_once();
                eng.outbox.clear();
                assert!(eng.rpg.wilds.monsters.is_empty() && eng.rpg.wilds.hunters.is_empty(), "{zone}: monster in a safe town");
            }
        }
        assert_eq!((eng.rpg.wilds.spawned_day, eng.rpg.wilds.spawned_night), s0, "{zone}: zero spawns while the player is in town");
        let t = eng.built.world.tick;
        assert!(eng.rpg.wilds.spawn_monster(ZoneType::TownSafe, "ruin_wraith", [5.0, 5.0], t).is_err(), "the monster boundary refuses towns");
        assert!(eng.law.level == 0 && eng.combat.hp > 0.0);
    }
    // Wilderness: day spawns wildlife, night spawns significantly stronger predators.
    travel_to(&mut eng, "wilderness");
    let defs: HashMap<String, f64> = eng.content.monsters.iter().map(|m| (m.id.clone(), m.hp * m.damage)).collect();
    let strength = |eng: &mut GameEngine, beat: &str| -> f64 {
        eng.handle_command(&json!({"type": "shift_beat", "beat": beat}));
        // Only creatures spawned under this sky count (survivors from earlier stay out).
        let before: std::collections::HashSet<String> = eng.rpg.wilds.monsters.iter().map(|m| m.id.clone()).collect();
        let mut seen: HashMap<String, String> = HashMap::new();
        for _ in 0..(30 * 150) {
            eng.combat.hp = eng.combat.max_hp;
            eng.combat.downed = false;
            eng.step_once();
            eng.outbox.clear();
            for m in eng.rpg.wilds.monsters.iter().filter(|m| !before.contains(&m.id)) {
                seen.entry(m.id.clone()).or_insert(m.kind.clone());
            }
        }
        assert!(!seen.is_empty(), "{beat}: something spawns in the wilds");
        seen.values().map(|k| defs[k]).sum::<f64>() / seen.len() as f64
    };
    let day = strength(&mut eng, "midday");
    assert!(!is_night(eng.living.clock.minutes) || day > 0.0);
    let night = strength(&mut eng, "night");
    assert!(night > day * 1.5, "night threats must be deadlier (avg strength {night:.0} vs {day:.0})");
}

// =============================================================================================
// Adventurer's Guild: registration + all 4 contract types + social groups
// =============================================================================================

fn open_board(eng: &mut GameEngine) -> Value {
    eng.handle_command(&json!({"type": "guild"}));
    eng.build_state_frame()["rpg"].clone()
}

#[test]
fn guild_registration_and_all_four_contract_types_pay_out() {
    let mut eng = mock();
    travel_to(&mut eng, "wilderness");
    travel_to(&mut eng, "guild_town");
    // G outside the hall is refused; at the desk it opens registration.
    let desk = eng.built.spot_pos("gt_guild_desk").unwrap();
    place(&mut eng, desk, std::f64::consts::FRAC_PI_2);
    eng.handle_command(&json!({"type": "guild"}));
    assert_eq!(eng.rpg.modal.as_ref().unwrap().kind, "guild");
    modal_option(&mut eng, "register");
    assert!(eng.rpg.guild.registered && eng.inventory.has("guild_badge", 1));
    // Registration is an L3-only tag inside the hall (never L0/L1).
    let clerk = "gt_s_odile";
    let (pb, _) = eng.build_s2_prompt(clerk, "hello").unwrap();
    assert!(pb.l3_private_tail.contains("guild_registered") && !pb.l1_shared_scene.contains("guild_registered") && !pb.l0_global.contains("guild_registered"));

    let mut done: Vec<String> = Vec::new();
    for kind in CONTRACT_KINDS {
        // The board always offers one contract of each kind.
        let wire = open_board(&mut eng);
        let board = wire["guild"]["board"].as_array().unwrap().clone();
        let c = board.iter().find(|c| c["type"] == kind).unwrap_or_else(|| panic!("board lacks {kind}: {board:?}")).clone();
        let id = c["id"].as_str().unwrap().to_string();
        modal_option(&mut eng, &format!("accept:{id}"));
        assert!(eng.rpg.guild.active_contract(&id).is_some(), "accepted {id}");
        assert!(eng.story.chapter_number() >= 4, "accepting a contract opens chapter 4");
        let def = eng.content.contract(&id).unwrap().clone();
        let silver0 = eng.player_silver;
        match def.objective.kind.as_str() {
            "collect_item" => {
                let item = def.objective.item.clone().unwrap();
                eng.inventory.add(&item, def.objective.qty);
                eng.rpg_sync_contract_inventory();
                open_board(&mut eng);
                modal_option(&mut eng, &format!("turn_in:{id}"));
                assert!(!eng.inventory.has(&item, 1), "the guild collects the goods");
            }
            "kill_monster" => {
                travel_to(&mut eng, "wilderness");
                kill_monsters(&mut eng, def.objective.monster.as_deref().unwrap(), def.objective.qty as usize);
                travel_to(&mut eng, "guild_town");
                place(&mut eng, desk, std::f64::consts::FRAC_PI_2);
                open_board(&mut eng);
                modal_option(&mut eng, &format!("turn_in:{id}"));
            }
            "deliver" => {
                assert!(eng.inventory.has(def.objective.item.as_deref().unwrap(), 1), "cargo handed over on accept");
                travel_to(&mut eng, "wilderness");
                travel_to(&mut eng, def.objective.to_zone.as_deref().unwrap());
                let to = def.objective.to_npc.clone().unwrap();
                let p = eng.built.world.bodies[&to].pos();
                let near = eng.built.nav.nearest_walkable([p[0] - 1.0, p[1]]);
                place(&mut eng, near, 0.0);
                eng.handle_command(&json!({"type": "interact", "npc_id": to}));
                travel_to(&mut eng, "wilderness");
                travel_to(&mut eng, "guild_town");
                place(&mut eng, desk, std::f64::consts::FRAC_PI_2);
            }
            other => panic!("unexpected objective {other}"),
        }
        assert!(eng.rpg.guild.active_contract(&id).is_none(), "{id} completed");
        assert!(eng.player_silver > silver0, "{id} paid out");
        done.push(id);
        eng.handle_command(&json!({"type": "rpg_option", "modal_id": 0, "option": "close"}));
    }
    assert_eq!(eng.rpg.guild.completed.len(), 4);
    assert!(eng.rpg.guild.familiarity >= 5);
    assert!(eng.built.agents[clerk].episodic.all().any(|e| e.text.contains("contract")), "the clerk remembers the work");
}

#[test]
fn four_guild_social_groups_coexist_without_hostility() {
    let mut eng = mock();
    travel_to(&mut eng, "wilderness");
    travel_to(&mut eng, "guild_town");
    let mut groups: HashMap<String, usize> = HashMap::new();
    for nid in &eng.built.cast {
        *groups.entry(eng.built.cards_by_npc[nid].social_group.clone()).or_insert(0) += 1;
    }
    assert_eq!(groups.get("royal"), Some(&2));
    assert_eq!(groups.get("noble"), Some(&2));
    assert_eq!(groups.get("commoner"), Some(&3));
    assert!(matches!(groups.get("impoverished"), Some(2) | Some(3)));
    let guild = ["royal", "noble", "commoner", "impoverished"];
    for nid in &eng.built.cast {
        let card = &eng.built.cards_by_npc[nid];
        if !guild.contains(&card.social_group.as_str()) {
            continue;
        }
        for tie in &card.ties {
            let other = eng.content.npc(&tie.target_card_id).unwrap();
            if guild.contains(&other.social_group.as_str()) {
                assert_ne!(tie.kind(), "rival", "{} -> {}: guild groups are non-hostile", card.card_id, other.id);
            }
        }
    }
    // Half an in-game hour in the hall: nobody turns on anybody.
    let hall = eng.built.spot_pos("gt_commoner_table").unwrap();
    place(&mut eng, hall, 0.0);
    steps(&mut eng, 30 * 60);
    assert!(eng.combat.hostile_npcs.is_empty());
    assert!(eng.law.level == 0 && eng.law.witnesses.is_empty());
}

// =============================================================================================
// Wilderness melee, loot drops, defeat recovery
// =============================================================================================

#[test]
fn wandering_knight_melee_block_loot_and_defeat_recovery() {
    let mut eng = mock();
    travel_to(&mut eng, "wilderness");
    eng.handle_command(&json!({"type": "shift_beat", "beat": "midday"}));
    let p = [23.0, 12.5];
    place(&mut eng, p, 0.0);
    // Sword swing: stamina cost + damage + knockback + loot.
    let t = eng.built.world.tick;
    let id = eng.rpg.wilds.spawn_monster(ZoneType::Wilderness, "wild_boar", [p[0] + 1.1, p[1]], t).unwrap();
    let st0 = eng.combat.stamina;
    eng.handle_command(&json!({"type": "attack", "kind": "light", "yaw": 0.0}));
    let boar = eng.rpg.wilds.monsters.iter().find(|m| m.id == id).unwrap().clone();
    assert!(boar.hp < boar.max_hp && boar.hit_flash > 0 && boar.knock_left > 0, "hit, flash and knockback");
    assert!(eng.combat.stamina < st0, "swings cost stamina");
    eng.handle_command(&json!({"type": "attack", "kind": "light", "yaw": std::f64::consts::PI}));
    assert_eq!(eng.rpg.wilds.monsters.iter().find(|m| m.id == id).unwrap().hp, boar.hp, "a swing behind the knight misses");
    kill_monsters(&mut eng, "wild_boar", 1);
    eng.rpg.wilds.monsters.retain(|m| m.id != id);
    assert!(!eng.pickups.is_empty(), "slain creatures drop loot");
    let loot = eng.pickups[0].clone();
    place(&mut eng, [loot.x, loot.y], 0.0);
    let item = loot.item_id.clone().unwrap();
    let n0 = eng.inventory.count(&item);
    eng.handle_command(&json!({"type": "interact"}));
    assert!(eng.inventory.count(&item) > n0, "E picks up {item}");

    // Resource node gathering (E).
    let node = eng.rpg.wilds.nodes[0].clone();
    place(&mut eng, node.pos, 0.0);
    let c0 = eng.inventory.count(&node.item);
    eng.handle_command(&json!({"type": "interact"}));
    assert!(eng.inventory.count(&node.item) > c0, "gathered {}", node.item);

    // Shield block: the same strike hurts much less with the shield raised.
    let hit = |eng: &mut GameEngine, blocking: bool| -> f64 {
        eng.combat.hp = eng.combat.max_hp;
        eng.combat.stamina = eng.combat.max_stamina;
        eng.combat.iframe_ticks_left = 0;
        eng.combat.blocking = blocking;
        let p = eng.built.world.bodies["player"].pos();
        let t = eng.built.world.tick;
        let id = eng.rpg.wilds.spawn_monster(ZoneType::Wilderness, "wolf", [p[0] + 0.8, p[1]], t).unwrap();
        let hp0 = eng.combat.hp;
        for _ in 0..120 {
            eng.combat.blocking = blocking;
            eng.step_once();
            eng.outbox.clear();
            if eng.combat.hp < hp0 {
                break;
            }
        }
        eng.rpg.wilds.monsters.retain(|m| m.id != id);
        hp0 - eng.combat.hp
    };
    let open = hit(&mut eng, false);
    let guarded = hit(&mut eng, true);
    assert!(open > 0.0 && guarded < open * 0.6, "block reduces damage ({guarded} vs {open})");

    // 0 HP: clean defeat recovery at the nearest town (inn) minus a toll, never a soft-lock.
    eng.player_silver = 40;
    eng.combat.hp = 0.0;
    eng.combat.downed = true;
    steps(&mut eng, DEFEAT_RECOVERY_TICKS as usize + 5);
    assert!(!eng.combat.downed);
    assert_eq!(eng.rpg.player_zone, ZoneType::TownSafe, "dragged back to a town");
    assert!(eng.player_silver < 40 && eng.player_silver >= 30, "small toll: {}", eng.player_silver);
    assert!((eng.combat.hp - eng.content.world.defeat.wake_hp).abs() < 1e-6);
    let (rp, _) = eng.rpg.geom.respawn_point();
    let pp = eng.built.world.bodies["player"].pos();
    assert!(((pp[0] - rp[0]).hypot(pp[1] - rp[1])) < 1.5, "wakes at the inn");
}

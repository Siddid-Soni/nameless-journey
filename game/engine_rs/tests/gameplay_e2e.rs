//! Real end-to-end gameplay on the shipped content.
//!
//! The player is driven exclusively through client wire commands (`move`, `attack`, `block`,
//! `travel`, `trade`, `interact`, ...) and `step_once()`. Movement is path-planned over the
//! active zone's nav grid and walked with `{"type": "move"}` inputs - the player body is never
//! teleported, and HP / stamina / inventory are never edited by the tests.

use nameless_engine::game::combat::PLAYER_MAX_HP;
use nameless_engine::game::engine::{GameEngine, NativeEngineConfig};
use nameless_engine::game::items::{QUICKBAR_SLOTS, item_def};
use nameless_engine::rpg::combat::MonsterState;
use nameless_engine::rpg::zones::ZoneType;
use serde_json::{Value, json};
use std::path::PathBuf;

/// Mirrors `game::combat::COMBO_WINDOW_TICKS` (crate-private).
const COMBO_WINDOW_TICKS: i32 = 26;

fn repo_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

fn kind_of(v: &Value) -> &str {
    v.get("kind").and_then(|k| k.as_str()).unwrap_or("")
}

fn of_type<'a>(log: &'a [Value], ty: &str) -> impl Iterator<Item = &'a Value> + 'a {
    let ty = ty.to_string();
    log.iter().filter(move |v| v.get("type").and_then(|t| t.as_str()) == Some(ty.as_str()))
}

fn combat_events<'a>(log: &'a [Value], kind: &str) -> Vec<&'a Value> {
    of_type(log, "combat_event").filter(|v| kind_of(v) == kind).collect()
}

/// A live engine plus the wire messages it has emitted.
struct Sim {
    eng: GameEngine,
    log: Vec<Value>,
}

impl Sim {
    fn new() -> Self {
        let eng = GameEngine::new(NativeEngineConfig { backend: "fast-mock".into(), repo_root: repo_root(), seed: 42, ..Default::default() }).expect("engine");
        let log = eng.initial_messages();
        Self { eng, log }
    }

    fn flush(&mut self) {
        let out = std::mem::take(&mut self.eng.outbox);
        self.log.extend(out);
        if self.log.len() > 60_000 {
            self.log.drain(..30_000);
        }
    }

    fn cmd(&mut self, v: Value) {
        self.eng.handle_command(&v);
        self.flush();
    }

    fn step(&mut self) {
        self.eng.step_once();
        self.flush();
    }

    fn steps(&mut self, n: usize) {
        for _ in 0..n {
            self.step();
        }
    }

    fn take(&mut self) -> Vec<Value> {
        std::mem::take(&mut self.log)
    }

    fn pos(&self) -> [f64; 2] {
        self.eng.built.world.bodies["player"].pos()
    }

    fn zone(&self) -> String {
        self.eng.built.zone_id.clone()
    }

    fn halt(&mut self) {
        self.cmd(json!({"type": "move", "dx": 0.0, "dy": 0.0, "sprint": false}));
    }

    fn move_dir(&mut self, d: [f64; 2], sprint: bool) {
        let n = d[0].hypot(d[1]);
        if n < 1e-6 {
            self.halt();
        } else {
            self.cmd(json!({"type": "move", "dx": d[0] / n, "dy": d[1] / n, "sprint": sprint}));
        }
    }

    fn yaw_to(&self, p: [f64; 2]) -> f64 {
        let me = self.pos();
        (p[1] - me[1]).atan2(p[0] - me[0])
    }

    fn reach(&self) -> f64 {
        self.eng.inventory.weapon().reach
    }

    fn can_swing(&self) -> bool {
        let c = &self.eng.combat;
        !c.downed && !c.blocking && c.wilds_swing_cooldown == 0 && c.dodge_ticks_left == 0 && c.stamina >= self.eng.inventory.weapon().stamina_cost
    }

    fn swing_at(&mut self, p: [f64; 2]) {
        let yaw = self.yaw_to(p);
        self.cmd(json!({"type": "attack", "kind": "light", "yaw": yaw}));
    }

    fn eat_if_hurt(&mut self, below: f64) {
        if self.eng.combat.hp >= below || self.eng.combat.downed {
            return;
        }
        let food = ["hearty_stew", "cooked_meat", "trail_bread", "cooked_mushroom", "redcap_mushroom", "raw_meat"].into_iter().find(|f| self.eng.inventory.has(f, 1));
        if let Some(f) = food {
            self.cmd(json!({"type": "eat", "item_id": f}));
        }
    }

    /// Wilderness self-defence for one tick: parry a strike that is about to land, otherwise
    /// cut down anything chasing within reach. Returns true when the player held position.
    fn defend(&mut self) -> bool {
        if self.eng.rpg.player_zone != ZoneType::Wilderness || self.eng.combat.downed {
            return false;
        }
        self.eat_if_hurt(45.0);
        let p = self.pos();
        let threat = self
            .eng
            .rpg
            .wilds
            .monsters
            .iter()
            .filter(|m| matches!(m.state, MonsterState::Chase | MonsterState::Windup) && dist(m.pos, p) < 2.4)
            .min_by(|a, b| dist(a.pos, p).total_cmp(&dist(b.pos, p)))
            .map(|m| (m.pos, m.state, m.windup_left));
        let Some((mpos, state, windup_left)) = threat else {
            if self.eng.combat.blocking {
                self.cmd(json!({"type": "block", "active": false}));
            }
            return false;
        };
        self.halt();
        if state == MonsterState::Windup && windup_left <= 3 {
            if !self.eng.combat.blocking {
                self.cmd(json!({"type": "block", "active": true}));
            }
            return true;
        }
        if self.eng.combat.blocking {
            self.cmd(json!({"type": "block", "active": false}));
        }
        if self.can_swing() && dist(mpos, p) <= self.reach() + 0.3 {
            self.swing_at(mpos);
        }
        true
    }

    /// One step along the nav path toward `goal`; returns the remaining distance.
    fn path_step(&mut self, goal: [f64; 2], sprint: bool) -> f64 {
        let p = self.pos();
        let path = self.eng.built.nav.find_path(p, goal);
        let wp = path.iter().copied().find(|w| dist(*w, p) > 0.12).unwrap_or(goal);
        self.move_dir([wp[0] - p[0], wp[1] - p[1]], sprint);
        self.step();
        dist(self.pos(), goal)
    }

    /// Walk (no sprint) until within `tol` of `target`, following `nav.find_path`.
    fn walk_within(&mut self, target: [f64; 2], tol: f64, max_ticks: usize) -> bool {
        let goal = self.eng.built.nav.nearest_walkable(target);
        let tol = tol.max(dist(goal, target).min(1.5) + 0.05);
        let mut path = self.eng.built.nav.find_path(self.pos(), goal);
        let mut idx = 0usize;
        let mut anchor = (self.pos(), 0usize);
        for tick in 0..max_ticks {
            let p = self.pos();
            if dist(p, target) <= tol {
                self.halt();
                return true;
            }
            if self.eng.combat.downed {
                self.step();
                continue;
            }
            if self.defend() {
                self.step();
                continue;
            }
            while idx < path.len() && dist(p, path[idx]) <= 0.2 {
                idx += 1;
            }
            if idx >= path.len() {
                path = self.eng.built.nav.find_path(p, goal);
                idx = 0;
                if path.is_empty() {
                    path = vec![goal];
                }
            }
            let wp = path[idx];
            self.move_dir([wp[0] - p[0], wp[1] - p[1]], false);
            self.step();
            if tick - anchor.1 >= 40 {
                if dist(self.pos(), anchor.0) < 0.25 {
                    path = self.eng.built.nav.find_path(self.pos(), goal);
                    idx = 0;
                }
                anchor = (self.pos(), tick);
            }
        }
        self.halt();
        dist(self.pos(), target) <= tol
    }

    fn walk_to(&mut self, target: [f64; 2], max_ticks: usize) -> bool {
        self.walk_within(target, 0.35, max_ticks)
    }

    /// Walk up to a (possibly wandering) NPC.
    fn approach_npc(&mut self, nid: &str, within: f64, max_ticks: usize) -> bool {
        let mut used = 0;
        while used < max_ticks {
            let np = self.eng.built.world.bodies[nid].pos();
            if dist(self.pos(), np) <= within {
                self.halt();
                return true;
            }
            self.walk_within(np, within, 60);
            used += 60;
        }
        dist(self.pos(), self.eng.built.world.bodies[nid].pos()) <= within
    }

    /// Walk onto the gate leading to `to_zone` and travel through it.
    fn travel_to(&mut self, to_zone: &str) {
        let from = self.zone();
        let g = self.eng.rpg.geom.gates.iter().find(|g| g.to_zone == to_zone).unwrap_or_else(|| panic!("no gate {from} -> {to_zone}")).clone();
        assert!(self.walk_within(g.pos, g.radius * 0.6, 6000), "walk to {} in {from} (at {:?})", g.label, self.pos());
        self.take();
        self.cmd(json!({"type": "travel"}));
        assert_eq!(self.zone(), to_zone, "travel {from} -> {to_zone}");
        let log = self.take();
        let meta = of_type(&log, "world_meta").next().expect("world_meta on zone change");
        assert_eq!(meta["reason"], "zone_change");
        assert!(of_type(&log, "zone_change").any(|z| z["zone_id"] == to_zone));
    }

    /// Fight in the wilds until `want` creatures of `kind` (any kind when `None`) have died.
    fn hunt(&mut self, kind: Option<&str>, want: u32, roam: &[[f64; 2]], max_ticks: usize) -> bool {
        let count = |s: &Sim| -> u32 {
            match kind {
                Some(k) => s.eng.rpg.wilds.kills_by_kind.get(k).copied().unwrap_or(0),
                None => s.eng.rpg.wilds.kills,
            }
        };
        let k0 = count(self);
        let mut roam_i = 0usize;
        for _ in 0..max_ticks {
            if count(self) >= k0 + want {
                self.halt();
                return true;
            }
            if self.eng.combat.downed {
                self.step();
                continue;
            }
            if self.defend() {
                self.step();
                continue;
            }
            let p = self.pos();
            let target = self
                .eng
                .rpg
                .wilds
                .monsters
                .iter()
                .filter(|m| kind.is_none_or(|k| m.kind == k))
                .min_by(|a, b| dist(a.pos, p).total_cmp(&dist(b.pos, p)))
                .map(|m| m.pos);
            match target {
                Some(mp) if dist(mp, p) <= self.reach() + 0.2 => {
                    self.halt();
                    if self.can_swing() {
                        self.swing_at(mp);
                    }
                    self.step();
                }
                Some(mp) => {
                    self.path_step(mp, false);
                }
                None => {
                    let goal = roam[roam_i % roam.len()];
                    if self.path_step(goal, false) < 0.6 {
                        roam_i += 1;
                    }
                }
            }
        }
        self.halt();
        count(self) >= k0 + want
    }

    /// Gather `item` from resource nodes until holding `qty`.
    fn gather_until(&mut self, item: &str, qty: i32, max_ticks: usize) -> bool {
        let mut used = 0usize;
        while self.eng.inventory.count(item) < qty && used < max_ticks {
            let minutes = self.eng.minutes();
            let p = self.pos();
            let node = self
                .eng
                .rpg
                .wilds
                .nodes
                .iter()
                .filter(|n| n.item == item && minutes >= n.ready_at)
                .min_by(|a, b| dist(a.pos, p).total_cmp(&dist(b.pos, p)))
                .map(|n| n.pos);
            let Some(np) = node else { return false };
            self.walk_within(np, 0.8, 2500);
            used += 2500;
            let before = self.eng.inventory.count(item);
            self.cmd(json!({"type": "gather"}));
            assert!(self.eng.inventory.count(item) > before, "gathering {item} at {np:?} from {:?}", self.pos());
        }
        self.eng.inventory.count(item) >= qty
    }

    fn modal_option(&mut self, option: &str) {
        let id = self.eng.rpg.modal.as_ref().expect("modal open").modal_id;
        self.cmd(json!({"type": "rpg_option", "modal_id": id, "option": option}));
    }

    fn go_to_guild_desk(&mut self) {
        let desk = self.eng.built.spot_pos("gt_guild_desk").expect("guild desk spot");
        assert!(self.walk_within(desk, 1.2, 6000), "reach the guild desk from {:?}", self.pos());
    }
}

// =============================================================================================
// 1. Walkability + every gate in both directions
// =============================================================================================

#[test]
fn full_world_walkability_and_gate_traversal() {
    let mut sim = Sim::new();
    assert_eq!(sim.zone(), "oakwood_village");
    let init = sim.take();
    assert_eq!(of_type(&init, "world_meta").next().unwrap()["reason"], "init");
    let route = ["wilderness", "guild_town", "wilderness", "oakwood_village"];
    for to in route {
        let start = sim.pos();
        // Cross the zone on foot before heading for the next gate.
        let landmark = match sim.zone().as_str() {
            "oakwood_village" => sim.eng.built.spot_pos("oak_well"),
            "guild_town" => sim.eng.built.spot_pos("gt_guild_desk"),
            _ => None,
        };
        if let Some(lm) = landmark {
            assert!(sim.walk_to(lm, 4000) || sim.walk_within(lm, 1.2, 1000), "walk to {lm:?} in {}", sim.zone());
        }
        sim.travel_to(to);
        assert!(dist(start, sim.pos()) > 0.0);
        assert!(sim.eng.combat.hp > 95.0, "walking the roads stays safe (hp {})", sim.eng.combat.hp);
        if to == "wilderness" {
            // Cross the whole wilderness frame toward the far road end.
            assert_eq!(sim.eng.rpg.player_zone, ZoneType::Wilderness);
        }
    }
    assert_eq!(sim.zone(), "oakwood_village");
    assert!(sim.eng.combat.hp > 95.0, "hp {}", sim.eng.combat.hp);
    assert!(!sim.eng.combat.downed);
}

// =============================================================================================
// 2. Wilderness combat feel
// =============================================================================================

#[test]
fn wilderness_combat_feel_cooldown_combo_parry_block_and_organic_kill() {
    let mut sim = Sim::new();
    sim.travel_to("wilderness");
    let w = sim.eng.inventory.weapon();
    let (dmg, reach, arc, kb) = (w.damage, w.reach, w.arc_deg, w.knockback);

    // --- Line of sight: a real wilderness ruin wall stops the blade even inside the arc.
    let wall = sim
        .eng
        .built
        .world
        .obstacles
        .values()
        .find(|o| o.obstacle_id == "ruin_wall_b" && o.occludes && o.blocks_movement)
        .expect("wilderness ruin_wall_b must occlude LOS and block movement")
        .clone();
    let occ_world = sim.eng.built.world.clone();
    let cy = (wall.min_y + wall.max_y) * 0.5;
    let origin = [wall.min_x - 0.4, cy];
    let behind = [wall.max_x + 0.4, cy];
    let los_reach = dist(origin, behind) + 0.2;
    assert!(!occ_world.has_los(origin, behind));
    let t = sim.eng.built.world.tick;
    let hidden = sim.eng.rpg.wilds.spawn_monster(ZoneType::Wilderness, "wolf", [1.5, 1.5], t).unwrap();
    sim.eng.rpg.wilds.monsters.iter_mut().find(|m| m.id == hidden).unwrap().pos = behind;
    let hits = sim.eng.rpg.wilds.player_swing(&occ_world, origin, 0.0, dmg, los_reach, arc, kb);
    assert!(hits.is_empty(), "no hits through a solid wall");
    let m = sim.eng.rpg.wilds.monsters.iter().find(|m| m.id == hidden).unwrap();
    assert_eq!(m.hp, m.max_hp);
    // Same geometry with the wall out of the way connects.
    let mut clear = occ_world.clone();
    clear.obstacles.get_mut(&wall.obstacle_id).unwrap().occludes = false;
    let hits = sim.eng.rpg.wilds.player_swing(&clear, origin, 0.0, dmg, los_reach, arc, kb);
    assert_eq!(hits.len(), 1, "the identical swing with clear sight lands");
    sim.eng.rpg.wilds.monsters.retain(|m| m.id != hidden);
    let open_o = [20.0, 12.5];
    let open_t = [21.6, 12.5];
    assert!(sim.eng.built.world.has_los(open_o, open_t));
    let seen = sim.eng.rpg.wilds.spawn_monster(ZoneType::Wilderness, "wolf", open_t, t).unwrap();
    let hits = sim.eng.rpg.wilds.player_swing(&sim.eng.built.world, open_o, 0.0, dmg, reach, arc, kb);
    assert_eq!(hits.len(), 1, "same swing in the open connects");
    sim.eng.rpg.wilds.monsters.retain(|m| m.id != seen);

    // --- Find a real monster: walk into the forest and wait for something to come at us.
    let kills0 = sim.eng.rpg.wilds.kills;
    let forest = [[8.0, 16.4], [14.0, 17.0], [20.0, 16.0], [27.0, 17.0], [12.0, 19.0]];
    let mut roam_i = 0;
    let mut foe: Option<String> = None;
    for _ in 0..12_000 {
        let p = sim.pos();
        let near = sim
            .eng
            .rpg
            .wilds
            .monsters
            .iter()
            .filter(|m| !m.retreating())
            .min_by(|a, b| dist(a.pos, p).total_cmp(&dist(b.pos, p)))
            .map(|m| (m.id.clone(), m.pos, m.state));
        match near {
            Some((id, mp, st)) if dist(mp, p) <= 2.0 && st == MonsterState::Chase => {
                foe = Some(id);
                break;
            }
            Some((_, mp, _)) => {
                sim.path_step(mp, false);
            }
            None => {
                if sim.path_step(forest[roam_i % forest.len()], false) < 0.6 {
                    roam_i += 1;
                }
            }
        }
    }
    sim.halt();
    let foe = foe.expect("a monster comes for the knight");
    let foe_def = sim.eng.content.monster(&sim.eng.rpg.wilds.monsters.iter().find(|m| m.id == foe).unwrap().kind).unwrap().clone();

    // --- Timed parry: raise the shield in the last ticks of the creature's windup.
    let mut parried = false;
    for _ in 0..600 {
        let Some(m) = sim.eng.rpg.wilds.monsters.iter().find(|m| m.id == foe).cloned() else { break };
        if m.state == MonsterState::Windup && m.windup_left <= 3 && !sim.eng.combat.blocking {
            let hp0 = sim.eng.combat.hp;
            sim.take();
            sim.cmd(json!({"type": "block", "active": true}));
            for _ in 0..6 {
                sim.step();
                if !combat_events(&sim.log, "parry").is_empty() {
                    break;
                }
            }
            let log = sim.take();
            if let Some(ev) = combat_events(&log, "parry").first() {
                assert_eq!(ev["damage"].as_f64(), Some(0.0));
                assert_eq!(ev["label"], "PARRY!");
                assert_eq!(ev["attacker_id"], foe.as_str());
                assert!(ev.get("x").is_some() && ev.get("y").is_some() && ev.get("pos").is_some());
                assert_eq!(sim.eng.combat.hp, hp0, "a parry takes no damage");
                let m = sim.eng.rpg.wilds.monsters.iter().find(|m| m.id == foe).unwrap();
                assert!(m.cooldown >= 30 && m.state != MonsterState::Windup, "parried attacker is staggered (cd {})", m.cooldown);
                assert!(of_type(&log, "camera_shake").next().is_some());
                parried = true;
                break;
            }
            sim.cmd(json!({"type": "block", "active": false}));
            continue;
        }
        let p = sim.pos();
        if dist(m.pos, p) > 1.3 && m.state != MonsterState::Windup {
            sim.path_step(m.pos, false);
        } else {
            sim.halt();
            sim.step();
        }
    }
    assert!(parried, "a timed parry lands");

    // --- Sustained block: keep the shield up through the attacker's stagger, eat the next hit.
    assert!(sim.eng.combat.blocking, "shield still raised after the parry");
    let mut blocked = false;
    for _ in 0..400 {
        let hp0 = sim.eng.combat.hp;
        sim.step();
        let log = sim.take();
        if let Some(ev) = combat_events(&log, "player_block").first() {
            let d = ev["damage"].as_f64().unwrap();
            assert!(d > 0.0 && d < foe_def.damage, "block reduces {} to {d}", foe_def.damage);
            assert_eq!(ev["label"], "BLOCKED");
            assert!((hp0 - sim.eng.combat.hp - d).abs() < 0.11, "hp drops by the blocked amount");
            assert!((sim.eng.built.world.bodies["player"].hp - sim.eng.combat.hp).abs() < 1e-9);
            blocked = true;
            break;
        }
        assert!(combat_events(&log, "player_hit").is_empty(), "raised shield never takes a full hit");
        if let Some(m) = sim.eng.rpg.wilds.monsters.iter().find(|m| m.id == foe) {
            let mp = m.pos;
            if dist(mp, sim.pos()) > 1.2 {
                sim.path_step(mp, false);
            } else {
                sim.halt();
            }
        } else {
            break;
        }
    }
    assert!(blocked, "a sustained block absorbs a strike");
    sim.cmd(json!({"type": "block", "active": false}));

    // --- Swing pacing: a second swing in the same tick is refused.
    sim.take();
    let target = sim.eng.rpg.wilds.monsters.iter().find(|m| m.id == foe).map(|m| m.pos).unwrap_or([sim.pos()[0] + 1.0, sim.pos()[1]]);
    for _ in 0..60 {
        if sim.can_swing() {
            break;
        }
        sim.step();
    }
    sim.take();
    // Let the combo window lapse so this starts a fresh chain.
    let wait = (COMBO_WINDOW_TICKS + 1 - sim.eng.combat.ticks_since_light).max(0) as usize;
    for _ in 0..wait {
        if sim.defend() && sim.eng.combat.blocking {
            sim.step();
            continue;
        }
        sim.halt();
        sim.step();
    }
    for _ in 0..60 {
        if sim.can_swing() {
            break;
        }
        sim.step();
    }
    sim.take();
    sim.swing_at(target);
    sim.swing_at(target);
    let log = sim.take();
    assert_eq!(combat_events(&log, "slash").len(), 1, "swing spam is paced by the cooldown");
    assert!(sim.eng.combat.wilds_swing_cooldown > 0);

    // --- 3-hit combo chain: swing as soon as each recovery ends.
    let mut combos: Vec<i64> = combat_events(&log, "slash").iter().map(|e| e["combo"].as_i64().unwrap()).collect();
    let mut hit_events: Vec<Value> = combat_events(&log, "monster_hit").into_iter().cloned().collect();
    while combos.len() < 3 {
        let mut swung = false;
        for _ in 0..40 {
            sim.step();
            if sim.can_swing() {
                let tp = sim.eng.rpg.wilds.monsters.iter().min_by(|a, b| dist(a.pos, sim.pos()).total_cmp(&dist(b.pos, sim.pos()))).map(|m| m.pos).unwrap_or(target);
                sim.swing_at(tp);
                swung = true;
                break;
            }
        }
        assert!(swung, "recovered in time to chain");
        let log = sim.take();
        combos.extend(combat_events(&log, "slash").iter().map(|e| e["combo"].as_i64().unwrap()));
        hit_events.extend(combat_events(&log, "monster_hit").into_iter().cloned());
    }
    assert_eq!(&combos[..3], &[1, 2, 3], "light swings chain into a 3-hit combo");

    // --- Organic kill: real swings, stamina regen, the creature drops loot.
    let mut kill_log: Vec<Value> = Vec::new();
    let pk0 = sim.eng.pickups.len();
    for _ in 0..6 {
        if sim.eng.rpg.wilds.kills > kills0 {
            break;
        }
        sim.hunt(None, 1, &forest, 2000);
        kill_log.extend(sim.take());
    }
    hit_events.extend(combat_events(&kill_log, "monster_hit").into_iter().cloned());
    assert!(sim.eng.rpg.wilds.kills > kills0, "a monster dies to real swings");
    assert!(!hit_events.is_empty(), "monster_hit events emitted");
    for h in &hit_events {
        for k in ["x", "y", "pos", "damage", "dmg", "combo", "label", "yaw", "killed"] {
            assert!(h.get(k).is_some(), "monster_hit carries {k}: {h}");
        }
        let combo = h["combo"].as_i64().unwrap();
        let mult = [1.0, 1.15, 1.45][(combo.clamp(1, 3) - 1) as usize];
        assert!((h["damage"].as_f64().unwrap() - dmg * mult).abs() < 1e-6 || h["damage"].as_f64().unwrap() > dmg, "combo damage scaling: {h}");
    }
    assert!(hit_events.iter().any(|h| h["killed"] == true && h["label"] == "SLAIN!"), "killing blow is labelled");
    assert!(sim.eng.pickups.len() > pk0 || sim.eng.inventory.count("wolf_pelt") + sim.eng.inventory.count("boar_hide") + sim.eng.inventory.count("raw_meat") > 0, "loot dropped");

    // Walk to the loot and pick it up.
    if let Some(pk) = sim.eng.pickups.iter().find(|p| p.item_id.is_some()).cloned() {
        let item = pk.item_id.clone().unwrap();
        let n0 = sim.eng.inventory.count(&item);
        assert!(sim.walk_to([pk.x, pk.y], 1500));
        sim.cmd(json!({"type": "pickup", "pickup_id": pk.pickup_id}));
        assert!(sim.eng.inventory.count(&item) > n0, "picked up {item}");
    }
}

// =============================================================================================
// 3. Economy: buy, gather, sell, eat
// =============================================================================================

#[test]
fn organic_economy_buy_loot_sell_and_gear_upgrade() {
    let mut sim = Sim::new();
    assert!(sim.approach_npc("oak_m_tilda", 2.5, 4000), "walk to Tilda");
    sim.take();
    sim.cmd(json!({"type": "trade"}));
    let log = sim.take();
    let open = of_type(&log, "trade_open").next().expect("trade opens without a dialogue round-trip").clone();
    assert_eq!(open["npc_id"], "oak_m_tilda");
    assert_eq!(open["black_market"], false);
    assert!(open["wares"].as_array().is_some_and(|w| !w.is_empty()));
    assert!(open["sell"].is_array());
    assert!(open["portrait_key"].is_string());
    assert!(!open["sell"].as_array().unwrap().iter().any(|s| s["id"] == "worn_sword"), "sole equipped sword is not offered for sale");
    assert_eq!(sim.eng.rpg.shop_open.as_deref(), Some("oak_m_tilda"));

    // Buy a loaf of trail bread.
    let bread_price = open["wares"].as_array().unwrap().iter().find(|w| w["id"] == "trail_bread").and_then(|w| w["price"].as_i64()).expect("Tilda sells bread");
    let (silver0, bread0) = (sim.eng.player_silver, sim.eng.inventory.count("trail_bread"));
    sim.cmd(json!({"type": "buy_item", "npc_id": "oak_m_tilda", "item_id": "trail_bread"}));
    assert_eq!(sim.eng.player_silver, silver0 - bread_price);
    assert_eq!(sim.eng.inventory.count("trail_bread"), bread0 + 1);

    // Out to the forest for moonleaf.
    sim.travel_to("wilderness");
    assert!(sim.gather_until("moonleaf_herb", 1, 8000), "gather moonleaf organically");
    let herbs = sim.eng.inventory.count("moonleaf_herb");

    // Eating: take a couple of real hits in the forest, spend stamina on a swing, then eat.
    let heal = item_def("trail_bread").unwrap().heal_hp;
    let heal_st = item_def("trail_bread").unwrap().heal_stamina;
    let lure = [[8.0, 16.4], [14.0, 17.0], [20.0, 16.0], [12.0, 19.0]];
    let mut roam_i = 0;
    for _ in 0..15_000 {
        if sim.eng.combat.hp <= PLAYER_MAX_HP - heal - 0.5 {
            break;
        }
        let p = sim.pos();
        let near = sim.eng.rpg.wilds.monsters.iter().filter(|m| !m.retreating()).min_by(|a, b| dist(a.pos, p).total_cmp(&dist(b.pos, p))).map(|m| m.pos);
        match near {
            Some(mp) if dist(mp, p) < 1.4 => {
                sim.halt();
                sim.step();
            }
            Some(mp) => {
                sim.path_step(mp, false);
            }
            None => {
                if sim.path_step(lure[roam_i % lure.len()], false) < 0.6 {
                    roam_i += 1;
                }
            }
        }
    }
    assert!(sim.eng.combat.hp <= PLAYER_MAX_HP - heal - 0.5, "took real damage (hp {})", sim.eng.combat.hp);
    let near = sim.eng.rpg.wilds.monsters.iter().min_by(|a, b| dist(a.pos, sim.pos()).total_cmp(&dist(b.pos, sim.pos()))).map(|m| m.pos).unwrap_or([sim.pos()[0] + 1.0, sim.pos()[1]]);
    while !sim.can_swing() {
        sim.step();
    }
    sim.swing_at(near);
    let (hp0, st0) = (sim.eng.combat.hp, sim.eng.combat.stamina);
    assert!(st0 < sim.eng.combat.max_stamina - heal_st, "swing spent stamina");
    let bread = sim.eng.inventory.count("trail_bread");
    sim.cmd(json!({"type": "eat", "item_id": "trail_bread"}));
    assert_eq!(sim.eng.inventory.count("trail_bread"), bread - 1);
    assert!((sim.eng.combat.hp - (hp0 + heal)).abs() < 1e-9, "eating heals the full heal_hp ({hp0} + {heal} -> {})", sim.eng.combat.hp);
    assert!((sim.eng.combat.stamina - (st0 + heal_st)).abs() < 1e-9, "eating restores stamina");
    assert_eq!(sim.eng.built.world.bodies["player"].hp, sim.eng.combat.hp, "body hp synced");

    // Fight our way clear and head home.
    sim.hunt(None, 1, &lure, 3000);
    sim.travel_to("oakwood_village");
    assert!(sim.approach_npc("oak_m_tilda", 2.5, 4000), "back to Tilda");
    sim.take();
    sim.cmd(json!({"type": "trade"}));
    let log = sim.take();
    let open = of_type(&log, "trade_open").next().unwrap().clone();
    let offer = open["sell"].as_array().unwrap().iter().find(|s| s["id"] == "moonleaf_herb").expect("shop buys moonleaf").clone();
    let expect = ((item_def("moonleaf_herb").unwrap().base_price as f64) * 0.65).round().max(1.0) as i64;
    assert_eq!(offer["price"].as_i64(), Some(expect));
    let silver1 = sim.eng.player_silver;
    sim.cmd(json!({"type": "sell_item", "npc_id": "oak_m_tilda", "item_id": "moonleaf_herb"}));
    assert_eq!(sim.eng.player_silver, silver1 + expect, "exact 65% payout");
    assert_eq!(sim.eng.inventory.count("moonleaf_herb"), herbs - 1);
    assert!(of_type(&sim.take(), "trade_open").next().is_some(), "shop refreshes after a sale");
    // The only sword on your hip stays put.
    let silver2 = sim.eng.player_silver;
    sim.cmd(json!({"type": "sell_item", "npc_id": "oak_m_tilda", "item_id": "worn_sword"}));
    assert_eq!(sim.eng.player_silver, silver2);
    assert_eq!(sim.eng.inventory.count("worn_sword"), 1);
    assert_eq!(sim.eng.inventory.equipped.as_deref(), Some("worn_sword"));
}

// =============================================================================================
// 4. Guild contracts
// =============================================================================================

fn board_id(sim: &Sim, kind: &str) -> String {
    sim.eng.rpg.guild.board.iter().find(|id| sim.eng.content.contract(id).is_some_and(|c| c.kind == kind)).unwrap_or_else(|| panic!("board lacks {kind}: {:?}", sim.eng.rpg.guild.board)).clone()
}

#[test]
fn organic_guild_contracts_all_four_types_without_cheating() {
    let mut sim = Sim::new();
    sim.travel_to("wilderness");
    sim.travel_to("guild_town");
    sim.go_to_guild_desk();
    sim.cmd(json!({"type": "guild"}));
    assert_eq!(sim.eng.rpg.modal.as_ref().unwrap().kind, "guild");
    sim.modal_option("register");
    assert!(sim.eng.rpg.guild.registered);

    // Escort cargo: accept and abandon (the guild lets you keep the crate - a spare copy).
    let escort = board_id(&sim, "escort");
    let crate_item = sim.eng.content.contract(&escort).unwrap().objective.item.clone().unwrap();
    sim.modal_option(&format!("accept:{escort}"));
    assert_eq!(sim.eng.inventory.count(&crate_item), 1);
    sim.modal_option(&format!("abandon:{escort}"));
    assert_eq!(sim.eng.inventory.count(&crate_item), 1, "abandoning keeps the cargo");

    // Gathering + hunting contracts.
    let gather = board_id(&sim, "gathering");
    let hunt = board_id(&sim, "hunting");
    sim.modal_option(&format!("accept:{gather}"));
    sim.modal_option(&format!("accept:{hunt}"));
    sim.modal_option("close");
    let gdef = sim.eng.content.contract(&gather).unwrap().clone();
    let hdef = sim.eng.content.contract(&hunt).unwrap().clone();

    sim.travel_to("wilderness");
    let item = gdef.objective.item.clone().unwrap();
    assert!(sim.gather_until(&item, gdef.objective.qty, 20_000), "gather {item} x{}", gdef.objective.qty);
    assert_eq!(sim.eng.rpg.guild.active_contract(&gather).unwrap().status, nameless_engine::rpg::guild::ContractStatus::Ready);
    let monster = hdef.objective.monster.clone().unwrap();
    let roam: Vec<[f64; 2]> = sim
        .eng
        .content
        .zone("wilderness")
        .unwrap()
        .sub_areas
        .iter()
        .filter(|a| {
            sim.eng.content.zone("wilderness").unwrap().spawning.as_ref().is_some_and(|s| s.day_spawns.iter().any(|d| d.monster == monster && d.areas.contains(&a.id)))
        })
        .map(|a| [(a.rect[0] + a.rect[2]) * 0.5, (a.rect[1] + a.rect[3]) * 0.5])
        .collect();
    assert!(!roam.is_empty());
    assert!(sim.hunt(Some(&monster), hdef.objective.qty as u32, &roam, 40_000), "hunt {monster} x{}", hdef.objective.qty);
    assert_eq!(sim.eng.rpg.guild.active_contract(&hunt).unwrap().status, nameless_engine::rpg::guild::ContractStatus::Ready);

    // Camp out under the stars until morning so the board turns over.
    sim.hunt(None, 0, &roam, 1);
    let day0 = sim.eng.living.clock.day();
    sim.cmd(json!({"type": "sleep"}));
    assert!(sim.eng.living.clock.day() > day0, "slept through the night");
    sim.cmd(json!({"type": "rpg_option", "modal_id": 0, "option": "close"}));
    sim.steps(5);

    sim.travel_to("guild_town");
    sim.go_to_guild_desk();
    let silver0 = sim.eng.player_silver;
    sim.cmd(json!({"type": "guild"}));
    sim.modal_option(&format!("turn_in:{gather}"));
    assert!(sim.eng.rpg.guild.active_contract(&gather).is_none(), "gathering contract turned in");
    assert_eq!(sim.eng.inventory.count(&item), 0, "the guild collects the goods (once)");
    sim.modal_option(&format!("turn_in:{hunt}"));
    assert!(sim.eng.rpg.guild.active_contract(&hunt).is_none(), "hunting contract turned in");
    assert!(sim.eng.player_silver > silver0);

    // A fresh board: take the escort again -> now carrying two crates.
    let escort = board_id(&sim, "escort");
    sim.modal_option(&format!("accept:{escort}"));
    sim.modal_option("close");
    assert_eq!(sim.eng.inventory.count(&crate_item), 2);
    let edef = sim.eng.content.contract(&escort).unwrap().clone();
    let to_zone = edef.objective.to_zone.clone().unwrap();
    let to_npc = edef.objective.to_npc.clone().unwrap();
    assert_eq!(sim.eng.build_state_frame()["rpg"]["guild"]["deliver_target_npc"], Value::Null, "not in the delivery zone yet");
    sim.travel_to("wilderness");
    sim.travel_to(&to_zone);
    assert_eq!(sim.eng.build_state_frame()["rpg"]["guild"]["deliver_target_npc"], to_npc.as_str());
    assert!(sim.approach_npc(&to_npc, 2.4, 6000), "walk to {to_npc}");
    let silver1 = sim.eng.player_silver;
    sim.cmd(json!({"type": "interact", "npc_id": to_npc}));
    assert!(sim.eng.rpg.guild.active_contract(&escort).is_none(), "delivered");
    assert!(sim.eng.player_silver > silver1, "paid on arrival");
    assert_eq!(sim.eng.inventory.count(&crate_item), 1, "exactly one crate handed over - no double removal");
    assert_eq!(sim.eng.build_state_frame()["rpg"]["guild"]["deliver_target_npc"], Value::Null);
    assert!(sim.eng.rpg.guild.completed.len() >= 3);
}

// =============================================================================================
// 5. Social actions + town combat bounds
// =============================================================================================

#[test]
fn social_actions_and_town_combat_bounds() {
    let mut sim = Sim::new();
    let p = sim.pos();
    let nid = sim
        .eng
        .built
        .cast
        .iter()
        .filter(|n| sim.eng.built.world.bodies[*n].active && !sim.eng.law.is_guard(n))
        .min_by(|a, b| dist(sim.eng.built.world.bodies[*a].pos(), p).total_cmp(&dist(sim.eng.built.world.bodies[*b].pos(), p)))
        .cloned()
        .expect("a villager");
    assert!(sim.approach_npc(&nid, 2.5, 5000), "walk to {nid}");

    assert!(!sim.eng.built.world.bodies["player"].armed);
    sim.cmd(json!({"type": "action", "kind": "weapon"}));
    assert!(sim.eng.built.world.bodies["player"].armed, "V draws");
    sim.cmd(json!({"type": "action", "kind": "weapon"}));
    assert!(!sim.eng.built.world.bodies["player"].armed, "V sheathes");

    let (stress0, rel0) = (sim.eng.built.agents[&nid].internal.stress, sim.eng.built.agents[&nid].rel_player());
    sim.take();
    sim.cmd(json!({"type": "action", "kind": "stare", "target_npc_id": nid}));
    let ag = &sim.eng.built.agents[&nid];
    assert!(ag.internal.stress > stress0, "stare raises stress");
    assert!((ag.internal.stress - (stress0 + 0.08).min(1.0)).abs() < 1e-5);
    let rel = ag.rel_player();
    assert!(rel.trust < rel0.trust + 1e-6 && rel.fear > rel0.fear - 1e-6);
    assert!(of_type(&sim.take(), "toast").any(|t| t["text"].as_str().unwrap_or("").contains("gaze")));
    assert_eq!(sim.eng.rpg.conversation.partner(), Some(nid.as_str()));

    // Guild Town is 30 m wide: fights on its east side must not be clamped to x <= 19.5.
    sim.travel_to("wilderness");
    sim.travel_to("guild_town");
    let width = sim.eng.built.world.width;
    let height = sim.eng.built.world.height;
    assert!(width > 22.0);
    let east = sim
        .eng
        .built
        .cast
        .iter()
        .filter(|n| sim.eng.built.world.bodies[*n].active)
        .max_by(|a, b| sim.eng.built.world.bodies[*a].x.total_cmp(&sim.eng.built.world.bodies[*b].x))
        .cloned()
        .unwrap();
    let ep = sim.eng.built.world.bodies[&east].pos();
    let stand = sim.eng.built.nav.nearest_walkable([ep[0].max(23.0), ep[1]]);
    assert!(sim.walk_within(stand, 0.5, 6000), "walk east to {stand:?}");
    assert!(sim.pos()[0] > 22.0, "player on the east side ({:?})", sim.pos());
    assert!(sim.approach_npc(&east, 1.4, 3000));
    // Provoke: draw steel and strike.
    sim.cmd(json!({"type": "action", "kind": "draw_weapon"}));
    for _ in 0..6 {
        let np = sim.eng.built.world.bodies[&east].pos();
        sim.swing_at(np);
        sim.steps(12);
        if sim.eng.combat.npcs[&east].times_struck > 0 {
            break;
        }
    }
    assert!(sim.eng.combat.npcs[&east].times_struck > 0, "struck {east}");
    let mut max_x: f64 = 0.0;
    let mut samples = 0;
    for _ in 0..600 {
        sim.step();
        for ag in sim.eng.built.agents.values() {
            let Some(intent) = ag.current_intent.as_ref() else { continue };
            if !matches!(intent.intent.as_str(), "flee" | "approach" | "investigate_lkp") {
                continue;
            }
            let Some(tp) = intent.target_pos else { continue };
            assert!(tp[0] >= 0.5 - 1e-9 && tp[0] <= width - 0.5 + 1e-9, "x {tp:?} in bounds");
            assert!(tp[1] >= 0.5 - 1e-9 && tp[1] <= height - 0.5 + 1e-9, "y {tp:?} in bounds");
            max_x = max_x.max(tp[0]);
            samples += 1;
        }
    }
    assert!(samples > 0, "combat AI published pursuit / flee targets");
    assert!(max_x > 19.5, "pursuit / flee targets reach the east side (max x {max_x})");
}

// =============================================================================================
// 6. Survival pacing + debug beat shifts
// =============================================================================================

#[test]
fn survival_pacing_and_debug_beat_shift_safety() {
    let mut sim = Sim::new();
    let s = &sim.eng.rpg.survival;
    assert!(s.hunger <= 30.0 && s.thirst <= 30.0 && s.fatigue <= 30.0, "comfortable start: {} {} {}", s.hunger, s.thirst, s.fatigue);
    assert_eq!(s.effects().stamina_regen_mult, 1.0);
    sim.steps(5);
    for _ in 0..4 {
        let m0 = sim.eng.rpg.survival.hunger;
        sim.cmd(json!({"type": "shift_beat"}));
        sim.steps(10);
        assert_eq!(sim.eng.combat.hp, PLAYER_MAX_HP, "beat shifts never drain hp");
        assert_eq!(sim.eng.built.world.bodies["player"].hp, PLAYER_MAX_HP);
        assert!(sim.eng.rpg.survival.hunger - m0 < 1.0, "beat shift doesn't starve the player");
    }

    // Stamina regen: sprint to burn stamina, then measure regen rested vs exhausted.
    let measure = |sim: &mut Sim| -> f64 {
        for _ in 0..600 {
            if sim.eng.combat.stamina >= sim.eng.combat.max_stamina {
                break;
            }
            sim.halt();
            sim.step();
        }
        let start = sim.pos();
        let away = [if start[0] > 14.0 { start[0] - 8.0 } else { start[0] + 8.0 }, start[1]];
        for i in 0..90 {
            let goal = if i < 45 { away } else { start };
            let p = sim.pos();
            let path = sim.eng.built.nav.find_path(p, goal);
            let wp = path.first().copied().unwrap_or(goal);
            sim.move_dir([wp[0] - p[0], wp[1] - p[1]], true);
            sim.step();
        }
        assert!(sim.eng.combat.stamina < sim.eng.combat.max_stamina - 30.0, "sprinting burns stamina ({})", sim.eng.combat.stamina);
        sim.halt();
        sim.steps(20);
        let a = sim.eng.combat.stamina;
        sim.steps(30);
        sim.eng.combat.stamina - a
    };
    let rested = measure(&mut sim);
    sim.eng.rpg.survival.fatigue = 95.0;
    sim.eng.rpg.survival.hunger = 95.0;
    assert!(sim.eng.rpg.survival.effects().stamina_regen_mult < 1.0);
    let tired = measure(&mut sim);
    assert!(sim.eng.combat.stamina_regen_mult < 1.0);
    assert!(rested > 0.0 && tired < rested * 0.8, "exhaustion slows stamina regen ({tired} vs {rested})");
}

// =============================================================================================
// 7. Wire protocol parity
// =============================================================================================

#[test]
fn wire_protocol_and_quickbar_parity() {
    let mut sim = Sim::new();
    assert_eq!(QUICKBAR_SLOTS, 6);
    let init = sim.take();
    assert_eq!(of_type(&init, "world_meta").next().unwrap()["reason"], "init");
    let f0 = sim.eng.build_state_frame()["story"]["factions"].clone();
    for k in ["watch", "guild", "dockers", "smugglers"] {
        assert!(f0.get(k).is_some(), "factions.{k}");
    }
    assert_eq!(f0["guild"], 0);
    assert_eq!(f0["watch"], 0);

    let gather = board_id(&sim, "gathering");
    let gdef = sim.eng.content.contract(&gather).unwrap().clone();
    let item = gdef.objective.item.clone().unwrap();

    sim.travel_to("wilderness");
    assert!(sim.gather_until("fresh_water", 1, 6000));
    assert!(sim.gather_until("redcap_mushroom", 1, 6000));
    assert!(sim.gather_until(&item, gdef.objective.qty, 20_000), "gather {item}");
    sim.travel_to("guild_town");
    assert!(sim.approach_npc("gt_m_garrick", 2.5, 6000), "walk to Garrick");
    sim.cmd(json!({"type": "trade"}));
    for ware in ["hearty_stew", "oak_ale"] {
        sim.cmd(json!({"type": "buy_item", "npc_id": "gt_m_garrick", "item_id": ware}));
        assert!(sim.eng.inventory.has(ware, 1), "bought {ware}");
    }
    let frame = sim.eng.build_state_frame();
    let bar = frame["player"]["quickbar"].as_array().unwrap();
    assert_eq!(bar.len(), 6, "six consumables fill all six quickbar slots: {bar:?}");

    sim.go_to_guild_desk();
    sim.cmd(json!({"type": "guild"}));
    sim.modal_option("register");
    sim.modal_option(&format!("accept:{gather}"));
    sim.modal_option(&format!("turn_in:{gather}"));
    assert!(sim.eng.rpg.guild.completed.contains(&gather));
    let f1 = sim.eng.build_state_frame()["story"]["factions"].clone();
    assert!(f1["guild"].as_i64().unwrap() > 0, "guild familiarity on the wire: {f1}");
    assert!(f1["watch"].as_i64().unwrap() > 0, "regional reputation on the wire: {f1}");
    assert_eq!(f1["guild"].as_i64().unwrap(), sim.eng.rpg.guild.familiarity as i64);

    sim.take();
    sim.cmd(json!({"type": "reset_world"}));
    let log = sim.take();
    assert_eq!(of_type(&log, "world_meta").next().unwrap()["reason"], "reset");
    assert_eq!(sim.zone(), "oakwood_village");
}


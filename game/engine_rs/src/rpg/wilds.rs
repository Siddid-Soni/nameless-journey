//! Wilderness simulation (`ZoneType::Wilderness`), entirely data-driven from the wilderness zone
//! file + `monsters.json`: day/night spawn tables per sub-area, monster AI ([`crate::rpg::combat`]),
//! gatherable resource nodes, daytime caravans racing the dusk, camping (tent / campfire / snares),
//! bounty hunters, and the deterministic overnight camp simulation.
//!
//! Positions live in the wilderness zone's own `World` frame. Spawning is gated on
//! `ZoneType::monsters_allowed()`, so towns are monster-free by construction: calls made with
//! `ZoneType::TownSafe` are refused, and leaving the wilds despawns every hunter/monster target.

use crate::content::{CaravanDef, Content, HuntersDef, MonsterDef, ResourceNodeDef, SpawningDef, SubAreaDef, rect_contains};
use crate::rpg::clock::{is_night, minute_of_day};
use crate::rpg::combat::{AiContext, Monster, MonsterStrike, apply_hit, in_swing_arc, roll_loot, step_monster};
use crate::rpg::rng::DetRng;
use crate::rpg::zones::ZoneType;
use crate::sim::types::dist2d;
use crate::sim::world::World;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Arc;

pub const CAMPFIRE_BURN_MIN: f64 = 180.0;
pub const TRAP_TRIGGER_M: f64 = 0.9;
pub const TRAP_DAMAGE: f64 = 40.0;
pub const MAX_HUNTERS: usize = 2;
pub const MAX_TRAPS: usize = 3;
pub const GATHER_RANGE_M: f64 = 1.7;
pub const HUNTER_SPEED: f64 = 2.9;

/// Static wilderness configuration from content.
#[derive(Debug, Clone)]
pub struct WildConfig {
    pub zone_id: String,
    pub size: [f64; 2],
    pub sub_areas: Vec<SubAreaDef>,
    pub spawning: Option<SpawningDef>,
    pub monsters: HashMap<String, MonsterDef>,
    pub nodes: Vec<ResourceNodeDef>,
    pub caravans: Vec<CaravanDef>,
    pub gates: HashMap<String, [f64; 2]>,
    pub hunters: HuntersDef,
    pub hunter_demand: String,
    pub dusk_minute: f64,
}

impl WildConfig {
    /// The first wilderness zone in content (empty config if the world has none).
    pub fn from_content(c: &Content) -> Self {
        let z = c.zones.iter().find(|z| !z.is_town());
        Self {
            zone_id: z.map(|z| z.id.clone()).unwrap_or_default(),
            size: z.map(|z| z.size_m).unwrap_or([1.0, 1.0]),
            sub_areas: z.map(|z| z.sub_areas.clone()).unwrap_or_default(),
            spawning: z.and_then(|z| z.spawning.clone()),
            monsters: c.monsters.iter().map(|m| (m.id.clone(), m.clone())).collect(),
            nodes: z.map(|z| z.resource_nodes.clone()).unwrap_or_default(),
            caravans: z.map(|z| z.caravans.clone()).unwrap_or_default(),
            gates: z.map(|z| z.gates.iter().map(|g| (g.id.clone(), g.pos)).collect()).unwrap_or_default(),
            hunters: c.world.hunters.clone(),
            hunter_demand: c.lines.hunters.get("demand").cloned().unwrap_or_else(|| "Pay {bounty} silver or fight.".into()),
            dusk_minute: c.world.clock.dusk_minute,
        }
    }

    pub fn contains(&self, p: [f64; 2]) -> bool {
        p[0] >= 0.0 && p[1] >= 0.0 && p[0] <= self.size[0] && p[1] <= self.size[1]
    }

    pub fn area_label(&self, p: [f64; 2]) -> String {
        self.sub_areas.iter().find(|a| rect_contains(&a.rect, p)).map(|a| a.label.clone()).unwrap_or_else(|| "the wilds".into())
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct BountyHunter {
    pub id: String,
    pub name: String,
    pub pos: [f64; 2],
    pub hp: f64,
    pub cooldown: i64,
    pub demanded: bool,
    pub hit_flash: i64,
}

#[derive(Debug, Clone, Serialize)]
pub struct Trap {
    pub id: String,
    pub pos: [f64; 2],
    pub armed: bool,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct Camp {
    pub tent: Option<[f64; 2]>,
    pub campfire: Option<[f64; 2]>,
    /// Absolute clock minute the fire burns out.
    pub fire_until: f64,
    pub traps: Vec<Trap>,
}

impl Camp {
    pub fn fire_lit(&self, minutes: f64) -> bool {
        self.campfire.is_some() && minutes < self.fire_until
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct NodeState {
    pub id: String,
    pub item: String,
    pub prop: String,
    pub pos: [f64; 2],
    /// Absolute clock minute the node is gatherable again.
    pub ready_at: f64,
}

#[derive(Debug, Clone, Serialize)]
pub enum WildEvent {
    PlayerHit { id: String, by: String, damage: f64, from: [f64; 2] },
    MonsterSpawned { id: String, kind: String, name: String, area: String },
    MonsterKilled { id: String, kind: String, name: String, pos: [f64; 2], loot: Vec<(String, i32)> },
    TrapSprung { trap: String, victim: String, killed: bool },
    HunterArrived { id: String, name: String },
    HunterDemand { id: String, bounty: i64 },
    HunterDown { id: String },
    Toast(String),
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SleepReport {
    pub hours: f64,
    pub attacks: u32,
    pub damage: f64,
    pub trap_kills: u32,
    pub woke_early: bool,
    pub camp_stolen: Option<(String, i64)>,
}

/// One landed sword hit (for client VFX / toasts).
#[derive(Debug, Clone, Serialize)]
pub struct SwingHit {
    pub target_id: String,
    pub name: String,
    pub damage: f64,
    pub pos: [f64; 2],
    pub killed: bool,
}

#[derive(Debug, Clone)]
pub struct WildernessZone {
    pub cfg: Arc<WildConfig>,
    pub player_pos: [f64; 2],
    pub player_facing: f64,
    pub monsters: Vec<Monster>,
    pub hunters: Vec<BountyHunter>,
    pub camp: Camp,
    pub nodes: Vec<NodeState>,
    pub events: Vec<WildEvent>,
    rng: DetRng,
    next_id: u64,
    last_spawn_check: i64,
    pub hunters_spawned_at_min: f64,
    pub kills: u32,
    pub kills_by_kind: HashMap<String, u32>,
    /// Monsters ever spawned by time window (`day` / `night`) — telemetry + danger tests.
    pub spawned_day: u32,
    pub spawned_night: u32,
    pub spawned_strength_day: f64,
    pub spawned_strength_night: f64,
}

impl WildernessZone {
    pub fn new(cfg: Arc<WildConfig>, seed: u64) -> Self {
        let nodes = cfg.nodes.iter().map(|n| NodeState { id: n.id.clone(), item: n.item.clone(), prop: n.prop.clone(), pos: n.pos, ready_at: f64::NEG_INFINITY }).collect();
        Self {
            cfg,
            player_pos: [0.0, 0.0],
            player_facing: 0.0,
            monsters: Vec::new(),
            hunters: Vec::new(),
            camp: Camp::default(),
            nodes,
            events: Vec::new(),
            rng: DetRng::new(seed, 0x57_11D5),
            next_id: 0,
            last_spawn_check: 0,
            hunters_spawned_at_min: f64::NEG_INFINITY,
            kills: 0,
            kills_by_kind: HashMap::new(),
            spawned_day: 0,
            spawned_night: 0,
            spawned_strength_day: 0.0,
            spawned_strength_night: 0.0,
        }
    }

    pub fn reset(&mut self, seed: u64) {
        *self = Self::new(self.cfg.clone(), seed);
    }

    fn id(&mut self, prefix: &str) -> String {
        self.next_id += 1;
        format!("{prefix}{}", self.next_id)
    }

    pub fn enter(&mut self, player_pos: [f64; 2]) {
        self.player_pos = player_pos;
    }

    /// Leaving the wilds: hostiles lose their target (they never follow into town).
    pub fn exit(&mut self) {
        self.hunters.clear();
        self.monsters.clear();
    }

    /// Spawn a monster; refused outside the wilderness (the monster boundary).
    pub fn spawn_monster(&mut self, zone: ZoneType, kind: &str, pos: [f64; 2], tick: i64) -> Result<String, String> {
        if !zone.monsters_allowed() {
            return Err(format!("monsters may not spawn in {}", zone.as_str()));
        }
        if !self.cfg.contains(pos) {
            return Err("monster spawn outside the wilderness frame".into());
        }
        let def = self.cfg.monsters.get(kind).cloned().ok_or_else(|| format!("unknown monster {kind:?}"))?;
        let id = self.id("m");
        let night = matches!(def.time_window, crate::content::TimeWindow::Night);
        let strength = def.hp * def.damage;
        if night {
            self.spawned_night += 1;
            self.spawned_strength_night += strength;
        } else {
            self.spawned_day += 1;
            self.spawned_strength_day += strength;
        }
        let area = self.cfg.area_label(pos);
        self.monsters.push(Monster::new(id.clone(), &def, pos, tick));
        self.events.push(WildEvent::MonsterSpawned { id: id.clone(), kind: kind.into(), name: def.name.clone(), area });
        Ok(id)
    }

    /// Spawn bounty hunters; refused outside the wilderness or below the wanted threshold.
    pub fn spawn_hunters(&mut self, zone: ZoneType, wanted_level: i32, bounty: i64, minutes: f64) -> usize {
        if !zone.monsters_allowed() || wanted_level < crate::rpg::reputation::HUNTER_WANTED_THRESHOLD {
            return 0;
        }
        if minutes - self.hunters_spawned_at_min < 120.0 || !self.hunters.is_empty() {
            return 0;
        }
        self.hunters_spawned_at_min = minutes;
        let names = if self.cfg.hunters.names.is_empty() { vec!["Bounty Hunter".to_string()] } else { self.cfg.hunters.names.clone() };
        let n = if bounty >= 60 { 2 } else { 1 }.min(MAX_HUNTERS);
        // Hunters come down the road from the far end.
        let far = self.cfg.gates.values().copied().max_by(|a, b| dist2d(*a, self.player_pos).total_cmp(&dist2d(*b, self.player_pos))).unwrap_or([self.cfg.size[0] - 2.0, self.cfg.size[1] * 0.5]);
        for i in 0..n {
            let id = self.id("h");
            let name = names[i % names.len()].clone();
            let pos = [far[0] - (i as f64) * 1.2 * far[0].signum(), far[1] + i as f64 * 1.4];
            self.hunters.push(BountyHunter { id: id.clone(), name: name.clone(), pos: self.clamp(pos, 0.5), hp: self.cfg.hunters.hp, cooldown: 30, demanded: false, hit_flash: 0 });
            self.events.push(WildEvent::HunterArrived { id, name });
        }
        n
    }

    fn clamp(&self, p: [f64; 2], m: f64) -> [f64; 2] {
        [p[0].clamp(m, self.cfg.size[0] - m), p[1].clamp(m, self.cfg.size[1] - m)]
    }

    pub fn place_tent(&mut self, zone: ZoneType) -> Result<(), String> {
        if !zone.camping_allowed() {
            return Err("Tents can only be pitched in the wilderness.".into());
        }
        self.camp.tent = Some(self.clamp([self.player_pos[0] + 0.8, self.player_pos[1]], 0.6));
        Ok(())
    }

    pub fn build_campfire(&mut self, zone: ZoneType, minutes: f64) -> Result<(), String> {
        if !zone.camping_allowed() {
            return Err("Campfires are only allowed in the wilderness.".into());
        }
        self.camp.campfire = Some(self.clamp([self.player_pos[0], self.player_pos[1] - 0.9], 0.6));
        self.camp.fire_until = minutes + CAMPFIRE_BURN_MIN;
        Ok(())
    }

    pub fn place_trap(&mut self, zone: ZoneType) -> Result<(), String> {
        if !zone.camping_allowed() {
            return Err("Traps can only be set in the wilderness.".into());
        }
        if self.camp.traps.iter().filter(|t| t.armed).count() >= MAX_TRAPS {
            return Err("You already have three snares set.".into());
        }
        let id = self.id("t");
        let ang = self.player_facing;
        let pos = self.clamp([self.player_pos[0] + ang.cos() * 1.2, self.player_pos[1] + ang.sin() * 1.2], 0.4);
        self.camp.traps.push(Trap { id, pos, armed: true });
        Ok(())
    }

    pub fn near_campfire(&self, minutes: f64) -> bool {
        self.camp.fire_lit(minutes) && self.camp.campfire.is_some_and(|c| dist2d(c, self.player_pos) <= 2.2)
    }

    pub fn near_tent(&self) -> bool {
        self.camp.tent.is_some_and(|t| dist2d(t, self.player_pos) <= 2.2)
    }

    /// Strongest monster threat (hp x damage) currently alive.
    pub fn alive_strength(&self) -> f64 {
        self.monsters.iter().filter_map(|m| self.cfg.monsters.get(&m.kind)).map(|d| d.hp * d.damage).sum()
    }

    fn try_spawn(&mut self, world: &World, tick: i64, minutes: f64) {
        let Some(sp) = self.cfg.spawning.clone() else { return };
        let night = is_night(minutes);
        let cap = if night { sp.max_alive.night } else { sp.max_alive.day };
        if self.monsters.iter().filter(|m| !m.retreating()).count() >= cap {
            return;
        }
        let rules = if night { &sp.night_spawns } else { &sp.day_spawns };
        let total: u32 = rules.iter().map(|r| r.weight).sum();
        if total == 0 {
            return;
        }
        let mut pick = (self.rng.next_u64() % total as u64) as u32;
        let Some(rule) = rules.iter().find(|r| {
            if pick < r.weight {
                true
            } else {
                pick -= r.weight;
                false
            }
        }) else {
            return;
        };
        let bonus = if night && self.camp.fire_lit(minutes) { sp.campfire_spawn_bonus } else { 0.0 };
        if !self.rng.chance((rule.chance + bonus) as f32) {
            return;
        }
        let areas: Vec<&SubAreaDef> = rule.areas.iter().filter_map(|a| self.cfg.sub_areas.iter().find(|s| &s.id == a)).collect();
        let Some(area) = self.rng.pick(&areas).copied() else { return };
        let r = area.rect;
        for _ in 0..8 {
            let p = [r[0] + self.rng.next_f64() * (r[2] - r[0]), r[1] + self.rng.next_f64() * (r[3] - r[1])];
            let p = self.clamp(p, 0.6);
            let p = world.resolve_circle(p[0], p[1], 0.45);
            if dist2d(p, self.player_pos) >= sp.min_player_distance_m && self.cfg.contains(p) {
                let monster = rule.monster.clone();
                let _ = self.spawn_monster(ZoneType::Wilderness, &monster, p, tick);
                return;
            }
        }
    }

    /// Per-tick wilderness simulation (only while the player is in the wilds).
    #[allow(clippy::too_many_arguments)]
    pub fn step(&mut self, tick: i64, dt: f64, world: &World, player_pos: [f64; 2], player_facing: f64, player_alive: bool, minutes: f64, wanted_level: i32, bounty: i64) {
        self.player_pos = player_pos;
        self.player_facing = player_facing;
        let night = is_night(minutes);
        let fire = self.camp.fire_lit(minutes);
        let check = self.cfg.spawning.as_ref().map(|s| (s.check_interval_s * 30.0) as i64).unwrap_or(150).max(1);
        if tick - self.last_spawn_check >= check {
            self.last_spawn_check = tick;
            if player_alive {
                self.try_spawn(world, tick, minutes);
            }
            self.spawn_hunters(ZoneType::Wilderness, wanted_level, bounty, minutes);
        }

        let ctx = AiContext { tick, dt, night, player_pos, player_alive, campfire: if fire { self.camp.campfire } else { None }, bounds: self.cfg.size };
        let mut strikes: Vec<MonsterStrike> = Vec::new();
        let cfg = self.cfg.clone();
        for m in &mut self.monsters {
            let Some(def) = cfg.monsters.get(&m.kind) else { continue };
            if let Some(s) = step_monster(m, def, &ctx, world, &mut self.rng) {
                strikes.push(s);
            }
        }
        for s in strikes {
            self.events.push(WildEvent::PlayerHit { id: s.monster_id, by: s.name, damage: s.damage, from: s.from });
        }
        self.trigger_traps();
        // Retreating monsters despawn once far away or at the frame edge.
        let size = self.cfg.size;
        self.monsters.retain(|m| {
            let edge = m.pos[0] <= 0.7 || m.pos[1] <= 0.7 || m.pos[0] >= size[0] - 0.7 || m.pos[1] >= size[1] - 0.7;
            !(m.retreating() && (edge || dist2d(m.pos, player_pos) > 16.0))
        });

        // Hunters: close in, demand the bounty once, then fight.
        let mut hunter_hits = Vec::new();
        for h in &mut self.hunters {
            h.cooldown = (h.cooldown - 1).max(0);
            h.hit_flash = (h.hit_flash - 1).max(0);
            let d = dist2d(h.pos, player_pos);
            if d > 1.0 {
                let step = (HUNTER_SPEED * dt).min(d - 0.9);
                let np = [h.pos[0] + (player_pos[0] - h.pos[0]) / d * step, h.pos[1] + (player_pos[1] - h.pos[1]) / d * step];
                h.pos = world.resolve_circle(np[0], np[1], 0.35);
            }
            if d <= 2.5 && !h.demanded {
                h.demanded = true;
                h.cooldown = 120;
                self.events.push(WildEvent::HunterDemand { id: h.id.clone(), bounty });
            } else if h.demanded && d <= 1.3 && h.cooldown == 0 {
                h.cooldown = 45;
                hunter_hits.push((h.id.clone(), h.name.clone(), self.cfg.hunters.damage, h.pos));
            }
        }
        for (id, by, damage, from) in hunter_hits {
            self.events.push(WildEvent::PlayerHit { id, by, damage, from });
        }
    }

    fn trigger_traps(&mut self) {
        let mut sprung = Vec::new();
        for t in self.camp.traps.iter_mut().filter(|t| t.armed) {
            if let Some(m) = self.monsters.iter_mut().find(|m| dist2d(m.pos, t.pos) <= TRAP_TRIGGER_M) {
                t.armed = false;
                m.hp -= TRAP_DAMAGE;
                m.state = crate::rpg::combat::MonsterState::Retreat;
                sprung.push((t.id.clone(), m.id.clone(), m.hp <= 0.0));
            }
        }
        for (trap, victim, killed) in sprung {
            self.events.push(WildEvent::TrapSprung { trap, victim: victim.clone(), killed });
            if killed {
                self.kill(&victim);
            }
        }
    }

    fn kill(&mut self, id: &str) {
        let Some(i) = self.monsters.iter().position(|m| m.id == id) else { return };
        let m = self.monsters.remove(i);
        let loot = self.cfg.monsters.get(&m.kind).map(|d| roll_loot(d, &mut self.rng)).unwrap_or_default();
        self.kills += 1;
        *self.kills_by_kind.entry(m.kind.clone()).or_insert(0) += 1;
        self.events.push(WildEvent::MonsterKilled { id: m.id, kind: m.kind, name: m.name, pos: m.pos, loot });
    }

    /// The knight's sword swing: every monster / hunter inside the arc takes the hit.
    pub fn player_swing(&mut self, world: &World, origin: [f64; 2], facing: f64, damage: f64, reach: f64, arc_deg: f64, knockback: f64) -> Vec<SwingHit> {
        let mut hits = Vec::new();
        let mut killed = Vec::new();
        let cfg = self.cfg.clone();
        for m in &mut self.monsters {
            let Some(def) = cfg.monsters.get(&m.kind) else { continue };
            if in_swing_arc(origin, facing, reach, arc_deg, m.pos, def.radius_m) && world.has_los(origin, m.pos) {
                apply_hit(m, def, origin, damage, knockback);
                let dead = m.hp <= 0.0;
                hits.push(SwingHit { target_id: m.id.clone(), name: m.name.clone(), damage, pos: m.pos, killed: dead });
                if dead {
                    killed.push(m.id.clone());
                }
            }
        }
        for id in killed {
            self.kill(&id);
        }
        let mut down = Vec::new();
        for h in &mut self.hunters {
            if in_swing_arc(origin, facing, reach, arc_deg, h.pos, 0.35) && world.has_los(origin, h.pos) {
                h.hp -= damage;
                h.demanded = true;
                h.hit_flash = crate::rpg::combat::HIT_FLASH_TICKS;
                hits.push(SwingHit { target_id: h.id.clone(), name: h.name.clone(), damage, pos: h.pos, killed: h.hp <= 0.0 });
                if h.hp <= 0.0 {
                    down.push(h.id.clone());
                }
            }
        }
        for id in down {
            self.hunters.retain(|h| h.id != id);
            self.events.push(WildEvent::HunterDown { id });
        }
        hits
    }

    /// A parried attacker reels: its next strike is delayed and it is shoved back from the player.
    pub fn stagger_attacker(&mut self, id: &str, player_pos: [f64; 2]) {
        let size = self.cfg.size;
        if let Some(m) = self.monsters.iter_mut().find(|m| m.id == id) {
            m.cooldown = m.cooldown.max(45);
            m.windup_left = 0;
            m.state = crate::rpg::combat::MonsterState::Chase;
            m.hit_flash = crate::rpg::combat::HIT_FLASH_TICKS;
            let (dx, dy) = (m.pos[0] - player_pos[0], m.pos[1] - player_pos[1]);
            let d = (dx * dx + dy * dy).sqrt();
            if d > 1e-6 {
                m.pos = [
                    (m.pos[0] + dx / d * 0.35).clamp(0.5, (size[0] - 0.5).max(0.5)),
                    (m.pos[1] + dy / d * 0.35).clamp(0.5, (size[1] - 0.5).max(0.5)),
                ];
            }
            return;
        }
        if let Some(h) = self.hunters.iter_mut().find(|h| h.id == id) {
            h.cooldown = h.cooldown.max(45);
            h.hit_flash = crate::rpg::combat::HIT_FLASH_TICKS;
        }
    }

    pub fn hunter_adjacent(&self) -> bool {
        self.hunters.iter().any(|h| dist2d(h.pos, self.player_pos) <= 3.0)
    }

    /// Paying the bounty to a hunter: hunters stand down and leave.
    pub fn hunters_paid_off(&mut self) {
        self.hunters.clear();
    }

    pub fn hunter_demand_line(&self, bounty: i64) -> String {
        self.cfg.hunter_demand.replace("{bounty}", &bounty.to_string())
    }

    /// Nearest ready resource node in reach.
    pub fn nearest_node(&self, pos: [f64; 2], minutes: f64) -> Option<&NodeState> {
        self.nodes.iter().filter(|n| minutes >= n.ready_at && dist2d(n.pos, pos) <= GATHER_RANGE_M).min_by(|a, b| dist2d(a.pos, pos).total_cmp(&dist2d(b.pos, pos)))
    }

    /// Gather from the nearest ready node: `(node id, item, qty)`.
    pub fn gather(&mut self, pos: [f64; 2], minutes: f64) -> Option<(String, String, i32)> {
        let id = self.nearest_node(pos, minutes)?.id.clone();
        let def = self.cfg.nodes.iter().find(|n| n.id == id)?.clone();
        let (lo, hi) = (def.qty[0].min(def.qty[1]), def.qty[0].max(def.qty[1]));
        let qty = self.rng.range_i64(lo as i64, hi as i64).max(1) as i32;
        let n = self.nodes.iter_mut().find(|n| n.id == id)?;
        n.ready_at = minutes + def.respawn_minutes;
        Some((id, def.item.clone(), qty))
    }

    /// Caravans on the road right now: `(id, label, pos, heading, hurrying)`.
    pub fn caravans_at(&self, minutes: f64) -> Vec<(String, String, [f64; 2], f64, bool, String)> {
        let m = minute_of_day(minutes);
        self.cfg
            .caravans
            .iter()
            .filter_map(|c| {
                let from = *self.cfg.gates.get(&c.from_gate)?;
                let to = *self.cfg.gates.get(&c.to_gate)?;
                let len = dist2d(from, to).max(1e-3);
                let elapsed = m - c.depart_minute;
                if elapsed < 0.0 {
                    return None;
                }
                // Past dusk the driver whips the team to reach the gate before dark.
                let dusk = self.cfg.dusk_minute - 60.0;
                let normal = (m.min(dusk) - c.depart_minute).max(0.0);
                let hurried = (m - dusk).max(0.0).min(elapsed);
                let travelled = (normal * c.speed_m_per_min + hurried * c.speed_m_per_min * 1.8).min(len + 0.01);
                if travelled >= len {
                    return None;
                }
                let k = travelled / len;
                let pos = [from[0] + (to[0] - from[0]) * k, from[1] + (to[1] - from[1]) * k];
                let heading = (to[1] - from[1]).atan2(to[0] - from[0]);
                Some((c.id.clone(), c.label.clone(), pos, heading, m > dusk, c.sprite_key.clone()))
            })
            .collect()
    }

    /// Deterministic overnight simulation in 30-minute steps while the knight sleeps at camp.
    pub fn simulate_night(&mut self, start_minutes: f64, hours: f64, in_tent: bool, thief: Option<(&str, i64)>) -> SleepReport {
        let mut rep = SleepReport { hours, ..Default::default() };
        let steps = (hours * 2.0).round() as i64;
        let tent_pos = self.camp.tent.unwrap_or(self.player_pos);
        let traps_near_tent = self.camp.traps.iter().filter(|t| t.armed && dist2d(t.pos, tent_pos) <= 4.0).count();
        for s in 0..steps {
            let m = start_minutes + 30.0 * s as f64;
            if !is_night(m) {
                continue;
            }
            let fire = self.camp.fire_lit(m);
            let p_visit = if fire { 0.22 } else { 0.08 };
            if self.rng.chance(p_visit) {
                if let Some(t) = self.camp.traps.iter_mut().find(|t| t.armed && dist2d(t.pos, tent_pos) <= 4.0) {
                    t.armed = false;
                    rep.trap_kills += 1;
                    self.kills += 1;
                } else {
                    rep.attacks += 1;
                    rep.damage += if in_tent { 8.0 } else { 15.0 };
                    if rep.attacks >= 2 {
                        rep.woke_early = true;
                        rep.hours = (s + 1) as f64 * 0.5;
                        break;
                    }
                }
            }
        }
        if let Some((thief_id, purse)) = thief {
            let guard = traps_near_tent > 0 || self.camp.fire_lit(start_minutes + 60.0);
            let p = if guard { 0.15 } else { 0.45 };
            if purse > 0 && self.rng.chance(p) {
                let amt = purse.min(self.rng.range_i64(3, 8));
                rep.camp_stolen = Some((thief_id.to_string(), amt));
            }
        }
        rep
    }

    pub fn to_wire(&self, minutes: f64) -> Value {
        json!({
            "zone_id": self.cfg.zone_id,
            "size": self.cfg.size,
            "player": [round2(self.player_pos[0]), round2(self.player_pos[1])],
            "facing": round2(self.player_facing),
            "area": self.cfg.area_label(self.player_pos),
            "night": is_night(minutes),
            "monsters": self.monsters.iter().map(|m| json!({
                "id": m.id, "kind": m.kind, "name": m.name, "sprite_key": m.sprite_key,
                "pos": [round2(m.pos[0]), round2(m.pos[1])], "facing": round2(m.facing),
                "hp": m.hp.round(), "max_hp": m.max_hp, "state": m.state.as_str(),
                "fleeing": m.retreating(), "hit_flash": m.hit_flash > 0, "windup": m.windup_left > 0,
            })).collect::<Vec<_>>(),
            "hunters": self.hunters.iter().map(|h| json!({"id": h.id, "name": h.name, "kind": "bounty_hunter", "sprite_key": self.cfg.hunters.sprite_key, "pos": [round2(h.pos[0]), round2(h.pos[1])], "hp": h.hp.round(), "max_hp": self.cfg.hunters.hp, "hit_flash": h.hit_flash > 0})).collect::<Vec<_>>(),
            "tent": self.camp.tent,
            "campfire": self.camp.campfire,
            "fire_lit": self.camp.fire_lit(minutes),
            "traps": self.camp.traps.iter().map(|t| json!({"id": t.id, "pos": t.pos, "armed": t.armed})).collect::<Vec<_>>(),
            "nodes": self.nodes.iter().map(|n| json!({"id": n.id, "item": n.item, "prop": n.prop, "pos": n.pos, "ready": minutes >= n.ready_at})).collect::<Vec<_>>(),
            "caravans": self.caravans_at(minutes).into_iter().map(|(id, label, pos, heading, hurry, sprite)| json!({"id": id, "label": label, "pos": [round2(pos[0]), round2(pos[1])], "heading": round2(heading), "hurrying": hurry, "sprite_key": sprite})).collect::<Vec<_>>(),
            "kills": self.kills,
        })
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn wilds(seed: u64) -> (WildernessZone, World) {
        let c = Content::load_repo_default().unwrap();
        let cfg = Arc::new(WildConfig::from_content(&c));
        let w = World::new(1, "wilderness", cfg.size[0], cfg.size[1]);
        (WildernessZone::new(cfg, seed), w)
    }

    #[test]
    fn town_is_monster_and_camp_free() {
        let (mut w, _) = wilds(1);
        assert!(w.spawn_monster(ZoneType::TownSafe, "wolf", [5.0, 5.0], 0).is_err());
        assert_eq!(w.spawn_hunters(ZoneType::TownSafe, 3, 100, 0.0), 0);
        assert!(w.place_tent(ZoneType::TownSafe).is_err());
        assert!(w.build_campfire(ZoneType::TownSafe, 0.0).is_err());
        assert!(w.place_trap(ZoneType::TownSafe).is_err());
        assert!(w.monsters.is_empty() && w.hunters.is_empty() && w.camp.tent.is_none());
        assert!(w.spawn_monster(ZoneType::Wilderness, "wolf", [500.0, 5.0], 0).is_err());
        assert!(w.spawn_monster(ZoneType::Wilderness, "wolf", [5.0, 5.0], 0).is_ok());
    }

    #[test]
    fn night_spawns_stronger_threats_than_day() {
        let (mut day, world) = wilds(9);
        let (mut night, _) = wilds(9);
        for t in 0..(30 * 300) {
            day.step(t, 1.0 / 30.0, &world, [23.0, 12.5], 0.0, true, 720.0, 0, 0);
            night.step(t, 1.0 / 30.0, &world, [23.0, 12.5], 0.0, true, 1380.0, 0, 0);
            day.events.clear();
            night.events.clear();
        }
        assert!(day.spawned_day + day.spawned_night > 0 && night.spawned_night > 0);
        let per_day = day.spawned_strength_day / (day.spawned_day.max(1) as f64);
        let per_night = (night.spawned_strength_night + night.spawned_strength_day) / ((night.spawned_night + night.spawned_day).max(1) as f64);
        assert!(per_night > per_day * 1.5, "night threats must be significantly deadlier ({per_night} vs {per_day})");
        assert_eq!(day.spawned_night, 0, "no nocturnal predators by day");
    }

    #[test]
    fn hunters_need_wanted_level_and_demand_bounty() {
        let (mut w, world) = wilds(4);
        assert_eq!(w.spawn_hunters(ZoneType::Wilderness, 1, 20, 0.0), 0);
        assert_eq!(w.spawn_hunters(ZoneType::Wilderness, 2, 80, 0.0), 2);
        let mut demanded = false;
        for t in 0..(30 * 30) {
            w.step(t, 1.0 / 30.0, &world, [23.0, 12.5], 0.0, true, 720.0, 2, 80);
            demanded |= w.events.drain(..).any(|e| matches!(e, WildEvent::HunterDemand { .. }));
        }
        assert!(demanded);
        w.exit();
        assert!(w.hunters.is_empty());
    }

    #[test]
    fn gather_respawns_and_caravans_follow_the_clock() {
        let (mut w, _) = wilds(5);
        let node = w.cfg.nodes[0].clone();
        let got = w.gather(node.pos, 600.0).expect("gather");
        assert_eq!(got.1, node.item);
        assert!(w.gather(node.pos, 601.0).is_none(), "node needs to regrow");
        assert!(w.gather(node.pos, 600.0 + node.respawn_minutes + 1.0).is_some());
        assert!(w.caravans_at(300.0).is_empty(), "no caravans before dawn departures");
        assert!(!w.caravans_at(w.cfg.caravans[0].depart_minute + 30.0).is_empty());
    }

    #[test]
    fn night_sim_is_deterministic() {
        let (mut a, _) = wilds(11);
        let (mut b, _) = wilds(11);
        a.place_tent(ZoneType::Wilderness).unwrap();
        b.place_tent(ZoneType::Wilderness).unwrap();
        let ra = a.simulate_night(1380.0, 8.0, true, Some(("thief", 20)));
        let rb = b.simulate_night(1380.0, 8.0, true, Some(("thief", 20)));
        assert_eq!((ra.attacks, ra.trap_kills, ra.camp_stolen.clone()), (rb.attacks, rb.trap_kills, rb.camp_stolen));
    }
}

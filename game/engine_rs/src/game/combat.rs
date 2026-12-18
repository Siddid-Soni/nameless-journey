//! Authoritative 30 Hz combat & vitals for SALTMERE: CURFEW BELL.

use crate::game::items::{ItemDef, PlayerInventory};
use crate::sim::canon::CharacterCard;
use crate::sim::mind::NpcAgent;
use crate::sim::types::{
    Archetype, EscalationStage, GameAction, IntentPacket, Stance, TICK_HZ, crc32_str, wrap_angle,
};
use crate::sim::world::World;
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};

pub const PLAYER_MAX_HP: f64 = 100.0;
pub const PLAYER_MAX_STAMINA: f64 = 100.0;
pub const STAMINA_REGEN_PER_S: f64 = 28.0;
pub const STAMINA_REGEN_DELAY_TICKS: i32 = 17;
pub const SWIFT_TIDE_REGEN_MULT: f64 = 1.6;
pub const SPRINT_DRAIN_PER_S: f64 = 13.0;

pub(crate) const LIGHT_WINDUP_TICKS: i32 = 3;
pub(crate) const LIGHT_RECOVERY_TICKS: i32 = 5;
pub(crate) const COMBO_WINDOW_TICKS: i32 = 26;
pub(crate) const COMBO_MULTS: [f64; 3] = [1.0, 1.15, 1.45];
pub const LIGHT_HALF_ANGLE: f64 = 62.0 * std::f64::consts::PI / 180.0;
pub const DOCKER_GRIT_DMG_MULT: f64 = 1.25;

pub const HEAVY_STAMINA: f64 = 24.0;
pub(crate) const HEAVY_WINDUP_TICKS: i32 = 7;
pub(crate) const HEAVY_RECOVERY_TICKS: i32 = 10;
pub const HEAVY_REACH_BONUS: f64 = 0.25;
pub const HEAVY_HALF_ANGLE: f64 = 75.0 * std::f64::consts::PI / 180.0;
pub const HEAVY_DMG_MULT: f64 = 1.75;
pub const HEAVY_KNOCKBACK_M: f64 = 0.9;
pub const HEAVY_STAGGER_TICKS: i32 = 33;
pub const LIGHT_KNOCKBACK_M: f64 = 0.2;

pub const DODGE_STAMINA: f64 = 22.0;
pub const DODGE_TICKS: i32 = 10;
pub const DODGE_IFRAME_TICKS: i32 = 7;
pub const DODGE_SPEED: f64 = 7.4;
pub const DODGE_COOLDOWN_TICKS: i32 = 14;

pub const BLOCK_RAISE_STAMINA: f64 = 8.0;
/// Default block absorption when no shield fraction was installed.
pub const BLOCK_ABSORB: f64 = 0.70;
pub(crate) const PARRY_WINDOW_S: f64 = 0.20;
pub(crate) const PARRY_STAMINA_REFUND: f64 = 15.0;
pub const PARRY_STAGGER_TICKS: i32 = 40;
pub const STAGGERED_DMG_MULT: f64 = 1.5;

pub const RESPAWN_HP: f64 = 65.0;

const GUARD_MAX_HP: f64 = 110.0;
const DOCKER_MAX_HP: f64 = 90.0;
const CIVILIAN_MAX_HP: f64 = 70.0;

const NPC_ATTACK_RANGE: f64 = 1.55;
const NPC_STRIKE_RANGE: f64 = 1.75;
const NPC_WINDUP_TICKS: i32 = 13;
const NPC_RECOVER_TICKS: i32 = 10;
const NPC_PURSUE_MAX: f64 = 10.5;
const NPC_PURSUIT_REFRESH_TICKS: i64 = 8;
const NPC_BLOCK_CHIP: f64 = 0.30;
const PLAYER_KNOCKBACK_M: f64 = 0.45;
const LANTERN_FLASH_RADIUS: f64 = 2.8;
const LANTERN_FLASH_STAGGER_TICKS: i32 = 48;
const LANTERN_PURSUIT_BREAK_TICKS: i32 = 90;
const FLEE_TICKS: i32 = 120;

const BRAVE_FIGHT_THRESHOLD: f64 = 0.55;
const FANATIC_THRESHOLD: f64 = 0.75;
const COWARD_SURRENDER_FRAC: f64 = 0.35;
const SURRENDER_FRAC: f64 = 0.28;
const HOSTILE_AGGRESSION_DRAW: f32 = 0.72;

#[derive(Debug, Clone)]
pub enum CombatHook {
    NpcStruck { npc_id: String, dmg: f64, kind: String, tick: i64 },
    NpcSurrender { npc_id: String, tick: i64 },
    NpcKnockout { npc_id: String, tick: i64 },
    PlayerHit { attacker_id: String, dmg: f64, tick: i64 },
    PlayerDowned { by: String, tick: i64 },
}

#[derive(Debug, Clone)]
pub struct NpcCombatState {
    pub npc_id: String,
    pub max_hp: f64,
    pub hp: f64,
    pub damage: f64,
    pub bravery: f64,
    pub is_guard: bool,
    pub state: String, // idle | windup | recover | staggered | surrendered | downed
    pub state_ticks: i32,
    pub windup_total_ticks: i32,
    pub state_left: i32,
    pub attack_cooldown_ticks: i32,
    pub stagger_ticks: i32,
    pub surrendered: bool,
    pub downed: bool,
    pub flee_ticks: i32,
    pub pursuit_block_ticks: i32,
    pub last_hit_tick: i64,
    pub anchor: Option<[f64; 2]>,
    pub times_struck: i32,
}

impl NpcCombatState {
    pub fn is_rooted(&self) -> bool {
        matches!(
            self.state.as_str(),
            "windup" | "recover" | "staggered" | "surrendered" | "downed"
        )
    }
    pub fn coward(&self) -> bool {
        !self.is_guard && self.bravery < BRAVE_FIGHT_THRESHOLD
    }
    pub fn staggered(&self) -> bool {
        self.state == "staggered"
    }
    pub fn telegraph(&self) -> f32 {
        if self.state != "windup" {
            return 0.0;
        }
        ((self.state_ticks as f32) / (self.windup_total_ticks.max(1) as f32)).min(1.0)
    }
}

#[derive(Debug, Clone)]
struct PendingPlayerAttack {
    kind: String, // "light" | "heavy"
    combo_step: i32,
    windup_left: i32,
    recovery_left: i32,
    resolved: bool,
}

#[derive(Debug, Clone)]
pub struct CombatSystem {
    pub max_hp: f64,
    pub hp: f64,
    pub max_stamina: f64,
    pub stamina: f64,
    pub combo_step: i32,
    pub ticks_since_light: i32,
    pending: Option<PendingPlayerAttack>,
    pub dodge_ticks_left: i32,
    pub iframe_ticks_left: i32,
    pub dodge_cooldown_left: i32,
    pub dodge_dir: [f64; 2],
    pub blocking: bool,
    pub block_age: i32,
    pub ticks_since_spend: i32,
    pub buffs: HashMap<String, i32>,
    pub downed: bool,
    pub hostile_npcs: HashSet<String>,
    pub npcs: HashMap<String, NpcCombatState>,
    pub npc_order: Vec<String>,
    pub events: Vec<Value>,
    pub hooks: Vec<CombatHook>,
    /// Fraction of a blocked hit the raised shield stops (from the equipped shield).
    pub block_absorb: f64,
    /// Ticks until the next wilderness swing is allowed.
    pub wilds_swing_cooldown: i32,
    /// Survival-driven multiplier on stamina regeneration.
    pub stamina_regen_mult: f64,
}

impl CombatSystem {
    pub fn new(world: &mut World, cards: &HashMap<String, CharacterCard>, order: &[String]) -> Self {
        let mut npcs = HashMap::new();
        for nid in order {
            let card = &cards[nid];
            let is_guard = card.arch() == Archetype::Guard;
            let max_hp = if is_guard {
                GUARD_MAX_HP
            } else if card.has_trait("brawler") {
                DOCKER_MAX_HP
            } else {
                CIVILIAN_MAX_HP
            };
            let bravery = card.persona.bravery as f64;
            let damage = if is_guard {
                18.0 + if card.rank >= 2 { 2.0 } else { 0.0 }
            } else if card.has_trait("brawler") {
                16.0 + if bravery >= FANATIC_THRESHOLD { 1.0 } else { 0.0 }
            } else {
                14.0
            };
            npcs.insert(
                nid.clone(),
                NpcCombatState {
                    npc_id: nid.clone(),
                    max_hp,
                    hp: max_hp,
                    damage,
                    bravery,
                    is_guard,
                    state: "idle".into(),
                    state_ticks: 0,
                    windup_total_ticks: NPC_WINDUP_TICKS,
                    state_left: 0,
                    attack_cooldown_ticks: 0,
                    stagger_ticks: 0,
                    surrendered: false,
                    downed: false,
                    flee_ticks: 0,
                    pursuit_block_ticks: 0,
                    last_hit_tick: -1_000_000,
                    anchor: None,
                    times_struck: 0,
                },
            );
            if let Some(b) = world.bodies.get_mut(nid) {
                b.hp = max_hp;
            }
        }
        if let Some(pb) = world.bodies.get_mut("player") {
            pb.hp = PLAYER_MAX_HP;
        }
        Self {
            max_hp: PLAYER_MAX_HP,
            hp: PLAYER_MAX_HP,
            max_stamina: PLAYER_MAX_STAMINA,
            stamina: PLAYER_MAX_STAMINA,
            combo_step: 0,
            ticks_since_light: 1_000_000,
            pending: None,
            dodge_ticks_left: 0,
            iframe_ticks_left: 0,
            dodge_cooldown_left: 0,
            dodge_dir: [1.0, 0.0],
            blocking: false,
            block_age: 0,
            ticks_since_spend: 1_000_000,
            buffs: HashMap::new(),
            downed: false,
            hostile_npcs: HashSet::new(),
            npcs,
            npc_order: order.to_vec(),
            events: Vec::new(),
            hooks: Vec::new(),
            block_absorb: BLOCK_ABSORB,
            wilds_swing_cooldown: 0,
            stamina_regen_mult: 1.0,
        }
    }

    /// Swap in another zone's residents, keeping the player's meters, buffs and stance.
    pub fn set_npcs(&mut self, world: &mut World, cards: &HashMap<String, CharacterCard>, order: &[String]) {
        let fresh = Self::new(world, cards, order);
        self.npcs = fresh.npcs;
        self.npc_order = fresh.npc_order;
        self.hostile_npcs.clear();
        self.events.clear();
        self.hooks.clear();
        if let Some(pb) = world.bodies.get_mut("player") {
            pb.hp = self.hp;
        }
    }

    pub fn reset_player(&mut self) {
        self.max_hp = PLAYER_MAX_HP;
        self.hp = PLAYER_MAX_HP;
        self.max_stamina = PLAYER_MAX_STAMINA;
        self.stamina = PLAYER_MAX_STAMINA;
        self.combo_step = 0;
        self.ticks_since_light = 1_000_000;
        self.pending = None;
        self.dodge_ticks_left = 0;
        self.iframe_ticks_left = 0;
        self.dodge_cooldown_left = 0;
        self.dodge_dir = [1.0, 0.0];
        self.blocking = false;
        self.block_age = 0;
        self.ticks_since_spend = 1_000_000;
        self.buffs.clear();
        self.downed = false;
        self.wilds_swing_cooldown = 0;
        self.stamina_regen_mult = 1.0;
    }

    pub fn respawn(&mut self, world: &mut World) {
        self.reset_player();
        self.hp = RESPAWN_HP;
        if let Some(pb) = world.bodies.get_mut("player") {
            pb.hp = self.hp;
        }
    }

    pub fn has_buff(&self, id: &str) -> bool {
        self.buffs.get(id).copied().unwrap_or(0) > 0
    }

    pub fn is_npc_down(&self, nid: &str) -> bool {
        self.npcs.get(nid).is_some_and(|s| s.downed)
    }

    pub fn should_turn_hostile_from_game_action(cmd: &str, aggression: f32) -> bool {
        matches!(cmd, "attack_lethal" | "shove_or_brawl")
            || (cmd == "draw_weapon" && aggression >= HOSTILE_AGGRESSION_DRAW)
    }

    pub fn make_hostile(&mut self, nid: &str, reason: &str, world: &mut World) -> bool {
        let Some(st) = self.npcs.get_mut(nid) else {
            return false;
        };
        if st.downed || st.surrendered || self.downed {
            return false;
        }
        let newly = self.hostile_npcs.insert(nid.to_string());
        st.flee_ticks = 0;
        if let Some(b) = world.bodies.get_mut(nid) {
            b.armed = true;
        }
        if newly {
            self.events.push(json!({
                "type": "combat_event",
                "kind": "npc_hostile",
                "tick": world.tick,
                "npc_id": nid,
                "reason": reason,
            }));
        }
        newly
    }

    pub fn calm(&mut self, nid: &str) {
        self.hostile_npcs.remove(nid);
        if let Some(st) = self.npcs.get_mut(nid)
            && matches!(st.state.as_str(), "windup" | "recover") {
                st.state = "idle".into();
                st.state_ticks = 0;
                st.state_left = 0;
                st.anchor = None;
            }
    }

    pub fn combat_state_label(&self) -> &'static str {
        if self.downed {
            "downed"
        } else if self.dodge_ticks_left > 0 {
            "dodging"
        } else if let Some(ref p) = self.pending {
            if p.windup_left > 0 {
                if p.kind == "heavy" { "heavy_windup" } else { "attacking" }
            } else {
                "recovering"
            }
        } else if self.blocking {
            "blocking"
        } else {
            "idle"
        }
    }

    fn spend(&mut self, amount: f64) {
        self.stamina = (self.stamina - amount).max(0.0);
        self.ticks_since_spend = 0;
    }

    /// Spend stamina if enough is left (wilderness sword swings / shield blocks).
    pub fn try_spend(&mut self, amount: f64) -> bool {
        if self.downed || self.stamina < amount {
            return false;
        }
        self.spend(amount);
        true
    }

    fn set_npc_state(&mut self, nid: &str, state: &str, left: i32, world: &World) {
        if let Some(st) = self.npcs.get_mut(nid) {
            st.state = state.into();
            st.state_ticks = 0;
            st.state_left = left;
            if st.is_rooted() {
                if st.anchor.is_none()
                    && let Some(b) = world.bodies.get(nid) {
                        st.anchor = Some([b.x, b.y]);
                    }
            } else {
                st.anchor = None;
            }
        }
    }

    pub fn light_attack(&mut self, inv: &PlayerInventory, world: &mut World, yaw: Option<f64>) -> bool {
        if self.downed || self.dodge_ticks_left > 0 {
            return false;
        }
        if self.pending.as_ref().is_some_and(|p| p.windup_left > 0) {
            return false;
        }
        let cost = inv.weapon().stamina_cost;
        if self.stamina < cost {
            self.events.push(json!({"type": "toast", "kind": "warn", "text": "Too winded to swing!"}));
            return false;
        }
        if let Some(pb) = world.bodies.get_mut("player") {
            if let Some(y) = yaw.filter(|v| v.is_finite()) {
                pb.facing = wrap_angle(y);
                pb.cmd_facing = pb.facing;
            }
            pb.armed = true;
        }
        self.blocking = false;
        if self.ticks_since_light <= COMBO_WINDOW_TICKS && self.combo_step > 0 && self.combo_step < 3 {
            self.combo_step += 1;
        } else {
            self.combo_step = 1;
        }
        self.ticks_since_light = 0;
        self.spend(cost);
        self.pending = Some(PendingPlayerAttack {
            kind: "light".into(),
            combo_step: self.combo_step,
            windup_left: LIGHT_WINDUP_TICKS,
            recovery_left: LIGHT_RECOVERY_TICKS,
            resolved: false,
        });
        world.set_action("player", "attack", LIGHT_WINDUP_TICKS + LIGHT_RECOVERY_TICKS);
        true
    }

    pub fn heavy_attack(&mut self, world: &mut World, yaw: Option<f64>) -> bool {
        if self.downed || self.dodge_ticks_left > 0 {
            return false;
        }
        if self.pending.as_ref().is_some_and(|p| p.windup_left > 0) {
            return false;
        }
        if self.stamina < HEAVY_STAMINA {
            self.events.push(json!({"type": "toast", "kind": "warn", "text": "Not enough stamina for a heavy blow!"}));
            return false;
        }
        if let Some(pb) = world.bodies.get_mut("player") {
            if let Some(y) = yaw.filter(|v| v.is_finite()) {
                pb.facing = wrap_angle(y);
                pb.cmd_facing = pb.facing;
            }
            pb.armed = true;
        }
        self.blocking = false;
        self.combo_step = 0;
        self.spend(HEAVY_STAMINA);
        self.pending = Some(PendingPlayerAttack {
            kind: "heavy".into(),
            combo_step: 0,
            windup_left: HEAVY_WINDUP_TICKS,
            recovery_left: HEAVY_RECOVERY_TICKS,
            resolved: false,
        });
        world.set_action("player", "attack", HEAVY_WINDUP_TICKS + HEAVY_RECOVERY_TICKS);
        true
    }

    pub fn dodge(&mut self, world: &mut World, dx: f64, dy: f64) -> bool {
        if self.downed || self.dodge_ticks_left > 0 || self.dodge_cooldown_left > 0 {
            return false;
        }
        if self.stamina < DODGE_STAMINA {
            self.events.push(json!({"type": "toast", "kind": "warn", "text": "Too winded to roll!"}));
            return false;
        }
        let mag = if dx.is_finite() && dy.is_finite() { dx.hypot(dy) } else { 0.0 };
        let pb = &world.bodies["player"];
        self.dodge_dir = if mag < 1e-4 {
            [pb.facing.cos(), pb.facing.sin()]
        } else {
            [dx / mag, dy / mag]
        };
        let px = pb.x;
        let py = pb.y;
        self.spend(DODGE_STAMINA);
        self.pending = None;
        self.blocking = false;
        self.dodge_ticks_left = DODGE_TICKS;
        self.iframe_ticks_left = DODGE_IFRAME_TICKS;
        world.set_action("player", "dodge", DODGE_TICKS);
        self.events.push(json!({
            "type": "combat_event",
            "kind": "dodge",
            "tick": world.tick,
            "attacker_id": "player",
            "x": (px * 100.0).round() / 100.0,
            "y": (py * 100.0).round() / 100.0,
            "yaw": (self.dodge_dir[1].atan2(self.dodge_dir[0]) * 1000.0).round() / 1000.0,
        }));
        true
    }

    pub fn block(&mut self, active: bool) -> bool {
        if !active {
            self.blocking = false;
            return true;
        }
        if self.blocking {
            return true;
        }
        if self.downed || self.dodge_ticks_left > 0 {
            return false;
        }
        if self.pending.as_ref().is_some_and(|p| p.windup_left > 0) {
            return false;
        }
        if self.stamina < BLOCK_RAISE_STAMINA {
            self.events.push(json!({"type": "toast", "kind": "warn", "text": "Too winded to raise your guard!"}));
            return false;
        }
        self.spend(BLOCK_RAISE_STAMINA);
        self.pending = None;
        self.blocking = true;
        self.block_age = 0;
        true
    }

    pub fn use_consumable(&mut self, item: &ItemDef, world: &mut World) -> (f64, f64, Vec<String>) {
        if self.downed {
            return (0.0, 0.0, Vec::new());
        }
        let hp0 = self.hp;
        let st0 = self.stamina;
        self.hp = (self.hp + item.heal_hp).min(self.max_hp);
        self.stamina = (self.stamina + item.heal_stamina).min(self.max_stamina);
        if !item.buff_id.is_empty() {
            self.buffs
                .insert(item.buff_id.to_string(), (item.buff_duration_s * TICK_HZ as f64).round() as i32);
        }
        let mut flashed = Vec::new();
        if item.tactical == "flash" {
            let pb_pos = world.bodies["player"].pos();
            let ids: Vec<String> = self.npc_order.clone();
            for nid in ids {
                let st = &self.npcs[&nid];
                if st.downed || st.surrendered {
                    continue;
                }
                let bp = world.bodies[&nid].pos();
                if (bp[0] - pb_pos[0]).hypot(bp[1] - pb_pos[1]) > LANTERN_FLASH_RADIUS {
                    continue;
                }
                if !self.hostile_npcs.contains(&nid) && st.state != "windup" {
                    continue;
                }
                self.set_npc_state(&nid, "staggered", LANTERN_FLASH_STAGGER_TICKS, world);
                if let Some(s) = self.npcs.get_mut(&nid) {
                    s.stagger_ticks = LANTERN_FLASH_STAGGER_TICKS;
                    s.pursuit_block_ticks = LANTERN_PURSUIT_BREAK_TICKS;
                }
                flashed.push(nid);
            }
            self.events.push(json!({
                "type": "combat_event",
                "kind": "flash",
                "tick": world.tick,
                "x": (pb_pos[0] * 100.0).round() / 100.0,
                "y": (pb_pos[1] * 100.0).round() / 100.0,
                "label": "FLASH!",
            }));
            self.events.push(json!({"type": "camera_shake", "intensity": 7.0, "duration_ms": 200.0}));
        }
        world.bodies.get_mut("player").unwrap().hp = self.hp;
        (self.hp - hp0, self.stamina - st0, flashed)
    }

    pub fn pre_physics(&self, world: &mut World) {
        for (nid, st) in &self.npcs {
            if st.is_rooted()
                && let Some(b) = world.bodies.get_mut(nid) {
                    b.vx = 0.0;
                    b.vy = 0.0;
                    b.cmd_vx = 0.0;
                    b.cmd_vy = 0.0;
                }
        }
        if (self.dodge_ticks_left > 0 || self.downed)
            && let Some(pb) = world.bodies.get_mut("player") {
                pb.vx = 0.0;
                pb.vy = 0.0;
                pb.cmd_vx = 0.0;
                pb.cmd_vy = 0.0;
            }
    }

    pub fn tick(
        &mut self,
        world: &mut World,
        agents: &mut HashMap<String, NpcAgent>,
        inv: &PlayerInventory,
        sprinting: bool,
        server_moves_player: bool,
    ) {
        let t = world.tick;
        if self.wilds_swing_cooldown > 0 {
            self.wilds_swing_cooldown -= 1;
        }
        // Buff decay
        self.buffs.retain(|_, v| {
            *v -= 1;
            *v > 0
        });

        // Player dodge movement (when server integrates player)
        if self.dodge_ticks_left > 0 && server_moves_player && !self.downed {
            let step = DODGE_SPEED / (TICK_HZ as f64);
            let pb = &world.bodies["player"];
            let [nx, ny] = sweep_pos(world, pb.x, pb.y, self.dodge_dir[0] * step, self.dodge_dir[1] * step, pb.radius);
            let pb = world.bodies.get_mut("player").unwrap();
            pb.x = nx;
            pb.y = ny;
            pb.facing = self.dodge_dir[1].atan2(self.dodge_dir[0]);
            pb.cmd_facing = pb.facing;
        }

        // Player swing resolution
        let mut resolve_now: Option<PendingPlayerAttack> = None;
        if let Some(ref mut p) = self.pending {
            if p.windup_left > 0 {
                p.windup_left -= 1;
                if p.windup_left == 0 && !p.resolved {
                    p.resolved = true;
                    resolve_now = Some(p.clone());
                }
            } else if p.recovery_left > 0 {
                p.recovery_left -= 1;
            }
        }
        if let Some(p) = resolve_now {
            self.resolve_player_swing(&p, inv, world);
        }
        if self.pending.as_ref().is_some_and(|p| p.windup_left <= 0 && p.recovery_left <= 0) {
            self.pending = None;
        }

        // NPC AI
        self.tick_npcs(world, agents, inv);

        // Vitals bookkeeping
        if sprinting && !self.downed && self.stamina > 0.0 {
            self.spend(SPRINT_DRAIN_PER_S / (TICK_HZ as f64));
        } else if !self.blocking && !self.downed && self.ticks_since_spend >= STAMINA_REGEN_DELAY_TICKS {
            let rate = STAMINA_REGEN_PER_S * self.stamina_regen_mult * if self.has_buff("second_wind") { SWIFT_TIDE_REGEN_MULT } else { 1.0 };
            self.stamina = (self.stamina + rate / (TICK_HZ as f64)).min(self.max_stamina);
        }
        self.ticks_since_spend += 1;
        self.ticks_since_light += 1;
        if self.blocking {
            self.block_age += 1;
        }
        if self.dodge_ticks_left > 0 {
            self.dodge_ticks_left -= 1;
            if self.dodge_ticks_left == 0 {
                self.dodge_cooldown_left = DODGE_COOLDOWN_TICKS;
            }
        } else if self.dodge_cooldown_left > 0 {
            self.dodge_cooldown_left -= 1;
        }
        if self.iframe_ticks_left > 0 {
            self.iframe_ticks_left -= 1;
        }

        // Pin rooted NPCs & sync HP
        for nid in &self.npc_order {
            let st = self.npcs.get_mut(nid).unwrap();
            if let Some(b) = world.bodies.get_mut(nid) {
                if st.is_rooted() {
                    let anc = *st.anchor.get_or_insert([b.x, b.y]);
                    b.x = anc[0];
                    b.y = anc[1];
                    b.vx = 0.0;
                    b.vy = 0.0;
                }
                b.hp = st.hp;
            }
        }
        if let Some(pb) = world.bodies.get_mut("player") {
            pb.hp = self.hp;
        }
        let _ = t;
    }

    fn resolve_player_swing(&mut self, p: &PendingPlayerAttack, inv: &PlayerInventory, world: &mut World) {
        let t = world.tick;
        let pb_pos = world.bodies["player"].pos();
        let pb_facing = world.bodies["player"].facing;
        let wpn = inv.weapon();
        let heavy = p.kind == "heavy";
        let reach = wpn.reach + if heavy { HEAVY_REACH_BONUS } else { 0.0 };
        let half = if heavy { HEAVY_HALF_ANGLE } else { LIGHT_HALF_ANGLE };

        let mut cands: Vec<(f64, String, f64, f64)> = Vec::new();
        for nid in &self.npc_order {
            let st = &self.npcs[nid];
            if st.downed {
                continue;
            }
            let b = &world.bodies[nid];
            let dx = b.x - pb_pos[0];
            let dy = b.y - pb_pos[1];
            let d = dx.hypot(dy);
            if d > reach + b.radius {
                continue;
            }
            if d > 0.3 {
                let ang_slack = (b.radius / d).min(1.0).asin() * 0.5;
                if wrap_angle(dy.atan2(dx) - pb_facing).abs() > half + ang_slack {
                    continue;
                }
            }
            if !world.has_los(pb_pos, [b.x, b.y]) {
                continue;
            }
            let (ux, uy) = if d > 1e-6 { (dx / d, dy / d) } else { (pb_facing.cos(), pb_facing.sin()) };
            cands.push((d, nid.clone(), ux, uy));
        }
        cands.sort_by(|a, b| a.0.total_cmp(&b.0));
        let targets: Vec<_> = if heavy { cands } else { cands.into_iter().take(1).collect() };
        let grit = if self.has_buff("ale_courage") { DOCKER_GRIT_DMG_MULT } else { 1.0 };
        let mut hit_any = false;

        for (_d, nid, ux, uy) in targets {
            hit_any = true;
            let mult = if heavy {
                HEAVY_DMG_MULT
            } else {
                COMBO_MULTS[(p.combo_step - 1).clamp(0, 2) as usize]
            };
            let staggered_now = self.npcs[&nid].staggered();
            let dmg = ((wpn.damage * mult * grit * if staggered_now { STAGGERED_DMG_MULT } else { 1.0 }) * 100.0).round() / 100.0;
            {
                let st = self.npcs.get_mut(&nid).unwrap();
                st.hp = (st.hp - dmg).max(0.0);
                st.last_hit_tick = t;
                st.times_struck += 1;
            }
            let was_surrendered = self.npcs[&nid].state == "surrendered";
            if heavy {
                if !was_surrendered {
                    self.set_npc_state(&nid, "staggered", HEAVY_STAGGER_TICKS, world);
                    self.npcs.get_mut(&nid).unwrap().stagger_ticks = HEAVY_STAGGER_TICKS;
                }
                self.knockback_npc(&nid, ux, uy, HEAVY_KNOCKBACK_M, world);
            } else {
                if p.combo_step >= 3 && !was_surrendered {
                    let sticks = ((wpn.stagger * TICK_HZ as f64).round() as i32).max(1);
                    self.set_npc_state(&nid, "staggered", sticks, world);
                    self.npcs.get_mut(&nid).unwrap().stagger_ticks = sticks;
                }
                self.knockback_npc(&nid, ux, uy, LIGHT_KNOCKBACK_M, world);
            }
            let bp = world.bodies[&nid].pos();
            let is_stag = self.npcs[&nid].staggered();
            self.events.push(json!({
                "type": "combat_event",
                "kind": "hit",
                "tick": t,
                "attacker_id": "player",
                "target_id": nid,
                "x": (bp[0] * 100.0).round() / 100.0,
                "y": (bp[1] * 100.0).round() / 100.0,
                "yaw": (pb_facing * 1000.0).round() / 1000.0,
                "damage": dmg,
                "combo": p.combo_step,
                "label": if is_stag { "STAGGERED" } else { "" },
            }));

            let (hp_now, max_hp, surrendered, bravery, coward, is_guard) = {
                let s = &self.npcs[&nid];
                (s.hp, s.max_hp, s.surrendered, s.bravery, s.coward(), s.is_guard)
            };
            if hp_now <= 0.0 {
                self.knockout_npc(&nid, world);
            } else if !surrendered {
                let frac = hp_now / max_hp;
                if bravery < FANATIC_THRESHOLD && frac < if coward { COWARD_SURRENDER_FRAC } else { SURRENDER_FRAC } {
                    self.surrender_npc(&nid, world);
                } else if is_guard || bravery >= BRAVE_FIGHT_THRESHOLD {
                    self.make_hostile(&nid, "self_defense", world);
                } else {
                    self.npcs.get_mut(&nid).unwrap().flee_ticks = FLEE_TICKS;
                }
            }
            self.hooks.push(CombatHook::NpcStruck {
                npc_id: nid,
                dmg,
                kind: p.kind.clone(),
                tick: t,
            });
        }

        self.events.push(json!({
            "type": "combat_event",
            "kind": if heavy { "heavy_cleave" } else { "slash" },
            "tick": t,
            "attacker_id": "player",
            "x": (pb_pos[0] * 100.0).round() / 100.0,
            "y": (pb_pos[1] * 100.0).round() / 100.0,
            "yaw": (pb_facing * 1000.0).round() / 1000.0,
            "combo": p.combo_step,
            "label": if heavy { "CLEAVE!".to_string() } else { format!("x{}", p.combo_step) },
        }));
        if hit_any {
            self.events.push(json!({
                "type": "camera_shake",
                "intensity": if heavy { 9.0 } else { 4.0 },
                "duration_ms": if heavy { 160.0 } else { 90.0 },
            }));
        }
    }

    fn knockback_npc(&mut self, nid: &str, ux: f64, uy: f64, dist_m: f64, world: &mut World) {
        let (sx, sy, r) = {
            let b = &world.bodies[nid];
            let a = self.npcs[nid].anchor.unwrap_or([b.x, b.y]);
            (a[0], a[1], b.radius)
        };
        let [nx, ny] = sweep_pos(world, sx, sy, ux * dist_m, uy * dist_m, r);
        let b = world.bodies.get_mut(nid).unwrap();
        b.x = nx;
        b.y = ny;
        if let Some(st) = self.npcs.get_mut(nid)
            && st.anchor.is_some() {
                st.anchor = Some([nx, ny]);
            }
    }

    fn surrender_npc(&mut self, nid: &str, world: &mut World) {
        self.hostile_npcs.remove(nid);
        if let Some(st) = self.npcs.get_mut(nid) {
            st.surrendered = true;
            st.flee_ticks = 0;
        }
        self.set_npc_state(nid, "surrendered", 0, world);
        if let Some(b) = world.bodies.get_mut(nid) {
            b.armed = false;
            self.events.push(json!({
                "type": "combat_event",
                "kind": "surrender",
                "tick": world.tick,
                "attacker_id": nid,
                "target_id": nid,
                "x": (b.x * 100.0).round() / 100.0,
                "y": (b.y * 100.0).round() / 100.0,
                "label": "YIELDS!",
            }));
        }
        self.hooks.push(CombatHook::NpcSurrender {
            npc_id: nid.to_string(),
            tick: world.tick,
        });
    }

    fn knockout_npc(&mut self, nid: &str, world: &mut World) {
        if self.npcs[nid].downed {
            return;
        }
        self.hostile_npcs.remove(nid);
        if let Some(st) = self.npcs.get_mut(nid) {
            st.hp = 0.0;
            st.downed = true;
            st.flee_ticks = 0;
            st.anchor = None;
        }
        self.set_npc_state(nid, "downed", 0, world);
        if let Some(b) = world.bodies.get_mut(nid) {
            b.armed = false;
            self.events.push(json!({
                "type": "combat_event",
                "kind": "ko",
                "tick": world.tick,
                "attacker_id": "player",
                "target_id": nid,
                "x": (b.x * 100.0).round() / 100.0,
                "y": (b.y * 100.0).round() / 100.0,
                "label": "KNOCKED OUT",
            }));
        }
        self.hooks.push(CombatHook::NpcKnockout {
            npc_id: nid.to_string(),
            tick: world.tick,
        });
    }

    fn tick_npcs(&mut self, world: &mut World, agents: &mut HashMap<String, NpcAgent>, inv: &PlayerInventory) {
        let t = world.tick;
        let pb_pos = world.bodies["player"].pos();
        let order = self.npc_order.clone();

        for nid in order {
            if self.npcs[&nid].downed {
                continue;
            }
            {
                let st = self.npcs.get_mut(&nid).unwrap();
                st.state_ticks += 1;
                if st.attack_cooldown_ticks > 0 {
                    st.attack_cooldown_ticks -= 1;
                }
                if st.pursuit_block_ticks > 0 {
                    st.pursuit_block_ticks -= 1;
                }
            }
            let b_pos = world.bodies[&nid].pos();
            let dx = pb_pos[0] - b_pos[0];
            let dy = pb_pos[1] - b_pos[1];
            let dist = dx.hypot(dy);
            let cur_state = self.npcs[&nid].state.clone();

            if cur_state == "staggered" {
                let done = {
                    let st = self.npcs.get_mut(&nid).unwrap();
                    st.state_left -= 1;
                    st.stagger_ticks = st.state_left.max(0);
                    st.state_left <= 0
                };
                if done {
                    self.set_npc_state(&nid, "idle", 0, world);
                }
                continue;
            }
            if cur_state == "surrendered" {
                continue;
            }

            if self.npcs[&nid].flee_ticks > 0 && !self.hostile_npcs.contains(&nid) {
                let rem = {
                    let st = self.npcs.get_mut(&nid).unwrap();
                    st.flee_ticks -= 1;
                    st.flee_ticks
                };
                if rem % 10 == 0 && dist > 1e-6 {
                    let away = [
                        (b_pos[0] - dx / dist * 6.0).clamp(0.5, (world.width - 0.5).max(0.5)),
                        (b_pos[1] - dy / dist * 6.0).clamp(0.5, (world.height - 0.5).max(0.5)),
                    ];
                    if let Some(ag) = agents.get_mut(&nid) {
                        ag.publish_intent(
                            IntentPacket {
                                mode: "silent".into(),
                                intent: "flee".into(),
                                escalation: EscalationStage::ActiveCrisis,
                                stance: Stance { fear: 0.9, trust: 0.05, urgency: 0.95, aggression: 0.0 },
                                target_id: Some("player".into()),
                                target_pos: Some(away),
                                say: None,
                                issued_tick: t,
                                game_action: GameAction::default(),
                            },
                            t,
                        );
                    }
                }
                continue;
            }

            if !self.hostile_npcs.contains(&nid) || self.downed {
                if matches!(cur_state.as_str(), "windup" | "recover") {
                    self.set_npc_state(&nid, "idle", 0, world);
                }
                continue;
            }

            if cur_state == "windup" {
                if let Some(b) = world.bodies.get_mut(&nid) {
                    b.facing = dy.atan2(dx);
                    b.cmd_facing = b.facing;
                }
                let strike_now = {
                    let st = self.npcs.get_mut(&nid).unwrap();
                    st.state_left -= 1;
                    st.state_left <= 0
                };
                if strike_now {
                    self.npc_strike(&nid, dist, dx, dy, inv, world);
                    if self.npcs[&nid].state == "windup" {
                        self.set_npc_state(&nid, "recover", NPC_RECOVER_TICKS, world);
                    }
                    let is_g = self.npcs[&nid].is_guard;
                    self.npcs.get_mut(&nid).unwrap().attack_cooldown_ticks =
                        NPC_RECOVER_TICKS + if is_g { 30 } else { 40 };
                }
                continue;
            }
            if cur_state == "recover" {
                let done = {
                    let st = self.npcs.get_mut(&nid).unwrap();
                    st.state_left -= 1;
                    st.state_left <= 0
                };
                if done {
                    self.set_npc_state(&nid, "idle", 0, world);
                }
                continue;
            }

            // Idle & hostile
            if dist <= NPC_ATTACK_RANGE && self.npcs[&nid].attack_cooldown_ticks <= 0 {
                self.set_npc_state(&nid, "windup", NPC_WINDUP_TICKS, world);
                self.npcs.get_mut(&nid).unwrap().windup_total_ticks = NPC_WINDUP_TICKS;
                if let Some(b) = world.bodies.get_mut(&nid) {
                    b.facing = dy.atan2(dx);
                    b.cmd_facing = b.facing;
                }
                world.set_action(&nid, "attack", NPC_WINDUP_TICKS + NPC_RECOVER_TICKS);
                self.events.push(json!({
                    "type": "combat_event",
                    "kind": "npc_windup",
                    "tick": t,
                    "attacker_id": nid,
                    "x": (b_pos[0] * 100.0).round() / 100.0,
                    "y": (b_pos[1] * 100.0).round() / 100.0,
                    "label": "!",
                }));
            } else if dist > NPC_ATTACK_RANGE
                && dist <= NPC_PURSUE_MAX
                && self.npcs[&nid].pursuit_block_ticks <= 0
                && (t + crc32_str(&nid) as i64) % NPC_PURSUIT_REFRESH_TICKS == 0
                && let Some(ag) = agents.get_mut(&nid) {
                    let vis = ag.beliefs.visible_now.contains("player");
                    let tgt = if vis {
                        Some(pb_pos)
                    } else {
                        ag.beliefs.lkps.get("player").map(|l| l.last_known_pos)
                    };
                    if let Some(tp) = tgt {
                        let clamped = [
                            tp[0].clamp(0.5, (world.width - 0.5).max(0.5)),
                            tp[1].clamp(0.5, (world.height - 0.5).max(0.5)),
                        ];
                        ag.publish_intent(
                            IntentPacket {
                                mode: "silent".into(),
                                intent: if vis { "approach" } else { "investigate_lkp" }.into(),
                                escalation: EscalationStage::ActiveCrisis,
                                stance: Stance { fear: 0.1, trust: 0.05, urgency: 0.95, aggression: 0.9 },
                                target_id: Some("player".into()),
                                target_pos: Some(clamped),
                                say: None,
                                issued_tick: t,
                                game_action: GameAction::default(),
                            },
                            t,
                        );
                    }
                }
        }
    }

    fn npc_strike(&mut self, nid: &str, dist: f64, dx: f64, dy: f64, inv: &PlayerInventory, world: &mut World) {
        if self.downed {
            return;
        }
        let t = world.tick;
        let pb_pos = world.bodies["player"].pos();
        let yaw = if dist > 1e-6 { (dy.atan2(dx) * 1000.0).round() / 1000.0 } else { 0.0 };
        let px = (pb_pos[0] * 100.0).round() / 100.0;
        let py = (pb_pos[1] * 100.0).round() / 100.0;

        if dist > NPC_STRIKE_RANGE {
            self.events.push(json!({
                "type": "combat_event", "kind": "miss", "tick": t,
                "attacker_id": nid, "target_id": "player", "x": px, "y": py, "yaw": yaw, "label": "MISS",
            }));
            return;
        }
        if self.iframe_ticks_left > 0 {
            self.events.push(json!({
                "type": "combat_event", "kind": "dodge", "tick": t,
                "attacker_id": nid, "target_id": "player", "x": px, "y": py, "yaw": yaw, "label": "DODGE!",
            }));
            return;
        }
        let parry_ticks = ((PARRY_WINDOW_S + inv.weapon().parry_bonus_s) * TICK_HZ as f64).round() as i32;
        if self.blocking && self.block_age <= parry_ticks {
            self.stamina = (self.stamina + PARRY_STAMINA_REFUND).min(self.max_stamina);
            self.set_npc_state(nid, "staggered", PARRY_STAGGER_TICKS, world);
            self.npcs.get_mut(nid).unwrap().stagger_ticks = PARRY_STAGGER_TICKS;
            self.events.push(json!({
                "type": "combat_event", "kind": "parry", "tick": t,
                "attacker_id": nid, "target_id": "player", "x": px, "y": py, "yaw": yaw, "label": "PARRY!",
            }));
            self.events.push(json!({"type": "camera_shake", "intensity": 11.0, "duration_ms": 220.0}));
            return;
        }

        let npc_dmg = self.npcs[nid].damage;
        let (ux, uy) = if dist > 1e-6 { (dx / dist, dy / dist) } else { (1.0, 0.0) };
        if self.blocking {
            let absorbed = npc_dmg * self.block_absorb;
            let (dmg, label) = if self.stamina >= absorbed {
                self.spend(absorbed);
                (((npc_dmg * NPC_BLOCK_CHIP) * 100.0).round() / 100.0, "BLOCKED")
            } else {
                self.blocking = false;
                let s = self.stamina;
                self.spend(s);
                (((npc_dmg * 0.6) * 100.0).round() / 100.0, "GUARD BROKEN")
            };
            self.hp = (self.hp - dmg).max(0.0);
            self.events.push(json!({
                "type": "combat_event", "kind": "block", "tick": t,
                "attacker_id": nid, "target_id": "player", "damage": dmg, "x": px, "y": py, "yaw": yaw, "label": label,
            }));
        } else {
            let dmg = (npc_dmg * 100.0).round() / 100.0;
            self.hp = (self.hp - dmg).max(0.0);
            let pr = world.bodies["player"].radius;
            let [nx, ny] = sweep_pos(world, pb_pos[0], pb_pos[1], ux * PLAYER_KNOCKBACK_M, uy * PLAYER_KNOCKBACK_M, pr);
            let pb = world.bodies.get_mut("player").unwrap();
            pb.x = nx;
            pb.y = ny;
            self.pending = None;
            self.events.push(json!({
                "type": "combat_event", "kind": "hit", "tick": t,
                "attacker_id": nid, "target_id": "player", "damage": dmg, "x": px, "y": py, "yaw": yaw, "label": "",
            }));
            self.events.push(json!({"type": "camera_shake", "intensity": 12.0, "duration_ms": 260.0}));
            self.hooks.push(CombatHook::PlayerHit {
                attacker_id: nid.to_string(),
                dmg,
                tick: t,
            });
        }
        world.bodies.get_mut("player").unwrap().hp = self.hp;
        if self.hp <= 0.0 {
            self.player_downed(nid, world);
        }
    }

    fn player_downed(&mut self, by: &str, world: &World) {
        self.downed = true;
        self.blocking = false;
        self.pending = None;
        self.dodge_ticks_left = 0;
        self.iframe_ticks_left = 0;
        let hostiles: Vec<String> = self.hostile_npcs.drain().collect();
        for nid in hostiles {
            if let Some(st) = self.npcs.get_mut(&nid)
                && matches!(st.state.as_str(), "windup" | "recover") {
                    st.state = "idle".into();
                    st.state_ticks = 0;
                    st.state_left = 0;
                    st.anchor = None;
                }
        }
        let pb = &world.bodies["player"];
        self.events.push(json!({
            "type": "combat_event",
            "kind": "player_downed",
            "tick": world.tick,
            "by": by,
            "x": (pb.x * 100.0).round() / 100.0,
            "y": (pb.y * 100.0).round() / 100.0,
            "label": "DOWNED",
        }));
        self.hooks.push(CombatHook::PlayerDowned {
            by: by.to_string(),
            tick: world.tick,
        });
    }

    pub fn buffs_wire(&self) -> Vec<Value> {
        self.buffs
            .iter()
            .map(|(k, &v)| {
                let label = match k.as_str() {
                    "second_wind" => "Second Wind",
                    "ale_courage" => "Ale Courage",
                    other => other,
                };
                let secs = ((v as f64) / (TICK_HZ as f64) * 10.0).round() / 10.0;
                json!({
                    "id": k,
                    "label": label,
                    "remaining_s": secs,
                })
            })
            .collect()
    }
}

fn sweep_pos(world: &World, mut x: f64, mut y: f64, dx: f64, dy: f64, r: f64) -> [f64; 2] {
    let d = dx.hypot(dy);
    let n = ((d / 0.08).ceil() as usize).max(1);
    let sx = dx / (n as f64);
    let sy = dy / (n as f64);
    for _ in 0..n {
        let [nx, ny] = world.resolve_circle(x + sx, y + sy, r);
        x = nx;
        y = ny;
    }
    [x, y]
}

//! Authoritative 30 Hz native Rust `SaltmereGameEngine` for SALTMERE: CURFEW BELL.
//!
//! Runs directly in-process on a background thread (zero Python, zero child process, zero sockets)
//! and speaks the exact wire protocol expected by `game/bevy_client/src/protocol.rs`.

use crate::game::combat::{CombatHook, CombatSystem, RESPAWN_FINE, RESPAWN_POS};
use crate::game::items::{
    COIN_AUTO_PICKUP_M, GATE_KEY_INTERACT_M, GroundPickup, INTERACT_WORLD_M, PICKUP_INTERACT_M,
    PlayerInventory, WorldInteractable, build_interactables, item_def, resolve_item_id,
};
use crate::game::law_and_social::{LawSystem, SOCIAL_RANGE_M, kael_social_line};
use crate::game::living_world::{BEAT_ORDER, ENGAGED_HOLD_TICKS, LivingWorldDirector};
use crate::game::navigation::{NavAssist, player_slide_velocity};
use crate::game::s2_worker::{AsyncS2Worker, S2Completed, S2Job};
use crate::game::story::{DecisionContext, StoryDirector, StoryEffect, portrait_key};
use crate::game::world_builder::{
    BuiltWorld, CAST_ORDER, STALL_SPECS, build_saltmere_world, sprite_archetype_for, ware_to_wire,
    wares_for_merchant,
};
use crate::game::world_events::{NpcSocialDirector, WorldEventDirector, tone_radius};
use crate::ml::s1_gru::BridgedS1Runtime;
use crate::sim::canon::WorldCanon;
use crate::sim::human_prior::step_human_prior;
use crate::sim::mind::{assign_lod_tiers, default_stance_for};
use crate::sim::obs_encoder::EgocentricObsEncoder;
use crate::sim::prompt::build_prompt_blocks;
use crate::sim::types::{
    DT, GameAction, InterruptEvent, MotorAction, UtteranceRecord, dist2d, wrap_angle,
};
use crossbeam_channel::{Receiver, Sender, unbounded};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

const SIM_HZ: f64 = 30.0;
const PLAYER_WALK_SPEED: f64 = 2.85;
const PLAYER_SPRINT_SPEED: f64 = 4.2;
const CLIENT_SYNC_MAX_STEP_M: f64 = 0.85;
const CLIENT_SYNC_DODGE_MAX_STEP_M: f64 = 1.35;
const GIVE_ITEM_MAX_DIST_M: f64 = 3.0;
const SHOW_ITEM_MAX_DIST_M: f64 = 3.5;

const RATION_BOARD_CLUES: [&str; 4] = [
    "CURFEW BY ORDER OF THE HARBOR WATCH: quays clear at the bell. Shed keys held by Sgt. Marr, Gate-Watchman Hale and Factor Fenn only.",
    "Scratched under the Guild seal: 'Ask the tally-clerk why the barley numbers never match.'",
    "Smudged chalk by the ration line: 'E.B. sings to the Watch for a bowl of soup.'",
    "Tarred thumbprint on a torn notice: 'Eastern pier, after the bell. Bring Corwen's writ.'",
];

#[derive(Debug, Clone)]
pub struct NativeEngineConfig {
    pub backend: String, // "live" | "fast-mock"
    pub repo_root: PathBuf,
    pub seed: u64,
    pub model_path: Option<PathBuf>,
    pub persona_bank_path: Option<PathBuf>,
    pub style_alpha: f32,
}

impl Default for NativeEngineConfig {
    fn default() -> Self {
        Self {
            backend: "live".into(),
            repo_root: PathBuf::from("."),
            seed: 42,
            model_path: None,
            persona_bank_path: None,
            style_alpha: 0.5,
        }
    }
}

#[derive(Debug, Clone)]
struct MapPinRec {
    id: String,
    x: f64,
    y: f64,
    label: String,
    by: String,
    tick: i64,
}

#[derive(Debug, Clone)]
struct ActiveSpeech {
    text: String,
    until_tick: i64,
    interrupted: bool,
}

pub struct SaltmereGameEngine {
    pub cfg: NativeEngineConfig,
    pub built: BuiltWorld,
    pub nav_assist: NavAssist,
    pub obs_encoder: EgocentricObsEncoder,
    pub s1_live: Option<BridgedS1Runtime>,
    pub s1_label: String,
    pub s1_ms_ema: f64,
    pub s2_worker: AsyncS2Worker,

    pub inventory: PlayerInventory,
    pub player_silver: i64,
    pub combat: CombatSystem,
    pub story: StoryDirector,
    pub law: LawSystem,
    pub living: LivingWorldDirector,
    pub social: NpcSocialDirector,
    pub world_events: WorldEventDirector,

    pub pickups: Vec<GroundPickup>,
    pub interactables: Vec<WorldInteractable>,
    pub journal: Vec<Value>,
    journal_seq: i64,
    pickup_seq: i64,
    board_clue_idx: usize,

    map_pins: Vec<MapPinRec>,
    trade_mults: HashMap<String, f32>,
    active_speech: HashMap<String, ActiveSpeech>,
    streaming_speech: HashMap<String, String>,

    // Player input state
    player_input: [f64; 2],
    player_sprint: bool,
    player_seq: Option<u64>,
    client_player_pos: Option<[f64; 3]>,
    focused_npc_id: Option<String>,
    last_move_tick: i64,

    // Outbound message queue (drained by host loop or tests)
    pub outbox: Vec<Value>,
    pub tier_counts: (i32, i32, i32),
    pub sim_hz_ema: f64,
    start_instant: Instant,
}

impl SaltmereGameEngine {
    pub fn new(cfg: NativeEngineConfig) -> Result<Self, String> {
        let rt_dir = cfg.repo_root.join("game/assets/runtime");
        let canon = WorldCanon::load(&rt_dir.join("saltmere_canon.json"))?;
        let mut built = build_saltmere_world(canon.clone(), cfg.seed);

        let mut s1_live = None;
        let mut s1_label = "human-prior".to_string();
        if cfg.backend == "live" {
            let s1_p = rt_dir.join("s1_v3_bridged.bin");
            let br_p = rt_dir.join("bridge_v3_s3b.bin");
            if s1_p.is_file() && br_p.is_file() {
                match BridgedS1Runtime::load(&s1_p, &br_p) {
                    Ok(rt) => {
                        s1_live = Some(rt);
                        s1_label = "rust-gru-bridge-v3".into();
                    }
                    Err(e) => eprintln!("[saltmere-s1] load fallback to human-prior: {e}"),
                }
            }
        }

        let s2_worker = AsyncS2Worker::start(
            &cfg.backend,
            &cfg.repo_root,
            cfg.model_path.as_deref(),
            cfg.persona_bank_path.as_deref(),
            cfg.style_alpha,
            canon,
            cfg.seed,
        );

        let order: Vec<String> = CAST_ORDER.iter().map(|s| s.to_string()).collect();
        let combat = CombatSystem::new(&mut built.world, &built.cards_by_npc, &order);
        let story = StoryDirector::new(&built.canon);
        let mut living = LivingWorldDirector::default();
        living.reset(&built.world, &built.nav);
        let nav_assist = NavAssist::new(built.nav.clone());

        let mut eng = Self {
            cfg,
            built,
            nav_assist,
            obs_encoder: EgocentricObsEncoder::default(),
            s1_live,
            s1_label,
            s1_ms_ema: 0.0,
            s2_worker,
            inventory: PlayerInventory::default(),
            player_silver: 14,
            combat,
            story,
            law: LawSystem::default(),
            living,
            social: NpcSocialDirector::default(),
            world_events: WorldEventDirector::default(),
            pickups: Vec::new(),
            interactables: build_interactables(),
            journal: Vec::new(),
            journal_seq: 0,
            pickup_seq: 0,
            board_clue_idx: 0,
            map_pins: Vec::new(),
            trade_mults: HashMap::new(),
            active_speech: HashMap::new(),
            streaming_speech: HashMap::new(),
            player_input: [0.0, 0.0],
            player_sprint: false,
            player_seq: None,
            client_player_pos: None,
            focused_npc_id: None,
            last_move_tick: -100,
            outbox: Vec::new(),
            tier_counts: (3, 8, 5),
            sim_hz_ema: 30.0,
            start_instant: Instant::now(),
        };

        eng.add_journal(
            "story",
            "Arrival at Saltmere Wharf",
            "Three weeks since the barley barges sank. Talk to the locals, uncover Osric's tallies, or pick your side before the curfew bell.",
        );
        eng.outbox.clear(); // initial journal goes in world_meta
        Ok(eng)
    }

    pub fn initial_messages(&self) -> Vec<Value> {
        vec![
            json!({
                "type": "world_meta",
                "layout": self.built.layout_meta,
                "journal": self.journal,
            }),
            self.build_state_frame(),
            self.build_telemetry_event(),
        ]
    }

    fn emit(&mut self, msg: Value) {
        self.outbox.push(msg);
    }

    fn add_journal(&mut self, kind: &str, title: &str, text: &str) {
        self.journal_seq += 1;
        let entry = json!({
            "id": format!("j{}", self.journal_seq),
            "tick": self.built.world.tick,
            "kind": kind,
            "title": title,
            "text": text,
        });
        self.journal.push(entry.clone());
        if self.journal.len() > 40 {
            self.journal.drain(..self.journal.len() - 40);
        }
        self.emit(json!({"type": "journal_entry", "entry": entry}));
    }

    // ------------------------------------------------------------------ 30 Hz sim step
    pub fn step_once(&mut self) {
        let t = self.built.world.tick;

        // 1. Drain live streaming tokens from S2
        for tok in self.s2_worker.drain_tokens() {
            let entry = self.streaming_speech.entry(tok.npc_id.clone()).or_default();
            entry.push_str(&tok.delta);
            let full = entry.clone();
            let (name, style) = self
                .built
                .cards_by_npc
                .get(&tok.npc_id)
                .map(|c| (c.name.clone(), c.speech_style.clone()))
                .unwrap_or_else(|| (tok.npc_id.clone(), String::new()));
            self.emit(json!({
                "type": "speech_token",
                "npc_id": tok.npc_id,
                "name": name,
                "style": style,
                "delta": tok.delta,
                "text": full,
            }));
        }

        // 2. Apply completed S2 decisions
        for done in self.s2_worker.drain_completed() {
            self.apply_s2_completed(done);
        }

        // 3. Player kinematics (client-synced or server-integrated)
        let server_moves_player = self.client_player_pos.is_none();
        self.step_player_motion(server_moves_player);

        // 4. Auto-pickup nearby coin pouches
        self.auto_pickup_coins();

        // 5. Harbor clock -> auto beat shift
        if let Some(due_beat) = self.living.clock.advance(t, &self.built.world.beat) {
            self.cmd_shift_beat(Some(due_beat), "clock");
        }

        // 6. Update law, world events, ambient social, living world
        let has_writ = self.inventory.has("guild_wharf_pass", 1);
        self.law
            .update(&self.built.world, &mut self.built.agents, &self.combat, has_writ);
        for (gid, reason) in self.law.pending_hostiles.drain(..).collect::<Vec<_>>() {
            self.combat.make_hostile(&gid, &reason, &mut self.built.world);
        }
        for ev in self.law.events.drain(..).collect::<Vec<_>>() {
            self.emit(ev);
        }
        for b in self.law.barks.drain(..).collect::<Vec<_>>() {
            self.emit_ambient_speech(&b.npc_id, &b.text, &b.tone, Some("player"), None, b.loud);
        }

        self.world_events.update(
            &self.built.world,
            &self.built.nav,
            &self.combat,
            &self.law,
            &mut self.living,
            &mut self.social,
        );
        for ev in self.world_events.events.drain(..).collect::<Vec<_>>() {
            self.emit(ev);
        }
        for (lt, lx) in self.world_events.pending_leads.drain(..).collect::<Vec<_>>() {
            self.add_journal("lead", &lt, &lx);
            self.emit(json!({"type": "toast", "kind": "story", "text": format!("Journal lead: {lt}")}));
        }

        let ev_busy = self.world_events.active_participants();
        self.social.update(
            &self.built.world,
            &self.built.nav,
            &self.built.cards_by_npc,
            &self.combat,
            &self.law,
            &mut self.living,
            &ev_busy,
        );
        for line in self.social.emitted_lines.drain(..).collect::<Vec<_>>() {
            self.emit_ambient_speech(
                &line.npc_id,
                &line.text,
                &line.tone,
                line.partner_id.as_deref(),
                line.event_id.as_deref(),
                line.loud,
            );
        }

        self.living.update(
            &self.built.world,
            &self.built.nav,
            &self.combat,
            &self.law,
            self.story.branch.as_deref(),
        );
        for ev in self.living.events.drain(..).collect::<Vec<_>>() {
            self.emit(ev);
        }

        // 7. Update focus & AI-LOD tiers
        self.update_focused_npc();
        let order: Vec<String> = CAST_ORDER.iter().map(|s| s.to_string()).collect();
        self.tier_counts = assign_lod_tiers(
            &mut self.built.agents,
            &order,
            &self.built.world,
            self.focused_npc_id.as_deref(),
            3,
            8,
        );

        // 8. Perception + Routine targets
        let mut spot_lookup: HashMap<String, Vec<crate::sim::types::ActivitySpot>> = HashMap::new();
        for sp in &self.built.world.activity_spots {
            spot_lookup
                .entry(sp.activity_type.clone())
                .or_default()
                .push(sp.clone());
        }
        let spot_refs: HashMap<String, Vec<&crate::sim::types::ActivitySpot>> = spot_lookup
            .iter()
            .map(|(k, v)| (k.clone(), v.iter().collect()))
            .collect();
        let p_pos = self.built.world.bodies["player"].pos();

        self.nav_assist.engaged_npcs.clear();
        for &nid in &CAST_ORDER {
            let engaged = self.living.is_engaged(nid, t);
            if engaged {
                self.nav_assist.engaged_npcs.insert(nid.to_string(), p_pos);
            }
            let forced_target = self.living.target_for_npc(nid, t, &self.combat);
            let hostile = self.combat.hostile_npcs.contains(nid);
            if let Some(ag) = self.built.agents.get_mut(nid) {
                ag.step_perception_and_routine(&self.built.world, &spot_refs, forced_target, engaged, hostile);
            }
        }

        // 9. System 1 motor step (live pure-Rust GRU+Bridge or HumanPrior) + NavAssist
        let s1_t0 = Instant::now();
        let mut nav_budget = 4;
        for &nid in &CAST_ORDER {
            if self.combat.is_npc_down(nid) {
                continue;
            }
            let ag = &self.built.agents[nid];
            let body = &self.built.world.bodies[nid];
            let raw_act = if let Some(ref mut s1) = self.s1_live {
                let (obs, cond, crisis) = self.obs_encoder.encode_one(ag, &self.built.world);
                let out = s1.step_npc(nid, t, body.facing, body.max_speed, &obs, &cond, crisis);
                let iv = if out.interrupt_fired {
                    Some(InterruptEvent {
                        event_type: "learned_interrupt".into(),
                        source_id: None,
                        tick: t,
                        urgency: out.interrupt_prob,
                    })
                } else {
                    None
                };
                MotorAction {
                    vx: out.vx,
                    vy: out.vy,
                    facing_rad: out.facing_rad,
                    misc_action: out.misc_action.to_string(),
                    interrupt_prob: out.interrupt_prob,
                    interrupt_triggered: iv,
                }
            } else {
                step_human_prior(ag, &self.built.world)
            };

            let assisted = self
                .nav_assist
                .assist_one(ag, raw_act, &self.built.world, &mut nav_budget);
            if let Some(b) = self.built.world.bodies.get_mut(nid) {
                b.cmd_vx = assisted.vx;
                b.cmd_vy = assisted.vy;
                b.cmd_facing = assisted.facing_rad;
            }
        }
        let s1_ms = s1_t0.elapsed().as_secs_f64() * 1000.0;
        self.s1_ms_ema = if self.s1_ms_ema == 0.0 { s1_ms } else { 0.85 * self.s1_ms_ema + 0.15 * s1_ms };

        // 10. Combat pre-physics -> World physics -> Combat tick
        self.combat.pre_physics(&mut self.built.world);
        self.built.world.step_physics();
        let sprinting = self.player_sprint && self.player_input[0].hypot(self.player_input[1]) > 0.1;
        self.combat.tick(
            &mut self.built.world,
            &mut self.built.agents,
            &self.inventory,
            sprinting,
            server_moves_player,
        );
        for ev in self.combat.events.drain(..).collect::<Vec<_>>() {
            self.emit(ev);
        }
        for hook in self.combat.hooks.drain(..).collect::<Vec<_>>() {
            self.handle_combat_hook(hook);
        }

        // 11. Story timer tick
        let sfx = self.story.tick(self.built.world.tick, self.combat.downed);
        if !sfx.is_empty() {
            self.apply_story_effects(sfx, "Harbor Watch");
        }

        // 12. Expire old speech bubbles
        let now_t = self.built.world.tick;
        self.active_speech.retain(|_, sp| now_t < sp.until_tick);
    }

    fn step_player_motion(&mut self, server_moves_player: bool) {
        let t = self.built.world.tick;
        if let Some([cx, cy, cyaw]) = self.client_player_pos.take() {
            if !self.combat.downed {
                let pb = &self.built.world.bodies["player"];
                let dx = cx - pb.x;
                let dy = cy - pb.y;
                let d = dx.hypot(dy);
                let max_step = if self.combat.dodge_ticks_left > 0 {
                    CLIENT_SYNC_DODGE_MAX_STEP_M
                } else {
                    CLIENT_SYNC_MAX_STEP_M
                };
                let (ux, uy) = if d > max_step && d > 1e-6 {
                    (dx * max_step / d, dy * max_step / d)
                } else {
                    (dx, dy)
                };
                let n = ((ux.hypot(uy) / 0.08).ceil() as usize).max(1);
                let (mut x, mut y) = (pb.x, pb.y);
                let r = pb.radius;
                for _ in 0..n {
                    let p = self.built.world.resolve_circle(x + ux / n as f64, y + uy / n as f64, r);
                    x = p[0];
                    y = p[1];
                }
                let pb = self.built.world.bodies.get_mut("player").unwrap();
                pb.vx = (x - pb.x) / DT;
                pb.vy = (y - pb.y) / DT;
                pb.x = x;
                pb.y = y;
                pb.facing = wrap_angle(cyaw);
                pb.cmd_facing = pb.facing;
            }
            return;
        }
        if !server_moves_player || self.combat.downed || self.combat.dodge_ticks_left > 0 {
            return;
        }
        if t - self.last_move_tick > 12 {
            self.player_input = [0.0, 0.0];
        }
        let [ix, iy] = self.player_input;
        let mag = ix.hypot(iy);
        let pb_pos = self.built.world.bodies["player"].pos();
        let pb_r = self.built.world.bodies["player"].radius;
        if mag > 1e-4 {
            let spd = if self.player_sprint && self.combat.stamina > 0.5 {
                PLAYER_SPRINT_SPEED
            } else {
                PLAYER_WALK_SPEED
            };
            let raw_v = [(ix / mag) * spd, (iy / mag) * spd];
            let v = player_slide_velocity(pb_pos, raw_v, &self.built.nav.boxes, pb_r);
            let [nx, ny] = self.built.world.resolve_circle(pb_pos[0] + v[0] * DT, pb_pos[1] + v[1] * DT, pb_r);
            let pb = self.built.world.bodies.get_mut("player").unwrap();
            pb.vx = (nx - pb.x) / DT;
            pb.vy = (ny - pb.y) / DT;
            pb.x = nx;
            pb.y = ny;
            pb.facing = v[1].atan2(v[0]);
            pb.cmd_facing = pb.facing;
        } else {
            let pb = self.built.world.bodies.get_mut("player").unwrap();
            pb.vx = 0.0;
            pb.vy = 0.0;
        }
    }

    fn auto_pickup_coins(&mut self) {
        let p_pos = self.built.world.bodies["player"].pos();
        let mut gained = 0i64;
        self.pickups.retain(|p| {
            if p.is_coin_only() && p.dist_to(p_pos[0], p_pos[1]) <= COIN_AUTO_PICKUP_M {
                gained += p.silver;
                false
            } else {
                true
            }
        });
        if gained > 0 {
            self.player_silver += gained;
            self.emit(json!({"type": "toast", "kind": "coin", "text": format!("+{gained} silver")}));
        }
    }

    fn update_focused_npc(&mut self) {
        let p_pos = self.built.world.bodies["player"].pos();
        let mut best: Option<(f64, String)> = None;
        for &nid in &CAST_ORDER {
            if self.combat.is_npc_down(nid) {
                continue;
            }
            let d = dist2d(self.built.world.bodies[nid].pos(), p_pos);
            if d <= 3.8 && best.as_ref().is_none_or(|b| d < b.0) {
                best = Some((d, nid.to_string()));
            }
        }
        self.focused_npc_id = best.map(|x| x.1);
    }

    fn nearest_npc(&self, hint: Option<&str>, max_dist: f64) -> Option<String> {
        let p_pos = self.built.world.bodies["player"].pos();
        if let Some(h) = hint {
            if self.built.agents.contains_key(h) && !self.combat.is_npc_down(h) {
                if dist2d(self.built.world.bodies[h].pos(), p_pos) <= max_dist + 1.5 {
                    return Some(h.to_string());
                }
            }
        }
        let mut best: Option<(f64, String)> = None;
        for &nid in &CAST_ORDER {
            if self.combat.is_npc_down(nid) {
                continue;
            }
            let d = dist2d(self.built.world.bodies[nid].pos(), p_pos);
            if d <= max_dist && best.as_ref().is_none_or(|b| d < b.0) {
                best = Some((d, nid.to_string()));
            }
        }
        best.map(|x| x.1)
    }

    // ------------------------------------------------------------------ Combat hooks
    fn handle_combat_hook(&mut self, hook: CombatHook) {
        match hook {
            CombatHook::NpcStruck { npc_id, tick, .. } => {
                let is_g = LawSystem::is_guard(&npc_id);
                let pos = self.built.world.bodies[&npc_id].pos();
                if let Some(ag) = self.built.agents.get_mut(&npc_id) {
                    ag.adjust_rel("player", -0.35, 0.35, 0.55);
                    ag.add_memory("Kael struck me on the wharf");
                    ag.beliefs.attacked = Some(crate::sim::mind::AttackedBelief {
                        attacker_id: "player".into(),
                        tick,
                        position: self.built.world.bodies["player"].pos(),
                    });
                }
                self.law.report_crime(
                    if is_g { "guard_assault" } else { "assault" },
                    Some(&npc_id),
                    pos,
                    &self.built.world,
                    &mut self.built.agents,
                    &self.combat,
                );
            }
            CombatHook::NpcSurrender { npc_id, .. } => {
                let name = self.story.name(&npc_id);
                self.emit(json!({"type": "toast", "kind": "info", "text": format!("{name} yields!")}));
            }
            CombatHook::NpcKnockout { npc_id, tick } => {
                let is_g = LawSystem::is_guard(&npc_id);
                let pos = self.built.world.bodies[&npc_id].pos();
                // Drop silver + shed key if keyholder
                self.pickup_seq += 1;
                let drop_item = if crate::game::world_builder::KEYHOLDERS.contains(&npc_id.as_str())
                    && !self.inventory.has("shed_key", 1)
                {
                    Some("shed_key".to_string())
                } else {
                    None
                };
                self.pickups.push(GroundPickup {
                    pickup_id: format!("pk{}", self.pickup_seq),
                    x: pos[0],
                    y: pos[1],
                    item_id: drop_item,
                    qty: 1,
                    silver: if is_g { 6 } else { 4 },
                    source: npc_id.clone(),
                    tick,
                });
                self.law.report_crime(
                    "knockout",
                    Some(&npc_id),
                    pos,
                    &self.built.world,
                    &mut self.built.agents,
                    &self.combat,
                );
                let fx = self.story.on_npc_downed(&npc_id, tick, is_g);
                if !fx.is_empty() {
                    self.apply_story_effects(fx, "Harbor Watch");
                }
            }
            CombatHook::PlayerHit { .. } => {}
            CombatHook::PlayerDowned { .. } => {
                self.emit(json!({"type": "toast", "kind": "warn", "text": "You were knocked out! Press R to wake by the Tavern."}));
            }
        }
    }

    // ------------------------------------------------------------------ S2 Enqueue & Completion
    fn enqueue_s2(
        &mut self,
        nid: &str,
        priority: i32,
        forced_direct: bool,
        player_prompt: &str,
        social_verb: Option<(String, i32)>,
    ) {
        let Some(card) = self.built.cards_by_npc.get(nid).cloned() else { return };
        let Some(ag) = self.built.agents.get(nid) else { return };
        let t = self.built.world.tick;
        let my_pos = self.built.world.bodies[nid].pos();
        let p_pos = self.built.world.bodies["player"].pos();
        let near_player = dist2d(my_pos, p_pos) <= 4.5;
        let shuttered = ag
            .stall_id
            .as_deref()
            .and_then(|sid| self.built.world.obstacles.get(sid))
            .is_some_and(|o| o.shuttered);

        let earshot_ids = self.built.world.within_earshot(nid, 5.5);
        let earshot_names: Vec<String> = earshot_ids
            .iter()
            .filter(|id| id.as_str() != "player")
            .filter_map(|id| self.built.cards_by_npc.get(id).map(|c| c.name.clone()))
            .collect();
        let superior_in_earshot = earshot_ids.iter().any(|id| {
            self.built
                .cards_by_npc
                .get(id)
                .is_some_and(|c| c.rank > card.rank && c.archetype == card.archetype)
        });

        let mut story_parts = vec![
            self.story.format_npc_story_l3(nid, t, &earshot_ids),
            self.living.l3_line(nid, &self.built.world.beat),
        ];
        story_parts.extend(self.law.l3_lines(nid));
        story_parts.extend(self.social.l3_lines(nid, t, &self.built.cards_by_npc));
        if let Some((ref v, rung)) = social_verb {
            story_parts.push(format!("[SOCIAL] verb={v} (rung {rung} of 3)"));
        }
        let story_block = story_parts
            .into_iter()
            .filter(|s| !s.trim().is_empty())
            .collect::<Vec<_>>()
            .join("\n");

        let affordances = ag.build_affordances(&self.built.world);
        let legal_cmds = ag.legal_game_actions(&self.built.world, near_player, shuttered);
        let recent = self
            .s2_worker
            .recent_dialogue
            .get(nid)
            .cloned()
            .unwrap_or_default();

        let prompt = build_prompt_blocks(
            &self.built.canon,
            &card,
            ag,
            &self.built.world,
            &affordances,
            &legal_cmds,
            &recent,
            &earshot_names,
            &story_block,
            player_prompt,
        );

        let rel = ag.rel_player();
        let was_attacked = ag.beliefs.attacked.as_ref().is_some_and(|a| t - a.tick <= 180);
        let player_armed = self.built.world.bodies["player"].armed;
        let in_crisis = was_attacked || player_armed || !ag.beliefs.recent_crimes(t, 240).is_empty();
        let presented_item = self.story.recent_presentation(nid, t);

        self.s2_worker.enqueue(S2Job {
            npc_id: nid.to_string(),
            tick: t,
            priority,
            forced_direct,
            card,
            self_pos: my_pos,
            prompt,
            affordances,
            legal_cmds,
            beat: self.built.world.beat.clone(),
            trust: rel.trust,
            grudge: rel.grudge,
            fear: rel.fear,
            stress: ag.internal.stress,
            patience: ag.internal.patience,
            superior_in_earshot,
            in_crisis,
            player_armed,
            was_attacked,
            player_prompt: player_prompt.to_string(),
            social_verb,
            presented_item,
            overheard_names: earshot_names,
            recent_dialogue: recent,
        });
    }

    fn apply_s2_completed(&mut self, done: S2Completed) {
        let t = self.built.world.tick;
        let nid = done.npc_id.clone();
        self.streaming_speech.remove(&nid);

        if let (Some(s1), Some(h)) = (&mut self.s1_live, &done.hidden_vec) {
            s1.push_latent(&nid, h, t, None);
        }

        let Some(card) = self.built.cards_by_npc.get(&nid).cloned() else { return };
        let say_text = done.packet.say.clone();
        let ga = done.packet.game_action.clone();
        let stance = done.packet.stance.clone();

        if let Some(ag) = self.built.agents.get_mut(&nid) {
            ag.last_thought = done.thought.clone();
            ag.last_game_action = ga.clone();
            ag.publish_intent(done.packet.clone(), t);
            ag.last_s2_tick = t;
            ag.pending_interrupts.clear();
        }

        if done.forced_direct && !done.player_prompt.is_empty() {
            self.s2_worker
                .record_exchange(&nid, &done.player_prompt, say_text.as_deref());
        }

        if let Some(ref text) = say_text {
            if !text.trim().is_empty() {
                let dur = ((text.len() as f64) * 1.6 + 60.0).clamp(90.0, 210.0) as i64;
                self.active_speech.insert(
                    nid.clone(),
                    ActiveSpeech {
                        text: text.clone(),
                        until_tick: t + dur,
                        interrupted: false,
                    },
                );
                let pos = self.built.world.bodies[&nid].pos();
                self.emit(json!({
                    "type": "speech",
                    "tick": t,
                    "npc_id": nid,
                    "name": card.name,
                    "role_title": card.role_title,
                    "archetype": card.archetype,
                    "sprite_key": sprite_archetype_for(&nid),
                    "style": card.speech_style,
                    "text": text,
                    "thought": done.thought,
                    "loud": stance.urgency >= 0.75 || stance.aggression >= 0.65,
                    "game_action": {"cmd": ga.cmd, "target": ga.target, "value": ga.value},
                    "pos": [(pos[0] * 100.0).round() / 100.0, (pos[1] * 100.0).round() / 100.0],
                    "ambient": false,
                    "tone": "",
                    "partner_id": Value::Null,
                    "event_id": Value::Null,
                }));
            }
        }

        // Execute legal game_action side effects
        self.execute_game_action(&nid, &card, &ga, &stance);

        // Evaluate story decision
        let earshot = self.built.world.within_earshot(&nid, 5.5);
        let rel = self
            .built
            .agents
            .get(&nid)
            .map(|a| a.rel_player())
            .unwrap_or_default();
        let p_items: HashSet<String> = self.inventory.counts.keys().cloned().collect();
        let ctx = DecisionContext {
            npc_id: nid.clone(),
            tick: t,
            cmd: ga.cmd.clone(),
            stance_trust: stance.trust,
            aggression: stance.aggression,
            trust: rel.trust,
            grudge: rel.grudge,
            within_earshot: earshot,
            say: say_text.unwrap_or_default(),
            player_prompt: done.player_prompt,
            hostile: self.combat.hostile_npcs.contains(&nid),
            downed: self.combat.is_npc_down(&nid),
            player_items: p_items,
        };
        let sfx = self.story.evaluate_npc_decision(&ctx);
        if !sfx.is_empty() {
            self.apply_story_effects(sfx, &card.name);
        }
    }

    fn execute_game_action(&mut self, nid: &str, card: &crate::sim::canon::CharacterCard, ga: &GameAction, stance: &crate::sim::types::Stance) {
        let t = self.built.world.tick;
        match ga.cmd.as_str() {
            "open_trade" => {
                let mult = if ga.value <= 0.0 { 1.0 } else { ga.value.clamp(0.75, 1.50) };
                self.trade_mults.insert(nid.to_string(), mult);
                let wares: Vec<Value> = wares_for_merchant(nid)
                    .iter()
                    .map(|w| ware_to_wire(w, mult))
                    .collect();
                self.emit(json!({
                    "type": "trade_open",
                    "npc_id": nid,
                    "merchant_name": card.name,
                    "role_title": card.role_title,
                    "sprite_key": sprite_archetype_for(nid),
                    "price_mult": mult,
                    "wares": wares,
                    "tick": t,
                }));
            }
            "refuse_service" | "close_shop" => {
                let shutter = ga.cmd == "close_shop";
                let stall_id = self
                    .built
                    .agents
                    .get(nid)
                    .and_then(|a| a.stall_id.clone())
                    .unwrap_or_default();
                if shutter && !stall_id.is_empty() {
                    if let Some(o) = self.built.world.obstacles.get_mut(&stall_id) {
                        o.shuttered = true;
                    }
                }
                if let Some(a) = self.built.agents.get_mut(nid) {
                    a.refused_player = true;
                }
                self.emit(json!({
                    "type": "stall_state",
                    "npc_id": nid,
                    "stall_id": stall_id,
                    "shuttered": shutter,
                    "refused": !shutter,
                    "name": card.name,
                }));
            }
            "unlock_door" => {
                self.set_shed_gate(true, nid, &card.name);
            }
            "lock_door" => {
                self.set_shed_gate(false, nid, &card.name);
            }
            "give_reward" => {
                let amt = if ga.value > 0.0 { ga.value.round() as i64 } else { 4 };
                self.player_silver += amt;
                self.emit(json!({"type": "toast", "kind": "coin", "text": format!("{} pressed +{amt} silver into your hand!", card.name)}));
            }
            "accept_bribe" => {
                let amt = (if ga.value > 0.0 { ga.value.round() as i64 } else { 5 }).min(self.player_silver);
                if amt > 0 {
                    self.player_silver -= amt;
                    if let Some(a) = self.built.agents.get_mut(nid) {
                        a.adjust_rel("player", 0.25, -0.05, -0.15);
                    }
                    self.emit(json!({"type": "toast", "kind": "coin", "text": format!("{} pocketed {amt} silver.", card.name)}));
                }
            }
            "offer_favor" => {
                self.inventory.add_token(&format!("Favor: {}", card.name));
                self.emit(json!({"type": "toast", "kind": "story", "text": format!("{} owes you a favor on the wharf.", card.name)}));
            }
            "mark_map_location" => {
                let (x, y, label) = match ga.target.as_str() {
                    "dock_lookout" => (17.2, 1.8, "Eastern Pier Lookout"),
                    "hearth_table" => (5.2, 14.8, "Tarred Lantern Tavern"),
                    _ => (15.8, 13.6, "Bonded Grain Shed"),
                };
                self.map_pins.retain(|p| p.id != ga.target);
                self.map_pins.push(MapPinRec {
                    id: ga.target.clone(),
                    x,
                    y,
                    label: label.into(),
                    by: card.name.clone(),
                    tick: t,
                });
                self.emit(json!({"type": "toast", "kind": "info", "text": format!("{} marked {label} on your harbor map.", card.name)}));
            }
            "pull_alarm" => {
                self.ring_curfew_bell();
            }
            "draw_weapon" | "aim_warning" | "shove_or_brawl" | "attack_lethal" => {
                if let Some(b) = self.built.world.bodies.get_mut(nid) {
                    b.armed = true;
                }
                if CombatSystem::should_turn_hostile_from_game_action(&ga.cmd, stance.aggression) {
                    self.combat.make_hostile(nid, &ga.cmd, &mut self.built.world);
                }
            }
            _ => {}
        }
    }

    fn set_shed_gate(&mut self, open: bool, actor_id: &str, actor_name: &str) {
        if let Some(d) = self.built.world.obstacles.get_mut("shed_gate") {
            d.is_open = open;
            d.locked = !open;
            d.blocks_movement = !open;
            d.occludes = !open;
        }
        self.built.nav.rebuild(&self.built.world);
        self.nav_assist.nav = self.built.nav.clone();
        self.nav_assist.invalidate_paths(None);
        self.emit(json!({
            "type": "door_state",
            "door_id": "shed_gate",
            "locked": !open,
            "is_open": open,
            "actor_id": actor_id,
            "actor_name": actor_name,
        }));
        if open {
            self.emit(json!({"type": "toast", "kind": "story", "text": format!("{actor_name} unbarred the Bonded Shed Gate!")}));
        }
    }

    fn ring_curfew_bell(&mut self) {
        let t = self.built.world.tick;
        self.emit(json!({
            "type": "acoustic_ring",
            "tick": t,
            "x": 15.0,
            "y": 10.6,
            "radius": 16.0,
            "kind": "bell",
            "source_id": "curfew_bell",
            "label": "CURFEW BELL",
        }));
    }

    fn apply_story_effects(&mut self, effects: Vec<StoryEffect>, decider: &str) {
        let t = self.built.world.tick;
        for fx in effects {
            match fx {
                StoryEffect::GivePlayerItem { item_id, by } => {
                    if self.inventory.add(&item_id, 1) {
                        if let Some(it) = item_def(&item_id) {
                            let by_name = self.story.name(&by);
                            self.emit(json!({"type": "toast", "kind": "item", "text": format!("{by_name} gave you {}!", it.name)}));
                            self.emit(json!({"type": "item_gained", "item_id": it.item_id, "name": it.name, "icon": it.icon, "from": by}));
                        }
                    }
                }
                StoryEffect::TakePlayerItem { item_id, to } => {
                    self.inventory.remove(&item_id, 1);
                    self.built.world.give_item(&to, &format!("story:{item_id}"));
                }
                StoryEffect::Silver { amount, .. } => {
                    self.player_silver += amount;
                    self.emit(json!({"type": "toast", "kind": "coin", "text": format!("+{amount} silver")}));
                }
                StoryEffect::UnlockGate { by } => {
                    let name = self.story.name(&by);
                    self.set_shed_gate(true, &by, &name);
                }
                StoryEffect::SetBeat { beat } => {
                    if self.built.world.beat != beat {
                        self.cmd_shift_beat(Some(&beat), "story");
                    }
                }
                StoryEffect::CurfewBell => self.ring_curfew_bell(),
                StoryEffect::Hostile { npc_ids, reason } => {
                    for nid in npc_ids {
                        self.combat.make_hostile(&nid, &reason, &mut self.built.world);
                    }
                }
                StoryEffect::ShutterStalls { npc_ids } => {
                    for nid in npc_ids {
                        if let Some(sid) = self.built.agents.get(&nid).and_then(|a| a.stall_id.clone()) {
                            if let Some(o) = self.built.world.obstacles.get_mut(&sid) {
                                o.shuttered = true;
                            }
                            let name = self.story.name(&nid);
                            self.emit(json!({"type": "stall_state", "npc_id": nid, "stall_id": sid, "shuttered": true, "refused": false, "name": name}));
                        }
                    }
                }
                StoryEffect::NpcMemory { npc_id, text, valence, .. } => {
                    if let Some(ag) = self.built.agents.get_mut(&npc_id) {
                        ag.add_memory(text);
                        if valence < 0.0 {
                            ag.adjust_rel("player", valence * 0.4, 0.1, (-valence) * 0.5);
                        }
                    }
                }
                StoryEffect::NpcIntent { .. } => {}
                StoryEffect::Journal { title, text } => {
                    self.add_journal("story", &title, &text);
                }
                StoryEffect::Branch { branch, title, act, why } => {
                    let sw = self.story_wire();
                    self.emit(json!({
                        "type": "story_branch",
                        "event": "branch",
                        "tick": t,
                        "branch": branch,
                        "title": title,
                        "act": act,
                        "why": why,
                        "reason": why,
                        "decided_by": decider,
                        "ending": sw["ending"],
                        "story": sw,
                    }));
                    self.emit(json!({"type": "toast", "kind": "story", "text": format!("Story: {title}")}));
                }
                StoryEffect::Ending { ending_id, title, act, why } => {
                    let sw = self.story_wire();
                    self.emit(json!({
                        "type": "story_branch",
                        "event": "ending",
                        "tick": t,
                        "branch": ending_id,
                        "title": title,
                        "act": act,
                        "why": why,
                        "reason": why,
                        "decided_by": decider,
                        "ending": sw["ending"],
                        "story": sw,
                    }));
                    self.add_journal("ending", &format!("Ending Unlocked — {title}"), &why);
                }
            }
        }
    }

    fn emit_ambient_speech(
        &mut self,
        nid: &str,
        text: &str,
        tone: &str,
        partner_id: Option<&str>,
        event_id: Option<&str>,
        loud: bool,
    ) {
        let Some(card) = self.built.cards_by_npc.get(nid).cloned() else { return };
        let Some(nb_pos) = self.built.world.bodies.get(nid).map(|b| b.pos()) else { return };
        let p_pos = self.built.world.bodies["player"].pos();
        let d = dist2d(nb_pos, p_pos);
        let r = tone_radius(tone);
        let max_d = if tone == "whisper" { r * 2.0 } else { r };
        if d > max_d {
            return;
        }
        let shown = if d <= r { text } else { "*low whispers*" };
        let t = self.built.world.tick;
        let dur = ((shown.len() as f64) * 1.6 + 50.0).clamp(75.0, 180.0) as i64;
        self.active_speech.insert(
            nid.to_string(),
            ActiveSpeech {
                text: shown.to_string(),
                until_tick: t + dur,
                interrupted: false,
            },
        );
        let thought = self
            .built
            .agents
            .get(nid)
            .map(|a| a.last_thought.clone())
            .unwrap_or_default();
        let rx = (nb_pos[0] * 100.0).round() / 100.0;
        let ry = (nb_pos[1] * 100.0).round() / 100.0;
        self.emit(json!({
            "type": "speech",
            "tick": t,
            "npc_id": nid,
            "name": card.name,
            "role_title": card.role_title,
            "archetype": card.archetype,
            "sprite_key": sprite_archetype_for(nid),
            "style": card.speech_style,
            "text": shown,
            "thought": thought,
            "loud": loud || tone == "shout",
            "game_action": {"cmd": "none", "target": "", "value": 0.0},
            "pos": [rx, ry],
            "ambient": true,
            "tone": tone,
            "partner_id": partner_id,
            "event_id": event_id,
        }));
        if loud || tone == "shout" {
            self.emit(json!({
                "type": "acoustic_ring",
                "tick": t,
                "x": rx,
                "y": ry,
                "radius": 10.0,
                "kind": "shout",
                "source_id": nid,
                "label": card.name,
            }));
        }
    }

    // ------------------------------------------------------------------ Client command dispatch
    pub fn handle_command(&mut self, msg: &Value) {
        let Some(cmd_type) = msg.get("type").and_then(|v| v.as_str()) else { return };
        match cmd_type {
            "move" => {
                let dx = msg.get("dx").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let dy = msg.get("dy").and_then(|v| v.as_f64()).unwrap_or(0.0);
                self.player_input = [dx, dy];
                self.player_sprint = msg.get("sprint").and_then(|v| v.as_bool()).unwrap_or(false);
                if let Some(seq) = msg.get("seq").and_then(|v| v.as_u64()) {
                    self.player_seq = Some(seq);
                }
                self.last_move_tick = self.built.world.tick;
                if let (Some(x), Some(y)) = (
                    msg.get("x").and_then(|v| v.as_f64()),
                    msg.get("y").and_then(|v| v.as_f64()),
                ) {
                    if x.is_finite() && y.is_finite() {
                        let yaw = msg
                            .get("yaw")
                            .and_then(|v| v.as_f64())
                            .filter(|v| v.is_finite())
                            .unwrap_or_else(|| self.built.world.bodies["player"].facing);
                        self.client_player_pos = Some([x, y, yaw]);
                    }
                }
            }
            "attack" => {
                let kind = msg.get("kind").and_then(|v| v.as_str()).unwrap_or("light");
                let yaw = msg.get("yaw").and_then(|v| v.as_f64());
                if kind == "heavy" {
                    self.combat.heavy_attack(&mut self.built.world, yaw);
                } else {
                    self.combat.light_attack(&self.inventory, &mut self.built.world, yaw);
                }
            }
            "dodge" => {
                let dx = msg.get("dx").and_then(|v| v.as_f64()).unwrap_or(0.0);
                let dy = msg.get("dy").and_then(|v| v.as_f64()).unwrap_or(0.0);
                self.combat.dodge(&mut self.built.world, dx, dy);
            }
            "block" => {
                let active = msg.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
                self.combat.block(active);
            }
            "respawn" => {
                if self.combat.downed {
                    self.combat.respawn(&mut self.built.world);
                    let pb = self.built.world.bodies.get_mut("player").unwrap();
                    pb.x = RESPAWN_POS[0];
                    pb.y = RESPAWN_POS[1];
                    let fine = self.player_silver.min(RESPAWN_FINE);
                    self.player_silver -= fine;
                    self.emit(json!({"type": "toast", "kind": "info", "text": format!("You wake outside the Tarred Lantern (-{fine} silver).")}));
                }
            }
            "use_item" | "equip" => {
                let iid = msg.get("item_id").and_then(|v| v.as_str()).unwrap_or("");
                let target = msg.get("target_npc_id").and_then(|v| v.as_str());
                self.cmd_use_item(iid, target);
            }
            "give_item" => {
                let iid = msg.get("item_id").and_then(|v| v.as_str()).unwrap_or("");
                let target = msg.get("target_npc_id").and_then(|v| v.as_str());
                self.cmd_give_item(iid, target, "give");
            }
            "pickup" => {
                let pid = msg.get("pickup_id").and_then(|v| v.as_str());
                self.cmd_pickup(pid);
            }
            "interact_world" => {
                let id = msg.get("interactable_id").and_then(|v| v.as_str());
                self.cmd_interact_world(id);
            }
            "interact" => {
                let hint = msg.get("npc_id").and_then(|v| v.as_str());
                self.cmd_interact(hint);
            }
            "chat" => {
                let text = msg.get("text").and_then(|v| v.as_str()).unwrap_or("").trim();
                let hint = msg.get("target_npc_id").and_then(|v| v.as_str());
                if !text.is_empty() {
                    self.cmd_chat(text, hint);
                }
            }
            "social" => {
                let verb = msg.get("verb").and_then(|v| v.as_str()).unwrap_or("greet");
                let hint = msg.get("target_npc_id").and_then(|v| v.as_str());
                self.cmd_social(verb, hint);
            }
            "surrender" => {
                self.law
                    .surrender(&mut self.player_silver, &self.built.world, &mut self.combat);
            }
            "typing" => {
                let active = msg.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
                let hint = msg.get("target_npc_id").and_then(|v| v.as_str());
                if active {
                    if let Some(nid) = self.nearest_npc(hint, 4.5) {
                        self.living.keep_engaged(&nid, &self.built.world);
                    }
                }
            }
            "action" => {
                let kind = msg.get("kind").and_then(|v| v.as_str()).unwrap_or("");
                let hint = msg.get("target_npc_id").and_then(|v| v.as_str());
                self.cmd_action(kind, hint);
            }
            "shift_beat" => {
                let b = msg.get("beat").and_then(|v| v.as_str());
                self.cmd_shift_beat(b, "manual");
            }
            "buy_item" => {
                let nid = msg.get("npc_id").and_then(|v| v.as_str()).unwrap_or("");
                let iid = msg.get("item_id").and_then(|v| v.as_str()).unwrap_or("");
                self.cmd_buy_item(nid, iid);
            }
            "reset_world" => {
                self.cmd_reset_world();
            }
            _ => {}
        }
    }

    fn cmd_use_item(&mut self, item_id: &str, target_hint: Option<&str>) {
        let Some(iid) = resolve_item_id(item_id) else { return };
        if !self.inventory.has(iid, 1) {
            return;
        }
        let Some(def) = item_def(iid) else { return };
        if def.is_weapon() {
            self.inventory.equip_weapon(iid);
            self.emit(json!({"type": "toast", "kind": "item", "text": format!("Equipped {}", def.name)}));
        } else if def.is_consumable() {
            let (hp, st, flashed) = self.combat.use_consumable(def, &mut self.built.world);
            self.inventory.remove(iid, 1);
            let txt = if def.tactical == "flash" {
                format!("Lantern oil flash! Staggered {} hostiles.", flashed.len())
            } else {
                format!("Used {} (+{} HP, +{} Stamina)", def.name, hp.round() as i32, st.round() as i32)
            };
            self.emit(json!({"type": "toast", "kind": "item", "text": txt}));
        } else if iid == "shed_key" {
            let p_pos = self.built.world.bodies["player"].pos();
            if dist2d(p_pos, [15.9, 13.75]) <= GATE_KEY_INTERACT_M {
                self.set_shed_gate(true, "player", "Kael");
            } else {
                self.cmd_give_item(iid, target_hint, "show");
            }
        } else {
            self.cmd_give_item(iid, target_hint, "show");
        }
    }

    fn cmd_give_item(&mut self, item_id: &str, target_hint: Option<&str>, mode: &str) {
        let Some(iid) = resolve_item_id(item_id) else { return };
        if !self.inventory.has(iid, 1) {
            return;
        }
        let max_d = if mode == "give" { GIVE_ITEM_MAX_DIST_M } else { SHOW_ITEM_MAX_DIST_M };
        let Some(nid) = self.nearest_npc(target_hint, max_d) else {
            self.emit(json!({"type": "toast", "kind": "warn", "text": "Move closer to someone first."}));
            return;
        };
        let t = self.built.world.tick;
        self.story.note_presented(&nid, iid, mode, t);
        self.note_player_engaged(&nid);
        let name = item_def(iid).map(|d| d.name).unwrap_or(iid);
        let prompt = if mode == "give" {
            format!("Here, take this {name}.")
        } else {
            format!("Look at this {name}.")
        };
        self.enqueue_s2(&nid, 0, true, &prompt, None);
    }

    fn cmd_pickup(&mut self, pickup_id: Option<&str>) -> bool {
        let p_pos = self.built.world.bodies["player"].pos();
        let idx = if let Some(pid) = pickup_id {
            self.pickups.iter().position(|p| p.pickup_id == pid && p.dist_to(p_pos[0], p_pos[1]) <= PICKUP_INTERACT_M + 0.5)
        } else {
            self.pickups
                .iter()
                .enumerate()
                .filter(|(_, p)| p.dist_to(p_pos[0], p_pos[1]) <= PICKUP_INTERACT_M)
                .min_by(|a, b| a.1.dist_to(p_pos[0], p_pos[1]).total_cmp(&b.1.dist_to(p_pos[0], p_pos[1])))
                .map(|(i, _)| i)
        };
        let Some(i) = idx else { return false };
        let pk = self.pickups.remove(i);
        let lbl = pk.label();
        if let Some(ref iid) = pk.item_id {
            self.inventory.add(iid, pk.qty);
        }
        if pk.silver > 0 {
            self.player_silver += pk.silver;
        }
        self.emit(json!({"type": "toast", "kind": "item", "text": format!("Picked up {lbl}")}));
        true
    }

    fn cmd_interact_world(&mut self, interactable_id: Option<&str>) -> bool {
        let p_pos = self.built.world.bodies["player"].pos();
        let idx = if let Some(id) = interactable_id {
            self.interactables.iter().position(|it| it.interactable_id == id && it.dist_to(p_pos[0], p_pos[1]) <= INTERACT_WORLD_M + 0.6)
        } else {
            self.interactables
                .iter()
                .enumerate()
                .filter(|(_, it)| (!it.used || it.reusable) && it.dist_to(p_pos[0], p_pos[1]) <= INTERACT_WORLD_M)
                .min_by(|a, b| a.1.dist_to(p_pos[0], p_pos[1]).total_cmp(&b.1.dist_to(p_pos[0], p_pos[1])))
                .map(|(i, _)| i)
        };
        let Some(i) = idx else { return false };
        let req_door = self.interactables[i].requires_open_door.clone();
        if !req_door.is_empty() && !self.built.world.obstacles.get(&req_door).is_some_and(|o| o.is_open) {
            self.emit(json!({"type": "toast", "kind": "warn", "text": "The Bonded Shed Gate is barred shut."}));
            return false;
        }
        let id = self.interactables[i].interactable_id.clone();
        let t = self.built.world.tick;
        match id.as_str() {
            "grain_hoard_chest" if !self.interactables[i].used => {
                self.interactables[i].used = true;
                self.inventory.add("bonded_grain_sack", 1);
                let fx = self.story.on_world_flag("inspected_grain_hoard", t);
                self.apply_story_effects(fx, "Kael");
                self.add_journal(
                    "story",
                    "The Bonded Grain Hoard",
                    "Dozens of stamped barley sacks sit stacked behind Osric's iron gate. You shouldered one sack for the quay.",
                );
                self.emit(json!({"type": "toast", "kind": "item", "text": "Found Bonded Grain Sack!"}));
                true
            }
            "smuggler_cache" if !self.interactables[i].used => {
                self.interactables[i].used = true;
                self.inventory.add("smuggler_manifest", 1);
                let fx = self.story.on_world_flag("found_smuggler_manifest", t);
                self.apply_story_effects(fx, "Kael");
                self.add_journal(
                    "story",
                    "Eastern Pier Manifest",
                    "Inside a tarred crate under the pier lantern you found a salt-stained manifest naming Magda, Bram, Corwen—and Ysolde's brother Teodric Marr.",
                );
                self.emit(json!({"type": "toast", "kind": "item", "text": "Found Eastern Pier Manifest!"}));
                true
            }
            "ration_board" => {
                let clue = RATION_BOARD_CLUES[self.board_clue_idx % RATION_BOARD_CLUES.len()];
                self.board_clue_idx += 1;
                let fx = self.story.on_world_flag("read_ration_board", t);
                self.apply_story_effects(fx, "Kael");
                self.add_journal("clue", "Ration Notice Board", clue);
                self.emit(json!({"type": "toast", "kind": "info", "text": clue}));
                true
            }
            _ => false,
        }
    }

    fn cmd_interact(&mut self, hint: Option<&str>) {
        let p_pos = self.built.world.bodies["player"].pos();
        // Priority: shed gate if holding key -> pickup -> interactable -> talk to NPC
        if self.inventory.has("shed_key", 1)
            && !self.built.world.obstacles.get("shed_gate").is_some_and(|o| o.is_open)
            && dist2d(p_pos, [15.9, 13.75]) <= GATE_KEY_INTERACT_M
        {
            self.set_shed_gate(true, "player", "Kael");
            return;
        }
        if self.cmd_pickup(None) {
            return;
        }
        if self.cmd_interact_world(None) {
            return;
        }
        if let Some(nid) = self.nearest_npc(hint, 4.0) {
            self.cmd_chat("Evening.", Some(&nid));
        }
    }

    fn cmd_chat(&mut self, text: &str, hint: Option<&str>) {
        let Some(nid) = self.nearest_npc(hint, 5.5) else {
            self.emit(json!({"type": "toast", "kind": "warn", "text": "No one is close enough to hear you."}));
            return;
        };
        self.note_player_engaged(&nid);
        let t = self.built.world.tick;
        if let Some(ag) = self.built.agents.get_mut(&nid) {
            ag.record_utterance(UtteranceRecord {
                speaker_id: "player".into(),
                text: text.to_string(),
                tick: t,
                addressed_to_me: true,
                tags: HashMap::new(),
            });
        }
        self.enqueue_s2(&nid, 0, true, text, None);
    }

    fn cmd_social(&mut self, verb: &str, hint: Option<&str>) {
        let Some(nid) = self.nearest_npc(hint, SOCIAL_RANGE_M) else {
            self.emit(json!({"type": "toast", "kind": "warn", "text": "Move closer to speak with someone."}));
            return;
        };
        self.note_player_engaged(&nid);
        let (rung, immediate_line) = self.law.handle_social(
            verb,
            &nid,
            &self.built.world,
            &mut self.built.agents,
            &mut self.combat,
            &mut self.player_silver,
        );
        if self.s2_worker.active_backend == "live" {
            self.enqueue_s2(&nid, 0, true, kael_social_line(verb), Some((verb.to_string(), rung)));
        } else {
            self.emit_ambient_speech(&nid, &immediate_line, if verb == "antagonize" { "heated" } else { "casual" }, Some("player"), None, verb == "antagonize");
        }
    }

    fn cmd_action(&mut self, kind: &str, hint: Option<&str>) {
        match kind {
            "draw_weapon" => {
                self.built.world.bodies.get_mut("player").unwrap().armed = true;
                self.emit(json!({"type": "toast", "kind": "warn", "text": "Weapon drawn."}));
            }
            "sheathe_weapon" => {
                self.built.world.bodies.get_mut("player").unwrap().armed = false;
                self.emit(json!({"type": "toast", "kind": "info", "text": "Weapon sheathed."}));
            }
            "shove" => {
                if let Some(nid) = self.nearest_npc(hint, 2.6) {
                    let t = self.built.world.tick;
                    let pos = self.built.world.bodies[&nid].pos();
                    if let Some(ag) = self.built.agents.get_mut(&nid) {
                        ag.adjust_rel("player", -0.25, 0.25, 0.35);
                        ag.recoiling_until = t + 30;
                        ag.beliefs.attacked = Some(crate::sim::mind::AttackedBelief {
                            attacker_id: "player".into(),
                            tick: t,
                            position: self.built.world.bodies["player"].pos(),
                        });
                    }
                    self.law.report_crime("shove", Some(&nid), pos, &self.built.world, &mut self.built.agents, &self.combat);
                    self.enqueue_s2(&nid, 0, true, "Out of my way!", None);
                }
            }
            "bribe" => {
                self.cmd_chat("Here's five silver—look the other way.", hint);
            }
            "alarm_bell" => {
                self.ring_curfew_bell();
            }
            _ => {}
        }
    }

    fn cmd_shift_beat(&mut self, beat: Option<&str>, source: &str) {
        let next = if let Some(b) = beat {
            b.to_string()
        } else {
            let idx = BEAT_ORDER
                .iter()
                .position(|&x| x == self.built.world.beat)
                .unwrap_or(0);
            BEAT_ORDER[(idx + 1) % BEAT_ORDER.len()].to_string()
        };
        let t = self.built.world.tick;
        self.built.world.beat = next.clone();
        self.living.clock.sync_to_beat(&next, t);
        self.emit(json!({
            "type": "clock",
            "tick": t,
            "beat": next,
            "source": source,
            "hhmm": self.living.clock.hhmm(),
            "minutes": (self.living.clock.minutes * 100.0).round() / 100.0,
            "label": self.living.clock.label(&next),
        }));
        if next == "dusk_curfew" {
            self.ring_curfew_bell();
        }
        self.emit(json!({"type": "toast", "kind": "info", "text": format!("Harbor phase: {}", self.living.clock.label(&next))}));
    }

    fn cmd_buy_item(&mut self, npc_id: &str, item_id: &str) {
        let Some(ware) = wares_for_merchant(npc_id).iter().find(|w| w.id == item_id) else {
            return;
        };
        let mult = self.trade_mults.get(npc_id).copied().unwrap_or(1.0);
        let price = ((ware.base_price as f32) * mult).round().max(1.0) as i64;
        if self.player_silver < price {
            self.emit(json!({"type": "toast", "kind": "warn", "text": format!("Need {price} silver (have {}).", self.player_silver)}));
            return;
        }
        self.player_silver -= price;
        self.inventory.add(ware.id, 1);
        if let Some(ag) = self.built.agents.get_mut(npc_id) {
            ag.adjust_rel("player", 0.08, -0.02, -0.05);
        }
        let name = item_def(ware.id).map(|d| d.name).unwrap_or(ware.id);
        self.emit(json!({"type": "toast", "kind": "coin", "text": format!("Bought {name} for {price} silver.")}));
    }

    fn cmd_reset_world(&mut self) {
        let canon = self.built.canon.clone();
        let seed = self.cfg.seed;
        self.built = build_saltmere_world(canon, seed);
        self.nav_assist = NavAssist::new(self.built.nav.clone());
        self.obs_encoder.reset();
        if let Some(ref mut s1) = self.s1_live {
            s1.reset();
        }
        self.s2_worker.reset_history();
        self.inventory.reset();
        self.player_silver = 14;
        let order: Vec<String> = CAST_ORDER.iter().map(|s| s.to_string()).collect();
        self.combat = CombatSystem::new(&mut self.built.world, &self.built.cards_by_npc, &order);
        self.story.reset();
        self.law.reset();
        self.living.reset(&self.built.world, &self.built.nav);
        self.social.reset(0);
        self.world_events.reset(0);
        self.pickups.clear();
        self.interactables = build_interactables();
        self.map_pins.clear();
        self.active_speech.clear();
        self.streaming_speech.clear();
        self.journal.clear();
        self.journal_seq = 0;
        self.add_journal(
            "story",
            "Arrival at Saltmere Wharf",
            "Three weeks since the barley barges sank. Talk to the locals, uncover Osric's tallies, or pick your side before the curfew bell.",
        );
        for m in self.initial_messages() {
            self.emit(m);
        }
    }

    fn note_player_engaged(&mut self, nid: &str) {
        let t = self.built.world.tick;
        self.living.note_player_engaged(nid, &self.built.world, ENGAGED_HOLD_TICKS);
        self.social.on_player_engaged(nid, &mut self.living);
        self.world_events.on_player_engaged(nid, t, &mut self.living);
    }

    // ------------------------------------------------------------------ Wire builders
    fn faction_standings(&self) -> Value {
        let mut scores: HashMap<&str, f32> = HashMap::new();
        let mut counts: HashMap<&str, i32> = HashMap::new();
        for &k in &["watch", "guild", "dockers", "smugglers"] {
            scores.insert(k, 0.0);
            counts.insert(k, 0);
        }
        for (nid, prof) in &self.story.profiles {
            if let Some(s) = scores.get_mut(prof.allegiance) {
                let rel = self.built.agents.get(nid).map(|a| a.rel_player()).unwrap_or_default();
                *s += rel.trust - rel.grudge * 1.2;
                *counts.get_mut(prof.allegiance).unwrap() += 1;
            }
        }
        let mut vals: HashMap<&str, i32> = HashMap::new();
        for &k in &["watch", "guild", "dockers", "smugglers"] {
            let c = counts[k].max(1) as f32;
            vals.insert(k, ((scores[k] / c) * 6.0).round() as i32);
        }
        let f = &self.story.flags;
        let b = self.story.branch.as_deref().unwrap_or("");
        if f.contains("watch_audit") || b == "watch_reckoning" {
            *vals.get_mut("watch").unwrap() += 4;
            *vals.get_mut("guild").unwrap() -= 3;
        }
        if f.contains("dockers_march") || b == "dockers_reckoning" {
            *vals.get_mut("dockers").unwrap() += 4;
            *vals.get_mut("guild").unwrap() -= 3;
        }
        if f.contains("guild_deal") || b == "guild_enforcer" {
            *vals.get_mut("guild").unwrap() += 4;
            *vals.get_mut("dockers").unwrap() -= 4;
        }
        if f.contains("smuggler_pact") || f.contains("corwen_bought") || b == "smugglers_cove" {
            *vals.get_mut("smugglers").unwrap() += 3;
        }
        if f.contains("martial_curfew") {
            *vals.get_mut("watch").unwrap() -= 6;
        }
        *vals.get_mut("watch").unwrap() -= (self.story.guards_downed.len() as i32) * 2;
        json!({
            "watch": vals["watch"].clamp(-10, 10),
            "guild": vals["guild"].clamp(-10, 10),
            "dockers": vals["dockers"].clamp(-10, 10),
            "smugglers": vals["smugglers"].clamp(-10, 10),
        })
    }

    fn story_wire(&self) -> Value {
        let p_items: HashSet<String> = self.inventory.counts.keys().cloned().collect();
        self.story.to_wire(&p_items, self.faction_standings())
    }

    pub fn build_state_frame(&self) -> Value {
        let w = &self.built.world;
        let t = w.tick;
        let pb = &w.bodies["player"];
        let npcs: Vec<Value> = CAST_ORDER
            .iter()
            .filter_map(|&nid| {
                let card = self.built.cards_by_npc.get(nid)?;
                let ag = self.built.agents.get(nid)?;
                let b = w.bodies.get(nid)?;
                let cst = &self.combat.npcs[nid];
                let meta = self.living.meta.get(nid).cloned().unwrap_or_default();
                let rel = ag.rel_player();
                let stance = default_stance_for(ag);
                let sp = self.active_speech.get(nid);
                let shuttered = ag
                    .stall_id
                    .as_deref()
                    .and_then(|sid| w.obstacles.get(sid))
                    .is_some_and(|o| o.shuttered);
                let lkp = ag.beliefs.lkps.get("player").map(|l| [l.last_known_pos[0], l.last_known_pos[1]]);
                let prof = self.story.profiles.get(nid);
                Some(json!({
                    "id": nid,
                    "card_id": card.card_id,
                    "name": card.name,
                    "role_title": card.role_title,
                    "archetype": card.archetype,
                    "sprite_key": sprite_archetype_for(nid),
                    "style": card.speech_style,
                    "disposition": card.disposition,
                    "pos": [(b.x * 1000.0).round() / 1000.0, (b.y * 1000.0).round() / 1000.0],
                    "vel": [(b.vx * 1000.0).round() / 1000.0, (b.vy * 1000.0).round() / 1000.0],
                    "body_yaw": (b.facing * 1000.0).round() / 1000.0,
                    "head_yaw": (b.facing * 1000.0).round() / 1000.0,
                    "lod_tier": ag.lod_tier as i32,
                    "activity": ag.activity.activity_id,
                    "intent": ag.current_intent.as_ref().map(|i| i.intent.as_str()).unwrap_or("hold_position"),
                    "stance": {"fear": stance.fear, "trust": stance.trust, "urgency": stance.urgency, "aggression": stance.aggression},
                    "stress": ag.internal.stress,
                    "patience": ag.internal.patience,
                    "speaking": sp.is_some(),
                    "speech_text": sp.map(|s| s.text.as_str()).unwrap_or(""),
                    "thinking": self.s2_worker.is_thinking(nid),
                    "interrupted": sp.is_some_and(|s| s.interrupted) || t < ag.interrupted_until,
                    "recoiling": t < ag.recoiling_until,
                    "weapon_drawn": b.armed,
                    "shuttered": shuttered,
                    "lkp": lkp,
                    "personal_space_r": ag.personal_space_r,
                    "fov_deg": ag.fov_deg,
                    "view_dist": ag.view_dist,
                    "rel": {"trust": rel.trust, "fear": rel.fear, "grudge": rel.grudge},
                    "memory_summary": ag.memory_notes.iter().cloned().collect::<Vec<_>>(),
                    "last_thought": ag.last_thought,
                    "last_game_action": {"cmd": ag.last_game_action.cmd, "target": ag.last_game_action.target, "value": ag.last_game_action.value},
                    "dialogue_turns": self.s2_worker.exchange_counts.get(nid).copied().unwrap_or(0),
                    "hp": (cst.hp * 10.0).round() / 10.0,
                    "max_hp": cst.max_hp,
                    "combat_state": cst.state,
                    "hostile": self.combat.hostile_npcs.contains(nid),
                    "downed": cst.downed,
                    "surrendered": cst.surrendered,
                    "attack_telegraph": cst.telegraph(),
                    "portrait_key": portrait_key(nid),
                    "goal": self.story.goal_for(nid),
                    "secret": prof.map(|p| p.secret.as_str()).unwrap_or(""),
                    "allegiance": prof.map(|p| p.allegiance).unwrap_or("neutral"),
                    "discretion_stance": prof.map(|p| p.discretion_stance).unwrap_or(""),
                    "task_label": meta.task_label,
                    "activity_state": meta.activity_state,
                    "mood": meta.mood,
                    "partner_id": meta.partner_id,
                    "witness_state": self.law.witness_state_for(nid),
                    "alert_level": self.law.alert_level(nid, ag, &self.combat),
                }))
            })
            .collect();

        let doors: Vec<Value> = w
            .obstacles
            .values()
            .filter(|o| o.kind == "door")
            .map(|o| json!({"id": o.obstacle_id, "locked": o.locked, "is_open": o.is_open}))
            .collect();
        let stalls: Vec<Value> = STALL_SPECS
            .iter()
            .map(|s| {
                let sh = w.obstacles.get(s.id).is_some_and(|o| o.shuttered);
                json!({"id": s.id, "owner_id": s.owner_id, "shuttered": sh})
            })
            .collect();
        let pins: Vec<Value> = self
            .map_pins
            .iter()
            .map(|p| json!({"id": p.id, "x": p.x, "y": p.y, "label": p.label, "by": p.by, "tick": p.tick}))
            .collect();

        let clock_lbl = self.living.clock.label(&w.beat);
        json!({
            "type": "state",
            "tick": t,
            "beat": w.beat,
            "time_of_day": clock_lbl,
            "clock": self.living.clock.hhmm(),
            "clock_label": clock_lbl,
            "server_ts_ms": self.start_instant.elapsed().as_secs_f64() * 1000.0,
            "player": {
                "x": (pb.x * 1000.0).round() / 1000.0,
                "y": (pb.y * 1000.0).round() / 1000.0,
                "vx": (pb.vx * 1000.0).round() / 1000.0,
                "vy": (pb.vy * 1000.0).round() / 1000.0,
                "yaw": (pb.facing * 1000.0).round() / 1000.0,
                "silver": self.player_silver,
                "armed": pb.armed,
                "inventory": self.inventory.to_legacy_names(),
                "focused_npc_id": self.focused_npc_id,
                "seq": self.player_seq,
                "hp": (self.combat.hp * 10.0).round() / 10.0,
                "max_hp": self.combat.max_hp,
                "stamina": (self.combat.stamina * 10.0).round() / 10.0,
                "max_stamina": self.combat.max_stamina,
                "combat_state": self.combat.combat_state_label(),
                "combo_step": self.combat.combo_step,
                "dodging": self.combat.dodge_ticks_left > 0,
                "blocking": self.combat.blocking,
                "invulnerable": self.combat.iframe_ticks_left > 0,
                "downed": self.combat.downed,
                "equipped_weapon": self.inventory.equipped.as_deref().unwrap_or(""),
                "items": self.inventory.to_wire_items(),
                "quickbar": self.inventory.quickbar(),
                "buffs": self.combat.buffs_wire(),
            },
            "doors": doors,
            "stalls": stalls,
            "map_pins": pins,
            "npcs": npcs,
            "pickups": self.pickups.iter().map(|p| p.to_wire()).collect::<Vec<_>>(),
            "interactables": self.interactables.iter().map(|i| i.to_wire()).collect::<Vec<_>>(),
            "story": self.story_wire(),
            "heat": self.law.wire(t),
            "active_events": self.world_events.wire(t),
            "lit_lanterns": self.living.lit_lanterns,
        })
    }

    pub fn build_telemetry_event(&self) -> Value {
        json!({
            "type": "telemetry",
            "tick": self.built.world.tick,
            "backend": self.s2_worker.active_backend,
            "s2_status": self.s2_worker.load_status,
            "s1_backend": self.s1_label,
            "s1_ms": (self.s1_ms_ema * 100.0).round() / 100.0,
            "s2_ms": (self.s2_worker.s2_ms_ema * 10.0).round() / 10.0,
            "s2_calls": self.s2_worker.s2_calls,
            "vram_mb": 0.0,
            "tier_counts": {
                "t0": self.tier_counts.0,
                "t1": self.tier_counts.1,
                "t2": self.tier_counts.2,
            },
            "sim_hz": (self.sim_hz_ema * 10.0).round() / 10.0,
        })
    }
}

// ---------------------------------------------------------------------------
// Background native engine runner (in-process replacement for bridge.py!)
// ---------------------------------------------------------------------------
pub struct NativeEngineHandle {
    pub cmd_tx: Sender<String>,
    pub msg_rx: Receiver<Value>,
    pub stop: Arc<AtomicBool>,
    pub thread: Option<JoinHandle<()>>,
}

impl NativeEngineHandle {
    pub fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.thread.take() {
            let _ = h.join();
        }
    }
}

impl Drop for NativeEngineHandle {
    fn drop(&mut self) {
        self.shutdown();
    }
}

/// Spawn the native Rust 30 Hz game engine on a dedicated thread.
/// Speaks the exact same JSON protocol as `bridge.py`, with zero Python and zero child processes.
pub fn spawn_native_engine(cfg: NativeEngineConfig) -> NativeEngineHandle {
    let (cmd_tx, cmd_rx) = unbounded::<String>();
    let (msg_tx, msg_rx) = unbounded::<Value>();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();

    let thread = thread::Builder::new()
        .name("saltmere-native-engine".into())
        .spawn(move || {
            let mut eng = match SaltmereGameEngine::new(cfg) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("[saltmere-engine] FATAL init error: {err}");
                    let _ = msg_tx.send(json!({"type": "toast", "kind": "warn", "text": err}));
                    return;
                }
            };
            eprintln!(
                "[saltmere-engine] native Rust engine up: S1={} | S2={} | NPCs={}",
                eng.s1_label,
                eng.s2_worker.load_status,
                CAST_ORDER.len()
            );

            for m in eng.initial_messages() {
                if msg_tx.send(m).is_err() {
                    return;
                }
            }

            let step_dur = Duration::from_secs_f64(1.0 / SIM_HZ);
            let mut next_tick = Instant::now();
            let mut last_tick_at = Instant::now();

            while !stop_bg.load(Ordering::Relaxed) {
                while let Ok(line) = cmd_rx.try_recv() {
                    if let Ok(val) = serde_json::from_str::<Value>(&line) {
                        eng.handle_command(&val);
                    }
                }

                let now = Instant::now();
                let dt = now.duration_since(last_tick_at).as_secs_f64().max(1e-4);
                last_tick_at = now;
                eng.sim_hz_ema = 0.9 * eng.sim_hz_ema + 0.1 * (1.0 / dt).min(60.0);

                eng.step_once();

                for ev in eng.outbox.drain(..) {
                    if msg_tx.send(ev).is_err() {
                        eng.s2_worker.stop();
                        return;
                    }
                }
                if msg_tx.send(eng.build_state_frame()).is_err() {
                    eng.s2_worker.stop();
                    return;
                }
                if eng.built.world.tick % 15 == 0 {
                    if msg_tx.send(eng.build_telemetry_event()).is_err() {
                        eng.s2_worker.stop();
                        return;
                    }
                }

                next_tick += step_dur;
                let after = Instant::now();
                if next_tick > after {
                    thread::sleep(next_tick - after);
                } else {
                    next_tick = after;
                }
            }
            eng.s2_worker.stop();
            eprintln!("[saltmere-engine] native Rust engine stopped cleanly");
        })
        .expect("spawn native engine thread");

    NativeEngineHandle {
        cmd_tx,
        msg_rx,
        stop,
        thread: Some(thread),
    }
}

pub fn discover_repo_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start.to_path_buf());
    while let Some(dir) = cur {
        if dir.join("game/assets/runtime/saltmere_canon.json").is_file() {
            return Some(dir);
        }
        cur = dir.parent().map(Path::to_path_buf);
    }
    None
}

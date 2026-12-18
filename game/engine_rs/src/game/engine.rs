//! Authoritative 30 Hz native Rust [`GameEngine`] for the data-driven RPG world.
//!
//! Runs in-process on a background thread (zero Python, zero child processes, zero sockets) and
//! speaks the wire protocol consumed by `game/bevy_client/src/protocol.rs`.
//!
//! Every zone in `game/content/` is built at boot. The zone the player stands in is the active
//! [`BuiltWorld`] (`self.built`); every other zone is parked and stepped on the Tier-3 offline
//! clock (0.1 Hz schedule hydration). Walking through a gate (`O`) swaps zones along the gate
//! graph declared in `world.json` `links`.

use crate::content::{Content, SharedContent};
use crate::game::combat::{CombatHook, CombatSystem};
use crate::game::items::{COIN_AUTO_PICKUP_M, GroundPickup, INTERACT_WORLD_M, Loadout, PICKUP_INTERACT_M, PlayerInventory, WorldInteractable, build_interactables, install_catalog, item_def, resolve_item_id};
use crate::game::law_and_social::{LawRoster, LawSystem, SOCIAL_RANGE_M};
use crate::game::living_world::{ENGAGED_HOLD_TICKS, LivingWorldDirector, ScheduleView};
use crate::game::navigation::{NavAssist, player_slide_velocity};
use crate::game::s2_worker::{AsyncS2Worker, S2Completed, S2Job};
use crate::game::story::{StoryDirector, StoryEvent};
use crate::game::world_builder::{BuiltWorld, build_zone_world, ware_to_wire, wares_for_npc};
use crate::game::world_events::{NpcSocialDirector, tone_radius};
use crate::ml::s1_gru::BridgedS1Runtime;
use crate::rpg::clock::TimeBlock;
use crate::rpg::schedule::TIER3_UPDATE_PERIOD_TICKS;
use crate::rpg::zones::{ZoneGeom, ZoneType};
use crate::sim::human_prior::step_human_prior;
use crate::sim::mind::{assign_lod_tiers, default_stance_for};
use crate::sim::obs_encoder::EgocentricObsEncoder;
use crate::sim::types::{DT, LodTier, MotorAction, UtteranceRecord, dist2d, wrap_angle};
use crossbeam_channel::{Receiver, Sender, unbounded};
use serde_json::{Value, json};
use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

mod rpg_hooks;
pub use rpg_hooks::ActionOutcome;
use crate::contract::S1Version;
use crate::game::s2_worker::S2Options;
use crate::rpg::RpgState;
use crate::rpg::dialogue::WakeReason;
use crate::sim::obs_encoder_v3::ObsGathererV3;

const SIM_HZ: f64 = 30.0;
const PLAYER_WALK_SPEED: f64 = 2.85;
const PLAYER_SPRINT_SPEED: f64 = 4.2;
const CLIENT_SYNC_MAX_STEP_M: f64 = 0.85;
const CLIENT_SYNC_DODGE_MAX_STEP_M: f64 = 1.35;
const GIVE_ITEM_MAX_DIST_M: f64 = 3.0;
const SHOW_ITEM_MAX_DIST_M: f64 = 3.5;
/// Ticks a downed player lies still before defeat recovery kicks in automatically.
pub const DEFEAT_RECOVERY_TICKS: i64 = 75;

#[derive(Debug, Clone)]
pub struct NativeEngineConfig {
    pub backend: String, // "live" | "openai" | "fast-mock" | "scripted"
    pub repo_root: PathBuf,
    /// World content directory (default `<repo_root>/game/content`).
    pub content_dir: Option<PathBuf>,
    pub seed: u64,
    pub model_path: Option<PathBuf>,
    pub persona_bank_path: Option<PathBuf>,
    pub style_alpha: f32,
    /// System-1 contract version to run (`V2` frozen default; `V3` hot-swap when exported).
    pub s1_version: S1Version,
    /// Explicit S1 checkpoint (`.onnx` or `.bin`); defaults to the version's candidate list.
    pub s1_model_path: Option<PathBuf>,
    /// System-2 backend options (`n_ctx`, OpenAI-compatible endpoint, talk retry).
    pub s2: S2Options,
}

impl Default for NativeEngineConfig {
    fn default() -> Self {
        Self {
            backend: "live".into(),
            repo_root: PathBuf::from("."),
            content_dir: None,
            seed: 42,
            model_path: None,
            persona_bank_path: None,
            style_alpha: 0.5,
            s1_version: S1Version::V2,
            s1_model_path: None,
            s2: S2Options::default(),
        }
    }
}

impl NativeEngineConfig {
    pub fn resolved_content_dir(&self) -> PathBuf {
        match self.content_dir {
            Some(ref d) if d.is_absolute() => d.clone(),
            Some(ref d) => self.repo_root.join(d),
            None => Content::default_dir(&self.repo_root),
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

pub struct GameEngine {
    pub cfg: NativeEngineConfig,
    pub content: SharedContent,
    /// The zone the player is in.
    pub built: BuiltWorld,
    /// Every other zone, stepped on the Tier-3 offline clock.
    pub parked: HashMap<String, BuiltWorld>,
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

    pub pickups: Vec<GroundPickup>,
    pub interactables: Vec<WorldInteractable>,
    pub journal: Vec<Value>,
    journal_seq: i64,
    pickup_seq: i64,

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
    downed_since: Option<i64>,
    last_parked_step: i64,

    // Outbound message queue (drained by host loop or tests)
    pub outbox: Vec<Value>,
    pub tier_counts: (i32, i32, i32),
    pub sim_hz_ema: f64,
    start_instant: Instant,
    /// Living-World RPG state (WP2.7).
    pub rpg: RpgState,
    /// S1 v3 gatherer (pure-encoder inputs).
    pub obs_v3: ObsGathererV3,
}

impl GameEngine {
    pub fn new(cfg: NativeEngineConfig) -> Result<Self, String> {
        let content = Arc::new(Content::load(&cfg.resolved_content_dir())?);
        install_catalog(&content);
        crate::content::set_player_name(&content.world.player.name);
        let ck = &content.world.clock;
        crate::rpg::clock::configure(ck.dawn_minute, ck.night_start_minute, ck.wake_minute);

        let start_minutes = ck.start_minute;
        let mut zones: HashMap<String, BuiltWorld> = HashMap::new();
        for z in &content.zones {
            zones.insert(z.id.clone(), build_zone_world(&content, &z.id, cfg.seed, start_minutes)?);
        }
        let start = content.world.start_zone.clone();
        let mut built = zones.remove(&start).ok_or_else(|| format!("start zone {start:?} missing"))?;
        let parked = zones;

        let (s1_live, s1_label) = rpg_hooks::load_s1_runtime(&cfg);
        let s1_version = s1_live.as_ref().map(|r| r.version()).unwrap_or(cfg.s1_version);
        let mut rpg = RpgState::new(&content, cfg.seed, s1_version);
        rpg_hooks::build_all_schedules(&content, &built, &parked, &mut rpg);

        let s2_worker = AsyncS2Worker::start(
            &cfg.backend,
            &cfg.repo_root,
            cfg.model_path.as_deref(),
            cfg.persona_bank_path.as_deref(),
            cfg.style_alpha,
            content.clone(),
            cfg.seed,
            cfg.s2.clone(),
        );

        let combat = CombatSystem::new(&mut built.world, &built.cards_by_npc, &built.cast);
        let story = StoryDirector::new(&content);
        let living = LivingWorldDirector::new(&content);
        let nav_assist = NavAssist::new(built.nav.clone());
        let inventory = PlayerInventory::with_loadout(Loadout::from_player(&content.world.player));
        let player_silver = content.world.player.silver;
        let t0 = built.world.tick;

        let mut eng = Self {
            cfg,
            content: content.clone(),
            interactables: build_interactables(&built.zone),
            built,
            parked,
            nav_assist,
            obs_encoder: EgocentricObsEncoder::default(),
            s1_live,
            s1_label,
            s1_ms_ema: 0.0,
            s2_worker,
            inventory,
            player_silver,
            combat,
            story,
            law: LawSystem::default(),
            living,
            social: NpcSocialDirector::default(),
            pickups: Vec::new(),
            journal: Vec::new(),
            journal_seq: 0,
            pickup_seq: 0,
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
            downed_since: None,
            last_parked_step: t0,
            outbox: Vec::new(),
            tier_counts: (3, 8, 5),
            sim_hz_ema: 30.0,
            start_instant: Instant::now(),
            rpg,
            obs_v3: ObsGathererV3::default(),
        };
        eng.living.clock.reset(t0);
        eng.seat_active_zone();
        let p = &eng.content.world.player;
        let spawn = p.spawn.unwrap_or(eng.built.zone.spawn);
        let facing = p.facing_deg.to_radians();
        eng.place_player(spawn, facing);
        eng.step_parked_zones(true);
        let (title, text) = eng.story.chapter().map(|c| (format!("Chapter {} - {}", c.number, c.title), c.summary.clone())).unwrap_or_default();
        eng.add_journal("story", &title, &text);
        eng.outbox.clear(); // initial journal goes in world_meta
        Ok(eng)
    }

    /// Re-seat every per-zone system for the active zone (boot, zone switch, reset).
    fn seat_active_zone(&mut self) {
        let content = self.content.clone();
        let t = self.built.world.tick;
        self.built.world.beat = self.living.clock.beat();
        self.nav_assist = NavAssist::new(self.built.nav.clone());
        self.obs_v3.reset();
        self.obs_encoder.reset();
        self.combat.set_npcs(&mut self.built.world, &self.built.cards_by_npc, &self.built.cast);
        let lanterns = self.built.zone.lanterns.iter().map(|l| l.id.clone()).collect();
        self.living.enter_zone(lanterns, &self.built.cast);
        self.social = NpcSocialDirector::for_zone(&content, &self.built.cast, t);
        let geom = ZoneGeom::build(&content, &self.built.zone, &self.built.world.activity_spots);
        let alarm = geom.nearest_guard_post(geom.spawn).unwrap_or(geom.spawn);
        let watch = content.world.lore.get(&self.built.zone_id).and_then(|l| l.archetypes.get("guard")).map(|a| a.faction_name.clone()).unwrap_or_else(|| "watch".into());
        let roster = LawRoster::from_cards(self.built.cards_by_npc.values(), alarm, content.lines.witness_shouts.clone(), content.lines.player_social.clone(), &content.world.player.name, &watch);
        self.law.enter_zone(roster);
        self.interactables = build_interactables(&self.built.zone);
        self.pickups.clear();
        self.active_speech.clear();
        self.streaming_speech.clear();
        self.focused_npc_id = None;
        self.rpg.zone_id = self.built.zone_id.clone();
        self.rpg.player_zone = ZoneType::from_kind(self.built.zone.zone_type);
        self.rpg.geom = geom;
        self.rpg.tier3.clear_states();
        self.rpg.conversation.end();
        if let Some(ref mut s1) = self.s1_live {
            s1.reset();
        }
    }

    fn place_player(&mut self, pos: [f64; 2], facing: f64) {
        let p = self.built.nav.nearest_walkable(pos);
        if let Some(pb) = self.built.world.bodies.get_mut("player") {
            pb.active = true;
            pb.x = p[0];
            pb.y = p[1];
            pb.vx = 0.0;
            pb.vy = 0.0;
            pb.facing = wrap_angle(facing);
            pb.cmd_facing = pb.facing;
        }
        self.client_player_pos = None;
        self.rpg.last_player_pos = p;
        if self.rpg.player_zone == ZoneType::Wilderness {
            self.rpg.wilds.enter(p);
        }
    }

    /// Swap the active zone (gate travel / defeat recovery). Parks the old zone on Tier-3.
    pub fn switch_zone(&mut self, to_zone: &str, arrive: Option<[f64; 2]>, facing: f64) -> bool {
        if to_zone == self.built.zone_id {
            return false;
        }
        let Some(mut next) = self.parked.remove(to_zone) else { return false };
        let t = self.built.world.tick;
        if self.rpg.player_zone == ZoneType::Wilderness {
            self.rpg.wilds.exit();
        }
        // Replies still in flight for the old zone's residents are dropped on arrival.
        self.rpg.s2_inflight.clear();
        next.world.tick = t;
        if let Some(pb) = self.built.world.bodies.get_mut("player") {
            pb.active = false;
        }
        let old = std::mem::replace(&mut self.built, next);
        self.parked.insert(old.zone_id.clone(), old);
        self.hydrate_active_from_schedule();
        self.seat_active_zone();
        let spawn = arrive.unwrap_or(self.built.zone.spawn);
        self.place_player(spawn, facing);
        self.step_parked_zones(true);

        let z = &self.built.zone;
        let (zone_type, name, banner) = (self.rpg.player_zone.as_str(), z.name.clone(), z.banner.clone());
        let p = self.built.world.bodies["player"].pos();
        self.rpg.black_market_open = None;
        self.rpg.shop_open = None;
        self.emit(json!({"type": "world_meta", "reason": "zone_change", "layout": self.built.layout_meta, "journal": self.journal, "assets": self.content.assets}));
        self.emit(json!({"type": "zone_change", "zone": zone_type, "zone_id": self.built.zone_id, "name": name, "banner": banner, "x": p[0], "y": p[1]}));
        if let Some(ch) = self.story.on_event(StoryEvent::EnterZone(self.built.zone_id.clone())) {
            self.announce_chapter(&ch);
        }
        true
    }

    fn announce_chapter(&mut self, ch: &crate::content::ChapterDef) {
        let title = format!("Chapter {} - {}", ch.number, ch.title);
        self.add_journal("story", &title, &ch.summary);
        let sw = self.story.to_wire();
        self.emit(json!({"type": "story_branch", "event": "branch", "tick": self.built.world.tick, "branch": ch.id, "title": title, "act": ch.number, "why": ch.summary, "reason": ch.summary, "decided_by": "", "ending": Value::Null, "story": sw}));
        self.emit(json!({"type": "toast", "kind": "story", "text": title}));
    }

    /// Place every resident of the (newly) active zone at its current scheduled stop.
    fn hydrate_active_from_schedule(&mut self) {
        let minutes = self.living.clock.minutes;
        let block = TimeBlock::from_minutes(minutes);
        let cast = self.built.cast.clone();
        for nid in cast {
            let Some(stop) = self.rpg.schedules.get(&nid).map(|s| s.stop_for(block).clone()) else { continue };
            let p = self.built.nav.nearest_walkable(stop.target_at(minutes, &nid));
            if let Some(b) = self.built.world.bodies.get_mut(&nid) {
                b.x = p[0];
                b.y = p[1];
                b.vx = 0.0;
                b.vy = 0.0;
                b.cmd_vx = 0.0;
                b.cmd_vy = 0.0;
                b.active = !stop.offsite && !self.combat.is_npc_down(&nid);
            }
            if let Some(ag) = self.built.agents.get_mut(&nid) {
                ag.routine_dwell_ticks = 0;
                ag.speaking = false;
                ag.speech_text.clear();
            }
        }
    }

    /// Tier-3 offline stepping (0.1 Hz) for every parked zone's residents.
    fn step_parked_zones(&mut self, force: bool) {
        let t = self.built.world.tick;
        if !force && t - self.last_parked_step < TIER3_UPDATE_PERIOD_TICKS {
            return;
        }
        self.last_parked_step = t;
        let minutes = self.living.clock.minutes;
        let block = TimeBlock::from_minutes(minutes);
        let mut n_offline = 0usize;
        for bw in self.parked.values_mut() {
            bw.world.tick = t;
            bw.world.beat = self.built.world.beat.clone();
            for nid in &bw.cast {
                let Some(stop) = self.rpg.schedules.get(nid).map(|s| s.stop_for(block)) else { continue };
                let p = bw.nav.nearest_walkable(stop.target_at(minutes, nid));
                if let Some(b) = bw.world.bodies.get_mut(nid) {
                    b.x = p[0];
                    b.y = p[1];
                    b.vx = 0.0;
                    b.vy = 0.0;
                    b.active = !stop.offsite;
                }
                if let Some(ag) = bw.agents.get_mut(nid) {
                    ag.lod_tier = LodTier::Tier3;
                    ag.activity_kind = Some(stop.kind);
                }
                n_offline += 1;
                self.rpg.tier3.updates += 1;
            }
        }
        self.rpg.tier3.parked_offline = n_offline;
    }

    pub fn initial_messages(&self) -> Vec<Value> {
        let p = self.built.world.bodies["player"].pos();
        vec![
            json!({"type": "world_meta", "reason": "init", "layout": self.built.layout_meta, "journal": self.journal, "assets": self.content.assets}),
            json!({"type": "zone_change", "zone": self.rpg.player_zone.as_str(), "zone_id": self.built.zone_id, "name": self.built.zone.name, "banner": self.built.zone.banner, "x": p[0], "y": p[1]}),
            self.build_state_frame(),
            self.build_telemetry_event(),
        ]
    }

    fn emit(&mut self, msg: Value) {
        self.outbox.push(msg);
    }

    fn add_journal(&mut self, kind: &str, title: &str, text: &str) {
        self.journal_seq += 1;
        let entry = json!({"id": format!("j{}", self.journal_seq), "tick": self.built.world.tick, "kind": kind, "title": title, "text": text});
        self.journal.push(entry.clone());
        if self.journal.len() > 40 {
            self.journal.drain(..self.journal.len() - 40);
        }
        self.emit(json!({"type": "journal_entry", "entry": entry}));
    }

    /// Current game clock in minutes.
    pub fn minutes(&self) -> f64 {
        self.living.clock.minutes
    }

    // ------------------------------------------------------------------ 30 Hz sim step
    pub fn step_once(&mut self) {
        let t = self.built.world.tick;

        // 1. Drain live streaming tokens from S2
        for tok in self.s2_worker.drain_tokens() {
            if !self.built.agents.contains_key(&tok.npc_id) {
                continue;
            }
            let entry = self.streaming_speech.entry(tok.npc_id.clone()).or_default();
            entry.push_str(&tok.delta);
            let full = entry.clone();
            let (name, style) = self.built.cards_by_npc.get(&tok.npc_id).map(|c| (c.name.clone(), c.speech_style.clone())).unwrap_or_else(|| (tok.npc_id.clone(), String::new()));
            self.emit(json!({"type": "speech_token", "npc_id": tok.npc_id, "name": name, "style": style, "delta": tok.delta, "text": full}));
        }

        // 2. Apply completed S2 decisions
        for done in self.s2_worker.drain_completed() {
            self.apply_s2_completed_rpg(done);
        }

        // 3. Player kinematics (client-synced or server-integrated) in the active zone's frame.
        let server_moves_player = self.client_player_pos.is_none();
        self.step_player_motion(server_moves_player);
        self.rpg_step_wilds();

        // 4. Auto-pickup nearby coin pouches
        self.auto_pickup_coins();

        // 5. World clock -> beat (time of day)
        if let Some(next) = self.living.clock.advance(t, &self.built.world.beat) {
            self.set_beat(&next, "clock");
        }
        self.rpg_on_clock();

        // 6. Law, ambient social life, living world (no-ops for an empty wilderness cast)
        self.law.update(&self.built.world, &mut self.built.agents, &self.combat);
        for (gid, reason) in std::mem::take(&mut self.law.pending_hostiles) {
            self.combat.make_hostile(&gid, &reason, &mut self.built.world);
        }
        for ev in std::mem::take(&mut self.law.events) {
            self.emit(ev);
        }
        for b in std::mem::take(&mut self.law.barks) {
            self.emit_ambient_speech(&b.npc_id, &b.text, &b.tone, Some("player"), None, b.loud);
        }
        let minutes = self.minutes();
        let cast = self.built.cast.clone();
        self.social.update(&self.built.world, &self.built.nav, &cast, &self.built.cards_by_npc, &self.combat, &self.law, &mut self.living, minutes);
        for line in std::mem::take(&mut self.social.emitted_lines) {
            self.emit_ambient_speech(&line.npc_id, &line.text, &line.tone, line.partner_id.as_deref(), line.event_id.as_deref(), line.loud);
        }
        let views = self.schedule_views();
        self.living.update(&self.built.world, &cast, &self.combat, &self.law, &views);
        for ev in std::mem::take(&mut self.living.events) {
            self.emit(ev);
        }

        // 7. Update focus & AI-LOD tiers
        self.update_focused_npc();
        self.tier_counts = assign_lod_tiers(&mut self.built.agents, &cast, &self.built.world, self.focused_npc_id.as_deref(), 3, 8);

        // 8. Perception + Routine targets
        let mut spot_lookup: HashMap<String, Vec<crate::sim::types::ActivitySpot>> = HashMap::new();
        for sp in &self.built.world.activity_spots {
            spot_lookup.entry(sp.activity_type.clone()).or_default().push(sp.clone());
        }
        let spot_refs: HashMap<String, Vec<&crate::sim::types::ActivitySpot>> = spot_lookup.iter().map(|(k, v)| (k.clone(), v.iter().collect())).collect();
        let p_pos = self.built.world.bodies["player"].pos();
        self.rpg_pre_perception();

        self.nav_assist.engaged_npcs.clear();
        for nid in &cast {
            if self.rpg_is_offline(nid) {
                continue;
            }
            let engaged = self.living.is_engaged(nid, t) || self.rpg.conversation.is_locked_with(nid);
            if engaged {
                self.nav_assist.engaged_npcs.insert(nid.to_string(), p_pos);
            }
            let forced_target = self.living.target_for_npc(nid, t, &self.combat).or_else(|| self.rpg_forced_target(nid));
            let hostile = self.combat.hostile_npcs.contains(nid);
            if let Some(ag) = self.built.agents.get_mut(nid) {
                ag.step_perception_and_routine(&self.built.world, &spot_refs, forced_target, engaged, hostile);
            }
        }

        // 9. System 1 motor step (live pure-Rust GRU+Bridge or HumanPrior) + NavAssist
        let s1_t0 = Instant::now();
        let mut nav_budget = 4;
        let mut s1_events: Vec<(String, bool, bool, Option<&'static str>)> = Vec::new();
        let v3 = self.s1_live.as_ref().is_some_and(|s| s.version() == S1Version::V3);
        for nid in &cast {
            if self.combat.is_npc_down(nid) || self.rpg_is_offline(nid) {
                continue;
            }
            let raw_act = if self.s1_live.is_some() {
                let (heading, max_speed) = {
                    let b = &self.built.world.bodies[nid];
                    (b.facing, b.max_speed)
                };
                let out = if v3 {
                    let (obs, cond, crisis) = self.encode_v3_for(nid);
                    self.s1_live.as_mut().expect("checked").step_npc(nid, t, heading, max_speed, &obs, &cond, crisis)
                } else {
                    let (obs, cond, crisis) = self.obs_encoder.encode_one(&self.built.agents[nid], &self.built.world);
                    self.s1_live.as_mut().expect("checked").step_npc(nid, t, heading, max_speed, &obs, &cond, crisis)
                };
                if out.interrupt_fired || out.initiate_fired || out.discrete_action.is_some_and(|a| matches!(a, "whisper_icon" | "emote_social" | "glance_suspicious")) && t % 90 == 0 {
                    s1_events.push((nid.to_string(), out.interrupt_fired, out.initiate_fired, out.discrete_action));
                }
                MotorAction { vx: out.vx, vy: out.vy, facing_rad: out.facing_rad, misc_action: out.misc_action.to_string(), interrupt_prob: out.interrupt_prob, interrupt_triggered: None }
            } else {
                step_human_prior(&self.built.agents[nid], &self.built.world)
            };
            let ag = &self.built.agents[nid];
            let assisted = self.nav_assist.assist_one(ag, raw_act, &self.built.world, &mut nav_budget);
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
        self.combat.stamina_regen_mult = self.rpg.survival.effects().stamina_regen_mult;
        self.combat.tick(&mut self.built.world, &mut self.built.agents, &self.inventory, sprinting, server_moves_player);
        for ev in std::mem::take(&mut self.combat.events) {
            self.emit(ev);
        }
        for hook in std::mem::take(&mut self.combat.hooks) {
            self.handle_combat_hook(hook);
        }
        self.check_defeat();

        // 11. RPG systems (S1 gate events, conversation lock, theft, gossip, secrets, arbiter, barks)
        self.rpg_on_s1_events(s1_events);
        self.rpg_post_tick();

        // 12. Parked zones advance on the Tier-3 clock.
        self.step_parked_zones(false);

        // 13. Expire old speech bubbles
        let now_t = self.built.world.tick;
        self.active_speech.retain(|_, sp| now_t < sp.until_tick);
    }

    fn schedule_views(&self) -> HashMap<String, ScheduleView> {
        let minutes = self.minutes();
        let block = TimeBlock::from_minutes(minutes);
        self.built
            .cast
            .iter()
            .filter_map(|nid| {
                let st = self.rpg.schedules.get(nid)?.stop_for(block);
                Some((nid.clone(), ScheduleView { target: st.target_at(minutes, nid), label: st.label.clone(), block }))
            })
            .collect()
    }

    fn set_beat(&mut self, beat: &str, source: &str) {
        let t = self.built.world.tick;
        self.built.world.beat = beat.to_string();
        let label = self.living.clock.label(beat);
        self.emit(json!({"type": "clock", "tick": t, "beat": beat, "source": source, "hhmm": self.living.clock.hhmm(), "minutes": (self.living.clock.minutes * 100.0).round() / 100.0, "label": label}));
        if source != "clock" {
            self.emit(json!({"type": "toast", "kind": "info", "text": format!("Time passes: {label}")}));
        }
    }

    fn step_player_motion(&mut self, server_moves_player: bool) {
        let t = self.built.world.tick;
        if let Some([cx, cy, cyaw]) = self.client_player_pos.take() {
            if !self.combat.downed {
                let pb = &self.built.world.bodies["player"];
                let dx = cx - pb.x;
                let dy = cy - pb.y;
                let d = dx.hypot(dy);
                let max_step = if self.combat.dodge_ticks_left > 0 { CLIENT_SYNC_DODGE_MAX_STEP_M } else { CLIENT_SYNC_MAX_STEP_M };
                let (ux, uy) = if d > max_step && d > 1e-6 { (dx * max_step / d, dy * max_step / d) } else { (dx, dy) };
                let n = ((ux.hypot(uy) / 0.08).ceil() as usize).max(1);
                let (mut x, mut y) = (pb.x, pb.y);
                let r = pb.radius;
                for _ in 0..n {
                    let p = self.built.world.resolve_circle(x + ux / n as f64, y + uy / n as f64, r);
                    x = p[0];
                    y = p[1];
                }
                let pb = self.built.world.bodies.get_mut("player").expect("player");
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
            let base = if self.player_sprint && self.combat.stamina > 0.5 { PLAYER_SPRINT_SPEED } else { PLAYER_WALK_SPEED };
            let spd = base * self.rpg.survival.effects().speed_mult;
            let raw_v = [(ix / mag) * spd, (iy / mag) * spd];
            let v = player_slide_velocity(pb_pos, raw_v, &self.built.nav.boxes, pb_r);
            let [nx, ny] = self.built.world.resolve_circle(pb_pos[0] + v[0] * DT, pb_pos[1] + v[1] * DT, pb_r);
            let pb = self.built.world.bodies.get_mut("player").expect("player");
            pb.vx = (nx - pb.x) / DT;
            pb.vy = (ny - pb.y) / DT;
            pb.x = nx;
            pb.y = ny;
            pb.facing = v[1].atan2(v[0]);
            pb.cmd_facing = pb.facing;
        } else {
            let pb = self.built.world.bodies.get_mut("player").expect("player");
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
        for nid in &self.built.cast {
            if self.combat.is_npc_down(nid) || !self.built.world.bodies[nid].active {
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
        let usable = |n: &str| !self.combat.is_npc_down(n) && self.built.world.bodies.get(n).is_some_and(|b| b.active);
        if let Some(h) = hint
            && self.built.agents.contains_key(h)
            && usable(h)
            && dist2d(self.built.world.bodies[h].pos(), p_pos) <= max_dist + 1.5 {
                return Some(h.to_string());
            }
        let mut best: Option<(f64, String)> = None;
        for nid in &self.built.cast {
            if !usable(nid) {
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
        let pn = self.content.world.player.name.clone();
        match hook {
            CombatHook::NpcStruck { npc_id, tick, .. } => {
                let is_g = self.law.is_guard(&npc_id);
                let pos = self.built.world.bodies[&npc_id].pos();
                let zone = self.built.zone.name.clone();
                if let Some(ag) = self.built.agents.get_mut(&npc_id) {
                    ag.adjust_rel("player", -0.35, 0.35, 0.55);
                    ag.add_memory(format!("{pn} struck me in {zone}"));
                    ag.beliefs.attacked = Some(crate::sim::mind::AttackedBelief { attacker_id: "player".into(), tick, position: self.built.world.bodies["player"].pos() });
                }
                self.law.report_crime(if is_g { "guard_assault" } else { "assault" }, Some(&npc_id), pos, &self.built.world, &mut self.built.agents, &self.combat);
            }
            CombatHook::NpcSurrender { npc_id, .. } => {
                let name = self.npc_name(&npc_id);
                self.emit(json!({"type": "toast", "kind": "info", "text": format!("{name} yields!")}));
            }
            CombatHook::NpcKnockout { npc_id, tick } => {
                let is_g = self.law.is_guard(&npc_id);
                let pos = self.built.world.bodies[&npc_id].pos();
                self.pickup_seq += 1;
                let purse = self.content.npc(&npc_id).map(|n| n.purse).unwrap_or(4).clamp(1, 12);
                self.pickups.push(GroundPickup { pickup_id: format!("pk{}", self.pickup_seq), x: pos[0], y: pos[1], item_id: None, qty: 1, silver: if is_g { purse.max(6) } else { purse }, source: npc_id.clone(), tick });
                self.law.report_crime("knockout", Some(&npc_id), pos, &self.built.world, &mut self.built.agents, &self.combat);
            }
            CombatHook::PlayerHit { .. } => {}
            CombatHook::PlayerDowned { .. } => {
                self.emit(json!({"type": "toast", "kind": "warn", "text": "You collapse..."}));
            }
        }
    }

    /// 0 HP never soft-locks: after a short beat the knight wakes wounded at the nearest
    /// town's inn (or its gate) minus a small toll.
    fn check_defeat(&mut self) {
        let t = self.built.world.tick;
        if !self.combat.downed {
            self.downed_since = None;
            return;
        }
        let since = *self.downed_since.get_or_insert(t);
        if t - since >= DEFEAT_RECOVERY_TICKS {
            self.recover_from_defeat();
        }
    }

    pub fn recover_from_defeat(&mut self) {
        let d = self.content.world.defeat.clone();
        // Towns recover in place; the wilds drag you to the town behind the nearest road end.
        if self.rpg.player_zone == ZoneType::Wilderness {
            let p = self.built.world.bodies["player"].pos();
            let to = self.rpg.geom.nearest_gate(p).map(|g| g.to_zone.clone()).filter(|z| self.parked.get(z).is_some_and(|b| b.is_town()));
            let to = to.or_else(|| self.parked.values().find(|b| b.is_town()).map(|b| b.zone_id.clone()));
            if let Some(z) = to {
                self.switch_zone(&z, None, 0.0);
            }
        }
        let (pos, place) = self.rpg.geom.respawn_point();
        self.combat.respawn(&mut self.built.world);
        self.combat.hp = d.wake_hp.min(self.combat.max_hp);
        if let Some(pb) = self.built.world.bodies.get_mut("player") {
            pb.hp = self.combat.hp;
        }
        self.place_player(pos, 0.0);
        let toll = if self.player_silver > 0 { (((self.player_silver as f64) * d.toll_fraction).round() as i64).max(d.toll_min).min(self.player_silver) } else { 0 };
        self.player_silver -= toll;
        let mut lost = Vec::new();
        for kind in &d.lose_items_kinds {
            let ids: Vec<String> = self.inventory.order.iter().filter(|k| item_def(k).is_some_and(|it| &it.kind == kind)).cloned().collect();
            for id in ids {
                let n = self.inventory.count(&id);
                if n > 0 && self.inventory.remove(&id, 1) {
                    lost.push(id);
                }
            }
        }
        self.downed_since = None;
        let msg = d.message.replace("{place}", &place).replace("{toll}", &toll.to_string());
        let p = self.built.world.bodies["player"].pos();
        self.emit(json!({"type": "defeat_recovery", "place": place, "toll": toll, "lost_items": lost, "x": p[0], "y": p[1]}));
        self.emit(json!({"type": "toast", "kind": "warn", "text": msg}));
    }

    // ------------------------------------------------------------------ S2 Enqueue (turn-locked)
    fn enqueue_s2(&mut self, nid: &str, _priority: i32, forced_direct: bool, player_prompt: &str, social_verb: Option<(String, i32)>) {
        let reason = if forced_direct && !player_prompt.is_empty() && social_verb.is_none() { WakeReason::PlayerChat } else { WakeReason::PlayerAction };
        self.request_s2(nid, reason, player_prompt, social_verb, None);
    }

    fn emit_ambient_speech(&mut self, nid: &str, text: &str, tone: &str, partner_id: Option<&str>, event_id: Option<&str>, loud: bool) {
        let Some(card) = self.built.cards_by_npc.get(nid).cloned() else { return };
        let Some(nb_pos) = self.built.world.bodies.get(nid).filter(|b| b.active).map(|b| b.pos()) else { return };
        if self.rpg.player_zone != ZoneType::TownSafe || self.rpg_is_offline(nid) {
            return;
        }
        let p_pos = self.built.world.bodies["player"].pos();
        let d = dist2d(nb_pos, p_pos);
        let r = tone_radius(tone);
        let max_d = if tone == "whisper" { r * 2.0 } else { r };
        if d > max_d {
            return;
        }
        let t = self.built.world.tick;
        // Zero-LLM bark gate: 15-30 s per NPC, muted during player dialogue (Tier-4 bypasses).
        let tier4 = loud || tone == "shout";
        if !self.rpg.barks.allow(nid, t, tier4, self.rpg.conversation.is_engaged()) {
            return;
        }
        if d > r {
            self.emit(json!({"type": "npc_icon", "npc_id": nid, "icon": "whisper", "tick": t}));
            return;
        }
        let san = crate::rpg::dialogue::sanitize_npc_text(text);
        if let Some(icon) = san.icon {
            self.emit(json!({"type": "npc_icon", "npc_id": nid, "icon": icon, "tick": t}));
        }
        let Some(clean) = san.text else { return };
        let dur = ((clean.len() as f64) * 1.6 + 50.0).clamp(75.0, 180.0) as i64;
        self.active_speech.insert(nid.to_string(), ActiveSpeech { text: clean.clone(), until_tick: t + dur, interrupted: false });
        let thought = self.built.agents.get(nid).map(|a| a.last_thought.clone()).unwrap_or_default();
        let rx = (nb_pos[0] * 100.0).round() / 100.0;
        let ry = (nb_pos[1] * 100.0).round() / 100.0;
        self.emit(json!({
            "type": "speech", "tick": t, "npc_id": nid, "name": card.name, "role_title": card.role_title,
            "archetype": card.archetype, "sprite_key": card.sprite_key, "style": card.speech_style, "text": clean,
            "thought": thought, "loud": tier4, "game_action": {"cmd": "none", "target": "", "value": 0.0},
            "pos": [rx, ry], "ambient": true, "bark": true, "tone": tone, "partner_id": partner_id, "event_id": event_id,
        }));
        if tier4 {
            self.emit(json!({"type": "acoustic_ring", "tick": t, "x": rx, "y": ry, "radius": 10.0, "kind": "shout", "source_id": nid, "label": card.name}));
        }
    }

    // ------------------------------------------------------------------ Client command dispatch
    pub fn handle_command(&mut self, msg: &Value) {
        let Some(cmd_type) = msg.get("type").and_then(|v| v.as_str()) else { return };
        if self.handle_rpg_command(cmd_type, msg) {
            return;
        }
        let s = |k: &str| msg.get(k).and_then(|v| v.as_str());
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
                if let (Some(x), Some(y)) = (msg.get("x").and_then(|v| v.as_f64()), msg.get("y").and_then(|v| v.as_f64()))
                    && x.is_finite() && y.is_finite() {
                        let yaw = msg.get("yaw").and_then(|v| v.as_f64()).filter(|v| v.is_finite()).unwrap_or_else(|| self.built.world.bodies["player"].facing);
                        self.client_player_pos = Some([x, y, yaw]);
                    }
            }
            "attack" => {
                let kind = s("kind").unwrap_or("light");
                let yaw = msg.get("yaw").and_then(|v| v.as_f64());
                if self.rpg.player_zone == ZoneType::Wilderness {
                    self.wilds_swing(kind == "heavy", yaw);
                } else if kind == "heavy" {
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
                self.combat.block_absorb = self.inventory.block_reduction();
                self.combat.block(active);
            }
            "respawn" => {
                if self.combat.downed {
                    self.recover_from_defeat();
                }
            }
            "use_item" | "equip" => self.cmd_use_item(s("item_id").unwrap_or(""), s("target_npc_id")),
            "give_item" => self.cmd_give_item(s("item_id").unwrap_or(""), s("target_npc_id"), "give"),
            "pickup" => {
                self.cmd_pickup(s("pickup_id"));
            }
            "interact_world" => {
                self.cmd_interact_world(s("interactable_id"));
            }
            "interact" => self.cmd_interact(s("npc_id")),
            "chat" => {
                let text = s("text").unwrap_or("").trim().to_string();
                if !text.is_empty() {
                    self.cmd_chat(&text, s("target_npc_id"));
                }
            }
            "social" => self.cmd_social(s("verb").unwrap_or("greet"), s("target_npc_id")),
            "surrender" => {
                self.law.surrender(&mut self.player_silver, &self.built.world, &mut self.combat);
            }
            "typing" => {
                let active = msg.get("active").and_then(|v| v.as_bool()).unwrap_or(false);
                if active {
                    self.rpg.typing_until = self.built.world.tick + 90;
                    if let Some(nid) = self.nearest_npc(s("target_npc_id"), 4.5) {
                        self.living.keep_engaged(&nid, &self.built.world);
                    }
                }
            }
            "action" => self.cmd_action(s("kind").unwrap_or(""), s("target_npc_id")),
            "shift_beat" => self.cmd_shift_beat(s("beat")),
            "trade" => self.cmd_trade(s("target_npc_id")),
            "buy_item" => self.cmd_buy_item(s("npc_id").unwrap_or(""), s("item_id").unwrap_or("")),
            "reset_world" => self.cmd_reset_world(),
            _ => {}
        }
    }

    /// The knight's sword swing in the wilds: arc hitbox, stamina cost, 3-hit combo, knockback,
    /// line of sight, and windup+recovery pacing via `wilds_swing_cooldown`.
    fn wilds_swing(&mut self, heavy: bool, yaw: Option<f64>) {
        use crate::game::combat::{COMBO_MULTS, COMBO_WINDOW_TICKS, HEAVY_RECOVERY_TICKS, HEAVY_WINDUP_TICKS, LIGHT_RECOVERY_TICKS, LIGHT_WINDUP_TICKS};
        if self.combat.downed || self.combat.blocking || self.combat.dodge_ticks_left > 0 || self.combat.wilds_swing_cooldown > 0 {
            return;
        }
        let w = self.inventory.weapon();
        let cost = w.stamina_cost * if heavy { 1.6 } else { 1.0 };
        if !self.combat.try_spend(cost) {
            self.emit(json!({"type": "toast", "kind": "warn", "text": "Too winded to swing!"}));
            return;
        }
        if !heavy {
            self.combat.combo_step = if self.combat.ticks_since_light <= COMBO_WINDOW_TICKS { (self.combat.combo_step % 3) + 1 } else { 1 };
            self.combat.ticks_since_light = 0;
        } else {
            self.combat.combo_step = 0;
        }
        let mult = if !heavy { COMBO_MULTS[(self.combat.combo_step.clamp(1, 3) - 1) as usize] } else { 1.75 };
        let cd = if heavy { HEAVY_WINDUP_TICKS + HEAVY_RECOVERY_TICKS } else { LIGHT_WINDUP_TICKS + LIGHT_RECOVERY_TICKS };
        self.combat.wilds_swing_cooldown = cd;
        let (origin, facing) = {
            let pb = &self.built.world.bodies["player"];
            (pb.pos(), yaw.unwrap_or(pb.facing))
        };
        {
            let pb = self.built.world.bodies.get_mut("player").expect("player");
            pb.facing = facing;
            pb.cmd_facing = facing;
            pb.armed = true;
        }
        self.built.world.set_action("player", "attack", cd);
        let buff = if self.combat.has_buff("ale_courage") { 1.2 } else { 1.0 };
        let dmg = w.damage * buff * mult;
        let reach = w.reach + if heavy { 0.25 } else { 0.0 };
        let hits = self.rpg.wilds.player_swing(&self.built.world, origin, facing, dmg, reach, w.arc_deg, w.knockback * if heavy { 1.6 } else { 1.0 });
        let t = self.built.world.tick;
        let combo = self.combat.combo_step;
        self.emit(json!({
            "type": "combat_event", "kind": if heavy { "heavy_cleave" } else { "slash" }, "tick": t, "attacker_id": "player",
            "x": origin[0], "y": origin[1], "pos": [origin[0], origin[1]], "yaw": facing, "combo": combo,
            "reach": reach, "arc_deg": w.arc_deg, "hits": hits.len(),
        }));
        for h in &hits {
            self.emit(json!({
                "type": "combat_event", "kind": "monster_hit", "tick": t, "attacker_id": "player", "target_id": h.target_id,
                "x": h.pos[0], "y": h.pos[1], "pos": [h.pos[0], h.pos[1]], "damage": h.damage, "dmg": h.damage,
                "yaw": facing, "combo": combo, "killed": h.killed, "label": if h.killed { "SLAIN!" } else { "" },
            }));
        }
        if !hits.is_empty() {
            self.emit(json!({"type": "camera_shake", "intensity": if heavy { 4.0 } else { 2.0 }, "duration_ms": 90}));
        }
    }

    fn cmd_use_item(&mut self, item_id: &str, target_hint: Option<&str>) {
        let Some(iid) = resolve_item_id(item_id) else { return };
        if !self.inventory.has(iid, 1) {
            return;
        }
        let Some(def) = item_def(iid) else { return };
        if def.is_cloak() || def.is_weapon() || def.is_shield() {
            self.inventory.equip(iid);
            if def.is_cloak() {
                self.rpg.survival.clothing = iid.to_string();
            }
            if def.is_shield() {
                self.combat.block_absorb = self.inventory.block_reduction();
            }
            self.emit(json!({"type": "toast", "kind": "item", "text": format!("Equipped {}", def.name)}));
        } else if def.is_consumable() {
            let (hp, st, _) = self.combat.use_consumable(def, &mut self.built.world);
            self.inventory.remove(iid, 1);
            self.rpg.survival.consume(iid);
            self.emit(json!({"type": "toast", "kind": "item", "text": format!("Used {} (+{} HP, +{} Stamina)", def.name, hp.round() as i32, st.round() as i32)}));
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
        self.note_player_engaged(&nid);
        self.rpg.conversation.begin(&nid, t);
        let name = item_def(iid).map(|d| d.name.clone()).unwrap_or_else(|| iid.to_string());
        if mode == "give" {
            self.inventory.remove(iid, 1);
            self.built.world.give_item(&nid, iid);
            self.rpg.debts.entry(nid.clone()).or_insert(0);
            let pn = self.content.world.player.name.clone();
            if let Some(ag) = self.built.agents.get_mut(&nid) {
                ag.episodic.record(t, crate::rpg::memory::CommitmentTag::Gift, "player", format!("{pn} gave me a {name}"), 0.6);
                ag.adjust_rel("player", 0.1, -0.02, -0.05);
            }
        }
        let prompt = if mode == "give" { format!("Here, take this {name}.") } else { format!("Look at this {name}.") };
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
        self.rpg_sync_contract_inventory();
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
        let label = self.interactables[i].label.clone();
        let Some(text) = self.interactables[i].read_next() else { return false };
        self.add_journal("clue", &label, &text);
        self.emit(json!({"type": "toast", "kind": "info", "text": text}));
        true
    }

    fn cmd_interact(&mut self, hint: Option<&str>) {
        // Priority: pickup -> gather node -> contract delivery -> interactable -> talk.
        if self.cmd_pickup(None) || self.rpg_try_gather() || self.rpg_try_deliver(hint) || self.cmd_interact_world(None) {
            return;
        }
        if let Some(nid) = self.nearest_npc(hint, 4.0) {
            let greet = self.content.lines.player_social.get("greet").cloned().unwrap_or_else(|| "Hello.".into());
            self.cmd_chat(&greet, Some(&nid));
        }
    }

    fn cmd_chat(&mut self, text: &str, hint: Option<&str>) {
        let Some(nid) = self.nearest_npc(hint, 5.5) else {
            self.emit(json!({"type": "toast", "kind": "warn", "text": "No one is close enough to hear you."}));
            return;
        };
        self.note_player_engaged(&nid);
        let t = self.built.world.tick;
        self.rpg.conversation.begin(&nid, t);
        if self.rpg.injection.observe_player_text(&nid, text, t) {
            eprintln!("[nameless-s2] prompt-injection lockout on generous verbs for {nid} (6 s)");
        }
        if let Some(ag) = self.built.agents.get_mut(&nid) {
            ag.record_utterance(UtteranceRecord { speaker_id: "player".into(), text: text.to_string(), tick: t, addressed_to_me: true, tags: HashMap::new() });
        }
        let turn = self.note_player_line(&nid, text);
        if turn.hostile {
            eprintln!("[nameless-s2] {nid}: hostile player line -> patience/stress/trust hit");
        }
        if let Some(ch) = self.story.on_event(StoryEvent::Talked(self.built.zone_id.clone())) {
            self.announce_chapter(&ch);
        }
        self.enqueue_s2(&nid, 0, true, text, None);
    }

    fn cmd_social(&mut self, verb: &str, hint: Option<&str>) {
        let Some(nid) = self.nearest_npc(hint, SOCIAL_RANGE_M) else {
            self.emit(json!({"type": "toast", "kind": "warn", "text": "Move closer to speak with someone."}));
            return;
        };
        self.note_player_engaged(&nid);
        let (rung, _immediate_line) = self.law.handle_social(verb, &nid, &self.built.world, &mut self.built.agents, &mut self.combat, &mut self.player_silver);
        // One S2 path for every backend (the mock answers social verbs instantly) - no double-firing.
        let t = self.built.world.tick;
        self.rpg.conversation.begin(&nid, t);
        let line = self.law.roster.player_line(verb);
        self.request_s2(&nid, WakeReason::PlayerAction, &line, Some((verb.to_string(), rung)), None);
    }

    fn cmd_action(&mut self, kind: &str, hint: Option<&str>) {
        let pn = self.content.world.player.name.clone();
        match kind {
            "weapon" => {
                let armed = self.built.world.bodies["player"].armed;
                self.cmd_action(if armed { "sheathe_weapon" } else { "draw_weapon" }, hint);
            }
            "stare" => {
                let Some(nid) = self.nearest_npc(hint, 4.5) else {
                    self.emit(json!({"type": "toast", "kind": "warn", "text": "No one is close enough to stare down."}));
                    return;
                };
                let t = self.built.world.tick;
                self.note_player_engaged(&nid);
                if let Some(ag) = self.built.agents.get_mut(&nid) {
                    ag.adjust_rel("player", -0.05, 0.06, 0.04);
                    ag.internal.stress = (ag.internal.stress + 0.08).min(1.0);
                }
                let name = self.npc_name(&nid);
                self.emit(json!({"type": "toast", "kind": "info", "text": format!("You hold {name}'s gaze in silence.")}));
                self.rpg.feedback_mut(&nid).active_context = Some(format!("{pn} is staring silently at you"));
                self.rpg.conversation.begin(&nid, t);
                self.request_s2(&nid, WakeReason::PlayerAction, "", None, None);
            }
            "draw_weapon" => {
                self.built.world.bodies.get_mut("player").expect("player").armed = true;
                self.emit(json!({"type": "toast", "kind": "warn", "text": "Weapon drawn."}));
                if let Some(p) = self.rpg.conversation.partner().map(str::to_string) {
                    self.rpg.feedback_mut(&p).active_context = Some(format!("{pn} just drew a weapon in front of you"));
                    self.request_s2(&p, WakeReason::PlayerAction, "", None, None);
                }
            }
            "sheathe_weapon" => {
                self.built.world.bodies.get_mut("player").expect("player").armed = false;
                self.emit(json!({"type": "toast", "kind": "info", "text": "Weapon sheathed."}));
            }
            "shove" => {
                if let Some(nid) = self.nearest_npc(hint, 2.6) {
                    let t = self.built.world.tick;
                    let pos = self.built.world.bodies[&nid].pos();
                    if let Some(ag) = self.built.agents.get_mut(&nid) {
                        ag.adjust_rel("player", -0.25, 0.25, 0.35);
                        ag.recoiling_until = t + 30;
                        ag.beliefs.attacked = Some(crate::sim::mind::AttackedBelief { attacker_id: "player".into(), tick: t, position: self.built.world.bodies["player"].pos() });
                    }
                    self.law.report_crime("shove", Some(&nid), pos, &self.built.world, &mut self.built.agents, &self.combat);
                    self.rpg.conversation.begin(&nid, t);
                    self.request_s2(&nid, WakeReason::PlayerAction, "Out of my way!", None, None);
                }
            }
            "bribe" => self.cmd_chat("Here's five silver. Look the other way.", hint),
            "alarm_bell" => {
                let t = self.built.world.tick;
                let p = self.built.world.bodies["player"].pos();
                if let Some(post) = self.rpg.geom.nearest_guard_post(p) {
                    self.emit(json!({"type": "acoustic_ring", "tick": t, "x": post[0], "y": post[1], "radius": 16.0, "kind": "bell", "source_id": "guard_post", "label": "ALARM"}));
                }
            }
            _ => {}
        }
    }

    /// Manual time advance (debug / testing): jump to the next beat and hydrate every resident.
    fn cmd_shift_beat(&mut self, beat: Option<&str>) {
        let ids = self.living.clock.beat_ids();
        if ids.is_empty() {
            return;
        }
        let next = match beat {
            Some(b) if ids.iter().any(|x| x == b) => b.to_string(),
            _ => {
                let i = ids.iter().position(|x| *x == self.built.world.beat).unwrap_or(0);
                ids[(i + 1) % ids.len()].clone()
            }
        };
        let t = self.built.world.tick;
        self.living.clock.jump_to_beat(&next, t);
        self.rpg.survival.last_minutes = self.minutes();
        let minutes = self.minutes();
        let order = self.built.cast.clone();
        self.rpg.tier3.time_skip(t, minutes, &self.rpg.schedules, &order);
        self.hydrate_active_from_schedule();
        self.step_parked_zones(true);
        self.set_beat(&next, "manual");
    }

    fn cmd_buy_item(&mut self, npc_id: &str, item_id: &str) {
        let Some(ware) = wares_for_npc(&self.content, npc_id).into_iter().find(|w| w.id == item_id) else { return };
        let mult = self.trade_mults.get(npc_id).copied().unwrap_or(1.0);
        let price = ((ware.base_price as f32) * mult).round().max(1.0) as i64;
        if self.player_silver < price {
            self.emit(json!({"type": "toast", "kind": "warn", "text": format!("Need {price} silver (have {}).", self.player_silver)}));
            return;
        }
        self.player_silver -= price;
        self.inventory.add(&ware.id, 1);
        if let Some(ag) = self.built.agents.get_mut(npc_id) {
            ag.adjust_rel("player", 0.08, -0.02, -0.05);
        }
        let name = item_def(&ware.id).map(|d| d.name.clone()).unwrap_or(ware.id.clone());
        self.emit(json!({"type": "toast", "kind": "coin", "text": format!("Bought {name} for {price} silver.")}));
        self.rpg_sync_contract_inventory();
    }



    fn cmd_reset_world(&mut self) {
        let content = self.content.clone();
        let seed = self.cfg.seed;
        self.living = LivingWorldDirector::new(&content);
        let t0 = 0;
        self.living.clock.reset(t0);
        let start_minutes = self.minutes();
        let mut zones: HashMap<String, BuiltWorld> = HashMap::new();
        for z in &content.zones {
            if let Ok(b) = build_zone_world(&content, &z.id, seed, start_minutes) {
                zones.insert(z.id.clone(), b);
            }
        }
        let Some(built) = zones.remove(&content.world.start_zone) else { return };
        self.built = built;
        self.parked = zones;
        if let Some(ref mut s1) = self.s1_live {
            s1.reset();
        }
        self.s2_worker.reset_history();
        self.inventory.reset();
        self.player_silver = content.world.player.silver;
        self.combat = CombatSystem::new(&mut self.built.world, &self.built.cards_by_npc, &self.built.cast);
        self.story.reset();
        self.law.reset();
        self.map_pins.clear();
        self.rpg_reset();
        self.last_parked_step = t0;
        self.seat_active_zone();
        let p = &content.world.player;
        self.place_player(p.spawn.unwrap_or(self.built.zone.spawn), p.facing_deg.to_radians());
        self.step_parked_zones(true);
        self.journal.clear();
        self.journal_seq = 0;
        let (title, text) = self.story.chapter().map(|c| (format!("Chapter {} - {}", c.number, c.title), c.summary.clone())).unwrap_or_default();
        self.add_journal("story", &title, &text);
        for mut m in self.initial_messages() {
            if m.get("type").and_then(|v| v.as_str()) == Some("world_meta") {
                m["reason"] = json!("reset");
            }
            self.emit(m);
        }
    }

    fn note_player_engaged(&mut self, nid: &str) {
        self.living.note_player_engaged(nid, &self.built.world, ENGAGED_HOLD_TICKS);
        self.social.on_player_engaged(nid, &mut self.living);
    }

    // ------------------------------------------------------------------ Wire builders
    pub fn build_state_frame(&self) -> Value {
        let w = &self.built.world;
        let t = w.tick;
        let pb = &w.bodies["player"];
        let minutes = self.minutes();
        let block = TimeBlock::from_minutes(minutes);
        let npcs: Vec<Value> = self
            .built
            .cast
            .iter()
            .filter_map(|nid| {
                let card = self.built.cards_by_npc.get(nid)?;
                let ag = self.built.agents.get(nid)?;
                let b = w.bodies.get(nid)?;
                if !b.active {
                    return None;
                }
                let cst = self.combat.npcs.get(nid)?;
                let meta = self.living.meta.get(nid).cloned().unwrap_or_default();
                let rel = ag.rel_player();
                let stance = default_stance_for(ag);
                let sp = self.active_speech.get(nid);
                let shuttered = ag.stall_id.as_deref().and_then(|sid| w.obstacles.get(sid)).is_some_and(|o| o.shuttered);
                let lkp = ag.beliefs.lkps.get("player").map(|l| [l.last_known_pos[0], l.last_known_pos[1]]);
                let goal = self.rpg.schedules.get(nid).map(|s| s.stop_for(block).label.clone()).unwrap_or_default();
                Some(json!({
                    "id": nid, "card_id": card.card_id, "name": card.name, "role_title": card.role_title,
                    "archetype": card.archetype, "social_group": card.social_group, "sprite_key": card.sprite_key,
                    "style": card.speech_style, "disposition": card.disposition,
                    "pos": [(b.x * 1000.0).round() / 1000.0, (b.y * 1000.0).round() / 1000.0],
                    "vel": [(b.vx * 1000.0).round() / 1000.0, (b.vy * 1000.0).round() / 1000.0],
                    "body_yaw": (b.facing * 1000.0).round() / 1000.0, "head_yaw": (b.facing * 1000.0).round() / 1000.0,
                    "lod_tier": ag.lod_tier as i32, "activity": ag.activity.activity_id,
                    "intent": ag.current_intent.as_ref().map(|i| i.intent.as_str()).unwrap_or("hold_position"),
                    "stance": {"fear": stance.fear, "trust": stance.trust, "urgency": stance.urgency, "aggression": stance.aggression},
                    "stress": ag.internal.stress, "patience": ag.internal.patience,
                    "speaking": sp.is_some(), "speech_text": sp.map(|s| s.text.as_str()).unwrap_or(""),
                    "thinking": self.s2_worker.is_thinking(nid),
                    "interrupted": sp.is_some_and(|s| s.interrupted) || t < ag.interrupted_until,
                    "recoiling": t < ag.recoiling_until, "weapon_drawn": b.armed, "shuttered": shuttered, "lkp": lkp,
                    "personal_space_r": ag.personal_space_r, "fov_deg": ag.fov_deg, "view_dist": ag.view_dist,
                    "rel": {"trust": rel.trust, "fear": rel.fear, "grudge": rel.grudge},
                    "memory_summary": ag.memory_notes.iter().cloned().collect::<Vec<_>>(),
                    "last_thought": ag.last_thought,
                    "last_game_action": {"cmd": ag.last_game_action.cmd, "target": ag.last_game_action.target, "value": ag.last_game_action.value},
                    "dialogue_turns": self.s2_worker.exchange_counts.get(nid).copied().unwrap_or(0),
                    "hp": (cst.hp * 10.0).round() / 10.0, "max_hp": cst.max_hp, "combat_state": cst.state,
                    "hostile": self.combat.hostile_npcs.contains(nid), "downed": cst.downed, "surrendered": cst.surrendered,
                    "attack_telegraph": cst.telegraph(), "portrait_key": card.portrait_key,
                    "goal": goal, "secret": card.personal_stake, "allegiance": card.social_group, "discretion_stance": "",
                    "task_label": meta.task_label, "activity_state": meta.activity_state, "mood": meta.mood, "partner_id": meta.partner_id,
                    "witness_state": self.law.witness_state_for(nid), "alert_level": self.law.alert_level(nid, ag, &self.combat),
                }))
            })
            .collect();

        let doors: Vec<Value> = w.obstacles.values().filter(|o| o.kind == "door").map(|o| json!({"id": o.obstacle_id, "locked": o.locked, "is_open": o.is_open})).collect();
        let stalls: Vec<Value> = self
            .built
            .zone
            .stalls
            .iter()
            .map(|s| json!({"id": s.id, "owner_id": s.owner, "shuttered": w.obstacles.get(&s.id).is_some_and(|o| o.shuttered)}))
            .collect();
        let pins: Vec<Value> = self.map_pins.iter().map(|p| json!({"id": p.id, "x": p.x, "y": p.y, "label": p.label, "by": p.by, "tick": p.tick})).collect();

        let clock_lbl = self.living.clock.label(&w.beat);
        let mut story = self.story.to_wire();
        story["factions"] = json!({"watch": self.rpg.reputation.regional, "guild": self.rpg.guild.familiarity, "dockers": 0, "smugglers": 0});
        json!({
            "type": "state",
            "tick": t,
            "beat": w.beat,
            "time_of_day": clock_lbl,
            "clock": self.living.clock.hhmm(),
            "clock_label": clock_lbl,
            "minute_of_day": (crate::rpg::clock::minute_of_day(minutes) * 10.0).round() / 10.0,
            "server_ts_ms": self.start_instant.elapsed().as_secs_f64() * 1000.0,
            "zone_id": self.built.zone_id,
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
                "equipped_shield": self.inventory.shield.as_deref().unwrap_or(""),
                "equipped_cloak": self.inventory.cloak.as_deref().unwrap_or(""),
                "name": self.content.world.player.name,
                "title": self.content.world.player.title,
                "sprite_key": self.content.world.player.sprite_key,
                "portrait_key": self.content.world.player.portrait_key,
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
            "story": story,
            "heat": self.law.wire(t),
            "active_events": Vec::<Value>::new(),
            "lit_lanterns": self.living.lit_lanterns,
            "rpg": self.rpg_wire(),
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
            "tier_counts": {"t0": self.tier_counts.0, "t1": self.tier_counts.1, "t2": self.tier_counts.2},
            "sim_hz": (self.sim_hz_ema * 10.0).round() / 10.0,
            "s1_version": self.rpg.s1_version.as_str(),
            "tier3_offline": self.rpg.tier3.offline_count(),
            "zone_id": self.built.zone_id,
            "rpg_diag": {
                "talk_without_action": self.rpg.diag.talk_without_action,
                "talk_retries": self.rpg.diag.talk_retries,
                "actions_applied": self.rpg.diag.actions_applied,
                "actions_rejected": self.rpg.diag.actions_rejected,
                "wakes": self.rpg.diag.s2_wakes_by_reason,
                "barks_emitted": self.rpg.barks.emitted,
                "barks_muted": self.rpg.barks.muted,
            },
        })
    }
}

// ---------------------------------------------------------------------------
// Background native engine runner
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
pub fn spawn_native_engine(cfg: NativeEngineConfig) -> NativeEngineHandle {
    let (cmd_tx, cmd_rx) = unbounded::<String>();
    let (msg_tx, msg_rx) = unbounded::<Value>();
    let stop = Arc::new(AtomicBool::new(false));
    let stop_bg = stop.clone();

    let thread = thread::Builder::new()
        .name("nameless-native-engine".into())
        .spawn(move || {
            let mut eng = match GameEngine::new(cfg) {
                Ok(e) => e,
                Err(err) => {
                    eprintln!("[nameless-engine] FATAL init error: {err}");
                    let _ = msg_tx.send(json!({"type": "toast", "kind": "warn", "text": err}));
                    return;
                }
            };
            let total_npcs = eng.built.cast.len() + eng.parked.values().map(|b| b.cast.len()).sum::<usize>();
            eprintln!(
                "[nameless-engine] native Rust engine up: world={} | zone={} | S1={} | S2={} | NPCs={total_npcs}",
                eng.content.world.title, eng.built.zone_id, eng.s1_label, eng.s2_worker.load_status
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
                if eng.built.world.tick % 15 == 0 && msg_tx.send(eng.build_telemetry_event()).is_err() {
                    eng.s2_worker.stop();
                    return;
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
            eprintln!("[nameless-engine] native Rust engine stopped cleanly");
        })
        .expect("spawn native engine thread");

    NativeEngineHandle { cmd_tx, msg_rx, stop, thread: Some(thread) }
}

/// Walk up from `start` to the repo root (the directory holding `game/content/world.json`).
pub fn discover_repo_root(start: &Path) -> Option<PathBuf> {
    let mut cur = Some(start.to_path_buf());
    while let Some(dir) = cur {
        if dir.join("game/content/world.json").is_file() {
            return Some(dir);
        }
        cur = dir.parent().map(Path::to_path_buf);
    }
    None
}

//! Engine glue for the Living-World RPG layer (WP2.7): per-tick hooks, Speech-to-Action loop,
//! System-2 wake gating, and the RPG client commands. A child module of `engine` so it can use
//! the engine's private state directly.

use super::*;
use crate::contract::{self, S1Version, is_generous_verb, verb_motor_intent};
use crate::content::Content;
use crate::game::items::item_def;
use crate::game::world_builder::fence_wares_for_npc;
use crate::ml::s1_gru::BridgedS1Runtime;
use crate::rpg::affordance::{AffordanceInputs, FAMILIAR_TRUST, compute_legal_game_actions};
use crate::rpg::turn_guard::{PlayerAct, PlayerTurn, TURN_CUE_TTL_TICKS, classify_player_line, is_repeated_question, mood_delta, trim_runon, turn_context_cue};
use crate::rpg::clock::{self as rclock, TimeBlock};
use crate::rpg::crime::{self, TheftOutcome};
use crate::rpg::dialogue::{L3Feedback, WakeDecision, WakeReason, player_motion_line, sanitize_npc_text};
use crate::rpg::interaction::{Candidate, InitiationKind};
use crate::rpg::memory::{CommitmentTag, gossip_tick};
use crate::rpg::npc_theft::{PICKPOCKET_CHECK_TICKS, PickpocketCtx, first_name};
use crate::rpg::schedule::build_schedule;
use crate::rpg::survival::SleepPlace;
use crate::rpg::tavern::{GameKind, Opponent};
use crate::rpg::wilds::WildEvent;
use crate::rpg::zones::ZoneType;
use crate::rpg::{ModalOption, RpgState};
use crate::sim::obs_encoder_v3::{V3Extras, encode_obs_v3};
use crate::sim::prompt::{PromptExtras, build_prompt_blocks_ex};
use crate::sim::types::{Archetype, GameAction, InterruptEvent, Stance};

/// Pick + load the S1 checkpoint for the configured version (`.onnx` or `.bin`), falling back
/// v3 -> v2 -> HumanPrior. Checkpoints are only ever read.
pub(super) fn load_s1_runtime(cfg: &NativeEngineConfig) -> (Option<BridgedS1Runtime>, String) {
    if matches!(cfg.backend.as_str(), "fast-mock" | "scripted") && cfg.s1_model_path.is_none() {
        return (None, "human-prior".into());
    }
    let rt_dir = cfg.repo_root.join("game/assets/runtime");
    let bridge = rt_dir.join("bridge_v3_s3b.bin");
    let try_version = |v: S1Version| -> Option<BridgedS1Runtime> {
        let mut cands: Vec<PathBuf> = Vec::new();
        if let Some(ref p) = cfg.s1_model_path {
            cands.push(if p.is_absolute() { p.clone() } else { cfg.repo_root.join(p) });
        }
        cands.extend(v.model_candidates().map(|r| cfg.repo_root.join(r)));
        for p in cands.into_iter().filter(|p| p.is_file()) {
            match BridgedS1Runtime::load_versioned(&p, Some(&bridge), Some(v)) {
                Ok(rt) => {
                    eprintln!("[nameless-s1] loaded S1 {} from {}", v.as_str(), p.display());
                    return Some(rt);
                }
                Err(e) => eprintln!("[nameless-s1] {e}"),
            }
        }
        None
    };
    let rt = try_version(cfg.s1_version).or_else(|| {
        if cfg.s1_version == S1Version::V3 {
            eprintln!("[nameless-s1] no S1 v3 checkpoint yet; falling back to frozen v2");
            try_version(S1Version::V2)
        } else {
            None
        }
    });
    match rt {
        Some(r) => {
            let label = r.source_label.clone();
            (Some(r), label)
        }
        None => (None, "human-prior".into()),
    }
}

/// Build every NPC's day schedule (all zones) from content, using each zone's snapped spots.
pub(super) fn build_all_schedules(content: &Content, active: &BuiltWorld, parked: &HashMap<String, BuiltWorld>, rpg: &mut RpgState) {
    for bw in std::iter::once(active).chain(parked.values()) {
        let snapped = |id: &str| bw.spot_pos(id);
        for nid in &bw.cast {
            if let Some(npc) = content.npc(nid) {
                rpg.schedules.insert(nid.clone(), build_schedule(&bw.zone, npc, &snapped));
            }
        }
    }
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Result of executing one validated `game_action`.
#[derive(Debug, Clone)]
pub struct ActionOutcome {
    pub applied: bool,
    pub result: Option<String>,
}

impl ActionOutcome {
    fn ok(s: impl Into<String>) -> Self {
        Self {
            applied: true,
            result: Some(s.into()),
        }
    }
    fn none() -> Self {
        Self {
            applied: false,
            result: None,
        }
    }
    fn rejected(s: impl Into<String>) -> Self {
        Self {
            applied: false,
            result: Some(s.into()),
        }
    }
}

impl GameEngine {
    // ------------------------------------------------------------------ small helpers
    pub(super) fn npc_name(&self, nid: &str) -> String {
        self.built.cards_by_npc.get(nid).map(|c| c.name.clone()).unwrap_or_else(|| nid.to_string())
    }

    fn pn(&self) -> String {
        self.content.world.player.name.clone()
    }

    pub fn player_zone(&self) -> ZoneType {
        self.rpg.player_zone
    }

    pub(super) fn rpg_is_offline(&self, nid: &str) -> bool {
        self.rpg.tier3.is_offline(nid)
    }

    fn npc_online(&self, nid: &str) -> bool {
        !self.combat.is_npc_down(nid) && !self.rpg_is_offline(nid) && self.built.world.bodies.get(nid).is_some_and(|b| b.active)
    }

    fn player_pos(&self) -> [f64; 2] {
        self.built.world.bodies["player"].pos()
    }

    fn player_visible_to(&self, nid: &str) -> bool {
        self.built.agents.get(nid).is_some_and(|a| a.beliefs.visible_now.contains("player"))
    }

    fn emit_toast(&mut self, kind: &str, text: impl Into<String>) {
        let text: String = text.into();
        self.emit(json!({"type": "toast", "kind": kind, "text": text}));
    }

    fn emit_npc_icon(&mut self, nid: &str, icon: &str) {
        let t = self.built.world.tick;
        self.emit(json!({"type": "npc_icon", "npc_id": nid, "icon": icon, "tick": t}));
    }

    fn emit_modal(&mut self) {
        let m = self.rpg.modal_wire();
        self.emit(json!({"type": "rpg_modal", "modal": m}));
    }

    fn open_modal(&mut self, kind: &str, title: impl Into<String>, body: impl Into<String>, npc: Option<&str>, options: Vec<ModalOption>) {
        self.rpg.open_modal(kind, title, body, npc, options);
        self.emit_modal();
    }

    fn close_modal(&mut self) {
        self.rpg.close_modal();
        self.emit_modal();
    }

    fn remember(&mut self, nid: &str, tag: CommitmentTag, about: &str, text: impl Into<String>, salience: f32) {
        let t = self.built.world.tick;
        if let Some(ag) = self.built.agents.get_mut(nid) {
            ag.episodic.record(t, tag, about, text, salience);
        }
    }

    /// The living / law / overheard L3 block. While `nid` is in an active 1-on-1 with the player,
    /// unrelated ambient chatter ("You overheard X: ...") is filtered out so third-party names and
    /// lines cannot hijack replies; Tier-4 emergencies (theft, violence, cries for the watch) still
    /// get through.
    pub(super) fn s2_story_block(&self, nid: &str, earshot_ids: &[String], in_dialogue: bool, extra: Option<String>) -> String {
        let t = self.built.world.tick;
        let mut parts = vec![self.living.l3_line(nid, &self.built.world.beat)];
        if !in_dialogue {
            let names: Vec<String> = earshot_ids.iter().filter(|id| id.as_str() != "player" && id.as_str() != nid).filter_map(|id| self.built.cards_by_npc.get(id).map(|c| c.first_name().to_string())).collect();
            if !names.is_empty() {
                parts.push(format!("Overhearing you now: {}", names.join(", ")));
            }
        }
        parts.extend(self.law.l3_lines(nid));
        parts.extend(self.social.l3_lines(nid, t, &self.built.cards_by_npc).into_iter().filter(|l| !in_dialogue || is_emergency_line(l)));
        parts.extend(extra);
        parts.into_iter().filter(|s| !s.trim().is_empty()).collect::<Vec<_>>().join("\n")
    }

    /// Live affordances; an NPC the player is talking to always has `converse(player)` (it heard him
    /// speak even if it has not turned to look yet).
    pub(super) fn dialogue_affordances(&self, nid: &str, in_dialogue: bool) -> Vec<crate::sim::types::Affordance> {
        let ag = &self.built.agents[nid];
        let mut affs = ag.build_affordances(&self.built.world);
        if in_dialogue && !affs.iter().any(|a| a.action_type == "converse") {
            let p = self.player_pos();
            let at = affs.len().min(2);
            affs.insert(
                at,
                crate::sim::types::Affordance { action_type: "converse".into(), target_id: Some("player".into()), target_pos: Some(p), speech_allowed: true },
            );
        }
        affs
    }

    /// Classify the player's chat line to `nid` (dialogue act, insult, repeat), apply the mood hit
    /// (`patience`/`stress`/trust/grudge) and store the turn for gating + the L3 cue.
    pub(super) fn note_player_line(&mut self, nid: &str, text: &str) -> PlayerTurn {
        let t = self.built.world.tick;
        let (act, hostile) = classify_player_line(text);
        let prior: Vec<String> = self.s2_worker.recent_dialogue.get(nid).map(|h| h.iter().map(|(them, _)| them.clone()).collect()).unwrap_or_default();
        let prior_refs: Vec<&str> = prior.iter().map(String::as_str).collect();
        let repeated = !hostile && is_repeated_question(text, &prior_refs);
        let turn = PlayerTurn { act, hostile, repeated, tick: t };
        let (dp, ds, dt, dg) = mood_delta(&turn);
        if let Some(ag) = self.built.agents.get_mut(nid) {
            ag.internal.patience = (ag.internal.patience + dp).clamp(0.0, 1.0);
            ag.internal.stress = (ag.internal.stress + ds).clamp(0.0, 1.0);
            let rel = ag.relationships.entry("player".into()).or_default();
            rel.trust = (rel.trust + dt).clamp(-1.0, 1.0);
            rel.grudge = (rel.grudge + dg).clamp(0.0, 1.0);
        }
        if hostile {
            let known = self.built.agents.get(nid).is_some_and(|a| crate::sim::prompt::knows_kael(a, &a.episodic.hot_bullets(t)));
            let text = if known { format!("{} swore at me to my face", self.pn()) } else { "a stranger swore at me to my face".to_string() };
            self.remember(nid, CommitmentTag::Plain, "player", text, 0.7);
        }
        self.rpg.player_turns.insert(nid.to_string(), turn);
        turn
    }

    // ------------------------------------------------------------------ reset
    pub(super) fn rpg_reset(&mut self) {
        let v = self.rpg.s1_version;
        self.rpg = RpgState::new(&self.content, self.cfg.seed, v);
        build_all_schedules(&self.content, &self.built, &self.parked, &mut self.rpg);
        self.obs_v3.reset();
    }

    // ------------------------------------------------------------------ per tick: clock
    pub(super) fn rpg_on_clock(&mut self) {
        let minutes = self.minutes();
        let dm = self.rpg.survival.tick(minutes);
        if dm > 0.0 {
            let fx = self.rpg.survival.effects();
            if fx.hp_drain_per_min > 0.0 && !self.combat.downed {
                self.combat.hp = (self.combat.hp - fx.hp_drain_per_min * dm).max(10.0_f64.min(self.combat.hp));
                self.built.world.bodies.get_mut("player").expect("player").hp = self.combat.hp.max(0.0);
            }
        }
        let day = self.living.clock.day();
        if day > self.rpg.day {
            self.rpg.day = day;
            let zone = self.built.zone.name.clone();
            self.emit_toast("info", format!("Day {} dawns over {zone}.", day + 1));
        }
        if self.rpg.guild.refresh_board(&self.content, minutes) && self.rpg.guild.registered {
            self.emit_toast("info", "The guild posts fresh contracts on the board.");
        }
    }

    // ------------------------------------------------------------------ per tick: wilds
    /// Wilderness tick: monsters / hunters / caravans step in the active frame; their events
    /// become damage, loot drops, contract progress and toasts.
    pub(super) fn rpg_step_wilds(&mut self) {
        if self.rpg.player_zone != ZoneType::Wilderness {
            return;
        }
        let t = self.built.world.tick;
        let minutes = self.minutes();
        let (level, bounty) = (self.law.level, self.law.bounty);
        let (pp, pf) = {
            let pb = &self.built.world.bodies["player"];
            (pb.pos(), pb.facing)
        };
        let alive = !self.combat.downed;
        self.rpg.wilds.step(t, DT, &self.built.world, pp, pf, alive, minutes, level, bounty);
        for ev in std::mem::take(&mut self.rpg.wilds.events) {
            match ev {
                WildEvent::PlayerHit { id, by, damage, from } => {
                    if self.combat.downed || self.combat.iframe_ticks_left > 0 {
                        continue;
                    }
                    let mut dmg = damage;
                    let mut blocked = false;
                    if self.combat.blocking {
                        let age_s = (self.combat.block_age as f64) / (crate::sim::types::TICK_HZ as f64);
                        if age_s <= crate::game::combat::PARRY_WINDOW_S + self.inventory.parry_bonus_s() {
                            self.combat.stamina = (self.combat.stamina + crate::game::combat::PARRY_STAMINA_REFUND).min(self.combat.max_stamina);
                            self.rpg.wilds.stagger_attacker(&id, pp);
                            self.emit(json!({
                                "type": "combat_event", "kind": "parry", "tick": t, "attacker_id": id, "target_id": "player",
                                "x": round2(pp[0]), "y": round2(pp[1]), "pos": [round2(pp[0]), round2(pp[1])],
                                "damage": 0.0, "dmg": 0.0, "label": "PARRY!",
                            }));
                            self.emit(json!({"type": "camera_shake", "intensity": 3.0, "duration_ms": 140}));
                            continue;
                        }
                        let sh = self.inventory.shield_def();
                        let cost = sh.map(|s| s.stamina_per_block).unwrap_or(12.0).max(1.0);
                        if self.combat.try_spend(cost) {
                            dmg *= 1.0 - self.inventory.block_reduction();
                            blocked = true;
                        }
                    }
                    self.combat.hp -= dmg;
                    let pb = self.built.world.bodies.get_mut("player").expect("player");
                    pb.hp = self.combat.hp.max(0.0);
                    let shown = (dmg * 10.0).round() / 10.0;
                    self.emit(json!({
                        "type": "combat_event", "kind": if blocked { "player_block" } else { "player_hit" }, "tick": t, "attacker_id": id, "attacker_name": by,
                        "target_id": "player", "x": round2(pp[0]), "y": round2(pp[1]), "pos": [round2(pp[0]), round2(pp[1])],
                        "damage": shown, "dmg": shown, "label": if blocked { "BLOCKED" } else { "" }, "from": [round2(from[0]), round2(from[1])],
                    }));
                    self.emit(json!({"type": "camera_shake", "intensity": if blocked { 1.5 } else { 3.5 }, "duration_ms": 160}));
                    if self.combat.hp <= 0.0 {
                        self.combat.hp = 0.0;
                        self.combat.downed = true;
                        self.emit_toast("warn", format!("The {by} brings you down..."));
                    }
                }
                WildEvent::MonsterSpawned { name, area, .. } => {
                    if is_night_now(minutes) {
                        self.emit_toast("warn", format!("Something moves in the {area}: a {}.", name.to_lowercase()));
                    }
                }
                WildEvent::MonsterKilled { kind, name, pos, loot, .. } => {
                    for (item, qty) in loot {
                        self.pickup_seq += 1;
                        let off = (self.pickup_seq % 3) as f64 * 0.3 - 0.3;
                        self.pickups.push(crate::game::items::GroundPickup { pickup_id: format!("pk{}", self.pickup_seq), x: pos[0] + off, y: pos[1] + 0.2, item_id: Some(item), qty, silver: 0, source: kind.clone(), tick: t });
                    }
                    self.emit_toast("info", format!("The {} falls.", name.to_lowercase()));
                    for title in self.rpg.guild.on_monster_killed(&self.content, &kind) {
                        self.emit_toast("story", format!("Contract ready: {title} (turn in at the guild desk)"));
                    }
                }
                WildEvent::TrapSprung { killed, .. } => {
                    self.emit_toast("info", if killed { "Your snare kills a prowling beast!" } else { "A snare snaps shut on something. It limps off." });
                }
                WildEvent::HunterArrived { name, .. } => {
                    self.emit_toast("warn", format!("Bounty hunter {name} is tracking you along the road!"));
                }
                WildEvent::HunterDemand { id, bounty } => {
                    let name = self.rpg.wilds.hunters.iter().find(|h| h.id == id).map(|h| h.name.clone()).unwrap_or_default();
                    let can_pay = self.player_silver >= bounty;
                    let line = self.rpg.wilds.hunter_demand_line(bounty);
                    self.open_modal(
                        "hunter",
                        format!("{name} blocks the path"),
                        format!("\"{line}\""),
                        None,
                        vec![ModalOption::new("pay", format!("Pay {bounty} silver"), can_pay), ModalOption::new("fight", "Fight", true), ModalOption::new("run", "Run for the road", true)],
                    );
                }
                WildEvent::HunterDown { .. } => {
                    self.rpg.reputation.adjust(-1, "cut down a bounty hunter");
                    self.emit_toast("warn", "The hunter falls. Word will spread.");
                }
                WildEvent::Toast(s) => self.emit_toast("info", s),
            }
        }
    }

    // ------------------------------------------------------------------ per tick: Tier-3
    pub(super) fn rpg_pre_perception(&mut self) {
        let t = self.built.world.tick;
        let minutes = self.minutes();
        let p_pos = self.player_pos();
        let partner = self.rpg.conversation.partner().map(str::to_string);
        let hostile: HashSet<String> = self.combat.hostile_npcs.clone();
        let witnesses: HashSet<String> = self.law.witnesses.keys().cloned().collect();
        let pinned = |n: &str| hostile.contains(n) || partner.as_deref() == Some(n) || witnesses.contains(n);
        let order = self.built.cast.clone();
        let gate_pos = self.rpg.geom.gates.first().map(|g| g.arrive).unwrap_or(self.rpg.geom.spawn);
        let came = self.rpg.tier3.tick(t, minutes, p_pos, gate_pos, &self.built.world, &self.rpg.schedules, &order, &pinned);
        for nid in came {
            self.hydrate_npc(&nid);
        }
        // Offline bodies: frozen (cheap); offsite bodies hidden.
        let block = TimeBlock::from_minutes(minutes);
        for nid in &order {
            let offline = self.rpg.tier3.is_offline(nid);
            let offsite = self.rpg.tier3.is_offsite(nid);
            if let Some(b) = self.built.world.bodies.get_mut(nid) {
                if offline {
                    b.cmd_vx = 0.0;
                    b.cmd_vy = 0.0;
                }
                if offsite {
                    b.active = false;
                }
            }
            if let Some(ag) = self.built.agents.get_mut(nid) {
                if offline {
                    ag.lod_tier = crate::sim::types::LodTier::Tier3;
                }
                ag.activity_kind = self.rpg.schedules.get(nid).map(|s| s.stop_for(block).kind);
            }
        }
    }

    fn hydrate_npc(&mut self, nid: &str) {
        let Some(pos) = self.rpg.tier3.take_hydration(nid) else { return };
        let p = self.built.nav.nearest_walkable(pos);
        if let Some(b) = self.built.world.bodies.get_mut(nid) {
            b.x = p[0];
            b.y = p[1];
            b.vx = 0.0;
            b.vy = 0.0;
            b.cmd_vx = 0.0;
            b.cmd_vy = 0.0;
            if !self.combat.is_npc_down(nid) {
                b.active = true;
            }
        }
        if let Some(ag) = self.built.agents.get_mut(nid) {
            ag.routine_dwell_ticks = 0;
            ag.speaking = false;
            ag.speech_text.clear();
        }
        if let Some(ref mut s1) = self.s1_live {
            s1.forget_npc(nid);
        }
    }

    /// Schedule-driven target for every block (patrols cycle their waypoints; offsite stops walk
    /// to the zone gate first).
    pub(super) fn rpg_forced_target(&self, nid: &str) -> Option<[f64; 2]> {
        let minutes = self.minutes();
        let stop = self.rpg.schedules.get(nid)?.stop_for(TimeBlock::from_minutes(minutes));
        Some(if stop.offsite { self.rpg.geom.gates.first().map(|g| g.arrive).unwrap_or(stop.pos) } else { stop.target_at(minutes, nid) })
    }

    pub(super) fn rpg_v3_extras(&self, nid: &str) -> V3Extras {
        let pos = self.built.world.bodies.get(nid).map(|b| b.pos()).unwrap_or([0.0, 0.0]);
        let minutes = self.minutes();
        V3Extras {
            activity_kind: self.built.agents.get(nid).and_then(|a| a.activity_kind),
            guard_post: self.rpg.geom.nearest_guard_post(pos),
            safe_exit: self.rpg.geom.nearest_safe_exit(pos),
            zone_danger: self.rpg.player_zone.danger(rclock::is_night(minutes)),
            minutes_of_day: rclock::minute_of_day(minutes),
        }
    }

    /// v3 encode for one NPC (gather -> pure encode).
    pub(super) fn encode_v3_for(&mut self, nid: &str) -> ([f32; contract::OBS_DIM_V3], [f32; contract::COND_DIM_V3], (bool, i64)) {
        let ex = self.rpg_v3_extras(nid);
        let ag = &self.built.agents[nid];
        let crisis = crisis_flag(ag, self.built.world.tick);
        let inp = self.obs_v3.gather(ag, &self.built.world, &ex);
        let (o, c) = encode_obs_v3(inp);
        (o, c, crisis)
    }

    /// S1 dual-gate events from this tick's motor step.
    pub(super) fn rpg_on_s1_events(&mut self, events: Vec<(String, bool, bool, Option<&'static str>)>) {
        for (nid, interrupt, initiate, discrete) in events {
            if let Some(a) = discrete {
                match a {
                    "whisper_icon" => self.emit_npc_icon(&nid, "whisper"),
                    "emote_social" => self.emit_npc_icon(&nid, "emote"),
                    "glance_suspicious" => self.emit_npc_icon(&nid, "suspicious"),
                    _ => {}
                }
            }
            if initiate {
                self.rpg.diag.beta_initiates += 1;
                self.rpg.arbiter.note_beta_initiate(&nid);
            }
            if interrupt {
                self.rpg.diag.beta_interrupts += 1;
                // Urgent reflex: cancel current speech, wake S2 (turn-lock aware).
                if let Some(sp) = self.active_speech.get_mut(&nid) {
                    sp.interrupted = true;
                    sp.until_tick = self.built.world.tick;
                }
                let near = dist2d(self.built.world.bodies[&nid].pos(), self.player_pos()) <= 6.0;
                if near || self.rpg.conversation.is_locked_with(&nid) {
                    if let Some(ag) = self.built.agents.get_mut(&nid) {
                        ag.pending_interrupts.push(InterruptEvent {
                            event_type: "learned_interrupt".into(),
                            source_id: None,
                            tick: self.built.world.tick,
                            urgency: 1.0,
                        });
                    }
                    self.request_s2(&nid, WakeReason::BetaInterrupt, "", None, None);
                }
            }
        }
    }

    // ------------------------------------------------------------------ per tick: post
    pub(super) fn rpg_post_tick(&mut self) {
        let t = self.built.world.tick;
        let p_pos = self.player_pos();
        // Player velocity estimate (for player_motion).
        let v = [(p_pos[0] - self.rpg.last_player_pos[0]) / DT, (p_pos[1] - self.rpg.last_player_pos[1]) / DT];
        if v[0].hypot(v[1]) < 15.0 {
            self.rpg.player_vel = [0.8 * self.rpg.player_vel[0] + 0.2 * v[0], 0.8 * self.rpg.player_vel[1] + 0.2 * v[1]];
        }
        self.rpg.last_player_pos = p_pos;

        // Conversation: player walked away (> 4 m) => one S2 wake, then the lock relaxes.
        if let Some(partner) = self.rpg.conversation.partner().map(str::to_string) {
            let d = self.built.world.bodies.get(&partner).map(|b| dist2d(b.pos(), p_pos)).unwrap_or(99.0);
            let d = if self.rpg.player_zone == ZoneType::Wilderness { 99.0 } else { d };
            if self.rpg.conversation.check_left(d, t) {
                self.request_s2(&partner, WakeReason::PlayerLeft, "", None, None);
            }
        }

        if self.rpg.player_zone == ZoneType::TownSafe {
            if t % PICKPOCKET_CHECK_TICKS == 0 {
                self.rpg_npc_pickpockets();
            }
            if t % 15 == 0 {
                self.rpg_reputation_and_recognition();
            }
            if t % crate::rpg::interaction::ARBITER_PERIOD_TICKS == 7 {
                self.rpg_arbiter();
            }
            if t % crate::rpg::barks::IDLE_BARK_PERIOD_TICKS == 11 {
                self.rpg_idle_bark();
            }
            if t % 30 == 3 {
                let block = TimeBlock::from_minutes(self.minutes());
                let active = self.built.world.bodies["player"].active;
                let zid = self.built.zone_id.clone();
                let found = self.rpg.secrets.check_sightings(&zid, &self.built.world, block, active);
                for d in found {
                    self.on_clue_discovered(d);
                }
            }
        }
        if t - self.rpg.last_gossip_tick >= crate::rpg::memory::GOSSIP_PERIOD_TICKS {
            self.rpg.last_gossip_tick = t;
            self.rpg_gossip();
        }
        // Delayed purse discoveries.
        let due: Vec<(i64, i64)> = self.rpg.purse_notices.iter().filter(|(d, _)| *d <= t).cloned().collect();
        self.rpg.purse_notices.retain(|(d, _)| *d > t);
        for (_, amt) in due {
            self.emit_toast("warn", format!("Your purse is lighter than it should be... {amt} silver gone. Someone in the crowd?"));
        }
    }

    fn rpg_gossip(&mut self) {
        let order_owned = self.built.cast.clone();
        let order: Vec<&str> = order_owned.iter().map(String::as_str).collect();
        let tier3 = &self.rpg.tier3;
        let offline = |n: &str| tier3.is_offline(n);
        let events = gossip_tick(&mut self.built.agents, &order, &self.built.world, &offline, self.built.world.tick);
        for ev in events {
            self.rpg.diag.gossip_transfers += 1;
            let crime_about_player = ev.about == "player"
                && matches!(ev.source_tag, CommitmentTag::TheftWitnessed | CommitmentTag::Crime);
            if crime_about_player && ev.credibility >= 0.5 {
                if self.law.is_guard(&ev.listener) && self.law.level > 0 {
                    self.law.guards_know.insert(ev.listener.clone());
                }
                if let Some(ag) = self.built.agents.get_mut(&ev.listener) {
                    let s = ag.beliefs.suspicion.entry("player".into()).or_insert(0.0);
                    *s = (*s + 0.25).min(1.0);
                    ag.adjust_rel("player", -0.08, 0.0, 0.05);
                }
            }
        }
    }

    fn rpg_reputation_and_recognition(&mut self) {
        let spots = self.rpg.geom.posters.clone();
        if self.rpg.reputation.sync_posters(self.law.level, self.law.bounty, &spots) && !self.rpg.reputation.posters.is_empty() {
            self.emit_toast("warn", format!("Bounty posters go up at the gate and the notice board: {} silver.", self.law.bounty));
        }
        if self.law.level <= 0 || self.rpg.reputation.posters.is_empty() {
            return;
        }
        // Guards recognise the poster face ONLY on their own line of sight.
        let pn = self.pn();
        for g in self.law.roster.guards.clone() {
            if self.law.guards_know.contains(&g) || !self.npc_online(&g) {
                continue;
            }
            let sees = self.built.agents.get(&g).is_some_and(|a| self.built.world.can_see(&g, "player", a.fov_deg, a.view_dist));
            if sees {
                self.law.guards_know.insert(g.clone());
                let name = self.npc_name(&g);
                self.remember(&g, CommitmentTag::Crime, "player", format!("I recognised {pn} from the bounty poster"), 0.8);
                self.emit_toast("warn", format!("{name} recognises you from the poster!"));
            }
        }
    }

    fn rpg_arbiter(&mut self) {
        let t = self.built.world.tick;
        let p_pos = self.player_pos();
        let minutes = self.minutes();
        let tavern_hours = TimeBlock::from_minutes(minutes) == TimeBlock::EveningTavern;
        let mut cands = Vec::new();
        for nid in &self.built.cast {
            let nid = nid.as_str();
            if !self.npc_online(nid) {
                continue;
            }
            let Some(ag) = self.built.agents.get(nid) else { continue };
            let pos = self.built.world.bodies[nid].pos();
            let d = dist2d(pos, p_pos);
            if d > crate::rpg::interaction::INITIATE_RANGE_M {
                continue;
            }
            let card = &self.built.cards_by_npc[nid];
            let rel = ag.rel_player();
            cands.push(Candidate {
                npc_id: nid.to_string(),
                dist: d,
                sees_player: ag.beliefs.visible_now.contains("player"),
                trust: rel.trust,
                familiarity: self.s2_worker.exchange_counts.get(nid).copied().unwrap_or(0),
                has_debt: self.rpg.debts.get(nid).is_some_and(|&v| v != 0) || ag.episodic.has_open(CommitmentTag::Debt, "player"),
                at_tavern: self.rpg.geom.at_tavern(pos),
                tavern_hours,
                sociability: card.persona.sociability,
                is_guard: card.arch() == Archetype::Guard,
                knows_wanted: self.law.guards_know.contains(nid) && self.law.level > 0,
                hostile: self.combat.hostile_npcs.contains(nid),
                busy: self.rpg.s2_inflight.contains(nid) || self.law.npc_busy(nid) || self.social.in_convo(nid),
                has_stake: !card.personal_stake.is_empty(),
                gambler: card.has_trait("cheats_at_games") || card.polarity < 0 || card.persona.sociability >= 0.6,
            });
        }
        let v3 = self.s1_live.as_ref().is_some_and(|s| s.version() == S1Version::V3);
        let engaged = self.rpg.conversation.is_engaged()
            || self.rpg.modal.is_some()
            || self.rpg.tavern.active.is_some()
            || self.rpg.typing_until > t;
        if let Some((nid, kind)) = self.rpg.arbiter.pick(t, &cands, v3, engaged)
            && self.request_s2(&nid, WakeReason::Initiation, "", None, Some(kind)) == WakeDecision::Fire {
                self.rpg.conversation.begin_initiated(&nid, t);
            }
    }

    fn rpg_idle_bark(&mut self) {
        let t = self.built.world.tick;
        let p_pos = self.player_pos();
        let partner = self.rpg.conversation.partner().map(str::to_string);
        let near: Vec<&str> = self
            .built
            .cast
            .iter()
            .map(String::as_str)
            .filter(|&n| partner.as_deref() != Some(n) && self.npc_online(n) && !self.rpg.s2_inflight.contains(n))
            .filter(|&n| dist2d(self.built.world.bodies[n].pos(), p_pos) <= 9.0)
            .filter(|&n| !self.active_speech.contains_key(n))
            .collect();
        if near.is_empty() {
            return;
        }
        let nid = near[(t as usize / 60) % near.len()].to_string();
        let group = self.built.cards_by_npc[&nid].social_group.clone();
        let block = TimeBlock::from_minutes(self.minutes()).as_str();
        let pool = self.content.lines.ambient.get(&group).and_then(|m| m.get(block)).cloned().unwrap_or_default();
        if let Some(line) = self.rpg.barks.pick(&nid, &pool) {
            self.emit_ambient_speech(&nid, &line, "bark", None, None, false);
        }
    }

    fn rpg_npc_pickpockets(&mut self) {
        let t = self.built.world.tick;
        if !self.built.world.bodies["player"].active {
            return;
        }
        let p_pos = self.player_pos();
        let crowd = self
            .built
            .cast
            .iter()
            .filter(|n| self.npc_online(n) && dist2d(self.built.world.bodies[n.as_str()].pos(), p_pos) <= crate::rpg::npc_theft::CROWD_RADIUS_M)
            .count() as u32;
        let partner = self.rpg.conversation.partner().map(str::to_string);
        for thief in self.rpg.npc_theft.thieves.clone() {
            if !self.npc_online(&thief) || self.combat.hostile_npcs.contains(&thief) || partner.as_deref() == Some(thief.as_str()) {
                continue;
            }
            let ctx = PickpocketCtx {
                player_pos: p_pos,
                player_facing: self.built.world.bodies["player"].facing,
                player_distracted: partner.is_some() || self.rpg.tavern.active.is_some() || self.rpg.typing_until > t,
                player_drunk: self.rpg.survival.drunk,
                player_silver: self.player_silver,
                crowd_near_player: crowd.saturating_sub(1),
            };
            let tpos = self.built.world.bodies[&thief].pos();
            if let Some(rec) = self.rpg.npc_theft.try_pickpocket(t, &thief, tpos, &ctx) {
                self.execute_npc_theft(&thief, rec.id, rec.silver, rec.noticed);
                break;
            }
        }
    }

    /// Move silver to the thief, leave witnesses + memories, notify per `noticed`.
    fn execute_npc_theft(&mut self, thief: &str, rec_id: u32, silver: i64, noticed: bool) {
        let t = self.built.world.tick;
        let amt = silver.min(self.player_silver).max(0);
        if amt == 0 {
            return;
        }
        self.player_silver -= amt;
        self.rpg.ledger.record_npc_theft(&format!("silver:{amt}"), thief, amt, t);
        let thief_name = self.npc_name(thief);
        let pn = self.pn();
        let order_owned = self.built.cast.clone();
        let order: Vec<&str> = order_owned.iter().map(String::as_str).collect();
        let excluded = |n: &str| n == thief || self.rpg.tier3.is_offline(n) || self.combat.is_npc_down(n);
        let witnesses = crime::vision_witnesses(&self.built.world, &self.built.agents, &order, thief, &excluded);
        self.rpg.npc_theft.set_witnesses(rec_id, witnesses.clone());
        let first = first_name(thief);
        for w in &witnesses {
            self.remember(w, CommitmentTag::TheftWitnessed, thief, format!("I saw {first} lift {amt} silver from {pn}'s purse"), 0.75);
        }
        self.remember(thief, CommitmentTag::TheftCommitted, "player", format!("I lifted {amt} silver from {pn}'s purse"), 0.7);
        if noticed {
            self.emit_toast("warn", format!("You feel a tug at your purse—{thief_name} is right behind you! (-{amt} silver)"));
            self.add_journal("clue", "Pickpocketed", &format!("{thief_name} brushed past you in the crowd and your purse came up {amt} silver short. Press 9 beside them to confront."));
        } else {
            self.rpg.purse_notices.push((t + 600, amt));
        }
    }

    fn on_clue_discovered(&mut self, d: crate::rpg::secrets::Discovery) {
        let name = self.npc_name(&d.npc_id);
        self.add_journal("clue", &format!("Secret: {name}"), &d.text);
        self.emit_toast("story", format!("Clue discovered about {name}! (press V beside them to confront)"));
        if let Some(item) = d.item
            && self.inventory.add(&item, 1) {
                let value = item_def(&item).map(|x| x.base_price).unwrap_or(10);
                let t = self.built.world.tick;
                self.rpg.ledger.record_player_theft(&item, &d.npc_id, value, t);
                let iname = item_def(&item).map(|x| x.name.clone()).unwrap_or_else(|| item.clone());
                self.emit_toast("item", format!("You pocket the {iname} (stolen goods)."));
            }
        self.rpg_sync_contract_inventory();
    }

    // ------------------------------------------------------------------ S2 wake gating
    /// Gate + enqueue a System-2 request (turn lock, coalescing, wake reasons).
    pub(super) fn request_s2(&mut self, nid: &str, reason: WakeReason, prompt: &str, social_verb: Option<(String, i32)>, initiation: Option<InitiationKind>) -> WakeDecision {
        // In flight = requested but the reply has not been applied yet (deterministic, unlike
        // polling the worker thread).
        let in_flight = self.rpg.s2_inflight.contains(nid) || self.s2_worker.is_thinking(nid);
        let decision = self.rpg.conversation.request_wake(nid, reason, in_flight, prompt);
        if decision == WakeDecision::Fire {
            self.rpg.note_wake(reason);
            let forced = matches!(reason, WakeReason::PlayerChat | WakeReason::PlayerAction | WakeReason::Confrontation) || !prompt.is_empty();
            self.enqueue_s2_now(nid, if forced { 0 } else { 1 }, forced, prompt, social_verb, reason, initiation);
        }
        decision
    }

    pub(super) fn compute_affordance_inputs(&self, nid: &str) -> AffordanceInputs {
        let w = &self.built.world;
        let Some(ag) = self.built.agents.get(nid) else { return AffordanceInputs::default() };
        let card = &self.built.cards_by_npc[nid];
        let my_pos = w.bodies.get(nid).map(|b| b.pos()).unwrap_or(ag.home_pos);
        let p_pos = self.player_pos();
        let gate_guard = self.rpg.pending_gate_guard.as_deref() == Some(nid);
        let near_player = dist2d(my_pos, p_pos) <= 4.5;
        let shuttered = ag.stall_id.as_deref().and_then(|s| w.obstacles.get(s)).is_some_and(|o| o.shuttered);
        // Keyholders act on the zone's lockable doors (none in v0.1 content).
        let keyholder_door_open = if card.has_trait("keyholder") {
            w.obstacles.values().find(|o| o.kind == "door").map(|d| d.is_open && !d.locked)
        } else {
            None
        };
        let is_guard = card.arch() == Archetype::Guard;
        let t = w.tick;
        let accused = self.rpg.accused.get(nid).is_some_and(|&at| t - at <= 30 * 120);
        let at_gate_checkpoint = gate_guard && self.rpg.pending_gate.is_some();
        let turn = self.fresh_player_turn(nid);
        let rel = ag.rel_player();
        let guard_has_cause = is_guard && crime::guard_has_cause(ag, self.law.guards_know.contains(nid) && self.law.level > 0, t);
        let in_crisis = ag.beliefs.attacked.as_ref().is_some_and(|a| t - a.tick <= 180)
            || w.bodies.get("player").is_some_and(|b| b.armed)
            || !ag.beliefs.recent_crimes(t, 240).is_empty()
            || self.combat.hostile_npcs.contains(nid);
        let knows_crime = !ag.beliefs.recent_crimes(t, 30 * 600).is_empty()
            || self.rpg.npc_theft.open_theft_by(nid).is_some()
            || ag.beliefs.attacked.as_ref().is_some_and(|a| t - a.tick <= 30 * 600);
        let hostile_turn = turn.is_some_and(|p| p.hostile);
        let player_act = turn.map(|p| p.act);
        let favor_hook = player_act == Some(PlayerAct::FavorRequest)
            || self.rpg.debts.get(nid).is_some_and(|&d| d != 0);
        AffordanceInputs {
            archetype: Some(card.arch()),
            near_player: near_player || at_gate_checkpoint,
            player_visible: ag.beliefs.visible_now.contains("player") || at_gate_checkpoint,
            has_stall: ag.stall_id.is_some(),
            shuttered,
            keyholder_door_open,
            has_reward: w.has_item(nid, "reward:coin_pouch"),
            near_alarm: w.alarms.values().any(|al| dist2d(my_pos, al.pos) <= 4.5),
            is_fence: card.is_black_market_fence,
            brawler: card.has_trait("brawler"),
            guard_has_cause,
            player_has_known_stolen: is_guard
                && self.rpg.ledger.player_stolen_count() > 0
                && (!ag.beliefs.recent_crimes(t, 30 * 600).is_empty() || self.law.guards_know.contains(nid)),
            at_gate_checkpoint,
            gate_should_deny: crime::gate_should_deny(self.law.level, self.rpg.reputation.regional),
            at_tavern: self.rpg.geom.at_tavern(my_pos) && self.rpg.geom.at_tavern(p_pos),
            tavern_game_with_me: self.rpg.tavern.active.as_ref().is_some_and(|g| g.npc_id == nid && g.outcome.is_none()),
            dishonest: card.polarity < 0 || card.has_trait("cheats_at_games"),
            stole_from_player: self.rpg.npc_theft.open_theft_by(nid).is_some(),
            accused_by_player: accused,
            has_hideable: w.inventory.get(nid).is_some_and(|inv| inv.iter().any(|i| i.starts_with("story:"))),
            knows_rumor: ag.episodic.all().any(|e| e.tag.gossip_worthy() || (e.from_gossip && e.source_tag.gossip_worthy())),
            thief_opportunity: false,
            player_act,
            hostile_turn,
            familiar: rel.trust >= FAMILIAR_TRUST,
            favor_hook,
            knows_crime,
            provoked: hostile_turn || in_crisis || guard_has_cause || rel.grudge >= 0.45 || ag.internal.patience < 0.35,
        }
    }

    /// the player's classified line to `nid`, while it still steers the request it triggered.
    pub fn fresh_player_turn(&self, nid: &str) -> Option<PlayerTurn> {
        let t = self.built.world.tick;
        self.rpg.player_turns.get(nid).copied().filter(|p| t - p.tick <= TURN_CUE_TTL_TICKS)
    }

    pub fn live_legal_game_actions(&self, nid: &str) -> Vec<String> {
        let inp = self.compute_affordance_inputs(nid);
        compute_legal_game_actions(&inp, &self.rpg.injection, nid, self.built.world.tick)
    }

    /// Assemble the 4 L3 feedback lines for `nid` (epistemic: appearance only if seen).
    pub(super) fn build_l3_feedback(&self, nid: &str, initiation: Option<InitiationKind>) -> L3Feedback {
        let w = &self.built.world;
        let pb = &w.bodies["player"];
        let pn = self.pn();
        let npc_pos = w.bodies.get(nid).map(|b| b.pos()).unwrap_or([0.0, 0.0]);
        let sees = self.player_visible_to(nid);
        let gate_guard = self.rpg.pending_gate_guard.as_deref() == Some(nid) && self.rpg.pending_gate.is_some();
        let player_motion = Some(player_motion_line(pb.pos(), self.rpg.player_vel, pb.facing, npc_pos, &self.rpg.geom.landmarks));
        let gear = self.inventory.appearance_parts();
        let player_appearance = (sees || gate_guard).then(|| self.rpg.survival.appearance(self.minutes(), pb.armed, &gear));
        let mut ctx: Vec<String> = Vec::new();
        if let Some(turn) = self.fresh_player_turn(nid) {
            let is_merchant = self.built.cards_by_npc.get(nid).is_some_and(|c| c.arch() == Archetype::Merchant);
            let patience = self.built.agents.get(nid).map(|a| a.internal.patience).unwrap_or(1.0);
            let who = self.built.agents.get(nid).map_or("the stranger".to_string(), |a| {
                if crate::sim::prompt::knows_kael(a, &a.episodic.hot_bullets(w.tick)) { pn.clone() } else { "the stranger".to_string() }
            });
            let cue = turn_context_cue(&turn, is_merchant, patience, &who);
            if !cue.is_empty() {
                ctx.push(cue);
            }
        }
        if let Some(c) = self.rpg.tavern.active_context(nid) {
            ctx.push(c);
        }
        if self.rpg.accused.contains_key(nid) {
            if let Some(e) = self.rpg.npc_theft.evidence_against(nid) {
                ctx.push(e);
            } else if self.rpg.secrets.l3_context(nid).is_none() {
                ctx.push(format!("{pn} accuses you of stealing from them, but you took nothing"));
            }
        }
        if let Some(s) = self.rpg.secrets.l3_context(nid) {
            ctx.push(s);
        }
        if let Some(k) = initiation {
            ctx.push(k.context_line());
        }
        if gate_guard {
            ctx.push(format!("{pn} wants in through your gate; public board says wanted_level={} and reputation={}", self.law.level, self.rpg.reputation.regional));
        }
        // Guild membership is a compact L3-only tag, and only inside the guild hall.
        if let Some(g) = self.content.world.guild.as_ref()
            && g.zone == self.built.zone_id
            && (self.rpg.geom.in_building(&g.hall_building, npc_pos) || self.rpg.geom.in_building(&g.hall_building, pb.pos()))
            && let Some(tag) = self.rpg.guild.l3_tag() {
                ctx.push(tag);
            }
        if let Some(m) = self.rpg.modal.as_ref().filter(|m| m.npc_id.as_deref() == Some(nid)) {
            ctx.push(format!("waiting on {pn}'s answer: {}", m.title.to_ascii_lowercase()));
        }
        if self.rpg.ledger.player_stolen_count() > 0 && sees && card_is_guard(&self.built.cards_by_npc, nid) && self.law.guards_know.contains(nid) {
            ctx.push(format!("{pn} is carrying {} stolen item(s)", self.rpg.ledger.player_stolen_count()));
        }
        L3Feedback {
            player_motion,
            player_appearance,
            active_context: (!ctx.is_empty()).then(|| ctx.join("; ")),
            recent_action_result: self.rpg.feedback.get(nid).and_then(|f| f.recent_action_result.clone()),
        }
    }

    /// The exact prompt + live legal list System 2 would receive for `nid` right now
    /// (used by the KV-prefix invariance tests and the F1 inspector).
    pub fn build_s2_prompt(&self, nid: &str, player_prompt: &str) -> Option<(crate::sim::prompt::PromptBlocks, Vec<String>)> {
        let card = self.built.cards_by_npc.get(nid)?;
        let ag = self.built.agents.get(nid)?;
        let t = self.built.world.tick;
        let earshot_ids = self.built.world.within_earshot(nid, 5.5);
        let earshot_names: Vec<String> = earshot_ids
            .iter()
            .filter(|id| id.as_str() != "player")
            .filter_map(|id| self.built.cards_by_npc.get(id).map(|c| c.name.clone()))
            .collect();
        let in_dialogue = self.rpg.conversation.partner() == Some(nid) || !player_prompt.is_empty();
        let story_block = self.s2_story_block(nid, &earshot_ids, in_dialogue, None);
        let legal = self.live_legal_game_actions(nid);
        let feedback = self.build_l3_feedback(nid, None);
        let extras = PromptExtras {
            public_board: Some(self.rpg.reputation.l1_public_board(self.law.level, self.law.bounty)),
            dossier: ag.episodic.hot_bullets(t),
            feedback,
            action_check: None,
        };
        let affordances = self.dialogue_affordances(nid, in_dialogue);
        let recent = self.s2_worker.recent_dialogue.get(nid).cloned().unwrap_or_default();
        let blocks = build_prompt_blocks_ex(
            &self.built.canon,
            card,
            ag,
            &self.built.world,
            &affordances,
            &legal,
            &recent,
            &earshot_names,
            &story_block,
            player_prompt,
            &extras,
        );
        Some((blocks, legal))
    }

    /// Build the prompt with live affordances + L1 public board + L3 feedback and enqueue it.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn enqueue_s2_now(
        &mut self,
        nid: &str,
        priority: i32,
        forced_direct: bool,
        player_prompt: &str,
        social_verb: Option<(String, i32)>,
        reason: WakeReason,
        initiation: Option<InitiationKind>,
    ) {
        let Some(card) = self.built.cards_by_npc.get(nid).cloned() else { return };
        if !self.built.agents.contains_key(nid) {
            return;
        }
        let t = self.built.world.tick;
        let my_pos = self.built.world.bodies[nid].pos();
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
        let in_dialogue = forced_direct || self.rpg.conversation.partner() == Some(nid);
        let social_line = social_verb.as_ref().map(|(v, rung)| format!("[SOCIAL] verb={v} (rung {rung} of 3)"));
        let story_block = self.s2_story_block(nid, &earshot_ids, in_dialogue, social_line);

        let legal_cmds = self.live_legal_game_actions(nid);
        let feedback = self.build_l3_feedback(nid, initiation);
        let affordances = self.dialogue_affordances(nid, in_dialogue);
        let ag = &self.built.agents[nid];
        let recent = self.s2_worker.recent_dialogue.get(nid).cloned().unwrap_or_default();
        let extras = PromptExtras {
            public_board: Some(self.rpg.reputation.l1_public_board(self.law.level, self.law.bounty)),
            dossier: ag.episodic.hot_bullets(t),
            feedback: feedback.clone(),
            action_check: None,
        };
        let prompt = build_prompt_blocks_ex(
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
            &extras,
        );
        let rel = ag.rel_player();
        let was_attacked = ag.beliefs.attacked.as_ref().is_some_and(|a| t - a.tick <= 180);
        let player_armed = self.built.world.bodies["player"].armed;
        let in_crisis = was_attacked || player_armed || !ag.beliefs.recent_crimes(t, 240).is_empty() && card.arch() != Archetype::Guard;
        let presented_item = None;
        let suggested_value = crime::fine_for(self.law.bounty, self.rpg.ledger.player_stolen_value()) as f32;
        let stress = ag.internal.stress;
        let patience = ag.internal.patience;
        {
            let fb = self.rpg.feedback_mut(nid);
            fb.player_motion = feedback.player_motion.clone();
            fb.player_appearance = feedback.player_appearance.clone();
            fb.active_context = feedback.active_context.clone();
        }
        self.rpg.s2_inflight.insert(nid.to_string());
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
            stress,
            patience,
            superior_in_earshot,
            in_crisis,
            player_armed,
            was_attacked,
            player_prompt: player_prompt.to_string(),
            social_verb,
            presented_item,
            overheard_names: earshot_names,
            recent_dialogue: recent,
            wake_reason: reason.as_str().to_string(),
            active_context: feedback.active_context,
            initiation: initiation.map(|k| k.as_str().to_string()),
            heat_level: self.law.level,
            suggested_value,
            hostile_turn: self.fresh_player_turn(nid).is_some_and(|p| p.hostile),
        });
    }

    // ------------------------------------------------------------------ S2 completion
    pub(super) fn apply_s2_completed_rpg(&mut self, done: S2Completed) {
        let t = self.built.world.tick;
        let nid = done.npc_id.clone();
        self.streaming_speech.remove(&nid);
        self.rpg.s2_inflight.remove(&nid);
        if done.talk_without_action.is_some() {
            self.rpg.diag.talk_without_action += 1;
        }
        if done.retried {
            self.rpg.diag.talk_retries += 1;
        }
        self.rpg.diag.anti_loop_retries += done.anti_loop_retries as u64;
        if let (Some(s1), Some(h)) = (&mut self.s1_live, &done.hidden_vec) {
            s1.push_latent(&nid, h, t, None);
        }
        let Some(card) = self.built.cards_by_npc.get(&nid).cloned() else { return };

        // Sanitize speech: no asterisk narration ever reaches the dialogue box.
        let mut packet = done.packet.clone();
        if let Some(raw) = packet.say.clone() {
            let s = sanitize_npc_text(&raw);
            let s = crate::rpg::dialogue::Sanitized { text: s.text.map(|t| trim_runon(&t)), icon: s.icon };
            if s.text.as_deref() != Some(raw.trim()) {
                self.rpg.diag.sanitized_lines += 1;
            }
            if let Some(icon) = s.icon {
                self.emit_npc_icon(&nid, icon);
            }
            packet.say = s.text;
            if packet.say.is_none() {
                packet.mode = "silent".into();
            }
        }
        let say_text = packet.say.clone();
        let stance = packet.stance.clone();

        // Speech-to-Action: re-validate against the LIVE affordances, then execute.
        let live_legal = self.live_legal_game_actions(&nid);
        let raw_cmd = packet.game_action.cmd.clone();
        let mut ga = packet.game_action.clone();
        let canon_cmd = contract::canonical_verb(&raw_cmd).unwrap_or("none");
        if canon_cmd != raw_cmd {
            self.rpg.diag.legacy_aliases += 1;
        }
        ga.cmd = canon_cmd.to_string();
        if ga.cmd != "none" && !live_legal.iter().any(|c| c == &ga.cmd) {
            self.rpg.diag.actions_rejected += 1;
            ga = GameAction::default();
        }
        packet.game_action = ga.clone();

        if let Some(ag) = self.built.agents.get_mut(&nid) {
            ag.last_thought = done.thought.clone();
            ag.last_game_action = ga.clone();
            ag.publish_intent(packet.clone(), t);
            ag.last_s2_tick = t;
            ag.pending_interrupts.clear();
        }
        if done.forced_direct && !done.player_prompt.is_empty() {
            self.s2_worker.record_exchange(&nid, &done.player_prompt, say_text.as_deref());
        }

        if let Some(ref text) = say_text {
            let dur = ((text.len() as f64) * 1.6 + 60.0).clamp(90.0, 210.0) as i64;
            self.active_speech.insert(nid.clone(), ActiveSpeech { text: text.clone(), until_tick: t + dur, interrupted: false });
            let pos = self.built.world.bodies[&nid].pos();
            self.emit(json!({
                "type": "speech",
                "tick": t,
                "npc_id": nid,
                "name": card.name,
                "role_title": card.role_title,
                "archetype": card.archetype,
                "sprite_key": card.sprite_key,
                "portrait_key": card.portrait_key,
                "style": card.speech_style,
                "text": text,
                "thought": done.thought,
                "loud": stance.urgency >= 0.75 || stance.aggression >= 0.65,
                "game_action": {"cmd": ga.cmd, "target": ga.target, "value": ga.value},
                "pos": [round2(pos[0]), round2(pos[1])],
                "ambient": false,
                "tone": "",
                "partner_id": Value::Null,
                "event_id": Value::Null,
                "wake_reason": done.wake_reason,
            }));
            // A witness naming the thief gives the player a lead (information flows only by speech).
            self.learn_from_speech(&nid, text);
        }

        let outcome = self.validate_and_apply_game_action(&nid, &card, &ga, &stance, &done.player_prompt);
        if outcome.applied {
            self.rpg.diag.actions_applied += 1;
            if is_generous_verb(&ga.cmd) {
                self.rpg.injection.note_generous_executed(&nid, t);
            }
            let (intent, s1_action) = verb_motor_intent(&ga.cmd);
            self.built.world.set_action(&nid, s1_action, 45);
            self.emit(json!({"type": "action_result", "npc_id": nid, "cmd": ga.cmd, "text": outcome.result, "motor": {"intent": intent, "s1": s1_action}}));
        }
        self.rpg.feedback_mut(&nid).recent_action_result = outcome.result.clone();

        // Gate verdict resolves once the gate guard has spoken.
        if self.rpg.pending_gate_guard.as_deref() == Some(nid.as_str()) && self.rpg.pending_gate.is_some() && ga.cmd != "deny_town_entry" {
            self.rpg.pending_gate = None;
            self.rpg.pending_gate_guard = None;
        }
        // Turn lock: fire any coalesced trigger now that this turn has landed.
        if let Some((reason, prompt)) = self.rpg.conversation.on_reply(&nid, t) {
            self.request_s2(&nid, reason, &prompt, None, None);
        }
    }

    fn learn_from_speech(&mut self, nid: &str, text: &str) {
        let low = text.to_ascii_lowercase();
        let leads: Vec<String> = self
            .built
            .agents
            .get(nid)
            .map(|a| {
                a.episodic
                    .by_tag(CommitmentTag::TheftWitnessed)
                    .filter(|e| e.about != "player")
                    .map(|e| e.about.clone())
                    .collect()
            })
            .unwrap_or_default();
        for thief in leads {
            if low.contains(&first_name(&thief).to_ascii_lowercase()) && self.rpg.npc_theft.open_theft_by(&thief).is_some_and(|r| !r.suspect_known) {
                self.rpg.npc_theft.learn_suspect(&thief);
                let (w, th) = (self.npc_name(nid), self.npc_name(&thief));
                self.add_journal("clue", "A witness talks", &format!("{w} says {th} lifted silver from your purse."));
                self.emit_toast("story", format!("Lead: {w} saw {th} rob you."));
            }
        }
    }

    // ------------------------------------------------------------------ Speech-to-Action
    /// Validate + execute one canonical `game_action` (all 28 verbs). Mutates world / UI /
    /// inventory / law state and returns the 1-line `recent_action_result` for the next turn.
    pub fn validate_and_apply_game_action(&mut self, nid: &str, card: &crate::sim::canon::CharacterCard, ga: &GameAction, stance: &Stance, player_prompt: &str) -> ActionOutcome {
        let t = self.built.world.tick;
        let name = card.name.clone();
        let pn = self.pn();
        let p_low = player_prompt.to_ascii_lowercase();
        let outcome = match ga.cmd.as_str() {
            "none" => ActionOutcome::none(),
            "open_trade" => {
                let mult = if ga.value <= 0.0 { 1.0 } else { ga.value.clamp(0.75, 1.50) };
                self.open_shop_for(nid, mult);
                ActionOutcome::ok(format!("you opened trade ({mult:.2}x)"))
            }
            "refuse_service" | "close_shop" => {
                let shutter = ga.cmd == "close_shop";
                let stall_id = self.built.agents.get(nid).and_then(|a| a.stall_id.clone()).unwrap_or_default();
                if shutter && !stall_id.is_empty()
                    && let Some(o) = self.built.world.obstacles.get_mut(&stall_id) {
                        o.shuttered = true;
                    }
                if let Some(a) = self.built.agents.get_mut(nid) {
                    a.refused_player = true;
                }
                self.emit(json!({"type": "stall_state", "npc_id": nid, "stall_id": stall_id, "shuttered": shutter, "refused": !shutter, "name": name}));
                ActionOutcome::ok(if shutter { "you shuttered your stall" } else { "you refused service" })
            }
            "unlock_door" | "lock_door" => {
                let open = ga.cmd == "unlock_door";
                let door = self.built.world.obstacles.values().find(|o| o.kind == "door").map(|o| o.obstacle_id.clone());
                match door {
                    Some(id) => {
                        if let Some(d) = self.built.world.obstacles.get_mut(&id) {
                            d.is_open = open;
                            d.locked = !open;
                            d.blocks_movement = !open;
                            d.occludes = !open;
                        }
                        self.built.nav.rebuild(&self.built.world);
                        self.nav_assist.nav = self.built.nav.clone();
                        self.nav_assist.invalidate_paths(None);
                        self.emit(json!({"type": "door_state", "door_id": id, "locked": !open, "is_open": open, "actor_id": nid, "actor_name": name}));
                        ActionOutcome::ok(if open { "you unlocked the door" } else { "you locked the door" })
                    }
                    None => ActionOutcome::rejected("there was no door to work"),
                }
            }
            "give_reward" => {
                let amt = if ga.value > 0.0 { (ga.value.round() as i64).clamp(1, 40) } else { 4 };
                self.player_silver += amt;
                self.remember(nid, CommitmentTag::Gift, "player", format!("I gave {pn} {amt} silver"), 0.6);
                self.emit_toast("coin", format!("{name} pressed +{amt} silver into your hand!"));
                ActionOutcome::ok(format!("you gave {pn} {amt} silver"))
            }
            "offer_favor" => {
                self.inventory.add_token(&format!("Favor: {name}"));
                self.remember(nid, CommitmentTag::Promise, "player", format!("I promised {pn} a favor"), 0.65);
                self.emit_toast("story", format!("{name} owes you a favor."));
                ActionOutcome::ok(format!("you promised {pn} a favor"))
            }
            "lead_player_to" => {
                let ([x, y], label) = self.resolve_place(&ga.target);
                let id = if ga.target.is_empty() { "lead".to_string() } else { ga.target.clone() };
                self.map_pins.retain(|p| p.id != id);
                self.map_pins.push(MapPinRec { id, x, y, label: label.clone(), by: name.clone(), tick: t });
                if let Some(ag) = self.built.agents.get_mut(nid)
                    && let Some(ref mut it) = ag.current_intent {
                        it.intent = "approach".into();
                        it.target_id = None;
                        it.target_pos = Some([x, y]);
                    }
                self.emit_toast("info", format!("{name} leads the way to {label} (marked on your map)."));
                ActionOutcome::ok(format!("you set off leading {pn} to {label}"))
            }
            "report_crime" => {
                let crimes = self
                    .built
                    .agents
                    .get(nid)
                    .map(|a| a.beliefs.recent_crimes(t, 30 * 600).iter().map(|c| (c.crime_type.clone(), c.pos)).collect::<Vec<_>>())
                    .unwrap_or_default();
                if let Some((kind, pos)) = crimes.last().cloned() {
                    self.law.report_crime_witnessed(&kind, pos, &[nid.to_string()], &self.built.world, &self.combat);
                    ActionOutcome::ok(format!("you ran to report {pn} to the Watch"))
                } else {
                    ActionOutcome::rejected("you had nothing concrete to report")
                }
            }
            "call_backup" => {
                let p = self.player_pos();
                if card.arch() == Archetype::Guard {
                    self.law.pending_alarms.push((self.built.world.bodies[nid].pos(), "standoff".into()));
                    self.emit(json!({"type": "acoustic_ring", "tick": t, "x": p[0], "y": p[1], "radius": 12.0, "kind": "whistle", "source_id": nid, "label": format!("{name} whistles for backup")}));
                } else if let Some(post) = self.rpg.geom.nearest_guard_post(p) {
                    self.law.pending_alarms.push((post, "alarm".into()));
                    self.emit(json!({"type": "acoustic_ring", "tick": t, "x": post[0], "y": post[1], "radius": 16.0, "kind": "bell", "source_id": nid, "label": format!("{name} raises the alarm")}));
                }
                ActionOutcome::ok("you called for backup")
            }
            "spread_rumor" => {
                let rumor = self.built.agents.get(nid).and_then(|a| {
                    a.episodic
                        .all()
                        .filter(|e| e.tag.gossip_worthy() || e.from_gossip)
                        .max_by(|x, y| x.salience.total_cmp(&y.salience))
                        .map(|e| (e.text.clone(), e.about.clone()))
                });
                match rumor {
                    Some((text, about)) => {
                        if self.rpg.npc_theft.open_theft_by(&about).is_some() {
                            self.rpg.npc_theft.learn_suspect(&about);
                        }
                        self.add_journal("lead", &format!("Rumor from {name}"), &text);
                        ActionOutcome::ok(format!("you passed {pn} a rumor"))
                    }
                    None => ActionOutcome::rejected("you had no rumor worth passing on"),
                }
            }
            "hide_item" => {
                let item = self.built.world.inventory.get(nid).and_then(|s| s.iter().find(|i| i.starts_with("story:")).cloned());
                match item {
                    Some(i) => {
                        if let Some(inv) = self.built.world.inventory.get_mut(nid) {
                            inv.remove(&i);
                        }
                        self.built.world.give_item(&format!("stash:{nid}"), &i);
                        ActionOutcome::ok(format!("you hid {}", i.trim_start_matches("story:").replace('_', " ")))
                    }
                    None => ActionOutcome::rejected("you had nothing to hide"),
                }
            }
            "draw_weapon" | "aim_warning" | "shove_or_brawl" | "attack_lethal" => {
                if let Some(b) = self.built.world.bodies.get_mut(nid) {
                    b.armed = true;
                }
                let hostile = CombatSystem::should_turn_hostile_from_game_action(&ga.cmd, stance.aggression);
                if hostile {
                    self.combat.make_hostile(nid, &ga.cmd, &mut self.built.world);
                }
                ActionOutcome::ok(match ga.cmd.as_str() {
                    "draw_weapon" => "you drew your weapon".to_string(),
                    "aim_warning" => format!("you levelled your weapon at {pn} in warning"),
                    _ if hostile => format!("you went for {pn}"),
                    _ => format!("you shoved {pn} back"),
                })
            }
            "arrest_player" => {
                let fine = crime::fine_for(self.law.bounty, self.rpg.ledger.player_stolen_value());
                self.open_modal(
                    "arrest",
                    format!("{name} arrests you"),
                    format!("\"You're under arrest. Pay {fine} silver now, or spend the night in the cells.\""),
                    Some(nid),
                    vec![
                        ModalOption::new("pay", format!("Pay {fine} silver"), self.player_silver >= fine),
                        ModalOption::new("jail", "Go quietly (night in the cells)", true),
                        ModalOption::new("resist", "Resist arrest", true),
                    ],
                );
                ActionOutcome::ok(format!("you arrested {pn} (awaiting their answer)"))
            }
            "issue_fine" => {
                let fine = if ga.value >= 1.0 { (ga.value.round() as i64).clamp(crime::MIN_FINE, crime::MAX_FINE) } else { crime::fine_for(self.law.bounty, self.rpg.ledger.player_stolen_value()) };
                let offered = ["silver", "coin", "pay", "bribe", "look the other way", "look away"].iter().any(|k| p_low.contains(k));
                if offered && self.player_silver >= fine {
                    let paid = self.law.pay_fine(fine, &mut self.player_silver, &self.built.world, &mut self.combat);
                    self.rpg.reputation.adjust(1, "paid a fine");
                    self.rpg.reputation.fines_paid += paid;
                    self.remember(nid, CommitmentTag::Debt, "player", format!("{pn} paid me {paid} silver"), 0.5);
                    self.emit_toast("coin", format!("You paid {name} {paid} silver."));
                    ActionOutcome::ok(format!("they paid {paid} silver"))
                } else {
                    self.open_modal(
                        "fine",
                        format!("{name} levies a fine"),
                        format!("\"{fine} silver. Pay up, or it's the cells.\""),
                        Some(nid),
                        vec![
                            ModalOption::new("pay", format!("Pay {fine} silver"), self.player_silver >= fine),
                            ModalOption::new("refuse", "Refuse", true),
                        ],
                    );
                    if let Some(m) = self.rpg.modal.as_mut() {
                        m.body.push_str(&format!(" [fine:{fine}]"));
                    }
                    ActionOutcome::ok(format!("you fined {pn} {fine} silver (awaiting payment)"))
                }
            }
            "confiscate_stolen" => {
                let n = self.confiscate_stolen_goods();
                if n > 0 {
                    self.emit_toast("warn", format!("{name} confiscates {n} stolen item(s)."));
                    ActionOutcome::ok(format!("you confiscated {n} stolen item(s)"))
                } else {
                    ActionOutcome::rejected(format!("you searched {pn} and found nothing stolen"))
                }
            }
            "deny_town_entry" => {
                if self.rpg.pending_gate.is_some() {
                    self.rpg.pending_gate = None;
                    self.rpg.gate_denied_until = t + 30 * 20;
                    let bribe = (self.law.bounty / 2).clamp(4, 30);
                    self.open_modal(
                        "gate",
                        format!("{name} bars the gate"),
                        format!("\"Not with that face on the posters.\" (A {bribe} silver 'gate fee' might change their mind.)"),
                        Some(nid),
                        vec![
                            ModalOption::new("pay", format!("Pay {bribe} silver gate fee"), self.player_silver >= bribe),
                            ModalOption::new("leave", "Turn back to the road", true),
                        ],
                    );
                    ActionOutcome::ok(format!("you refused {pn} entry at the gate"))
                } else {
                    ActionOutcome::rejected(format!("{pn} was not at your gate"))
                }
            }
            "open_black_market" => {
                self.open_black_market(nid);
                ActionOutcome::ok("you opened your black market")
            }
            "invite_tavern_game" => {
                let kind = if p_low.contains("card") {
                    GameKind::Cards
                } else if p_low.contains("drink") {
                    GameKind::Drinking
                } else if p_low.contains("arm") {
                    GameKind::ArmWrestle
                } else {
                    GameKind::Dice
                };
                let wager = (ga.value.round() as i64).clamp(2, 20).max(2);
                self.rpg.pending_invite = Some((nid.to_string(), kind));
                self.open_modal(
                    "invite",
                    format!("{name} invites you to {}", kind.label()),
                    format!("\"{wager} silver a round. You in?\""),
                    Some(nid),
                    vec![
                        ModalOption::new(&format!("accept:{wager}"), format!("Accept ({wager} silver)"), self.player_silver >= wager),
                        ModalOption::new("decline", "Decline", true),
                    ],
                );
                ActionOutcome::ok(format!("you invited {pn} to {} for {wager} silver", kind.label()))
            }
            "place_bet" => match self.rpg.tavern.npc_place_bet(ga.value.round() as i64) {
                Some(v) => {
                    self.refresh_tavern_modal();
                    ActionOutcome::ok(format!("you raised the pot by {v} silver"))
                }
                None => ActionOutcome::rejected("there was no game to bet on"),
            },
            "cheat_in_game" => {
                if self.rpg.tavern.npc_force_cheat() {
                    ActionOutcome::ok("you set up a cheat for the next roll")
                } else {
                    ActionOutcome::rejected("there was no game to cheat in")
                }
            }
            "pickpocket_player" => {
                let amt = self.player_silver.min(4);
                if amt > 0 {
                    let rec = self.rpg.npc_theft.record_camp_steal(t, nid, amt);
                    if let Some(r) = self.rpg.npc_theft.records.iter_mut().find(|r| r.id == rec.id) {
                        r.kind = crate::rpg::npc_theft::TheftKind::Pickpocket;
                        r.clue = None;
                        r.suspect_known = false;
                    }
                    self.execute_npc_theft(nid, rec.id, amt, false);
                    ActionOutcome::ok(format!("you lifted {amt} silver from {pn}"))
                } else {
                    ActionOutcome::rejected(format!("{pn}'s purse was empty"))
                }
            }
            "deny_accusation" => {
                self.rpg.npc_theft.mark_confronted(nid);
                if let Some(a) = self.built.agents.get_mut(nid) {
                    a.adjust_rel("player", -0.1, 0.05, 0.15);
                }
                ActionOutcome::ok(format!("you denied {pn}'s accusation"))
            }
            "return_stolen_item" => {
                let silver = self.rpg.npc_theft.mark_returned(nid);
                let items = self.rpg.ledger.return_to_player(nid);
                if silver > 0 || !items.is_empty() {
                    self.player_silver += silver;
                    for it in items.iter().filter(|i| !i.starts_with("silver:")) {
                        self.inventory.add(it, 1);
                    }
                    self.remember(nid, CommitmentTag::Debt, "player", format!("I had to hand {pn} back {silver} silver"), 0.6);
                    self.emit_toast("coin", format!("{name} hands back {silver} silver."));
                    ActionOutcome::ok(format!("you returned {silver} silver to {pn}"))
                } else {
                    ActionOutcome::rejected(format!("you had nothing of {pn}'s to return"))
                }
            }
            other => ActionOutcome::rejected(format!("unknown action {other}")),
        };
        // Outcome lines reference the protagonist by the content name.
        ActionOutcome { applied: outcome.applied, result: outcome.result }
    }

    /// Resolve a `lead_player_to` target (spot id, tag, building or gate) to a map position.
    fn resolve_place(&self, target: &str) -> ([f64; 2], String) {
        let low = target.to_ascii_lowercase();
        let z = &self.built.zone;
        if let Some(sp) = z.spots.iter().find(|s| s.id == low || s.tags.contains(&low) || (!low.is_empty() && s.label.to_ascii_lowercase().contains(&low))) {
            return (self.built.spot_pos(&sp.id).unwrap_or(sp.pos), sp.label.clone());
        }
        if let Some(b) = z.buildings.iter().find(|b| b.id == low || b.label.to_ascii_lowercase().contains(&low)) {
            return ([(b.rect[0] + b.rect[2]) * 0.5, b.rect[1] - 0.6], b.label.clone());
        }
        let g = self.rpg.geom.nearest_gate(self.player_pos());
        g.map(|g| (g.arrive, g.label.clone())).unwrap_or((z.spawn, z.name.clone()))
    }

    fn confiscate_stolen_goods(&mut self) -> usize {
        let back = self.rpg.ledger.confiscate_all_from_player();
        for (item, owner) in &back {
            self.inventory.remove(item, 1);
            if let Some(owner) = owner {
                if let Some(sid) = self.built.agents.get(owner).and_then(|a| a.stall_id.clone())
                    && let Some(o) = self.built.world.obstacles.get_mut(&sid) {
                        o.goods += 1;
                    }
                if let Some(a) = self.built.agents.get_mut(owner) {
                    a.adjust_rel("player", 0.05, 0.0, -0.05);
                }
            }
        }
        back.len()
    }

    fn open_black_market(&mut self, nid: &str) {
        let card = self.built.cards_by_npc[nid].clone();
        let t = self.built.world.tick;
        self.rpg.black_market_open = Some(nid.to_string());
        self.rpg.shop_open = None;
        let wares: Vec<Value> = fence_wares_for_npc(&self.content, nid).iter().map(|w| ware_to_wire(w, 1.0)).collect();
        let mut seen = HashSet::new();
        let sell: Vec<Value> = self
            .rpg
            .ledger
            .player_stolen()
            .filter(|r| seen.insert(r.item_id.clone()))
            .map(|r| {
                let d = item_def(&r.item_id);
                json!({"id": r.item_id, "name": d.map(|x| x.name.as_str()).unwrap_or(&r.item_id), "icon": d.map(|x| x.icon.as_str()).unwrap_or(&r.item_id), "kind": "stolen", "base_price": r.value, "price": ((r.value as f64) * crate::rpg::items::FENCE_RATE).round().max(1.0) as i64, "desc": "Stolen — the fence pays six on the ten."})
            })
            .collect();
        self.emit(json!({
            "type": "trade_open", "npc_id": nid, "merchant_name": card.name, "role_title": format!("{} (black market)", card.role_title),
            "sprite_key": card.sprite_key, "portrait_key": card.portrait_key, "price_mult": 1.0, "wares": wares, "sell": sell, "tick": t, "black_market": true,
        }));
    }

    /// Legitimate goods a shop will buy back: unstolen, sellable, never the player's only equipped piece.
    fn sellable_wire_for_shop(&self, npc_id: &str) -> Vec<Value> {
        let mut out: Vec<(String, Value)> = Vec::new();
        for (iid, &qty) in &self.inventory.counts {
            let Some(def) = item_def(iid) else { continue };
            if !def.is_sellable() {
                continue;
            }
            let stolen = self.rpg.ledger.player_stolen().filter(|r| r.item_id == *iid).count() as i32;
            let legit_qty = qty - stolen;
            if legit_qty <= 0 {
                continue;
            }
            let equipped = [&self.inventory.equipped, &self.inventory.shield, &self.inventory.cloak].iter().any(|e| e.as_deref() == Some(iid.as_str()));
            if equipped && legit_qty <= 1 {
                continue;
            }
            let price = shop_buy_price(npc_id, def);
            out.push((
                format!("{}\u{0}{}", def.name, iid),
                json!({"id": iid, "name": def.name, "icon": def.icon, "kind": def.kind, "base_price": def.base_price, "price": price, "desc": def.desc}),
            ));
        }
        out.sort_by(|a, b| a.0.cmp(&b.0));
        out.into_iter().map(|x| x.1).collect()
    }

    /// Open (or refresh) a legitimate merchant's shop window.
    fn open_shop_for(&mut self, nid: &str, mult: f32) {
        let Some(card) = self.built.cards_by_npc.get(nid).cloned() else { return };
        let t = self.built.world.tick;
        self.rpg.shop_open = Some(nid.to_string());
        self.rpg.black_market_open = None;
        self.trade_mults.insert(nid.to_string(), mult);
        let wares: Vec<Value> = crate::game::world_builder::wares_for_npc(&self.content, nid).iter().map(|w| ware_to_wire(w, mult)).collect();
        let sell = self.sellable_wire_for_shop(nid);
        self.emit(json!({
            "type": "trade_open", "npc_id": nid, "merchant_name": card.name, "role_title": card.role_title,
            "sprite_key": card.sprite_key, "portrait_key": card.portrait_key, "price_mult": mult, "wares": wares, "sell": sell, "tick": t, "black_market": false,
        }));
    }

    /// Direct trade (no dialogue round-trip): the nearest merchant within 4.5 m opens shop.
    pub(super) fn cmd_trade(&mut self, hint: Option<&str>) {
        let p = self.player_pos();
        let is_merchant = |e: &Self, n: &str| {
            e.built.agents.get(n).is_some_and(|a| a.archetype == Archetype::Merchant)
                && e.built.world.bodies.get(n).is_some_and(|b| b.active && dist2d(b.pos(), p) <= 4.5)
                && !e.combat.is_npc_down(n)
        };
        let mut pick: Option<String> = hint.filter(|h| is_merchant(self, h)).map(str::to_string);
        if pick.is_none() {
            let mut best: Option<(f64, String)> = None;
            for nid in &self.built.cast {
                if !is_merchant(self, nid) {
                    continue;
                }
                let d = dist2d(self.built.world.bodies[nid].pos(), p);
                if best.as_ref().is_none_or(|b| d < b.0) {
                    best = Some((d, nid.clone()));
                }
            }
            pick = best.map(|b| b.1);
        }
        let Some(nid) = pick else {
            self.emit_toast("warn", "Stand near a merchant to trade.");
            return;
        };
        let ag = &self.built.agents[&nid];
        let shuttered = ag.stall_id.as_deref().and_then(|sid| self.built.world.obstacles.get(sid)).is_some_and(|o| o.shuttered);
        if shuttered || ag.refused_player {
            let name = self.npc_name(&nid);
            self.emit_toast("warn", format!("{name} won't trade with you."));
            return;
        }
        let mult = self.trade_mults.get(&nid).copied().unwrap_or(1.0);
        self.open_shop_for(&nid, mult);
    }

    fn refresh_tavern_modal(&mut self) {
        let Some(g) = self.rpg.tavern.active.as_ref() else { return };
        let title = format!("{} with {}", g.kind.label(), g.npc_name);
        let body = format!("Pot: {} silver  |  {}", g.pot, g.log.iter().rev().take(3).rev().cloned().collect::<Vec<_>>().join("  /  "));
        let npc = g.npc_id.clone();
        let opts = self.rpg.tavern.options().into_iter().map(|(id, l)| ModalOption::new(id, l, true)).collect();
        self.open_modal("tavern", title, body, Some(&npc), opts);
    }

    // ------------------------------------------------------------------ zone travel




    /// `O` at a gate: travel along the gate graph. Entering a town while wanted stops you at its
    /// gate guard, who may deny entry (`deny_town_entry`) and bounce you back to the road.
    pub(super) fn cmd_travel(&mut self) {
        let t = self.built.world.tick;
        let p = self.player_pos();
        let Some(gate) = self.rpg.geom.gate_at(p).cloned() else {
            let hint = self.rpg.geom.nearest_gate(p).map(|g| g.label.clone()).unwrap_or_else(|| "a gate".into());
            self.emit_toast("warn", format!("Walk to a gate to travel ({hint})."));
            return;
        };
        if gate.to_zone.is_empty() {
            return;
        }
        if t < self.rpg.gate_denied_until {
            self.emit_toast("warn", "The gate guard just turned you away. Give it a moment, or pay.");
            return;
        }
        let arrive = self.content.zone(&gate.to_zone).and_then(|z| z.gate(&gate.to_gate)).map(|g| (g.arrive, g.pos));
        let (arrive_pos, gate_pos) = arrive.unwrap_or(([0.0, 0.0], [0.0, 0.0]));
        let facing = (arrive_pos[1] - gate_pos[1]).atan2(arrive_pos[0] - gate_pos[0]);
        let from = self.built.zone.name.clone();
        if !self.switch_zone(&gate.to_zone, arrive.map(|a| a.0), facing) {
            return;
        }
        let to = self.built.zone.name.clone();
        self.emit_toast("info", format!("You leave {from} for {to}."));
        // Wanted? The gate guard on the other side checks you.
        let to_gate = gate.to_gate.clone();
        let guard = self.rpg.geom.gate(&to_gate).and_then(|g| g.guard_npc.clone());
        if self.rpg.player_zone == ZoneType::TownSafe
            && let Some(g) = guard
            && !self.combat.is_npc_down(&g)
            && !self.combat.hostile_npcs.contains(&g)
            && self.built.world.bodies.get(&g).is_some_and(|b| b.active && dist2d(b.pos(), self.player_pos()) <= 8.0)
            && crime::gate_should_deny(self.law.level, self.rpg.reputation.regional)
        {
            self.rpg.pending_gate = Some(t);
            self.rpg.pending_gate_guard = Some(g.clone());
            self.emit_toast("warn", format!("{} eyes you from the gate...", self.npc_name(&g)));
            self.request_s2(&g, WakeReason::PlayerAction, "Let me through, I need to get into town.", None, None);
        }
    }

    /// Bounced at a town gate: back out to the road on the other side.
    fn bounce_from_gate(&mut self) {
        let p = self.player_pos();
        if let Some(g) = self.rpg.geom.nearest_gate(p).cloned() {
            let arrive = self.content.zone(&g.to_zone).and_then(|z| z.gate(&g.to_gate)).map(|x| x.arrive);
            self.switch_zone(&g.to_zone, arrive, 0.0);
        }
        self.rpg.pending_gate = None;
        self.rpg.pending_gate_guard = None;
    }

    // ------------------------------------------------------------------ RPG commands
    pub(super) fn handle_rpg_command(&mut self, cmd_type: &str, msg: &Value) -> bool {
        let s = |k: &str| msg.get(k).and_then(|v| v.as_str()).unwrap_or("").to_string();
        match cmd_type {
            "steal" => self.cmd_steal(msg.get("target_npc_id").and_then(|v| v.as_str())),
            "guild" => self.cmd_guild(),
            "guild_tracker" => {
                self.rpg.guild.tracker_visible = !self.rpg.guild.tracker_visible;
            }
            "gather" => {
                if !self.rpg_try_gather() {
                    self.emit_toast("info", "Nothing to gather within reach.");
                }
            }
            "travel" => self.cmd_travel(),
            "sleep" => self.cmd_sleep(),
            "survival_menu" => self.cmd_survival_menu(),
            "camp_menu" => self.cmd_camp_menu(),
            "tavern_menu" => self.cmd_tavern_menu(),
            "confront" => self.cmd_confront(msg.get("target_npc_id").and_then(|v| v.as_str())),
            "search" => self.cmd_search(),
            "eat" => self.cmd_eat(&s("item_id")),
            "sell_item" => self.cmd_sell_item(&s("npc_id"), &s("item_id")),
            "rpg_option" => self.cmd_rpg_option(msg.get("modal_id").and_then(|v| v.as_u64()).unwrap_or(0), &s("option")),
            "camp" => self.cmd_camp(&s("action")),
            "tavern_start" => {
                let kind = GameKind::parse(&s("game")).unwrap_or(GameKind::Dice);
                let wager = msg.get("wager").and_then(|v| v.as_i64()).unwrap_or(5);
                self.cmd_tavern_start(kind, wager, msg.get("target_npc_id").and_then(|v| v.as_str()));
            }
            "tavern_move" => self.cmd_tavern_move(&s("move")),
            _ => return false,
        }
        true
    }

    fn cmd_steal(&mut self, hint: Option<&str>) {
        if self.rpg.player_zone != ZoneType::TownSafe {
            self.emit_toast("warn", "Nothing worth stealing out here.");
            return;
        }
        let t = self.built.world.tick;
        let p_pos = self.player_pos();
        let pn = self.pn();
        let order_owned = self.built.cast.clone();
        let order: Vec<&str> = order_owned.iter().map(String::as_str).collect();
        if let Some((stall_id, owner, _goods)) = crime::stall_in_reach(&self.built.world, p_pos) {
            let wares = crate::game::world_builder::wares_for_npc(&self.content, &owner);
            let Some(w) = wares.get((t as usize / 7) % wares.len().max(1)) else {
                self.emit_toast("info", "The stall is bare.");
                return;
            };
            let ware = (w.id.as_str(), w.base_price);
            if let Some(o) = self.built.world.obstacles.get_mut(&stall_id) {
                o.goods -= 1;
            }
            self.inventory.add(ware.0, 1);
            self.rpg.ledger.record_player_theft(ware.0, &owner, ware.1, t);
            let excluded = |n: &str| self.rpg.tier3.is_offline(n) || self.combat.is_npc_down(n);
            let witnesses = crime::vision_witnesses(&self.built.world, &self.built.agents, &order, "player", &excluded);
            let iname = item_def(ware.0).map(|d| d.name.clone()).unwrap_or_else(|| ware.0.to_string());
            let outcome = TheftOutcome {
                item_id: ware.0.to_string(),
                victim: owner.clone(),
                victim_saw: witnesses.contains(&owner),
                witnesses: witnesses.clone(),
                silver: ware.1,
            };
            let vname = self.npc_name(&owner);
            crime::apply_theft_witnessing(&mut self.built.agents, &self.built.world, &outcome, &vname, &format!("a {iname}"));
            if witnesses.is_empty() {
                self.emit_toast("item", format!("You swipe a {iname} from {vname}'s stall. Nobody saw."));
            } else {
                self.law.report_crime_witnessed("petty_theft", p_pos, &witnesses, &self.built.world, &self.combat);
                self.rpg.reputation.adjust(-1, "seen stealing");
                self.emit_toast("warn", format!("You swipe a {iname}—but {} saw you!", witnesses.len()));
                self.wake_partner_for_action(&format!("{pn} just stole from a stall"), &witnesses);
            }
            return;
        }
        let Some(victim) = self.nearest_npc(hint, crime::PICKPOCKET_NPC_RANGE_M) else {
            self.emit_toast("warn", "Nothing within reach to steal (stand at a stall or behind someone).");
            return;
        };
        let vb = &self.built.world.bodies[&victim];
        let behind = {
            let ang = (p_pos[1] - vb.y).atan2(p_pos[0] - vb.x);
            crate::sim::types::wrap_angle(ang - vb.facing).abs() > 1.9
        };
        let p_success = if behind { 0.65 } else { 0.2 };
        let success = self.rpg.rng.chance(p_success);
        let excluded = |n: &str| self.rpg.tier3.is_offline(n) || self.combat.is_npc_down(n);
        let mut witnesses = crime::vision_witnesses(&self.built.world, &self.built.agents, &order, "player", &excluded);
        if !success && !witnesses.contains(&victim) {
            witnesses.push(victim.clone());
        }
        let vname = self.npc_name(&victim);
        if success {
            let amt = self.rpg.rng.range_i64(2, 6);
            self.player_silver += amt;
            self.rpg.ledger.record_player_theft("silver_coins", &victim, amt, t);
            if let Some(r) = self.rpg.ledger.records.last_mut() {
                r.holder = crate::rpg::items::Holder::Sold; // coins are spent, not carried as goods
            }
            self.emit_toast("coin", format!("You lift {amt} silver from {vname}'s purse{}.", if witnesses.is_empty() { "" } else { " — someone saw!" }));
        } else {
            self.emit_toast("warn", format!("{vname} catches your hand in their purse!"));
        }
        if !witnesses.is_empty() {
            let outcome = TheftOutcome { item_id: "silver".into(), victim: victim.clone(), victim_saw: witnesses.contains(&victim), witnesses: witnesses.clone(), silver: 0 };
            crime::apply_theft_witnessing(&mut self.built.agents, &self.built.world, &outcome, &vname, "coins");
            self.law.report_crime_witnessed("petty_theft", p_pos, &witnesses, &self.built.world, &self.combat);
            self.rpg.reputation.adjust(-1, "caught pickpocketing");
            if witnesses.contains(&victim) {
                self.rpg.conversation.begin(&victim, t);
                self.request_s2(&victim, WakeReason::PlayerAction, "", None, None);
            }
        }
    }

    /// Player physical/RPG action wakes the conversation partner if they saw it.
    fn wake_partner_for_action(&mut self, what: &str, witnesses: &[String]) {
        if let Some(p) = self.rpg.conversation.partner().map(str::to_string)
            && witnesses.contains(&p) {
                self.rpg.feedback_mut(&p).active_context = Some(what.to_string());
                self.request_s2(&p, WakeReason::PlayerAction, "", None, None);
            }
    }

    fn cmd_confront(&mut self, hint: Option<&str>) {
        let Some(nid) = self.nearest_npc(hint, 3.2) else {
            self.emit_toast("warn", "Get closer to the person you want to confront.");
            return;
        };
        let t = self.built.world.tick;
        self.rpg.accused.insert(nid.clone(), t);
        self.rpg.npc_theft.mark_confronted(&nid);
        if self.rpg.secrets.secret_known_by_player(&nid) {
            self.rpg.secrets.confronted.insert(nid.clone());
        }
        let has_evidence = self.rpg.npc_theft.evidence_against(&nid).is_some() || self.rpg.secrets.secret_known_by_player(&nid);
        let line = if has_evidence { "I know what you did. Don't lie to me." } else { "Did you take something of mine?" };
        self.note_player_engaged(&nid);
        self.rpg.conversation.begin(&nid, t);
        self.request_s2(&nid, WakeReason::Confrontation, line, None, None);
    }

    fn cmd_search(&mut self) {
        if self.rpg.player_zone != ZoneType::TownSafe {
            self.emit_toast("info", "Only roots and stones here.");
            return;
        }
        let zid = self.built.zone_id.clone();
        match self.rpg.secrets.search(&zid, self.player_pos()) {
            Some(d) => self.on_clue_discovered(d),
            None => self.emit_toast("info", "You search around but find nothing unusual."),
        }
    }

    fn cmd_eat(&mut self, item_id: &str) {
        if !self.inventory.has(item_id, 1) {
            return;
        }
        let Some(def) = item_def(item_id).filter(|d| d.is_consumable()) else {
            self.emit_toast("warn", "You can't eat that.");
            return;
        };
        self.combat.use_consumable(def, &mut self.built.world);
        self.inventory.remove(item_id, 1);
        if let Some(line) = self.rpg.survival.consume(item_id) {
            self.emit_toast("item", format!("You {line}."));
            if self.rpg.modal.as_ref().is_some_and(|m| m.kind == "survival") {
                self.cmd_survival_menu();
            }
        } else {
            self.emit_toast("warn", "You can't eat that.");
        }
    }

    fn cmd_sell_item(&mut self, npc_id: &str, item_id: &str) {
        let fence = self.rpg.black_market_open.as_deref() == Some(npc_id);
        let shop = self.rpg.shop_open.as_deref() == Some(npc_id);
        if !fence && !shop {
            return;
        }
        if !self.built.world.bodies.contains_key(npc_id) {
            return;
        }
        if dist2d(self.built.world.bodies[npc_id].pos(), self.player_pos()) > 4.5 {
            self.emit_toast("warn", if fence { "The fence won't shout prices across the square." } else { "Step up to the counter to sell." });
            return;
        }
        let pn = self.pn();
        if fence {
            match self.rpg.ledger.sell_to_fence(item_id, npc_id) {
                Some(price) => {
                    self.inventory.remove(item_id, 1);
                    self.player_silver += price;
                    self.remember(npc_id, CommitmentTag::Plain, "player", format!("I bought hot goods off {pn} for {price} silver"), 0.5);
                    self.emit_toast("coin", format!("The fence pays {price} silver, no questions asked."));
                    self.open_black_market(npc_id);
                }
                None => self.emit_toast("warn", "That isn't stolen. Sell it at a shop."),
            }
            return;
        }
        let Some(def) = item_def(item_id).filter(|d| d.is_sellable()) else {
            self.emit_toast("warn", "The merchant has no use for that.");
            return;
        };
        let qty = self.inventory.count(item_id);
        if qty <= 0 {
            return;
        }
        let stolen = self.rpg.ledger.player_stolen().filter(|r| r.item_id == item_id).count() as i32;
        let legit_qty = qty - stolen;
        if legit_qty <= 0 {
            self.emit_toast("warn", "This merchant won't touch stolen goods. Find a fence.");
            return;
        }
        let equipped = [&self.inventory.equipped, &self.inventory.shield, &self.inventory.cloak].iter().any(|e| e.as_deref() == Some(item_id));
        if equipped && legit_qty <= 1 {
            self.emit_toast("warn", format!("You can't sell the {} you're using.", def.name.to_lowercase()));
            return;
        }
        let price = shop_buy_price(npc_id, def);
        self.inventory.remove(item_id, 1);
        self.player_silver += price;
        if let Some(ag) = self.built.agents.get_mut(npc_id) {
            ag.adjust_rel("player", 0.03, 0.0, -0.02);
        }
        self.emit_toast("coin", format!("Sold {} for {price} silver.", def.name));
        self.rpg_sync_contract_inventory();
        let mult = self.trade_mults.get(npc_id).copied().unwrap_or(1.0);
        self.open_shop_for(npc_id, mult);
    }

    fn sleep_place(&self) -> Result<SleepPlace, String> {
        let p = self.player_pos();
        let minutes = self.minutes();
        match self.rpg.player_zone {
            ZoneType::Wilderness => Ok(if self.rpg.wilds.near_tent() { SleepPlace::Tent } else { SleepPlace::Outdoors }),
            ZoneType::TownSafe => {
                if self.rpg.survival.has_inn_room(minutes) && self.rpg.geom.at_inn(p) {
                    Ok(SleepPlace::Inn)
                } else if self.rpg.survival.house_owned && self.rpg.geom.at_cottage(p) && self.rpg.owned_cottage_zone.as_deref() == Some(self.built.zone_id.as_str()) {
                    Ok(SleepPlace::House)
                } else {
                    let inn = self.rpg.geom.inn.as_ref().map(|i| i.label.clone()).unwrap_or_else(|| "the inn".into());
                    Err(format!("The watch moves sleepers along. Rent a room at the {inn} (V) or buy a cottage."))
                }
            }
        }
    }

    pub fn cmd_sleep(&mut self) {
        let place = match self.sleep_place() {
            Ok(p) => p,
            Err(e) => {
                self.emit_toast("warn", e);
                return;
            }
        };
        if self.combat.hostile_npcs.iter().any(|n| !self.combat.is_npc_down(n)) || !self.rpg.wilds.hunters.is_empty() {
            self.emit_toast("warn", "You can't sleep with enemies hunting you.");
            return;
        }
        let t = self.built.world.tick;
        let start = self.minutes();
        let mut hours = rclock::minutes_until_wake(start) / 60.0;
        let mut report_lines: Vec<String> = Vec::new();
        if self.rpg.player_zone == ZoneType::Wilderness {
            let thief = self.rpg.npc_theft.thieves.first().cloned();
            let rep = self.rpg.wilds.simulate_night(start, hours, place == SleepPlace::Tent, thief.as_deref().map(|th| (th, self.player_silver)));
            hours = rep.hours;
            if rep.damage > 0.0 {
                self.combat.hp = (self.combat.hp - rep.damage).max(5.0);
                report_lines.push(format!("Beasts reached your camp {} time(s) (-{} HP).", rep.attacks, rep.damage.round()));
            }
            if rep.trap_kills > 0 {
                report_lines.push(format!("Your snares caught {} prowler(s).", rep.trap_kills));
            }
            if rep.woke_early {
                report_lines.push("You woke early to snarling in the dark.".into());
            }
            if let Some((th, amt)) = rep.camp_stolen {
                let amt = amt.min(self.player_silver);
                if amt > 0 {
                    let rec = self.rpg.npc_theft.record_camp_steal(t, &th, amt);
                    self.player_silver -= amt;
                    self.rpg.ledger.record_npc_theft(&format!("silver:{amt}"), &th, amt, t);
                    let pn = self.pn();
                    self.remember(&th, CommitmentTag::TheftCommitted, "player", format!("I crept into {pn}'s camp and took {amt} silver"), 0.7);
                    let clue = rec.clue.unwrap_or_default();
                    report_lines.push(format!("Your purse is {amt} silver lighter. You find {clue}."));
                    self.add_journal("clue", "Camp robbed", &format!("Someone took {amt} silver while you slept. Evidence: {clue}."));
                }
            }
        }
        let minutes = hours * 60.0;
        self.living.clock.skip_minutes(minutes, t);
        let after = self.minutes();
        self.rpg.survival.sleep(hours, place, after);
        if place == SleepPlace::Inn {
            self.rpg.survival.inn_room_until = None;
        }
        self.rpg.conversation.end();
        self.close_modal();
        // Tier-3 hydration: every NPC jumps to its scheduled stop for the new time.
        self.hydrate_after_skip();
        if let Some(ref mut s1) = self.s1_live {
            s1.reset();
        }
        self.obs_encoder.reset();
        self.obs_v3.reset();
        self.rpg_on_clock();
        let summary = format!(
            "You slept {:.0}h ({}) and wake at {}.{}",
            hours,
            place.as_str(),
            self.living.clock.hhmm(),
            if report_lines.is_empty() { String::new() } else { format!(" {}", report_lines.join(" ")) }
        );
        self.open_modal("sleep", "You wake", summary.clone(), None, vec![ModalOption::new("ok", "Get up", true)]);
        self.emit_toast("info", summary);
    }

    pub(super) fn cmd_survival_menu(&mut self) {
        let p = self.player_pos();
        let minutes = self.minutes();
        let mut opts: Vec<ModalOption> = Vec::new();
        for id in self.inventory.order.clone() {
            let Some(d) = item_def(&id).filter(|d| d.is_consumable()) else { continue };
            let n = self.inventory.count(&id);
            let verb = if d.thirst < d.hunger { "Drink" } else { "Eat" };
            opts.push(ModalOption::new(&format!("eat:{id}"), format!("{verb} {} (x{n})", d.name), true));
        }
        let town = self.rpg.player_zone == ZoneType::TownSafe;
        let has_cookable = self.cookable_item().is_some();
        opts.push(ModalOption::new("cook", "Cook raw food", self.can_cook_here() && has_cookable));
        if town {
            if let Some(inn) = self.rpg.geom.inn.clone().filter(|i| dist2d(i.pos, p) <= crate::rpg::zones::SPOT_REACH_M + 0.8) {
                opts.push(ModalOption::new("rent", format!("Rent a room ({} silver)", inn.price), !self.rpg.survival.has_inn_room(minutes) && self.player_silver >= inn.price));
                opts.push(ModalOption::new("water", "Buy fresh water (1 silver)", self.player_silver >= 1));
            }
            if let Some(c) = self.rpg.geom.cottage.clone().filter(|_| self.rpg.geom.at_cottage(p))
                && !self.rpg.survival.house_owned {
                    opts.push(ModalOption::new("buy_house", format!("Buy the {} ({} silver)", c.label, c.price), self.player_silver >= c.price));
                }
        }
        for id in self.inventory.order.clone() {
            let Some(d) = item_def(&id) else { continue };
            let worn = [&self.inventory.equipped, &self.inventory.shield, &self.inventory.cloak].iter().any(|s| s.as_deref() == Some(id.as_str()));
            if (d.is_cloak() || d.is_weapon() || d.is_shield()) && !worn {
                opts.push(ModalOption::new(&format!("equip:{id}"), format!("Change gear: {}", d.name), true));
            }
        }
        opts.push(ModalOption::new("sleep", "Sleep here", self.sleep_place().is_ok()));
        opts.push(ModalOption::new("close", "Close", true));
        let s = &self.rpg.survival;
        let gear = self.inventory.appearance_parts();
        let body = format!(
            "Hunger {:.0} · Thirst {:.0} · Fatigue {:.0} · Drunk {:.0}  -  you look: {}",
            s.hunger,
            s.thirst,
            s.fatigue,
            s.drunk,
            s.appearance(minutes, self.built.world.bodies["player"].armed, &gear)
        );
        self.open_modal("survival", "Daily life", body, None, opts);
    }

    fn can_cook_here(&self) -> bool {
        let p = self.player_pos();
        match self.rpg.player_zone {
            ZoneType::Wilderness => self.rpg.wilds.near_campfire(self.minutes()),
            ZoneType::TownSafe => self.rpg.geom.at_tavern(p) || self.rpg.geom.at_inn(p) || (self.rpg.survival.house_owned && self.rpg.geom.at_cottage(p)),
        }
    }

    fn cookable_item(&self) -> Option<String> {
        self.inventory.order.iter().find(|id| item_def(id).is_some_and(|d| d.cook_into.is_some())).cloned()
    }

    fn fuel_item(&self) -> Option<String> {
        self.inventory.order.iter().find(|id| item_def(id).is_some_and(|d| d.camp_fuel)).cloned()
    }

    pub(super) fn cmd_camp_menu(&mut self) {
        if self.rpg.player_zone != ZoneType::Wilderness {
            self.emit_toast("warn", "Camping is only allowed out in the wilderness (walk to a gate, O).");
            return;
        }
        let minutes = self.minutes();
        let fuel = self.fuel_item();
        let opts = vec![
            ModalOption::new("tent", "Pitch tent (tent kit)", self.inventory.has("tent_kit", 1) && self.rpg.wilds.camp.tent.is_none()),
            ModalOption::new("campfire", "Build campfire (firewood / timber)", fuel.is_some()),
            ModalOption::new("trap", "Set snare (iron snare)", self.inventory.has("snare_trap", 1)),
            ModalOption::new("cook", "Cook raw food at the fire", self.rpg.wilds.near_campfire(minutes) && self.cookable_item().is_some()),
            ModalOption::new("sleep", if self.rpg.wilds.near_tent() { "Sleep in the tent" } else { "Sleep rough (risky)" }, true),
            ModalOption::new("close", "Close", true),
        ];
        let area = self.rpg.wilds.cfg.area_label(self.player_pos());
        let body = format!(
            "{area}. Firelight and smell draw night predators; snares bite anything that steps close. {}",
            if self.rpg.wilds.camp.fire_lit(minutes) { "Your fire is burning." } else { "No fire lit." }
        );
        self.open_modal("camp", "Make camp", body, None, opts);
    }

    fn cmd_camp(&mut self, action: &str) {
        let minutes = self.minutes();
        let zone = self.rpg.player_zone;
        let fuel = self.fuel_item();
        let r: Result<String, String> = match action {
            "tent" if self.inventory.has("tent_kit", 1) => self.rpg.wilds.place_tent(zone).map(|_| {
                self.inventory.remove("tent_kit", 1);
                "You pitch the tent.".to_string()
            }),
            "campfire" if fuel.is_some() => self.rpg.wilds.build_campfire(zone, minutes).map(|_| {
                self.inventory.remove(fuel.as_deref().unwrap_or(""), 1);
                "The campfire crackles to life. Its light carries far tonight.".to_string()
            }),
            "trap" if self.inventory.has("snare_trap", 1) => self.rpg.wilds.place_trap(zone).map(|_| {
                self.inventory.remove("snare_trap", 1);
                "You set a snare in the undergrowth.".to_string()
            }),
            "cook" => self.cook_food(),
            _ => Err("You don't have what you need for that.".to_string()),
        };
        match r {
            Ok(msg) => self.emit_toast("info", msg),
            Err(e) => self.emit_toast("warn", e),
        }
        if self.rpg.modal.as_ref().is_some_and(|m| m.kind == "camp") {
            self.cmd_camp_menu();
        }
    }

    fn cook_food(&mut self) -> Result<String, String> {
        if !self.can_cook_here() {
            return Err("You need a lit campfire, a cottage hearth, or an inn kitchen.".into());
        }
        let Some(raw) = self.cookable_item() else { return Err("You have nothing to cook.".into()) };
        let Some(into) = item_def(&raw).and_then(|d| d.cook_into.clone()) else { return Err("That can't be cooked.".into()) };
        self.inventory.remove(&raw, 1);
        self.inventory.add(&into, 1);
        let name = item_def(&into).map(|d| d.name.clone()).unwrap_or(into);
        Ok(format!("You cook it into {name}."))
    }

    pub(super) fn cmd_tavern_menu(&mut self) {
        if self.rpg.tavern.active.is_some() {
            self.refresh_tavern_modal();
            return;
        }
        if !self.rpg.geom.at_tavern(self.player_pos()) || self.rpg.player_zone != ZoneType::TownSafe {
            self.emit_toast("warn", "Tavern games are played at the tavern tables.");
            return;
        }
        let Some(nid) = self.nearest_npc(None, 3.6) else {
            self.emit_toast("warn", "Nobody nearby to play with.");
            return;
        };
        let name = self.npc_name(&nid);
        let w = 10.min(self.player_silver).max(1);
        let ok = self.player_silver >= 1;
        let opts = vec![
            ModalOption::new(&format!("start:dice:{w}"), format!("Dice ({w} silver)"), ok),
            ModalOption::new(&format!("start:cards:{w}"), format!("Twenty-One ({w} silver)"), ok),
            ModalOption::new(&format!("start:drinking:{w}"), format!("Drinking contest ({w} silver)"), ok),
            ModalOption::new(&format!("start:arm_wrestle:{w}"), format!("Arm wrestling ({w} silver)"), ok),
            ModalOption::new("close", "Never mind", true),
        ];
        self.open_modal("tavern_menu", format!("Play {name}"), "Pick a game and a wager.", Some(&nid), opts);
    }

    fn cmd_tavern_start(&mut self, kind: GameKind, wager: i64, hint: Option<&str>) {
        let nid = match hint.map(str::to_string).or_else(|| self.rpg.modal.as_ref().and_then(|m| m.npc_id.clone())).or_else(|| self.nearest_npc(None, 3.6)) {
            Some(n) => n,
            None => return,
        };
        let wager = wager.clamp(1, self.player_silver.max(1));
        if self.player_silver < wager {
            self.emit_toast("warn", "Not enough silver to cover the wager.");
            return;
        }
        let card = self.built.cards_by_npc[&nid].clone();
        let opp = Opponent {
            dishonest: card.has_trait("cheats_at_games") || (card.polarity < 0 && card.persona.loyalty < 0.6),
            tolerance: (card.persona.bravery * 0.6 + 0.3).clamp(0.2, 0.95),
            strength: if card.arch() == Archetype::Guard || card.has_trait("brawler") { 0.8 } else { card.persona.bravery * 0.7 },
        };
        self.rpg.tavern.start(kind, &nid, &card.name, wager, opp, self.rpg.survival.drunk);
        self.rpg.conversation.begin(&nid, self.built.world.tick);
        self.refresh_tavern_modal();
    }

    fn cmd_tavern_move(&mut self, mv: &str) {
        if mv == "leave" {
            self.rpg.tavern.close();
            self.close_modal();
            return;
        }
        match self.rpg.tavern.apply(mv) {
            Ok(Some(settle)) => {
                let Some(g) = self.rpg.tavern.active.clone() else { return };
                self.player_silver = (self.player_silver + settle.player_delta).max(0);
                if g.kind == GameKind::Drinking {
                    self.rpg.survival.drunk = g.player_drunk;
                }
                let pn = self.pn();
                let npc_view = match settle.outcome {
                    crate::rpg::tavern::Outcome::PlayerWon if settle.cheat_detected => format!("{pn} caught me cheating at {} and took the pot", g.kind.label()),
                    crate::rpg::tavern::Outcome::PlayerWon => format!("{pn} beat me at {} for {} silver", g.kind.label(), g.wager),
                    crate::rpg::tavern::Outcome::NpcWon | crate::rpg::tavern::Outcome::Forfeit => format!("I won {} silver off {pn} at {}", g.wager, g.kind.label()),
                    crate::rpg::tavern::Outcome::Draw => format!("{pn} and I drew at {}", g.kind.label()),
                };
                self.remember(&g.npc_id, CommitmentTag::Gambling, "player", npc_view, 0.65);
                if settle.cheat_detected {
                    if let Some(a) = self.built.agents.get_mut(&g.npc_id) {
                        a.adjust_rel("player", -0.2, 0.15, 0.3);
                    }
                    let witnesses: Vec<String> = self.built.world.within_earshot(&g.npc_id, 4.0).into_iter().filter(|w| w != "player").collect();
                    let cheat_text = format!("{} was caught cheating {pn} at {}", first_name(&g.npc_id), g.kind.label());
                    for w in &witnesses {
                        self.remember(w, CommitmentTag::Gambling, &g.npc_id, cheat_text.clone(), 0.6);
                    }
                }
                self.add_journal("tavern", "Tavern game", &settle.summary);
                self.refresh_tavern_modal();
                // The opponent reacts in words (one S2 turn, turn-locked).
                let nid = g.npc_id.clone();
                self.request_s2(&nid, WakeReason::PlayerAction, "", None, None);
            }
            Ok(None) => self.refresh_tavern_modal(),
            Err(e) => self.emit_toast("warn", e),
        }
    }

    fn cmd_rpg_option(&mut self, modal_id: u64, option: &str) {
        let Some(m) = self.rpg.modal.clone() else { return };
        if modal_id != 0 && modal_id != m.modal_id {
            return;
        }
        if option == "close" {
            if m.kind == "tavern" {
                // Leaving mid-game forfeits.
                if self.rpg.tavern.active.as_ref().is_some_and(|g| g.outcome.is_none()) {
                    self.cmd_tavern_move("forfeit");
                }
                self.rpg.tavern.close();
            }
            self.close_modal();
            return;
        }
        let npc = m.npc_id.clone().unwrap_or_default();
        let t = self.built.world.tick;
        let pn = self.pn();
        if m.kind == "guild" {
            self.guild_option(option);
            return;
        }
        match (m.kind.as_str(), option) {
            ("arrest", "pay") | ("fine", "pay") => {
                let fine = parse_fine(&m.body).unwrap_or_else(|| crime::fine_for(self.law.bounty, self.rpg.ledger.player_stolen_value()));
                let paid = self.law.pay_fine(fine, &mut self.player_silver, &self.built.world, &mut self.combat);
                self.confiscate_stolen_goods();
                self.rpg.reputation.adjust(1, "paid a fine");
                self.rpg.reputation.fines_paid += paid;
                self.rpg.feedback_mut(&npc).recent_action_result = Some(format!("they paid {paid} silver fine"));
                self.remember(&npc, CommitmentTag::Debt, "player", format!("{pn} paid me a {paid} silver fine"), 0.5);
                self.emit_toast("coin", format!("You pay {paid} silver. The watch lets you go."));
                self.close_modal();
            }
            ("arrest", "jail") => {
                self.confiscate_stolen_goods();
                self.law.pay_fine(0, &mut self.player_silver, &self.built.world, &mut self.combat);
                self.law.level = 0;
                self.law.bounty = 0;
                self.law.state = "clear".into();
                self.law.guards_know.clear();
                self.rpg.reputation.adjust(-1, "a night in the cells");
                self.rpg.feedback_mut(&npc).recent_action_result = Some("they went quietly to the cells".into());
                self.close_modal();
                let t2 = self.built.world.tick;
                self.living.clock.skip_minutes(360.0, t2);
                self.hydrate_after_skip();
                self.rpg_on_clock();
                self.emit_toast("warn", format!("You spend six hours in the cells. Released at {}.", self.living.clock.hhmm()));
            }
            ("arrest", "resist") | ("fine", "refuse") => {
                let lvl = (self.law.level + 1).clamp(1, 3);
                let pos = self.player_pos();
                self.law.raise_heat(lvl, "standoff", pos, std::slice::from_ref(&npc), t, "resisted");
                self.rpg.reputation.adjust(-1, "defied the watch");
                self.rpg.feedback_mut(&npc).recent_action_result = Some("they refused you".into());
                if option == "resist" {
                    self.combat.make_hostile(&npc, "resisted arrest", &mut self.built.world);
                }
                self.close_modal();
            }
            ("gate", "pay") => {
                let bribe = (self.law.bounty / 2).clamp(4, 30);
                let paid = bribe.min(self.player_silver);
                self.player_silver -= paid;
                let g = npc.clone();
                self.remember(&g, CommitmentTag::Gift, "player", format!("{pn} paid me {paid} silver to pass the gate"), 0.7);
                self.rpg.feedback_mut(&g).recent_action_result = Some(format!("they paid you {paid} silver to pass"));
                self.rpg.gate_denied_until = -1;
                self.close_modal();
            }
            ("gate", "leave") => {
                self.close_modal();
                self.bounce_from_gate();
            }
            ("hunter", "pay") => {
                let bounty = self.law.bounty;
                let paid = self.law.pay_fine(bounty, &mut self.player_silver, &self.built.world, &mut self.combat);
                self.rpg.wilds.hunters_paid_off();
                self.rpg.reputation.bounties_cleared += 1;
                self.emit_toast("coin", format!("You pay the hunter {paid} silver. Your bounty is cleared."));
                self.close_modal();
            }
            ("hunter", _) => self.close_modal(),
            ("invite", o) if o.starts_with("accept") => {
                let wager = o.split(':').nth(1).and_then(|w| w.parse().ok()).unwrap_or(5);
                if let Some((inviter, kind)) = self.rpg.pending_invite.take() {
                    self.close_modal();
                    self.cmd_tavern_start(kind, wager, Some(&inviter));
                }
            }
            ("invite", _) => {
                if let Some((inviter, _)) = self.rpg.pending_invite.take() {
                    self.rpg.feedback_mut(&inviter).recent_action_result = Some(format!("{pn} declined your game"));
                }
                self.close_modal();
            }
            ("tavern_menu", o) if o.starts_with("start:") => {
                let mut parts = o.split(':').skip(1);
                let kind = parts.next().and_then(GameKind::parse).unwrap_or(GameKind::Dice);
                let wager = parts.next().and_then(|w| w.parse().ok()).unwrap_or(5);
                let n = m.npc_id.clone();
                self.cmd_tavern_start(kind, wager, n.as_deref());
            }
            ("tavern", mv) => self.cmd_tavern_move(mv),
            ("survival", o) => {
                if let Some(food) = o.strip_prefix("eat:") {
                    self.cmd_eat(food);
                    return;
                }
                match o {
                    "cook" => {
                        match self.cook_food() {
                            Ok(s) => self.emit_toast("info", s),
                            Err(e) => self.emit_toast("warn", e),
                        }
                        self.cmd_survival_menu();
                    }
                    "rent" => {
                        let Some(inn) = self.rpg.geom.inn.clone() else { return };
                        if self.player_silver < inn.price {
                            return;
                        }
                        self.player_silver -= inn.price;
                        let minutes = self.minutes();
                        let until = minutes + rclock::minutes_until_wake(minutes) + 300.0;
                        self.rpg.survival.inn_room_until = Some(until);
                        let keeper = inn.keeper.as_deref().map(|k| self.npc_name(k)).unwrap_or_else(|| "The innkeeper".into());
                        self.emit_toast("coin", format!("{keeper} hands you a room key. Sleep (Z) here."));
                        self.cmd_survival_menu();
                    }
                    "water" => {
                        self.player_silver -= 1;
                        self.rpg.survival.consume("fresh_water");
                        self.emit_toast("item", "Cold well water. Much better.");
                        self.cmd_survival_menu();
                    }
                    "buy_house" => {
                        let Some(c) = self.rpg.geom.cottage.clone() else { return };
                        if self.player_silver < c.price {
                            return;
                        }
                        self.player_silver -= c.price;
                        self.rpg.survival.house_owned = true;
                        self.rpg.owned_cottage_zone = Some(self.built.zone_id.clone());
                        let zone = self.built.zone.name.clone();
                        self.rpg.reputation.adjust(1, &format!("settled in {zone}"));
                        self.add_journal("story", &format!("A home in {zone}"), &format!("You bought the {}: sleep and cook here for free.", c.label));
                        self.emit_toast("story", format!("The {} is yours.", c.label));
                        self.cmd_survival_menu();
                    }
                    o if o.starts_with("equip:") => {
                        let id = o.trim_start_matches("equip:").to_string();
                        self.cmd_use_item(&id, None);
                        self.cmd_survival_menu();
                    }
                    "sleep" => self.cmd_sleep(),
                    _ => self.close_modal(),
                }
            }
            ("camp", "sleep") => self.cmd_sleep(),
            ("camp", a) => self.cmd_camp(a),
            _ => self.close_modal(),
        }
    }

    pub(super) fn rpg_wire(&self) -> Value {
        let partner = self.rpg.conversation.partner();
        let name = partner.map(|p| self.npc_name(p));
        let thinking = partner.is_some_and(|p| self.rpg.s2_inflight.contains(p));
        let gear = self.inventory.appearance_parts();
        let appearance = self.rpg.survival.appearance(self.minutes(), self.built.world.bodies["player"].armed, &gear);
        let mut v = self.rpg.to_wire(self.minutes(), self.law.level, self.law.bounty, &self.law.state, &appearance, name.as_deref(), thinking);
        let p = self.player_pos();
        let in_hall = self.content.world.guild.as_ref().is_some_and(|g| g.zone == self.built.zone_id && self.rpg.geom.in_building(&g.hall_building, p));
        v["guild"] = self.rpg.guild.to_wire(&self.content, self.minutes());
        v["guild"]["in_hall"] = json!(in_hall);
        let deliver_target_npc = self.rpg.guild.active.iter().find_map(|a| {
            let c = self.content.contract(&a.id)?;
            let o = &c.objective;
            (o.kind == "deliver" && o.to_zone.as_deref() == Some(self.built.zone_id.as_str()) && o.item.as_deref().is_some_and(|it| self.inventory.count(it) >= o.qty)).then(|| o.to_npc.clone()).flatten()
        });
        v["guild"]["deliver_target_npc"] = json!(deliver_target_npc);
        v["chapter"] = self.story.to_wire();
        v["banner"] = json!(self.built.zone.banner);
        v["area"] = json!(if self.rpg.player_zone == ZoneType::Wilderness { self.rpg.wilds.cfg.area_label(p) } else { self.built.zone.name.clone() });
        v["gate_here"] = json!(self.rpg.geom.gate_at(p).map(|g| json!({"id": g.id, "label": g.label, "to_zone": g.to_zone})));
        v["diag"] = json!({
            "talk_without_action": self.rpg.diag.talk_without_action,
            "talk_retries": self.rpg.diag.talk_retries,
            "actions_applied": self.rpg.diag.actions_applied,
            "actions_rejected": self.rpg.diag.actions_rejected,
            "barks_muted": self.rpg.barks.muted,
            "beta_interrupts": self.rpg.diag.beta_interrupts,
            "beta_initiates": self.rpg.diag.beta_initiates,
            "gossip": self.rpg.diag.gossip_transfers,
        });
        v
    }

    /// After any time-skip (sleep, cells): every resident of every zone jumps to its stop.
    pub(super) fn hydrate_after_skip(&mut self) {
        let t = self.built.world.tick;
        let minutes = self.minutes();
        let order = self.built.cast.clone();
        self.rpg.tier3.time_skip(t, minutes, &self.rpg.schedules, &order);
        for nid in &order {
            self.hydrate_npc(nid);
        }
        self.step_parked_zones(true);
    }

    // ------------------------------------------------------------------ Adventurer's Guild
    fn in_guild_hall(&self) -> bool {
        let p = self.player_pos();
        self.content.world.guild.as_ref().is_some_and(|g| {
            g.zone == self.built.zone_id && (self.rpg.geom.in_building(&g.hall_building, p) || self.rpg.geom.near_tag("guild_desk", p, 3.0) || self.rpg.geom.near_tag("contract_board", p, 3.0))
        })
    }

    /// `G` inside the guild hall: registration, then the contract board / turn-ins.
    pub(super) fn cmd_guild(&mut self) {
        if !self.in_guild_hall() {
            let where_ = self.content.world.guild.as_ref().and_then(|g| self.content.zone(&g.zone)).map(|z| z.name.clone()).unwrap_or_default();
            self.emit_toast("warn", format!("The Adventurer's Guild desk is inside the guild hall in {where_}."));
            return;
        }
        self.rpg.guild.refresh_board(&self.content, self.minutes());
        let clerk = self.content.world.guild.as_ref().map(|g| g.clerk_npc.clone()).unwrap_or_default();
        let clerk_name = self.npc_name(&clerk);
        if !self.rpg.guild.registered {
            let title = self.content.world.guild.as_ref().map(|g| g.registration_title.clone()).unwrap_or_default();
            let fee = self.content.world.guild.as_ref().map(|g| g.registration_fee).unwrap_or(0);
            let body = format!("{clerk_name} slides a ledger across the desk. \"Name, trade, and what you can do with that sword. We'll put you down as an {title}.\" Fee: {fee} silver.");
            let opts = vec![ModalOption::new("register", format!("Register ({fee} silver)"), self.player_silver >= fee), ModalOption::new("close", "Not now", true)];
            self.open_modal("guild", "Adventurer's Guild - Registration", body, Some(&clerk), opts);
            return;
        }
        let mut opts: Vec<ModalOption> = Vec::new();
        for a in self.rpg.guild.active.clone() {
            let ready = a.status == crate::rpg::guild::ContractStatus::Ready;
            let deliver = self.content.contract(&a.id).is_some_and(|c| c.objective.kind == "deliver");
            if ready && !deliver {
                opts.push(ModalOption::new(&format!("turn_in:{}", a.id), format!("Turn in: {}", a.title), true));
            } else {
                opts.push(ModalOption::new(&format!("abandon:{}", a.id), format!("Abandon: {} ({}/{})", a.title, a.progress, a.required), true));
            }
        }
        let full = self.rpg.guild.active.len() >= self.rpg.guild.max_active;
        for id in self.rpg.guild.board.clone() {
            if let Some(c) = self.content.contract(&id) {
                opts.push(ModalOption::new(&format!("accept:{id}"), format!("[{}] {} - {} silver ({})", c.kind.replace('_', " "), c.title, c.reward.silver, c.danger), !full));
            }
        }
        opts.push(ModalOption::new("close", "Close", true));
        let body = format!(
            "Rank: {} (familiarity {}). {} contract(s) done. The board pays for gathering, hunting, escorts and ruin work.",
            self.rpg.guild.rank_label(),
            self.rpg.guild.familiarity,
            self.rpg.guild.completed.len()
        );
        self.open_modal("guild", "Adventurer's Guild - Contract Board", body, Some(&clerk), opts);
    }

    fn guild_option(&mut self, option: &str) {
        let minutes = self.minutes();
        let content = self.content.clone();
        let clerk = content.world.guild.as_ref().map(|g| g.clerk_npc.clone()).unwrap_or_default();
        let pn = self.pn();
        if option == "register" {
            let fee = content.world.guild.as_ref().map(|g| g.registration_fee).unwrap_or(0);
            if self.player_silver < fee {
                return;
            }
            if self.rpg.guild.register(minutes).is_ok() {
                self.player_silver -= fee;
                self.inventory.add("guild_badge", 1);
                self.remember(&clerk, CommitmentTag::Plain, "player", format!("I registered {pn} at the guild desk"), 0.6);
                if let Some(ag) = self.built.agents.get_mut(&clerk) {
                    ag.add_memory(format!("{pn} registered with the Adventurer's Guild"));
                }
                self.add_journal("story", "Registered with the Adventurer's Guild", "Your name is in the guild ledger. The contract board is open to you (G).");
                self.emit_toast("story", "You are now a registered member of the Adventurer's Guild.");
                if let Some(ch) = self.story.on_event(crate::game::story::StoryEvent::GuildRegistered) {
                    self.announce_chapter(&ch);
                }
            }
            self.cmd_guild();
        } else if let Some(id) = option.strip_prefix("accept:") {
            match self.rpg.guild.accept(&content, id, minutes) {
                Ok(grants) => {
                    for g in grants {
                        self.inventory.add(&g.id, g.qty);
                    }
                    let title = content.contract(id).map(|c| c.title.clone()).unwrap_or_default();
                    let desc = content.contract(id).map(|c| c.desc.clone()).unwrap_or_default();
                    self.add_journal("contract", &format!("Contract: {title}"), &desc);
                    self.emit_toast("story", format!("Contract accepted: {title}"));
                    self.rpg_sync_contract_inventory();
                    if let Some(ch) = self.story.on_event(crate::game::story::StoryEvent::ContractAccepted) {
                        self.announce_chapter(&ch);
                    }
                }
                Err(e) => self.emit_toast("warn", e),
            }
            self.cmd_guild();
        } else if let Some(id) = option.strip_prefix("abandon:") {
            if let Some(a) = self.rpg.guild.abandon(id) {
                self.emit_toast("info", format!("Contract abandoned: {}", a.title));
            }
            self.cmd_guild();
        } else if let Some(id) = option.strip_prefix("turn_in:") {
            match self.rpg.guild.turn_in(&content, id, minutes) {
                Ok(payout) => self.apply_payout(&clerk, payout),
                Err(e) => self.emit_toast("warn", e),
            }
            self.cmd_guild();
        } else {
            self.close_modal();
        }
    }

    fn apply_payout(&mut self, paid_by: &str, payout: crate::rpg::guild::Payout) {
        for (item, qty) in &payout.take_items {
            self.inventory.remove(item, *qty);
        }
        for it in &payout.items {
            self.inventory.add(&it.id, it.qty);
        }
        self.player_silver += payout.silver;
        let pn = self.pn();
        self.remember(paid_by, CommitmentTag::Plain, "player", format!("{pn} completed the contract '{}' for the guild", payout.title), 0.6);
        let late = if payout.late { " (late - reduced pay)" } else { "" };
        self.add_journal("contract", &format!("Completed: {}", payout.title), &format!("Paid {} silver{late}. Guild familiarity +{}.", payout.silver, payout.familiarity));
        self.emit_toast("coin", format!("Contract complete: {} (+{} silver){late}", payout.title, payout.silver));
        self.rpg.reputation.adjust(1, "finished a guild contract");
        self.rpg_sync_contract_inventory();
    }

    /// Recount collect-item contracts after any inventory change.
    pub fn rpg_sync_contract_inventory(&mut self) {
        let inv = &self.inventory;
        let ready = self.rpg.guild.sync_inventory(&self.content, &|id| inv.count(id));
        for title in ready {
            self.emit_toast("story", format!("Contract ready: {title} (turn in at the guild desk)"));
        }
    }

    /// `E` near a resource node in the wilds.
    pub(super) fn rpg_try_gather(&mut self) -> bool {
        if self.rpg.player_zone != ZoneType::Wilderness {
            return false;
        }
        let p = self.player_pos();
        let Some((_, item, qty)) = self.rpg.wilds.gather(p, self.minutes()) else { return false };
        self.inventory.add(&item, qty);
        let name = item_def(&item).map(|d| d.name.clone()).unwrap_or(item);
        self.emit_toast("item", format!("Gathered {name} x{qty}."));
        self.emit(json!({"type": "combat_event", "kind": "gather", "tick": self.built.world.tick, "attacker_id": "player", "x": p[0], "y": p[1], "pos": [p[0], p[1]], "label": format!("+{qty} {name}")}));
        self.rpg_sync_contract_inventory();
        true
    }

    /// `E` next to a delivery contract's recipient while carrying the cargo.
    pub(super) fn rpg_try_deliver(&mut self, hint: Option<&str>) -> bool {
        let Some(nid) = self.nearest_npc(hint, 3.2) else { return false };
        let zone = self.built.zone_id.clone();
        let minutes = self.minutes();
        let content = self.content.clone();
        let inv = &self.inventory;
        let Some(payout) = self.rpg.guild.try_deliver(&content, &zone, &nid, minutes, &|id| inv.count(id)) else { return false };
        let name = self.npc_name(&nid);
        self.emit_toast("info", format!("{name} signs for the delivery."));
        let pn = self.pn();
        if let Some(ag) = self.built.agents.get_mut(&nid) {
            ag.adjust_rel("player", 0.15, -0.05, -0.05);
            ag.add_memory(format!("{pn} delivered guild supplies to me"));
        }
        self.apply_payout(&nid, payout);
        true
    }
}

/// What a legitimate shop pays for one item: 65% of base, 85% for Garrick's materials.
fn shop_buy_price(npc_id: &str, def: &crate::game::items::ItemDef) -> i64 {
    let rate = if npc_id == "gt_m_garrick" && def.kind == "material" { 0.85 } else { 0.65 };
    ((def.base_price as f64) * rate).round().max(1.0) as i64
}

fn card_is_guard(cards: &HashMap<String, crate::sim::canon::CharacterCard>, nid: &str) -> bool {
    cards.get(nid).is_some_and(|c| c.arch() == Archetype::Guard)
}

fn parse_fine(body: &str) -> Option<i64> {
    let i = body.find("[fine:")? + 6;
    body[i..].split(']').next()?.parse().ok()
}

/// Same crisis rule as the v2 encoder.
pub(super) fn crisis_flag(agent: &crate::sim::mind::NpcAgent, tick: i64) -> (bool, i64) {
    if let Some(ref att) = agent.beliefs.attacked
        && tick - att.tick <= 18 && tick >= att.tick {
            return (true, att.tick);
        }
    if agent.activity.tier >= crate::sim::types::SalienceTier::Survival {
        return (true, tick);
    }
    (false, -1)
}

/// Overheard lines that still reach an NPC mid-conversation (Tier-4: theft, violence, curfew).
fn is_emergency_line(line: &str) -> bool {
    let low = line.to_ascii_lowercase();
    [
        "thief", "stop him", "stop her", "stole", "stolen", "help!", "watch!", "guards", "murder", "blood", "attack", "knife", "steel", "fire!", "alarm",
        "riot", "run!",
    ]
    .iter()
    .any(|k| low.contains(k))
}

fn is_night_now(minutes: f64) -> bool {
    rclock::is_night(minutes)
}

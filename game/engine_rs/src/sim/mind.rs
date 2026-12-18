//! Per-NPC epistemic belief view, memory/relationship graph, internal state, routine & AI-LOD.

use crate::sim::canon::CharacterCard;
use crate::sim::types::{
    ActivitySpot, Affordance, Archetype, BroadcastAlert, IntentPacket, InterruptEvent, LodTier,
    PersonaVector, RoutineStop, SalienceTier, Stance, UtteranceRecord, clamp_f32, dist2d,
};
use crate::sim::world::World;
use std::collections::{HashMap, HashSet, VecDeque};

#[derive(Debug, Clone)]
pub struct EntityBelief {
    pub entity_id: String,
    pub archetype: Archetype,
    pub position: [f64; 2],
    pub velocity: [f64; 2],
    pub facing: f64,
    pub armed: bool,
    pub last_seen_tick: i64,
}

impl EntityBelief {
    pub fn is_hostile(&self) -> bool {
        self.archetype == Archetype::Hostile || self.armed
    }
}

#[derive(Debug, Clone)]
pub struct LkpEntry {
    pub entity_id: String,
    pub last_known_pos: [f64; 2],
    pub last_seen_tick: i64,
    pub alert_decay_until_tick: i64,
    pub confidence: f32,
    pub phase: String, // "tracking" | "active_search" | "elevated_alert"
}

#[derive(Debug, Clone)]
pub struct CrimeBelief {
    pub offender_id: String,
    pub crime_type: String,
    pub tick: i64,
    pub pos: [f64; 2],
}

#[derive(Debug, Clone)]
pub struct AttackedBelief {
    pub attacker_id: String,
    pub tick: i64,
    pub position: [f64; 2],
}

#[derive(Debug, Clone)]
pub struct RelState {
    pub trust: f32,  // [-1, 1]
    pub fear: f32,   // [0, 1]
    pub grudge: f32, // [0, 1]
}

impl Default for RelState {
    fn default() -> Self {
        Self {
            trust: 0.0,
            fear: 0.0,
            grudge: 0.0,
        }
    }
}

#[derive(Debug, Clone)]
pub struct InternalState {
    pub stress: f32,   // [0, 1]
    pub patience: f32, // [0, 1]
}

impl Default for InternalState {
    fn default() -> Self {
        Self {
            stress: 0.08,
            patience: 0.92,
        }
    }
}

#[derive(Debug, Clone)]
pub struct ActivityState {
    pub activity_id: String,
    pub tier: SalienceTier,
    pub weight: f32,
    pub target_pos: Option<[f64; 2]>,
    pub wander_radius: f64,
}

impl Default for ActivityState {
    fn default() -> Self {
        Self {
            activity_id: "idle".into(),
            tier: SalienceTier::IdleRoutine,
            weight: 0.2,
            target_pos: None,
            wander_radius: 0.5,
        }
    }
}

#[derive(Debug, Clone)]
#[derive(Default)]
pub struct BeliefView {
    pub tick: i64,
    pub entities: HashMap<String, EntityBelief>,
    pub visible_now: HashSet<String>,
    pub lkps: HashMap<String, LkpEntry>,
    pub suspicion: HashMap<String, f32>,
    pub crimes: VecDeque<CrimeBelief>,
    pub attacked: Option<AttackedBelief>,
    pub utterances: VecDeque<UtteranceRecord>,
}


impl BeliefView {
    pub fn recent_crimes(&self, tick: i64, window: i64) -> Vec<&CrimeBelief> {
        self.crimes
            .iter()
            .filter(|c| tick - c.tick <= window)
            .collect()
    }

    pub fn entity_pos(&self, id: &str) -> Option<[f64; 2]> {
        self.entities.get(id).map(|e| e.position)
    }
}

#[derive(Debug, Clone)]
pub struct NpcAgent {
    pub npc_id: String,
    /// Content trait `brawler`: settles grudges with fists instead of the watch.
    pub brawler: bool,
    pub archetype: Archetype,
    pub persona: PersonaVector,
    pub home_pos: [f64; 2],
    pub stall_id: Option<String>,
    pub fov_deg: f64,
    pub view_dist: f64,
    pub personal_space_r: f64,

    pub lod_tier: LodTier,
    pub beliefs: BeliefView,
    pub relationships: HashMap<String, RelState>,
    pub memory_notes: VecDeque<String>,
    pub internal: InternalState,
    pub activity: ActivityState,
    pub routine_stops: Vec<RoutineStop>,
    pub routine_idx: usize,
    pub routine_dwell_ticks: i64,
    pub home_spot: String,

    pub current_intent: Option<IntentPacket>,
    pub intent_issued_tick: i64,
    pub pending_interrupts: Vec<InterruptEvent>,
    pub broadcast: Option<BroadcastAlert>,

    pub speaking: bool,
    pub speech_text: String,
    pub speech_until_tick: i64,
    pub last_thought: String,
    pub last_game_action: crate::sim::types::GameAction,
    pub last_s2_tick: i64,
    pub last_bark_tick: i64,
    pub recoiling_until: i64,
    pub interrupted_until: i64,
    pub refused_player: bool,
    /// Structured episodic memory (commitment tags, hot dossier, cold archive).
    pub episodic: crate::rpg::memory::EpisodicMemory,
    /// Schedule-driven activity kind (S1 v3 one-hot); `None` = derive from activity id.
    pub activity_kind: Option<crate::contract::ActivityKind>,
}

impl NpcAgent {
    pub fn new(card: &CharacterCard, home_pos: [f64; 2], stall_id: Option<String>, home_spot: String) -> Self {
        let arch = card.arch();
        let mut relationships = HashMap::new();
        for t in &card.ties {
            relationships.insert(
                t.target_card_id.clone(),
                RelState {
                    trust: t.trust,
                    fear: t.fear,
                    grudge: t.grudge,
                },
            );
        }
        // Baseline player relationship shaped slightly by disposition/polarity.
        let base_trust = if card.polarity > 0 { 0.05 } else { -0.05 };
        relationships.insert(
            "player".to_string(),
            RelState {
                trust: base_trust,
                fear: 0.05,
                grudge: 0.0,
            },
        );
        let init_intent = IntentPacket::silent_hold(home_pos, 0);
        Self {
            npc_id: card.card_id.clone(),
            brawler: card.has_trait("brawler"),
            archetype: arch,
            persona: card.persona.clone(),
            home_pos,
            stall_id,
            fov_deg: 125.0,
            view_dist: 11.5,
            personal_space_r: arch.personal_space_r(),
            lod_tier: LodTier::Tier1,
            beliefs: BeliefView::default(),
            relationships,
            memory_notes: VecDeque::new(),
            internal: InternalState::default(),
            activity: ActivityState {
                activity_id: "routine:perform".into(),
                tier: SalienceTier::IdleRoutine,
                weight: 0.25,
                target_pos: Some(home_pos),
                wander_radius: 0.5,
            },
            routine_stops: card.routine.clone(),
            routine_idx: 0,
            routine_dwell_ticks: 0,
            home_spot,
            current_intent: Some(init_intent),
            intent_issued_tick: 0,
            pending_interrupts: Vec::new(),
            broadcast: None,
            speaking: false,
            speech_text: String::new(),
            speech_until_tick: -1,
            last_thought: String::new(),
            last_game_action: crate::sim::types::GameAction::default(),
            last_s2_tick: -1000,
            last_bark_tick: -1000,
            recoiling_until: -1,
            interrupted_until: -1,
            refused_player: false,
            episodic: crate::rpg::memory::EpisodicMemory::default(),
            activity_kind: None,
        }
    }

    pub fn rel_player(&self) -> RelState {
        self.relationships.get("player").cloned().unwrap_or_default()
    }

    pub fn adjust_rel(&mut self, target_id: &str, d_trust: f32, d_fear: f32, d_grudge: f32) {
        let r = self
            .relationships
            .entry(target_id.to_string())
            .or_default();
        r.trust = clamp_f32(r.trust + d_trust, -1.0, 1.0);
        r.fear = clamp_f32(r.fear + d_fear, 0.0, 1.0);
        r.grudge = clamp_f32(r.grudge + d_grudge, 0.0, 1.0);
    }

    pub fn add_memory(&mut self, note: impl Into<String>) {
        let s = note.into();
        if self.memory_notes.back().is_some_and(|b| b == &s) {
            return;
        }
        self.memory_notes.push_back(s.clone());
        while self.memory_notes.len() > 8 {
            self.memory_notes.pop_front();
        }
        let tick = self.beliefs.tick;
        self.episodic
            .record(tick, crate::rpg::memory::CommitmentTag::Plain, "player", s, 0.45);
    }

    pub fn record_utterance(&mut self, rec: UtteranceRecord) {
        self.beliefs.utterances.push_back(rec);
        while self.beliefs.utterances.len() > 16 {
            self.beliefs.utterances.pop_front();
        }
    }

    pub fn record_crime(&mut self, offender_id: &str, crime_type: &str, tick: i64, pos: [f64; 2]) {
        self.beliefs.crimes.push_back(CrimeBelief {
            offender_id: offender_id.to_string(),
            crime_type: crime_type.to_string(),
            tick,
            pos,
        });
        while self.beliefs.crimes.len() > 12 {
            self.beliefs.crimes.pop_front();
        }
        *self.beliefs.suspicion.entry(offender_id.to_string()).or_insert(0.0) =
            (self.beliefs.suspicion.get(offender_id).copied().unwrap_or(0.0) + 0.45).min(1.0);
    }

    pub fn publish_intent(&mut self, pkt: IntentPacket, tick: i64) {
        self.intent_issued_tick = tick;
        if let Some(ref text) = pkt.say
            && pkt.mode == "speak" && !text.trim().is_empty() {
                let words = text.split_whitespace().count() as i64;
                let dur = (45 + words * 8).clamp(60, 210);
                self.speaking = true;
                self.speech_text = text.clone();
                self.speech_until_tick = tick + dur;
            }
        self.current_intent = Some(pkt);
    }

    pub fn intent_staleness_ms(&self, tick: i64) -> f32 {
        if self.current_intent.is_none() {
            return f32::INFINITY;
        }
        ((tick - self.intent_issued_tick).max(0) as f32) * (1000.0 / 30.0)
    }

    /// Update perception (pure epistemic: LoS + vision cone + LKP decay) and routine movement.
    pub fn step_perception_and_routine(
        &mut self,
        world: &World,
        spot_lookup: &HashMap<String, Vec<&ActivitySpot>>,
        forced_target: Option<[f64; 2]>,
        engaged: bool,
        hostile: bool,
    ) {
        let tick = world.tick;
        self.beliefs.tick = tick;
        self.beliefs.visible_now.clear();

        let Some(me) = world.bodies.get(&self.npc_id) else {
            return;
        };
        if !me.active {
            return;
        }
        let my_pos = me.pos();

        // Expire finished speech
        if self.speaking && tick >= self.speech_until_tick {
            self.speaking = false;
            self.speech_text.clear();
        }

        // Expire stale broadcast (> 6 s)
        if let Some(ref bc) = self.broadcast
            && tick - bc.tick > 180 {
                self.broadcast = None;
            }

        // Vision scan over all active bodies
        for bid in &world.body_order {
            if bid == &self.npc_id {
                continue;
            }
            if world.can_see(&self.npc_id, bid, self.fov_deg, self.view_dist) {
                let b = &world.bodies[bid];
                self.beliefs.visible_now.insert(bid.clone());
                self.beliefs.entities.insert(
                    bid.clone(),
                    EntityBelief {
                        entity_id: bid.clone(),
                        archetype: b.archetype,
                        position: b.pos(),
                        velocity: b.vel(),
                        facing: b.facing,
                        armed: b.armed,
                        last_seen_tick: tick,
                    },
                );
                if b.armed || self.beliefs.suspicion.get(bid).copied().unwrap_or(0.0) >= 0.45 || hostile && bid == "player" {
                    self.beliefs.lkps.insert(
                        bid.clone(),
                        LkpEntry {
                            entity_id: bid.clone(),
                            last_known_pos: b.pos(),
                            last_seen_tick: tick,
                            alert_decay_until_tick: tick + 240,
                            confidence: 1.0,
                            phase: "tracking".into(),
                        },
                    );
                }
            }
        }

        // Decay LKPs for targets not currently visible
        let vis = &self.beliefs.visible_now;
        self.beliefs.lkps.retain(|eid, lk| {
            if vis.contains(eid) {
                return true;
            }
            let age = tick - lk.last_seen_tick;
            if tick > lk.alert_decay_until_tick || age > 360 {
                return false;
            }
            lk.confidence = clamp_f32(1.0 - (age as f32) / 300.0, 0.05, 1.0);
            lk.phase = if age < 90 {
                "active_search".into()
            } else {
                "elevated_alert".into()
            };
            true
        });

        // Slow internal stress/patience recovery
        let in_crisis = hostile
            || self.beliefs.attacked.as_ref().is_some_and(|a| tick - a.tick <= 180)
            || !self.beliefs.recent_crimes(tick, 180).is_empty();
        if in_crisis {
            self.internal.stress = clamp_f32(self.internal.stress + 0.0025, 0.0, 1.0);
            self.internal.patience = clamp_f32(self.internal.patience - 0.001, 0.0, 1.0);
        } else {
            self.internal.stress = clamp_f32(self.internal.stress - 0.0008, 0.05, 1.0);
            self.internal.patience = clamp_f32(self.internal.patience + 0.0006, 0.0, 1.0);
        }

        // Update activity & routine target
        if hostile {
            self.activity.tier = SalienceTier::Survival;
            self.activity.activity_id = "combat_engage".into();
            if let Some(lk) = self.beliefs.lkps.get("player") {
                self.activity.target_pos = Some(lk.last_known_pos);
            } else if let Some(pb) = self.beliefs.entities.get("player") {
                self.activity.target_pos = Some(pb.position);
            }
            self.activity.wander_radius = 0.2;
            return;
        }
        if engaged {
            self.activity.tier = SalienceTier::PersonalHabit;
            self.activity.activity_id = "converse".into();
            self.activity.target_pos = Some(my_pos);
            self.activity.wander_radius = 0.2;
            return;
        }
        if let Some(ft) = forced_target {
            let d = dist2d(my_pos, ft);
            self.activity.tier = SalienceTier::PersonalHabit;
            self.activity.activity_id = if d < 0.7 {
                "routine:perform".into()
            } else {
                "routine:travel".into()
            };
            self.activity.target_pos = Some(ft);
            self.activity.wander_radius = 0.4;
            return;
        }

        // Default canon routine cycling across activity spots
        if !self.routine_stops.is_empty() {
            let stop = &self.routine_stops[self.routine_idx % self.routine_stops.len()];
            let retreat = stop.retreat_on_beats.iter().any(|b| b == &world.beat);
            let target_pos = if retreat {
                world
                    .activity_spots
                    .iter()
                    .find(|sp| sp.spot_id == self.home_spot)
                    .map(|sp| sp.pos)
                    .unwrap_or(self.home_pos)
            } else if let Some(cands) = spot_lookup.get(&stop.activity_type) {
                let idx = (crate::sim::types::crc32_str(&self.npc_id) as usize) % cands.len();
                let sp = cands[idx];
                let slot = (crate::sim::types::crc32_str(&self.npc_id) as usize) % sp.capacity.max(1);
                World::slot_position(sp, slot)
            } else {
                self.home_pos
            };
            let d = dist2d(my_pos, target_pos);
            self.activity.tier = SalienceTier::IdleRoutine;
            self.activity.target_pos = Some(target_pos);
            self.activity.wander_radius = 0.55;
            if d < 0.85 {
                self.activity.activity_id = if retreat {
                    "routine:shelter".into()
                } else {
                    "routine:perform".into()
                };
                self.routine_dwell_ticks += 1;
                let dwell_lim = ((stop.dwell_s * 30.0) * (0.7 + 0.6 * self.persona.linger)) as i64;
                if self.routine_dwell_ticks >= dwell_lim.max(120) {
                    self.routine_dwell_ticks = 0;
                    self.routine_idx = (self.routine_idx + 1) % self.routine_stops.len();
                }
            } else {
                self.activity.activity_id = "routine:travel".into();
            }
        }
    }

    pub fn build_affordances(&self, world: &World) -> Vec<Affordance> {
        let my_pos = world.bodies.get(&self.npc_id).map(|b| b.pos()).unwrap_or(self.home_pos);
        let p_pos = self.beliefs.entity_pos("player");
        let p_near = p_pos.is_some_and(|p| dist2d(my_pos, p) <= 6.5);
        let mut out = vec![
            Affordance {
                action_type: "hold_position".into(),
                target_id: None,
                target_pos: Some(my_pos),
                speech_allowed: true,
            },
            Affordance {
                action_type: "observe".into(),
                target_id: if p_near { Some("player".into()) } else { None },
                target_pos: p_pos.or(Some(my_pos)),
                speech_allowed: true,
            },
        ];
        if p_near {
            out.push(Affordance {
                action_type: "converse".into(),
                target_id: Some("player".into()),
                target_pos: p_pos,
                speech_allowed: true,
            });
            out.push(Affordance {
                action_type: "warn_off".into(),
                target_id: Some("player".into()),
                target_pos: p_pos,
                speech_allowed: true,
            });
            out.push(Affordance {
                action_type: "approach".into(),
                target_id: Some("player".into()),
                target_pos: p_pos,
                speech_allowed: true,
            });
            out.push(Affordance {
                action_type: "back_away".into(),
                target_id: Some("player".into()),
                target_pos: p_pos,
                speech_allowed: true,
            });
        }
        if self.archetype == Archetype::Guard {
            out.push(Affordance {
                action_type: "confront".into(),
                target_id: Some("player".into()),
                target_pos: p_pos.or(Some(my_pos)),
                speech_allowed: true,
            });
            out.push(Affordance {
                action_type: "patrol".into(),
                target_id: None,
                target_pos: self.activity.target_pos.or(Some(self.home_pos)),
                speech_allowed: false,
            });
        } else {
            out.push(Affordance {
                action_type: "flee".into(),
                target_id: Some("player".into()),
                target_pos: p_pos,
                speech_allowed: true,
            });
            out.push(Affordance {
                action_type: "call_guards".into(),
                target_id: Some("player".into()),
                target_pos: p_pos,
                speech_allowed: true,
            });
        }
        if let Some(lk) = self.beliefs.lkps.get("player") {
            out.push(Affordance {
                action_type: "investigate_lkp".into(),
                target_id: Some("player".into()),
                target_pos: Some(lk.last_known_pos),
                speech_allowed: true,
            });
        }
        out
    }

    pub fn legal_game_actions(&self, world: &World, near_player: bool, shuttered: bool) -> Vec<String> {
        let mut cmds = vec!["none".to_string()];
        let my_pos = world.bodies.get(&self.npc_id).map(|b| b.pos()).unwrap_or(self.home_pos);

        if self.archetype == Archetype::Merchant {
            if near_player && !shuttered {
                cmds.push("open_trade".into());
                cmds.push("refuse_service".into());
            }
            if !shuttered && self.stall_id.is_some() {
                cmds.push("close_shop".into());
            }
        }
        if world.has_item(&self.npc_id, "key:shed_gate")
            && let Some(door) = world.obstacles.get("shed_gate") {
                if door.locked || !door.is_open {
                    cmds.push("unlock_door".into());
                } else {
                    cmds.push("lock_door".into());
                }
            }
        if near_player && (world.has_item(&self.npc_id, "reward:coin_pouch") || world.has_item(&self.npc_id, "reward:grain_chit")) {
            cmds.push("give_reward".into());
        }
        if near_player {
            cmds.push("accept_bribe".into());
            cmds.push("offer_favor".into());
            cmds.push("mark_map_location".into());
            cmds.push("spread_rumor".into());
        }
        if self.archetype == Archetype::Guard {
            cmds.push("draw_weapon".into());
            if near_player {
                cmds.push("aim_warning".into());
                cmds.push("shove_or_brawl".into());
            }
        } else {
            cmds.push("report_crime".into());
            if world
                .alarms
                .values()
                .any(|al| dist2d(my_pos, al.pos) <= 4.5)
            {
                cmds.push("pull_alarm".into());
            }
            if self.brawler && near_player {
                cmds.push("shove_or_brawl".into());
            }
        }
        cmds
    }
}

/// Assign AI-LOD tiers (max 3 Tier-0, max 8 Tier-1, rest Tier-2) based on distance to player,
/// focus, speech, and crisis salience.
pub fn assign_lod_tiers(
    agents: &mut HashMap<String, NpcAgent>,
    order: &[String],
    world: &World,
    focused_npc_id: Option<&str>,
    max_t0: usize,
    max_t1: usize,
) -> (i32, i32, i32) {
    let p_pos = world.bodies.get("player").map(|b| b.pos()).unwrap_or([10.0, 9.5]);
    let mut scored: Vec<(f64, String)> = Vec::with_capacity(order.len());
    for nid in order {
        let Some(ag) = agents.get(nid) else { continue };
        let pos = world.bodies.get(nid).map(|b| b.pos()).unwrap_or(ag.home_pos);
        let d = dist2d(pos, p_pos);
        let mut score = (20.0 - d).max(0.0);
        if focused_npc_id == Some(nid.as_str()) {
            score += 40.0;
        }
        if ag.speaking {
            score += 18.0;
        }
        if ag.activity.tier >= SalienceTier::CrisisSocial {
            score += 25.0;
        }
        if !ag.pending_interrupts.is_empty() {
            score += 30.0;
        }
        scored.push((score, nid.clone()));
    }
    scored.sort_by(|a, b| b.0.total_cmp(&a.0));
    let mut t0 = 0;
    let mut t1 = 0;
    let mut t2 = 0;
    for (idx, (_sc, nid)) in scored.into_iter().enumerate() {
        let tier = if idx < max_t0 {
            t0 += 1;
            LodTier::Tier0
        } else if idx < max_t0 + max_t1 {
            t1 += 1;
            LodTier::Tier1
        } else {
            t2 += 1;
            LodTier::Tier2
        };
        if let Some(ag) = agents.get_mut(&nid) {
            ag.lod_tier = tier;
        }
    }
    (t0, t1, t2)
}

pub fn default_stance_for(agent: &NpcAgent) -> Stance {
    agent
        .current_intent
        .as_ref()
        .map(|i| i.stance.clone())
        .unwrap_or_else(Stance::neutral)
}

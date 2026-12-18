//! System-1 v3 encoder (`OBS_DIM_V3 = 125`, `COND_DIM_V3 = 69`) as a *pure function* of a
//! serialisable [`ObsInputsV3`] snapshot.
//!
//! Splitting "gather" (epistemic reads of the NPC's own beliefs + static geometry) from "encode"
//! (pure math) is what makes the Rust -> Python parity fixture possible: Neon's Python encoder
//! re-implements [`encode_obs_v3`] over the JSON snapshot and must match to `< 1e-5`.
//!
//! `encode_obs_v2_from_inputs` reproduces the frozen v2 encoder (`obs_encoder.rs`) bit-exactly;
//! a test pins that equality on live engine frames, so the v3 base layout cannot drift from v2.

use crate::contract::{
    self, ActivityKind, BELIEF_RANGE_M, COND_DIM_V2, COND_DIM_V3, COND_OFFSET_IN_OBS, CROWD_NORM, CROWD_RADIUS_M,
    LANDMARK_RANGE_M, LOOK_HALF_ANGLE_DEG, LOOK_RANGE_M, MINUTES_PER_DAY, OBS_DIM_V2, OBS_DIM_V3,
};
use crate::ml::s1_gru::{SPEED_NORM, STALENESS_MAX_MS};
use crate::sim::mind::NpcAgent;
use crate::sim::types::{Archetype, DT, SalienceTier, clamp_f32, wrap_angle};
use crate::sim::world::World;
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::TAU;

const N_RAYS: usize = 16;
const RAY_RANGE_M: f64 = 5.0;
const SOCIAL_RANGE_M: f64 = 6.0;
const ANG_VEL_NORM: f64 = 10.0;
const INTENT_STALE_MS: f32 = 8000.0;

pub const INTENT_VOCAB: [&str; 21] = [
    "none",
    "hold_position",
    "observe",
    "look_around",
    "turn_to_face",
    "greet",
    "converse",
    "warn",
    "confront",
    "approach",
    "back_away",
    "stand_down",
    "comply_move",
    "flee",
    "seek_cover",
    "call_guards",
    "lock_stall",
    "tend_stall",
    "pick_up_item",
    "investigate_lkp",
    "other",
];

pub const BROADCAST_TYPES: [&str; 6] = ["theft_shout", "attack_shout", "threaten_shout", "panic", "hazard", "brawl"];

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct LkpInput {
    pub pos: [f64; 2],
    pub confidence: f32,
    pub age_ticks: i64,
    pub span_ticks: i64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct NeighborInput {
    pub pos: [f64; 2],
    pub vel: [f64; 2],
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct BroadcastInput {
    pub origin: [f64; 2],
    pub urgency: f32,
    /// 1-based index into `BROADCAST_TYPES` (0 = unknown).
    pub type_idx: usize,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct IntentInput {
    pub vocab_idx: usize,
    pub stance: [f32; 4],
}

/// Everything the encoder reads, in world frame. Serialised verbatim into the parity fixture.
#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct ObsInputsV3 {
    pub world_size: [f64; 2],
    pub self_pos: [f64; 2],
    pub self_vel: [f64; 2],
    pub facing: f64,
    /// Already differentiated `wrap(facing - prev_facing) / DT` (0 when no previous tick).
    pub ang_vel: f64,
    pub alert: f32,
    pub busy: bool,
    /// Blocking AABBs `[min_x, min_y, max_x, max_y]` pre-filtered to `RAY_RANGE_M` around self.
    pub obstacles: Vec<[f64; 4]>,
    pub threat: Option<[f64; 2]>,
    pub lkp: Option<LkpInput>,
    pub intent_target: Option<[f64; 2]>,
    pub activity_target: Option<[f64; 2]>,
    pub cover: Option<[f64; 2]>,
    /// Up to 4 nearest believed neighbours, already sorted by (distance, id).
    pub neighbors: Vec<NeighborInput>,
    pub traits: [f32; 5],
    pub archetype_idx: usize,
    pub rel: [f32; 3],
    pub intent: Option<IntentInput>,
    pub broadcast: Option<BroadcastInput>,
    /// `None` = no intent (infinite staleness).
    pub staleness_ms: Option<f32>,
    pub stress: f32,
    pub pace: f32,
    pub linger: f32,
    pub performing: bool,
    // ---- v3 extension ----
    pub activity_kind: usize,
    pub guard_post: Option<[f64; 2]>,
    pub safe_exit: Option<[f64; 2]>,
    pub player_looking_at_me: bool,
    pub crowd_count: u32,
    pub zone_danger: f32,
    pub minutes_of_day: f64,
}

/// World-level context the RPG layer provides for v3 features (zone, schedule, landmarks, clock).
#[derive(Debug, Clone, Copy, Default)]
pub struct V3Extras {
    pub activity_kind: Option<ActivityKind>,
    pub guard_post: Option<[f64; 2]>,
    pub safe_exit: Option<[f64; 2]>,
    pub zone_danger: f32,
    pub minutes_of_day: f64,
}

#[inline]
fn put_target(row: &mut [f32], i: usize, pos: [f64; 2], target: [f64; 2], c: f64, s: f64) {
    let dx = target[0] - pos[0];
    let dy = target[1] - pos[1];
    let lx = dx * c + dy * s;
    let ly = -dx * s + dy * c;
    row[i] = clamp_f32((lx / BELIEF_RANGE_M) as f32, -1.0, 1.0);
    row[i + 1] = clamp_f32((ly / BELIEF_RANGE_M) as f32, -1.0, 1.0);
    row[i + 2] = clamp_f32((dx.hypot(dy) / BELIEF_RANGE_M) as f32, 0.0, 1.0);
    row[i + 3] = 1.0;
}

#[inline]
fn put_ego2(row: &mut [f32], i: usize, pos: [f64; 2], target: [f64; 2], c: f64, s: f64) {
    let dx = target[0] - pos[0];
    let dy = target[1] - pos[1];
    row[i] = clamp_f32(((dx * c + dy * s) / LANDMARK_RANGE_M) as f32, -1.0, 1.0);
    row[i + 1] = clamp_f32(((-dx * s + dy * c) / LANDMARK_RANGE_M) as f32, -1.0, 1.0);
}

/// Shared core. `out.len()` is 111 (v2) or 125 (v3); `v3` toggles the target fallback + extension.
fn encode_core(inp: &ObsInputsV3, v3: bool, row: &mut [f32]) {
    row.fill(0.0);
    let [px, py] = inp.self_pos;
    let sf = inp.facing;
    let c = sf.cos();
    let s = sf.sin();

    // 1. Rays [0..16]
    for (k, slot) in row.iter_mut().take(N_RAYS).enumerate() {
        let ang = sf + TAU * (k as f64) / (N_RAYS as f64);
        let dx = ang.cos();
        let dy = ang.sin();
        let dxs = if dx.abs() < 1e-12 { 1e-12 } else { dx };
        let dys = if dy.abs() < 1e-12 { 1e-12 } else { dy };
        let tx = if dx > 0.0 { (inp.world_size[0] - px) / dxs } else { -px / dxs };
        let ty = if dy > 0.0 { (inp.world_size[1] - py) / dys } else { -py / dys };
        let mut dist = tx.min(ty).min(RAY_RANGE_M);
        let idx = 1.0 / dxs;
        let idy = 1.0 / dys;
        for &[bx0, by0, bx1, by1] in &inp.obstacles {
            let t1x = (bx0 - px) * idx;
            let t2x = (bx1 - px) * idx;
            let t1y = (by0 - py) * idy;
            let t2y = (by1 - py) * idy;
            let tnear = t1x.min(t2x).max(t1y.min(t2y));
            let tfar = t1x.max(t2x).min(t1y.max(t2y));
            if tfar >= tnear.max(0.0) && tnear <= RAY_RANGE_M {
                let tb = tnear.max(0.0);
                if tb < dist {
                    dist = tb;
                }
            }
        }
        *slot = clamp_f32((dist.clamp(0.0, RAY_RANGE_M) / RAY_RANGE_M) as f32, 0.0, 1.0);
    }

    // 2. Self [16..22]
    let [svx, svy] = inp.self_vel;
    let v_fwd = svx * c + svy * s;
    let v_lat = -svx * s + svy * c;
    let speed = svx.hypot(svy);
    let sn = SPEED_NORM as f64;
    row[16] = clamp_f32((v_fwd / sn) as f32, -1.0, 1.0);
    row[17] = clamp_f32((v_lat / sn) as f32, -1.0, 1.0);
    row[18] = clamp_f32((inp.ang_vel / ANG_VEL_NORM) as f32, -1.0, 1.0);
    row[19] = clamp_f32((speed / sn) as f32, 0.0, 1.0);
    row[20] = clamp_f32(inp.alert, 0.0, 1.0);
    row[21] = if inp.busy { 1.0 } else { 0.0 };

    // 3. Beliefs [22..40]
    let b0 = 22;
    if let Some(th) = inp.threat {
        put_target(row, b0, [px, py], th, c, s);
    }
    if let Some(ref lk) = inp.lkp {
        put_target(row, b0 + 4, [px, py], lk.pos, c, s);
        let span = lk.span_ticks.max(1) as f32;
        row[b0 + 8] = clamp_f32(lk.confidence, 0.0, 1.0);
        row[b0 + 9] = clamp_f32((lk.age_ticks as f32) / span, 0.0, 1.0);
    }
    let target = if v3 { inp.intent_target.or(inp.activity_target) } else { inp.intent_target };
    if let Some(it) = target {
        put_target(row, b0 + 10, [px, py], it, c, s);
    }
    if let Some(cov) = inp.cover {
        put_target(row, b0 + 14, [px, py], cov, c, s);
    }

    // Social [40..56]
    for (k, n) in inp.neighbors.iter().take(4).enumerate() {
        let dx = n.pos[0] - px;
        let dy = n.pos[1] - py;
        let dvx = n.vel[0] - svx;
        let dvy = n.vel[1] - svy;
        let j = 40 + 4 * k;
        row[j] = clamp_f32(((dx * c + dy * s) / SOCIAL_RANGE_M) as f32, -1.0, 1.0);
        row[j + 1] = clamp_f32(((-dx * s + dy * c) / SOCIAL_RANGE_M) as f32, -1.0, 1.0);
        row[j + 2] = clamp_f32(((dvx * c + dvy * s) / sn) as f32, -2.0, 2.0);
        row[j + 3] = clamp_f32(((-dvx * s + dvy * c) / sn) as f32, -2.0, 2.0);
    }

    // 4. Conditioning [56..111]
    let cb = COND_OFFSET_IN_OBS;
    row[cb..cb + 5].copy_from_slice(&inp.traits);
    row[cb + 5 + inp.archetype_idx.min(4)] = 1.0;
    row[cb + 10] = clamp_f32(inp.rel[0], -1.0, 1.0);
    row[cb + 11] = clamp_f32(inp.rel[1], 0.0, 1.0);
    row[cb + 12] = clamp_f32(inp.rel[2], 0.0, 1.0);
    match inp.intent {
        Some(ref it) => {
            row[cb + 13 + it.vocab_idx.min(INTENT_VOCAB.len() - 1)] = 1.0;
            for k in 0..4 {
                row[cb + 34 + k] = clamp_f32(it.stance[k], 0.0, 1.0);
            }
        }
        None => row[cb + 13] = 1.0,
    }
    if let Some(ref bc) = inp.broadcast {
        let b_idx = cb + 38;
        let dx = bc.origin[0] - px;
        let dy = bc.origin[1] - py;
        let rx = dx * c + dy * s;
        let ry = -dx * s + dy * c;
        row[b_idx] = 1.0;
        row[b_idx + 1] = clamp_f32(((rx / BELIEF_RANGE_M) * 0.75) as f32, -1.0, 1.0);
        row[b_idx + 2] = clamp_f32(((ry / BELIEF_RANGE_M) * 0.75) as f32, -1.0, 1.0);
        row[b_idx + 3] = clamp_f32(bc.urgency, 0.0, 1.0);
        row[b_idx + 4] = (bc.type_idx as f32) / (BROADCAST_TYPES.len() as f32);
    }
    let pe0 = cb + 43;
    let sv = match inp.staleness_ms {
        Some(sm) if sm.is_finite() => clamp_f32(sm, 0.0, STALENESS_MAX_MS) / STALENESS_MAX_MS,
        _ => 1.0,
    };
    for k in 0..4 {
        let w = 0.5 * std::f32::consts::PI * (2.0f32).powi(k as i32);
        let ws = w * sv;
        row[pe0 + 2 * k] = ws.sin();
        row[pe0 + 2 * k + 1] = ws.cos();
    }
    row[cb + 51] = clamp_f32(inp.stress, 0.0, 1.0);
    row[cb + 52] = clamp_f32(inp.pace, 0.0, 1.0);
    row[cb + 53] = clamp_f32(inp.linger, 0.0, 1.0);
    row[cb + 54] = if inp.performing { 1.0 } else { 0.0 };

    if !v3 {
        return;
    }
    // 5. v3 extension [111..125]
    row[contract::OFF_ACTIVITY_KIND + inp.activity_kind.min(contract::N_ACTIVITY_KINDS - 1)] = 1.0;
    if let Some(gp) = inp.guard_post {
        put_ego2(row, contract::OFF_GUARD_POST, [px, py], gp, c, s);
    }
    if let Some(se) = inp.safe_exit {
        put_ego2(row, contract::OFF_SAFE_EXIT, [px, py], se, c, s);
    }
    row[contract::OFF_PLAYER_LOOKING] = if inp.player_looking_at_me { 1.0 } else { 0.0 };
    row[contract::OFF_CROWD_DENSITY] = clamp_f32(inp.crowd_count as f32 / CROWD_NORM, 0.0, 1.0);
    row[contract::OFF_ZONE_DANGER] = clamp_f32(inp.zone_danger, 0.0, 1.0);
    let ang = TAU * inp.minutes_of_day.rem_euclid(MINUTES_PER_DAY) / MINUTES_PER_DAY;
    row[contract::OFF_TIME_OF_DAY] = ang.sin() as f32;
    row[contract::OFF_TIME_OF_DAY + 1] = ang.cos() as f32;
}

/// Pure v3 encode: `(obs[125], cond[69])` with `cond == obs[56..]`.
pub fn encode_obs_v3(inp: &ObsInputsV3) -> ([f32; OBS_DIM_V3], [f32; COND_DIM_V3]) {
    let mut obs = [0.0f32; OBS_DIM_V3];
    encode_core(inp, true, &mut obs);
    let mut cond = [0.0f32; COND_DIM_V3];
    cond.copy_from_slice(&obs[COND_OFFSET_IN_OBS..]);
    (obs, cond)
}

/// Pure v2 encode over the same snapshot (bit-identical to the frozen `encode_one`).
pub fn encode_obs_v2_from_inputs(inp: &ObsInputsV3) -> ([f32; OBS_DIM_V2], [f32; COND_DIM_V2]) {
    let mut obs = [0.0f32; OBS_DIM_V2];
    encode_core(inp, false, &mut obs);
    let mut cond = [0.0f32; COND_DIM_V2];
    cond.copy_from_slice(&obs[COND_OFFSET_IN_OBS..]);
    (obs, cond)
}

fn arch_index(a: Archetype) -> usize {
    match a {
        Archetype::Guard => 0,
        Archetype::Merchant => 1,
        Archetype::Civilian => 2,
        Archetype::Hostile => 3,
        Archetype::Player => 4,
    }
}

pub fn default_activity_kind(agent: &NpcAgent) -> ActivityKind {
    match agent.activity.activity_id.as_str() {
        "routine:shelter" => ActivityKind::Sleep,
        "tend_stall" => ActivityKind::Shop,
        _ => match agent.archetype {
            Archetype::Guard => ActivityKind::Patrol,
            Archetype::Merchant => ActivityKind::Shop,
            _ => ActivityKind::Work,
        },
    }
}

/// Stateful gatherer (keeps the previous facing for angular velocity, like the v2 encoder).
/// Reuses one [`ObsInputsV3`] buffer so the per-NPC hot path does not allocate after warm-up.
#[derive(Default)]
pub struct ObsGathererV3 {
    last_facing: HashMap<String, (i64, f64)>,
    pub buf: ObsInputsV3,
}

impl ObsGathererV3 {
    pub fn reset(&mut self) {
        self.last_facing.clear();
    }

    /// Fill `self.buf` from the NPC's *own* beliefs + static geometry (never other minds).
    pub fn gather(&mut self, agent: &NpcAgent, world: &World, ex: &V3Extras) -> &ObsInputsV3 {
        let tick = world.tick;
        let body = &world.bodies[&agent.npc_id];
        let (px, py, sf) = (body.x, body.y, body.facing);
        let inp = &mut self.buf;
        inp.world_size = [world.width, world.height];
        inp.self_pos = [px, py];
        inp.self_vel = [body.vx, body.vy];
        inp.facing = sf;

        inp.obstacles.clear();
        for o in world.obstacle_order.iter().filter_map(|id| world.obstacles.get(id)) {
            if o.blocks_movement
                && px >= o.min_x - RAY_RANGE_M
                && px <= o.max_x + RAY_RANGE_M
                && py >= o.min_y - RAY_RANGE_M
                && py <= o.max_y + RAY_RANGE_M
            {
                inp.obstacles.push(o.box_tuple());
            }
        }

        inp.ang_vel = match self.last_facing.get_mut(&agent.npc_id) {
            Some(slot) => {
                let av = if slot.0 == tick - 1 { wrap_angle(sf - slot.1) / DT } else { 0.0 };
                *slot = (tick, sf);
                av
            }
            None => {
                self.last_facing.insert(agent.npc_id.clone(), (tick, sf));
                0.0
            }
        };

        let mut alert = ((agent.activity.tier as i32 - 1) as f32) / 3.0;
        for lk in agent.beliefs.lkps.values() {
            if lk.phase == "elevated_alert" {
                alert = alert.max(1.0 / 3.0);
            } else if lk.phase == "active_search" || lk.phase == "tracking" {
                alert = alert.max(2.0 / 3.0);
            }
        }
        inp.alert = alert;
        inp.busy = agent.speaking
            || matches!(agent.activity.activity_id.as_str(), "tend_stall" | "read_notice")
            || (agent.activity.tier == SalienceTier::PersonalHabit && agent.activity.weight >= 0.8);

        // Threat + neighbours (same tie-breaking as v2).
        let mut threat: Option<[f64; 2]> = None;
        let mut best_d = f64::INFINITY;
        let mut best_tid: &str = "";
        if let Some(ref att) = agent.beliefs.attacked
            && tick - att.tick <= 45 {
                let p_att = agent.beliefs.entity_pos(&att.attacker_id).unwrap_or(att.position);
                threat = Some(p_att);
                best_d = (p_att[0] - px).hypot(p_att[1] - py);
            }
        let mut neigh: [(f64, &str, [f64; 2], [f64; 2]); 4] = [(f64::INFINITY, "", [0.0; 2], [0.0; 2]); 4];
        let mut n_neigh = 0usize;
        let mut crowd = 0u32;
        let mut looking = false;
        for (eid, e) in &agent.beliefs.entities {
            if eid == &agent.npc_id {
                continue;
            }
            let age = agent.beliefs.tick - e.last_seen_tick;
            let d = (e.position[0] - px).hypot(e.position[1] - py);
            if age == 0 && agent.beliefs.visible_now.contains(eid) {
                if d <= CROWD_RADIUS_M {
                    crowd += 1;
                }
                if eid == "player" && d <= LOOK_RANGE_M && d > 1e-6 {
                    let to_me = (py - e.position[1]).atan2(px - e.position[0]);
                    looking = wrap_angle(e.facing - to_me).abs() <= LOOK_HALF_ANGLE_DEG.to_radians();
                }
            }
            if age > 15 {
                continue;
            }
            if age <= 10 && d <= SOCIAL_RANGE_M {
                // insertion into the 4 nearest (distance, id)
                let cand = (d, eid.as_str(), e.position, e.velocity);
                let mut pos = n_neigh.min(4);
                while pos > 0 && (cand.0 < neigh[pos - 1].0 || (cand.0 == neigh[pos - 1].0 && cand.1 < neigh[pos - 1].1)) {
                    pos -= 1;
                }
                if pos < 4 {
                    let end = n_neigh.min(3);
                    for j in (pos..end).rev() {
                        neigh[j + 1] = neigh[j];
                    }
                    neigh[pos] = cand;
                    n_neigh = (n_neigh + 1).min(4);
                }
            }
            if (e.is_hostile() || agent.beliefs.suspicion.get(eid).copied().unwrap_or(0.0) >= 0.5)
                && (d < best_d || ((d - best_d).abs() < 1e-9 && (best_tid.is_empty() || eid.as_str() < best_tid)))
            {
                best_d = d;
                best_tid = eid.as_str();
                threat = Some(e.position);
            }
        }
        inp.threat = threat;
        inp.neighbors.clear();
        for n in neigh.iter().take(n_neigh) {
            inp.neighbors.push(NeighborInput { pos: n.2, vel: n.3 });
        }
        inp.crowd_count = crowd;
        inp.player_looking_at_me = looking;

        inp.lkp = agent
            .beliefs
            .lkps
            .values()
            .min_by(|a, b| {
                let da = (a.last_known_pos[0] - px).hypot(a.last_known_pos[1] - py);
                let db = (b.last_known_pos[0] - px).hypot(b.last_known_pos[1] - py);
                da.total_cmp(&db).then_with(|| a.entity_id.cmp(&b.entity_id))
            })
            .map(|lk| LkpInput {
                pos: lk.last_known_pos,
                confidence: lk.confidence,
                age_ticks: tick - lk.last_seen_tick,
                span_ticks: lk.alert_decay_until_tick - lk.last_seen_tick,
            });

        inp.intent_target = intent_target(agent, tick);
        inp.activity_target = agent.activity.target_pos;
        inp.cover = nearest_cover(world, [px, py], threat);

        inp.traits = [
            agent.persona.bravery,
            agent.persona.irritability,
            agent.persona.curiosity,
            agent.persona.caution,
            agent.persona.loyalty,
        ];
        inp.archetype_idx = arch_index(agent.archetype);
        let fr = focal_rel(agent);
        inp.rel = [fr.trust, fr.fear, fr.grudge];
        inp.intent = agent.current_intent.as_ref().map(|it| IntentInput {
            vocab_idx: INTENT_VOCAB.iter().position(|&s| s == it.intent).unwrap_or(INTENT_VOCAB.len() - 1),
            stance: it.stance.as_array(),
        });
        inp.broadcast = agent.broadcast.as_ref().map(|bc| BroadcastInput {
            origin: bc.origin_pos,
            urgency: bc.urgency,
            type_idx: BROADCAST_TYPES.iter().position(|&s| s == bc.event_type).map(|i| i + 1).unwrap_or(0),
        });
        let sm = agent.intent_staleness_ms(tick);
        inp.staleness_ms = if sm.is_finite() { Some(sm) } else { None };
        inp.stress = agent.internal.stress;
        inp.pace = agent.persona.pace;
        inp.linger = agent.persona.linger;
        inp.performing = matches!(agent.activity.activity_id.as_str(), "routine:perform" | "routine:shelter");

        inp.activity_kind = ex.activity_kind.unwrap_or_else(|| default_activity_kind(agent)).index();
        inp.guard_post = ex.guard_post;
        inp.safe_exit = ex.safe_exit;
        inp.zone_danger = ex.zone_danger;
        inp.minutes_of_day = ex.minutes_of_day;
        &self.buf
    }
}

fn intent_target(agent: &NpcAgent, tick: i64) -> Option<[f64; 2]> {
    let it = agent.current_intent.as_ref()?;
    if agent.intent_staleness_ms(tick) > INTENT_STALE_MS {
        return None;
    }
    if let Some(ref tid) = it.target_id
        && let Some(e) = agent.beliefs.entities.get(tid)
            && tick - e.last_seen_tick <= 30 {
                return Some(e.position);
            }
    it.target_pos
}

fn nearest_cover(world: &World, pos: [f64; 2], threat: Option<[f64; 2]>) -> Option<[f64; 2]> {
    let mut best: Option<[f64; 2]> = None;
    let mut best_d = f64::INFINITY;
    for id in &world.obstacle_order {
        let o = &world.obstacles[id];
        if o.kind != "cover" && o.kind != "crates" {
            continue;
        }
        let p = if let Some(th) = threat {
            let cx = (o.min_x + o.max_x) * 0.5;
            let cy = (o.min_y + o.max_y) * 0.5;
            let ax = cx - th[0];
            let ay = cy - th[1];
            let n = ax.hypot(ay).max(1.0);
            let hx = (o.max_x - o.min_x) * 0.5;
            let hy = (o.max_y - o.min_y) * 0.5;
            [cx + (ax / n) * (hx + 0.6), cy + (ay / n) * (hy + 0.6)]
        } else {
            [pos[0].clamp(o.min_x, o.max_x), pos[1].clamp(o.min_y, o.max_y)]
        };
        let d = (p[0] - pos[0]).hypot(p[1] - pos[1]);
        if d < best_d && d <= RAY_RANGE_M {
            best_d = d;
            best = Some(p);
        }
    }
    best
}

fn focal_rel(agent: &NpcAgent) -> crate::sim::mind::RelState {
    if let Some(ref it) = agent.current_intent
        && let Some(ref tid) = it.target_id
            && let Some(r) = agent.relationships.get(tid) {
                return r.clone();
            }
    if let Some(ref att) = agent.beliefs.attacked
        && let Some(r) = agent.relationships.get(&att.attacker_id) {
            return r.clone();
        }
    agent.rel_player()
}

//! Exact 111-d `obs` + 55-d `cond` egocentric encoder matching `npc_bench/obs_encoder.py`.

use crate::ml::s1_gru::{COND_DIM, OBS_DIM, SPEED_NORM, STALENESS_MAX_MS};
use crate::sim::mind::NpcAgent;
use crate::sim::types::{Archetype, DT, SalienceTier, clamp_f32, wrap_angle};
use crate::sim::world::World;
use std::collections::HashMap;
use std::f64::consts::TAU;

const N_RAYS: usize = 16;
const RAY_RANGE_M: f64 = 5.0;
const BELIEF_RANGE_M: f64 = 12.0;
const SOCIAL_RANGE_M: f64 = 6.0;
const ANG_VEL_NORM: f64 = 10.0;

const INTENT_VOCAB: [&str; 21] = [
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

const BROADCAST_TYPES: [&str; 6] = [
    "theft_shout",
    "attack_shout",
    "threaten_shout",
    "panic",
    "hazard",
    "brawl",
];

fn intent_index(name: &str) -> usize {
    INTENT_VOCAB
        .iter()
        .position(|&s| s == name)
        .unwrap_or(INTENT_VOCAB.len() - 1)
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

fn bcast_index(name: &str) -> usize {
    BROADCAST_TYPES
        .iter()
        .position(|&s| s == name)
        .map(|i| i + 1)
        .unwrap_or(0)
}

#[derive(Default)]
pub struct EgocentricObsEncoder {
    last_facing: HashMap<String, (i64, f64)>,
}

impl EgocentricObsEncoder {
    pub fn reset(&mut self) {
        self.last_facing.clear();
    }

    /// Encode one NPC into `(obs[111], cond[55])` and crisis flag `(is_crisis, onset_tick)`.
    pub fn encode_one(&mut self, agent: &NpcAgent, world: &World) -> ([f32; OBS_DIM], [f32; COND_DIM], (bool, i64)) {
        let mut row = [0.0f32; OBS_DIM];
        let body = &world.bodies[&agent.npc_id];
        let px = body.x;
        let py = body.y;
        let sf = body.facing;
        let c = sf.cos();
        let s = sf.sin();
        let tick = world.tick;

        // 1. Geometry [0..16]: 16 egocentric raycasts to nearby static AABBs + world bounds
        let nearby: Vec<[f64; 4]> = world
            .obstacle_order
            .iter()
            .filter_map(|id| world.obstacles.get(id))
            .filter(|o| o.blocks_movement)
            .filter(|o| {
                px >= o.min_x - RAY_RANGE_M
                    && px <= o.max_x + RAY_RANGE_M
                    && py >= o.min_y - RAY_RANGE_M
                    && py <= o.max_y + RAY_RANGE_M
            })
            .map(|o| o.box_tuple())
            .collect();

        #[allow(clippy::needless_range_loop)] // frozen v2 encoder: keep byte-for-byte parity
        for k in 0..N_RAYS {
            let ang = sf + TAU * (k as f64) / (N_RAYS as f64);
            let dx = ang.cos();
            let dy = ang.sin();
            let dxs = if dx.abs() < 1e-12 { 1e-12 } else { dx };
            let dys = if dy.abs() < 1e-12 { 1e-12 } else { dy };
            let tx = if dx > 0.0 { (world.width - px) / dxs } else { -px / dxs };
            let ty = if dy > 0.0 { (world.height - py) / dys } else { -py / dys };
            let mut dist = tx.min(ty).min(RAY_RANGE_M);
            let idx = 1.0 / dxs;
            let idy = 1.0 / dys;
            for &[bx0, by0, bx1, by1] in &nearby {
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
            row[k] = clamp_f32((dist.clamp(0.0, RAY_RANGE_M) / RAY_RANGE_M) as f32, 0.0, 1.0);
        }

        // 2. Self [16..22]
        let i0 = 16;
        let svx = body.vx;
        let svy = body.vy;
        let v_fwd = svx * c + svy * s;
        let v_lat = -svx * s + svy * c;
        let ang_vel = match self.last_facing.get(&agent.npc_id) {
            Some(&(prev_t, prev_f)) if prev_t == tick - 1 => wrap_angle(sf - prev_f) / DT,
            _ => 0.0,
        };
        self.last_facing.insert(agent.npc_id.clone(), (tick, sf));
        let speed = svx.hypot(svy);
        let mut alert = ((agent.activity.tier as i32 - 1) as f32) / 3.0;
        for lk in agent.beliefs.lkps.values() {
            if lk.phase == "elevated_alert" {
                alert = alert.max(1.0 / 3.0);
            } else if lk.phase == "active_search" || lk.phase == "tracking" {
                alert = alert.max(2.0 / 3.0);
            }
        }
        let busy = agent.speaking
            || matches!(agent.activity.activity_id.as_str(), "tend_stall" | "read_notice")
            || (agent.activity.tier == SalienceTier::PersonalHabit && agent.activity.weight >= 0.8);
        row[i0] = clamp_f32((v_fwd / SPEED_NORM as f64) as f32, -1.0, 1.0);
        row[i0 + 1] = clamp_f32((v_lat / SPEED_NORM as f64) as f32, -1.0, 1.0);
        row[i0 + 2] = clamp_f32((ang_vel / ANG_VEL_NORM) as f32, -1.0, 1.0);
        row[i0 + 3] = clamp_f32((speed / SPEED_NORM as f64) as f32, 0.0, 1.0);
        row[i0 + 4] = clamp_f32(alert, 0.0, 1.0);
        row[i0 + 5] = if busy { 1.0 } else { 0.0 };

        // 3. Beliefs [22..40] + Social [40..56]
        let mut threat: Option<[f64; 2]> = None;
        let mut best_d = f64::INFINITY;
        let mut best_tid = String::new();
        if let Some(ref att) = agent.beliefs.attacked
            && tick - att.tick <= 45 {
                let p_att = agent.beliefs.entity_pos(&att.attacker_id).unwrap_or(att.position);
                threat = Some(p_att);
                best_d = (p_att[0] - px).hypot(p_att[1] - py);
            }
        let mut neigh: Vec<(f64, &str)> = Vec::new();
        for (eid, e) in &agent.beliefs.entities {
            if eid == &agent.npc_id {
                continue;
            }
            let age = agent.beliefs.tick - e.last_seen_tick;
            if age > 15 {
                continue;
            }
            let d = (e.position[0] - px).hypot(e.position[1] - py);
            if age <= 10 && d <= SOCIAL_RANGE_M {
                neigh.push((d, eid.as_str()));
            }
            if (e.is_hostile() || agent.beliefs.suspicion.get(eid).copied().unwrap_or(0.0) >= 0.5)
                && (d < best_d || ((d - best_d).abs() < 1e-9 && (best_tid.is_empty() || eid.as_str() < best_tid.as_str()))) {
                    best_d = d;
                    best_tid = eid.clone();
                    threat = Some(e.position);
                }
        }

        let b0 = 22;
        if let Some(th) = threat {
            put_target(&mut row, b0, [px, py], th, c, s);
        }
        if let Some(lk) = agent
            .beliefs
            .lkps
            .values()
            .min_by(|a, b| {
                let da = (a.last_known_pos[0] - px).hypot(a.last_known_pos[1] - py);
                let db = (b.last_known_pos[0] - px).hypot(b.last_known_pos[1] - py);
                da.total_cmp(&db).then_with(|| a.entity_id.cmp(&b.entity_id))
            })
        {
            put_target(&mut row, b0 + 4, [px, py], lk.last_known_pos, c, s);
            let span = (lk.alert_decay_until_tick - lk.last_seen_tick).max(1) as f32;
            row[b0 + 8] = clamp_f32(lk.confidence, 0.0, 1.0);
            row[b0 + 9] = clamp_f32(((tick - lk.last_seen_tick) as f32) / span, 0.0, 1.0);
        }
        let itgt = intent_target(agent, tick);
        if let Some(it) = itgt {
            put_target(&mut row, b0 + 10, [px, py], it, c, s);
        }
        // Cover point [b0 + 14..18] (nearest crates/cover obstacle)
        if let Some(cov) = nearest_cover(world, [px, py], threat) {
            put_target(&mut row, b0 + 14, [px, py], cov, c, s);
        }

        // Social [40..56]: 4 nearest neighbours
        neigh.sort_by(|a, b| a.0.total_cmp(&b.0).then_with(|| a.1.cmp(b.1)));
        let s0 = 40;
        for (k, &(_d, eid)) in neigh.iter().take(4).enumerate() {
            let e = &agent.beliefs.entities[eid];
            let dx = e.position[0] - px;
            let dy = e.position[1] - py;
            let dvx = e.velocity[0] - svx;
            let dvy = e.velocity[1] - svy;
            let j = s0 + 4 * k;
            row[j] = clamp_f32(((dx * c + dy * s) / SOCIAL_RANGE_M) as f32, -1.0, 1.0);
            row[j + 1] = clamp_f32(((-dx * s + dy * c) / SOCIAL_RANGE_M) as f32, -1.0, 1.0);
            row[j + 2] = clamp_f32(((dvx * c + dvy * s) / SPEED_NORM as f64) as f32, -2.0, 2.0);
            row[j + 3] = clamp_f32(((-dvx * s + dvy * c) / SPEED_NORM as f64) as f32, -2.0, 2.0);
        }

        // 4. Conditioning [56..111]
        let cb = 56;
        // traits(5)
        row[cb] = agent.persona.bravery;
        row[cb + 1] = agent.persona.irritability;
        row[cb + 2] = agent.persona.curiosity;
        row[cb + 3] = agent.persona.caution;
        row[cb + 4] = agent.persona.loyalty;
        // archetype(5)
        row[cb + 5 + arch_index(agent.archetype)] = 1.0;
        // memory(3)
        let focal_rel = focal_rel(agent);
        row[cb + 10] = clamp_f32(focal_rel.trust, -1.0, 1.0);
        row[cb + 11] = clamp_f32(focal_rel.fear, 0.0, 1.0);
        row[cb + 12] = clamp_f32(focal_rel.grudge, 0.0, 1.0);
        // intent(21) + stance(4)
        if let Some(ref it) = agent.current_intent {
            row[cb + 13 + intent_index(&it.intent)] = 1.0;
            let st = it.stance.as_array();
            for k in 0..4 {
                row[cb + 34 + k] = clamp_f32(st[k], 0.0, 1.0);
            }
        } else {
            row[cb + 13] = 1.0;
        }
        // broadcast(5)
        if let Some(ref bc) = agent.broadcast {
            let b_idx = cb + 38;
            let dx = bc.origin_pos[0] - px;
            let dy = bc.origin_pos[1] - py;
            let rx = dx * c + dy * s;
            let ry = -dx * s + dy * c;
            row[b_idx] = 1.0;
            row[b_idx + 1] = clamp_f32(((rx / BELIEF_RANGE_M) * 0.75) as f32, -1.0, 1.0);
            row[b_idx + 2] = clamp_f32(((ry / BELIEF_RANGE_M) * 0.75) as f32, -1.0, 1.0);
            row[b_idx + 3] = clamp_f32(bc.urgency, 0.0, 1.0);
            row[b_idx + 4] = (bcast_index(&bc.event_type) as f32) / (BROADCAST_TYPES.len() as f32);
        }
        // staleness_pe(8)
        let pe0 = cb + 43;
        let sm = agent.intent_staleness_ms(tick);
        let sv = if sm.is_finite() {
            clamp_f32(sm, 0.0, STALENESS_MAX_MS) / STALENESS_MAX_MS
        } else {
            1.0
        };
        for k in 0..4 {
            let w = 0.5 * std::f32::consts::PI * (2.0f32).powi(k as i32);
            let ws = w * sv;
            row[pe0 + 2 * k] = ws.sin();
            row[pe0 + 2 * k + 1] = ws.cos();
        }
        // internal(1: stress)
        row[cb + 51] = clamp_f32(agent.internal.stress, 0.0, 1.0);
        // routine(3: pace, linger, performing_activity)
        row[cb + 52] = clamp_f32(agent.persona.pace, 0.0, 1.0);
        row[cb + 53] = clamp_f32(agent.persona.linger, 0.0, 1.0);
        row[cb + 54] = if matches!(
            agent.activity.activity_id.as_str(),
            "routine:perform" | "routine:shelter"
        ) {
            1.0
        } else {
            0.0
        };

        let mut cond = [0.0f32; COND_DIM];
        cond.copy_from_slice(&row[56..111]);

        let crisis = if let Some(ref att) = agent.beliefs.attacked {
            if tick - att.tick <= 18 && tick >= att.tick {
                (true, att.tick)
            } else if agent.activity.tier >= SalienceTier::Survival {
                (true, tick)
            } else {
                (false, -1)
            }
        } else if agent.activity.tier >= SalienceTier::Survival {
            (true, tick)
        } else {
            (false, -1)
        };

        (row, cond, crisis)
    }
}

fn put_target(row: &mut [f32; OBS_DIM], i: usize, pos: [f64; 2], target: [f64; 2], c: f64, s: f64) {
    let dx = target[0] - pos[0];
    let dy = target[1] - pos[1];
    let lx = dx * c + dy * s;
    let ly = -dx * s + dy * c;
    row[i] = clamp_f32((lx / BELIEF_RANGE_M) as f32, -1.0, 1.0);
    row[i + 1] = clamp_f32((ly / BELIEF_RANGE_M) as f32, -1.0, 1.0);
    row[i + 2] = clamp_f32((dx.hypot(dy) / BELIEF_RANGE_M) as f32, 0.0, 1.0);
    row[i + 3] = 1.0;
}

fn intent_target(agent: &NpcAgent, tick: i64) -> Option<[f64; 2]> {
    let it = agent.current_intent.as_ref()?;
    if agent.intent_staleness_ms(tick) > 8000.0 {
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

//! Snapshot interpolation for NPCs and zero-rubberband client-side prediction for Kael.
//!
//! * **Render clock.** NPCs are rendered on a strictly monotonic, PLL-disciplined server-time clock
//!   (`SnapshotBuffer::advance_clock`) that is advanced once per render frame by the local frame
//!   delta times a smoothly varying playback rate (0.92..1.08, slowing toward 0.5 while starved).
//!   The playback delay adapts to measured inter-arrival jitter (105..185 ms). Time never moves
//!   backwards and never leaps, regardless of packet arrival order or GC/GIL hiccups.
//! * **Overshoot-free interpolation.** Bracketing snapshots are blended with a Fritsch–Carlson
//!   tangent-clamped cubic Hermite per axis, which is monotone and never leaves the
//!   `[min(a, b), max(a, b)]` box. Extrapolation is capped at `MAX_EXTRAP_MS` with decaying velocity.
//! * **Presentation filter.** `NpcVisualFilter` tracks each sampled pose with a 24 ms exponential
//!   filter whose catch-up speed is bounded, so extrapolation → interpolation transitions never pop.
//! * **Player prediction.** Kael moves locally every frame with a 28 m/s² acceleration model and
//!   sub-stepped circle-vs-AABB sliding (`PLAYER_RADIUS` == the server body radius). Every `move`
//!   command carries `(seq, x, y, yaw)` and is recorded in a 64-entry history; server echoes are
//!   compared against the position *at that seq*, so latency can never pull Kael backwards.

use crate::protocol::{ColliderMeta, DoorState, LayoutMeta, WorldStateFrame};
use bevy::prelude::*;
use std::collections::{HashMap, VecDeque};

pub const MAX_SNAPSHOTS: usize = 24;
/// Base playback delay behind the newest server snapshot.
pub const BASE_DELAY_MS: f64 = 105.0;
/// Upper bound for the jitter-adaptive playback delay.
pub const MAX_DELAY_MS: f64 = 185.0;
/// Extra delay per ms of inter-arrival jitter (EMA).
pub const JITTER_DELAY_GAIN: f64 = 2.5;
pub const MAX_EXTRAP_MS: f64 = 60.0;
/// Lead beyond which the render clock re-anchors (extreme stall / server restart recovery).
pub const REANCHOR_LEAD_MS: f64 = 600.0;
pub const PLL_GAIN_PER_MS: f64 = 0.0018;
pub const RATE_MIN: f64 = 0.92;
pub const RATE_MAX: f64 = 1.08;
pub const STARVED_RATE: f64 = 0.50;
/// Time constant of the playback-rate smoother (critically damped PLL with the gain above).
pub const RATE_SMOOTH_MS: f64 = 150.0;
pub const HERMITE_MAX_SPAN_MS: f64 = 250.0;
pub const HERMITE_MAX_JUMP_M: f32 = 1.5;

/// NPC presentation filter time constant (s).
pub const VISUAL_TAU_S: f32 = 0.024;
/// Gap beyond which the presentation filter snaps (teleport / spawn).
pub const VISUAL_SNAP_M: f32 = 2.5;
/// Presentation catch-up budget: `VISUAL_SPEED_SLACK * |v| + VISUAL_CATCHUP_MPS` (+ extra for big gaps).
pub const VISUAL_SPEED_SLACK: f32 = 1.35;
pub const VISUAL_CATCHUP_MPS: f32 = 0.6;
pub const VISUAL_BIG_GAP_M: f32 = 0.6;

pub const WALK_SPEED: f32 = 2.85;
pub const SPRINT_SPEED: f32 = 4.2;
/// Exactly the server body radius (`npc_bench/world.py` Body.radius).
pub const PLAYER_RADIUS: f32 = 0.30;
pub const PLAYER_ACCEL: f32 = 28.0;
pub const WORLD_MIN: f32 = 0.4;
pub const WORLD_MAX: f32 = 19.6;
pub const SHORE_Y: f32 = 2.25;
pub const PIER_MIN_X: f32 = 15.45;
pub const PIER_MAX_X: f32 = 18.35;

/// Interval between position-carrying `move` commands while Kael is moving.
pub const MOVE_SEND_INTERVAL_MS: f64 = 33.0;
pub const SENT_HISTORY_LEN: usize = 64;
/// Server/client disagreement below this is ignored (never fight harmless drift).
pub const RECONCILE_DEADZONE_M: f32 = 0.25;
pub const RECONCILE_SNAP_M: f32 = 1.8;
pub const CORRECTION_RATE: f32 = 8.0;
pub const CORRECTION_MAX_MPS: f32 = 1.5;

/// Dodge roll: a crisp fixed-length burst dash.
pub const DODGE_DURATION_S: f32 = 0.34;
pub const DODGE_SPEED: f32 = 7.4;
/// Time from dodge start until the next dodge may begin.
pub const DODGE_COOLDOWN_S: f32 = 0.62;
pub const DODGE_STAMINA_COST: f32 = 20.0;

#[derive(Debug, Clone, Copy, Default)]
pub struct Kin {
    pub pos: Vec2,
    pub vel: Vec2,
    pub body_yaw: f32,
    pub head_yaw: f32,
}

#[derive(Debug, Clone)]
pub struct Snapshot {
    pub ts_ms: f64,
    pub npcs: HashMap<String, Kin>,
}

#[derive(Resource)]
pub struct SnapshotBuffer {
    pub snaps: VecDeque<Snapshot>,
    pub last_tick: Option<i64>,
    pub flushes: u32,
    /// Bumped on every clear/flush so presentation filters re-seed.
    pub generation: u32,
    /// Measured snapshot arrival rate (Hz), EMA.
    pub arrival_hz: f32,
    /// Monotonic render clock in server milliseconds.
    pub render_ts_ms: Option<f64>,
    /// Jitter-adaptive playback delay.
    pub target_delay_ms: f64,
    /// Newest buffered server timestamp.
    pub latest_server_ts_ms: f64,
    /// Inter-arrival jitter EMA (RFC 3550 style).
    pub jitter_ms: f64,
    pub playback_rate: f64,
    pub reanchors: u32,
    last_arrival_ms: Option<f64>,
    last_pair: Option<(f64, f64)>,
}

impl Default for SnapshotBuffer {
    fn default() -> Self {
        Self {
            snaps: VecDeque::new(),
            last_tick: None,
            flushes: 0,
            generation: 0,
            arrival_hz: 0.0,
            render_ts_ms: None,
            target_delay_ms: BASE_DELAY_MS,
            latest_server_ts_ms: 0.0,
            jitter_ms: 0.0,
            playback_rate: 1.0,
            reanchors: 0,
            last_arrival_ms: None,
            last_pair: None,
        }
    }
}

pub fn wrap_angle(a: f32) -> f32 {
    let mut a = (a + std::f32::consts::PI).rem_euclid(std::f32::consts::TAU) - std::f32::consts::PI;
    if a < -std::f32::consts::PI {
        a += std::f32::consts::TAU;
    }
    a
}

pub fn lerp_angle(a: f32, b: f32, t: f32) -> f32 {
    wrap_angle(a + wrap_angle(b - a) * t)
}

/// Fritsch–Carlson monotone cubic Hermite on one axis. `m0`/`m1` are tangents in position units
/// over the whole interval. The result is monotone in `t` and stays inside `[min(p0,p1), max(p0,p1)]`.
pub fn monotone_hermite(p0: f32, p1: f32, m0: f32, m1: f32, t: f32) -> f32 {
    let delta = p1 - p0;
    let (mut m0, mut m1) = (m0, m1);
    if delta.abs() < 1e-4 {
        m0 = 0.0;
        m1 = 0.0;
    } else {
        if m0 * delta <= 0.0 || !m0.is_finite() {
            m0 = 0.0;
        }
        if m1 * delta <= 0.0 || !m1.is_finite() {
            m1 = 0.0;
        }
        let a = m0 / delta;
        let b = m1 / delta;
        let s = a * a + b * b;
        if s > 9.0 {
            let tau = 3.0 / s.sqrt();
            m0 = tau * a * delta;
            m1 = tau * b * delta;
        }
    }
    let t = t.clamp(0.0, 1.0);
    let t2 = t * t;
    let t3 = t2 * t;
    let h00 = 2.0 * t3 - 3.0 * t2 + 1.0;
    let h10 = t3 - 2.0 * t2 + t;
    let h01 = -2.0 * t3 + 3.0 * t2;
    let h11 = t3 - t2;
    let v = p0 * h00 + m0 * h10 + p1 * h01 + m1 * h11;
    v.clamp(p0.min(p1), p0.max(p1))
}

impl SnapshotBuffer {
    pub fn clear(&mut self) {
        self.snaps.clear();
        self.last_tick = None;
        self.render_ts_ms = None;
        self.last_pair = None;
        self.playback_rate = 1.0;
        self.generation = self.generation.wrapping_add(1);
    }

    /// Push a new state frame. Returns `true` when the buffer was flushed (world reset).
    pub fn push(&mut self, frame: &WorldStateFrame, recv_ms: f64) -> bool {
        let mut flushed = false;
        if let Some(last) = self.last_tick {
            if frame.tick < last - 5 {
                self.clear();
                self.flushes += 1;
                flushed = true;
            } else if frame.tick <= last {
                return false; // duplicate / out-of-order
            }
        }
        if let Some(prev) = self.last_arrival_ms {
            let dt = (recv_ms - prev).max(1.0);
            let inst = (1000.0 / dt) as f32;
            self.arrival_hz = if self.arrival_hz <= 0.0 {
                inst
            } else {
                self.arrival_hz + (inst - self.arrival_hz) * 0.08
            };
        }
        self.last_arrival_ms = Some(recv_ms);
        self.last_tick = Some(frame.tick);

        let server_ms = frame.server_ts_ms.unwrap_or(recv_ms);
        if let Some((prev_recv, prev_srv)) = self.last_pair {
            let d = ((recv_ms - prev_recv) - (server_ms - prev_srv))
                .abs()
                .min(400.0);
            self.jitter_ms += (d - self.jitter_ms) / 16.0;
            self.target_delay_ms = (BASE_DELAY_MS + JITTER_DELAY_GAIN * self.jitter_ms)
                .clamp(BASE_DELAY_MS, MAX_DELAY_MS);
        }
        self.last_pair = Some((recv_ms, server_ms));

        let npcs = frame
            .npcs
            .iter()
            .map(|n| {
                (
                    n.id.clone(),
                    Kin {
                        pos: Vec2::new(n.pos[0], n.pos[1]),
                        vel: Vec2::new(n.vel[0], n.vel[1]),
                        body_yaw: n.body_yaw,
                        head_yaw: n.head_yaw,
                    },
                )
            })
            .collect();
        // Keep strictly increasing timestamps.
        let mut ts = server_ms;
        if let Some(back) = self.snaps.back()
            && ts <= back.ts_ms
        {
            ts = back.ts_ms + 1.0;
        }
        self.snaps.push_back(Snapshot { ts_ms: ts, npcs });
        self.latest_server_ts_ms = ts;
        while self.snaps.len() > MAX_SNAPSHOTS {
            self.snaps.pop_front();
        }
        flushed
    }

    /// Advance the strictly monotonic PLL render clock by one render frame of `dt_ms`.
    pub fn advance_clock(&mut self, dt_ms: f64) -> Option<f64> {
        if self.snaps.is_empty() {
            return self.render_ts_ms;
        }
        let latest = self.latest_server_ts_ms;
        let Some(r) = self.render_ts_ms else {
            let r0 = latest - self.target_delay_ms;
            self.render_ts_ms = Some(r0);
            self.playback_rate = 1.0;
            return Some(r0);
        };
        if !dt_ms.is_finite() || dt_ms <= 0.0 {
            return Some(r);
        }
        let lead = latest - r;
        if lead > REANCHOR_LEAD_MS {
            // Extreme stall recovery: jump forward (never backward) to the nominal delay.
            let r0 = (latest - self.target_delay_ms).max(r);
            self.render_ts_ms = Some(r0);
            self.playback_rate = 1.0;
            self.reanchors += 1;
            return Some(r0);
        }
        let target_rate = if lead >= 0.0 {
            (1.0 + (lead - self.target_delay_ms) * PLL_GAIN_PER_MS).clamp(RATE_MIN, RATE_MAX)
        } else {
            // Starving (running ahead of the newest snapshot): ease down toward STARVED_RATE.
            let s = (-lead / MAX_EXTRAP_MS).clamp(0.0, 1.0);
            RATE_MIN + (STARVED_RATE - RATE_MIN) * s
        };
        let k = 1.0 - (-dt_ms / RATE_SMOOTH_MS).exp();
        self.playback_rate += (target_rate - self.playback_rate) * k;
        if lead < 0.0 {
            self.playback_rate = self.playback_rate.min(RATE_MIN);
        }
        let rate = self.playback_rate.clamp(STARVED_RATE, RATE_MAX);
        let next = (r + dt_ms * rate).min(latest + MAX_EXTRAP_MS).max(r);
        self.render_ts_ms = Some(next);
        Some(next)
    }

    /// Interpolated / extrapolated kinematics for one NPC at server time `render_ts`.
    pub fn sample(&self, id: &str, render_ts: f64) -> Option<Kin> {
        let n = self.snaps.len();
        if n == 0 {
            return None;
        }
        // Newest snapshot at or before render_ts that contains the npc.
        let mut a_idx: Option<usize> = None;
        for i in (0..n).rev() {
            if self.snaps[i].ts_ms <= render_ts && self.snaps[i].npcs.contains_key(id) {
                a_idx = Some(i);
                break;
            }
        }
        let Some(ai) = a_idx else {
            // Older than everything buffered: hold the oldest known pose.
            return self.snaps.iter().find_map(|s| s.npcs.get(id).copied());
        };
        let a = &self.snaps[ai];
        let ka = a.npcs[id];
        let b = self
            .snaps
            .iter()
            .skip(ai + 1)
            .find(|s| s.npcs.contains_key(id));
        match b {
            Some(b) => {
                let kb = b.npcs[id];
                let span_ms = (b.ts_ms - a.ts_ms).max(1e-3);
                let t = ((render_ts - a.ts_ms) / span_ms).clamp(0.0, 1.0) as f32;
                let jump = ka.pos.distance(kb.pos);
                let pos = if span_ms > HERMITE_MAX_SPAN_MS || jump > HERMITE_MAX_JUMP_M {
                    ka.pos.lerp(kb.pos, t)
                } else {
                    let h = (span_ms / 1000.0) as f32;
                    Vec2::new(
                        monotone_hermite(ka.pos.x, kb.pos.x, ka.vel.x * h, kb.vel.x * h, t),
                        monotone_hermite(ka.pos.y, kb.pos.y, ka.vel.y * h, kb.vel.y * h, t),
                    )
                };
                Some(Kin {
                    pos,
                    vel: ka.vel.lerp(kb.vel, t),
                    body_yaw: lerp_angle(ka.body_yaw, kb.body_yaw, t),
                    head_yaw: lerp_angle(ka.head_yaw, kb.head_yaw, t),
                })
            }
            None => {
                // Ahead of the newest snapshot: extrapolate with gently decaying velocity.
                let dt_ms = (render_ts - a.ts_ms).clamp(0.0, MAX_EXTRAP_MS);
                let tau = 0.1f32;
                let dt = (dt_ms / 1000.0) as f32;
                let disp = tau * (1.0 - (-dt / tau).exp());
                let decay = (-dt / tau).exp();
                Some(Kin {
                    pos: ka.pos + ka.vel * disp,
                    vel: ka.vel * decay,
                    ..ka
                })
            }
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Per-NPC presentation filter
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy)]
struct VisualState {
    pos: Vec2,
    vel: Vec2,
    body_yaw: f32,
    head_yaw: f32,
}

/// Smooth per-NPC presentation layer on top of `SnapshotBuffer::sample`.
#[derive(Resource, Default)]
pub struct NpcVisualFilter {
    states: HashMap<String, VisualState>,
    generation: Option<u32>,
}

impl NpcVisualFilter {
    /// Track `target` for `id`. Seeds (bypasses smoothing) on spawn or when `generation` changes.
    pub fn update(&mut self, id: &str, target: Kin, dt: f32, generation: u32) -> Kin {
        if self.generation != Some(generation) {
            self.states.clear();
            self.generation = Some(generation);
        }
        let seed = VisualState {
            pos: target.pos,
            vel: target.vel,
            body_yaw: target.body_yaw,
            head_yaw: target.head_yaw,
        };
        let st = self.states.entry(id.to_string()).or_insert(seed);
        let gap = target.pos - st.pos;
        let gap_len = gap.length();
        if gap_len > VISUAL_SNAP_M || !gap_len.is_finite() {
            *st = seed;
        } else if dt > 0.0 {
            let k = 1.0 - (-dt / VISUAL_TAU_S).exp();
            let budget_mps = VISUAL_SPEED_SLACK * target.vel.length()
                + VISUAL_CATCHUP_MPS
                + 2.0 * (gap_len - VISUAL_BIG_GAP_M).max(0.0);
            let step = (gap * k).clamp_length_max(budget_mps * dt);
            st.pos += step;
            st.vel += (target.vel - st.vel) * k;
            st.body_yaw = lerp_angle(st.body_yaw, target.body_yaw, k);
            st.head_yaw = lerp_angle(st.head_yaw, target.head_yaw, k);
        }
        Kin {
            pos: st.pos,
            vel: st.vel,
            body_yaw: st.body_yaw,
            head_yaw: st.head_yaw,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Collision world
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone)]
pub struct Collider {
    pub id: String,
    pub min: Vec2,
    pub max: Vec2,
    pub kind: String,
    pub blocks: bool,
}

#[derive(Resource, Default)]
pub struct CollisionWorld {
    pub colliders: Vec<Collider>,
    pub from_server: bool,
}

fn col(id: &str, x0: f32, y0: f32, x1: f32, y1: f32, kind: &str, blocks: bool) -> Collider {
    Collider {
        id: id.into(),
        min: Vec2::new(x0, y0),
        max: Vec2::new(x1, y1),
        kind: kind.into(),
        blocks,
    }
}

impl CollisionWorld {
    /// Build from `layout.colliders` when the server provides them; otherwise mirror the exact
    /// obstacle list of `game/backend/world_builder.py` (+ layout stalls/crates/doors).
    pub fn from_layout(layout: &LayoutMeta) -> Self {
        if let Some(list) = &layout.colliders
            && !list.is_empty()
        {
            return Self {
                colliders: list
                    .iter()
                    .map(|c: &ColliderMeta| {
                        col(
                            &c.id,
                            c.min_x,
                            c.min_y,
                            c.max_x,
                            c.max_y,
                            &c.kind,
                            c.blocks_movement,
                        )
                    })
                    .collect(),
                from_server: true,
            };
        }
        let mut v = vec![
            col("tavern_main", 1.8, 15.8, 7.6, 18.8, "building", true),
            col("grain_shed_west", 14.0, 13.7, 15.2, 18.4, "building", true),
            col("grain_shed_north", 15.2, 17.3, 18.8, 18.4, "building", true),
            col("grain_shed_east", 17.7, 13.7, 18.8, 17.3, "building", true),
            col(
                "grain_shed_south_e",
                16.6,
                13.7,
                17.7,
                14.4,
                "building",
                true,
            ),
            col("net_shed_wall", 1.4, 8.6, 3.0, 10.4, "wall", true),
            col("harbor_water_west", 0.0, 0.0, 15.4, 2.2, "water", true),
            col("harbor_water_east", 18.4, 0.0, 20.0, 2.2, "water", true),
        ];
        for c in &layout.crates {
            v.push(col(
                &c.id, c.min_x, c.min_y, c.max_x, c.max_y, "crates", true,
            ));
        }
        for s in &layout.stalls {
            v.push(col(
                &s.id, s.min_x, s.min_y, s.max_x, s.max_y, "stall", true,
            ));
        }
        // The server registers doors with blocks_movement=False (World.add_door), so the
        // fallback mirrors that; server-provided colliders may flag doors as blocking.
        for d in &layout.doors {
            v.push(col(
                &d.id, d.min_x, d.min_y, d.max_x, d.max_y, "door", false,
            ));
        }
        Self {
            colliders: v,
            from_server: false,
        }
    }

    pub fn active<'a>(&'a self, doors: &'a [DoorState]) -> impl Iterator<Item = &'a Collider> + 'a {
        self.colliders.iter().filter(move |c| {
            if !c.blocks {
                return false;
            }
            if c.kind == "door" {
                // Live door state: open doors never block.
                return !doors.iter().any(|d| d.id == c.id && d.is_open);
            }
            true
        })
    }

    /// Outward contact normals touching a circle at `pos` (colliders, world bounds, shoreline).
    pub fn contact_normals(
        &self,
        pos: Vec2,
        radius: f32,
        doors: &[DoorState],
        out: &mut Vec<Vec2>,
    ) {
        const SKIN: f32 = 1e-3;
        out.clear();
        for c in self.active(doors) {
            let cp = pos.clamp(c.min, c.max);
            let d = pos - cp;
            let dist = d.length();
            if dist >= radius + SKIN {
                continue;
            }
            let n = if dist < 1e-6 {
                let pens = [
                    (pos.x - c.min.x, Vec2::NEG_X),
                    (c.max.x - pos.x, Vec2::X),
                    (pos.y - c.min.y, Vec2::NEG_Y),
                    (c.max.y - pos.y, Vec2::Y),
                ];
                pens.iter()
                    .copied()
                    .fold(
                        (f32::MAX, Vec2::ZERO),
                        |acc, p| if p.0 < acc.0 { p } else { acc },
                    )
                    .1
            } else {
                d / dist
            };
            out.push(n);
        }
        if pos.x <= WORLD_MIN + SKIN {
            out.push(Vec2::X);
        }
        if pos.x >= WORLD_MAX - SKIN {
            out.push(Vec2::NEG_X);
        }
        if pos.y <= WORLD_MIN + SKIN
            || (pos.y <= SHORE_Y + SKIN && !(PIER_MIN_X..=PIER_MAX_X).contains(&pos.x))
        {
            out.push(Vec2::Y);
        }
        if pos.y >= WORLD_MAX - SKIN {
            out.push(Vec2::NEG_Y);
        }
    }

    /// Circle-vs-AABB push-out with velocity sliding (mirrors World.step()).
    pub fn resolve(&self, pos: &mut Vec2, vel: &mut Vec2, radius: f32, doors: &[DoorState]) {
        for _ in 0..4 {
            let mut moved = false;
            for c in self.active(doors) {
                let cp = pos.clamp(c.min, c.max);
                let d = *pos - cp;
                let dist = d.length();
                if dist >= radius {
                    continue;
                }
                moved = true;
                let n = if dist < 1e-6 {
                    let pens = [
                        (pos.x - c.min.x, Vec2::NEG_X),
                        (c.max.x - pos.x, Vec2::X),
                        (pos.y - c.min.y, Vec2::NEG_Y),
                        (c.max.y - pos.y, Vec2::Y),
                    ];
                    let (pen, n) = pens.iter().copied().fold((f32::MAX, Vec2::ZERO), |acc, p| {
                        if p.0 < acc.0 { p } else { acc }
                    });
                    *pos += n * (pen + radius);
                    n
                } else {
                    let n = d / dist;
                    *pos += n * (radius - dist);
                    n
                };
                let vn = vel.dot(n);
                if vn < 0.0 {
                    *vel -= n * vn;
                }
            }
            let before = *pos;
            clamp_world(pos);
            if *pos != before {
                moved = true;
                if pos.x != before.x {
                    vel.x = 0.0;
                }
                if pos.y != before.y {
                    vel.y = 0.0;
                }
            }
            if !moved {
                break;
            }
        }
    }
}

/// Clip a velocity against a set of contact planes (slide along one wall; stop dead in a
/// concave crease instead of ping-ponging between the two push-outs).
pub fn clip_velocity(v: Vec2, normals: &[Vec2]) -> Vec2 {
    if normals.iter().all(|n| v.dot(*n) >= 0.0) {
        return v;
    }
    for (i, n) in normals.iter().enumerate() {
        let vn = v.dot(*n);
        if vn >= 0.0 {
            continue;
        }
        let c = v - *n * vn;
        if normals
            .iter()
            .enumerate()
            .all(|(j, m)| j == i || c.dot(*m) >= -1e-6)
        {
            return c;
        }
    }
    Vec2::ZERO
}

pub fn clamp_world(pos: &mut Vec2) {
    pos.x = pos.x.clamp(WORLD_MIN, WORLD_MAX);
    pos.y = pos.y.clamp(WORLD_MIN, WORLD_MAX);
    if pos.y < SHORE_Y && !(PIER_MIN_X..=PIER_MAX_X).contains(&pos.x) {
        pos.y = SHORE_Y;
    }
}

// ---------------------------------------------------------------------------------------------
// Player prediction
// ---------------------------------------------------------------------------------------------

#[derive(Resource)]
pub struct PlayerPredictor {
    pub initialized: bool,
    pub pos: Vec2,
    pub vel: Vec2,
    pub yaw: f32,
    pub seq: u64,
    pub last_input: (i8, i8, bool),
    pub last_send_ms: f64,
    pub last_sent_pos: Vec2,
    pub pending_correction: Vec2,
    /// Total correction ever committed (pending included) — lets history-matched echoes subtract
    /// corrections already applied after that seq was sent (no double counting).
    pub committed_correction: Vec2,
    /// `(seq, predicted pos, committed_correction)` at every position-carrying `move` send.
    pub sent_history: VecDeque<(u64, Vec2, Vec2)>,
    pub last_error_m: f32,
    pub snaps_applied: u32,
    pub corrections: u32,
    pub snaps: u32,
    /// Remaining burst time of the current dodge roll (0 = not dodging).
    pub dodge_timer: f32,
    /// Unit direction of the current dodge roll.
    pub dodge_dir: Vec2,
    /// Time until another dodge may start.
    pub dodge_cooldown: f32,
}

impl Default for PlayerPredictor {
    fn default() -> Self {
        Self {
            initialized: false,
            pos: Vec2::new(10.0, 9.5),
            vel: Vec2::ZERO,
            yaw: std::f32::consts::FRAC_PI_2,
            seq: 0,
            last_input: (0, 0, false),
            last_send_ms: f64::NEG_INFINITY,
            last_sent_pos: Vec2::new(f32::NAN, f32::NAN),
            pending_correction: Vec2::ZERO,
            committed_correction: Vec2::ZERO,
            sent_history: VecDeque::with_capacity(SENT_HISTORY_LEN),
            last_error_m: 0.0,
            snaps_applied: 0,
            corrections: 0,
            snaps: 0,
            dodge_timer: 0.0,
            dodge_dir: Vec2::ZERO,
            dodge_cooldown: 0.0,
        }
    }
}

impl PlayerPredictor {
    pub fn is_dodging(&self) -> bool {
        self.dodge_timer > 0.0
    }

    pub fn can_dodge(&self) -> bool {
        self.initialized && self.dodge_timer <= 0.0 && self.dodge_cooldown <= 0.0
    }

    /// Start a dodge roll along `held` (WASD) or, with no input held, along the current facing.
    /// Returns the unit roll direction, or `None` while on cooldown / not initialised.
    pub fn try_dodge(&mut self, held: Vec2) -> Option<Vec2> {
        if !self.can_dodge() {
            return None;
        }
        let dir = if held.length_squared() > 1e-6 {
            held.normalize()
        } else {
            Vec2::new(self.yaw.cos(), self.yaw.sin())
        };
        self.dodge_dir = dir;
        self.dodge_timer = DODGE_DURATION_S;
        self.dodge_cooldown = DODGE_COOLDOWN_S;
        self.yaw = dir.y.atan2(dir.x);
        self.vel = dir * DODGE_SPEED;
        Some(dir)
    }

    /// Integrate one render frame of local input (sub-stepped for stable collision).
    pub fn step(
        &mut self,
        dir: Vec2,
        sprint: bool,
        dt: f32,
        world: &CollisionWorld,
        doors: &[DoorState],
    ) {
        if !dt.is_finite() || dt <= 0.0 {
            return;
        }
        let speed = if sprint { SPRINT_SPEED } else { WALK_SPEED };
        let held = if dir.length_squared() > 1e-6 {
            dir.normalize()
        } else {
            Vec2::ZERO
        };
        if held != Vec2::ZERO && !self.is_dodging() {
            self.yaw = held.y.atan2(held.x);
        }
        self.dodge_cooldown = (self.dodge_cooldown - dt).max(0.0);
        let steps = ((dt / (1.0 / 240.0)).ceil() as usize).clamp(1, 32);
        let h = dt / steps as f32;
        let mut normals: Vec<Vec2> = Vec::with_capacity(4);
        for _ in 0..steps {
            // A dodge roll overrides input with a fixed-speed burst, then hands control back
            // at no more than the normal locomotion speed (crisp exit, no ice-skating).
            let (mut d, mut target_vel) = (held, held * speed);
            if self.dodge_timer > 0.0 {
                self.dodge_timer -= h;
                if self.dodge_timer > 0.0 {
                    d = self.dodge_dir;
                    target_vel = d * DODGE_SPEED;
                    self.vel = target_vel;
                } else {
                    self.dodge_timer = 0.0;
                    let exit = if held != Vec2::ZERO { speed } else { WALK_SPEED * 0.5 };
                    self.vel = self.vel.clamp_length_max(exit);
                }
            }
            if d != Vec2::ZERO {
                // Responsive reversal: never carry velocity against the held input.
                let along = self.vel.dot(d);
                if along < 0.0 {
                    self.vel -= d * along;
                }
            }
            let dv = target_vel - self.vel;
            self.vel += dv.clamp_length_max(PLAYER_ACCEL * h);
            if target_vel == Vec2::ZERO && self.vel.length_squared() < 1e-8 {
                self.vel = Vec2::ZERO;
            }
            // Contact-aware slide: clip the displacement against every surface touched at the
            // trial position (slide along one wall, stop dead in a concave crease) instead of
            // moving first and letting alternating push-outs ping-pong Kael backwards.
            let mut delta = self.vel * h;
            let raw_len = delta.length();
            for _ in 0..3 {
                world.contact_normals(self.pos + delta, PLAYER_RADIUS, doors, &mut normals);
                let clipped = clip_velocity(delta, &normals);
                if clipped == delta {
                    break;
                }
                delta = clipped;
            }
            // Smooth corner-bevel assist: if Kael is walking straight into the outer 24 cm corner
            // of a single stall/crate/doorway and nearly stalled, glide cleanly around the open side
            // instead of snagging dead on a sharp pixel-art corner.
            if d != Vec2::ZERO && normals.len() == 1 && raw_len > 1e-4 && delta.length() < raw_len * 0.25 {
                let n = normals[0];
                // Only assist when hitting a single face head-on (not already sliding freely).
                if d.dot(n) < -0.75 {
                    let perp = Vec2::new(-d.y, d.x);
                    let probe_side = 0.24;
                    let probe_fwd = 0.12;
                    let mut left_n = Vec::new();
                    let mut right_n = Vec::new();
                    world.contact_normals(self.pos + perp * probe_side + d * probe_fwd, PLAYER_RADIUS, doors, &mut left_n);
                    world.contact_normals(self.pos - perp * probe_side + d * probe_fwd, PLAYER_RADIUS, doors, &mut right_n);
                    let slide_dir = match (left_n.is_empty(), right_n.is_empty()) {
                        (true, false) => Some(perp),
                        (false, true) => Some(-perp),
                        _ => None,
                    };
                    if let Some(sdir) = slide_dir {
                        let cand = clip_velocity(sdir * (raw_len * 0.72), &normals);
                        let mut chk = Vec::new();
                        world.contact_normals(self.pos + cand, PLAYER_RADIUS, doors, &mut chk);
                        let safe = clip_velocity(cand, &chk);
                        if safe.length() > delta.length() && safe.dot(d) >= 0.0 {
                            delta = safe;
                        }
                    }
                }
            }
            if d != Vec2::ZERO && delta.dot(d) < 0.0 {
                // Collision response may slow Kael, never carry him back against held input.
                delta = Vec2::ZERO;
            }
            self.vel = delta / h;
            let mut v = self.vel;
            self.pos += delta;
            world.resolve(&mut self.pos, &mut v, PLAYER_RADIUS, doors);
            self.vel = v;
        }
        // Bleed in reconciliation gently with a bounded correction speed (no visible pops).
        if self.pending_correction != Vec2::ZERO {
            let k = 1.0 - (-dt * CORRECTION_RATE).exp();
            let applied = (self.pending_correction * k).clamp_length_max(CORRECTION_MAX_MPS * dt);
            self.pos += applied;
            self.pending_correction -= applied;
            let mut v = self.vel;
            world.resolve(&mut self.pos, &mut v, PLAYER_RADIUS, doors);
            self.vel = v;
            if self.pending_correction.length() < 1e-3 {
                self.pending_correction = Vec2::ZERO;
            }
        }
    }

    fn is_idle(&self) -> bool {
        self.last_input.0 == 0 && self.last_input.1 == 0 && self.vel.length() < 0.05
    }

    /// Whether a position-carrying `move` should be sent this frame.
    pub fn should_send(&self, input: (i8, i8, bool), now_ms: f64) -> bool {
        if input != self.last_input {
            return true;
        }
        if now_ms - self.last_send_ms < MOVE_SEND_INTERVAL_MS {
            return false;
        }
        let held = input.0 != 0 || input.1 != 0;
        let gap = self.pos.distance(self.last_sent_pos);
        let moved = gap.is_nan() || gap > 1e-4; // NaN: nothing sent yet
        held || moved
    }

    /// Allocate the next seq and record the predicted position it carries.
    pub fn record_send(&mut self, now_ms: f64) -> u64 {
        self.seq += 1;
        self.sent_history
            .push_back((self.seq, self.pos, self.committed_correction));
        while self.sent_history.len() > SENT_HISTORY_LEN {
            self.sent_history.pop_front();
        }
        self.last_send_ms = now_ms;
        self.last_sent_pos = self.pos;
        self.seq
    }

    fn snap_to(&mut self, server_pos: Vec2) {
        self.pos = server_pos;
        self.pending_correction = Vec2::ZERO;
        self.committed_correction = Vec2::ZERO;
        self.sent_history.clear();
    }

    /// `seq`-matched server reconciliation for each authoritative snapshot.
    pub fn reconcile(&mut self, server_pos: Vec2, server_seq: u64, hard_reset: bool) {
        if !self.initialized || hard_reset {
            self.snap_to(server_pos);
            self.vel = Vec2::ZERO;
            self.initialized = true;
            self.last_error_m = 0.0;
            return;
        }
        self.snaps_applied += 1;
        while let Some(&(s, _, _)) = self.sent_history.front() {
            if s < server_seq {
                self.sent_history.pop_front();
            } else {
                break;
            }
        }
        let err = match self.sent_history.front() {
            Some(&(s, hist_pos, committed_at_send)) if s == server_seq => {
                server_pos - hist_pos - (self.committed_correction - committed_at_send)
            }
            _ if (server_seq == 0 || self.sent_history.is_empty()) && self.is_idle() => {
                server_pos - (self.pos + self.pending_correction)
            }
            // Echo of a seq we no longer track (pre-snap) or are not yet comparable: ignore.
            _ => return,
        };
        let e = err.length();
        self.last_error_m = e;
        if e.is_nan() || e <= RECONCILE_DEADZONE_M {
            return;
        }
        if e > RECONCILE_SNAP_M {
            self.snaps += 1;
            self.snap_to(server_pos);
            return;
        }
        self.corrections += 1;
        self.pending_correction += err;
        self.committed_correction += err;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use proptest::prelude::*;

    fn frame(tick: i64, x: f32, vx: f32) -> WorldStateFrame {
        let mut f = WorldStateFrame {
            tick,
            ..Default::default()
        };
        f.npcs.push(crate::protocol::NpcState {
            id: "n".into(),
            pos: [x, 5.0],
            vel: [vx, 0.0],
            ..Default::default()
        });
        f
    }

    fn npc_frame(tick: i64, ts_ms: f64, pos: Vec2, vel: Vec2) -> WorldStateFrame {
        let mut f = WorldStateFrame {
            tick,
            server_ts_ms: Some(ts_ms),
            ..Default::default()
        };
        f.npcs.push(crate::protocol::NpcState {
            id: "n".into(),
            pos: [pos.x, pos.y],
            vel: [vel.x, vel.y],
            body_yaw: vel.y.atan2(vel.x),
            head_yaw: vel.y.atan2(vel.x),
            ..Default::default()
        });
        f
    }

    /// The exact Saltmere Wharf collider list the engine publishes in `world_meta.layout.colliders`.
    fn saltmere_world() -> CollisionWorld {
        let raw: [(&str, &str, f32, f32, f32, f32); 17] = [
            ("tavern_main", "building", 1.8, 15.8, 7.6, 18.8),
            ("grain_shed_west", "building", 14.0, 13.7, 15.2, 18.4),
            ("grain_shed_north", "building", 15.2, 17.3, 18.8, 18.4),
            ("grain_shed_east", "building", 17.7, 13.7, 18.8, 17.3),
            ("grain_shed_south_e", "building", 16.6, 13.7, 17.7, 14.4),
            ("shed_gate", "door", 15.2, 13.55, 16.6, 13.95),
            ("net_shed_wall", "wall", 1.4, 8.6, 3.0, 10.4),
            ("crates_west", "crates", 2.8, 5.2, 3.8, 6.0),
            ("crates_mid", "crates", 11.8, 4.6, 12.8, 5.4),
            ("crates_pier", "crates", 17.6, 7.4, 18.6, 8.3),
            ("crates_alley", "crates", 8.6, 15.4, 9.6, 16.2),
            ("harbor_water_west", "water", 0.0, 0.0, 15.4, 2.2),
            ("harbor_water_east", "water", 18.4, 0.0, 20.0, 2.2),
            ("wenna_stall", "stall", 6.6, 9.0, 8.2, 9.9),
            ("hesk_stall", "stall", 9.1, 11.7, 10.7, 12.6),
            ("bram_stall", "stall", 11.7, 14.9, 13.3, 15.8),
            ("osric_shed", "stall", 13.5, 12.8, 14.9, 13.5),
        ];
        let layout = LayoutMeta {
            colliders: Some(
                raw.iter()
                    .map(|&(id, kind, x0, y0, x1, y1)| ColliderMeta {
                        id: id.into(),
                        kind: kind.into(),
                        min_x: x0,
                        min_y: y0,
                        max_x: x1,
                        max_y: y1,
                        blocks_movement: true,
                    })
                    .collect(),
            ),
            ..Default::default()
        };
        CollisionWorld::from_layout(&layout)
    }

    fn closed_gate() -> Vec<DoorState> {
        vec![DoorState {
            id: "shed_gate".into(),
            locked: true,
            is_open: false,
        }]
    }

    fn box_dist(p: Vec2, c: &Collider) -> f32 {
        (p - p.clamp(c.min, c.max)).length()
    }

    /// Concave corners / creases of the wharf geometry (two or more simultaneous contacts).
    const POCKETS: [(f32, f32); 7] = [
        (16.6, 13.7), // shed_gate x grain_shed_south_e
        (15.2, 13.7), // shed_gate x grain_shed_west
        (14.0, 13.5), // osric_shed x grain_shed_west
        (15.4, 2.2),  // harbour_water_west x pier
        (18.4, 2.2),  // harbour_water_east x pier
        (17.7, 14.4), // grain_shed_south_e x grain_shed_east
        (19.6, 7.8),  // crates_pier x east world bound
    ];

    const DIRS8: [(i8, i8); 8] = [
        (1, 0),
        (1, 1),
        (0, 1),
        (-1, 1),
        (-1, 0),
        (-1, -1),
        (0, -1),
        (1, -1),
    ];

    // ------------------------------------------------------------------ unit tests

    #[test]
    fn interpolates_between_snapshots() {
        let mut b = SnapshotBuffer::default();
        b.push(&frame(1, 0.0, 3.0), 1000.0);
        b.push(&frame(2, 0.1, 3.0), 1033.3);
        let k = b.sample("n", 1016.65).unwrap();
        assert!((k.pos.x - 0.05).abs() < 0.01, "{}", k.pos.x);
        // Extrapolation is capped at MAX_EXTRAP_MS.
        let e = b.sample("n", 5000.0).unwrap();
        assert!(e.pos.x <= 0.1 + 3.0 * (MAX_EXTRAP_MS as f32 / 1000.0) + 1e-4);
    }

    #[test]
    fn flushes_on_reset() {
        let mut b = SnapshotBuffer::default();
        b.push(&frame(100, 0.0, 0.0), 0.0);
        let g = b.generation;
        assert!(b.push(&frame(3, 0.0, 0.0), 30.0));
        assert_eq!(b.snaps.len(), 1);
        assert_ne!(b.generation, g);
    }

    #[test]
    fn monotone_hermite_never_overshoots_noisy_tangents() {
        // Tangents that a plain Hermite would overshoot with (huge / wrong-signed velocity).
        for &(m0, m1) in &[(5.0f32, 5.0f32), (-2.0, 3.0), (0.0, 9.0), (4.0, -4.0)] {
            let mut prev = 0.0f32;
            for i in 0..=100 {
                let v = monotone_hermite(0.0, 1.0, m0, m1, i as f32 / 100.0);
                assert!((0.0..=1.0).contains(&v));
                assert!(v >= prev - 1e-6, "non-monotone at {i}: {v} < {prev}");
                prev = v;
            }
        }
    }

    #[test]
    fn collides_with_walls_and_shore() {
        let layout = LayoutMeta::default();
        let w = CollisionWorld::from_layout(&layout);
        let mut p = PlayerPredictor {
            initialized: true,
            pos: Vec2::new(5.0, 3.0),
            ..Default::default()
        };
        for _ in 0..120 {
            p.step(Vec2::new(0.0, -1.0), false, 1.0 / 60.0, &w, &[]);
        }
        assert!(p.pos.y >= SHORE_Y - 1e-3);
        let mut q = PlayerPredictor {
            initialized: true,
            pos: Vec2::new(4.0, 14.0),
            ..Default::default()
        };
        for _ in 0..120 {
            q.step(Vec2::new(0.0, 1.0), true, 1.0 / 60.0, &w, &[]);
        }
        assert!(q.pos.y <= 15.8 - PLAYER_RADIUS + 1e-3, "{}", q.pos.y);
    }

    #[test]
    fn reconcile_matches_seq_history_not_current_position() {
        let w = CollisionWorld::default();
        let mut p = PlayerPredictor::default();
        p.reconcile(Vec2::new(10.0, 10.0), 0, false);
        p.last_input = (1, 0, false);
        let mut sent = Vec::new();
        for i in 0..30 {
            p.step(Vec2::X, false, 1.0 / 60.0, &w, &[]);
            if i % 2 == 0 {
                let s = p.record_send(i as f64 * 16.7);
                sent.push((s, p.pos));
            }
        }
        // A lagging (but correct) server echo of an old seq must not pull Kael back.
        let (s, pos) = sent[3];
        let before = p.pos;
        p.reconcile(pos, s, false);
        assert_eq!(p.pending_correction, Vec2::ZERO);
        assert_eq!(p.pos, before);
        assert!(p.last_error_m < 1e-6);
        // A genuine 0.6 m disagreement for that seq is corrected gently (not snapped)...
        let (s2, pos2) = sent[5];
        p.reconcile(pos2 + Vec2::new(0.0, 0.6), s2, false);
        assert!((p.pending_correction - Vec2::new(0.0, 0.6)).length() < 1e-5);
        // ...and the same persistent error on a later seq is not double counted.
        let (s3, pos3) = sent[6];
        p.reconcile(pos3 + Vec2::new(0.0, 0.6), s3, false);
        assert!((p.committed_correction - Vec2::new(0.0, 0.6)).length() < 1e-5);
    }

    #[test]
    fn dodge_roll_bursts_then_hands_back_control() {
        let w = CollisionWorld::default();
        let mut p = PlayerPredictor {
            initialized: true,
            pos: Vec2::new(8.0, 8.0),
            yaw: 0.0,
            ..Default::default()
        };
        // No input held: roll along the current facing (+x).
        let dir = p.try_dodge(Vec2::ZERO).expect("dodge should start");
        assert!((dir - Vec2::X).length() < 1e-5);
        assert!(p.is_dodging());
        // A second press during the roll / cooldown is rejected.
        assert!(p.try_dodge(Vec2::Y).is_none());
        let start = p.pos;
        let dt = 1.0 / 60.0;
        let mut t = 0.0;
        let mut peak = 0.0f32;
        while p.is_dodging() {
            let before = p.pos;
            p.step(Vec2::ZERO, false, dt, &w, &[]);
            peak = peak.max((p.pos - before).length() / dt);
            t += dt;
            assert!(t < 1.0, "dodge never ended");
        }
        let dist = p.pos.distance(start);
        let ideal = DODGE_SPEED * DODGE_DURATION_S;
        assert!((dist - ideal).abs() < 0.2, "rolled {dist} m, expected ~{ideal}");
        assert!((p.pos.y - start.y).abs() < 1e-4, "roll drifted sideways");
        assert!(peak <= DODGE_SPEED * 1.01 && peak > DODGE_SPEED * 0.95, "peak {peak}");
        // Crisp exit: never faster than walking once the burst ends, and it comes to rest.
        assert!(p.vel.length() <= WALK_SPEED + 1e-4);
        for _ in 0..30 {
            p.step(Vec2::ZERO, false, dt, &w, &[]);
        }
        assert!(p.vel.length() < 1e-3);
        // Cooldown elapses, then a held direction steers the next roll.
        for _ in 0..40 {
            p.step(Vec2::ZERO, false, dt, &w, &[]);
        }
        let d2 = p.try_dodge(Vec2::new(0.0, 1.0)).expect("cooldown should have elapsed");
        assert!((d2 - Vec2::Y).length() < 1e-5);
        assert!((p.yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-5);
    }

    #[test]
    fn dodge_roll_never_penetrates_walls_or_the_shore() {
        let world = saltmere_world();
        let doors = closed_gate();
        // Roll south into the harbour edge and north into the tavern wall.
        for (start, held) in [(Vec2::new(6.0, 3.0), -Vec2::Y), (Vec2::new(4.0, 14.8), Vec2::Y), (Vec2::new(15.9, 12.9), Vec2::Y)] {
            let mut p = PlayerPredictor { initialized: true, pos: start, ..Default::default() };
            p.try_dodge(held).unwrap();
            for _ in 0..40 {
                p.step(held, false, 1.0 / 60.0, &world, &doors);
                for c in world.active(&doors) {
                    assert!(box_dist(p.pos, c) >= PLAYER_RADIUS - 2e-3, "penetrated {} at {:?}", c.id, p.pos);
                }
                if !(PIER_MIN_X..=PIER_MAX_X).contains(&p.pos.x) {
                    assert!(p.pos.y >= SHORE_Y - 1e-4, "rolled into the harbour");
                }
            }
        }
    }

    // ------------------------------------------------------------------ property tests

    /// Deliver `n` server snapshots (30 Hz) with in-order jittered arrival and random drops
    /// (at most 3 consecutive), returning `(arrival_ms, tick, ts_ms)`.
    fn schedule(
        n: usize,
        base_latency: f64,
        jitter: &[f64],
        drops: &[bool],
    ) -> Vec<(f64, i64, f64)> {
        let mut out = Vec::new();
        let mut last_arr = f64::NEG_INFINITY;
        let mut run = 0;
        for i in 0..n {
            let ts = i as f64 * (1000.0 / 30.0);
            let drop = i > 1 && drops[i % drops.len()] && run < 3;
            if drop {
                run += 1;
                continue;
            }
            run = 0;
            let arr = (ts + base_latency + jitter[i % jitter.len()]).max(last_arr);
            last_arr = arr;
            out.push((arr, i as i64, ts));
        }
        out
    }

    proptest! {
        #![proptest_config(ProptestConfig::with_cases(256))]

        /// 1. The render clock never moves backwards and never leaps, under random FPS,
        ///    arrival jitter and dropped / coalesced snapshots.
        #[test]
        fn prop_render_clock_strictly_monotonic(
            fps in 30.0f64..240.0,
            fps_wobble in prop::collection::vec(0.6f64..1.6, 16),
            base_latency in 5.0f64..60.0,
            jitter in prop::collection::vec(0.0f64..90.0, 64),
            drops in prop::collection::vec(prop::bool::weighted(0.2), 64),
        ) {
            let sched = schedule(150, base_latency, &jitter, &drops);
            let mut b = SnapshotBuffer::default();
            let mut now = 0.0f64;
            let mut next = 0usize;
            let mut prev: Option<f64> = None;
            let mut frame_i = 0usize;
            while now < 5200.0 {
                let dt_ms = 1000.0 / fps * fps_wobble[frame_i % fps_wobble.len()];
                frame_i += 1;
                now += dt_ms;
                while next < sched.len() && sched[next].0 <= now {
                    let (_, tick, ts) = sched[next];
                    b.push(&npc_frame(tick, ts, Vec2::ZERO, Vec2::ZERO), sched[next].0);
                    next += 1;
                }
                let r = b.advance_clock(dt_ms);
                if let (Some(p), Some(r)) = (prev, r) {
                    prop_assert!(r >= p, "render clock moved backwards: {} -> {}", p, r);
                    prop_assert!(r - p <= dt_ms * 1.12 + 1e-6, "render clock leapt {} ms in a {} ms frame", r - p, dt_ms);
                    prop_assert!(r <= b.latest_server_ts_ms + MAX_EXTRAP_MS + 1e-6);
                }
                if r.is_some() { prev = r; }
            }
            prop_assert_eq!(b.reanchors, 0);
            prop_assert!(b.target_delay_ms >= BASE_DELAY_MS && b.target_delay_ms <= MAX_DELAY_MS);
        }

        /// 2. Monotone NPC trajectories render with zero backward steps, zero overshoot and
        ///    bounded frame-to-frame speed through SnapshotBuffer + NpcVisualFilter.
        #[test]
        fn prop_npc_monotonic_zero_rubberband(
            v0 in 0.3f32..3.5,
            accel in 0.0f32..1.5,
            heading in 0.0f32..std::f32::consts::TAU,
            base_latency in 5.0f64..40.0,
            jitter in prop::collection::vec(0.0f64..80.0, 64),
            drops in prop::collection::vec(prop::bool::weighted(0.15), 64),
            dts in prop::collection::vec(1.0f32 / 240.0..1.0 / 45.0, 32),
        ) {
            let dir = Vec2::new(heading.cos(), heading.sin());
            let p0 = Vec2::new(10.0, 10.0);
            let n = 75usize;
            let t_end = (n - 1) as f32 / 30.0;
            let accel = accel.min((3.5 - v0).max(0.0) / t_end);
            let max_speed = v0 + accel * t_end;
            let s_of = |t: f32| v0 * t + 0.5 * accel * t * t;
            let sched = schedule(n, base_latency, &jitter, &drops);
            let mut b = SnapshotBuffer::default();
            let mut f = NpcVisualFilter::default();
            let mut now = 0.0f64;
            let mut next = 0usize;
            let mut prev: Option<Vec2> = None;
            let mut i = 0usize;
            let last_ts = (n - 1) as f64 * 1000.0 / 30.0;
            let s_max = s_of(t_end);
            loop {
                let dt = dts[i % dts.len()];
                i += 1;
                now += dt as f64 * 1000.0;
                prop_assert!(now < 20_000.0, "render clock never caught up with the stream");
                while next < sched.len() && sched[next].0 <= now {
                    let (_, tick, ts) = sched[next];
                    let t = (ts / 1000.0) as f32;
                    b.push(&npc_frame(tick, ts, p0 + dir * s_of(t), dir * (v0 + accel * t)), sched[next].0);
                    next += 1;
                }
                let Some(r) = b.advance_clock(dt as f64 * 1000.0) else { continue };
                if r >= last_ts || (next == sched.len() && r >= b.latest_server_ts_ms) { break; }
                let kin = b.sample("n", r).unwrap();
                let pos = f.update("n", kin, dt, b.generation).pos;
                let rel = pos - p0;
                let along = rel.dot(dir);
                let perp = (rel - dir * along).length();
                // Zero bounding-box overshoot: stay on the segment, never ahead of the newest
                // delivered snapshot (+ capped extrapolation).
                let newest_t = ((b.latest_server_ts_ms + MAX_EXTRAP_MS) / 1000.0) as f32;
                prop_assert!(perp <= 1e-3, "left the path by {}", perp);
                prop_assert!(along >= -1e-3 && along <= s_max + 1e-3, "outside trajectory box: {}", along);
                prop_assert!(along <= s_of(newest_t) + 1e-3, "overshot newest snapshot: {} > {}", along, s_of(newest_t));
                if let Some(pp) = prev {
                    let step = pos - pp;
                    prop_assert!(step.dot(dir) >= -1e-3, "backwards step {}", step.dot(dir));
                    prop_assert!(step.length() <= max_speed * dt * 1.45 + 0.015,
                        "frame step {} too fast (max {} m/s, dt {})", step.length(), max_speed, dt);
                }
                prev = Some(pos);
            }
        }

        /// 3. A 70..150 ms delivery stall forces extrapolation; the NPC then turns or stops.
        ///    Recovery must be smooth: bounded step speed, no backward teleport pop.
        #[test]
        fn prop_npc_extrapolation_recovery_no_snapback(
            v in 0.5f32..3.5,
            heading in 0.0f32..std::f32::consts::TAU,
            turn in prop_oneof![Just(None), (0.5f32..2.6).prop_map(Some), (-2.6f32..-0.5).prop_map(Some)],
            stall_ms in 70.0f64..150.0,
            stall_at in 20usize..40,
            base_latency in 5.0f64..30.0,
            dts in prop::collection::vec(1.0f32 / 240.0..1.0 / 45.0, 32),
        ) {
            let dir0 = Vec2::new(heading.cos(), heading.sin());
            let dir1 = match turn {
                Some(a) => Vec2::new((heading + a).cos(), (heading + a).sin()),
                None => Vec2::ZERO,
            };
            // Server-side truth: straight at v; right after the last on-time snapshot (stall_at)
            // the NPC turns or stops, so extrapolating the old heading genuinely diverges.
            let n = 70usize;
            let mut pts = Vec::with_capacity(n);
            let mut p = Vec2::new(10.0, 10.0);
            for i in 0..n {
                let vel = if i <= stall_at { dir0 * v } else { dir1 * v };
                pts.push((p, vel));
                p += if i < stall_at { dir0 * v } else { dir1 * v } / 30.0;
            }
            let mut sched = Vec::new();
            let mut last_arr = f64::NEG_INFINITY;
            for i in 0..n {
                let ts = i as f64 * 1000.0 / 30.0;
                let mut arr = ts + base_latency;
                if i > stall_at {
                    // Everything after the stall point is held back, then bursts in.
                    arr = arr.max(stall_at as f64 * 1000.0 / 30.0 + base_latency + stall_ms);
                }
                arr = arr.max(last_arr);
                last_arr = arr;
                sched.push((arr, i as i64, ts));
            }
            let mut b = SnapshotBuffer::default();
            let mut f = NpcVisualFilter::default();
            let mut now = 0.0f64;
            let mut next = 0usize;
            let mut prev: Option<Vec2> = None;
            let mut i = 0usize;
            let last_ts = (n - 1) as f64 * 1000.0 / 30.0;
            let mut saw_extrap = false;
            loop {
                let dt = dts[i % dts.len()];
                i += 1;
                now += dt as f64 * 1000.0;
                prop_assert!(now < 20_000.0, "render clock never caught up with the stream");
                while next < sched.len() && sched[next].0 <= now {
                    let (_, tick, ts) = sched[next];
                    let (pp, vv) = pts[tick as usize];
                    b.push(&npc_frame(tick, ts, pp, vv), sched[next].0);
                    next += 1;
                }
                let Some(r) = b.advance_clock(dt as f64 * 1000.0) else { continue };
                if r >= last_ts || (next == sched.len() && r >= b.latest_server_ts_ms) { break; }
                saw_extrap |= r > b.latest_server_ts_ms;
                let kin = b.sample("n", r).unwrap();
                let pos = f.update("n", kin, dt, b.generation).pos;
                if let Some(pp) = prev {
                    let step = pos - pp;
                    prop_assert!(step.length() <= v * dt * 1.55 + 0.025,
                        "snap-back pop: step {} (v {} dt {})", step.length(), v, dt);
                }
                prev = Some(pos);
            }
            // Long stalls must actually have exercised the extrapolation path.
            if stall_ms > 140.0 { prop_assert!(saw_extrap); }
        }

        /// 4. Multi-phase WASD/Sprint/Stop over open plaza with a 30 Hz server echoing
        ///    seq-matched positions after 15..65 ms each way: Kael never moves against input,
        ///    never exceeds sprint speed, never bounces when stopping, and is never corrected.
        #[test]
        fn prop_player_zero_rubberband_with_latency(
            phases in prop::collection::vec((0usize..9, any::<bool>(), 6usize..40), 2..7),
            up_ms in 15.0f64..65.0,
            down_ms in 15.0f64..65.0,
            dts in prop::collection::vec(1.0f32 / 240.0..1.0 / 45.0, 32),
        ) {
            let world = CollisionWorld::default();
            let mut p = PlayerPredictor::default();
            p.reconcile(Vec2::new(10.0, 10.0), 0, false);
            let mut uplink: VecDeque<(f64, u64, Vec2)> = VecDeque::new();
            let mut downlink: VecDeque<(f64, u64, Vec2)> = VecDeque::new();
            let (mut srv_pos, mut srv_seq) = (p.pos, 0u64);
            let mut next_tick = 1000.0 / 30.0;
            let mut now = 0.0f64;
            let mut i = 0usize;
            let mut last_dir = Vec2::ZERO;
            let mut schedule: Vec<(usize, bool)> = Vec::new();
            for &(d, sprint, frames) in &phases {
                schedule.extend(std::iter::repeat_n((d, sprint), frames));
            }
            schedule.extend(std::iter::repeat_n((8usize, false), 40)); // final stop
            for &(d, sprint) in &schedule {
                let dt = dts[i % dts.len()];
                i += 1;
                now += dt as f64 * 1000.0;
                prop_assert!(now < 20_000.0, "render clock never caught up with the stream");
                // Server ticks: apply arrived moves, echo (seq, pos) downstream.
                while next_tick <= now {
                    while uplink.front().is_some_and(|m| m.0 <= next_tick) {
                        let (_, s, pos) = uplink.pop_front().unwrap();
                        let mut q = pos;
                        let mut vv = Vec2::ZERO;
                        world.resolve(&mut q, &mut vv, PLAYER_RADIUS, &[]);
                        srv_pos = q;
                        srv_seq = s;
                    }
                    downlink.push_back((next_tick + down_ms, srv_seq, srv_pos));
                    next_tick += 1000.0 / 30.0;
                }
                while downlink.front().is_some_and(|m| m.0 <= now) {
                    let (_, s, pos) = downlink.pop_front().unwrap();
                    p.reconcile(pos, s, false);
                    prop_assert!(p.last_error_m <= 1e-4, "seq-matched echo disagreed by {}", p.last_error_m);
                    prop_assert_eq!(p.pending_correction, Vec2::ZERO);
                }
                let (ix, iy, sprint) = if d < 8 {
                    (DIRS8[d].0, DIRS8[d].1, sprint)
                } else {
                    (0, 0, false)
                };
                let input = (ix, iy, sprint);
                let dir = Vec2::new(ix as f32, iy as f32);
                let before = p.pos;
                p.step(dir, sprint, dt, &world, &[]);
                if p.should_send(input, now) {
                    let s = p.record_send(now);
                    uplink.push_back((now + up_ms, s, p.pos));
                }
                p.last_input = input;
                let step = p.pos - before;
                let edge = p.pos.x <= WORLD_MIN + 1e-3 || p.pos.x >= WORLD_MAX - 1e-3
                    || p.pos.y <= SHORE_Y + 1e-3 || p.pos.y >= WORLD_MAX - 1e-3;
                prop_assert!(step.length() <= (SPRINT_SPEED * 1.05 + 1e-3) * dt, "too fast: {}", step.length() / dt);
                if edge { continue; }
                if dir != Vec2::ZERO {
                    let dn = dir.normalize();
                    prop_assert!(step.dot(dn) >= -1e-4, "moved against held input: {}", step.dot(dn));
                    last_dir = dn;
                } else if last_dir != Vec2::ZERO {
                    prop_assert!(step.dot(last_dir) >= -1e-4, "bounced back while stopping: {}", step.dot(last_dir));
                }
            }
            prop_assert!(p.vel.length() < 1e-3, "did not come to rest");
            prop_assert_eq!(p.snaps, 0);
            prop_assert_eq!(p.corrections, 0);
        }

        /// 6. Interpolator in isolation: monotone snapshot positions with arbitrarily noisy,
        ///    oversized or wrong-signed reported velocities never overshoot or loop backwards.
        #[test]
        fn prop_interpolation_no_overshoot_with_noisy_velocities(
            steps in prop::collection::vec((0.0f32..0.15, 0.0f32..0.15), 4..16),
            vel_noise in prop::collection::vec((-6.0f32..6.0, -6.0f32..6.0), 16),
            sx in prop_oneof![Just(1.0f32), Just(-1.0f32)],
            sy in prop_oneof![Just(1.0f32), Just(-1.0f32)],
        ) {
            let mut b = SnapshotBuffer::default();
            let mut p = Vec2::new(10.0, 10.0);
            let mut pts = Vec::new();
            for (i, &(dx, dy)) in steps.iter().enumerate() {
                let (nx, ny) = vel_noise[i % vel_noise.len()];
                let vel = Vec2::new(nx, ny); // deliberately unrelated to the true motion
                b.push(&npc_frame(i as i64 + 1, i as f64 * 33.333, p, vel), i as f64 * 33.333);
                pts.push(p);
                p += Vec2::new(dx * sx, dy * sy);
            }
            let end = (steps.len() - 1) as f64 * 33.333;
            let mut prev = b.sample("n", 0.0).unwrap().pos;
            let mut r = 0.0f64;
            while r + 1.0 <= end {
                r += 1.0;
                let q = b.sample("n", r).unwrap().pos;
                let seg = ((r / 33.333).floor() as usize).min(pts.len() - 2);
                let (a, c) = (pts[seg], pts[seg + 1]);
                let (lo, hi) = (a.min(c) - Vec2::splat(1e-4), a.max(c) + Vec2::splat(1e-4));
                prop_assert!(q.cmpge(lo).all() && q.cmple(hi).all(), "overshoot {:?} outside {:?}..{:?}", q, lo, hi);
                prop_assert!((q.x - prev.x) * sx >= -1e-4 && (q.y - prev.y) * sy >= -1e-4,
                    "looped backwards {:?} -> {:?}", prev, q);
                prev = q;
            }
        }

        /// 5. Random headings pushed straight into Saltmere Wharf colliders, concave pockets,
        ///    the shoreline and the closed shed_gate: zero penetration, bounded slide speed and
        ///    no wall bounce (never pushed back against the held input).
        #[test]
        fn prop_player_wall_sliding_no_penetration_or_bounce(
            target in 0usize..(17 + POCKETS.len()),
            side in 0.0f32..1.0,
            aim_u in 0.0f32..1.0,
            aim_v in 0.0f32..1.0,
            standoff in 0.4f32..2.0,
            aim_jitter in -0.35f32..0.35,
            sprint in any::<bool>(),
            dts in prop::collection::vec(1.0f32 / 240.0..1.0 / 45.0, 32),
        ) {
            let world = saltmere_world();
            let doors = closed_gate();
            let ang = side * std::f32::consts::TAU;
            let out = Vec2::new(ang.cos(), ang.sin());
            let (aim_pt, start) = if target < 17 {
                // A random point on the collider, approached from a ring around it.
                let c = &world.colliders[target];
                let center = (c.min + c.max) * 0.5;
                let half = (c.max - c.min) * 0.5;
                let aim_pt = c.min + (c.max - c.min) * Vec2::new(aim_u, aim_v);
                (aim_pt, center + Vec2::new(out.x * (half.x + standoff), out.y * (half.y + standoff)))
            } else {
                // A concave pocket / corner (multi-contact crease), approached from any side.
                let (x, y) = POCKETS[target - 17];
                let pt = Vec2::new(x, y);
                (pt, pt + out * (standoff + PLAYER_RADIUS))
            };
            let mut s = start;
            clamp_world(&mut s);
            let clear = world.active(&doors).all(|k| box_dist(s, k) >= PLAYER_RADIUS + 0.01);
            if !clear || s != start || s.distance(aim_pt) < 1e-3 {
                return Ok(()); // start position itself is not walkable
            }
            let aim = (aim_pt - s).normalize();
            let rot = Vec2::new(aim_jitter.cos(), aim_jitter.sin());
            let d = Vec2::new(aim.x * rot.x - aim.y * rot.y, aim.x * rot.y + aim.y * rot.x);
            let mut p = PlayerPredictor { initialized: true, pos: s, ..Default::default() };
            let speed = if sprint { SPRINT_SPEED } else { WALK_SPEED };
            for k in 0..240 {
                let dt = dts[k % dts.len()];
                let before = p.pos;
                p.step(d, sprint, dt, &world, &doors);
                for cc in world.active(&doors) {
                    let dist = box_dist(p.pos, cc);
                    prop_assert!(dist >= PLAYER_RADIUS - 2e-3, "penetrated {} ({} < {})", cc.id, dist, PLAYER_RADIUS);
                }
                if !(PIER_MIN_X..=PIER_MAX_X).contains(&p.pos.x) {
                    prop_assert!(p.pos.y >= SHORE_Y - 1e-4, "walked into the harbour");
                }
                let step = p.pos - before;
                prop_assert!(step.length() <= (speed * 1.05 + 1e-3) * dt, "slide too fast {}", step.length() / dt);
                prop_assert!(step.dot(d) >= -1e-3, "wall bounce against input: {}", step.dot(d));
            }
        }
    }
}

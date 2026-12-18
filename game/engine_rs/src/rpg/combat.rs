//! Deterministic wilderness combat: monster instances built from `monsters.json`, a zero-LLM AI
//! state machine (patrol -> stalk -> chase -> windup/strike, campfire approach at night, retreat
//! when hurt / at the wrong time of day / past the leash), the wandering knight's sword-arc
//! hitbox with knockback, and loot rolls. Everything here only ever runs inside a wilderness
//! frame; spawning is refused for `town_safe` zones by [`crate::rpg::wilds`].

use crate::content::{MonsterDef, TimeWindow};
use crate::rpg::rng::DetRng;
use crate::sim::types::{dist2d, wrap_angle};
use crate::sim::world::World;
use serde::Serialize;

pub const SIM_HZ: f64 = 30.0;
/// Telegraph before a monster's strike lands (the player can block or step away).
pub const WINDUP_TICKS: i64 = 12;
pub const HIT_FLASH_TICKS: i64 = 8;
pub const KNOCKBACK_TICKS: i64 = 6;
/// Stalkers circle at this distance before committing.
pub const STALK_DISTANCE_M: f64 = 4.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum MonsterState {
    Patrol,
    Stalk,
    Chase,
    Windup,
    CampfireApproach,
    Retreat,
}

impl MonsterState {
    pub fn as_str(self) -> &'static str {
        match self {
            MonsterState::Patrol => "patrol",
            MonsterState::Stalk => "stalk",
            MonsterState::Chase => "chase",
            MonsterState::Windup => "windup",
            MonsterState::CampfireApproach => "campfire",
            MonsterState::Retreat => "retreat",
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct Monster {
    pub id: String,
    /// Monster definition id (`monsters.json`).
    pub kind: String,
    pub name: String,
    pub sprite_key: String,
    pub pos: [f64; 2],
    pub home: [f64; 2],
    pub facing: f64,
    pub hp: f64,
    pub max_hp: f64,
    pub state: MonsterState,
    pub cooldown: i64,
    pub windup_left: i64,
    pub hit_flash: i64,
    pub knock: [f64; 2],
    pub knock_left: i64,
    pub patrol_target: [f64; 2],
    pub state_since: i64,
}

impl Monster {
    pub fn new(id: String, def: &MonsterDef, pos: [f64; 2], tick: i64) -> Self {
        Self {
            id,
            kind: def.id.clone(),
            name: def.name.clone(),
            sprite_key: def.sprite_key.clone(),
            pos,
            home: pos,
            facing: 0.0,
            hp: def.hp,
            max_hp: def.hp,
            state: MonsterState::Patrol,
            cooldown: 0,
            windup_left: 0,
            hit_flash: 0,
            knock: [0.0, 0.0],
            knock_left: 0,
            patrol_target: pos,
            state_since: tick,
        }
    }

    pub fn retreating(&self) -> bool {
        self.state == MonsterState::Retreat
    }

    fn set_state(&mut self, s: MonsterState, tick: i64) {
        if self.state != s {
            self.state = s;
            self.state_since = tick;
            if s != MonsterState::Windup {
                self.windup_left = 0;
            }
        }
    }
}

/// What a monster sees this tick (all deterministic, no LLM).
#[derive(Debug, Clone, Copy)]
pub struct AiContext {
    pub tick: i64,
    pub dt: f64,
    pub night: bool,
    pub player_pos: [f64; 2],
    pub player_alive: bool,
    /// Lit campfire position, if any.
    pub campfire: Option<[f64; 2]>,
    pub bounds: [f64; 2],
}

/// A strike that landed on the player this tick.
#[derive(Debug, Clone)]
pub struct MonsterStrike {
    pub monster_id: String,
    pub name: String,
    pub damage: f64,
    pub from: [f64; 2],
}

fn out_of_window(def: &MonsterDef, night: bool) -> bool {
    match def.time_window {
        TimeWindow::Day => false, // day wildlife stays out at night (night tables may spawn more)
        TimeWindow::Night => !night,
        TimeWindow::Any => false,
    }
}

fn step_toward(world: &World, from: [f64; 2], to: [f64; 2], speed: f64, dt: f64, radius: f64, bounds: [f64; 2]) -> [f64; 2] {
    let d = dist2d(from, to);
    if d < 1e-4 {
        return from;
    }
    let step = (speed * dt).min(d);
    let nx = (from[0] + (to[0] - from[0]) / d * step).clamp(radius, bounds[0] - radius);
    let ny = (from[1] + (to[1] - from[1]) / d * step).clamp(radius, bounds[1] - radius);
    world.resolve_circle(nx, ny, radius)
}

/// Advance one monster. Returns a strike if its windup completed with the player in range.
pub fn step_monster(m: &mut Monster, def: &MonsterDef, ctx: &AiContext, world: &World, rng: &mut DetRng) -> Option<MonsterStrike> {
    let t = ctx.tick;
    m.cooldown = (m.cooldown - 1).max(0);
    m.hit_flash = (m.hit_flash - 1).max(0);
    let r = def.radius_m;

    // Knockback slides override intent.
    if m.knock_left > 0 {
        m.knock_left -= 1;
        let p = [m.pos[0] + m.knock[0] * ctx.dt, m.pos[1] + m.knock[1] * ctx.dt];
        m.pos = world.resolve_circle(p[0].clamp(r, ctx.bounds[0] - r), p[1].clamp(r, ctx.bounds[1] - r), r);
        return None;
    }

    let d_player = dist2d(m.pos, ctx.player_pos);
    let hurt = m.hp <= def.max_flee_hp();
    let leashed = dist2d(m.pos, m.home) > def.leash_radius;
    let wrong_time = out_of_window(def, ctx.night);

    // State transitions (priority order).
    if !ctx.player_alive || hurt || wrong_time || (leashed && m.state != MonsterState::Windup) {
        m.set_state(MonsterState::Retreat, t);
    } else if m.state == MonsterState::Windup {
        // committed
    } else if d_player <= def.aggro_radius {
        m.set_state(MonsterState::Chase, t);
    } else if ctx.night && d_player <= def.aggro_radius * 1.6 {
        m.set_state(MonsterState::Stalk, t);
    } else if let Some(fire) = ctx.campfire.filter(|c| ctx.night && def.campfire_attraction_radius > 0.0 && dist2d(*c, m.pos) <= def.campfire_attraction_radius) {
        m.patrol_target = fire;
        m.set_state(MonsterState::CampfireApproach, t);
    } else if matches!(m.state, MonsterState::Chase | MonsterState::Stalk | MonsterState::CampfireApproach) {
        // Lost the player / the fire: back to patrolling the home range.
        m.set_state(MonsterState::Patrol, t);
    }

    let speed = def.speed;
    match m.state {
        MonsterState::Patrol => {
            if dist2d(m.pos, m.patrol_target) < 0.4 || t - m.state_since > 300 {
                let a = rng.next_f64() * std::f64::consts::TAU;
                let rr = 1.0 + rng.next_f64() * 3.0;
                m.patrol_target = [(m.home[0] + a.cos() * rr).clamp(r, ctx.bounds[0] - r), (m.home[1] + a.sin() * rr).clamp(r, ctx.bounds[1] - r)];
                m.state_since = t;
            }
            m.pos = step_toward(world, m.pos, m.patrol_target, speed * 0.35, ctx.dt, r, ctx.bounds);
        }
        MonsterState::Stalk => {
            // Circle at a distance, closing slowly.
            let away = [m.pos[0] - ctx.player_pos[0], m.pos[1] - ctx.player_pos[1]];
            let n = away[0].hypot(away[1]).max(1e-3);
            let tang = [-away[1] / n, away[0] / n];
            let want = [ctx.player_pos[0] + away[0] / n * STALK_DISTANCE_M + tang[0] * 1.2, ctx.player_pos[1] + away[1] / n * STALK_DISTANCE_M + tang[1] * 1.2];
            m.pos = step_toward(world, m.pos, want, speed * 0.55, ctx.dt, r, ctx.bounds);
        }
        MonsterState::Chase => {
            if d_player <= def.attack_range_m + r && m.cooldown == 0 {
                m.set_state(MonsterState::Windup, t);
                m.windup_left = WINDUP_TICKS;
            } else {
                m.pos = step_toward(world, m.pos, ctx.player_pos, speed, ctx.dt, r, ctx.bounds);
            }
        }
        MonsterState::Windup => {
            m.windup_left -= 1;
            if m.windup_left <= 0 {
                m.cooldown = (def.attack_cooldown_s * SIM_HZ).round() as i64;
                m.set_state(MonsterState::Chase, t);
                if d_player <= def.attack_range_m + r + 0.35 {
                    return Some(MonsterStrike { monster_id: m.id.clone(), name: def.name.clone(), damage: def.damage, from: m.pos });
                }
            }
        }
        MonsterState::CampfireApproach => {
            // Prowl around the fire's light edge.
            let ring = [m.patrol_target[0] + (t as f64 * 0.02).cos() * 2.2, m.patrol_target[1] + (t as f64 * 0.02).sin() * 2.2];
            m.pos = step_toward(world, m.pos, ring, speed * 0.6, ctx.dt, r, ctx.bounds);
        }
        MonsterState::Retreat => {
            let away = [m.pos[0] - ctx.player_pos[0], m.pos[1] - ctx.player_pos[1]];
            let n = away[0].hypot(away[1]).max(1e-3);
            let target = if leashed && !hurt && !wrong_time { m.home } else { [m.pos[0] + away[0] / n * 3.0, m.pos[1] + away[1] / n * 3.0] };
            m.pos = step_toward(world, m.pos, target, speed * 0.9, ctx.dt, r, ctx.bounds);
            if leashed && dist2d(m.pos, m.home) < 1.0 && !hurt && !wrong_time {
                m.set_state(MonsterState::Patrol, t);
            }
        }
    }
    let look = if matches!(m.state, MonsterState::Patrol | MonsterState::Retreat | MonsterState::CampfireApproach) { m.patrol_target } else { ctx.player_pos };
    if dist2d(look, m.pos) > 0.05 {
        m.facing = (look[1] - m.pos[1]).atan2(look[0] - m.pos[0]);
    }
    None
}

impl MonsterDef {
    /// HP at or below which the creature breaks off and flees.
    pub fn max_flee_hp(&self) -> f64 {
        self.hp * self.flee_hp_fraction
    }
}

/// Melee arc test: is `target` inside the swing (reach + its radius, half-angle of the arc)?
pub fn in_swing_arc(origin: [f64; 2], facing: f64, reach: f64, arc_deg: f64, target: [f64; 2], target_radius: f64) -> bool {
    let d = dist2d(origin, target);
    if d > reach + target_radius {
        return false;
    }
    if d < 0.3 {
        return true;
    }
    let ang = (target[1] - origin[1]).atan2(target[0] - origin[0]);
    let ang_slack = (target_radius / d).min(1.0).asin() * 0.5;
    wrap_angle(ang - facing).abs() <= (arc_deg.to_radians() * 0.5) + ang_slack
}

/// Apply a landed sword hit: damage, flash and knockback directed away from the attacker.
pub fn apply_hit(m: &mut Monster, def: &MonsterDef, from: [f64; 2], damage: f64, knockback: f64) {
    m.hp -= damage;
    m.hit_flash = HIT_FLASH_TICKS;
    let dx = m.pos[0] - from[0];
    let dy = m.pos[1] - from[1];
    let n = dx.hypot(dy).max(1e-3);
    let k = (knockback * (1.0 - def.knockback_resist).max(0.0)) / (KNOCKBACK_TICKS as f64 / SIM_HZ);
    m.knock = [dx / n * k, dy / n * k];
    m.knock_left = KNOCKBACK_TICKS;
    if m.state == MonsterState::Windup {
        // A solid hit interrupts the telegraphed strike.
        m.state = MonsterState::Chase;
        m.windup_left = 0;
        m.cooldown = m.cooldown.max(10);
    }
}

/// Deterministic loot roll for a slain monster.
pub fn roll_loot(def: &MonsterDef, rng: &mut DetRng) -> Vec<(String, i32)> {
    def.loot
        .iter()
        .filter_map(|l| {
            if !rng.chance(l.chance as f32) {
                return None;
            }
            let (lo, hi) = (l.qty[0].min(l.qty[1]), l.qty[0].max(l.qty[1]));
            let q = rng.range_i64(lo as i64, hi as i64) as i32;
            (q > 0).then(|| (l.item.clone(), q))
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::content::Content;

    fn def(c: &Content, id: &str) -> MonsterDef {
        c.monster(id).unwrap().clone()
    }

    #[test]
    fn swing_arc_respects_reach_and_facing() {
        assert!(in_swing_arc([0.0, 0.0], 0.0, 1.7, 110.0, [1.5, 0.2], 0.4));
        assert!(!in_swing_arc([0.0, 0.0], 0.0, 1.7, 110.0, [-1.5, 0.0], 0.4), "behind the knight");
        assert!(!in_swing_arc([0.0, 0.0], 0.0, 1.7, 110.0, [3.0, 0.0], 0.4), "out of reach");
    }

    #[test]
    fn monsters_chase_strike_retreat_and_drop_loot() {
        let c = Content::load_repo_default().unwrap();
        let wolf = def(&c, "wolf");
        let world = World::new(1, "w", 40.0, 30.0);
        let mut rng = DetRng::new(3, 7);
        let mut m = Monster::new("m1".into(), &wolf, [10.0, 10.0], 0);
        let ctx = |tick| AiContext { tick, dt: 1.0 / 30.0, night: false, player_pos: [13.0, 10.0], player_alive: true, campfire: None, bounds: [40.0, 30.0] };
        let mut struck = false;
        for t in 0..300 {
            if step_monster(&mut m, &wolf, &ctx(t), &world, &mut rng).is_some() {
                struck = true;
                break;
            }
        }
        assert!(struck, "an aggroed wolf closes in and strikes after its windup");
        apply_hit(&mut m, &wolf, [13.0, 10.0], 35.0, 1.0);
        assert!(m.hit_flash > 0 && m.knock_left > 0);
        for t in 300..330 {
            step_monster(&mut m, &wolf, &ctx(t), &world, &mut rng);
        }
        assert_eq!(m.state, MonsterState::Retreat, "hurt below flee threshold");
        let loot = roll_loot(&wolf, &mut DetRng::new(9, 1));
        assert!(loot.iter().all(|(i, q)| c.item(i).is_some() && *q >= 1));

        // Night predators flee daylight.
        let wraith = def(&c, "ruin_wraith");
        let mut w = Monster::new("m2".into(), &wraith, [5.0, 5.0], 0);
        step_monster(&mut w, &wraith, &ctx(0), &world, &mut rng);
        assert_eq!(w.state, MonsterState::Retreat);
    }
}

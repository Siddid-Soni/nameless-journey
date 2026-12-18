//! Living world: the content-configured world clock (beats from `world.json`), per-NPC override
//! stack (social talks, law, loiter), player-engagement holds, visible task metadata for the
//! client, and lantern lighting at dusk. Movement targets come from each NPC's data-driven
//! schedule (`rpg::schedule`); this director only layers short-lived overrides on top.

use crate::content::{ClockDef, Content};
use crate::game::combat::CombatSystem;
use crate::game::law_and_social::LawSystem;
use crate::rpg::clock::{self as rclock, TimeBlock};
use crate::sim::types::{Archetype, dist2d};
use crate::sim::world::World;
use serde_json::{Value, json};
use std::collections::HashMap;

pub const PRIO_LOITER: i32 = 10;
pub const PRIO_SOCIAL: i32 = 20;
pub const PRIO_EVENT: i32 = 30;
pub const PRIO_LAW: i32 = 40;
pub const ENGAGED_HOLD_TICKS: i64 = 750;
pub const ENGAGED_MAX_DIST_M: f64 = 6.5;

/// Global game clock (minutes since day 0, 00:00) advanced by the authoritative tick.
#[derive(Debug, Clone)]
pub struct WorldClock {
    pub minutes: f64,
    pub ticks_per_minute: i64,
    pub start_minute: f64,
    last_tick: i64,
    /// `(from_minute, beat_id, label)` sorted by minute.
    beats: Vec<(f64, String, String)>,
}

impl Default for WorldClock {
    fn default() -> Self {
        Self::from_def(&ClockDef::default())
    }
}

impl WorldClock {
    pub fn from_def(c: &ClockDef) -> Self {
        let mut beats: Vec<(f64, String, String)> = c
            .beats
            .iter()
            .map(|b| (b.from_minute, b.id.clone(), if b.label.is_empty() { b.id.clone() } else { b.label.clone() }))
            .collect();
        beats.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { minutes: c.start_minute, ticks_per_minute: c.ticks_per_game_minute.max(1), start_minute: c.start_minute, last_tick: 0, beats }
    }

    pub fn reset(&mut self, tick: i64) {
        self.minutes = self.start_minute;
        self.last_tick = tick;
    }

    /// Advance to `tick`; returns the new beat id when a beat boundary was crossed.
    pub fn advance(&mut self, tick: i64, current_beat: &str) -> Option<String> {
        let dt = tick - self.last_tick;
        if dt <= 0 {
            return None;
        }
        self.last_tick = tick;
        self.minutes += dt as f64 / self.ticks_per_minute as f64;
        let b = self.beat();
        (b != current_beat).then_some(b)
    }

    pub fn beat(&self) -> String {
        let m = rclock::minute_of_day(self.minutes);
        if self.beats.is_empty() {
            return "day".into();
        }
        self.beats
            .iter()
            .rev()
            .find(|(from, _, _)| *from <= m)
            .or(self.beats.last())
            .map(|(_, id, _)| id.clone())
            .unwrap_or_default()
    }

    pub fn beat_ids(&self) -> Vec<String> {
        self.beats.iter().map(|b| b.1.clone()).collect()
    }

    /// Jump to the start of `beat` today (or tomorrow if it already passed).
    pub fn jump_to_beat(&mut self, beat: &str, tick: i64) {
        if let Some((from, _, _)) = self.beats.iter().find(|b| b.1 == beat) {
            let day = rclock::day_index(self.minutes) as f64;
            let mut target = day * 1440.0 + from;
            if target <= self.minutes {
                target += 1440.0;
            }
            self.minutes = target;
        }
        self.last_tick = tick;
    }

    pub fn skip_minutes(&mut self, minutes: f64, tick: i64) {
        self.minutes += minutes.max(0.0);
        self.last_tick = tick;
    }

    pub fn day(&self) -> i64 {
        rclock::day_index(self.minutes)
    }

    pub fn hhmm(&self) -> String {
        rclock::hhmm(self.minutes)
    }

    pub fn label(&self, beat: &str) -> String {
        let name = self.beats.iter().find(|b| b.1 == beat).map(|b| b.2.clone()).unwrap_or_else(|| beat.to_string());
        format!("{} {}", name, self.hhmm())
    }
}

#[derive(Debug, Clone)]
pub struct NpcOverride {
    pub owner: String,
    pub prio: i32,
    pub pos: [f64; 2],
    pub label: String,
    pub state: String,
    pub mood: String,
    pub partner_id: Option<String>,
    pub until_tick: i64,
}

#[derive(Debug, Clone)]
pub struct NpcMeta {
    pub task_label: String,
    pub activity_state: String,
    pub mood: String,
    pub partner_id: Option<String>,
}

impl Default for NpcMeta {
    fn default() -> Self {
        Self { task_label: "Going about the day".into(), activity_state: "idle".into(), mood: "calm".into(), partner_id: None }
    }
}

/// Inputs the director needs about an NPC's scheduled stop this tick.
#[derive(Debug, Clone)]
pub struct ScheduleView {
    pub target: [f64; 2],
    pub label: String,
    pub block: TimeBlock,
}

#[derive(Debug, Clone, Default)]
pub struct LivingWorldDirector {
    pub clock: WorldClock,
    overrides: HashMap<String, Vec<NpcOverride>>,
    pub meta: HashMap<String, NpcMeta>,
    pub lit_lanterns: Vec<String>,
    lantern_ids: Vec<String>,
    dusk_minute: f64,
    dawn_minute: f64,
    pub engaged_until: HashMap<String, i64>,
    pub engaged_anchor: HashMap<String, [f64; 2]>,
    pub events: Vec<Value>,
    pub player_name: String,
}

impl LivingWorldDirector {
    pub fn new(content: &Content) -> Self {
        Self {
            clock: WorldClock::from_def(&content.world.clock),
            dusk_minute: content.world.clock.dusk_minute,
            dawn_minute: content.world.clock.dawn_minute,
            player_name: content.world.player.name.clone(),
            ..Default::default()
        }
    }

    /// Re-seat the per-zone state (overrides, metadata, lanterns) for a freshly active zone.
    pub fn enter_zone(&mut self, lantern_ids: Vec<String>, cast: &[String]) {
        self.overrides.clear();
        self.meta.clear();
        self.engaged_until.clear();
        self.engaged_anchor.clear();
        self.events.clear();
        self.lantern_ids = lantern_ids;
        self.lit_lanterns.clear();
        if self.lanterns_should_burn() {
            self.lit_lanterns = self.lantern_ids.clone();
        }
        for nid in cast {
            self.meta.insert(nid.clone(), NpcMeta::default());
        }
    }

    fn lanterns_should_burn(&self) -> bool {
        let m = rclock::minute_of_day(self.clock.minutes);
        m >= self.dusk_minute || m < self.dawn_minute
    }

    pub fn set_override(&mut self, nid: &str, ov: NpcOverride) {
        let list = self.overrides.entry(nid.to_string()).or_default();
        list.retain(|x| x.owner != ov.owner);
        list.push(ov);
    }

    pub fn clear_override(&mut self, nid: &str, owner: &str) {
        if let Some(list) = self.overrides.get_mut(nid) {
            list.retain(|x| x.owner != owner);
        }
    }

    pub fn active_override(&mut self, nid: &str, t: i64) -> Option<NpcOverride> {
        let list = self.overrides.get_mut(nid)?;
        list.retain(|x| x.until_tick > t);
        list.iter().max_by_key(|x| x.prio).cloned()
    }

    pub fn is_engaged(&self, nid: &str, t: i64) -> bool {
        self.engaged_until.get(nid).is_some_and(|&u| t < u)
    }

    pub fn note_player_engaged(&mut self, nid: &str, world: &World, hold_ticks: i64) {
        let t = world.tick;
        let prev = self.engaged_until.get(nid).copied().unwrap_or(0);
        self.engaged_until.insert(nid.to_string(), prev.max(t + hold_ticks));
        if let Some(b) = world.bodies.get(nid) {
            self.engaged_anchor.insert(nid.to_string(), b.pos());
        }
        self.clear_override(nid, "loiter");
    }

    pub fn keep_engaged(&mut self, nid: &str, world: &World) {
        let t = world.tick;
        let prev = self.engaged_until.get(nid).copied().unwrap_or(0);
        self.engaged_until.insert(nid.to_string(), prev.max(t + 240));
        if !self.engaged_anchor.contains_key(nid)
            && let Some(b) = world.bodies.get(nid) {
                self.engaged_anchor.insert(nid.to_string(), b.pos());
            }
    }

    pub fn release_engaged(&mut self, nid: &str) {
        self.engaged_until.remove(nid);
        self.engaged_anchor.remove(nid);
    }

    pub fn available(&mut self, nid: &str, t: i64, combat: &CombatSystem, law: &LawSystem) -> bool {
        if combat_busy(nid, combat) || self.is_engaged(nid, t) || law.npc_busy(nid) {
            return false;
        }
        if let Some(list) = self.overrides.get_mut(nid) {
            list.retain(|x| x.until_tick > t);
            if list.iter().any(|x| !x.owner.starts_with("loiter")) {
                return false;
            }
        }
        true
    }

    /// Override target (social talk, law, loiter) if any; schedules supply the default.
    pub fn target_for_npc(&mut self, nid: &str, t: i64, combat: &CombatSystem) -> Option<[f64; 2]> {
        if combat_busy(nid, combat) {
            return None;
        }
        self.active_override(nid, t).map(|ov| ov.pos)
    }

    /// Lanterns at dusk/dawn + visible task metadata for every NPC in the active zone.
    pub fn update(&mut self, world: &World, cast: &[String], combat: &CombatSystem, law: &LawSystem, schedule: &HashMap<String, ScheduleView>) {
        let t = world.tick;
        let burn = self.lanterns_should_burn();
        if burn && self.lit_lanterns.len() < self.lantern_ids.len() {
            for lid in self.lantern_ids.clone() {
                if !self.lit_lanterns.contains(&lid) {
                    self.lit_lanterns.push(lid.clone());
                    self.events.push(json!({"type": "lantern_lit", "lantern_id": lid, "by": "", "tick": t}));
                }
            }
        } else if !burn && !self.lit_lanterns.is_empty() {
            self.lit_lanterns.clear();
        }
        let Some(p_pos) = world.bodies.get("player").map(|b| b.pos()) else { return };
        let pname = self.player_name.clone();
        for nid in cast {
            let Some(b) = world.bodies.get(nid) else { continue };
            if self.is_engaged(nid, t) && (combat_busy(nid, combat) || law.npc_busy(nid) || dist2d(p_pos, b.pos()) > ENGAGED_MAX_DIST_M) {
                self.release_engaged(nid);
            }
            let ov = self.active_override(nid, t);
            let mut m = NpcMeta::default();
            let cst = combat.npcs.get(nid);
            if cst.is_some_and(|c| c.downed) {
                m = meta("Out cold", "downed", "fearful");
            } else if cst.is_some_and(|c| c.surrendered) {
                m = meta("Begging for mercy", "surrendered", "fearful");
            } else if combat.hostile_npcs.contains(nid) {
                m = meta(&format!("Fighting {pname}"), "fighting", "angry");
            } else if cst.is_some_and(|c| c.flee_ticks > 0) {
                m = meta("Fleeing the fight", "fleeing", "fearful");
            } else if let Some((lbl, st, md)) = law.npc_meta_override(nid) {
                m = meta(&lbl, st, md);
            } else if let Some(ov) = ov {
                m = NpcMeta { task_label: ov.label, activity_state: ov.state, mood: ov.mood, partner_id: ov.partner_id };
            } else if self.is_engaged(nid, t) {
                m = NpcMeta { task_label: format!("Talking with {pname}"), activity_state: "chatting".into(), mood: "calm".into(), partner_id: Some("player".into()) };
            } else if let Some(sv) = schedule.get(nid) {
                let far = dist2d(b.pos(), sv.target) > 1.2;
                let guard = b.archetype == Archetype::Guard;
                m = if far {
                    let verb = if guard { "Patrolling to" } else { "Heading to" };
                    meta(&format!("{verb} {}", sv.label), if guard { "patrolling" } else { "walking" }, "calm")
                } else {
                    match sv.block {
                        TimeBlock::NightSleep => meta(&format!("Resting at {}", sv.label), "sleeping", "tired"),
                        TimeBlock::EveningTavern => meta(&format!("Unwinding at {}", sv.label), "socializing", "warm"),
                        _ => meta(&format!("Busy at {}", sv.label), "working", "calm"),
                    }
                };
            }
            self.meta.insert(nid.clone(), m);
        }
    }

    pub fn l3_line(&self, nid: &str, beat: &str) -> String {
        let lbl = self.meta.get(nid).map(|m| m.task_label.as_str()).unwrap_or("Going about the day");
        format!("Now: {}. Your task: {lbl}.", self.clock.label(beat))
    }
}

fn meta(label: &str, state: &str, mood: &str) -> NpcMeta {
    NpcMeta { task_label: label.into(), activity_state: state.into(), mood: mood.into(), partner_id: None }
}

pub fn combat_busy(nid: &str, combat: &CombatSystem) -> bool {
    let Some(st) = combat.npcs.get(nid) else {
        return false;
    };
    st.downed || st.surrendered || combat.hostile_npcs.contains(nid) || st.flee_ticks > 0 || matches!(st.state.as_str(), "windup" | "recover" | "staggered")
}

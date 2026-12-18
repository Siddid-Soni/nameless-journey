//! Daily schedules built from each NPC's data-driven `routine` (spot ids, named patrol routes, or
//! off-map stops) and the Tier-3 offline simulator.
//!
//! * Every NPC gets a [`DaySchedule`]: one [`ScheduledStop`] per [`TimeBlock`] plus an optional
//!   secret night stop (from `secret_night_stop` in `npcs.json`).
//! * Tier-3: active-zone NPCs out of the player's range stop running perception/S1 and advance
//!   abstractly at 0.1 Hz along their schedule; NPCs of parked (non-active) zones are stepped the
//!   same way by the engine. Exact positions hydrate lazily when they come back into range, on
//!   zone entry, or after a sleep time-skip.

use crate::content::{NpcDef, RoutineEntry, ZoneDef};
use crate::contract::ActivityKind;
use crate::rpg::clock::TimeBlock;
use crate::sim::types::{crc32_str, dist2d};
use crate::sim::world::World;
use serde::Serialize;
use std::collections::HashMap;

pub const TIER3_UPDATE_PERIOD_TICKS: i64 = 300; // 0.1 Hz @ 30 Hz
pub const TIER3_RANGE_M: f64 = 24.0;
pub const TIER3_REENTER_M: f64 = 21.0;
/// Game minutes each patrol waypoint is held before moving on.
pub const PATROL_LEG_MINUTES: f64 = 9.0;

#[derive(Debug, Clone, Serialize)]
pub struct ScheduledStop {
    pub block: TimeBlock,
    pub pos: [f64; 2],
    pub kind: ActivityKind,
    pub label: String,
    /// Off the zone map entirely (fields / wilds): body hidden, Tier-3 only.
    pub offsite: bool,
    pub secret: bool,
    /// Patrol waypoints (empty = stay at `pos`).
    pub route: Vec<[f64; 2]>,
}

impl ScheduledStop {
    /// Where to stand at `minutes` (patrols cycle through their waypoints).
    pub fn target_at(&self, minutes: f64, npc_id: &str) -> [f64; 2] {
        if self.route.is_empty() {
            return self.pos;
        }
        let off = (crc32_str(npc_id) % 7) as f64;
        let leg = ((minutes + off) / PATROL_LEG_MINUTES).floor().max(0.0) as usize;
        self.route[leg % self.route.len()]
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct DaySchedule {
    pub npc_id: String,
    pub zone: String,
    pub stops: Vec<ScheduledStop>,
    pub secret_night: Option<ScheduledStop>,
}

impl DaySchedule {
    pub fn stop_for(&self, block: TimeBlock) -> &ScheduledStop {
        if block == TimeBlock::NightSleep
            && let Some(ref s) = self.secret_night {
                return s;
            }
        self.stops.iter().find(|s| s.block == block).unwrap_or(&self.stops[0])
    }
}

fn kind_for(block: TimeBlock, activity: &str, tags: &[String]) -> ActivityKind {
    let tagged = |t: &str| tags.iter().any(|x| x == t);
    match (block, activity) {
        (TimeBlock::NightSleep, "guard_post" | "patrol") => ActivityKind::Patrol,
        (TimeBlock::NightSleep, _) => ActivityKind::Sleep,
        (_, "guard_post" | "patrol") => ActivityKind::Patrol,
        (_, "shop") => ActivityKind::Shop,
        (_, "tavern") => ActivityKind::Tavern,
        _ if tagged("tavern") => ActivityKind::Tavern,
        _ if tagged("shop") => ActivityKind::Shop,
        _ => ActivityKind::Work,
    }
}

/// Build an NPC's day plan from its routine. `snapped` resolves a spot id to its cleared
/// (walkable) position in the built world; raw content positions are the fallback.
pub fn build_schedule(zone: &ZoneDef, npc: &NpcDef, snapped: &dyn Fn(&str) -> Option<[f64; 2]>) -> DaySchedule {
    let spot_pos = |id: &str| snapped(id).or_else(|| zone.spot(id).map(|s| s.pos)).unwrap_or(zone.spawn);
    let gate_pos = zone.gates.first().map(|g| g.arrive).unwrap_or(zone.spawn);
    let stops = npc
        .routine
        .entries()
        .iter()
        .map(|(bname, entry)| {
            let block = TimeBlock::parse(bname).expect("routine block");
            match entry {
                RoutineEntry::Spot(s) => {
                    let sp = zone.spot(s);
                    ScheduledStop {
                        block,
                        pos: spot_pos(s),
                        kind: kind_for(block, sp.map(|x| x.activity.as_str()).unwrap_or(""), sp.map(|x| x.tags.as_slice()).unwrap_or(&[])),
                        label: sp.map(|x| x.label.clone()).filter(|l| !l.is_empty()).unwrap_or_else(|| s.replace('_', " ")),
                        offsite: false,
                        secret: false,
                        route: Vec::new(),
                    }
                }
                RoutineEntry::Patrol { patrol } => {
                    let route: Vec<[f64; 2]> = zone.patrols.get(patrol).map(|r| r.iter().map(|s| spot_pos(s)).collect()).unwrap_or_default();
                    ScheduledStop {
                        block,
                        pos: route.first().copied().unwrap_or(zone.spawn),
                        kind: if block == TimeBlock::NightSleep { ActivityKind::Sleep } else { ActivityKind::Patrol },
                        label: format!("the {} patrol", patrol.replace('_', " ")),
                        offsite: false,
                        secret: false,
                        route,
                    }
                }
                RoutineEntry::Offsite { offsite } => ScheduledStop { block, pos: gate_pos, kind: ActivityKind::Work, label: offsite.clone(), offsite: true, secret: false, route: Vec::new() },
            }
        })
        .collect();
    let secret_night = npc.secret_night_stop.as_ref().map(|ns| ScheduledStop {
        block: TimeBlock::NightSleep,
        pos: ns.pos,
        kind: ActivityKind::Work,
        label: ns.label.clone(),
        offsite: false,
        secret: true,
        route: Vec::new(),
    });
    DaySchedule { npc_id: npc.id.clone(), zone: npc.zone.clone(), stops, secret_night }
}

#[derive(Debug, Clone, Serialize)]
pub struct OfflineState {
    pub offline: bool,
    pub offsite: bool,
    pub abstract_pos: [f64; 2],
    pub block: TimeBlock,
    pub last_update_tick: i64,
    pub needs_hydration: bool,
    pub label: String,
}

/// Tier-3 offline simulator for the active zone's residents.
#[derive(Debug, Clone, Default)]
pub struct Tier3Sim {
    pub states: HashMap<String, OfflineState>,
    pub updates: u64,
    pub hydrations: u64,
    /// Residents of parked (non-active) zones, all offline.
    pub parked_offline: usize,
}

impl Tier3Sim {
    pub fn reset(&mut self) {
        self.states.clear();
        self.updates = 0;
        self.hydrations = 0;
        self.parked_offline = 0;
    }

    /// Forget per-NPC state (zone switch); counters survive.
    pub fn clear_states(&mut self) {
        self.states.clear();
    }

    pub fn is_offline(&self, npc: &str) -> bool {
        self.states.get(npc).is_some_and(|s| s.offline)
    }

    pub fn is_offsite(&self, npc: &str) -> bool {
        self.states.get(npc).is_some_and(|s| s.offsite)
    }

    pub fn offline_count(&self) -> usize {
        self.states.values().filter(|s| s.offline).count() + self.parked_offline
    }

    /// Classify + advance the active zone's residents. Returns NPC ids that just came back
    /// online (to hydrate). `gate_pos` is where offsite residents leave/re-enter the zone.
    #[allow(clippy::too_many_arguments)]
    pub fn tick(&mut self, tick: i64, minutes: f64, player_pos: [f64; 2], gate_pos: [f64; 2], world: &World, schedules: &HashMap<String, DaySchedule>, order: &[String], pinned: &dyn Fn(&str) -> bool) -> Vec<String> {
        let block = TimeBlock::from_minutes(minutes);
        let mut came_online = Vec::new();
        for nid in order {
            let Some(sched) = schedules.get(nid) else { continue };
            let stop = sched.stop_for(block);
            let target = stop.target_at(minutes, nid);
            let body_pos = world.bodies.get(nid).map(|b| b.pos()).unwrap_or(target);
            let st = self.states.entry(nid.clone()).or_insert_with(|| OfflineState {
                offline: false,
                offsite: false,
                abstract_pos: body_pos,
                block,
                last_update_tick: tick,
                needs_hydration: false,
                label: stop.label.clone(),
            });
            let ref_pos = if st.offline { st.abstract_pos } else { body_pos };
            let d = dist2d(ref_pos, player_pos);
            // Offsite stops: walk to the gate first, then vanish past it.
            let gone_offsite = stop.offsite && (st.offline || dist2d(body_pos, gate_pos) <= 1.9);
            let want_offline = !pinned(nid) && (gone_offsite || if st.offline { d > TIER3_REENTER_M } else { d > TIER3_RANGE_M });
            if want_offline && !st.offline {
                st.offline = true;
                st.abstract_pos = body_pos;
                st.last_update_tick = tick - TIER3_UPDATE_PERIOD_TICKS;
            }
            if st.offline && tick - st.last_update_tick >= TIER3_UPDATE_PERIOD_TICKS {
                st.block = block;
                st.abstract_pos = target;
                st.offsite = stop.offsite;
                st.label = stop.label.clone();
                st.last_update_tick = tick;
                st.needs_hydration = true;
                self.updates += 1;
            }
            if !want_offline && st.offline {
                if st.offsite {
                    st.abstract_pos = gate_pos;
                    st.needs_hydration = true;
                }
                st.offline = false;
                st.offsite = false;
                if st.needs_hydration {
                    came_online.push(nid.clone());
                }
            }
        }
        came_online
    }

    /// After a sleep time-skip every active-zone resident's abstract state jumps to the new stop.
    pub fn time_skip(&mut self, tick: i64, minutes: f64, schedules: &HashMap<String, DaySchedule>, order: &[String]) {
        let block = TimeBlock::from_minutes(minutes);
        for nid in order {
            let Some(sched) = schedules.get(nid) else { continue };
            let stop = sched.stop_for(block);
            let st = self.states.entry(nid.clone()).or_insert_with(|| OfflineState {
                offline: false,
                offsite: false,
                abstract_pos: stop.pos,
                block,
                last_update_tick: tick,
                needs_hydration: true,
                label: stop.label.clone(),
            });
            st.block = block;
            st.abstract_pos = stop.target_at(minutes, nid);
            st.offsite = stop.offsite;
            st.label = stop.label.clone();
            st.last_update_tick = tick;
            st.needs_hydration = true;
            self.updates += 1;
        }
    }

    /// Mark hydrated; returns the exact position to write into the body.
    pub fn take_hydration(&mut self, npc: &str) -> Option<[f64; 2]> {
        let st = self.states.get_mut(npc)?;
        if !st.needs_hydration {
            return None;
        }
        st.needs_hydration = false;
        self.hydrations += 1;
        Some(st.abstract_pos)
    }
}

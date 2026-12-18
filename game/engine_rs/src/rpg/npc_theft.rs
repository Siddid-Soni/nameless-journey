//! NPC theft: deterministic `pickpocket` (crowded spots, player distracted / facing away) and
//! `camp_steal` (player sleeping outdoors). Loot moves to the thief (`stolen_from_player`),
//! optional witnesses and clues are left behind, and confronting the thief injects evidence into
//! `active_context` so System 2 can `deny_accusation`, `return_stolen_item`, or escalate.

use crate::rpg::rng::DetRng;
use crate::sim::types::{dist2d, wrap_angle};
use serde::Serialize;
use std::collections::HashMap;

pub const PICKPOCKET_CHECK_TICKS: i64 = 30;
pub const PICKPOCKET_RANGE_M: f64 = 1.35;
pub const PICKPOCKET_COOLDOWN_TICKS: i64 = 30 * 90;
pub const CROWD_RADIUS_M: f64 = 3.0;
pub const BEHIND_ANGLE_DEG: f64 = 100.0;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TheftKind {
    Pickpocket,
    CampSteal,
}

#[derive(Debug, Clone, Serialize)]
pub struct TheftRecord {
    pub id: u32,
    pub kind: TheftKind,
    pub thief: String,
    pub silver: i64,
    pub tick: i64,
    pub noticed: bool,
    pub witnesses: Vec<String>,
    pub clue: Option<String>,
    /// The player has a lead on the thief (noticed, a witness told them, or found the clue).
    pub suspect_known: bool,
    pub returned: bool,
    pub confronted: bool,
}

#[derive(Debug, Clone, Copy)]
pub struct PickpocketCtx {
    pub player_pos: [f64; 2],
    pub player_facing: f64,
    pub player_distracted: bool,
    pub player_drunk: f32,
    pub player_silver: i64,
    pub crowd_near_player: u32,
}

#[derive(Debug, Clone)]
pub struct NpcTheftSystem {
    pub thieves: Vec<String>,
    pub records: Vec<TheftRecord>,
    cooldown: HashMap<String, i64>,
    rng: DetRng,
    next_id: u32,
    pub last_check: i64,
}

impl NpcTheftSystem {
    pub fn new(seed: u64, thieves: Vec<String>) -> Self {
        Self {
            thieves,
            records: Vec::new(),
            cooldown: HashMap::new(),
            rng: DetRng::new(seed, 0x7_41EF),
            next_id: 0,
            last_check: 0,
        }
    }

    pub fn reset(&mut self, seed: u64) {
        let thieves = std::mem::take(&mut self.thieves);
        *self = Self::new(seed, thieves);
    }

    pub fn is_thief(&self, npc: &str) -> bool {
        self.thieves.iter().any(|t| t == npc)
    }

    /// Is `thief_pos` behind the player (outside the player's forward cone)?
    pub fn behind_player(ctx: &PickpocketCtx, thief_pos: [f64; 2]) -> bool {
        let ang = (thief_pos[1] - ctx.player_pos[1]).atan2(thief_pos[0] - ctx.player_pos[0]);
        wrap_angle(ang - ctx.player_facing).abs().to_degrees() >= BEHIND_ANGLE_DEG
    }

    /// Try a pickpocket by `thief` at `thief_pos`. Returns the new record (caller moves silver,
    /// fills witnesses, and notifies the player if `noticed`).
    pub fn try_pickpocket(&mut self, tick: i64, thief: &str, thief_pos: [f64; 2], ctx: &PickpocketCtx) -> Option<TheftRecord> {
        if !self.is_thief(thief) || ctx.player_silver <= 0 {
            return None;
        }
        if self.cooldown.get(thief).is_some_and(|&t| tick < t) {
            return None;
        }
        if dist2d(thief_pos, ctx.player_pos) > PICKPOCKET_RANGE_M {
            return None;
        }
        let behind = Self::behind_player(ctx, thief_pos);
        let crowded = ctx.crowd_near_player >= 2;
        if !(behind && (crowded || ctx.player_distracted)) {
            return None;
        }
        let p = 0.18 + if ctx.player_distracted { 0.12 } else { 0.0 } + (ctx.player_drunk / 100.0) * 0.15;
        if !self.rng.chance(p) {
            return None;
        }
        self.cooldown.insert(thief.to_string(), tick + PICKPOCKET_COOLDOWN_TICKS);
        let amount = ctx.player_silver.min(self.rng.range_i64(2, 6));
        let notice_p = (0.4 - ctx.player_drunk * 0.003 - if ctx.player_distracted { 0.1 } else { 0.0 }).clamp(0.08, 0.5);
        let noticed = self.rng.chance(notice_p);
        Some(self.push(TheftKind::Pickpocket, thief, amount, tick, noticed, None))
    }

    pub fn record_camp_steal(&mut self, tick: i64, thief: &str, amount: i64) -> TheftRecord {
        let clue = format!("a tar-stained glove from {}'s barrels by your bedroll", first_name(thief));
        self.push(TheftKind::CampSteal, thief, amount, tick, false, Some(clue))
    }

    fn push(&mut self, kind: TheftKind, thief: &str, silver: i64, tick: i64, noticed: bool, clue: Option<String>) -> TheftRecord {
        self.next_id += 1;
        let rec = TheftRecord {
            id: self.next_id,
            kind,
            thief: thief.to_string(),
            silver,
            tick,
            noticed,
            witnesses: Vec::new(),
            suspect_known: noticed || clue.is_some(),
            clue,
            returned: false,
            confronted: false,
        };
        self.records.push(rec.clone());
        rec
    }

    pub fn set_witnesses(&mut self, id: u32, witnesses: Vec<String>) {
        if let Some(r) = self.records.iter_mut().find(|r| r.id == id) {
            r.witnesses = witnesses;
        }
    }

    /// A witness told Kael who did it (channelled through an S2 conversation).
    pub fn learn_suspect(&mut self, thief: &str) {
        for r in self.records.iter_mut().filter(|r| r.thief == thief && !r.returned) {
            r.suspect_known = true;
        }
    }

    pub fn open_theft_by(&self, thief: &str) -> Option<&TheftRecord> {
        self.records.iter().rev().find(|r| r.thief == thief && !r.returned)
    }

    /// Evidence line for confrontation, only if the player has a lead.
    pub fn evidence_against(&self, thief: &str) -> Option<String> {
        let r = self.open_theft_by(thief).filter(|r| r.suspect_known)?;
        let how = if let Some(ref c) = r.clue {
            format!("found {c}")
        } else if r.noticed {
            "felt your hand in the purse".to_string()
        } else if !r.witnesses.is_empty() {
            "a witness named you".to_string()
        } else {
            "has a hunch".to_string()
        };
        let pn = crate::content::player_name();
        Some(format!(
            "{pn} accuses you of lifting {} silver ({}); evidence: {pn} {}",
            r.silver,
            match r.kind {
                TheftKind::Pickpocket => "from their purse in the crowd",
                TheftKind::CampSteal => "from their camp while they slept",
            },
            how
        ))
    }

    pub fn mark_confronted(&mut self, thief: &str) {
        for r in self.records.iter_mut().filter(|r| r.thief == thief && !r.returned) {
            r.confronted = true;
        }
    }

    /// `return_stolen_item`: total silver handed back.
    pub fn mark_returned(&mut self, thief: &str) -> i64 {
        let mut total = 0;
        for r in self.records.iter_mut().filter(|r| r.thief == thief && !r.returned) {
            r.returned = true;
            total += r.silver;
        }
        total
    }

    pub fn total_unreturned(&self) -> i64 {
        self.records.iter().filter(|r| !r.returned).map(|r| r.silver).sum()
    }
}

pub fn first_name(npc_id: &str) -> String {
    crate::rpg::memory::capitalize(npc_id.rsplit('_').next().unwrap_or(npc_id))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ctx(facing: f64, crowd: u32) -> PickpocketCtx {
        PickpocketCtx {
            player_pos: [10.0, 10.0],
            player_facing: facing,
            player_distracted: true,
            player_drunk: 20.0,
            player_silver: 30,
            crowd_near_player: crowd,
        }
    }

    #[test]
    fn pickpocket_needs_behind_and_crowd_or_distraction() {
        let mut s = NpcTheftSystem::new(3, vec!["gt_p_nell".into()]);
        // In front of the player: never.
        for t in 0..500 {
            assert!(s.try_pickpocket(t * 30, "gt_p_nell", [11.0, 10.0], &ctx(0.0, 3)).is_none());
        }
        assert!(s.try_pickpocket(0, "oak_m_tilda", [9.0, 10.0], &ctx(0.0, 3)).is_none(), "non-thief");
        let mut got = None;
        for t in 0..2000 {
            if let Some(r) = s.try_pickpocket(t * 30, "gt_p_nell", [9.0, 10.0], &ctx(0.0, 3)) {
                got = Some(r);
                break;
            }
        }
        let r = got.expect("eventually lifts a purse from behind");
        assert!((2..=6).contains(&r.silver));
        s.learn_suspect("gt_p_nell");
        assert!(s.evidence_against("gt_p_nell").unwrap().contains("silver"));
        assert_eq!(s.mark_returned("gt_p_nell"), r.silver);
        assert!(s.evidence_against("gt_p_nell").is_none());
        let c = s.record_camp_steal(5000, "gt_p_jory", 7);
        assert!(c.suspect_known && s.evidence_against("gt_p_jory").unwrap().contains("camp"));
    }
}

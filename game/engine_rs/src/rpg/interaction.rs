//! `SalienceArbiter`: decides when an NPC *earns* a System-2 wake-up to initiate contact with the
//! player — greet, ask a favor, collect a debt, invite to a drink / tavern game, or confront a
//! wanted player. Driven by S1 v3 `beta_initiate`, or by deterministic proximity / familiarity /
//! debt / tavern rules under S1 v2. Low trust turns an initiation into a curt refusal or excuse.

use serde::Serialize;
use std::collections::{HashMap, HashSet};

pub const ARBITER_PERIOD_TICKS: i64 = 30;
pub const GLOBAL_COOLDOWN_TICKS: i64 = 30 * 25;
pub const NPC_COOLDOWN_TICKS: i64 = 30 * 45;
pub const INITIATE_RANGE_M: f64 = 3.6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum InitiationKind {
    Greet,
    AskFavor,
    CollectDebt,
    InviteDrink,
    InviteGame,
    ConfrontWanted,
    Refuse,
}

impl InitiationKind {
    pub fn as_str(self) -> &'static str {
        match self {
            InitiationKind::Greet => "greet",
            InitiationKind::AskFavor => "ask_favor",
            InitiationKind::CollectDebt => "collect_debt",
            InitiationKind::InviteDrink => "invite_drink",
            InitiationKind::InviteGame => "invite_game",
            InitiationKind::ConfrontWanted => "confront_wanted",
            InitiationKind::Refuse => "refuse",
        }
    }

    /// `active_context` line telling S2 *why* it woke up.
    pub fn context_line(self) -> String {
        let line = match self {
            InitiationKind::Greet => "you decided to greet {player} first (you recognise them)",
            InitiationKind::AskFavor => "you decided to approach {player} and ask a small favor tied to your personal stake",
            InitiationKind::CollectDebt => "you decided to approach {player} about the debt between you",
            InitiationKind::InviteDrink => "you decided to invite {player} for a drink at the tavern",
            InitiationKind::InviteGame => "you decided to invite {player} to a tavern game for a small wager (invite_tavern_game)",
            InitiationKind::ConfrontWanted => "you recognised {player} from the bounty poster and must confront them",
            InitiationKind::Refuse => "{player} is hovering near you; you distrust them and want to brush them off with an excuse",
        };
        line.replace(crate::content::PLAYER_TOKEN, &crate::content::player_name())
    }
}

/// Per-candidate facts the engine gathers (all from the NPC's own perspective).
#[derive(Debug, Clone)]
pub struct Candidate {
    pub npc_id: String,
    pub dist: f64,
    pub sees_player: bool,
    pub trust: f32,
    pub familiarity: i32,
    pub has_debt: bool,
    pub at_tavern: bool,
    pub tavern_hours: bool,
    pub sociability: f32,
    pub is_guard: bool,
    pub knows_wanted: bool,
    pub hostile: bool,
    pub busy: bool,
    pub has_stake: bool,
    pub gambler: bool,
}

#[derive(Debug, Clone, Default)]
pub struct SalienceArbiter {
    last_global: i64,
    per_npc: HashMap<String, i64>,
    beta_fired: HashSet<String>,
    greeted: HashSet<String>,
    pub fired: Vec<(i64, String, InitiationKind)>,
}

impl SalienceArbiter {
    pub fn reset(&mut self) {
        *self = Self {
            last_global: -GLOBAL_COOLDOWN_TICKS,
            ..Default::default()
        };
    }

    /// S1 v3 `beta_initiate` rising edge for this NPC.
    pub fn note_beta_initiate(&mut self, npc: &str) {
        self.beta_fired.insert(npc.to_string());
    }

    fn rule_kind(&self, c: &Candidate) -> Option<InitiationKind> {
        if c.is_guard && c.knows_wanted && c.sees_player {
            return Some(InitiationKind::ConfrontWanted);
        }
        if c.trust < -0.25 {
            return (c.dist <= 2.2).then_some(InitiationKind::Refuse);
        }
        if c.has_debt {
            return Some(InitiationKind::CollectDebt);
        }
        if c.at_tavern && c.tavern_hours && c.trust >= -0.05 {
            return Some(if c.gambler { InitiationKind::InviteGame } else { InitiationKind::InviteDrink });
        }
        if c.trust >= 0.3 && c.has_stake {
            return Some(InitiationKind::AskFavor);
        }
        if !self.greeted.contains(&c.npc_id) && (c.familiarity > 0 || c.sociability >= 0.7) {
            return Some(InitiationKind::Greet);
        }
        None
    }

    /// Pick at most one initiation this period. `v3` requires a `beta_initiate` edge (except for
    /// a guard confronting a wanted player, which is a duty, not a social choice).
    pub fn pick(&mut self, tick: i64, candidates: &[Candidate], v3: bool, player_engaged: bool) -> Option<(String, InitiationKind)> {
        if player_engaged || tick - self.last_global < GLOBAL_COOLDOWN_TICKS {
            self.beta_fired.clear();
            return None;
        }
        let mut best: Option<(f64, String, InitiationKind)> = None;
        for c in candidates {
            if c.hostile || c.busy || !c.sees_player || c.dist > INITIATE_RANGE_M {
                continue;
            }
            if self.per_npc.get(&c.npc_id).is_some_and(|&t| tick - t < NPC_COOLDOWN_TICKS) {
                continue;
            }
            let Some(kind) = self.rule_kind(c) else { continue };
            if v3 && kind != InitiationKind::ConfrontWanted && !self.beta_fired.contains(&c.npc_id) {
                continue;
            }
            let prio = match kind {
                InitiationKind::ConfrontWanted => 100.0,
                InitiationKind::CollectDebt => 60.0,
                InitiationKind::InviteGame | InitiationKind::InviteDrink => 40.0,
                InitiationKind::AskFavor => 30.0,
                InitiationKind::Refuse => 20.0,
                InitiationKind::Greet => 10.0,
            } - c.dist;
            if best.as_ref().is_none_or(|b| prio > b.0) {
                best = Some((prio, c.npc_id.clone(), kind));
            }
        }
        self.beta_fired.clear();
        let (_, npc, kind) = best?;
        self.last_global = tick;
        self.per_npc.insert(npc.clone(), tick);
        self.greeted.insert(npc.clone());
        self.fired.push((tick, npc.clone(), kind));
        Some((npc, kind))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(id: &str) -> Candidate {
        Candidate {
            npc_id: id.into(),
            dist: 2.0,
            sees_player: true,
            trust: 0.1,
            familiarity: 1,
            has_debt: false,
            at_tavern: false,
            tavern_hours: false,
            sociability: 0.6,
            is_guard: false,
            knows_wanted: false,
            hostile: false,
            busy: false,
            has_stake: true,
            gambler: false,
        }
    }

    #[test]
    fn rules_priorities_cooldowns_and_v3_gate() {
        let mut a = SalienceArbiter::default();
        a.reset();
        let mut g = cand("oak_g_rowan");
        g.is_guard = true;
        g.knows_wanted = true;
        let mut t = cand("oak_c_bertram");
        t.at_tavern = true;
        t.tavern_hours = true;
        t.gambler = true;
        assert_eq!(a.pick(1000, &[t.clone(), g.clone()], false, false).unwrap().1, InitiationKind::ConfrontWanted);
        assert!(a.pick(1001, &[t.clone()], false, false).is_none(), "global cooldown");
        assert_eq!(a.pick(1000 + GLOBAL_COOLDOWN_TICKS, &[t.clone()], false, false).unwrap().1, InitiationKind::InviteGame);
        // v3: needs a beta_initiate edge
        let mut a3 = SalienceArbiter::default();
        a3.reset();
        let gr = cand("oak_c_agnes");
        assert!(a3.pick(5000, std::slice::from_ref(&gr), true, false).is_none());
        a3.note_beta_initiate("oak_c_agnes");
        assert_eq!(a3.pick(5000, std::slice::from_ref(&gr), true, false).unwrap().1, InitiationKind::Greet);
        // low trust -> refusal, engaged -> nothing
        let mut low = cand("oak_c_tobin");
        low.trust = -0.6;
        let mut a4 = SalienceArbiter::default();
        a4.reset();
        assert!(a4.pick(9000, &[low.clone()], false, true).is_none());
        assert_eq!(a4.pick(9000, &[low], false, false).unwrap().1, InitiationKind::Refuse);
    }
}

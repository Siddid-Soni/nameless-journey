//! Deterministic tavern minigames: dice, cards ("Harbor Twenty-One"), drinking contest and arm
//! wrestling, each with a silver wager. Dishonest/greedy NPCs may trigger the `cheat_roll` hook
//! (`cheat_in_game`); the player can catch it. Every game produces a one-line `active_context` for
//! `L3` and a `Gambling` episode for the NPC's memory.

use crate::rpg::rng::DetRng;
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum GameKind {
    Dice,
    Cards,
    Drinking,
    ArmWrestle,
}

impl GameKind {
    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "dice" => Some(GameKind::Dice),
            "cards" => Some(GameKind::Cards),
            "drinking" => Some(GameKind::Drinking),
            "arm_wrestle" | "armwrestle" | "arm" => Some(GameKind::ArmWrestle),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            GameKind::Dice => "dice",
            GameKind::Cards => "cards",
            GameKind::Drinking => "drinking",
            GameKind::ArmWrestle => "arm_wrestle",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            GameKind::Dice => "tavern dice",
            GameKind::Cards => "Twenty-One",
            GameKind::Drinking => "a drinking contest",
            GameKind::ArmWrestle => "arm wrestling",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Outcome {
    PlayerWon,
    NpcWon,
    Draw,
    Forfeit,
}

/// NPC personality inputs that shape play.
#[derive(Debug, Clone, Copy)]
pub struct Opponent {
    pub dishonest: bool,
    pub tolerance: f32,
    pub strength: f32,
}

#[derive(Debug, Clone, Serialize)]
pub struct TavernGame {
    pub kind: GameKind,
    pub npc_id: String,
    pub npc_name: String,
    pub wager: i64,
    pub pot: i64,
    pub round: u32,
    pub player_score: i64,
    pub npc_score: i64,
    pub player_cards: Vec<i64>,
    pub npc_cards: Vec<i64>,
    pub player_drunk: f32,
    pub npc_drunk: f32,
    /// Arm wrestle tug position in [-100, 100] (+ = player winning).
    pub progress: i64,
    pub rerolled: bool,
    pub npc_cheated: bool,
    pub cheat_detected: bool,
    pub force_cheat: bool,
    pub log: Vec<String>,
    pub outcome: Option<Outcome>,
    #[serde(skip)]
    pub opponent_dishonest: bool,
    #[serde(skip)]
    pub opponent_tolerance: f32,
    #[serde(skip)]
    pub opponent_strength: f32,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Settlement {
    pub outcome: Outcome,
    /// Silver delta for the player (+ won, - lost).
    pub player_delta: i64,
    pub npc_cheated: bool,
    pub cheat_detected: bool,
    pub summary: String,
}

#[derive(Debug, Clone)]
pub struct TavernSystem {
    pub active: Option<TavernGame>,
    rng: DetRng,
    pub history: Vec<(String, GameKind, Outcome, i64)>,
}

impl TavernSystem {
    pub fn new(seed: u64) -> Self {
        Self {
            active: None,
            rng: DetRng::new(seed, 0x7A_7E57),
            history: Vec::new(),
        }
    }

    pub fn reset(&mut self, seed: u64) {
        *self = Self::new(seed);
    }

    pub fn start(&mut self, kind: GameKind, npc_id: &str, npc_name: &str, wager: i64, opp: Opponent, player_drunk: f32) -> &TavernGame {
        let wager = wager.max(1);
        let mut g = TavernGame {
            kind,
            npc_id: npc_id.to_string(),
            npc_name: npc_name.to_string(),
            wager,
            pot: wager * 2,
            round: 0,
            player_score: 0,
            npc_score: 0,
            player_cards: Vec::new(),
            npc_cards: Vec::new(),
            player_drunk,
            npc_drunk: 0.0,
            progress: 0,
            rerolled: false,
            npc_cheated: false,
            cheat_detected: false,
            force_cheat: false,
            log: vec![format!("{npc_name} matches your {wager} silver. Pot: {} silver.", wager * 2)],
            outcome: None,
            opponent_dishonest: opp.dishonest,
            opponent_tolerance: opp.tolerance,
            opponent_strength: opp.strength,
        };
        if kind == GameKind::Cards {
            let a = self.card();
            let b = self.card();
            g.player_cards = vec![a, b];
            let c = self.card();
            let d = self.card();
            g.npc_cards = vec![c, d];
            g.log.push(format!("You hold {} ({}).", fmt_cards(&g.player_cards), hand_total(&g.player_cards)));
        }
        self.active = Some(g);
        self.active.as_ref().expect("just set")
    }

    fn card(&mut self) -> i64 {
        // 2..11 with face cards counted as 10
        let r = self.rng.range_i64(1, 13);
        match r {
            1 => 11,
            11..=13 => 10,
            n => n,
        }
    }

    /// Options the UI should offer right now.
    pub fn options(&self) -> Vec<(&'static str, &'static str)> {
        let Some(g) = self.active.as_ref() else { return Vec::new() };
        if g.outcome.is_some() {
            return vec![("leave", "Collect & leave")];
        }
        let mut v = match g.kind {
            GameKind::Dice if g.round == 0 => vec![("roll", "Roll the dice")],
            GameKind::Dice if !g.rerolled => vec![("accept", "Stand on it"), ("reroll", "Reroll once")],
            GameKind::Dice => vec![("accept", "Stand on it")],
            GameKind::Cards => vec![("hit", "Draw a card"), ("stand", "Stand")],
            GameKind::Drinking => vec![("drink", "Down another"), ("yield", "Yield")],
            GameKind::ArmWrestle => vec![("push", "Push hard"), ("hold", "Hold steady")],
        };
        if g.npc_cheated && !g.cheat_detected {
            v.push(("accuse", "Accuse them of cheating"));
        }
        v.push(("forfeit", "Forfeit"));
        v
    }

    /// `cheat_roll` hook: dishonest opponents cheat when behind (or when S2 chose `cheat_in_game`).
    fn cheat_roll(&mut self, behind: bool) -> bool {
        let Some(g) = self.active.as_ref() else { return false };
        let p = if g.force_cheat {
            1.0
        } else if g.opponent_dishonest {
            if behind { 0.7 } else { 0.25 }
        } else {
            0.0
        };
        let cheat = self.rng.chance(p);
        if cheat {
            // Perception: sober eyes catch more.
            let player_drunk = self.active.as_ref().map(|g| g.player_drunk).unwrap_or(0.0);
            let notice = (0.45 - player_drunk * 0.004).clamp(0.08, 0.6);
            let seen = self.rng.chance(notice);
            if let Some(g) = self.active.as_mut() {
                g.npc_cheated = true;
                g.force_cheat = false;
                if seen {
                    g.log.push(format!("You glimpse {} palming a die/card!", g.npc_name));
                }
            }
        }
        cheat
    }

    /// Advance the active game with a player move.
    pub fn apply(&mut self, mv: &str) -> Result<Option<Settlement>, String> {
        let Some(kind) = self.active.as_ref().map(|g| g.kind) else {
            return Err("No game in progress.".into());
        };
        if self.active.as_ref().is_some_and(|g| g.outcome.is_some()) {
            return Ok(None);
        }
        match (kind, mv) {
            (_, "forfeit") => return Ok(Some(self.settle(Outcome::Forfeit))),
            (_, "accuse") => {
                let caught = self.active.as_ref().is_some_and(|g| g.npc_cheated);
                if let Some(g) = self.active.as_mut() {
                    g.cheat_detected = caught;
                    g.log.push(if caught {
                        format!("You catch {} cheating! The table turns on them.", g.npc_name)
                    } else {
                        format!("{} bristles: there was no cheating.", g.npc_name)
                    });
                }
                return Ok(Some(self.settle(if caught { Outcome::PlayerWon } else { Outcome::Forfeit })));
            }
            (GameKind::Dice, "roll") | (GameKind::Dice, "reroll") => {
                let p = self.rng.d6() + self.rng.d6();
                if let Some(g) = self.active.as_mut() {
                    if mv == "reroll" {
                        g.rerolled = true;
                    }
                    g.player_score = p;
                    g.round += 1;
                    g.log.push(format!("You roll {p}."));
                }
            }
            (GameKind::Dice, "accept") => {
                let p = self.active.as_ref().map(|g| g.player_score).unwrap_or(0);
                let behind = p >= 8;
                let cheat = self.cheat_roll(behind);
                let mut dice = [self.rng.d6(), self.rng.d6(), self.rng.d6()];
                let n = if cheat {
                    dice.sort_unstable();
                    dice[1] + dice[2]
                } else {
                    dice[0] + dice[1]
                };
                if let Some(g) = self.active.as_mut() {
                    g.npc_score = n;
                    g.log.push(format!("{} rolls {n}.", g.npc_name));
                }
                let o = match p.cmp(&n) {
                    std::cmp::Ordering::Greater => Outcome::PlayerWon,
                    std::cmp::Ordering::Less => Outcome::NpcWon,
                    std::cmp::Ordering::Equal => Outcome::Draw,
                };
                return Ok(Some(self.settle(o)));
            }
            (GameKind::Cards, "hit") => {
                let c = self.card();
                let total = if let Some(g) = self.active.as_mut() {
                    g.player_cards.push(c);
                    g.round += 1;
                    let t = hand_total(&g.player_cards);
                    g.log.push(format!("You draw {c}: {} ({t}).", fmt_cards(&g.player_cards)));
                    t
                } else {
                    0
                };
                if total > 21 {
                    return Ok(Some(self.settle(Outcome::NpcWon)));
                }
            }
            (GameKind::Cards, "stand") => {
                let p = self.active.as_ref().map(|g| hand_total(&g.player_cards)).unwrap_or(0);
                loop {
                    let n = self.active.as_ref().map(|g| hand_total(&g.npc_cards)).unwrap_or(0);
                    if n >= 16 {
                        break;
                    }
                    let behind = n < p;
                    let cheat = self.cheat_roll(behind);
                    let mut c = self.card();
                    if cheat {
                        // swap for the better of two draws that does not bust
                        let c2 = self.card();
                        let best = [c, c2].into_iter().filter(|&x| n + x <= 21).max().unwrap_or(c.min(c2));
                        c = best;
                    }
                    if let Some(g) = self.active.as_mut() {
                        g.npc_cards.push(c);
                    }
                }
                let n = self.active.as_ref().map(|g| hand_total(&g.npc_cards)).unwrap_or(0);
                if let Some(g) = self.active.as_mut() {
                    g.player_score = p;
                    g.npc_score = n;
                    g.log.push(format!("{} shows {} ({n}).", g.npc_name, fmt_cards(&g.npc_cards)));
                }
                let o = if n > 21 || p > n {
                    Outcome::PlayerWon
                } else if n > p {
                    Outcome::NpcWon
                } else {
                    Outcome::Draw
                };
                return Ok(Some(self.settle(o)));
            }
            (GameKind::Drinking, "drink") => {
                let pd = 14.0 + self.rng.next_f32() * 8.0;
                let nd = (14.0 + self.rng.next_f32() * 8.0) * (1.4 - self.active.as_ref().map(|g| g.opponent_tolerance).unwrap_or(0.5));
                let (player, npc) = if let Some(g) = self.active.as_mut() {
                    g.player_drunk = (g.player_drunk + pd).min(100.0);
                    g.npc_drunk = (g.npc_drunk + nd).min(100.0);
                    g.round += 1;
                    g.log.push(format!(
                        "Round {}: you're at {:.0}, {} at {:.0}.",
                        g.round, g.player_drunk, g.npc_name, g.npc_drunk
                    ));
                    (g.player_drunk, g.npc_drunk)
                } else {
                    (0.0, 0.0)
                };
                if player >= 95.0 && npc >= 95.0 {
                    return Ok(Some(self.settle(Outcome::Draw)));
                } else if player >= 95.0 {
                    return Ok(Some(self.settle(Outcome::NpcWon)));
                } else if npc >= 95.0 {
                    return Ok(Some(self.settle(Outcome::PlayerWon)));
                }
            }
            (GameKind::Drinking, "yield") => return Ok(Some(self.settle(Outcome::NpcWon))),
            (GameKind::ArmWrestle, "push") | (GameKind::ArmWrestle, "hold") => {
                let strength = self.active.as_ref().map(|g| g.opponent_strength).unwrap_or(0.5);
                let push = mv == "push";
                let mine = if push { self.rng.range_i64(8, 30) } else { self.rng.range_i64(4, 14) };
                let behind = self.active.as_ref().is_some_and(|g| g.progress > 30);
                let cheat = self.cheat_roll(behind);
                let theirs = (self.rng.range_i64(6, 22) as f32 * (0.6 + strength)) as i64 + if cheat { 12 } else { 0 };
                let prog = if let Some(g) = self.active.as_mut() {
                    g.progress = (g.progress + mine - theirs).clamp(-100, 100);
                    g.round += 1;
                    g.log.push(format!("Round {}: the arms lean {} ({}).", g.round, if g.progress >= 0 { "your way" } else { "their way" }, g.progress));
                    g.progress
                } else {
                    0
                };
                if prog >= 100 {
                    return Ok(Some(self.settle(Outcome::PlayerWon)));
                } else if prog <= -100 {
                    return Ok(Some(self.settle(Outcome::NpcWon)));
                }
            }
            (_, other) => return Err(format!("'{other}' is not a move in this game.")),
        }
        Ok(None)
    }

    /// S2 `place_bet`: the NPC raises the pot by `value` (the player must match to stay).
    pub fn npc_place_bet(&mut self, value: i64) -> Option<i64> {
        let g = self.active.as_mut()?;
        if g.outcome.is_some() {
            return None;
        }
        let v = value.clamp(1, 50);
        g.pot += v * 2;
        g.wager += v;
        g.log.push(format!("{} raises by {v} silver (pot {}).", g.npc_name, g.pot));
        Some(v)
    }

    /// S2 `cheat_in_game`: forces the cheat hook on the next resolution.
    pub fn npc_force_cheat(&mut self) -> bool {
        match self.active.as_mut() {
            Some(g) if g.outcome.is_none() => {
                g.force_cheat = true;
                true
            }
            _ => false,
        }
    }

    fn settle(&mut self, o: Outcome) -> Settlement {
        let g = self.active.as_mut().expect("active game");
        g.outcome = Some(o);
        let delta = match o {
            Outcome::PlayerWon => g.wager,
            Outcome::NpcWon | Outcome::Forfeit => -g.wager,
            Outcome::Draw => 0,
        };
        let summary = match o {
            Outcome::PlayerWon if g.cheat_detected => format!("{{player}} caught {} cheating at {} and took the {} silver pot", g.npc_name, g.kind.label(), g.pot),
            Outcome::PlayerWon => format!("{{player}} beat {} at {} and won {} silver", g.npc_name, g.kind.label(), g.wager),
            Outcome::NpcWon => format!("{} beat {{player}} at {} and won {} silver", g.npc_name, g.kind.label(), g.wager),
            Outcome::Draw => format!("{{player}} and {} drew at {}", g.npc_name, g.kind.label()),
            Outcome::Forfeit => format!("{{player}} forfeited {} silver to {} at {}", g.wager, g.npc_name, g.kind.label()),
        };
        let summary = summary.replace(crate::content::PLAYER_TOKEN, &crate::content::player_name());
        g.log.push(summary.clone());
        let s = Settlement {
            outcome: o,
            player_delta: delta,
            npc_cheated: g.npc_cheated,
            cheat_detected: g.cheat_detected,
            summary,
        };
        self.history.push((g.npc_id.clone(), g.kind, o, delta));
        s
    }

    pub fn close(&mut self) {
        self.active = None;
    }

    /// One-line `active_context` for the opponent's `L3`.
    pub fn active_context(&self, npc_id: &str) -> Option<String> {
        let g = self.active.as_ref().filter(|g| g.npc_id == npc_id)?;
        let standing = match g.outcome {
            Some(Outcome::PlayerWon) => "you lost".to_string(),
            Some(Outcome::NpcWon) | Some(Outcome::Forfeit) => "you won".to_string(),
            Some(Outcome::Draw) => "a draw".to_string(),
            None => match g.kind {
                GameKind::Dice if g.round > 0 => format!("{{player}} rolled {}", g.player_score),
                GameKind::Cards => format!("{{player}} shows {} cards", g.player_cards.len()),
                GameKind::Drinking => format!("you're at {:.0} drunk, {{player}} at {:.0}", g.npc_drunk, g.player_drunk),
                GameKind::ArmWrestle => {
                    if g.progress < 0 { "you're winning".to_string() } else { "you're losing".to_string() }
                }
                _ => "just started".to_string(),
            },
        };
        let cheat = if g.cheat_detected {
            ", {player} caught you cheating"
        } else if g.npc_cheated {
            ", you cheated"
        } else {
            ""
        };
        Some(format!("{} with Kael, pot {} silver, {}{}", g.kind.label(), g.pot, standing, cheat).replace(crate::content::PLAYER_TOKEN, &crate::content::player_name()))
    }

    pub fn to_wire(&self) -> Value {
        match self.active.as_ref() {
            None => Value::Null,
            Some(g) => json!({
                "kind": g.kind,
                "npc_id": g.npc_id,
                "npc_name": g.npc_name,
                "wager": g.wager,
                "pot": g.pot,
                "round": g.round,
                "player_score": g.player_score,
                "npc_score": g.npc_score,
                "player_cards": g.player_cards,
                "npc_cards": if g.outcome.is_some() { json!(g.npc_cards) } else { json!(g.npc_cards.len()) },
                "progress": g.progress,
                "player_drunk": g.player_drunk.round(),
                "npc_drunk": g.npc_drunk.round(),
                "log": g.log.iter().rev().take(5).rev().collect::<Vec<_>>(),
                "outcome": g.outcome,
                "options": self.options().into_iter().map(|(id, label)| json!({"id": id, "label": label})).collect::<Vec<_>>(),
            }),
        }
    }
}

pub fn hand_total(cards: &[i64]) -> i64 {
    let mut total: i64 = cards.iter().sum();
    let mut aces = cards.iter().filter(|&&c| c == 11).count();
    while total > 21 && aces > 0 {
        total -= 10;
        aces -= 1;
    }
    total
}

fn fmt_cards(cards: &[i64]) -> String {
    cards.iter().map(|c| if *c == 11 { "A".to_string() } else { c.to_string() }).collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    fn opp(dishonest: bool) -> Opponent {
        Opponent {
            dishonest,
            tolerance: 0.5,
            strength: 0.5,
        }
    }

    #[test]
    fn every_game_resolves_with_settlement() {
        for kind in [GameKind::Dice, GameKind::Cards, GameKind::Drinking, GameKind::ArmWrestle] {
            let mut t = TavernSystem::new(5);
            t.start(kind, "oak_c_tobin", "Tobin", 10, opp(false), 0.0);
            let mut settled = None;
            for _ in 0..80 {
                let mv = match kind {
                    GameKind::Dice => {
                        if t.active.as_ref().unwrap().round == 0 { "roll" } else { "accept" }
                    }
                    GameKind::Cards => "stand",
                    GameKind::Drinking => "drink",
                    GameKind::ArmWrestle => "push",
                };
                if let Some(s) = t.apply(mv).unwrap() {
                    settled = Some(s);
                    break;
                }
            }
            let s = settled.unwrap_or_else(|| panic!("{kind:?} never settled"));
            assert!(s.player_delta.abs() <= 10);
            assert!(t.active_context("oak_c_tobin").unwrap().contains("pot 20 silver"));
            assert!(t.active_context("oak_m_tilda").is_none());
        }
    }

    #[test]
    fn forced_cheat_is_catchable() {
        let mut t = TavernSystem::new(8);
        t.start(GameKind::Dice, "gt_p_nell", "Nell", 5, opp(true), 0.0);
        assert!(t.npc_force_cheat());
        assert_eq!(t.npc_place_bet(5), Some(5));
        t.apply("roll").unwrap();
        let s = t.apply("accept").unwrap().unwrap();
        assert!(s.npc_cheated);
        let mut t2 = TavernSystem::new(8);
        t2.start(GameKind::Dice, "gt_p_nell", "Nell", 5, opp(true), 0.0);
        t2.npc_force_cheat();
        t2.apply("roll").unwrap();
        // simulate a pre-resolution accusation after a cheat in a running game
        if let Some(g) = t2.active.as_mut() {
            g.npc_cheated = true;
        }
        let s2 = t2.apply("accuse").unwrap().unwrap();
        assert_eq!(s2.outcome, Outcome::PlayerWon);
        assert!(s2.cheat_detected);
        assert_eq!(hand_total(&[11, 11, 9]), 21);
    }
}

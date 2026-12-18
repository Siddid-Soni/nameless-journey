//! NPC secrets: each `CharacterCard.personal_stake` is paired with discoverable clues — night-only
//! `RoutineStop` sightings (only during `TimeBlock::NightSleep`, only on the player's own line of
//! sight), hidden stashes found by searching, and documents. Discovered clues flip
//! `secret_known_by_player` and unlock confrontation context in that NPC's `L3`.

use crate::content::Content;
use crate::rpg::clock::TimeBlock;
use crate::sim::types::dist2d;
use crate::sim::world::World;
use serde::Serialize;
use std::collections::{HashMap, HashSet};

pub const SIGHTING_RADIUS_M: f64 = 1.6;
pub const SEARCH_RADIUS_M: f64 = 1.7;
pub const PLAYER_FOV_DEG: f64 = 150.0;
pub const PLAYER_VIEW_M: f64 = 9.0;

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ClueKind {
    NightSighting { pos: [f64; 2] },
    Stash { pos: [f64; 2], item: Option<String> },
}

#[derive(Debug, Clone, Serialize)]
pub struct SecretClue {
    pub id: String,
    pub kind: ClueKind,
    pub text: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct NpcSecret {
    pub npc_id: String,
    pub zone: String,
    pub summary: String,
    pub night_stop: Option<([f64; 2], String)>,
    pub clues: Vec<SecretClue>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct SecretsSystem {
    pub secrets: Vec<NpcSecret>,
    pub discovered: HashSet<String>,
    /// npc_id -> fraction of clues found (0 = unknown, 1 = fully known).
    pub known_by_player: HashMap<String, f32>,
    pub confronted: HashSet<String>,
    pub player_name: String,
}

#[derive(Debug, Clone)]
pub struct Discovery {
    pub npc_id: String,
    pub clue_id: String,
    pub text: String,
    pub item: Option<String>,
}

impl SecretsSystem {
    /// Build every NPC secret from `npcs.json` (`personal_stake`, `secret_clues`, `secret_night_stop`).
    pub fn from_content(content: &Content) -> Self {
        let secrets = content
            .npcs
            .iter()
            .filter(|n| !n.secret_clues.is_empty())
            .map(|n| NpcSecret {
                npc_id: n.id.clone(),
                zone: n.zone.clone(),
                summary: n.personal_stake.clone(),
                night_stop: n.secret_night_stop.as_ref().map(|s| (s.pos, s.label.clone())),
                clues: n
                    .secret_clues
                    .iter()
                    .map(|c| SecretClue {
                        id: c.id.clone(),
                        kind: if c.kind == "night_sighting" { ClueKind::NightSighting { pos: c.pos } } else { ClueKind::Stash { pos: c.pos, item: c.item.clone() } },
                        text: c.text.clone(),
                    })
                    .collect(),
            })
            .collect();
        Self { secrets, player_name: content.world.player.name.clone(), ..Default::default() }
    }

    pub fn night_stop_for(&self, npc_id: &str) -> Option<([f64; 2], &str)> {
        self.secrets
            .iter()
            .find(|s| s.npc_id == npc_id)
            .and_then(|s| s.night_stop.as_ref())
            .map(|(p, l)| (*p, l.as_str()))
    }

    fn mark(&mut self, npc_id: &str, clue_id: &str) {
        self.discovered.insert(clue_id.to_string());
        if let Some(sec) = self.secrets.iter().find(|s| s.npc_id == npc_id) {
            let found = sec.clues.iter().filter(|c| self.discovered.contains(&c.id)).count();
            self.known_by_player
                .insert(npc_id.to_string(), found as f32 / sec.clues.len().max(1) as f32);
        }
    }

    /// Night sightings: only in `NightSleep`, NPC at its secret spot, and Kael can see it.
    pub fn check_sightings(&mut self, zone: &str, world: &World, block: TimeBlock, player_active: bool) -> Vec<Discovery> {
        if block != TimeBlock::NightSleep || !player_active {
            return Vec::new();
        }
        let mut found = Vec::new();
        for sec in self.secrets.iter().filter(|s| s.zone == zone) {
            let Some(body) = world.bodies.get(&sec.npc_id) else { continue };
            if !body.active {
                continue;
            }
            for clue in &sec.clues {
                if self.discovered.contains(&clue.id) {
                    continue;
                }
                if let ClueKind::NightSighting { pos } = clue.kind
                    && dist2d(body.pos(), pos) <= SIGHTING_RADIUS_M
                        && world.can_see("player", &sec.npc_id, PLAYER_FOV_DEG, PLAYER_VIEW_M)
                    {
                        found.push(Discovery {
                            npc_id: sec.npc_id.clone(),
                            clue_id: clue.id.clone(),
                            text: clue.text.clone(),
                            item: None,
                        });
                    }
            }
        }
        for d in &found {
            self.mark(&d.npc_id.clone(), &d.clue_id.clone());
        }
        found
    }

    /// Search for stashes near the player.
    pub fn search(&mut self, zone: &str, player_pos: [f64; 2]) -> Option<Discovery> {
        let mut hit = None;
        for sec in self.secrets.iter().filter(|s| s.zone == zone) {
            for clue in &sec.clues {
                if self.discovered.contains(&clue.id) {
                    continue;
                }
                if let ClueKind::Stash { pos, ref item } = clue.kind
                    && dist2d(pos, player_pos) <= SEARCH_RADIUS_M {
                        hit = Some(Discovery {
                            npc_id: sec.npc_id.clone(),
                            clue_id: clue.id.clone(),
                            text: clue.text.clone(),
                            item: item.clone(),
                        });
                        break;
                    }
            }
            if hit.is_some() {
                break;
            }
        }
        if let Some(ref d) = hit {
            self.mark(&d.npc_id.clone(), &d.clue_id.clone());
        }
        hit
    }

    pub fn secret_known_by_player(&self, npc_id: &str) -> bool {
        self.known_by_player.get(npc_id).copied().unwrap_or(0.0) > 0.0
    }

    /// Confrontation context for the NPC's `L3` once Kael has evidence.
    pub fn l3_context(&self, npc_id: &str) -> Option<String> {
        if !self.secret_known_by_player(npc_id) {
            return None;
        }
        let sec = self.secrets.iter().find(|s| s.npc_id == npc_id)?;
        let clue = sec.clues.iter().find(|c| self.discovered.contains(&c.id))?;
        let verb = if self.confronted.contains(npc_id) { "is confronting you about" } else { "knows about" };
        Some(format!("{} {verb} your secret ({}); evidence: {}", self.player_name, lower_first(&sec.summary), clue.text))
    }
}

fn lower_first(s: &str) -> String {
    let t = s.trim_end_matches('.');
    let mut c = t.chars();
    match c.next() {
        Some(f) => f.to_lowercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::types::Archetype;

    #[test]
    fn stash_search_and_night_sighting_are_zone_scoped() {
        let c = Content::load_repo_default().expect("content");
        let mut s = SecretsSystem::from_content(&c);
        let silas = c.npc("oak_m_silas").unwrap();
        let stash = silas.secret_clues.iter().find(|x| x.kind == "stash").unwrap();
        assert!(s.search("guild_town", stash.pos).is_none(), "stash belongs to another zone");
        let d = s.search("oakwood_village", stash.pos).expect("fence stash");
        assert_eq!(d.npc_id, "oak_m_silas");
        assert_eq!(d.item.as_deref(), stash.item.as_deref());
        assert!(s.secret_known_by_player("oak_m_silas"));
        assert!(s.l3_context("oak_m_silas").unwrap().contains("evidence"));

        let night = silas.secret_clues.iter().find(|x| x.kind == "night_sighting").unwrap();
        let mut w = World::new(1, "oakwood_village", 28.0, 22.0);
        w.add_body("player", Archetype::Player, [night.pos[0], night.pos[1] - 3.0], std::f64::consts::FRAC_PI_2, true, 4.0);
        w.add_body("oak_m_silas", Archetype::Merchant, night.pos, 0.0, false, 2.0);
        assert!(s.check_sightings("oakwood_village", &w, TimeBlock::Work, true).is_empty(), "day: no sighting");
        let found = s.check_sightings("oakwood_village", &w, TimeBlock::NightSleep, true);
        assert_eq!(found.len(), 1);
        assert_eq!(found[0].clue_id, night.id);
    }
}

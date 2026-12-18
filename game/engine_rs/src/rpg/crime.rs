//! Stealing & crime: vision-raycast witnesses, victim trust loss, witness->guard reporting,
//! guard law verbs (arrest / fine / confiscate), gate checks and black-market fences.
//!
//! Strict epistemic isolation: only NPCs that *see* the act (line of sight inside their FOV)
//! learn of it directly. Everyone else can only learn through acoustic `report_crime`, a
//! guard's own LOS recognition of a public bounty poster, or co-located gossip.

use crate::rpg::memory::CommitmentTag;
use crate::sim::mind::NpcAgent;
use crate::sim::types::{Archetype, dist2d};
use crate::sim::world::World;
use std::collections::HashMap;

pub const STEAL_STALL_RANGE_M: f64 = 1.7;
pub const PICKPOCKET_NPC_RANGE_M: f64 = 1.3;
pub const VICTIM_TRUST_DROP: f32 = -0.45;
pub const WITNESS_TRUST_DROP: f32 = -0.15;
pub const ARREST_RANGE_M: f64 = 3.2;
pub const MIN_FINE: i64 = 2;
pub const MAX_FINE: i64 = 60;

/// Which NPCs can see `actor` right now (FOV + range + occlusion). Offline/downed NPCs excluded.
pub fn vision_witnesses(world: &World, agents: &HashMap<String, NpcAgent>, order: &[&str], actor: &str, excluded: &dyn Fn(&str) -> bool) -> Vec<String> {
    order
        .iter()
        .filter(|&&nid| nid != actor && !excluded(nid))
        .filter(|&&nid| {
            agents
                .get(nid)
                .is_some_and(|ag| world.can_see(nid, actor, ag.fov_deg, ag.view_dist))
        })
        .map(|s| s.to_string())
        .collect()
}

#[derive(Debug, Clone)]
pub struct TheftOutcome {
    pub item_id: String,
    pub victim: String,
    pub witnesses: Vec<String>,
    pub victim_saw: bool,
    pub silver: i64,
}

/// Apply the epistemic consequences of a theft to the *witnesses only*.
pub fn apply_theft_witnessing(
    agents: &mut HashMap<String, NpcAgent>,
    world: &World,
    outcome: &TheftOutcome,
    victim_name: &str,
    what: &str,
) {
    let t = world.tick;
    let pn = crate::content::player_name();
    let pos = world.bodies.get("player").map(|b| b.pos()).unwrap_or([0.0, 0.0]);
    for w in &outcome.witnesses {
        let Some(ag) = agents.get_mut(w) else { continue };
        ag.record_crime("player", "theft", t, pos);
        if w == &outcome.victim {
            ag.adjust_rel("player", VICTIM_TRUST_DROP, 0.1, 0.45);
            ag.episodic
                .record(t, CommitmentTag::TheftWitnessed, "player", format!("{pn} stole {what} from me"), 0.9);
            ag.add_memory(format!("{pn} stole {what} from me"));
        } else {
            ag.adjust_rel("player", WITNESS_TRUST_DROP, 0.05, 0.1);
            ag.episodic.record(
                t,
                CommitmentTag::TheftWitnessed,
                "player",
                format!("I saw {pn} steal {what} from {victim_name}"),
                0.75,
            );
        }
    }
}

/// Nearest stall (id, owner, goods) within reach of the player.
pub fn stall_in_reach(world: &World, player_pos: [f64; 2]) -> Option<(String, String, i32)> {
    world
        .obstacle_order
        .iter()
        .filter_map(|id| world.obstacles.get(id))
        .filter(|o| o.kind == "stall" && !o.shuttered && o.goods > 0)
        .filter_map(|o| {
            let cx = player_pos[0].clamp(o.min_x, o.max_x);
            let cy = player_pos[1].clamp(o.min_y, o.max_y);
            let d = dist2d([cx, cy], player_pos);
            (d <= STEAL_STALL_RANGE_M).then(|| (d, o.obstacle_id.clone(), o.owner_id.clone().unwrap_or_default(), o.goods))
        })
        .min_by(|a, b| a.0.total_cmp(&b.0))
        .map(|(_, id, owner, goods)| (id, owner, goods))
}

/// Guard knows Kael committed a crime: they personally witnessed one, were told by a witness
/// (acoustic report -> `guards_know`), or recognised the poster face on LOS.
pub fn guard_has_cause(agent: &NpcAgent, law_knows: bool, tick: i64) -> bool {
    agent.archetype == Archetype::Guard && (law_knows || !agent.beliefs.recent_crimes(tick, 30 * 600).is_empty())
}

/// Fine amount a guard would levy: bounty if any, else scaled by the crime the guard knows.
pub fn fine_for(bounty: i64, stolen_value: i64) -> i64 {
    bounty.max(stolen_value * 2).clamp(MIN_FINE, MAX_FINE).max(MIN_FINE)
}

/// Gate check: Kael is refused at the west gate when wanted or with a bad regional reputation.
pub fn gate_should_deny(wanted_level: i32, regional_reputation: i32) -> bool {
    wanted_level >= 2 || regional_reputation <= -5
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fines_and_gate_rules() {
        assert_eq!(fine_for(0, 0), MIN_FINE);
        assert_eq!(fine_for(0, 5), 10);
        assert_eq!(fine_for(400, 5), MAX_FINE);
        assert!(gate_should_deny(2, 0));
        assert!(gate_should_deny(0, -6));
        assert!(!gate_should_deny(1, 0));
    }
}

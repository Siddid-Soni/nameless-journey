//! Item provenance ledger: every RPG-relevant item instance carries `owner_id` + `stolen`
//! (and `stolen_from_player` for NPC thefts) so crimes, fences, confiscation and returns are exact.

use serde::Serialize;

#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", content = "id", rename_all = "snake_case")]
pub enum Holder {
    Player,
    Npc(String),
    Stall(String),
    Stash(String),
    Confiscated,
    Sold,
}

#[derive(Debug, Clone, Serialize)]
pub struct ItemRecord {
    pub uid: u64,
    pub item_id: String,
    /// Rightful owner (`None` = the player / unowned).
    pub owner_id: Option<String>,
    pub stolen: bool,
    pub stolen_from_player: bool,
    pub holder: Holder,
    /// Silver value (fence pays a fraction).
    pub value: i64,
    pub tick: i64,
}

#[derive(Debug, Clone, Default)]
pub struct ItemLedger {
    pub records: Vec<ItemRecord>,
    next_uid: u64,
}

pub const FENCE_RATE: f64 = 0.6;

impl ItemLedger {
    pub fn reset(&mut self) {
        self.records.clear();
        self.next_uid = 0;
    }

    pub fn mint(&mut self, item_id: &str, owner_id: Option<&str>, holder: Holder, value: i64, tick: i64) -> u64 {
        self.next_uid += 1;
        self.records.push(ItemRecord {
            uid: self.next_uid,
            item_id: item_id.to_string(),
            owner_id: owner_id.map(str::to_string),
            stolen: false,
            stolen_from_player: false,
            holder,
            value,
            tick,
        });
        self.next_uid
    }

    /// Player steals `item_id` from `owner` (stall / person). Returns the new record uid.
    pub fn record_player_theft(&mut self, item_id: &str, owner: &str, value: i64, tick: i64) -> u64 {
        let uid = self.mint(item_id, Some(owner), Holder::Player, value, tick);
        if let Some(r) = self.get_mut(uid) {
            r.stolen = true;
        }
        uid
    }

    /// An NPC thief takes `item_id` from the player.
    pub fn record_npc_theft(&mut self, item_id: &str, thief: &str, value: i64, tick: i64) -> u64 {
        let uid = self.mint(item_id, None, Holder::Npc(thief.to_string()), value, tick);
        if let Some(r) = self.get_mut(uid) {
            r.stolen = true;
            r.stolen_from_player = true;
        }
        uid
    }

    pub fn get_mut(&mut self, uid: u64) -> Option<&mut ItemRecord> {
        self.records.iter_mut().find(|r| r.uid == uid)
    }

    pub fn player_stolen(&self) -> impl Iterator<Item = &ItemRecord> {
        self.records.iter().filter(|r| r.stolen && !r.stolen_from_player && r.holder == Holder::Player)
    }

    pub fn player_stolen_count(&self) -> usize {
        self.player_stolen().count()
    }

    pub fn player_stolen_value(&self) -> i64 {
        self.player_stolen().map(|r| r.value).sum()
    }

    /// Is a given item id in the player's bag stolen (at least one instance)?
    pub fn player_item_is_stolen(&self, item_id: &str) -> bool {
        self.player_stolen().any(|r| r.item_id == item_id)
    }

    /// Guard confiscation: every stolen item the player holds goes back to its owner.
    /// Returns `(item_id, owner)` pairs so the engine can update inventory + owners.
    pub fn confiscate_all_from_player(&mut self) -> Vec<(String, Option<String>)> {
        let mut out = Vec::new();
        for r in self.records.iter_mut() {
            if r.stolen && !r.stolen_from_player && r.holder == Holder::Player {
                r.holder = Holder::Confiscated;
                out.push((r.item_id.clone(), r.owner_id.clone()));
            }
        }
        out
    }

    /// Fence purchase of one stolen instance of `item_id`; returns the silver paid.
    pub fn sell_to_fence(&mut self, item_id: &str, fence: &str) -> Option<i64> {
        let r = self
            .records
            .iter_mut()
            .find(|r| r.stolen && !r.stolen_from_player && r.holder == Holder::Player && r.item_id == item_id)?;
        let _ = fence;
        r.holder = Holder::Sold;
        Some(((r.value as f64) * FENCE_RATE).round().max(1.0) as i64)
    }

    /// Items a thief NPC took from the player and still holds.
    pub fn held_from_player_by(&self, thief: &str) -> Vec<&ItemRecord> {
        self.records
            .iter()
            .filter(|r| r.stolen_from_player && r.holder == Holder::Npc(thief.to_string()))
            .collect()
    }

    /// Return everything `thief` took from the player. Returns the item ids handed back.
    pub fn return_to_player(&mut self, thief: &str) -> Vec<String> {
        let mut out = Vec::new();
        for r in self.records.iter_mut() {
            if r.stolen_from_player && r.holder == Holder::Npc(thief.to_string()) {
                r.holder = Holder::Player;
                r.stolen = false;
                r.stolen_from_player = false;
                out.push(r.item_id.clone());
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn provenance_flows() {
        let mut l = ItemLedger::default();
        l.record_player_theft("trail_bread", "oak_m_cassius", 3, 10);
        l.record_player_theft("silver_locket", "oak_m_silas", 20, 11);
        assert_eq!(l.player_stolen_count(), 2);
        assert!(l.player_item_is_stolen("silver_locket"));
        assert_eq!(l.sell_to_fence("silver_locket", "oak_m_silas"), Some(12));
        assert_eq!(l.player_stolen_count(), 1);
        let back = l.confiscate_all_from_player();
        assert_eq!(back, vec![("trail_bread".to_string(), Some("oak_m_cassius".to_string()))]);
        assert_eq!(l.player_stolen_count(), 0);
        l.record_npc_theft("silver:5", "gt_p_nell", 5, 20);
        assert_eq!(l.held_from_player_by("gt_p_nell").len(), 1);
        assert_eq!(l.return_to_player("gt_p_nell"), vec!["silver:5".to_string()]);
        assert!(l.held_from_player_by("gt_p_nell").is_empty());
    }
}

//! The Adventurer's Guild: registration at the desk, a rotating contract board drawn from
//! `contracts.json` (gathering, hunting, escort / caravan delivery, ruin expeditions), accepted-
//! contract tracking, kill / item / delivery progress, turn-in rewards and guild familiarity.
//! Completely optional; nothing here ever gates the rest of the game.

use crate::content::{Content, ContractDef, ItemQty};
use crate::rpg::clock::day_index;
use crate::rpg::rng::DetRng;
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum ContractStatus {
    Active,
    /// Objective met; turn in at the guild desk (or delivered on the spot).
    Ready,
    Failed,
}

#[derive(Debug, Clone, Serialize)]
pub struct ActiveContract {
    pub id: String,
    pub kind: String,
    pub title: String,
    pub accepted_minute: f64,
    /// Absolute minute after which only the late reward is paid (deliveries).
    pub deadline: Option<f64>,
    pub progress: i32,
    pub required: i32,
    pub status: ContractStatus,
}

/// What a completed contract pays out.
#[derive(Debug, Clone, Default, Serialize)]
pub struct Payout {
    pub contract_id: String,
    pub title: String,
    pub silver: i64,
    pub items: Vec<ItemQty>,
    pub familiarity: i32,
    pub late: bool,
    /// Items the guild collects back (gathered goods / delivered cargo).
    pub take_items: Vec<(String, i32)>,
}

#[derive(Debug, Clone, Default, Serialize)]
pub struct GuildState {
    pub registered: bool,
    pub registered_minute: Option<f64>,
    pub familiarity: i32,
    pub board: Vec<String>,
    pub board_day: i64,
    pub active: Vec<ActiveContract>,
    pub completed: Vec<String>,
    pub abandoned: Vec<String>,
    pub max_active: usize,
    pub tracker_visible: bool,
    seed: u64,
}

impl GuildState {
    pub fn new(content: &Content, seed: u64) -> Self {
        let mut g = Self { max_active: content.world.guild.as_ref().map(|x| x.max_active_contracts).unwrap_or(2), tracker_visible: true, seed, board_day: -1, ..Default::default() };
        g.refresh_board(content, 0.0);
        g
    }

    pub fn register(&mut self, minutes: f64) -> Result<(), String> {
        if self.registered {
            return Err("You're already registered with the guild.".into());
        }
        self.registered = true;
        self.registered_minute = Some(minutes);
        self.familiarity += 1;
        Ok(())
    }

    /// Rotate the board once per board period. Each of the 4 contract types appears when the
    /// board is large enough; the rest is filled deterministically from the seed and day.
    pub fn refresh_board(&mut self, content: &Content, minutes: f64) -> bool {
        let period = (content.contracts.rotate_every_minutes / 1440.0).max(1.0 / 1440.0);
        let day = (day_index(minutes) as f64 / period).floor() as i64;
        if day == self.board_day {
            return false;
        }
        self.board_day = day;
        let mut rng = DetRng::new(self.seed, 0xB0A2D ^ day as u64);
        let open: Vec<&ContractDef> = content.contracts.contracts.iter().filter(|c| !self.active.iter().any(|a| a.id == c.id)).collect();
        let size = content.contracts.board_size.max(1);
        let mut board: Vec<String> = Vec::new();
        let mut kinds: Vec<&str> = Vec::new();
        for c in &open {
            if !kinds.contains(&c.kind.as_str()) {
                kinds.push(c.kind.as_str());
            }
        }
        for k in kinds {
            if board.len() >= size {
                break;
            }
            let of_kind: Vec<&&ContractDef> = open.iter().filter(|c| c.kind == k).collect();
            if let Some(c) = rng.pick(&of_kind) {
                board.push(c.id.clone());
            }
        }
        let mut rest: Vec<&&ContractDef> = open.iter().filter(|c| !board.contains(&c.id)).collect();
        while board.len() < size && !rest.is_empty() {
            let i = (rng.next_u64() % rest.len() as u64) as usize;
            board.push(rest.remove(i).id.clone());
        }
        self.board = board;
        true
    }

    pub fn active_contract(&self, id: &str) -> Option<&ActiveContract> {
        self.active.iter().find(|a| a.id == id)
    }

    /// Accept a posted contract. Returns items handed over for the job (e.g. escort cargo).
    pub fn accept(&mut self, content: &Content, id: &str, minutes: f64) -> Result<Vec<ItemQty>, String> {
        if !self.registered {
            return Err("Register at the guild desk before taking contracts.".into());
        }
        if !self.board.iter().any(|b| b == id) {
            return Err("That contract isn't on the board.".into());
        }
        if self.active.len() >= self.max_active {
            return Err(format!("You can carry at most {} contracts at once.", self.max_active));
        }
        let c = content.contract(id).ok_or("Unknown contract.")?;
        let deadline = c.objective.before_minute.map(|bm| {
            let day0 = day_index(minutes) as f64 * 1440.0;
            let d = day0 + bm;
            if d <= minutes { d + 1440.0 } else { d }
        });
        self.active.push(ActiveContract {
            id: c.id.clone(),
            kind: c.kind.clone(),
            title: c.title.clone(),
            accepted_minute: minutes,
            deadline,
            progress: 0,
            required: c.objective.qty.max(1),
            status: ContractStatus::Active,
        });
        self.board.retain(|b| b != id);
        Ok(c.grant_items.clone())
    }

    pub fn abandon(&mut self, id: &str) -> Option<ActiveContract> {
        let i = self.active.iter().position(|a| a.id == id)?;
        let a = self.active.remove(i);
        self.abandoned.push(a.id.clone());
        self.familiarity = (self.familiarity - 1).max(0);
        Some(a)
    }

    /// A monster died in the wilds: advance matching hunting / ruin contracts.
    pub fn on_monster_killed(&mut self, content: &Content, monster: &str) -> Vec<String> {
        let mut ready = Vec::new();
        for a in self.active.iter_mut().filter(|a| a.status == ContractStatus::Active) {
            let Some(c) = content.contract(&a.id) else { continue };
            if c.objective.kind == "kill_monster" && c.objective.monster.as_deref() == Some(monster) {
                a.progress = (a.progress + 1).min(a.required);
                if a.progress >= a.required {
                    a.status = ContractStatus::Ready;
                    ready.push(a.title.clone());
                }
            }
        }
        ready
    }

    /// Re-count `collect_item` progress from the player's inventory.
    pub fn sync_inventory(&mut self, content: &Content, count: &dyn Fn(&str) -> i32) -> Vec<String> {
        let mut ready = Vec::new();
        for a in self.active.iter_mut().filter(|a| a.status != ContractStatus::Failed) {
            let Some(c) = content.contract(&a.id) else { continue };
            if c.objective.kind == "collect_item" {
                let have = c.objective.item.as_deref().map(count).unwrap_or(0).min(a.required);
                let was = a.status;
                a.progress = have;
                a.status = if have >= a.required { ContractStatus::Ready } else { ContractStatus::Active };
                if a.status == ContractStatus::Ready && was != ContractStatus::Ready {
                    ready.push(a.title.clone());
                }
            }
        }
        ready
    }

    /// Delivery: the player hands the cargo to `npc` in `zone`. Pays immediately.
    pub fn try_deliver(&mut self, content: &Content, zone: &str, npc: &str, minutes: f64, count: &dyn Fn(&str) -> i32) -> Option<Payout> {
        let i = self.active.iter().position(|a| {
            content.contract(&a.id).is_some_and(|c| {
                c.objective.kind == "deliver" && c.objective.to_npc.as_deref() == Some(npc) && c.objective.to_zone.as_deref() == Some(zone) && c.objective.item.as_deref().is_some_and(|it| count(it) >= c.objective.qty)
            })
        })?;
        let a = self.active.remove(i);
        let c = content.contract(&a.id)?;
        let late = a.deadline.is_some_and(|d| minutes > d);
        Some(self.payout(c, late, true))
    }

    /// Turn in a ready contract at the desk.
    pub fn turn_in(&mut self, content: &Content, id: &str, minutes: f64) -> Result<Payout, String> {
        let i = self.active.iter().position(|a| a.id == id).ok_or("You don't hold that contract.")?;
        if self.active[i].status != ContractStatus::Ready {
            return Err("That contract isn't finished yet.".into());
        }
        let c = content.contract(id).ok_or("Unknown contract.")?;
        if c.objective.kind == "deliver" {
            return Err("Deliveries are paid on arrival.".into());
        }
        let a = self.active.remove(i);
        let late = a.deadline.is_some_and(|d| minutes > d);
        Ok(self.payout(c, late, c.objective.kind == "collect_item"))
    }

    fn payout(&mut self, c: &ContractDef, late: bool, take: bool) -> Payout {
        let frac = if late { c.late_reward_fraction.unwrap_or(1.0) } else { 1.0 };
        let silver = ((c.reward.silver as f64) * frac).round() as i64;
        self.familiarity += c.reward.familiarity;
        self.completed.push(c.id.clone());
        let take_items = if take { c.objective.item.clone().map(|it| vec![(it, c.objective.qty)]).unwrap_or_default() } else { Vec::new() };
        Payout { contract_id: c.id.clone(), title: c.title.clone(), silver, items: c.reward.items.clone(), familiarity: c.reward.familiarity, late, take_items }
    }

    /// Compact `L3` tag for NPCs inside the guild hall (never in L0/L1).
    pub fn l3_tag(&self) -> Option<String> {
        self.registered.then(|| format!("guild_registered (familiarity {}, {} contracts done)", self.familiarity, self.completed.len()))
    }

    pub fn rank_label(&self) -> &'static str {
        match self.familiarity {
            i32::MIN..=0 => "unregistered",
            1..=3 => "new member",
            4..=9 => "known member",
            _ => "trusted member",
        }
    }

    pub fn to_wire(&self, content: &Content, minutes: f64) -> Value {
        let contract_wire = |c: &ContractDef| {
            json!({
                "id": c.id, "type": c.kind, "title": c.title, "desc": c.desc, "danger": c.danger,
                "reward": c.reward.silver, "giver": c.giver.as_ref().and_then(|g| content.npc(g)).map(|n| n.name.clone()),
                "objective": c.objective.kind, "qty": c.objective.qty,
            })
        };
        json!({
            "registered": self.registered,
            "familiarity": self.familiarity,
            "rank": self.rank_label(),
            "board": self.board.iter().filter_map(|id| content.contract(id)).map(contract_wire).collect::<Vec<_>>(),
            "active": self.active.iter().map(|a| {
                let left = a.deadline.map(|d| ((d - minutes) / 60.0 * 10.0).round() / 10.0);
                json!({"id": a.id, "type": a.kind, "title": a.title, "progress": a.progress, "required": a.required, "status": a.status, "hours_left": left})
            }).collect::<Vec<_>>(),
            "completed": self.completed.len(),
            "tracker_visible": self.tracker_visible,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn board_covers_all_four_contract_types_and_loop_pays() {
        let c = Content::load_repo_default().unwrap();
        let mut g = GuildState::new(&c, 7);
        let kinds: Vec<String> = g.board.iter().map(|id| c.contract(id).unwrap().kind.clone()).collect();
        for k in crate::content::CONTRACT_KINDS {
            assert!(kinds.iter().any(|x| x == k), "board missing {k}: {kinds:?}");
        }
        let id = g.board[0].clone();
        assert!(g.accept(&c, &id, 600.0).is_err(), "must register first");
        g.register(600.0).unwrap();
        let hunt = g.board.iter().find(|id| c.contract(id).unwrap().kind == "hunting").unwrap().clone();
        g.accept(&c, &hunt, 600.0).unwrap();
        let monster = c.contract(&hunt).unwrap().objective.monster.clone().unwrap();
        let need = c.contract(&hunt).unwrap().objective.qty;
        for _ in 0..need {
            g.on_monster_killed(&c, &monster);
        }
        let p = g.turn_in(&c, &hunt, 700.0).unwrap();
        assert!(p.silver > 0 && g.familiarity > 1);
    }
}

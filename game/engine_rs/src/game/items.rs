//! SALTMERE: CURFEW BELL item catalog, player inventory, ground loot & world interactables.

use serde_json::{Value, json};
use std::collections::HashMap;

pub const STARTING_WEAPON: &str = "dock_knife";
pub const QUICKBAR_SLOTS: usize = 4;
pub const COIN_AUTO_PICKUP_M: f64 = 0.95;
pub const PICKUP_INTERACT_M: f64 = 1.6;
pub const INTERACT_WORLD_M: f64 = 1.8;
pub const GATE_KEY_INTERACT_M: f64 = 2.2;

pub const KEY_ITEM_IDS: &[&str] = &[
    "cooked_ledger",
    "smuggler_manifest",
    "bonded_grain_sack",
    "shed_key",
];

#[derive(Debug, Clone)]
pub struct ItemDef {
    pub item_id: &'static str,
    pub name: &'static str,
    pub kind: &'static str, // "weapon" | "consumable" | "quest"
    pub icon: &'static str,
    pub desc: &'static str,
    pub damage: f64,
    pub reach: f64,
    pub stagger: f64,
    pub stamina_cost: f64,
    pub parry_bonus_s: f64,
    pub heal_hp: f64,
    pub heal_stamina: f64,
    pub buff_id: &'static str,
    pub buff_duration_s: f64,
    pub tactical: &'static str,
    pub base_price: i64,
}

impl ItemDef {
    pub fn is_weapon(&self) -> bool {
        self.kind == "weapon"
    }
    pub fn is_consumable(&self) -> bool {
        self.kind == "consumable"
    }
    pub fn is_quest(&self) -> bool {
        self.kind == "quest"
    }

    pub fn to_wire(&self, qty: i32, equipped: bool) -> Value {
        let mut obj = json!({
            "id": self.item_id,
            "name": self.name,
            "kind": self.kind,
            "icon": self.icon,
            "desc": self.desc,
            "qty": qty,
        });
        let m = obj.as_object_mut().unwrap();
        if self.is_weapon() {
            m.insert("damage".into(), json!(self.damage));
            m.insert("reach".into(), json!(self.reach));
            m.insert("stagger".into(), json!(self.stagger));
            m.insert("stamina_cost".into(), json!(self.stamina_cost));
            m.insert("parry_bonus_s".into(), json!(self.parry_bonus_s));
            m.insert("equipped".into(), json!(equipped));
        } else if self.is_consumable() {
            m.insert("heal_hp".into(), json!(self.heal_hp));
            m.insert("heal_stamina".into(), json!(self.heal_stamina));
            if !self.buff_id.is_empty() {
                m.insert("buff_id".into(), json!(self.buff_id));
                m.insert("buff_duration_s".into(), json!(self.buff_duration_s));
            }
            if !self.tactical.is_empty() {
                m.insert("tactical".into(), json!(self.tactical));
            }
        }
        obj
    }
}

pub const ITEM_CATALOG: &[ItemDef] = &[
    // Weapons
    ItemDef {
        item_id: "dock_knife",
        name: "Harbor Dock-Knife",
        kind: "weapon",
        icon: "dock_knife",
        desc: "Curved salt-pitted steel blade. Fast three-hit harbor slash.",
        damage: 14.0,
        reach: 1.55,
        stagger: 0.35,
        stamina_cost: 12.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 6,
    },
    ItemDef {
        item_id: "belaying_pin",
        name: "Iron Belaying Pin",
        kind: "weapon",
        icon: "belaying_pin",
        desc: "Heavy iron-banded hardwood club. Breaks guards and staggers Watchmen.",
        damage: 21.0,
        reach: 1.65,
        stagger: 0.75,
        stamina_cost: 18.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 9,
    },
    ItemDef {
        item_id: "watch_truncheon",
        name: "Watch Brass Truncheon",
        kind: "weapon",
        icon: "watch_truncheon",
        desc: "Official Harbor Watch baton. Extended parry window and crisp counter strikes.",
        damage: 18.0,
        reach: 1.60,
        stagger: 0.55,
        stamina_cost: 14.0,
        parry_bonus_s: 0.08,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 12,
    },
    // Consumables
    ItemDef {
        item_id: "barley_loaf",
        name: "Barley Loaf",
        kind: "consumable",
        icon: "barley_loaf",
        desc: "Dense ration-day bread. Restores 35 HP and 20 Stamina.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 35.0,
        heal_stamina: 20.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 4,
    },
    ItemDef {
        item_id: "smoked_herring",
        name: "Smoked Herring",
        kind: "consumable",
        icon: "smoked_herring",
        desc: "Oak-smoked dawn catch. Restores 25 HP.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 25.0,
        heal_stamina: 10.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 3,
    },
    ItemDef {
        item_id: "pickled_eels",
        name: "Pickled Eels",
        kind: "consumable",
        icon: "pickled_eels",
        desc: "Brined quay eels. Restores 20 HP and boosts stamina regen for 20s.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 20.0,
        heal_stamina: 35.0,
        buff_id: "swift_tide",
        buff_duration_s: 20.0,
        tactical: "",
        base_price: 5,
    },
    ItemDef {
        item_id: "tavern_ale",
        name: "Tarred Lantern Ale",
        kind: "consumable",
        icon: "tavern_ale",
        desc: "Dark harbor stout. +50 Stamina and +25% attack damage for 25s.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 10.0,
        heal_stamina: 50.0,
        buff_id: "docker_grit",
        buff_duration_s: 25.0,
        tactical: "",
        base_price: 3,
    },
    ItemDef {
        item_id: "lantern_oil",
        name: "Lantern Oil Flask",
        kind: "consumable",
        icon: "lantern_oil",
        desc: "Amber whale-oil flask. Smash at feet to stagger nearby hostiles (2.8m) and break pursuit.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "flash",
        base_price: 6,
    },
    ItemDef {
        item_id: "salted_hardtack",
        name: "Salted Hardtack",
        kind: "consumable",
        icon: "salted_hardtack",
        desc: "Hard sea-biscuit stamped with the Guild mark. Restores 18 HP.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 18.0,
        heal_stamina: 15.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 3,
    },
    // Quest / Key / Utility
    ItemDef {
        item_id: "tattered_dock_pass",
        name: "Tattered Dock Pass",
        kind: "quest",
        icon: "guild_wharf_pass",
        desc: "Frayed courier pass—expired at dusk curfew.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 0,
    },
    ItemDef {
        item_id: "guild_wharf_pass",
        name: "Guild Wharf Pass",
        kind: "quest",
        icon: "guild_wharf_pass",
        desc: "Wax-sealed curfew transit writ. Watch patrols respect it.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 10,
    },
    ItemDef {
        item_id: "shed_key",
        name: "Bonded Shed Key",
        kind: "quest",
        icon: "shed_key",
        desc: "Heavy iron key to the Bonded Grain Shed gate.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 0,
    },
    ItemDef {
        item_id: "cooked_ledger",
        name: "Cooked Grain Ledger",
        kind: "quest",
        icon: "cooked_ledger",
        desc: "Liesel Brand's inked proof that Osric Fenn is hoarding sealed barley.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 0,
    },
    ItemDef {
        item_id: "smuggler_manifest",
        name: "Eastern Pier Manifest",
        kind: "quest",
        icon: "cooked_ledger",
        desc: "Salt-stained smuggler tally naming Magda, Bram, Corwen—and Ysolde's brother Teodric Marr.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 0,
    },
    ItemDef {
        item_id: "bonded_grain_sack",
        name: "Bonded Grain Sack",
        kind: "quest",
        icon: "bonded_grain_sack",
        desc: "Heavy burlap sack of Guild-hoarded barley. Could feed Nessa's family or rally the dockers.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 12,
    },
    ItemDef {
        item_id: "guild_grain_chit",
        name: "Guild Grain Chit",
        kind: "quest",
        icon: "guild_wharf_pass",
        desc: "Stamped Guild ration chit redeemable for barley or silver.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 0,
    },
    ItemDef {
        item_id: "tarred_rope",
        name: "Tarred Rope",
        kind: "quest",
        icon: "tarred_rope",
        desc: "Thirty feet of hemp hawser, freshly pitched.",
        damage: 0.0,
        reach: 0.0,
        stagger: 0.0,
        stamina_cost: 0.0,
        parry_bonus_s: 0.0,
        heal_hp: 0.0,
        heal_stamina: 0.0,
        buff_id: "",
        buff_duration_s: 0.0,
        tactical: "",
        base_price: 5,
    },
];

pub fn item_def(item_id: &str) -> Option<&'static ItemDef> {
    ITEM_CATALOG.iter().find(|it| it.item_id == item_id)
}

pub fn resolve_item_id(id_or_name: &str) -> Option<&'static str> {
    let trimmed = id_or_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(it) = item_def(trimmed) {
        return Some(it.item_id);
    }
    let low = trimmed.to_ascii_lowercase();
    if low == "lantern oil" {
        return Some("lantern_oil");
    }
    if low == "smuggler manifest" {
        return Some("smuggler_manifest");
    }
    ITEM_CATALOG
        .iter()
        .find(|it| it.name.eq_ignore_ascii_case(&low))
        .map(|it| it.item_id)
}

#[derive(Debug, Clone)]
pub struct PlayerInventory {
    pub counts: HashMap<String, i32>,
    pub order: Vec<String>,
    pub equipped: Option<String>,
    pub extra_tokens: Vec<String>,
}

impl Default for PlayerInventory {
    fn default() -> Self {
        let mut inv = Self {
            counts: HashMap::new(),
            order: Vec::new(),
            equipped: None,
            extra_tokens: Vec::new(),
        };
        inv.reset();
        inv
    }
}

impl PlayerInventory {
    pub fn reset(&mut self) {
        self.counts.clear();
        self.order.clear();
        self.extra_tokens.clear();
        self.equipped = None;
        self.add(STARTING_WEAPON, 1);
        self.equip_weapon(STARTING_WEAPON);
        self.add("tattered_dock_pass", 1);
        self.add("barley_loaf", 1);
        self.add("smoked_herring", 1);
    }

    pub fn add(&mut self, item_id: &str, qty: i32) -> bool {
        let Some(iid) = resolve_item_id(item_id) else {
            return false;
        };
        if qty <= 0 {
            return false;
        }
        let key = iid.to_string();
        if !self.counts.contains_key(&key) {
            self.order.push(key.clone());
        }
        *self.counts.entry(key.clone()).or_insert(0) += qty;
        if self.equipped.is_none() && item_def(iid).is_some_and(|d| d.is_weapon()) {
            self.equipped = Some(key);
        }
        true
    }

    pub fn remove(&mut self, item_id: &str, qty: i32) -> bool {
        let Some(iid) = resolve_item_id(item_id) else {
            return false;
        };
        if qty <= 0 || self.count(iid) < qty {
            return false;
        }
        let left = self.counts[iid] - qty;
        if left <= 0 {
            self.counts.remove(iid);
            self.order.retain(|k| k != iid);
            if self.equipped.as_deref() == Some(iid) {
                self.equipped = self
                    .order
                    .iter()
                    .find(|k| item_def(k).is_some_and(|d| d.is_weapon()))
                    .cloned();
            }
        } else {
            self.counts.insert(iid.to_string(), left);
        }
        true
    }

    pub fn has(&self, item_id: &str, qty: i32) -> bool {
        resolve_item_id(item_id).is_some_and(|iid| self.count(iid) >= qty)
    }

    pub fn count(&self, item_id: &str) -> i32 {
        resolve_item_id(item_id)
            .and_then(|iid| self.counts.get(iid).copied())
            .unwrap_or(0)
    }

    pub fn add_token(&mut self, token: &str) {
        if !token.is_empty() && !self.extra_tokens.iter().any(|t| t == token) {
            self.extra_tokens.push(token.to_string());
        }
    }

    pub fn equip_weapon(&mut self, item_id: &str) -> bool {
        let Some(iid) = resolve_item_id(item_id) else {
            return false;
        };
        if !item_def(iid).is_some_and(|d| d.is_weapon()) || !self.has(iid, 1) {
            return false;
        }
        self.equipped = Some(iid.to_string());
        true
    }

    pub fn weapon(&self) -> &'static ItemDef {
        self.equipped
            .as_deref()
            .and_then(item_def)
            .unwrap_or_else(|| item_def(STARTING_WEAPON).unwrap())
    }

    pub fn quickbar(&self) -> Vec<String> {
        let owned: Vec<&'static ItemDef> = ITEM_CATALOG
            .iter()
            .filter(|d| self.counts.get(d.item_id).copied().unwrap_or(0) > 0)
            .collect();
        let food: Vec<String> = owned
            .iter()
            .filter(|d| d.is_consumable() && d.tactical.is_empty())
            .map(|d| d.item_id.to_string())
            .collect();
        let tactical: Vec<String> = owned
            .iter()
            .filter(|d| d.is_consumable() && !d.tactical.is_empty())
            .map(|d| d.item_id.to_string())
            .collect();
        let spare: Vec<String> = owned
            .iter()
            .filter(|d| d.is_weapon() && self.equipped.as_deref() != Some(d.item_id))
            .map(|d| d.item_id.to_string())
            .collect();
        let mut bar: Vec<String> = food.iter().take(QUICKBAR_SLOTS - 1).cloned().collect();
        bar.extend(tactical);
        bar.extend(spare);
        for f in food.iter().skip(QUICKBAR_SLOTS - 1) {
            if bar.len() >= QUICKBAR_SLOTS {
                break;
            }
            bar.push(f.clone());
        }
        bar.truncate(QUICKBAR_SLOTS);
        bar
    }

    pub fn to_wire_items(&self) -> Vec<Value> {
        self.order
            .iter()
            .filter_map(|k| {
                let qty = *self.counts.get(k)?;
                let d = item_def(k)?;
                Some(d.to_wire(qty, self.equipped.as_deref() == Some(d.item_id)))
            })
            .collect()
    }

    pub fn to_legacy_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for k in &self.order {
            if let (Some(&q), Some(d)) = (self.counts.get(k), item_def(k)) {
                for _ in 0..q {
                    names.push(d.name.to_string());
                }
            }
        }
        names.extend(self.extra_tokens.iter().cloned());
        names
    }
}

#[derive(Debug, Clone)]
pub struct GroundPickup {
    pub pickup_id: String,
    pub x: f64,
    pub y: f64,
    pub item_id: Option<String>,
    pub qty: i32,
    pub silver: i64,
    pub source: String,
    pub tick: i64,
}

impl GroundPickup {
    pub fn is_coin_only(&self) -> bool {
        self.item_id.is_none() && self.silver > 0
    }

    pub fn label(&self) -> String {
        let mut parts = Vec::new();
        if let Some(ref iid) = self.item_id {
            if let Some(d) = item_def(iid) {
                if self.qty > 1 {
                    parts.push(format!("{} x{}", d.name, self.qty));
                } else {
                    parts.push(d.name.to_string());
                }
            }
        }
        if self.silver > 0 {
            parts.push(format!("{}s silver", self.silver));
        }
        if parts.is_empty() {
            "Empty pouch".into()
        } else {
            parts.join(" + ")
        }
    }

    pub fn dist_to(&self, x: f64, y: f64) -> f64 {
        (self.x - x).hypot(self.y - y)
    }

    pub fn to_wire(&self) -> Value {
        let icon = self
            .item_id
            .as_deref()
            .and_then(item_def)
            .map(|d| d.icon)
            .unwrap_or("coin_pouch");
        let lbl = self.label();
        json!({
            "id": self.pickup_id,
            "x": (self.x * 100.0).round() / 100.0,
            "y": (self.y * 100.0).round() / 100.0,
            "item_id": self.item_id,
            "name": lbl,
            "qty": self.qty,
            "silver": self.silver,
            "icon": icon,
            "label": lbl,
            "source": self.source,
        })
    }
}

#[derive(Debug, Clone)]
pub struct WorldInteractable {
    pub interactable_id: String,
    pub label: String,
    pub kind: String,
    pub x: f64,
    pub y: f64,
    pub prompt: String,
    pub requires_open_door: String,
    pub used: bool,
    pub reusable: bool,
}

impl WorldInteractable {
    pub fn dist_to(&self, x: f64, y: f64) -> f64 {
        (self.x - x).hypot(self.y - y)
    }

    pub fn to_wire(&self) -> Value {
        json!({
            "id": self.interactable_id,
            "label": self.label,
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "radius": 0.9,
            "prompt": self.prompt,
            "used": self.used,
            "available": !self.used || self.reusable,
            "requires_open_door": if self.requires_open_door.is_empty() { Value::Null } else { json!(self.requires_open_door) },
        })
    }
}

pub fn build_interactables() -> Vec<WorldInteractable> {
    vec![
        WorldInteractable {
            interactable_id: "grain_hoard_chest".into(),
            label: "Guild Grain Hoard".into(),
            kind: "chest".into(),
            x: 16.4,
            y: 16.0,
            prompt: "Pry open the sealed barley crates".into(),
            requires_open_door: "shed_gate".into(),
            used: false,
            reusable: false,
        },
        WorldInteractable {
            interactable_id: "smuggler_cache".into(),
            label: "Tarred Smuggler Cache".into(),
            kind: "cache".into(),
            x: 17.2,
            y: 1.6,
            prompt: "Search the tarred crate under the pier lantern".into(),
            requires_open_door: String::new(),
            used: false,
            reusable: false,
        },
        WorldInteractable {
            interactable_id: "ration_board".into(),
            label: "Ration Notice Board".into(),
            kind: "board".into(),
            x: 10.6,
            y: 10.3,
            prompt: "Read the curfew & ration notices".into(),
            requires_open_door: String::new(),
            used: false,
            reusable: true,
        },
    ]
}

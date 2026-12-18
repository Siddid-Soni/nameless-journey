//! Item catalog (installed from `game/content/items.json`), player inventory with weapon /
//! shield / cloak slots, ground loot, and zone interactables (notice boards...).
//!
//! The catalog is process-wide and installed once per engine boot from content; definitions are
//! leaked so `item_def` can keep returning `&'static ItemDef` (content is tiny and loaded once).

use crate::content::{Content, ItemContentDef, PlayerDef, ZoneDef};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::RwLock;

pub const QUICKBAR_SLOTS: usize = 6;
pub const COIN_AUTO_PICKUP_M: f64 = 0.95;
pub const PICKUP_INTERACT_M: f64 = 1.6;
pub const INTERACT_WORLD_M: f64 = 1.8;

#[derive(Debug, Clone, Default)]
pub struct ItemDef {
    pub item_id: String,
    pub name: String,
    /// `weapon` | `shield` | `cloak` | `consumable` | `material` | `camp` | `quest` | `key`
    pub kind: String,
    pub icon: String,
    pub desc: String,
    pub base_price: i64,
    // weapon
    pub damage: f64,
    pub reach: f64,
    pub stagger: f64,
    pub stamina_cost: f64,
    pub knockback: f64,
    pub arc_deg: f64,
    pub parry_bonus_s: f64,
    // shield
    pub block_reduction: f64,
    pub stamina_per_block: f64,
    // consumable
    pub heal_hp: f64,
    pub heal_stamina: f64,
    pub hunger: f64,
    pub thirst: f64,
    pub fatigue: f64,
    pub drunk: f64,
    pub verb: String,
    pub buff_id: String,
    pub buff_duration_s: f64,
    pub tactical: String,
    pub cook_into: Option<String>,
    pub camp_fuel: bool,
    /// Visible appearance fragment when worn/wielded (`player_appearance`).
    pub appearance: Option<String>,
}

impl ItemDef {
    pub fn is_weapon(&self) -> bool {
        self.kind == "weapon"
    }
    pub fn is_shield(&self) -> bool {
        self.kind == "shield"
    }
    pub fn is_cloak(&self) -> bool {
        self.kind == "cloak"
    }
    pub fn is_consumable(&self) -> bool {
        self.kind == "consumable"
    }
    pub fn is_quest(&self) -> bool {
        matches!(self.kind.as_str(), "quest" | "key")
    }
    pub fn is_sellable(&self) -> bool {
        !self.is_quest() && self.base_price > 0
    }

    fn from_content(c: &ItemContentDef) -> Self {
        let w = c.weapon.clone().unwrap_or_default();
        let s = c.shield.clone().unwrap_or_default();
        let k = c.consume.clone().unwrap_or_default();
        let appearance = c.appearance.clone().or_else(|| c.cloak.as_ref().map(|cl| cl.appearance.clone()));
        Self {
            item_id: c.id.clone(),
            name: c.name.clone(),
            kind: c.kind.clone(),
            icon: if c.icon.is_empty() { c.id.clone() } else { c.icon.clone() },
            desc: c.desc.clone(),
            base_price: c.base_price,
            damage: w.damage,
            reach: w.reach,
            stagger: w.stagger,
            stamina_cost: w.stamina_cost,
            knockback: w.knockback,
            arc_deg: w.arc_deg,
            parry_bonus_s: w.parry_bonus_s.max(s.parry_bonus_s),
            block_reduction: s.block_reduction,
            stamina_per_block: s.stamina_per_block,
            heal_hp: k.heal_hp,
            heal_stamina: k.heal_stamina,
            hunger: k.hunger,
            thirst: k.thirst,
            fatigue: k.fatigue,
            drunk: k.drunk,
            verb: k.verb,
            buff_id: k.buff,
            buff_duration_s: k.buff_duration_s,
            tactical: String::new(),
            cook_into: c.cook.as_ref().map(|x| x.into.clone()),
            camp_fuel: c.camp_fuel,
            appearance,
        }
    }

    pub fn to_wire(&self, qty: i32, equipped: bool) -> Value {
        let mut obj = json!({
            "id": self.item_id,
            "name": self.name,
            "kind": self.kind,
            "icon": self.icon,
            "desc": self.desc,
            "qty": qty,
            "base_price": self.base_price,
            "equipped": equipped,
        });
        let m = obj.as_object_mut().expect("object");
        if self.is_weapon() {
            m.insert("damage".into(), json!(self.damage));
            m.insert("reach".into(), json!(self.reach));
            m.insert("stagger".into(), json!(self.stagger));
            m.insert("stamina_cost".into(), json!(self.stamina_cost));
            m.insert("parry_bonus_s".into(), json!(self.parry_bonus_s));
        } else if self.is_shield() {
            m.insert("block_reduction".into(), json!(self.block_reduction));
        } else if self.is_consumable() {
            m.insert("heal_hp".into(), json!(self.heal_hp));
            m.insert("heal_stamina".into(), json!(self.heal_stamina));
            if !self.buff_id.is_empty() {
                m.insert("buff_id".into(), json!(self.buff_id));
                m.insert("buff_duration_s".into(), json!(self.buff_duration_s));
            }
            if self.cook_into.is_some() {
                m.insert("cookable".into(), json!(true));
            }
        }
        obj
    }
}

/// Bare-handed fallback when nothing is equipped (an engine mechanic, not content).
fn fists() -> &'static ItemDef {
    static FISTS: std::sync::OnceLock<ItemDef> = std::sync::OnceLock::new();
    FISTS.get_or_init(|| ItemDef {
        item_id: "fists".into(),
        name: "Bare Hands".into(),
        kind: "weapon".into(),
        icon: "fists".into(),
        damage: 6.0,
        reach: 1.3,
        stagger: 0.2,
        stamina_cost: 8.0,
        knockback: 0.3,
        arc_deg: 80.0,
        ..Default::default()
    })
}

static CATALOG: RwLock<&'static [ItemDef]> = RwLock::new(&[]);

/// Install the item catalog from content (idempotent for identical content).
pub fn install_catalog(content: &Content) {
    let defs: Vec<ItemDef> = content.items.iter().map(ItemDef::from_content).collect();
    let mut cur = CATALOG.write().expect("catalog lock");
    if cur.len() == defs.len() && cur.iter().zip(defs.iter()).all(|(a, b)| a.item_id == b.item_id && a.base_price == b.base_price && a.name == b.name) {
        return;
    }
    *cur = Box::leak(defs.into_boxed_slice());
}

pub fn catalog() -> &'static [ItemDef] {
    *CATALOG.read().expect("catalog lock")
}

pub fn item_def(item_id: &str) -> Option<&'static ItemDef> {
    catalog().iter().find(|it| it.item_id == item_id)
}

pub fn resolve_item_id(id_or_name: &str) -> Option<&'static str> {
    let trimmed = id_or_name.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(it) = item_def(trimmed) {
        return Some(it.item_id.as_str());
    }
    let low = trimmed.to_ascii_lowercase();
    catalog()
        .iter()
        .find(|it| it.name.eq_ignore_ascii_case(&low) || it.item_id.replace('_', " ") == low)
        .map(|it| it.item_id.as_str())
}

#[derive(Debug, Clone, Default)]
pub struct Loadout {
    pub items: Vec<(String, i32)>,
    pub weapon: Option<String>,
    pub shield: Option<String>,
    pub cloak: Option<String>,
}

impl Loadout {
    pub fn from_player(p: &PlayerDef) -> Self {
        Self {
            items: p.items.iter().map(|i| (i.id.clone(), i.qty)).collect(),
            weapon: p.equipped.weapon.clone(),
            shield: p.equipped.shield.clone(),
            cloak: p.equipped.cloak.clone(),
        }
    }
}

#[derive(Debug, Clone, Default)]
pub struct PlayerInventory {
    pub counts: HashMap<String, i32>,
    pub order: Vec<String>,
    pub equipped: Option<String>,
    pub shield: Option<String>,
    pub cloak: Option<String>,
    pub extra_tokens: Vec<String>,
    pub loadout: Loadout,
}

impl PlayerInventory {
    pub fn with_loadout(loadout: Loadout) -> Self {
        let mut inv = Self { loadout, ..Default::default() };
        inv.reset();
        inv
    }

    pub fn reset(&mut self) {
        self.counts.clear();
        self.order.clear();
        self.extra_tokens.clear();
        self.equipped = None;
        self.shield = None;
        self.cloak = None;
        for (id, q) in self.loadout.items.clone() {
            self.add(&id, q);
        }
        if let Some(w) = self.loadout.weapon.clone() {
            self.equip(&w);
        }
        if let Some(s) = self.loadout.shield.clone() {
            self.equip(&s);
        }
        if let Some(c) = self.loadout.cloak.clone() {
            self.equip(&c);
        }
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
                self.equipped = self.order.iter().find(|k| item_def(k).is_some_and(|d| d.is_weapon())).cloned();
            }
            if self.shield.as_deref() == Some(iid) {
                self.shield = None;
            }
            if self.cloak.as_deref() == Some(iid) {
                self.cloak = None;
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
        resolve_item_id(item_id).and_then(|iid| self.counts.get(iid).copied()).unwrap_or(0)
    }

    pub fn add_token(&mut self, token: &str) {
        if !token.is_empty() && !self.extra_tokens.iter().any(|t| t == token) {
            self.extra_tokens.push(token.to_string());
        }
    }

    /// Equip a weapon / shield / cloak the player owns into its slot.
    pub fn equip(&mut self, item_id: &str) -> bool {
        let Some(iid) = resolve_item_id(item_id) else {
            return false;
        };
        let Some(d) = item_def(iid) else { return false };
        if !self.has(iid, 1) {
            return false;
        }
        let slot = match d.kind.as_str() {
            "weapon" => &mut self.equipped,
            "shield" => &mut self.shield,
            "cloak" => &mut self.cloak,
            _ => return false,
        };
        *slot = Some(iid.to_string());
        true
    }

    pub fn equip_weapon(&mut self, item_id: &str) -> bool {
        item_def(item_id).is_some_and(|d| d.is_weapon()) && self.equip(item_id)
    }

    pub fn weapon(&self) -> &'static ItemDef {
        self.equipped.as_deref().and_then(item_def).unwrap_or_else(fists)
    }

    pub fn shield_def(&self) -> Option<&'static ItemDef> {
        self.shield.as_deref().and_then(item_def)
    }

    pub fn cloak_def(&self) -> Option<&'static ItemDef> {
        self.cloak.as_deref().and_then(item_def)
    }

    /// Extra timed-parry window (seconds) granted by the equipped weapon or shield.
    pub fn parry_bonus_s(&self) -> f64 {
        self.weapon().parry_bonus_s.max(self.shield_def().map(|s| s.parry_bonus_s).unwrap_or(0.0))
    }

    /// Fraction of incoming damage stopped by a raised shield (bare arm: 25%).
    pub fn block_reduction(&self) -> f64 {
        self.shield_def().map(|s| s.block_reduction).unwrap_or(0.25)
    }

    /// Visible gear fragments for `player_appearance` (upgraded arms / cloaks change it).
    pub fn appearance_parts(&self) -> Vec<String> {
        let mut parts = Vec::new();
        if let Some(c) = self.cloak_def().and_then(|d| d.appearance.clone()) {
            parts.push(c);
        }
        if let Some(w) = self.equipped.as_deref().and_then(item_def).and_then(|d| d.appearance.clone()) {
            parts.push(w);
        }
        if let Some(s) = self.shield_def().and_then(|d| d.appearance.clone()) {
            parts.push(s);
        }
        parts
    }

    pub fn quickbar(&self) -> Vec<String> {
        let owned: Vec<&'static ItemDef> = catalog().iter().filter(|d| self.counts.get(&d.item_id).copied().unwrap_or(0) > 0).collect();
        let food: Vec<String> = owned.iter().filter(|d| d.is_consumable()).map(|d| d.item_id.clone()).collect();
        let spare: Vec<String> = owned
            .iter()
            .filter(|d| d.is_weapon() && self.equipped.as_deref() != Some(d.item_id.as_str()))
            .map(|d| d.item_id.clone())
            .collect();
        let mut bar: Vec<String> = food.iter().take(QUICKBAR_SLOTS - 1).cloned().collect();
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
                let eq = [&self.equipped, &self.shield, &self.cloak].iter().any(|s| s.as_deref() == Some(d.item_id.as_str()));
                Some(d.to_wire(qty, eq))
            })
            .collect()
    }

    pub fn to_legacy_names(&self) -> Vec<String> {
        let mut names = Vec::new();
        for k in &self.order {
            if let (Some(&q), Some(d)) = (self.counts.get(k), item_def(k)) {
                for _ in 0..q {
                    names.push(d.name.clone());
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
        if let Some(ref iid) = self.item_id
            && let Some(d) = item_def(iid) {
                if self.qty > 1 {
                    parts.push(format!("{} x{}", d.name, self.qty));
                } else {
                    parts.push(d.name.clone());
                }
            }
        if self.silver > 0 {
            parts.push(format!("{}s silver", self.silver));
        }
        if parts.is_empty() { "Empty pouch".into() } else { parts.join(" + ") }
    }

    pub fn dist_to(&self, x: f64, y: f64) -> f64 {
        (self.x - x).hypot(self.y - y)
    }

    pub fn to_wire(&self) -> Value {
        let icon = self.item_id.as_deref().and_then(item_def).map(|d| d.icon.as_str()).unwrap_or("coin_pouch");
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
    pub prop: String,
    pub text: Vec<String>,
    pub read_idx: usize,
    pub used: bool,
    pub reusable: bool,
}

impl WorldInteractable {
    pub fn dist_to(&self, x: f64, y: f64) -> f64 {
        (self.x - x).hypot(self.y - y)
    }

    /// Next line of text (notice boards rotate through their notices).
    pub fn read_next(&mut self) -> Option<String> {
        if self.text.is_empty() {
            return None;
        }
        let t = self.text[self.read_idx % self.text.len()].clone();
        self.read_idx += 1;
        Some(t)
    }

    pub fn to_wire(&self) -> Value {
        json!({
            "id": self.interactable_id,
            "label": self.label,
            "kind": self.kind,
            "x": self.x,
            "y": self.y,
            "radius": INTERACT_WORLD_M,
            "prompt": self.prompt,
            "prop": self.prop,
            "used": self.used,
            "available": !self.used || self.reusable,
            "requires_open_door": Value::Null,
        })
    }
}

/// Interactables declared by a zone (`interactables` in `zones/<id>.json`).
pub fn build_interactables(zone: &ZoneDef) -> Vec<WorldInteractable> {
    zone.interactables
        .iter()
        .map(|i| WorldInteractable {
            interactable_id: i.id.clone(),
            label: i.label.clone(),
            kind: i.kind.clone(),
            x: i.pos[0],
            y: i.pos[1],
            prompt: format!("Read the {}", i.label.to_ascii_lowercase()),
            prop: i.prop.clone(),
            text: i.text.clone(),
            read_idx: 0,
            used: false,
            reusable: true,
        })
        .collect()
}

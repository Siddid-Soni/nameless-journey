//! Wire protocol for the SALTMERE: CURFEW BELL engine stdio bridge (`game/backend/bridge.py`).
//!
//! One JSON object per line in each direction. Mirrors `game/backend/engine.py` field-for-field.
//! Every struct uses `#[serde(default)]` so unknown or missing fields never break parsing.

use serde::de::{DeserializeOwned, Deserializer};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

// ---------------------------------------------------------------------------------------------
// Lenient field decoders for the action-RPG layer: a value of the wrong shape (null, a number
// sent as a string, a list of strings instead of objects, ...) degrades to a sane default rather
// than failing the whole 30 Hz state frame.
// ---------------------------------------------------------------------------------------------

fn lenient<'de, D: Deserializer<'de>, T: DeserializeOwned + Default>(d: D) -> Result<T, D::Error> {
    Ok(serde_json::from_value(Value::deserialize(d)?).unwrap_or_default())
}

fn lenient_vec<'de, D: Deserializer<'de>, T: DeserializeOwned>(d: D) -> Result<Vec<T>, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Array(a) => a.into_iter().filter_map(|x| serde_json::from_value(x).ok()).collect(),
        _ => Vec::new(),
    })
}

fn lenient_opt<'de, D: Deserializer<'de>, T: DeserializeOwned>(d: D) -> Result<Option<T>, D::Error> {
    Ok(serde_json::from_value(Value::deserialize(d)?).ok())
}

fn value_str(v: Value) -> String {
    match v {
        Value::String(s) => s,
        Value::Number(n) => n.to_string(),
        Value::Bool(b) => b.to_string(),
        _ => String::new(),
    }
}

fn value_f64(v: &Value) -> Option<f64> {
    match v {
        Value::Number(n) => n.as_f64(),
        Value::String(s) => s.trim().parse().ok(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        _ => None,
    }
}

fn lenient_string<'de, D: Deserializer<'de>>(d: D) -> Result<String, D::Error> {
    Ok(value_str(Value::deserialize(d)?))
}

fn lenient_strings<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Array(a) => a.into_iter().map(value_str).collect(),
        _ => Vec::new(),
    })
}

fn lenient_f32<'de, D: Deserializer<'de>>(d: D) -> Result<f32, D::Error> {
    Ok(value_f64(&Value::deserialize(d)?).filter(|x| x.is_finite()).unwrap_or(0.0) as f32)
}

fn lenient_i32<'de, D: Deserializer<'de>>(d: D) -> Result<i32, D::Error> {
    Ok(value_f64(&Value::deserialize(d)?).map(|x| x.round().clamp(i32::MIN as f64, i32::MAX as f64) as i32).unwrap_or(0))
}

fn lenient_i64<'de, D: Deserializer<'de>>(d: D) -> Result<i64, D::Error> {
    Ok(value_f64(&Value::deserialize(d)?).map(|x| x.round() as i64).unwrap_or(0))
}

fn lenient_bool<'de, D: Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Bool(b) => b,
        Value::Number(n) => n.as_f64().is_some_and(|x| x != 0.0),
        Value::String(s) => matches!(s.trim(), "true" | "1" | "yes"),
        _ => false,
    })
}

/// Like `lenient_bool` but `null` / garbage means `true` (e.g. `available`).
fn lenient_bool_true<'de, D: Deserializer<'de>>(d: D) -> Result<bool, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Bool(b) => b,
        Value::Number(n) => n.as_f64().is_none_or(|x| x != 0.0),
        Value::String(s) => !matches!(s.trim(), "false" | "0" | "no"),
        _ => true,
    })
}

/// Optional id: `null`, missing, a non-string or an empty string all mean `None`.
fn lenient_opt_id<'de, D: Deserializer<'de>>(d: D) -> Result<Option<String>, D::Error> {
    Ok(match Value::deserialize(d)? {
        v @ (Value::String(_) | Value::Number(_)) => Some(value_str(v)).filter(|s| !s.trim().is_empty()),
        _ => None,
    })
}

/// A `[x, y]` world point; anything else (null, wrong length, strings) is `None`.
fn lenient_point<'de, D: Deserializer<'de>>(d: D) -> Result<Option<[f32; 2]>, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Array(a) if a.len() >= 2 => match (value_f64(&a[0]), value_f64(&a[1])) {
            (Some(x), Some(y)) if x.is_finite() && y.is_finite() => Some([x as f32, y as f32]),
            _ => None,
        },
        _ => None,
    })
}

/// A `[x, y]` world point defaulting to the origin.
fn lenient_pos<'de, D: Deserializer<'de>>(d: D) -> Result<[f32; 2], D::Error> {
    lenient_point(d).map(|p| p.unwrap_or_default())
}

/// Objectives may arrive as full objects or as bare strings.
fn lenient_objectives<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<StoryObjective>, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Array(a) => a
            .into_iter()
            .enumerate()
            .filter_map(|(i, v)| match v {
                Value::String(text) => Some(StoryObjective {
                    id: format!("objective_{i}"),
                    text,
                    ..Default::default()
                }),
                v @ Value::Object(_) => serde_json::from_value(v).ok(),
                _ => None,
            })
            .collect(),
        _ => Vec::new(),
    })
}

/// `decided_by` may be a single id or a list of ids.
fn lenient_names<'de, D: Deserializer<'de>>(d: D) -> Result<Vec<String>, D::Error> {
    Ok(match Value::deserialize(d)? {
        Value::Array(a) => a.into_iter().map(value_str).filter(|s| !s.is_empty()).collect(),
        Value::String(s) if !s.is_empty() => vec![s],
        _ => Vec::new(),
    })
}

// ---------------------------------------------------------------------------------------------
// Shared small types
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Stance {
    pub fear: f32,
    pub trust: f32,
    pub urgency: f32,
    pub aggression: f32,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RelState {
    pub trust: f32,
    pub fear: f32,
    pub grudge: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct GameActionState {
    pub cmd: String,
    pub target: String,
    pub value: f32,
}

impl Default for GameActionState {
    fn default() -> Self {
        Self {
            cmd: "none".into(),
            target: String::new(),
            value: 0.0,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// State frame (30 Hz)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct NpcState {
    pub id: String,
    pub card_id: String,
    pub name: String,
    pub role_title: String,
    pub archetype: String,
    pub sprite_key: String,
    pub style: String,
    pub disposition: String,
    pub pos: [f32; 2],
    pub vel: [f32; 2],
    pub body_yaw: f32,
    pub head_yaw: f32,
    pub lod_tier: i32,
    pub activity: String,
    pub intent: String,
    pub stance: Stance,
    pub stress: f32,
    pub patience: f32,
    pub speaking: bool,
    pub speech_text: String,
    pub thinking: bool,
    pub interrupted: bool,
    pub recoiling: bool,
    pub weapon_drawn: bool,
    pub shuttered: bool,
    pub lkp: Option<[f32; 2]>,
    pub personal_space_r: f32,
    pub fov_deg: f32,
    pub view_dist: f32,
    pub rel: RelState,
    pub memory_summary: Vec<String>,
    pub last_thought: String,
    pub last_game_action: GameActionState,
    pub dialogue_turns: i32,
    // --- combat / story (action-RPG layer) ---
    #[serde(deserialize_with = "lenient_f32")]
    pub hp: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub max_hp: f32,
    #[serde(deserialize_with = "lenient_string")]
    pub combat_state: String,
    #[serde(deserialize_with = "lenient_bool")]
    pub hostile: bool,
    #[serde(deserialize_with = "lenient_bool")]
    pub downed: bool,
    #[serde(deserialize_with = "lenient_bool")]
    pub surrendered: bool,
    /// 0..1 wind-up of an incoming attack (0 = none).
    #[serde(deserialize_with = "lenient_f32")]
    pub attack_telegraph: f32,
    /// Bespoke portrait key (`ysolde`, `osric`, ...); empty => derive from the sprite key.
    #[serde(deserialize_with = "lenient_string")]
    pub portrait_key: String,
    #[serde(deserialize_with = "lenient_string")]
    pub goal: String,
    #[serde(deserialize_with = "lenient_string")]
    pub secret: String,
    #[serde(deserialize_with = "lenient_string")]
    pub allegiance: String,
    #[serde(deserialize_with = "lenient_string")]
    pub discretion_stance: String,
    // --- living world (shifts, social scenes, law) ---
    /// What the NPC is visibly doing (`"Hawking smoked herring"`, `"Guarding Bonded Shed"`).
    #[serde(deserialize_with = "lenient_string")]
    pub task_label: String,
    /// `idle` | `walking` | `working` | `patrolling` | `hawking` | `chatting` | `whispering` |
    /// `arguing` | `spying` | `lighting` | `guarding` | `witness_running` | `searching` |
    /// `confronting` | `fleeing` | `fighting` | `downed` | `surrendered`.
    #[serde(deserialize_with = "lenient_string")]
    pub activity_state: String,
    /// `calm` | `busy` | `wary` | `nervous` | `tense` | `angry` | `fearful` | `warm` | `scheming`.
    #[serde(deserialize_with = "lenient_string")]
    pub mood: String,
    /// The NPC this one is talking / scheming / arguing with.
    #[serde(deserialize_with = "lenient_opt_id")]
    pub partner_id: Option<String>,
    /// `""` | `"reporting"` (running to the Watch) | `"intimidated"`.
    #[serde(deserialize_with = "lenient_string")]
    pub witness_state: String,
    /// 0..1 suspicion / alertness toward Kael.
    #[serde(deserialize_with = "lenient_f32")]
    pub alert_level: f32,
}

impl NpcState {
    pub fn is_witness_reporting(&self) -> bool {
        self.witness_state == "reporting"
    }

    /// Conversational activity states that pair two NPCs visibly.
    pub fn is_conversing(&self) -> bool {
        matches!(self.activity_state.as_str(), "chatting" | "whispering" | "arguing")
    }

    /// Amber `?`: investigating / partially alerted (and not already at `!`).
    pub fn suspicious(&self) -> bool {
        !self.alarmed()
            && !self.downed
            && (self.activity_state == "searching" || (0.35..0.75).contains(&self.alert_level))
    }

    /// Crimson `!`: winding up, confronting, or fully alerted.
    pub fn alarmed(&self) -> bool {
        !self.downed
            && (self.attack_telegraph > 0.0 || self.activity_state == "confronting" || self.alert_level >= 0.75)
    }

    /// Animated "working" activity (gentle bob / lean).
    pub fn is_working(&self) -> bool {
        matches!(self.activity_state.as_str(), "working" | "lighting" | "hawking" | "arguing")
    }

    /// Relationship badge from the per-NPC relationship state toward Kael.
    pub fn relationship_label(&self) -> &'static str {
        let r = &self.rel;
        if self.hostile || r.grudge >= 0.6 {
            "Hostile"
        } else if r.grudge >= 0.3 || r.fear >= 0.55 {
            "Wary"
        } else if r.trust >= 0.75 {
            "Trusted"
        } else if r.trust >= 0.55 {
            "Friendly"
        } else {
            "Neutral"
        }
    }

    /// HP fraction in `0..=1` (1.0 when the engine does not report HP).
    pub fn hp_frac(&self) -> f32 {
        if self.max_hp > 0.0 {
            (self.hp / self.max_hp).clamp(0.0, 1.0)
        } else {
            1.0
        }
    }

    pub fn is_staggered(&self) -> bool {
        self.combat_state == "staggered" || self.combat_state == "stagger"
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ItemStack {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub name: String,
    #[serde(deserialize_with = "lenient_string")]
    pub kind: String,
    #[serde(deserialize_with = "lenient_i32")]
    pub qty: i32,
    #[serde(deserialize_with = "lenient_string")]
    pub icon: String,
    #[serde(deserialize_with = "lenient_string")]
    pub desc: String,
    #[serde(deserialize_with = "lenient_bool")]
    pub equipped: bool,
    #[serde(deserialize_with = "lenient_i32")]
    pub heal_hp: i32,
    #[serde(deserialize_with = "lenient_i32")]
    pub heal_stamina: i32,
    #[serde(deserialize_with = "lenient_i32")]
    pub damage: i32,
    #[serde(default)]
    pub stamina_cost: f32,
}

impl ItemStack {
    pub fn is_weapon(&self) -> bool {
        self.kind == "weapon" || self.damage > 0 && self.heal_hp == 0 && self.heal_stamina == 0
    }

    pub fn is_consumable(&self) -> bool {
        matches!(self.kind.as_str(), "consumable" | "food" | "drink" | "tonic")
            || self.heal_hp > 0
            || self.heal_stamina > 0
    }

    pub fn is_shield(&self) -> bool {
        self.kind == "shield"
    }

    pub fn is_cloak(&self) -> bool {
        self.kind == "cloak"
    }

    pub fn is_equippable(&self) -> bool {
        self.is_weapon() || self.is_shield() || self.is_cloak()
    }

    /// Icon key without directory / extension (`items/worn_sword.png` -> `worn_sword`).
    pub fn icon_key(&self) -> &str {
        icon_key(if self.icon.is_empty() { &self.id } else { &self.icon })
    }
}

/// Normalise an asset reference to its bare key (`items/foo.png` -> `foo`).
pub fn icon_key(s: &str) -> &str {
    let s = s.rsplit('/').next().unwrap_or(s);
    s.strip_suffix(".png").unwrap_or(s)
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct BuffState {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub label: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub remaining_s: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct PlayerState {
    pub x: f32,
    pub y: f32,
    pub vx: f32,
    pub vy: f32,
    pub yaw: f32,
    pub silver: i64,
    pub armed: bool,
    pub inventory: Vec<String>,
    pub focused_npc_id: Option<String>,
    pub seq: Option<u64>,
    // --- combat / items (action-RPG layer) ---
    #[serde(deserialize_with = "lenient_f32")]
    pub hp: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub max_hp: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub stamina: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub max_stamina: f32,
    #[serde(deserialize_with = "lenient_string")]
    pub combat_state: String,
    #[serde(deserialize_with = "lenient_i32")]
    pub combo_step: i32,
    #[serde(deserialize_with = "lenient_bool")]
    pub dodging: bool,
    #[serde(deserialize_with = "lenient_bool")]
    pub blocking: bool,
    #[serde(deserialize_with = "lenient_bool")]
    pub invulnerable: bool,
    #[serde(deserialize_with = "lenient_bool")]
    pub downed: bool,
    #[serde(deserialize_with = "lenient_string")]
    pub equipped_weapon: String,
    pub equipped_shield: String,
    pub equipped_cloak: String,
    pub name: String,
    pub title: String,
    pub sprite_key: String,
    pub portrait_key: String,
    #[serde(deserialize_with = "lenient_vec")]
    pub items: Vec<ItemStack>,
    /// Up to 4 item ids bound to keys `5..8`.
    #[serde(deserialize_with = "lenient_strings")]
    pub quickbar: Vec<String>,
    #[serde(deserialize_with = "lenient_vec")]
    pub buffs: Vec<BuffState>,
}

impl Default for PlayerState {
    fn default() -> Self {
        Self {
            x: 0.0,
            y: 0.0,
            vx: 0.0,
            vy: 0.0,
            yaw: 0.0,
            silver: 0,
            armed: false,
            inventory: Vec::new(),
            focused_npc_id: None,
            seq: None,
            // An engine that predates the combat layer reports no vitals: show the player healthy.
            hp: 100.0,
            max_hp: 100.0,
            stamina: 100.0,
            max_stamina: 100.0,
            combat_state: String::new(),
            combo_step: 0,
            dodging: false,
            blocking: false,
            invulnerable: false,
            downed: false,
            equipped_weapon: String::new(),
            equipped_shield: String::new(),
            equipped_cloak: String::new(),
            name: String::new(),
            title: String::new(),
            sprite_key: String::new(),
            portrait_key: String::new(),
            items: Vec::new(),
            quickbar: Vec::new(),
            buffs: Vec::new(),
        }
    }
}

impl PlayerState {
    pub fn item(&self, id: &str) -> Option<&ItemStack> {
        self.items.iter().find(|i| i.id == id)
    }

    /// The equipped weapon stack (explicit `equipped` flag first, then `equipped_weapon`).
    pub fn weapon(&self) -> Option<&ItemStack> {
        self.items
            .iter()
            .find(|i| i.equipped && i.is_weapon())
            .or_else(|| (!self.equipped_weapon.is_empty()).then(|| self.item(&self.equipped_weapon)).flatten())
    }

    /// Item id for quickbar slot `slot` (0..4), if bound and still held.
    pub fn quick_item(&self, slot: usize) -> Option<&ItemStack> {
        self.quickbar
            .get(slot)
            .filter(|id| !id.is_empty())
            .and_then(|id| self.item(id))
    }

    /// First consumable on the quickbar, else first consumable in the bag (`F` quick-heal).
    pub fn first_consumable(&self) -> Option<&ItemStack> {
        (0..6)
            .filter_map(|i| self.quick_item(i))
            .find(|it| it.is_consumable() && it.qty > 0)
            .or_else(|| self.items.iter().find(|it| it.is_consumable() && it.qty > 0))
    }

    pub fn stamina_ok(&self, cost: f32) -> bool {
        self.max_stamina <= 0.0 || self.stamina >= cost
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct DoorState {
    pub id: String,
    pub locked: bool,
    pub is_open: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StallState {
    pub id: String,
    pub owner_id: String,
    pub shuttered: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct MapPin {
    pub id: String,
    pub x: f32,
    pub y: f32,
    pub label: String,
    pub by: String,
    pub tick: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct PickupState {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub item_id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub name: String,
    #[serde(deserialize_with = "lenient_string")]
    pub icon: String,
    #[serde(deserialize_with = "lenient_i32")]
    pub qty: i32,
    #[serde(deserialize_with = "lenient_i64")]
    pub silver: i64,
    #[serde(deserialize_with = "lenient_f32")]
    pub x: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub y: f32,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct InteractableState {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub kind: String,
    #[serde(deserialize_with = "lenient_string")]
    pub label: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub x: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub y: f32,
    #[serde(deserialize_with = "lenient_bool")]
    pub used: bool,
    #[serde(deserialize_with = "lenient_bool_true")]
    pub available: bool,
    /// Optional verb phrase for the `[E]` prompt (e.g. "Pry open the sealed barley crates").
    #[serde(deserialize_with = "lenient_string")]
    pub prompt: String,
    #[serde(deserialize_with = "lenient_string")]
    pub prop: String,
}

impl Default for InteractableState {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: String::new(),
            prop: String::new(),
            label: String::new(),
            x: 0.0,
            y: 0.0,
            used: false,
            available: true,
            prompt: String::new(),
        }
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StoryObjective {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub text: String,
    #[serde(deserialize_with = "lenient_bool")]
    pub done: bool,
    #[serde(deserialize_with = "lenient_string")]
    pub branch: String,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct FactionStanding {
    #[serde(deserialize_with = "lenient_i32")]
    pub watch: i32,
    #[serde(deserialize_with = "lenient_i32")]
    pub guild: i32,
    #[serde(deserialize_with = "lenient_i32")]
    pub dockers: i32,
    #[serde(deserialize_with = "lenient_i32")]
    pub smugglers: i32,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StoryEnding {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub title: String,
    #[serde(deserialize_with = "lenient_string")]
    pub epilogue: String,
    #[serde(deserialize_with = "lenient_string")]
    pub branch: String,
    #[serde(deserialize_with = "lenient_names")]
    pub decided_by: Vec<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StoryState {
    #[serde(deserialize_with = "lenient_i32")]
    pub act: i32,
    #[serde(deserialize_with = "lenient_string")]
    pub branch: String,
    #[serde(deserialize_with = "lenient_string")]
    pub branch_title: String,
    #[serde(deserialize_with = "lenient_string")]
    pub summary: String,
    #[serde(deserialize_with = "lenient_objectives")]
    pub objectives: Vec<StoryObjective>,
    #[serde(deserialize_with = "lenient")]
    pub factions: FactionStanding,
    #[serde(deserialize_with = "lenient_strings")]
    pub flags: Vec<String>,
    #[serde(deserialize_with = "lenient_opt")]
    pub ending: Option<StoryEnding>,
}

/// Watch heat / wanted state (`state.heat`).
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct HeatState {
    #[serde(deserialize_with = "lenient_i32")]
    pub level: i32,
    /// `clear` | `witness` | `wanted` | `searching` (empty = clear).
    #[serde(deserialize_with = "lenient_string")]
    pub state: String,
    #[serde(deserialize_with = "lenient_i64")]
    pub bounty: i64,
    #[serde(deserialize_with = "lenient_string")]
    pub crime: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub search_progress: f32,
    #[serde(deserialize_with = "lenient_i32")]
    pub witness_count: i32,
    /// Watch's last-known position of Kael.
    #[serde(deserialize_with = "lenient_point")]
    pub lkp: Option<[f32; 2]>,
}

impl HeatState {
    pub fn is_clear(&self) -> bool {
        self.state.is_empty() || self.state == "clear"
    }

    /// Show the HUD heat banner (anything but clear-with-no-bounty).
    pub fn visible(&self) -> bool {
        !self.is_clear() || self.bounty > 0
    }

    pub fn wanted(&self) -> bool {
        self.state == "wanted" || (self.state == "searching" && self.level > 0)
    }
}

/// A live world encounter (`state.active_events[]`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ActiveEventState {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub title: String,
    /// `started` | `updated` | `resolved` | `interrupted`.
    #[serde(deserialize_with = "lenient_string")]
    pub phase: String,
    #[serde(deserialize_with = "lenient_pos")]
    pub pos: [f32; 2],
    #[serde(deserialize_with = "lenient_strings")]
    pub participants: Vec<String>,
    #[serde(deserialize_with = "lenient_string")]
    pub summary: String,
}

impl ActiveEventState {
    pub fn is_live(&self) -> bool {
        matches!(self.phase.as_str(), "started" | "updated" | "")
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct WorldStateFrame {
    pub tick: i64,
    pub beat: String,
    pub time_of_day: String,
    pub player: PlayerState,
    pub doors: Vec<DoorState>,
    pub stalls: Vec<StallState>,
    pub map_pins: Vec<MapPin>,
    pub npcs: Vec<NpcState>,
    pub server_ts_ms: Option<f64>,
    #[serde(deserialize_with = "lenient_vec")]
    pub pickups: Vec<PickupState>,
    #[serde(deserialize_with = "lenient_vec")]
    pub interactables: Vec<InteractableState>,
    #[serde(deserialize_with = "lenient")]
    pub story: StoryState,
    // --- living world ---
    #[serde(deserialize_with = "lenient_f32")]
    pub minute_of_day: f32,
    #[serde(deserialize_with = "lenient_string")]
    pub zone_id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub clock: String,
    #[serde(deserialize_with = "lenient_string")]
    pub clock_label: String,
    #[serde(deserialize_with = "lenient")]
    pub heat: HeatState,
    #[serde(deserialize_with = "lenient_vec")]
    pub active_events: Vec<ActiveEventState>,
    #[serde(deserialize_with = "lenient_strings")]
    pub lit_lanterns: Vec<String>,
    // --- living-world RPG (WP2.7) ---
    #[serde(deserialize_with = "lenient")]
    pub rpg: RpgFrame,
}

// ---------------------------------------------------------------------------------------------
// Living-world RPG frame payload (`state.rpg`)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct SurvivalState {
    #[serde(deserialize_with = "lenient_f32")]
    pub hunger: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub thirst: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub fatigue: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub drunk: f32,
    pub clothing: String,
    pub house_owned: bool,
    pub inn_room: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ReputationState {
    #[serde(deserialize_with = "lenient_i32")]
    pub regional: i32,
    pub label: String,
    #[serde(deserialize_with = "lenient_i32")]
    pub wanted_level: i32,
    #[serde(deserialize_with = "lenient_i64")]
    pub bounty: i64,
    pub state: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ConversationState {
    pub npc_id: String,
    pub name: String,
    pub turns: u32,
    pub awaiting_reply: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct ModalOptionState {
    pub id: String,
    pub label: String,
    pub enabled: bool,
}

#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct RpgModalState {
    pub modal_id: u64,
    pub kind: String,
    pub title: String,
    pub body: String,
    pub npc_id: Option<String>,
    pub options: Vec<ModalOptionState>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct WildEntity {
    pub id: String,
    pub kind: String,
    pub name: String,
    pub sprite_key: String,
    pub pos: [f32; 2],
    pub facing: f32,
    pub hp: f32,
    pub max_hp: f32,
    pub state: String,
    pub fleeing: bool,
    pub armed: bool,
    pub hit_flash: bool,
    pub windup: bool,
}

/// A gatherable resource node in the wilds (`nodes`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct WildNode {
    pub id: String,
    pub item: String,
    pub prop: String,
    pub pos: [f32; 2],
    pub ready: bool,
}

/// A caravan on the road (`caravans`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct WildCaravan {
    pub id: String,
    pub label: String,
    pub pos: [f32; 2],
    pub heading: f32,
    pub hurrying: bool,
    pub sprite_key: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct WildsState {
    pub size: [f32; 2],
    pub trailhead: [f32; 2],
    pub player: [f32; 2],
    pub facing: f32,
    pub night: bool,
    #[serde(deserialize_with = "lenient_vec")]
    pub monsters: Vec<WildEntity>,
    #[serde(deserialize_with = "lenient_vec")]
    pub hunters: Vec<WildEntity>,
    #[serde(deserialize_with = "lenient_opt")]
    pub tent: Option<[f32; 2]>,
    #[serde(deserialize_with = "lenient_opt")]
    pub campfire: Option<[f32; 2]>,
    pub fire_lit: bool,
    #[serde(deserialize_with = "lenient_vec")]
    pub traps: Vec<WildEntity>,
    #[serde(deserialize_with = "lenient_vec")]
    pub nodes: Vec<WildNode>,
    #[serde(deserialize_with = "lenient_vec")]
    pub caravans: Vec<WildCaravan>,
    pub area: String,
    pub kills: u32,
}

/// One contract on the board / in the tracker (`rpg.guild`).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ContractWire {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(rename = "type", deserialize_with = "lenient_string")]
    pub kind: String,
    #[serde(deserialize_with = "lenient_string")]
    pub title: String,
    #[serde(deserialize_with = "lenient_string")]
    pub desc: String,
    #[serde(deserialize_with = "lenient_string")]
    pub danger: String,
    #[serde(deserialize_with = "lenient_string")]
    pub giver: String,
    #[serde(deserialize_with = "lenient_string")]
    pub objective: String,
    #[serde(deserialize_with = "lenient_i32")]
    pub qty: i32,
    #[serde(deserialize_with = "lenient_i64")]
    pub reward: i64,
    #[serde(deserialize_with = "lenient_i32")]
    pub progress: i32,
    #[serde(deserialize_with = "lenient_i32")]
    pub required: i32,
    #[serde(deserialize_with = "lenient_string")]
    pub status: String,
    #[serde(deserialize_with = "lenient_opt")]
    pub hours_left: Option<f32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct GuildState {
    pub registered: bool,
    pub familiarity: i32,
    pub rank: String,
    #[serde(deserialize_with = "lenient_vec")]
    pub board: Vec<ContractWire>,
    #[serde(deserialize_with = "lenient_vec")]
    pub active: Vec<ContractWire>,
    pub completed: u32,
    pub tracker_visible: bool,
    pub in_hall: bool,
    #[serde(default)]
    pub deliver_target_npc: Option<String>,
}

/// Gate the player is standing at (`rpg.gate_here`), null when not near one.
#[derive(Debug, Clone, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct GateHere {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub label: String,
    #[serde(deserialize_with = "lenient_string")]
    pub to_zone: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RpgFrame {
    pub zone: String,
    pub zone_id: String,
    pub zone_name: String,
    pub banner: String,
    pub area: String,
    #[serde(deserialize_with = "lenient")]
    pub guild: GuildState,
    #[serde(deserialize_with = "lenient_opt")]
    pub gate_here: Option<GateHere>,
    pub day: i64,
    pub time_block: String,
    pub clock: String,
    pub night: bool,
    #[serde(deserialize_with = "lenient")]
    pub survival: SurvivalState,
    pub appearance: String,
    #[serde(deserialize_with = "lenient")]
    pub reputation: ReputationState,
    pub stolen_goods: u32,
    #[serde(deserialize_with = "lenient_opt")]
    pub conversation: Option<ConversationState>,
    #[serde(deserialize_with = "lenient_opt")]
    pub wilds: Option<WildsState>,
    #[serde(deserialize_with = "lenient_opt")]
    pub modal: Option<RpgModalState>,
    pub secrets_known: u32,
    pub thefts_unreturned: i64,
    pub s1_version: String,
}

impl RpgFrame {
    pub fn in_wilds(&self) -> bool {
        self.zone == "wilderness"
    }
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct NpcIconEvt {
    pub npc_id: String,
    pub icon: String,
    pub tick: i64,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RpgModalEvt {
    #[serde(deserialize_with = "lenient_opt")]
    pub modal: Option<RpgModalState>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ActionResultEvt {
    pub npc_id: String,
    pub cmd: String,
    #[serde(deserialize_with = "lenient_opt")]
    pub text: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ZoneChangeEvt {
    #[serde(deserialize_with = "lenient_string")]
    pub zone: String,
    #[serde(deserialize_with = "lenient_string")]
    pub zone_id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub name: String,
    #[serde(deserialize_with = "lenient_string")]
    pub banner: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub x: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub y: f32,
}

impl WorldStateFrame {
    /// Best clock text: `clock_label`, then `clock`, then `time_of_day`.
    pub fn clock_text(&self) -> &str {
        [&self.clock_label, &self.clock, &self.time_of_day]
            .into_iter()
            .map(|s| s.trim())
            .find(|s| !s.is_empty())
            .unwrap_or("--:--")
    }

    pub fn live_events(&self) -> impl Iterator<Item = &ActiveEventState> {
        self.active_events.iter().filter(|e| e.is_live())
    }

    /// A shakedown is underway (Kael can pay Harl's "fee").
    pub fn shakedown_active(&self) -> bool {
        self.live_events().any(|e| e.id.contains("shakedown"))
    }
}

// ---------------------------------------------------------------------------------------------
// Layout (world_meta)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct DoorGap {
    pub side: String,
    pub center: f32,
    pub width: f32,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct BuildingMeta {
    pub id: String,
    pub label: String,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub kind: String,
    pub interior: bool,
    pub wall_tile: String,
    pub roof_tile: String,
    pub floor_tile: String,
    pub wall_m: f32,
    #[serde(deserialize_with = "lenient_opt")]
    pub door: Option<DoorGap>,
}

/// A tiled ground region / wall segment / sub-area rectangle.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct RegionMeta {
    pub id: String,
    pub tile: String,
    pub label: String,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub danger: f32,
}

/// A placed prop (tree, table, forge...) with its footprint.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct PropMeta {
    pub id: String,
    pub prop: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub blocks: bool,
}

/// A zone gate (travel point along the gate graph).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct GateMeta {
    pub id: String,
    pub label: String,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    #[serde(deserialize_with = "lenient_opt")]
    pub to_zone: Option<String>,
    pub to_name: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StallMeta {
    pub id: String,
    pub owner_id: String,
    pub label: String,
    pub prop: String,
    pub theme: String,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub shuttered: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct DoorMeta {
    pub id: String,
    pub label: String,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub locked: bool,
    pub is_open: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LanternMeta {
    pub id: String,
    pub x: f32,
    pub y: f32,
    pub has_bell: bool,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ActivitySpot {
    pub spot_id: String,
    pub activity_type: String,
    pub x: f32,
    pub y: f32,
    pub noun: String,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct ColliderMeta {
    pub id: String,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
    pub kind: String,
    pub blocks_movement: bool,
}

impl Default for ColliderMeta {
    fn default() -> Self {
        Self {
            id: String::new(),
            min_x: 0.0,
            min_y: 0.0,
            max_x: 0.0,
            max_y: 0.0,
            kind: String::new(),
            blocks_movement: true,
        }
    }
}

#[derive(Debug, Clone, Deserialize)]
#[serde(default)]
pub struct LayoutMeta {
    pub world_id: String,
    pub zone_id: String,
    pub zone_type: String,
    pub banner: String,
    pub world_title: String,
    pub ground_tile: String,
    #[serde(deserialize_with = "lenient_vec")]
    pub regions: Vec<RegionMeta>,
    #[serde(deserialize_with = "lenient_vec")]
    pub walls: Vec<RegionMeta>,
    #[serde(deserialize_with = "lenient_vec")]
    pub props: Vec<PropMeta>,
    #[serde(deserialize_with = "lenient_vec")]
    pub gates: Vec<GateMeta>,
    #[serde(deserialize_with = "lenient_vec")]
    pub resource_nodes: Vec<WildNode>,
    #[serde(deserialize_with = "lenient_vec")]
    pub sub_areas: Vec<RegionMeta>,
    pub title: String,
    pub width_m: f32,
    pub height_m: f32,
    pub buildings: Vec<BuildingMeta>,
    pub doors: Vec<DoorMeta>,
    pub stalls: Vec<StallMeta>,
    pub lanterns: Vec<LanternMeta>,
    pub activity_spots: Vec<ActivitySpot>,
    pub beats: Vec<String>,
    pub beat_notes: HashMap<String, String>,
    pub colliders: Option<Vec<ColliderMeta>>,
    #[serde(deserialize_with = "lenient_vec")]
    pub interactables: Vec<InteractableMeta>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct InteractableMeta {
    #[serde(deserialize_with = "lenient_string")]
    pub id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub kind: String,
    #[serde(deserialize_with = "lenient_string")]
    pub label: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub x: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub y: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub radius: f32,
    #[serde(deserialize_with = "lenient_bool")]
    pub used: bool,
    #[serde(deserialize_with = "lenient_string")]
    pub prop: String,
}

impl Default for LayoutMeta {
    fn default() -> Self {
        Self {
            world_id: String::new(),
            zone_id: String::new(),
            zone_type: "town_safe".into(),
            banner: String::new(),
            world_title: String::new(),
            ground_tile: String::new(),
            regions: Vec::new(),
            walls: Vec::new(),
            props: Vec::new(),
            gates: Vec::new(),
            resource_nodes: Vec::new(),
            sub_areas: Vec::new(),
            title: String::new(),
            width_m: 20.0,
            height_m: 20.0,
            buildings: Vec::new(),
            doors: Vec::new(),
            stalls: Vec::new(),
            lanterns: Vec::new(),
            activity_spots: Vec::new(),
            beats: Vec::new(),
            beat_notes: HashMap::new(),
            colliders: None,
            interactables: Vec::new(),
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Events
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct JournalEntry {
    pub id: String,
    pub tick: i64,
    pub kind: String,
    pub title: String,
    pub text: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct TradeWare {
    pub id: String,
    pub name: String,
    pub base_price: i64,
    pub price: i64,
    pub desc: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct TradeOpen {
    pub npc_id: String,
    pub merchant_name: String,
    pub role_title: String,
    pub sprite_key: String,
    #[serde(default)]
    pub portrait_key: String,
    pub price_mult: f32,
    pub wares: Vec<TradeWare>,
    pub tick: i64,
    /// Fence session: `sell` lists the player's stolen goods the fence will buy.
    #[serde(deserialize_with = "lenient_bool")]
    pub black_market: bool,
    #[serde(deserialize_with = "lenient_vec")]
    pub sell: Vec<TradeWare>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Speech {
    pub tick: i64,
    pub npc_id: String,
    pub name: String,
    pub role_title: String,
    pub archetype: String,
    pub sprite_key: String,
    pub style: String,
    pub text: String,
    pub thought: String,
    pub loud: bool,
    pub game_action: GameActionState,
    pub pos: [f32; 2],
    /// NPC-to-NPC chatter / bark (not addressed to Kael).
    #[serde(deserialize_with = "lenient_bool")]
    pub ambient: bool,
    /// Zero-LLM bark (floating bubble only, never the dialogue log).
    #[serde(deserialize_with = "lenient_bool")]
    pub bark: bool,
    /// `casual` | `whisper` | `heated` | `bark` | `shout` (empty = direct speech).
    #[serde(deserialize_with = "lenient_string")]
    pub tone: String,
    #[serde(deserialize_with = "lenient_opt_id")]
    pub partner_id: Option<String>,
    #[serde(deserialize_with = "lenient_opt_id")]
    pub event_id: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct SpeechToken {
    pub npc_id: String,
    pub name: String,
    pub style: String,
    pub delta: String,
    pub text: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Interrupt {
    pub tick: i64,
    pub npc_id: String,
    pub name: String,
    pub reason: String,
    pub truncated: bool,
    pub clipped_text: String,
    pub pos: [f32; 2],
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct AcousticRing {
    pub tick: i64,
    pub x: f32,
    pub y: f32,
    pub radius: f32,
    pub kind: String,
    pub source_id: String,
    pub label: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct DoorStateEvt {
    pub door_id: String,
    pub locked: bool,
    pub is_open: bool,
    pub actor_id: String,
    pub actor_name: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StallStateEvt {
    pub npc_id: String,
    pub stall_id: String,
    pub shuttered: bool,
    pub refused: bool,
    pub name: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Toast {
    pub kind: String,
    pub text: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CameraShake {
    pub intensity: f32,
    pub duration_ms: f32,
}

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(default)]
pub struct TierCounts {
    pub t0: i32,
    pub t1: i32,
    pub t2: i32,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct Telemetry {
    pub tick: i64,
    pub backend: String,
    pub s2_status: String,
    pub s1_backend: String,
    pub s1_ms: f32,
    pub s2_ms: f32,
    pub s2_calls: i64,
    pub vram_mb: f32,
    pub tier_counts: TierCounts,
    pub sim_hz: Option<f32>,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct WorldMeta {
    pub layout: LayoutMeta,
    pub journal: Vec<JournalEntry>,
    /// The content asset manifest (`game/content/assets.json`), re-sent with every zone.
    #[serde(deserialize_with = "lenient_opt")]
    pub assets: Option<nameless_engine::content::AssetManifest>,
    /// `init` | `zone_change` | `reset`.
    #[serde(default)]
    pub reason: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct JournalEntryEvt {
    pub entry: JournalEntry,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct CombatEvent {
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
    /// `slash`, `heavy_cleave`, `hit`, `parry`, `block`, `dodge`, `stagger`, `ko`, `heal`, `miss`, ...
    #[serde(deserialize_with = "lenient_string")]
    pub kind: String,
    #[serde(deserialize_with = "lenient_string")]
    pub attacker_id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub target_id: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub x: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub y: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub yaw: f32,
    #[serde(deserialize_with = "lenient_f32")]
    pub damage: f32,
    #[serde(deserialize_with = "lenient_i32")]
    pub combo: i32,
    #[serde(deserialize_with = "lenient_string")]
    pub label: String,
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StoryBranchEvt {
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
    #[serde(deserialize_with = "lenient_string")]
    pub branch: String,
    #[serde(deserialize_with = "lenient_string")]
    pub title: String,
    #[serde(deserialize_with = "lenient_string")]
    pub decided_by: String,
    #[serde(deserialize_with = "lenient_string")]
    pub reason: String,
    #[serde(deserialize_with = "lenient_opt")]
    pub ending: Option<StoryEnding>,
}

/// `world_event`: an ambient world encounter started / updated / resolved / was interrupted.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct WorldEventEvt {
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
    #[serde(deserialize_with = "lenient_string")]
    pub event_id: String,
    #[serde(deserialize_with = "lenient_i64")]
    pub seq: i64,
    #[serde(deserialize_with = "lenient_string")]
    pub title: String,
    #[serde(deserialize_with = "lenient_string")]
    pub phase: String,
    #[serde(deserialize_with = "lenient_pos")]
    pub pos: [f32; 2],
    #[serde(deserialize_with = "lenient_strings")]
    pub participants: Vec<String>,
    #[serde(deserialize_with = "lenient_string")]
    pub summary: String,
}

/// `heat_event`: a law / wanted transition, carrying a full heat snapshot plus details.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct HeatEventEvt {
    /// `crime` | `reported` | `heat_up` | `spotted` | `searching` | `stand_down` | `standoff` |
    /// `curfew_hail` | `curfew_resolved` | `surrender` | `witness_bribed` | `witness_defused` |
    /// `witness_intimidated` | `witnesses_gone`.
    #[serde(deserialize_with = "lenient_string")]
    pub kind: String,
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
    #[serde(deserialize_with = "lenient_i32")]
    pub level: i32,
    #[serde(deserialize_with = "lenient_string")]
    pub state: String,
    #[serde(deserialize_with = "lenient_i64")]
    pub bounty: i64,
    #[serde(deserialize_with = "lenient_string")]
    pub crime: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub search_progress: f32,
    #[serde(deserialize_with = "lenient_i32")]
    pub witness_count: i32,
    #[serde(deserialize_with = "lenient_point")]
    pub lkp: Option<[f32; 2]>,
    /// Standoff stage 0..3.
    #[serde(deserialize_with = "lenient_i32")]
    pub stage: i32,
    #[serde(deserialize_with = "lenient_string")]
    pub guard: String,
    #[serde(deserialize_with = "lenient_string")]
    pub witness: String,
    #[serde(deserialize_with = "lenient_string")]
    pub how: String,
    #[serde(deserialize_with = "lenient_i64")]
    pub paid: i64,
}

impl HeatEventEvt {
    pub fn heat(&self) -> HeatState {
        HeatState {
            level: self.level,
            state: self.state.clone(),
            bounty: self.bounty,
            crime: self.crime.clone(),
            search_progress: self.search_progress,
            witness_count: self.witness_count,
            lkp: self.lkp,
        }
    }
}

/// `lantern_lit`: a town lantern was lit.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct LanternLitEvt {
    #[serde(deserialize_with = "lenient_string")]
    pub lantern_id: String,
    #[serde(deserialize_with = "lenient_string")]
    pub by: String,
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
}

/// `clock`: the world clock crossed into a new beat.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct ClockEvt {
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
    #[serde(deserialize_with = "lenient_string")]
    pub beat: String,
    #[serde(deserialize_with = "lenient_string")]
    pub source: String,
    #[serde(deserialize_with = "lenient_string")]
    pub hhmm: String,
    #[serde(deserialize_with = "lenient_f32")]
    pub minutes: f32,
    #[serde(deserialize_with = "lenient_string")]
    pub label: String,
}

/// `npc_reaction`: a physical reaction (e.g. Kael barged into someone).
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct NpcReactionEvt {
    #[serde(deserialize_with = "lenient_string")]
    pub kind: String,
    #[serde(deserialize_with = "lenient_string")]
    pub npc_id: String,
    #[serde(deserialize_with = "lenient_i32")]
    pub count: i32,
    #[serde(deserialize_with = "lenient_pos")]
    pub pos: [f32; 2],
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
}

/// `social_verb`: the engine accepted one of Kael's social verbs.
#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct SocialVerbEvt {
    #[serde(deserialize_with = "lenient_string")]
    pub verb: String,
    #[serde(deserialize_with = "lenient_string")]
    pub target_npc_id: String,
    #[serde(deserialize_with = "lenient_i32")]
    pub rung: i32,
    #[serde(deserialize_with = "lenient_i64")]
    pub tick: i64,
}

/// Every message the engine can push, discriminated by the JSON `"type"` field.
#[derive(Debug, Clone, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ServerMsg {
    WorldMeta(WorldMeta),
    State(Box<WorldStateFrame>),
    Speech(Speech),
    SpeechToken(SpeechToken),
    Interrupt(Interrupt),
    AcousticRing(AcousticRing),
    TradeOpen(TradeOpen),
    DoorState(DoorStateEvt),
    StallState(StallStateEvt),
    JournalEntry(JournalEntryEvt),
    Toast(Toast),
    CameraShake(CameraShake),
    Telemetry(Telemetry),
    CombatEvent(CombatEvent),
    StoryBranch(StoryBranchEvt),
    WorldEvent(WorldEventEvt),
    HeatEvent(HeatEventEvt),
    LanternLit(LanternLitEvt),
    Clock(ClockEvt),
    NpcReaction(NpcReactionEvt),
    SocialVerb(SocialVerbEvt),
    NpcIcon(NpcIconEvt),
    RpgModal(RpgModalEvt),
    ActionResult(ActionResultEvt),
    ZoneChange(ZoneChangeEvt),
    #[serde(other)]
    Unknown,
}

/// What the engine I/O threads deliver to the Bevy world.
#[derive(Debug, Clone)]
pub enum NetEvent {
    Connected,
    Disconnected(String),
    /// A parsed engine message plus the local monotonic receive stamp (ms since client start).
    Msg {
        msg: ServerMsg,
        recv_ms: f64,
    },
}

// ---------------------------------------------------------------------------------------------
// Outbound commands
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Serialize)]
pub struct MoveCmd {
    #[serde(rename = "type")]
    pub kind: &'static str,
    pub dx: f32,
    pub dy: f32,
    pub sprint: bool,
    pub seq: u64,
    /// Client-predicted position / facing (validated server-side). Omitted before the predictor
    /// is initialised so the engine keeps integrating dx/dy itself.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub x: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub y: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub yaw: Option<f32>,
}

/// `move` command. `pose` = `(x, y, yaw)` of the locally predicted Kael at this `seq`.
pub fn cmd_move(dx: f32, dy: f32, sprint: bool, seq: u64, pose: Option<(f32, f32, f32)>) -> String {
    serde_json::to_string(&MoveCmd {
        kind: "move",
        dx,
        dy,
        sprint,
        seq,
        x: pose.map(|p| p.0),
        y: pose.map(|p| p.1),
        yaw: pose.map(|p| p.2),
    })
    .unwrap_or_default()
}

pub fn cmd_interact(npc_id: Option<&str>) -> String {
    json!({"type": "interact", "npc_id": npc_id}).to_string()
}

pub fn cmd_chat(text: &str, target_npc_id: Option<&str>) -> String {
    json!({"type": "chat", "text": text, "target_npc_id": target_npc_id}).to_string()
}

pub fn cmd_action(kind: &str, target_npc_id: Option<&str>) -> String {
    json!({"type": "action", "kind": kind, "target_npc_id": target_npc_id}).to_string()
}

pub fn cmd_shift_beat() -> String {
    json!({"type": "shift_beat"}).to_string()
}

pub fn cmd_buy_item(npc_id: &str, item_id: &str) -> String {
    json!({"type": "buy_item", "npc_id": npc_id, "item_id": item_id}).to_string()
}

pub fn cmd_reset_world() -> String {
    json!({"type": "reset_world"}).to_string()
}

/// `kind` = `light` | `heavy`. `yaw` = aim direction (radians, world frame).
pub fn cmd_attack(kind: &str, yaw: Option<f32>, target_npc_id: Option<&str>) -> String {
    json!({"type": "attack", "kind": kind, "yaw": yaw, "target_npc_id": target_npc_id}).to_string()
}

pub fn cmd_dodge(dx: f32, dy: f32) -> String {
    json!({"type": "dodge", "dx": dx, "dy": dy}).to_string()
}

pub fn cmd_block(active: bool) -> String {
    json!({"type": "block", "active": active}).to_string()
}

pub fn cmd_use_item(item_id: &str, target_npc_id: Option<&str>) -> String {
    json!({"type": "use_item", "item_id": item_id, "target_npc_id": target_npc_id}).to_string()
}

pub fn cmd_give_item(item_id: &str, target_npc_id: Option<&str>) -> String {
    json!({"type": "give_item", "item_id": item_id, "target_npc_id": target_npc_id}).to_string()
}

pub fn cmd_pickup(pickup_id: Option<&str>) -> String {
    json!({"type": "pickup", "pickup_id": pickup_id}).to_string()
}

pub fn cmd_interact_world(interactable_id: Option<&str>) -> String {
    json!({"type": "interact_world", "interactable_id": interactable_id}).to_string()
}

pub fn cmd_respawn() -> String {
    json!({"type": "respawn"}).to_string()
}

/// Social verb: `greet` | `antagonize` | `defuse` | `inquire` | `pay`.
pub fn cmd_social(verb: &str, target_npc_id: Option<&str>) -> String {
    json!({"type": "social", "verb": verb, "target_npc_id": target_npc_id}).to_string()
}

/// Yield to the Watch (pays the fine / bounty when Kael can afford it).
pub fn cmd_surrender() -> String {
    json!({"type": "surrender"}).to_string()
}

/// Notify the engine while Kael is actively typing a chat message so the NPC stays planted and attentive.
pub fn cmd_typing(active: bool, target_npc_id: Option<&str>) -> String {
    json!({"type": "typing", "active": active, "target_npc_id": target_npc_id}).to_string()
}

/// Bare RPG command (`steal`, `sleep`, `travel`, `search`, `survival_menu`, `camp_menu`, `tavern_menu`).
pub fn cmd_rpg(kind: &str, target_npc_id: Option<&str>) -> String {
    json!({"type": kind, "target_npc_id": target_npc_id}).to_string()
}

/// Answer the engine's current RPG modal.
pub fn cmd_rpg_option(modal_id: u64, option: &str) -> String {
    json!({"type": "rpg_option", "modal_id": modal_id, "option": option}).to_string()
}

pub fn cmd_sell_item(npc_id: &str, item_id: &str) -> String {
    json!({"type": "sell_item", "npc_id": npc_id, "item_id": item_id}).to_string()
}

/// Open the nearest (or named) merchant's shop.
pub fn cmd_trade(target_npc_id: Option<&str>) -> String {
    json!({"type": "trade", "target_npc_id": target_npc_id}).to_string()
}

/// Strip `*narration*` / `[stage directions]` from NPC speech (defence in depth; the engine
/// already sanitizes). Returns `None` when nothing speakable remains.
pub fn strip_stage_directions(raw: &str) -> Option<String> {
    let mut out = String::with_capacity(raw.len());
    let mut close: Option<char> = None;
    for ch in raw.chars() {
        match close {
            Some(c) if ch == c => close = None,
            Some(_) => {}
            None if ch == '*' => close = Some('*'),
            None if ch == '[' => close = Some(']'),
            None => out.push(ch),
        }
    }
    let s = out.split_whitespace().collect::<Vec<_>>().join(" ");
    s.chars().any(|c| c.is_alphanumeric()).then_some(s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rpg_frame_modal_and_new_messages_parse() {
        let parse = |s: &str| serde_json::from_str::<ServerMsg>(s).unwrap();
        let f = r#"{"type":"state","tick":5,"rpg":{"zone":"wilderness","day":2,"survival":{"hunger":40,"thirst":"bad"},
            "reputation":{"wanted_level":2,"bounty":60},"conversation":{"npc_id":"oak_m_hilda","name":"Hilde","awaiting_reply":true},
            "wilds":{"size":[46,26],"player":[3,4],"monsters":[{"id":"m1","kind":"wolf","pos":[9,9]}],"tent":null,"campfire":[4,5],"traps":[]},
            "modal":{"modal_id":3,"kind":"fine","title":"Fine","options":[{"id":"pay","label":"Pay 10","enabled":true}]}}}"#;
        match parse(f) {
            ServerMsg::State(s) => {
                assert!(s.rpg.in_wilds());
                assert_eq!(s.rpg.survival.hunger, 40.0);
                assert_eq!(s.rpg.reputation.wanted_level, 2);
                assert!(s.rpg.conversation.as_ref().unwrap().awaiting_reply);
                let w = s.rpg.wilds.as_ref().unwrap();
                assert_eq!(w.monsters.len(), 1);
                assert_eq!(w.campfire, Some([4.0, 5.0]));
                assert_eq!(s.rpg.modal.as_ref().unwrap().options[0].id, "pay");
            }
            other => panic!("{other:?}"),
        }
        assert!(matches!(parse(r#"{"type":"npc_icon","npc_id":"a","icon":"whisper"}"#), ServerMsg::NpcIcon(_)));
        assert!(matches!(parse(r#"{"type":"rpg_modal","modal":null}"#), ServerMsg::RpgModal(RpgModalEvt { modal: None })));
        assert!(matches!(parse(r#"{"type":"action_result","npc_id":"a","cmd":"open_trade","text":"you opened trade (0.85x)"}"#), ServerMsg::ActionResult(_)));
        match parse(r#"{"type":"trade_open","npc_id":"oak_m_tilda","black_market":true,"sell":[{"id":"silver_locket","price":12}]}"#) {
            ServerMsg::TradeOpen(t) => assert!(t.black_market && t.sell.len() == 1),
            other => panic!("{other:?}"),
        }
        assert_eq!(strip_stage_directions("*sighs* Fine. [nods] Three silver.").as_deref(), Some("Fine. Three silver."));
        assert_eq!(strip_stage_directions("*low whispers*"), None);
    }

    #[test]
    fn parses_state_and_unknown() {
        let s = r#"{"type":"state","tick":5,"beat":"calm","player":{"x":1.0,"y":2.0,"focused_npc_id":null},
                    "npcs":[{"id":"a","pos":[1,2],"vel":[0,0],"lkp":null,"extra":1}],"weird":3}"#;
        match serde_json::from_str::<ServerMsg>(s).unwrap() {
            ServerMsg::State(f) => {
                assert_eq!(f.tick, 5);
                assert_eq!(f.npcs[0].id, "a");
            }
            other => panic!("unexpected {other:?}"),
        }
        let u = r#"{"type":"something_new","x":1}"#;
        assert!(matches!(
            serde_json::from_str::<ServerMsg>(u).unwrap(),
            ServerMsg::Unknown
        ));
        let t = r#"{"type":"toast","kind":"coin","text":"hi"}"#;
        assert!(matches!(
            serde_json::from_str::<ServerMsg>(t).unwrap(),
            ServerMsg::Toast(_)
        ));
    }

    #[test]
    fn move_cmd_json() {
        let s = cmd_move(1.0, 0.0, true, 7, None);
        assert!(s.contains("\"type\":\"move\""));
        assert!(s.contains("\"seq\":7"));
        assert!(!s.contains("\"x\""));
        let v: serde_json::Value =
            serde_json::from_str(&cmd_move(0.0, 1.0, false, 8, Some((3.5, 4.25, 1.5)))).unwrap();
        assert_eq!(v["x"], 3.5);
        assert_eq!(v["y"], 4.25);
        assert_eq!(v["yaw"], 1.5);
        assert_eq!(v["seq"], 8);
    }

    #[test]
    fn parses_combat_story_state_and_degrades_gracefully() {
        let s = r#"{"type":"state","tick":9,"player":{"x":3,"y":4,"hp":62.5,"max_hp":120,"stamina":40,
            "max_stamina":100,"combat_state":"attacking","combo_step":2,"dodging":true,"blocking":false,
            "invulnerable":true,"downed":false,"equipped_weapon":"worn_sword",
            "items":[{"id":"worn_sword","name":"Worn Arming Sword","kind":"weapon","qty":1,"icon":"items/worn_sword.png",
                      "equipped":true,"damage":14},
                     {"id":"trail_bread","name":"Trail Bread","kind":"consumable","qty":2,"icon":"trail_bread","heal_hp":25}],
            "quickbar":["trail_bread","","guild_badge"],"buffs":[{"id":"swift","label":"Battle Rhythm","remaining_s":14.2}]},
            "npcs":[{"id":"oak_g_rowan","hp":80,"max_hp":110,"combat_state":"staggered","hostile":true,
                     "attack_telegraph":0.6,"portrait_key":"village_guard","goal":"hold the east gate","allegiance":"village_watch"}],
            "pickups":[{"id":"p1","item_id":"","name":"Silver pouch","icon":"coin_pouch","silver":7,"x":5,"y":6}],
            "interactables":[{"id":"oak_notice_board","kind":"notice_board","label":"Notice board","x":16,"y":15}],
            "story":{"act":2,"branch":"ch2_oakwood","branch_title":"Oakwood Village",
                     "objectives":[{"id":"o1","text":"Talk to someone in Oakwood Village","done":true}],
                     "factions":{"watch":12,"guild":-5},"flags":["guild_registered"],
                     "ending":{"id":"e1","title":"The Eastern Road","decided_by":["oak_m_hilda","oak_g_rowan"]}}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        let p = &f.player;
        assert_eq!((p.hp, p.max_hp, p.stamina, p.combo_step), (62.5, 120.0, 40.0, 2));
        assert!(p.dodging && p.invulnerable && !p.downed);
        assert_eq!(p.weapon().unwrap().damage, 14);
        assert_eq!(p.items[0].icon_key(), "worn_sword");
        assert_eq!(p.quick_item(0).unwrap().heal_hp, 25);
        assert!(p.quick_item(1).is_none() && p.quick_item(2).is_none() && p.quick_item(3).is_none());
        assert_eq!(p.first_consumable().unwrap().id, "trail_bread");
        assert_eq!(p.buffs[0].label, "Battle Rhythm");
        let n = &f.npcs[0];
        assert!(n.hostile && n.is_staggered() && !n.downed);
        assert!((n.hp_frac() - 80.0 / 110.0).abs() < 1e-6);
        assert_eq!(n.portrait_key, "village_guard");
        assert_eq!(f.pickups[0].silver, 7);
        assert!(f.interactables[0].available && !f.interactables[0].used);
        assert_eq!(f.story.branch_title, "Oakwood Village");
        assert_eq!(f.story.factions.watch, 12);
        assert_eq!(f.story.factions.dockers, 0);
        assert!(f.story.objectives[0].done);
        assert_eq!(f.story.ending.as_ref().unwrap().decided_by, vec!["oak_m_hilda", "oak_g_rowan"]);

        // A pre-combat engine frame: vitals default to healthy, no story, no NPC HP bar.
        let old = r#"{"type":"state","tick":1,"player":{"x":1,"y":1},"npcs":[{"id":"a"}]}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(old).unwrap() else {
            panic!("not a state frame")
        };
        assert_eq!((f.player.hp, f.player.max_hp), (100.0, 100.0));
        assert!(f.player.stamina_ok(20.0) && f.player.weapon().is_none());
        assert_eq!(f.npcs[0].hp_frac(), 1.0);
        assert!(f.story.ending.is_none() && f.pickups.is_empty());
    }

    #[test]
    fn parses_combat_and_story_events_and_layout_interactables() {
        let c = r#"{"type":"combat_event","tick":3,"kind":"hit","attacker_id":"player","target_id":"oak_g_rowan",
                    "x":4.5,"y":6,"yaw":1.2,"damage":16,"combo":3,"label":"STAGGERED"}"#;
        match serde_json::from_str::<ServerMsg>(c).unwrap() {
            ServerMsg::CombatEvent(e) => {
                assert_eq!((e.kind.as_str(), e.target_id.as_str(), e.combo), ("hit", "oak_g_rowan", 3));
                assert_eq!(e.damage, 16.0);
            }
            other => panic!("unexpected {other:?}"),
        }
        let b = r#"{"type":"story_branch","tick":7,"branch":"ch2_oakwood","title":"Oakwood Village",
                    "decided_by":"oak_m_hilda","reason":"heard the east road rumor","ending":null}"#;
        match serde_json::from_str::<ServerMsg>(b).unwrap() {
            ServerMsg::StoryBranch(e) => {
                assert_eq!(e.decided_by, "oak_m_hilda");
                assert!(e.ending.is_none());
            }
            other => panic!("unexpected {other:?}"),
        }
        let m = r#"{"type":"world_meta","layout":{"interactables":[{"id":"oak_notice_board","kind":"notice_board",
                    "label":"Notice board","x":9,"y":10,"radius":1.5}]},"journal":[]}"#;
        match serde_json::from_str::<ServerMsg>(m).unwrap() {
            ServerMsg::WorldMeta(w) => assert_eq!(w.layout.interactables[0].radius, 1.5),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn combat_and_item_cmds_json() {
        let v = |s: String| serde_json::from_str::<serde_json::Value>(&s).unwrap();
        let a = v(cmd_attack("light", Some(0.5), Some("oak_g_rowan")));
        assert_eq!((a["type"].as_str(), a["kind"].as_str()), (Some("attack"), Some("light")));
        assert_eq!(a["yaw"], 0.5);
        assert_eq!(a["target_npc_id"], "oak_g_rowan");
        let h = v(cmd_attack("heavy", None, None));
        assert!(h["yaw"].is_null() && h["target_npc_id"].is_null());
        let d = v(cmd_dodge(1.0, -1.0));
        assert_eq!((d["type"].as_str(), d["dx"].as_f64(), d["dy"].as_f64()), (Some("dodge"), Some(1.0), Some(-1.0)));
        assert_eq!(v(cmd_block(true))["active"], true);
        assert_eq!(v(cmd_block(false))["type"], "block");
        let u = v(cmd_use_item("trail_bread", None));
        assert_eq!((u["type"].as_str(), u["item_id"].as_str()), (Some("use_item"), Some("trail_bread")));
        let g = v(cmd_give_item("forged_tally", Some("oak_m_hilda")));
        assert_eq!((g["type"].as_str(), g["target_npc_id"].as_str()), (Some("give_item"), Some("oak_m_hilda")));
        assert_eq!(v(cmd_pickup(Some("p1")))["pickup_id"], "p1");
        assert!(v(cmd_pickup(None))["pickup_id"].is_null());
        assert_eq!(v(cmd_interact_world(Some("oak_notice_board")))["type"], "interact_world");
        assert_eq!(v(cmd_respawn()), serde_json::json!({"type": "respawn"}));
    }

    #[test]
    fn tolerates_shape_drift_in_combat_and_story_fields() {
        // null branch, bare-string objectives, numbers-as-strings, float qty, null lists, a broken
        // item entry and an unknown ending shape: the frame must still parse with sane values.
        let s = r#"{"type":"state","tick":4,"player":{"x":1,"y":2,"hp":"55","stamina":null,"combo_step":2.0,
              "items":[{"id":"trail_bread","qty":2.0,"heal_hp":"35","kind":"consumable"},
                       {"id":"worn_sword","kind":"weapon","damage":14,"equipped":1}, 7],
              "quickbar":["trail_bread",null],"buffs":null},
            "npcs":[{"id":"a","hp":null,"hostile":"true","portrait_key":null}],
            "pickups":null,
            "interactables":[{"id":"oak_notice_board","kind":"notice_board","x":10.6,"y":10.3,"used":false,
                              "prompt":"Read the notice board","requires_open_door":null}],
            "story":{"act":1,"act_title":"The Wanderer","branch":null,"branch_title":"",
                     "objectives":["Reach Oakwood Village","Ask about the guild to the east"],
                     "flags":["guild_registered"],"endings":[],"ending":{"id":"e","decided_by":"oak_m_hilda"}}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        let p = &f.player;
        assert_eq!((p.hp, p.stamina, p.combo_step), (55.0, 0.0, 2));
        assert_eq!(p.items.len(), 2);
        assert_eq!((p.items[0].qty, p.items[0].heal_hp), (2, 35));
        assert!(p.items[1].equipped && p.weapon().is_some());
        assert_eq!(p.quickbar, vec!["trail_bread".to_string(), String::new()]);
        assert!(p.buffs.is_empty());
        assert!(f.npcs[0].hostile && f.npcs[0].portrait_key.is_empty());
        assert!(f.pickups.is_empty());
        let it = &f.interactables[0];
        assert!(it.available && it.prompt.starts_with("Read"));
        assert!(f.story.branch.is_empty());
        assert_eq!(f.story.objectives.len(), 2);
        assert_eq!(f.story.objectives[1].text, "Ask about the guild to the east");
        assert!(!f.story.objectives[0].done);
        assert_eq!(f.story.ending.as_ref().unwrap().decided_by, vec!["oak_m_hilda"]);
        // A completely wrong story shape degrades to an empty story, not a lost frame.
        let bad = r#"{"type":"state","tick":5,"story":"chapter two","pickups":{"x":1}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(bad).unwrap() else {
            panic!("not a state frame")
        };
        assert_eq!(f.tick, 5);
        assert!(f.story.objectives.is_empty() && f.pickups.is_empty());
    }

    #[test]
    fn parses_live_engine_state_capture() {
        // Captured shape of the in-progress backend's state frame (trimmed).
        let s = r#"{"type":"state","tick":12,"beat":"rain","time_of_day":"17:42",
            "player":{"x":10.0,"y":9.5,"vx":0.0,"vy":0.0,"yaw":1.414,"silver":24,"armed":false,"inventory":[],
              "items":[{"id":"worn_sword","name":"Worn Arming Sword","kind":"weapon","icon":"worn_sword","desc":"A plain sword with a nicked edge.",
                        "qty":1,"damage":14,"reach":1.55,"stagger":0.35,"stamina_cost":12,"parry_bonus_s":0.0,"equipped":true}],
              "quickbar":["trail_bread","waterskin"],"focused_npc_id":"oak_m_hilda","seq":0,"hp":100.0,"max_hp":100.0,
              "stamina":100.0,"max_stamina":100.0,"combat_state":"idle","combo_step":0,"dodging":false,"blocking":false,
              "invulnerable":false,"downed":false,"equipped_weapon":"worn_sword","buffs":[]},
            "npcs":[{"id":"oak_m_hilda","portrait_key":"portrait_innkeeper","allegiance":"oakwood_traders","secret":"s","discretion_stance":"wary",
                     "pos":[9.9,11.2],"vel":[0,0],"lkp":null,"goal":"g","hp":80.0,"max_hp":80.0,"combat_state":"idle",
                     "hostile":false,"downed":false,"surrendered":false,"attack_telegraph":0.0}],
            "pickups":[],"interactables":[],
            "story":{"act":1,"act_title":"The Wanderer","branch":null,"branch_title":"","branches_entered":[],
                     "endings":[],"flags":["ch1_wanderer"],"objectives":["Travel the eastern road to Guild Town."],
                     "guards_downed":0,"locals_downed":0}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        assert_eq!(f.npcs.len(), 1);
        assert_eq!(f.player.weapon().unwrap().name, "Worn Arming Sword");
        assert_eq!(f.story.objectives[0].text, "Travel the eastern road to Guild Town.");
    }

    #[test]
    fn parses_world_state_fields() {
        let s = r#"{"type":"state","tick":40,"beat":"dusk","time_of_day":"17:44 · Dusk",
            "clock":"17:44","clock_label":"17:44 · Dusk",
            "heat":{"level":2,"state":"searching","bounty":15,"crime":"Assault","search_progress":0.42,
                    "witness_count":1,"lkp":[12.5,8.25]},
            "active_events":[{"id":"market_quarrel","title":"Market Square Quarrel","phase":"started","pos":[9,10],
                              "participants":["oak_m_silas","oak_m_dorran"],"summary":"Silas argues with Dorran"},
                             {"id":"old","title":"Old","phase":"resolved","pos":null,"participants":null,"summary":""}],
            "lit_lanterns":["lantern_square","lantern_gate"],
            "player":{"x":1,"y":1},
            "npcs":[{"id":"oak_m_hilda","task_label":"Selling bread at the stall","activity_state":"working","mood":"warm",
                     "partner_id":null,"witness_state":"","alert_level":0.1},
                    {"id":"oak_g_rowan","task_label":"Searching for the thief","activity_state":"searching",
                     "mood":"tense","partner_id":"oak_c_bertram","witness_state":"reporting","alert_level":"0.8"}]}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        assert_eq!(f.clock_text(), "17:44 · Dusk");
        assert_eq!(f.heat.state, "searching");
        assert_eq!((f.heat.level, f.heat.bounty, f.heat.witness_count), (2, 15, 1));
        assert!((f.heat.search_progress - 0.42).abs() < 1e-6);
        assert_eq!(f.heat.lkp, Some([12.5, 8.25]));
        assert!(f.heat.visible() && f.heat.wanted() && !f.heat.is_clear());
        assert_eq!(f.active_events.len(), 2);
        assert_eq!(f.live_events().count(), 1);
        assert_eq!(f.active_events[1].pos, [0.0, 0.0]);
        assert!(f.active_events[1].participants.is_empty());
        assert_eq!(f.lit_lanterns, vec!["lantern_square", "lantern_gate"]);
        let (a, b) = (&f.npcs[0], &f.npcs[1]);
        assert_eq!((a.task_label.as_str(), a.activity_state.as_str(), a.mood.as_str()), ("Selling bread at the stall", "working", "warm"));
        assert!(a.partner_id.is_none() && a.is_working() && !a.suspicious() && !a.alarmed());
        assert_eq!(b.partner_id.as_deref(), Some("oak_c_bertram"));
        assert!(b.is_witness_reporting() && b.alarmed() && !b.suspicious());
        assert!((b.alert_level - 0.8).abs() < 1e-6);
    }

    #[test]
    fn world_fields_default_and_degrade() {
        // Old engine frame: no heat / events / lanterns / living NPC fields.
        let old = r#"{"type":"state","tick":1,"time_of_day":"17:40","player":{"x":1,"y":1},"npcs":[{"id":"a"}]}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(old).unwrap() else {
            panic!("not a state frame")
        };
        assert_eq!(f.clock_text(), "17:40");
        assert!(f.heat.is_clear() && !f.heat.visible() && f.heat.lkp.is_none());
        assert!(f.active_events.is_empty() && f.lit_lanterns.is_empty() && !f.shakedown_active());
        let n = &f.npcs[0];
        assert!(n.task_label.is_empty() && n.partner_id.is_none() && n.alert_level == 0.0);
        assert_eq!(n.relationship_label(), "Neutral");
        // Garbage shapes everywhere still parse.
        let bad = r#"{"type":"state","tick":2,"heat":"hot","active_events":{"x":1},"lit_lanterns":[1,null],
                      "clock_label":null,"npcs":[{"id":"b","partner_id":"","alert_level":null,"mood":7,
                      "activity_state":"searching"}]}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(bad).unwrap() else {
            panic!("not a state frame")
        };
        assert!(f.heat.is_clear() && f.active_events.is_empty());
        assert_eq!(f.lit_lanterns, vec!["1".to_string(), String::new()]);
        assert_eq!(f.clock_text(), "--:--");
        let n = &f.npcs[0];
        assert!(n.partner_id.is_none() && n.mood == "7" && n.suspicious());
        // Shakedown detection + live-phase filter.
        let sk = r#"{"type":"state","active_events":[{"id":"silas_shakedown","phase":"updated"}]}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(sk).unwrap() else {
            panic!("not a state frame")
        };
        assert!(f.shakedown_active());
    }

    #[test]
    fn parses_world_messages() {
        let parse = |s: &str| serde_json::from_str::<ServerMsg>(s).unwrap();
        match parse(r#"{"type":"world_event","tick":90,"event_id":"silas_shakedown","seq":3,"title":"Silas's Shakedown",
                        "phase":"started","pos":[11.5,9],"participants":["oak_m_silas","oak_m_hilda"],"summary":"Silas leans on Hilde","extra":1}"#) {
            ServerMsg::WorldEvent(e) => {
                assert_eq!((e.event_id.as_str(), e.phase.as_str(), e.seq), ("silas_shakedown", "started", 3));
                assert_eq!(e.pos, [11.5, 9.0]);
                assert_eq!(e.participants.len(), 2);
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"heat_event","kind":"standoff","tick":5,"level":1,"state":"wanted","bounty":"10",
                        "crime":"Drawn blade","search_progress":0,"witness_count":0,"lkp":null,"guard":"oak_g_rowan","stage":2,
                        "guards":["a","b"],"deadline":99}"#) {
            ServerMsg::HeatEvent(h) => {
                assert_eq!((h.kind.as_str(), h.stage, h.bounty), ("standoff", 2, 10));
                assert_eq!(h.guard, "oak_g_rowan");
                let heat = h.heat();
                assert!(heat.wanted() && heat.lkp.is_none());
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"heat_event","kind":"witnesses_gone"}"#) {
            ServerMsg::HeatEvent(h) => assert!(h.heat().is_clear()),
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"lantern_lit","lantern_id":"lantern_plaza","by":"oak_c_bertram","tick":12}"#) {
            ServerMsg::LanternLit(l) => assert_eq!((l.lantern_id.as_str(), l.by.as_str()), ("lantern_plaza", "oak_c_bertram")),
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"clock","tick":3,"beat":"dusk","source":"clock","hhmm":"18:05","minutes":1085.5,"label":"18:05 - Dusk"}"#) {
            ServerMsg::Clock(c) => {
                assert_eq!((c.beat.as_str(), c.hhmm.as_str()), ("dusk", "18:05"));
                assert!((c.minutes - 1085.5).abs() < 1e-3);
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"npc_reaction","kind":"bump","npc_id":"oak_m_hilda","tick":4,"count":2,"pos":[3,4]}"#) {
            ServerMsg::NpcReaction(r) => assert_eq!((r.kind.as_str(), r.count, r.pos), ("bump", 2, [3.0, 4.0])),
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"social_verb","verb":"antagonize","target_npc_id":"oak_g_rowan","tick":8,"rung":2}"#) {
            ServerMsg::SocialVerb(v) => assert_eq!((v.verb.as_str(), v.target_npc_id.as_str(), v.rung), ("antagonize", "oak_g_rowan", 2)),
            other => panic!("unexpected {other:?}"),
        }
        // Ambient speech carries tone / partner / event; direct speech defaults to not ambient.
        match parse(r#"{"type":"speech","npc_id":"oak_c_bertram","name":"Bertram","text":"Keep your voice down.","ambient":true,
                        "tone":"whisper","partner_id":"oak_c_wren","event_id":null,"pos":[1,2],"loud":false}"#) {
            ServerMsg::Speech(sp) => {
                assert!(sp.ambient);
                assert_eq!(sp.tone, "whisper");
                assert_eq!(sp.partner_id.as_deref(), Some("oak_c_wren"));
                assert!(sp.event_id.is_none());
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"speech","npc_id":"a","text":"hi"}"#) {
            ServerMsg::Speech(sp) => assert!(!sp.ambient && sp.tone.is_empty() && sp.partner_id.is_none()),
            other => panic!("unexpected {other:?}"),
        }
        // Wrong shapes inside the new messages never fail parsing.
        assert!(matches!(parse(r#"{"type":"world_event","pos":"here","participants":"x","seq":null}"#), ServerMsg::WorldEvent(_)));
        assert!(matches!(parse(r#"{"type":"npc_reaction","pos":[1],"count":"many"}"#), ServerMsg::NpcReaction(_)));
    }

    #[test]
    fn parses_guild_tracker_gate_and_zone_change() {
        let parse = |s: &str| serde_json::from_str::<ServerMsg>(s).unwrap();
        let s = r#"{"type":"state","tick":12,"rpg":{
            "zone":"town_safe","zone_id":"guild_town","zone_name":"Guild Town","night":false,
            "guild":{"registered":true,"familiarity":3,"rank":"new member","completed":1,"tracker_visible":true,"in_hall":true,
              "board":[{"id":"hunt_wolves","type":"hunting","title":"Wolves by the East Fields","desc":"Cull two wolves.","danger":"medium","reward":22,"giver":"Finn Ashby","objective":"kill_monster","qty":2}],
              "active":[{"id":"gather_moonleaf","type":"gathering","title":"Moonleaf for the Healer","progress":2,"required":3,"status":"active","hours_left":null},
                        {"id":"ruin_relic","type":"ruin_expedition","title":"Recover a Ruin Relic","progress":1,"required":1,"status":"ready","hours_left":null}]},
            "gate_here":{"id":"west_gate","label":"West Gate","to_zone":"wilderness"}}}"#;
        match parse(s) {
            ServerMsg::State(f) => {
                assert_eq!(f.rpg.zone_name, "Guild Town");
                assert!(f.rpg.guild.registered && f.rpg.guild.tracker_visible && f.rpg.guild.in_hall);
                assert_eq!(f.rpg.guild.board[0].objective, "kill_monster");
                assert_eq!((f.rpg.guild.board[0].qty, f.rpg.guild.board[0].giver.as_str()), (2, "Finn Ashby"));
                assert_eq!(f.rpg.guild.active[1].status, "ready");
                let g = f.rpg.gate_here.as_ref().expect("gate");
                assert_eq!((g.id.as_str(), g.label.as_str(), g.to_zone.as_str()), ("west_gate", "West Gate", "wilderness"));
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"zone_change","zone":"wilderness","zone_id":"wilderness","name":"The Wilds","banner":"WILDERNESS","x":2.6,"y":12.5}"#) {
            ServerMsg::ZoneChange(z) => {
                assert_eq!((z.zone.as_str(), z.zone_id.as_str(), z.name.as_str(), z.banner.as_str()), ("wilderness", "wilderness", "The Wilds", "WILDERNESS"));
                assert!((z.x - 2.6).abs() < 1e-6 && (z.y - 12.5).abs() < 1e-6);
            }
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn social_and_surrender_cmds_json() {
        let v = |s: String| serde_json::from_str::<serde_json::Value>(&s).unwrap();
        for verb in ["greet", "antagonize", "defuse", "inquire", "pay"] {
            let c = v(cmd_social(verb, Some("oak_g_rowan")));
            assert_eq!((c["type"].as_str(), c["verb"].as_str(), c["target_npc_id"].as_str()), (Some("social"), Some(verb), Some("oak_g_rowan")));
        }
        assert!(v(cmd_social("greet", None))["target_npc_id"].is_null());
        assert_eq!(v(cmd_surrender()), serde_json::json!({"type": "surrender"}));
    }

    #[test]
    fn trade_open_parses_nine_wares_portrait_and_sell_list() {
        let wares: Vec<String> = (0..9)
            .map(|i| format!(r#"{{"id":"ware_{i}","name":"Ware {i}","base_price":{},"price":{},"desc":"d"}}"#, 10 + i, 12 + i))
            .collect();
        let s = format!(
            r#"{{"type":"trade_open","npc_id":"oak_m_tilda","merchant_name":"Tilda","role_title":"Merchant",
                "sprite_key":"merchant","portrait_key":"portrait_tilda","price_mult":1.1,"wares":[{}],
                "sell":[{{"id":"wolf_pelt","name":"Wolf Pelt","price":8}},{{"id":"herb","name":"Herb","price":2}}],
                "black_market":false,"tick":3}}"#,
            wares.join(",")
        );
        let ServerMsg::TradeOpen(t) = serde_json::from_str::<ServerMsg>(&s).unwrap() else {
            panic!("not trade_open")
        };
        assert_eq!(t.wares.len(), 9);
        assert_eq!(t.wares[8].id, "ware_8");
        assert_eq!(t.wares[8].price, 20);
        assert_eq!(t.portrait_key, "portrait_tilda");
        assert_eq!(t.sprite_key, "merchant");
        assert!(!t.black_market);
        assert_eq!(t.sell.len(), 2);
        assert_eq!(t.sell[0].id, "wolf_pelt");
        // portrait_key is optional on the wire.
        let ServerMsg::TradeOpen(t2) =
            serde_json::from_str::<ServerMsg>(r#"{"type":"trade_open","npc_id":"x","sprite_key":"merchant"}"#).unwrap()
        else {
            panic!("not trade_open")
        };
        assert!(t2.portrait_key.is_empty() && t2.wares.is_empty() && t2.sell.is_empty());
        let v: serde_json::Value = serde_json::from_str(&cmd_trade(Some("oak_m_tilda"))).unwrap();
        assert_eq!(v, serde_json::json!({"type": "trade", "target_npc_id": "oak_m_tilda"}));
        let v: serde_json::Value = serde_json::from_str(&cmd_trade(None)).unwrap();
        assert!(v["target_npc_id"].is_null());
    }

    #[test]
    fn quickbar_six_slots_and_equippable_helpers() {
        let s = r#"{"type":"state","tick":1,"player":{"x":1,"y":1,
            "items":[{"id":"oak_sword","kind":"weapon","qty":1,"damage":16,"stamina_cost":15.5,"equipped":true},
                     {"id":"buckler","kind":"shield","qty":1},
                     {"id":"wool_cloak","kind":"cloak","qty":1},
                     {"id":"wolf_pelt","kind":"material","qty":2},
                     {"id":"field_tonic","kind":"consumable","qty":1,"heal_hp":30}],
            "quickbar":["oak_sword","buckler","wool_cloak","wolf_pelt","","field_tonic"]}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        let p = &f.player;
        assert_eq!(p.items[0].stamina_cost, 15.5);
        assert_eq!(p.items[1].stamina_cost, 0.0);
        assert!(p.items[0].is_equippable() && p.items[0].is_weapon());
        assert!(p.items[1].is_shield() && p.items[1].is_equippable());
        assert!(p.items[2].is_cloak() && p.items[2].is_equippable());
        assert!(!p.items[3].is_equippable() && !p.items[4].is_equippable());
        assert_eq!(p.quick_item(5).unwrap().id, "field_tonic");
        assert!(p.quick_item(4).is_none() && p.quick_item(6).is_none());
        // Quickbar slot 5 (the sixth) is searched before the bag.
        assert_eq!(p.first_consumable().unwrap().id, "field_tonic");
        let mut p2 = p.clone();
        p2.items[4].qty = 0;
        assert!(p2.first_consumable().is_none());
    }

    #[test]
    fn world_meta_reason_parses() {
        for reason in ["init", "zone_change", "reset"] {
            let m = format!(r#"{{"type":"world_meta","reason":"{reason}","layout":{{}},"journal":[]}}"#);
            let ServerMsg::WorldMeta(w) = serde_json::from_str::<ServerMsg>(&m).unwrap() else {
                panic!("not world_meta")
            };
            assert_eq!(w.reason, reason);
        }
        let ServerMsg::WorldMeta(w) = serde_json::from_str::<ServerMsg>(r#"{"type":"world_meta"}"#).unwrap() else {
            panic!("not world_meta")
        };
        assert!(w.reason.is_empty());
    }
}

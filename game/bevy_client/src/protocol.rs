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
    // --- living harbor (shifts, social scenes, law) ---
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

    /// Icon key without directory / extension (`items/dock_knife.png` -> `dock_knife`).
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
            // An engine that predates the combat layer reports no vitals: show Kael healthy.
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
        (0..4)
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
}

impl Default for InteractableState {
    fn default() -> Self {
        Self {
            id: String::new(),
            kind: String::new(),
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

/// A live harbor encounter (`state.active_events[]`).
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
    // --- living harbor ---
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

#[derive(Debug, Clone, Copy, Default, Deserialize, PartialEq)]
#[serde(default)]
pub struct Aabb {
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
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
}

#[derive(Debug, Clone, Default, Deserialize)]
#[serde(default)]
pub struct StallMeta {
    pub id: String,
    pub owner_id: String,
    pub label: String,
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
pub struct CrateMeta {
    pub id: String,
    pub min_x: f32,
    pub min_y: f32,
    pub max_x: f32,
    pub max_y: f32,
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
pub struct BoatMeta {
    pub id: String,
    pub x: f32,
    pub y: f32,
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
    pub title: String,
    pub width_m: f32,
    pub height_m: f32,
    pub water_y: f32,
    pub pier: Aabb,
    pub buildings: Vec<BuildingMeta>,
    pub doors: Vec<DoorMeta>,
    pub stalls: Vec<StallMeta>,
    pub crates: Vec<CrateMeta>,
    pub lanterns: Vec<LanternMeta>,
    pub boats: Vec<BoatMeta>,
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
}

impl Default for LayoutMeta {
    fn default() -> Self {
        Self {
            world_id: String::new(),
            title: String::new(),
            width_m: 20.0,
            height_m: 20.0,
            water_y: 2.2,
            pier: Aabb {
                min_x: 15.4,
                min_y: 0.4,
                max_x: 18.4,
                max_y: 3.2,
            },
            buildings: Vec::new(),
            doors: Vec::new(),
            stalls: Vec::new(),
            crates: Vec::new(),
            lanterns: Vec::new(),
            boats: Vec::new(),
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
    pub price_mult: f32,
    pub wares: Vec<TradeWare>,
    pub tick: i64,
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

/// `world_event`: a harbor encounter started / updated / resolved / was interrupted.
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

/// `lantern_lit`: Eamon (or the curfew) lit a harbor lantern.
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

/// `clock`: the harbor clock crossed into a new world beat.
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

#[cfg(test)]
mod tests {
    use super::*;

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
            "invulnerable":true,"downed":false,"equipped_weapon":"dock_knife",
            "items":[{"id":"dock_knife","name":"Dock Knife","kind":"weapon","qty":1,"icon":"items/dock_knife.png",
                      "equipped":true,"damage":14},
                     {"id":"barley_loaf","name":"Barley Loaf","kind":"consumable","qty":2,"icon":"barley_loaf","heal_hp":25}],
            "quickbar":["barley_loaf","","shed_key"],"buffs":[{"id":"swift","label":"Swift Tide","remaining_s":14.2}]},
            "npcs":[{"id":"ysolde","hp":80,"max_hp":110,"combat_state":"staggered","hostile":true,
                     "attack_telegraph":0.6,"portrait_key":"ysolde","goal":"keep the ledger","allegiance":"Watch"}],
            "pickups":[{"id":"p1","item_id":"","name":"Silver pouch","icon":"coin_pouch","silver":7,"x":5,"y":6}],
            "interactables":[{"id":"grain_hoard_chest","kind":"grain_hoard_chest","label":"Grain chest","x":16,"y":15}],
            "story":{"act":2,"branch":"watch","branch_title":"Watch Reckoning",
                     "objectives":[{"id":"o1","text":"Show the ledger","done":true}],
                     "factions":{"watch":12,"guild":-5},"flags":["ledger_shown"],
                     "ending":{"id":"e1","title":"The Bell Tolls","decided_by":["ysolde","osric"]}}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        let p = &f.player;
        assert_eq!((p.hp, p.max_hp, p.stamina, p.combo_step), (62.5, 120.0, 40.0, 2));
        assert!(p.dodging && p.invulnerable && !p.downed);
        assert_eq!(p.weapon().unwrap().damage, 14);
        assert_eq!(p.items[0].icon_key(), "dock_knife");
        assert_eq!(p.quick_item(0).unwrap().heal_hp, 25);
        assert!(p.quick_item(1).is_none() && p.quick_item(2).is_none() && p.quick_item(3).is_none());
        assert_eq!(p.first_consumable().unwrap().id, "barley_loaf");
        assert_eq!(p.buffs[0].label, "Swift Tide");
        let n = &f.npcs[0];
        assert!(n.hostile && n.is_staggered() && !n.downed);
        assert!((n.hp_frac() - 80.0 / 110.0).abs() < 1e-6);
        assert_eq!(n.portrait_key, "ysolde");
        assert_eq!(f.pickups[0].silver, 7);
        assert!(f.interactables[0].available && !f.interactables[0].used);
        assert_eq!(f.story.branch_title, "Watch Reckoning");
        assert_eq!(f.story.factions.watch, 12);
        assert_eq!(f.story.factions.dockers, 0);
        assert!(f.story.objectives[0].done);
        assert_eq!(f.story.ending.as_ref().unwrap().decided_by, vec!["ysolde", "osric"]);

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
        let c = r#"{"type":"combat_event","tick":3,"kind":"hit","attacker_id":"player","target_id":"osric",
                    "x":4.5,"y":6,"yaw":1.2,"damage":16,"combo":3,"label":"STAGGERED"}"#;
        match serde_json::from_str::<ServerMsg>(c).unwrap() {
            ServerMsg::CombatEvent(e) => {
                assert_eq!((e.kind.as_str(), e.target_id.as_str(), e.combo), ("hit", "osric", 3));
                assert_eq!(e.damage, 16.0);
            }
            other => panic!("unexpected {other:?}"),
        }
        let b = r#"{"type":"story_branch","tick":7,"branch":"watch","title":"Watch Reckoning",
                    "decided_by":"ysolde","reason":"shown the cooked ledger","ending":null}"#;
        match serde_json::from_str::<ServerMsg>(b).unwrap() {
            ServerMsg::StoryBranch(e) => {
                assert_eq!(e.decided_by, "ysolde");
                assert!(e.ending.is_none());
            }
            other => panic!("unexpected {other:?}"),
        }
        let m = r#"{"type":"world_meta","layout":{"interactables":[{"id":"ration_board","kind":"ration_board",
                    "label":"Ration board","x":9,"y":10,"radius":1.5}]},"journal":[]}"#;
        match serde_json::from_str::<ServerMsg>(m).unwrap() {
            ServerMsg::WorldMeta(w) => assert_eq!(w.layout.interactables[0].radius, 1.5),
            other => panic!("unexpected {other:?}"),
        }
    }

    #[test]
    fn combat_and_item_cmds_json() {
        let v = |s: String| serde_json::from_str::<serde_json::Value>(&s).unwrap();
        let a = v(cmd_attack("light", Some(0.5), Some("osric")));
        assert_eq!((a["type"].as_str(), a["kind"].as_str()), (Some("attack"), Some("light")));
        assert_eq!(a["yaw"], 0.5);
        assert_eq!(a["target_npc_id"], "osric");
        let h = v(cmd_attack("heavy", None, None));
        assert!(h["yaw"].is_null() && h["target_npc_id"].is_null());
        let d = v(cmd_dodge(1.0, -1.0));
        assert_eq!((d["type"].as_str(), d["dx"].as_f64(), d["dy"].as_f64()), (Some("dodge"), Some(1.0), Some(-1.0)));
        assert_eq!(v(cmd_block(true))["active"], true);
        assert_eq!(v(cmd_block(false))["type"], "block");
        let u = v(cmd_use_item("barley_loaf", None));
        assert_eq!((u["type"].as_str(), u["item_id"].as_str()), (Some("use_item"), Some("barley_loaf")));
        let g = v(cmd_give_item("cooked_ledger", Some("ysolde")));
        assert_eq!((g["type"].as_str(), g["target_npc_id"].as_str()), (Some("give_item"), Some("ysolde")));
        assert_eq!(v(cmd_pickup(Some("p1")))["pickup_id"], "p1");
        assert!(v(cmd_pickup(None))["pickup_id"].is_null());
        assert_eq!(v(cmd_interact_world(Some("smuggler_cache")))["type"], "interact_world");
        assert_eq!(v(cmd_respawn()), serde_json::json!({"type": "respawn"}));
    }

    #[test]
    fn tolerates_shape_drift_in_combat_and_story_fields() {
        // null branch, bare-string objectives, numbers-as-strings, float qty, null lists, a broken
        // item entry and an unknown ending shape: the frame must still parse with sane values.
        let s = r#"{"type":"state","tick":4,"player":{"x":1,"y":2,"hp":"55","stamina":null,"combo_step":2.0,
              "items":[{"id":"barley_loaf","qty":2.0,"heal_hp":"35","kind":"consumable"},
                       {"id":"dock_knife","kind":"weapon","damage":14,"equipped":1}, 7],
              "quickbar":["barley_loaf",null],"buffs":null},
            "npcs":[{"id":"a","hp":null,"hostile":"true","portrait_key":null}],
            "pickups":null,
            "interactables":[{"id":"ration_board","kind":"board","x":10.6,"y":10.3,"used":false,
                              "prompt":"Read the curfew notices","requires_open_door":null}],
            "story":{"act":1,"act_title":"Before the Bell","branch":null,"branch_title":"",
                     "objectives":["Earn Liesel's trust","Find a way into the shed"],
                     "flags":["ledger_with_liesel"],"endings":[],"ending":{"id":"e","decided_by":"ysolde"}}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        let p = &f.player;
        assert_eq!((p.hp, p.stamina, p.combo_step), (55.0, 0.0, 2));
        assert_eq!(p.items.len(), 2);
        assert_eq!((p.items[0].qty, p.items[0].heal_hp), (2, 35));
        assert!(p.items[1].equipped && p.weapon().is_some());
        assert_eq!(p.quickbar, vec!["barley_loaf".to_string(), String::new()]);
        assert!(p.buffs.is_empty());
        assert!(f.npcs[0].hostile && f.npcs[0].portrait_key.is_empty());
        assert!(f.pickups.is_empty());
        let it = &f.interactables[0];
        assert!(it.available && it.prompt.starts_with("Read"));
        assert!(f.story.branch.is_empty());
        assert_eq!(f.story.objectives.len(), 2);
        assert_eq!(f.story.objectives[1].text, "Find a way into the shed");
        assert!(!f.story.objectives[0].done);
        assert_eq!(f.story.ending.as_ref().unwrap().decided_by, vec!["ysolde"]);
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
              "items":[{"id":"dock_knife","name":"Harbor Dock-Knife","kind":"weapon","icon":"dock_knife","desc":"Curved blade.",
                        "qty":1,"damage":14,"reach":1.55,"stagger":0.35,"stamina_cost":12,"parry_bonus_s":0.0,"equipped":true}],
              "quickbar":["barley_loaf","smoked_herring"],"focused_npc_id":"sw_m_hesk","seq":0,"hp":100.0,"max_hp":100.0,
              "stamina":100.0,"max_stamina":100.0,"combat_state":"idle","combo_step":0,"dodging":false,"blocking":false,
              "invulnerable":false,"downed":false,"equipped_weapon":"dock_knife","buffs":[]},
            "npcs":[{"id":"sw_m_hesk","portrait_key":"merchant","allegiance":"guild","secret":"s","discretion_stance":"wary",
                     "pos":[9.9,11.2],"vel":[0,0],"lkp":null,"goal":"g","hp":80.0,"max_hp":80.0,"combat_state":"idle",
                     "hostile":false,"downed":false,"surrendered":false,"attack_telegraph":0.0}],
            "pickups":[],"interactables":[],
            "story":{"act":1,"act_title":"Before the Bell","branch":null,"branch_title":"","branches_entered":[],
                     "endings":[],"flags":["ledger_with_liesel"],"objectives":["Earn Liesel Brand's trust."],
                     "guards_downed":0,"locals_downed":0}}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        assert_eq!(f.npcs.len(), 1);
        assert_eq!(f.player.weapon().unwrap().name, "Harbor Dock-Knife");
        assert_eq!(f.story.objectives[0].text, "Earn Liesel Brand's trust.");
    }

    #[test]
    fn parses_living_harbor_state_fields() {
        let s = r#"{"type":"state","tick":40,"beat":"calm","time_of_day":"17:44 · Low Tide Dusk",
            "clock":"17:44 · Low Tide Dusk","clock_label":"17:44 · Low Tide Dusk",
            "heat":{"level":2,"state":"searching","bounty":15,"crime":"Assault","search_progress":0.42,
                    "witness_count":1,"lkp":[12.5,8.25]},
            "active_events":[{"id":"ration_flare","title":"Ration Line Flare-Up","phase":"started","pos":[9,10],
                              "participants":["sw_brannoc","sw_osric"],"summary":"Brannoc confronts Osric"},
                             {"id":"old","title":"Old","phase":"resolved","pos":null,"participants":null,"summary":""}],
            "lit_lanterns":["lantern_pier","lantern_watch"],
            "player":{"x":1,"y":1},
            "npcs":[{"id":"sw_m_hesk","task_label":"Hawking smoked herring","activity_state":"hawking","mood":"warm",
                     "partner_id":null,"witness_state":"","alert_level":0.1},
                    {"id":"sw_g_brann","task_label":"Searching for the courier","activity_state":"searching",
                     "mood":"tense","partner_id":"sw_c_eamon","witness_state":"reporting","alert_level":"0.8"}]}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(s).unwrap() else {
            panic!("not a state frame")
        };
        assert_eq!(f.clock_text(), "17:44 · Low Tide Dusk");
        assert_eq!(f.heat.state, "searching");
        assert_eq!((f.heat.level, f.heat.bounty, f.heat.witness_count), (2, 15, 1));
        assert!((f.heat.search_progress - 0.42).abs() < 1e-6);
        assert_eq!(f.heat.lkp, Some([12.5, 8.25]));
        assert!(f.heat.visible() && f.heat.wanted() && !f.heat.is_clear());
        assert_eq!(f.active_events.len(), 2);
        assert_eq!(f.live_events().count(), 1);
        assert_eq!(f.active_events[1].pos, [0.0, 0.0]);
        assert!(f.active_events[1].participants.is_empty());
        assert_eq!(f.lit_lanterns, vec!["lantern_pier", "lantern_watch"]);
        let (a, b) = (&f.npcs[0], &f.npcs[1]);
        assert_eq!((a.task_label.as_str(), a.activity_state.as_str(), a.mood.as_str()), ("Hawking smoked herring", "hawking", "warm"));
        assert!(a.partner_id.is_none() && a.is_working() && !a.suspicious() && !a.alarmed());
        assert_eq!(b.partner_id.as_deref(), Some("sw_c_eamon"));
        assert!(b.is_witness_reporting() && b.alarmed() && !b.suspicious());
        assert!((b.alert_level - 0.8).abs() < 1e-6);
    }

    #[test]
    fn living_harbor_fields_default_and_degrade() {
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
        let sk = r#"{"type":"state","active_events":[{"id":"harl_shakedown","phase":"updated"}]}"#;
        let ServerMsg::State(f) = serde_json::from_str::<ServerMsg>(sk).unwrap() else {
            panic!("not a state frame")
        };
        assert!(f.shakedown_active());
    }

    #[test]
    fn parses_living_harbor_messages() {
        let parse = |s: &str| serde_json::from_str::<ServerMsg>(s).unwrap();
        match parse(r#"{"type":"world_event","tick":90,"event_id":"harl_shakedown","seq":3,"title":"Harl's Shakedown",
                        "phase":"started","pos":[11.5,9],"participants":["sw_g_harl","sw_m_hesk"],"summary":"Harl leans on Hesk","extra":1}"#) {
            ServerMsg::WorldEvent(e) => {
                assert_eq!((e.event_id.as_str(), e.phase.as_str(), e.seq), ("harl_shakedown", "started", 3));
                assert_eq!(e.pos, [11.5, 9.0]);
                assert_eq!(e.participants.len(), 2);
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"heat_event","kind":"standoff","tick":5,"level":1,"state":"wanted","bounty":"10",
                        "crime":"Drawn blade","search_progress":0,"witness_count":0,"lkp":null,"guard":"sw_g_brann","stage":2,
                        "guards":["a","b"],"deadline":99}"#) {
            ServerMsg::HeatEvent(h) => {
                assert_eq!((h.kind.as_str(), h.stage, h.bounty), ("standoff", 2, 10));
                assert_eq!(h.guard, "sw_g_brann");
                let heat = h.heat();
                assert!(heat.wanted() && heat.lkp.is_none());
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"heat_event","kind":"witnesses_gone"}"#) {
            ServerMsg::HeatEvent(h) => assert!(h.heat().is_clear()),
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"lantern_lit","lantern_id":"lantern_plaza","by":"sw_c_eamon","tick":12}"#) {
            ServerMsg::LanternLit(l) => assert_eq!((l.lantern_id.as_str(), l.by.as_str()), ("lantern_plaza", "sw_c_eamon")),
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"clock","tick":3,"beat":"rain","source":"clock","hhmm":"18:05","minutes":1085.5,"label":"18:05 · Squall"}"#) {
            ServerMsg::Clock(c) => {
                assert_eq!((c.beat.as_str(), c.hhmm.as_str()), ("rain", "18:05"));
                assert!((c.minutes - 1085.5).abs() < 1e-3);
            }
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"npc_reaction","kind":"bump","npc_id":"sw_m_hesk","tick":4,"count":2,"pos":[3,4]}"#) {
            ServerMsg::NpcReaction(r) => assert_eq!((r.kind.as_str(), r.count, r.pos), ("bump", 2, [3.0, 4.0])),
            other => panic!("unexpected {other:?}"),
        }
        match parse(r#"{"type":"social_verb","verb":"antagonize","target_npc_id":"sw_g_brann","tick":8,"rung":2}"#) {
            ServerMsg::SocialVerb(v) => assert_eq!((v.verb.as_str(), v.target_npc_id.as_str(), v.rung), ("antagonize", "sw_g_brann", 2)),
            other => panic!("unexpected {other:?}"),
        }
        // Ambient speech carries tone / partner / event; direct speech defaults to not ambient.
        match parse(r#"{"type":"speech","npc_id":"sw_d_tam","name":"Tam","text":"Keep your voice down.","ambient":true,
                        "tone":"whisper","partner_id":"sw_d_oona","event_id":null,"pos":[1,2],"loud":false}"#) {
            ServerMsg::Speech(sp) => {
                assert!(sp.ambient);
                assert_eq!(sp.tone, "whisper");
                assert_eq!(sp.partner_id.as_deref(), Some("sw_d_oona"));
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
    fn social_and_surrender_cmds_json() {
        let v = |s: String| serde_json::from_str::<serde_json::Value>(&s).unwrap();
        for verb in ["greet", "antagonize", "defuse", "inquire", "pay"] {
            let c = v(cmd_social(verb, Some("sw_g_harl")));
            assert_eq!((c["type"].as_str(), c["verb"].as_str(), c["target_npc_id"].as_str()), (Some("social"), Some(verb), Some("sw_g_harl")));
        }
        assert!(v(cmd_social("greet", None))["target_npc_id"].is_null());
        assert_eq!(v(cmd_surrender()), serde_json::json!({"type": "surrender"}));
    }
}

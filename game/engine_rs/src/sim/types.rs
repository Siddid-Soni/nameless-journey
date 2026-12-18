//! Core simulation types mirroring `npc_bench.types`.

use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::f64::consts::{PI, TAU};

pub const DT: f64 = 1.0 / 30.0;
pub const TICK_HZ: i64 = 30;
pub const STANCE_KEYS: [&str; 4] = ["fear", "trust", "urgency", "aggression"];

pub const GAME_ACTION_CMDS: &[&str] = &[
    "none",
    "open_trade",
    "refuse_service",
    "close_shop",
    "unlock_door",
    "lock_door",
    "give_reward",
    "accept_bribe",
    "offer_favor",
    "mark_map_location",
    "report_crime",
    "pull_alarm",
    "spread_rumor",
    "draw_weapon",
    "aim_warning",
    "shove_or_brawl",
    "attack_lethal",
];

pub const TRADE_PRICE_BOUNDS: (f32, f32) = (0.75, 1.50);

#[inline]
pub fn clamp_f64(x: f64, lo: f64, hi: f64) -> f64 {
    x.clamp(lo, hi)
}

#[inline]
pub fn clamp_f32(x: f32, lo: f32, hi: f32) -> f32 {
    x.clamp(lo, hi)
}

#[inline]
pub fn wrap_angle(a: f64) -> f64 {
    (a + PI).rem_euclid(TAU) - PI
}

#[inline]
pub fn lerp_angle(cur: f64, target: f64, alpha: f64) -> f64 {
    wrap_angle(cur + wrap_angle(target - cur) * alpha)
}

#[inline]
pub fn dist2d(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).hypot(a[1] - b[1])
}

#[inline]
pub fn crc32_str(s: &str) -> u32 {
    crc32fast::hash(s.as_bytes())
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Archetype {
    Guard,
    Merchant,
    Civilian,
    Hostile,
    Player,
}

impl Archetype {
    pub fn as_str(self) -> &'static str {
        match self {
            Archetype::Guard => "guard",
            Archetype::Merchant => "merchant",
            Archetype::Civilian => "civilian",
            Archetype::Hostile => "hostile",
            Archetype::Player => "player",
        }
    }

    pub fn from_str_lossy(s: &str) -> Self {
        match s.to_ascii_lowercase().as_str() {
            "guard" => Archetype::Guard,
            "merchant" => Archetype::Merchant,
            "hostile" => Archetype::Hostile,
            "player" => Archetype::Player,
            _ => Archetype::Civilian,
        }
    }

    pub fn max_speed(self) -> f64 {
        match self {
            Archetype::Guard => 3.4,
            Archetype::Merchant => 2.5,
            Archetype::Civilian => 2.8,
            Archetype::Hostile => 3.5,
            Archetype::Player => 4.2,
        }
    }

    pub fn personal_space_r(self) -> f64 {
        match self {
            Archetype::Guard => 1.35,
            Archetype::Merchant => 1.15,
            Archetype::Civilian => 1.05,
            Archetype::Hostile => 1.4,
            Archetype::Player => 0.9,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum EscalationStage {
    RoutineAmbient = 0,
    SocialApproach = 1,
    WarningDefusable = 2,
    ActiveCrisis = 3,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum SalienceTier {
    IdleRoutine = 1,
    PersonalHabit = 2,
    CrisisSocial = 3,
    Survival = 4,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum LodTier {
    Tier0 = 0,
    Tier1 = 1,
    Tier2 = 2,
    /// Offline (out of range / other zone): 0.1 Hz abstract schedule sim, no perception or S1.
    Tier3 = 3,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct Stance {
    pub fear: f32,
    pub trust: f32,
    pub urgency: f32,
    pub aggression: f32,
}

impl Stance {
    pub fn neutral() -> Self {
        Self {
            fear: 0.1,
            trust: 0.5,
            urgency: 0.1,
            aggression: 0.0,
        }
    }

    pub fn normalized(self) -> Self {
        Self {
            fear: clamp_f32(self.fear, 0.0, 1.0),
            trust: clamp_f32(self.trust, 0.0, 1.0),
            urgency: clamp_f32(self.urgency, 0.0, 1.0),
            aggression: clamp_f32(self.aggression, 0.0, 1.0),
        }
    }

    pub fn as_array(&self) -> [f32; 4] {
        [self.fear, self.trust, self.urgency, self.aggression]
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GameAction {
    pub cmd: String,
    pub target: String,
    pub value: f32,
}

impl Default for GameAction {
    fn default() -> Self {
        Self {
            cmd: "none".to_string(),
            target: String::new(),
            value: 0.0,
        }
    }
}

impl GameAction {
    pub fn new(cmd: impl Into<String>, target: impl Into<String>, value: f32) -> Self {
        Self {
            cmd: cmd.into(),
            target: target.into(),
            value,
        }
    }
}

#[derive(Debug, Clone)]
pub struct IntentPacket {
    pub mode: String, // "speak" | "silent"
    pub intent: String,
    pub escalation: EscalationStage,
    pub stance: Stance,
    pub target_id: Option<String>,
    pub target_pos: Option<[f64; 2]>,
    pub say: Option<String>,
    pub issued_tick: i64,
    pub game_action: GameAction,
}

impl IntentPacket {
    pub fn silent_hold(pos: [f64; 2], tick: i64) -> Self {
        Self {
            mode: "silent".into(),
            intent: "hold_position".into(),
            escalation: EscalationStage::RoutineAmbient,
            stance: Stance::neutral(),
            target_id: None,
            target_pos: Some(pos),
            say: None,
            issued_tick: tick,
            game_action: GameAction::default(),
        }
    }
}

#[derive(Debug, Clone)]
pub struct InterruptEvent {
    pub event_type: String,
    pub source_id: Option<String>,
    pub tick: i64,
    pub urgency: f32,
}

#[derive(Debug, Clone)]
pub struct MotorAction {
    pub vx: f64,
    pub vy: f64,
    pub facing_rad: f64,
    pub misc_action: String,
    pub interrupt_prob: f32,
    pub interrupt_triggered: Option<InterruptEvent>,
}

impl MotorAction {
    pub fn idle(facing: f64) -> Self {
        Self {
            vx: 0.0,
            vy: 0.0,
            facing_rad: facing,
            misc_action: "none".into(),
            interrupt_prob: 0.0,
            interrupt_triggered: None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Affordance {
    pub action_type: String,
    pub target_id: Option<String>,
    pub target_pos: Option<[f64; 2]>,
    pub speech_allowed: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PersonaVector {
    pub bravery: f32,
    pub vigilance: f32,
    pub sociability: f32,
    pub talkativeness: f32,
    pub irritability: f32,
    pub curiosity: f32,
    pub caution: f32,
    pub loyalty: f32,
    pub pace: f32,
    pub linger: f32,
}

impl Default for PersonaVector {
    fn default() -> Self {
        Self {
            bravery: 0.5,
            vigilance: 0.5,
            sociability: 0.5,
            talkativeness: 0.5,
            irritability: 0.3,
            curiosity: 0.5,
            caution: 0.5,
            loyalty: 0.5,
            pace: 0.5,
            linger: 0.5,
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RoutineStop {
    pub activity_type: String,
    pub purpose: String,
    pub dwell_s: f32,
    #[serde(default)]
    pub retreat_on_beats: Vec<String>,
    /// Optional time-of-day block (`morning` | `work` | `evening_tavern` | `night_sleep`).
    #[serde(default)]
    pub time_block: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ActivitySpot {
    pub spot_id: String,
    pub activity_type: String,
    pub pos: [f64; 2],
    pub capacity: usize,
    pub sheltered: bool,
    pub social_density: f32,
    #[serde(default)]
    pub allowed_roles: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct BroadcastAlert {
    pub event_type: String,
    pub origin_pos: [f64; 2],
    pub urgency: f32,
    pub tick: i64,
}

#[derive(Debug, Clone, Default)]
pub struct UtteranceRecord {
    pub speaker_id: String,
    pub text: String,
    pub tick: i64,
    pub addressed_to_me: bool,
    pub tags: HashMap<String, serde_json::Value>,
}

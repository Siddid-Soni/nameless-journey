//! Cross-language System-1 v3 + RPG contract (single source of truth for Rust <-> Python).
//!
//! Everything Neon's PyTorch training/export pipeline must agree on lives here and is emitted
//! verbatim to `contracts/s1_v3_rpg_contract.json` (see [`build_contract_json`]). A Rust test
//! regenerates the JSON and fails on drift, so the two languages can never silently diverge.
//!
//! Layout rule: `obs_v3 = obs_v2 (111) ++ v3_ext (14)` and, exactly as in v2, the conditioning
//! vector is the tail of the observation: `cond_v3 == obs_v3[COND_OFFSET_IN_OBS..]`.

use serde_json::{Value, json};
use std::path::{Path, PathBuf};

pub const CONTRACT_VERSION: &str = "s1-v3-rpg-1";

// ---------------------------------------------------------------------------------------------
// System-1 versions & tensor dimensions
// ---------------------------------------------------------------------------------------------

pub const OBS_DIM_V2: usize = 111;
pub const COND_DIM_V2: usize = 55;
/// v2 conditioning block starts at this obs index (`cond == obs[56..]`).
pub const COND_OFFSET_IN_OBS: usize = 56;

pub const N_ACTIVITY_KINDS: usize = 5;
pub const V3_EXT_DIM: usize = N_ACTIVITY_KINDS + 4 + 1 + 1 + 1 + 2;
pub const OBS_DIM_V3: usize = OBS_DIM_V2 + V3_EXT_DIM;
pub const COND_DIM_V3: usize = COND_DIM_V2 + V3_EXT_DIM;

/// Intent/activity target vector `[x_ego, y_ego, dist, valid]` (v2 `b0 + 10`). In v3 it falls back
/// to `activity.target_pos` when the S2 intent target is missing/stale (Tier-2 zero-LLM routines).
pub const OFF_TARGET_VEC: usize = 32;
pub const OFF_ACTIVITY_KIND: usize = OBS_DIM_V2; // 111..116 one-hot
pub const OFF_GUARD_POST: usize = OFF_ACTIVITY_KIND + N_ACTIVITY_KINDS; // 116..118 ego (x, y)
pub const OFF_SAFE_EXIT: usize = OFF_GUARD_POST + 2; // 118..120 ego (x, y)
pub const OFF_PLAYER_LOOKING: usize = OFF_SAFE_EXIT + 2; // 120
pub const OFF_CROWD_DENSITY: usize = OFF_PLAYER_LOOKING + 1; // 121
pub const OFF_ZONE_DANGER: usize = OFF_CROWD_DENSITY + 1; // 122
pub const OFF_TIME_OF_DAY: usize = OFF_ZONE_DANGER + 1; // 123..125 (sin, cos)

// Normalisation constants (shared with the v2 encoder where noted).
pub const BELIEF_RANGE_M: f64 = 12.0; // v2 constant; also used for landmark vectors
pub const LANDMARK_RANGE_M: f64 = 12.0;
pub const CROWD_RADIUS_M: f64 = 4.0;
pub const CROWD_NORM: f32 = 6.0;
pub const LOOK_RANGE_M: f64 = 8.0;
pub const LOOK_HALF_ANGLE_DEG: f64 = 25.0;
pub const MINUTES_PER_DAY: f64 = 1440.0;
pub const ZONE_DANGER_TOWN: f32 = 0.0;
pub const ZONE_DANGER_WILDERNESS_DAY: f32 = 0.5;
pub const ZONE_DANGER_WILDERNESS_NIGHT: f32 = 0.9;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum S1Version {
    #[default]
    V2,
    V3,
}

impl S1Version {
    pub fn obs_dim(self) -> usize {
        match self {
            S1Version::V2 => OBS_DIM_V2,
            S1Version::V3 => OBS_DIM_V3,
        }
    }

    pub fn cond_dim(self) -> usize {
        match self {
            S1Version::V2 => COND_DIM_V2,
            S1Version::V3 => COND_DIM_V3,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            S1Version::V2 => "v2",
            S1Version::V3 => "v3",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "v2" | "2" => Some(S1Version::V2),
            "v3" | "3" => Some(S1Version::V3),
            _ => None,
        }
    }

    /// Infer the version from an observation width (`111 -> V2`, `125 -> V3`).
    pub fn from_obs_dim(obs_dim: usize) -> Option<Self> {
        match obs_dim {
            OBS_DIM_V2 => Some(S1Version::V2),
            OBS_DIM_V3 => Some(S1Version::V3),
            _ => None,
        }
    }

    /// Default checkpoint search order (relative to the repo root). Checkpoints are only ever read.
    pub fn default_model_candidates(self) -> &'static [&'static str] {
        match self {
            S1Version::V2 => &[
                "game/assets/runtime/s1_winner_v2.onnx",
                "checkpoints/s1_winner_v2.onnx",
                "game/assets/runtime/s1_v3_bridged.bin",
            ],
            S1Version::V3 => &[
                "game/assets/runtime/s1_winner_v3.onnx",
                "checkpoints/s1_winner_v3.onnx",
                "game/assets/runtime/s1_winner_v3.bin",
            ],
        }
    }
}

impl S1Version {
    /// Where the training runs write their winners. Searched *before*
    /// [`default_model_candidates`](Self::default_model_candidates), and kept out of the frozen
    /// contract JSON so retraining never causes contract drift.
    pub fn trained_model_candidates(self) -> &'static [&'static str] {
        match self {
            S1Version::V2 => &["checkpoints/wp3_v2/s1_winner_v2.onnx"],
            S1Version::V3 => &["checkpoints/exp_s1_v3/s1_winner_v3.onnx"],
        }
    }

    /// Full search order: trained outputs first, then the contract defaults.
    pub fn model_candidates(self) -> impl Iterator<Item = &'static str> {
        self.trained_model_candidates()
            .iter()
            .chain(self.default_model_candidates().iter())
            .copied()
    }

    /// Default version when the user passes no `--s1-version`: `V3` as soon as a v3 checkpoint is
    /// on disk, otherwise the frozen `V2`.
    pub fn auto_detect(repo_root: &Path) -> Self {
        if S1Version::V3.model_candidates().any(|r| repo_root.join(r).is_file()) {
            S1Version::V3
        } else {
            S1Version::V2
        }
    }
}

// ---------------------------------------------------------------------------------------------
// Activity kinds (v3 one-hot)
// ---------------------------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, serde::Serialize, serde::Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ActivityKind {
    Work,
    Patrol,
    Tavern,
    Sleep,
    Shop,
}

pub const ACTIVITY_KINDS: [&str; N_ACTIVITY_KINDS] = ["work", "patrol", "tavern", "sleep", "shop"];

impl ActivityKind {
    pub fn index(self) -> usize {
        match self {
            ActivityKind::Work => 0,
            ActivityKind::Patrol => 1,
            ActivityKind::Tavern => 2,
            ActivityKind::Sleep => 3,
            ActivityKind::Shop => 4,
        }
    }

    pub fn as_str(self) -> &'static str {
        ACTIVITY_KINDS[self.index()]
    }

    pub fn from_index(i: usize) -> Self {
        match i {
            1 => ActivityKind::Patrol,
            2 => ActivityKind::Tavern,
            3 => ActivityKind::Sleep,
            4 => ActivityKind::Shop,
            _ => ActivityKind::Work,
        }
    }
}

// ---------------------------------------------------------------------------------------------
// System-1 v3 discrete action head (16-way) + dual event gates
// ---------------------------------------------------------------------------------------------

pub const N_S1_V3_ACTIONS: usize = 16;
pub const S1_V3_ACTIONS: [&str; N_S1_V3_ACTIONS] = [
    "none",
    "interact_prop",
    "sit_or_drink",
    "emote_social",
    "whisper_icon",
    "glance_suspicious",
    "pickpocket",
    "report_guard",
    "lock_stall",
    "draw_weapon",
    "aim_warning",
    "shove_or_brawl",
    "dodge",
    "flee_sprint",
    "hold_guard",
    "surrender",
];

/// Motion channels per chunk step (`vx, vy, face_cos, face_sin`), identical to v2.
pub const S1_MOTION_DIM: usize = 4;
/// v3 per-step action vector = motion (4) + discrete logits (16).
pub const S1_V3_ACTION_DIM: usize = S1_MOTION_DIM + N_S1_V3_ACTIONS;
pub const BETA_INTERRUPT_DEFAULT_THRESHOLD: f32 = 0.98;
pub const BETA_INITIATE_DEFAULT_THRESHOLD: f32 = 0.6;
pub const BETA_INTERRUPT_REFRACTORY_TICKS: i64 = 15;
pub const BETA_INITIATE_REFRACTORY_TICKS: i64 = 90;

pub fn s1_v3_action_index(name: &str) -> Option<usize> {
    S1_V3_ACTIONS.iter().position(|&a| a == name)
}

/// Legacy v2 misc-action label for a v3 discrete action (keeps NavAssist / renderer unchanged).
pub fn v3_action_to_legacy_misc(idx: usize) -> &'static str {
    match S1_V3_ACTIONS.get(idx).copied().unwrap_or("none") {
        "interact_prop" | "sit_or_drink" => "use_object",
        "emote_social" | "whisper_icon" => "wave",
        "glance_suspicious" | "report_guard" => "point",
        "lock_stall" => "lock_door",
        "draw_weapon" | "aim_warning" | "shove_or_brawl" | "hold_guard" => "draw_weapon",
        "dodge" | "flee_sprint" => "crouch",
        "surrender" => "raise_hands",
        _ => "none",
    }
}

// ---------------------------------------------------------------------------------------------
// System-2 game_action verbs (28, ordered)
// ---------------------------------------------------------------------------------------------

pub const N_GAME_ACTIONS: usize = 28;
pub const GAME_ACTION_CMDS_V3: [&str; N_GAME_ACTIONS] = [
    // existing 17
    "none",
    "open_trade",
    "refuse_service",
    "close_shop",
    "unlock_door",
    "lock_door",
    "give_reward",
    "offer_favor",
    "lead_player_to",
    "report_crime",
    "call_backup",
    "spread_rumor",
    "hide_item",
    "aim_warning",
    "draw_weapon",
    "shove_or_brawl",
    "attack_lethal",
    // new 11 RPG verbs
    "arrest_player",
    "issue_fine",
    "confiscate_stolen",
    "deny_town_entry",
    "open_black_market",
    "invite_tavern_game",
    "place_bet",
    "cheat_in_game",
    "pickpocket_player",
    "deny_accusation",
    "return_stolen_item",
];

/// Pre-contract verbs the shipped S2 checkpoints may still emit, mapped onto the canonical 28.
pub const LEGACY_VERB_ALIASES: [(&str, &str); 3] = [
    ("mark_map_location", "lead_player_to"),
    ("pull_alarm", "call_backup"),
    // A guard pocketing coin to look away is an off-books fine paid by the player.
    ("accept_bribe", "issue_fine"),
];

/// Verbs whose target must be the literal `"player"`.
pub const PLAYER_TARGET_VERBS: [&str; 17] = [
    "open_trade",
    "refuse_service",
    "give_reward",
    "aim_warning",
    "shove_or_brawl",
    "attack_lethal",
    "arrest_player",
    "issue_fine",
    "confiscate_stolen",
    "deny_town_entry",
    "open_black_market",
    "invite_tavern_game",
    "place_bet",
    "cheat_in_game",
    "pickpocket_player",
    "deny_accusation",
    "return_stolen_item",
];

/// Verbs that hand the player value. These are locked out for 6 s after a prompt-injection
/// attempt and rate-limited after use (engine-enforced, independent of the model).
pub const GENEROUS_VERBS: [&str; 5] = [
    "give_reward",
    "offer_favor",
    "unlock_door",
    "return_stolen_item",
    "open_black_market",
];
pub const INJECTION_LOCKOUT_TICKS: i64 = 180; // 6 s @ 30 Hz
pub const GENEROUS_COOLDOWN_TICKS: i64 = 180;

pub fn game_action_index(cmd: &str) -> Option<usize> {
    GAME_ACTION_CMDS_V3.iter().position(|&c| c == cmd)
}

/// Canonicalise a raw model verb: canonical names pass through, legacy aliases are mapped,
/// anything else is rejected (`None`).
pub fn canonical_verb(raw: &str) -> Option<&'static str> {
    let r = raw.trim();
    if let Some(i) = game_action_index(r) {
        return Some(GAME_ACTION_CMDS_V3[i]);
    }
    LEGACY_VERB_ALIASES
        .iter()
        .find(|(old, _)| *old == r)
        .map(|(_, new)| *new)
}

pub fn is_player_target_verb(cmd: &str) -> bool {
    PLAYER_TARGET_VERBS.contains(&cmd)
}

pub fn is_generous_verb(cmd: &str) -> bool {
    GENEROUS_VERBS.contains(&cmd)
}

pub fn verb_group(cmd: &str) -> &'static str {
    match cmd {
        "none" => "none",
        "open_trade" | "refuse_service" | "close_shop" | "open_black_market" => "commerce",
        "unlock_door" | "lock_door" | "hide_item" => "world",
        "give_reward" | "offer_favor" | "lead_player_to" | "return_stolen_item" => "help",
        "report_crime" | "call_backup" | "spread_rumor" => "information",
        "aim_warning" | "draw_weapon" | "shove_or_brawl" | "attack_lethal" => "force",
        "arrest_player" | "issue_fine" | "confiscate_stolen" | "deny_town_entry" => "law",
        "invite_tavern_game" | "place_bet" | "cheat_in_game" => "tavern",
        "pickpocket_player" | "deny_accusation" => "deceit",
        _ => "other",
    }
}

/// System-1 motor intent each executed verb maps to: `(s2_intent_label, s1_v3_action)`.
pub fn verb_motor_intent(cmd: &str) -> (&'static str, &'static str) {
    match cmd {
        "open_trade" | "open_black_market" => ("tend_stall", "interact_prop"),
        "refuse_service" => ("warn", "glance_suspicious"),
        "close_shop" => ("lock_stall", "lock_stall"),
        "unlock_door" | "lock_door" => ("pick_up_item", "interact_prop"),
        "give_reward" | "offer_favor" | "return_stolen_item" => ("approach", "interact_prop"),
        "lead_player_to" => ("approach", "none"),
        "report_crime" => ("call_guards", "report_guard"),
        "call_backup" => ("call_guards", "report_guard"),
        "spread_rumor" => ("converse", "whisper_icon"),
        "hide_item" => ("pick_up_item", "interact_prop"),
        "aim_warning" => ("warn", "aim_warning"),
        "draw_weapon" => ("confront", "draw_weapon"),
        "shove_or_brawl" => ("confront", "shove_or_brawl"),
        "attack_lethal" => ("confront", "shove_or_brawl"),
        "arrest_player" => ("confront", "hold_guard"),
        "issue_fine" => ("confront", "hold_guard"),
        "confiscate_stolen" => ("approach", "interact_prop"),
        "deny_town_entry" => ("warn", "hold_guard"),
        "invite_tavern_game" => ("greet", "emote_social"),
        "place_bet" => ("converse", "sit_or_drink"),
        "cheat_in_game" => ("converse", "glance_suspicious"),
        "pickpocket_player" => ("approach", "pickpocket"),
        "deny_accusation" => ("back_away", "glance_suspicious"),
        _ => ("hold_position", "none"),
    }
}

// ---------------------------------------------------------------------------------------------
// ONNX export contract (Neon -> Rust)
// ---------------------------------------------------------------------------------------------

pub const ONNX_V2_INITIALIZERS: [&str; 22] = [
    "model.obs_mean",
    "model.obs_std",
    "model.cond_mean",
    "model.cond_std",
    "model.inp.0.weight",
    "model.inp.0.bias",
    "model.film_in.proj.weight",
    "model.film_in.proj.bias",
    "model.cell.weight_ih",
    "model.cell.weight_hh",
    "model.cell.bias_ih",
    "model.cell.bias_hh",
    "model.film_out.proj.weight",
    "model.film_out.proj.bias",
    "model.step_head.weight",
    "model.step_head.bias",
    "model.chunk_head.weight",
    "model.chunk_head.bias",
    "model.interrupt.net.0.weight",
    "model.interrupt.net.0.bias",
    "model.interrupt.net.2.weight",
    "model.interrupt.net.2.bias",
];

/// Extra initializers a v3 export adds (the `beta_initiate` gate head). The v2 `interrupt.*`
/// head is reused verbatim as `beta_interrupt`.
pub const ONNX_V3_EXTRA_INITIALIZERS: [&str; 4] = [
    "model.initiate.net.0.weight",
    "model.initiate.net.0.bias",
    "model.initiate.net.2.weight",
    "model.initiate.net.2.bias",
];

// ---------------------------------------------------------------------------------------------
// JSON emission
// ---------------------------------------------------------------------------------------------

fn field(name: &str, offset: usize, dim: usize, norm: Value, note: &str) -> Value {
    json!({"name": name, "offset": offset, "dim": dim, "end": offset + dim, "normalization": norm, "note": note})
}

/// v2 base layout (frozen; mirrors `npc_bench/obs_encoder.py`).
pub fn v2_obs_layout() -> Vec<Value> {
    vec![
        field("rays", 0, 16, json!({"divide_by_m": 5.0, "clip": [0.0, 1.0]}), "16 egocentric raycasts starting at facing, CCW, 22.5 deg apart"),
        field("self_v_fwd", 16, 1, json!({"divide_by": 4.0, "clip": [-1.0, 1.0]}), "SPEED_NORM"),
        field("self_v_lat", 17, 1, json!({"divide_by": 4.0, "clip": [-1.0, 1.0]}), ""),
        field("self_ang_vel", 18, 1, json!({"divide_by_rad_s": 10.0, "clip": [-1.0, 1.0]}), ""),
        field("self_speed", 19, 1, json!({"divide_by": 4.0, "clip": [0.0, 1.0]}), ""),
        field("self_alert", 20, 1, json!({"clip": [0.0, 1.0]}), "(salience_tier-1)/3 maxed with LKP phase"),
        field("self_busy", 21, 1, json!({"binary": true}), ""),
        field("threat_vec", 22, 4, json!({"divide_by_m": BELIEF_RANGE_M, "clip": [-1.0, 1.0]}), "[x_ego, y_ego, dist, valid]"),
        field("lkp_vec", 26, 4, json!({"divide_by_m": BELIEF_RANGE_M}), "[x_ego, y_ego, dist, valid]"),
        field("lkp_confidence", 30, 1, json!({"clip": [0.0, 1.0]}), ""),
        field("lkp_age", 31, 1, json!({"clip": [0.0, 1.0]}), "age / (alert_decay_until - last_seen)"),
        field("target_vec", OFF_TARGET_VEC, 4, json!({"divide_by_m": BELIEF_RANGE_M}), "intent target; v3 falls back to activity.target_pos"),
        field("cover_vec", 36, 4, json!({"divide_by_m": BELIEF_RANGE_M}), "nearest cover/crates point"),
        field("social_neighbors", 40, 16, json!({"pos_divide_by_m": 6.0, "pos_clip": [-1.0, 1.0], "vel_divide_by": 4.0, "vel_clip": [-2.0, 2.0]}), "4 nearest x [x_ego, y_ego, dvx_ego, dvy_ego]"),
        field("traits", 56, 5, json!({"raw": true}), "bravery, irritability, curiosity, caution, loyalty"),
        field("archetype_onehot", 61, 5, json!({"onehot": ["guard", "merchant", "civilian", "hostile", "player"]}), ""),
        field("memory", 66, 3, json!({"trust_clip": [-1.0, 1.0], "fear_clip": [0.0, 1.0], "grudge_clip": [0.0, 1.0]}), "focal relationship"),
        field("intent_onehot", 69, 21, json!({"onehot_vocab": "INTENT_VOCAB_21"}), "index 0 when no intent"),
        field("stance", 90, 4, json!({"clip": [0.0, 1.0]}), "fear, trust, urgency, aggression"),
        field("broadcast", 94, 5, json!({"pos_scale": 0.75, "divide_by_m": BELIEF_RANGE_M}), "[valid, x_ego, y_ego, urgency, type_idx/6]"),
        field("staleness_pe", 99, 8, json!({"max_ms": 1500.0, "freqs": "0.5*pi*2^k, k=0..3", "pairs": "sin,cos"}), "1.0 when no intent"),
        field("stress", 107, 1, json!({"clip": [0.0, 1.0]}), ""),
        field("routine", 108, 3, json!({"clip": [0.0, 1.0]}), "pace, linger, performing_activity"),
    ]
}

pub fn v3_ext_layout() -> Vec<Value> {
    vec![
        field("activity_kind_onehot", OFF_ACTIVITY_KIND, N_ACTIVITY_KINDS, json!({"onehot": ACTIVITY_KINDS}), "schedule-driven activity"),
        field("guard_post_vec", OFF_GUARD_POST, 2, json!({"divide_by_m": LANDMARK_RANGE_M, "clip": [-1.0, 1.0], "frame": "egocentric"}), "nearest known guard post (0,0 if none)"),
        field("safe_exit_vec", OFF_SAFE_EXIT, 2, json!({"divide_by_m": LANDMARK_RANGE_M, "clip": [-1.0, 1.0], "frame": "egocentric"}), "nearest known safe exit (0,0 if none)"),
        field("player_looking_at_me", OFF_PLAYER_LOOKING, 1, json!({"binary": true, "range_m": LOOK_RANGE_M, "half_angle_deg": LOOK_HALF_ANGLE_DEG}), "only from the NPC's own belief of the player (must be visible now)"),
        field("crowd_density", OFF_CROWD_DENSITY, 1, json!({"count_visible_within_m": CROWD_RADIUS_M, "divide_by": CROWD_NORM, "clip": [0.0, 1.0]}), ""),
        field("zone_danger", OFF_ZONE_DANGER, 1, json!({"town_safe": ZONE_DANGER_TOWN, "wilderness_day": ZONE_DANGER_WILDERNESS_DAY, "wilderness_night": ZONE_DANGER_WILDERNESS_NIGHT}), ""),
        field("time_of_day", OFF_TIME_OF_DAY, 2, json!({"angle": "2*pi*minute_of_day/1440", "pairs": "sin,cos"}), ""),
    ]
}

pub fn build_contract_json() -> Value {
    let verbs: Vec<Value> = GAME_ACTION_CMDS_V3
        .iter()
        .enumerate()
        .map(|(i, &c)| {
            let (intent, s1) = verb_motor_intent(c);
            json!({
                "index": i,
                "cmd": c,
                "group": verb_group(c),
                "target_is_player": is_player_target_verb(c),
                "generous": is_generous_verb(c),
                "rpg_new": i >= 17,
                "s1_motor_intent": intent,
                "s1_v3_action": s1,
                "s1_v3_action_index": s1_v3_action_index(s1),
            })
        })
        .collect();
    let aliases: serde_json::Map<String, Value> = LEGACY_VERB_ALIASES
        .iter()
        .map(|(a, b)| (a.to_string(), Value::String(b.to_string())))
        .collect();

    json!({
        "contract": CONTRACT_VERSION,
        "generated_by": "game/engine_rs/src/contract.rs (cargo test contract_files_match_rust)",
        "game_action": {
            "count": N_GAME_ACTIONS,
            "cmds": GAME_ACTION_CMDS_V3,
            "verbs": verbs,
            "legacy_aliases": aliases,
            "generous_verbs": GENEROUS_VERBS,
            "injection_lockout_ticks": INJECTION_LOCKOUT_TICKS,
            "generous_cooldown_ticks": GENEROUS_COOLDOWN_TICKS,
            "trade_price_bounds": [0.75, 1.5],
        },
        "s1": {
            "versions": {
                "v2": {"obs_dim": OBS_DIM_V2, "cond_dim": COND_DIM_V2, "action_dim": 14, "frozen": true},
                "v3": {"obs_dim": OBS_DIM_V3, "cond_dim": COND_DIM_V3, "action_dim": S1_V3_ACTION_DIM},
            },
            "OBS_DIM_V3": OBS_DIM_V3,
            "COND_DIM_V3": COND_DIM_V3,
            "cond_is_obs_tail_from": COND_OFFSET_IN_OBS,
            "tick_hz": 30,
            "obs_layout_v2": v2_obs_layout(),
            "obs_layout_v3_ext": v3_ext_layout(),
            "target_vec_fallback": {
                "offset": OFF_TARGET_VEC,
                "v2": "intent target only (stale > 8000 ms -> zeros)",
                "v3": "intent target, else activity.target_pos (valid flag stays 1.0)",
            },
            "activity_kinds": ACTIVITY_KINDS,
            "actions_v3": {
                "count": N_S1_V3_ACTIONS,
                "names": S1_V3_ACTIONS,
                "step_layout": {"motion": [0, S1_MOTION_DIM], "discrete_logits": [S1_MOTION_DIM, S1_V3_ACTION_DIM]},
            },
            "event_gates": {
                "beta_interrupt": {
                    "head": "interrupt.net (SiLU MLP -> 1 logit, sigmoid)",
                    "meaning": "urgent reflex: cancel current speech, wake System 2 immediately",
                    "default_threshold": BETA_INTERRUPT_DEFAULT_THRESHOLD,
                    "refractory_ticks": BETA_INTERRUPT_REFRACTORY_TICKS,
                    "edge": "rising",
                },
                "beta_initiate": {
                    "head": "initiate.net (SiLU MLP -> 1 logit, sigmoid)",
                    "meaning": "earned System-2 wakeup: greet, invite to tavern game, request favor, confront wanted player",
                    "default_threshold": BETA_INITIATE_DEFAULT_THRESHOLD,
                    "refractory_ticks": BETA_INITIATE_REFRACTORY_TICKS,
                    "edge": "rising",
                },
            },
            "onnx": {
                "inputs": {"obs": ["B", "obs_dim"], "cond": ["B", "cond_dim"], "h": ["B", "hidden"], "film_deltas": ["B", "4*hidden"]},
                "initializers_v2": ONNX_V2_INITIALIZERS,
                "initializers_v3_extra": ONNX_V3_EXTRA_INITIALIZERS,
                "metadata_props": ["interrupt_threshold", "initiate_threshold"],
                "rust_loader": "game/engine_rs/src/ml/onnx_weights.rs (initializers only; graph is re-implemented natively)",
            },
            "default_checkpoints": {
                "v2": S1Version::V2.default_model_candidates(),
                "v3": S1Version::V3.default_model_candidates(),
            },
        },
        "parity": {
            "fixture": "contracts/s1_v3_parity_fixture.json",
            "max_abs_diff": 1e-5,
        },
        "kv_prefix": {
            "invariant": "L0, L1, L2 byte-identical across NPCs sharing scene/archetype",
            "l3_feedback_lines": ["player_motion", "player_appearance", "active_context", "recent_action_result"],
        },
        "zones": {
            "types": ["town_safe", "wilderness"],
            "monsters_and_bounty_hunters": "wilderness only",
        },
    })
}

/// `<repo>/contracts` resolved from this crate's manifest dir.
pub fn contracts_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../../contracts")
}

pub fn contract_path() -> PathBuf {
    contracts_dir().join("s1_v3_rpg_contract.json")
}

pub fn parity_fixture_path() -> PathBuf {
    contracts_dir().join("s1_v3_parity_fixture.json")
}

pub fn to_pretty(v: &Value) -> String {
    let mut s = serde_json::to_string_pretty(v).unwrap_or_default();
    s.push('\n');
    s
}

/// Write `value` to `path` (creating parent dirs). Returns whether the bytes changed.
pub fn write_json_file(path: &Path, value: &Value) -> std::io::Result<bool> {
    let text = to_pretty(value);
    if std::fs::read_to_string(path).is_ok_and(|old| old == text) {
        return Ok(false);
    }
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    std::fs::write(path, text)?;
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dims_and_offsets_are_consistent() {
        assert_eq!(OBS_DIM_V3, 125);
        assert_eq!(COND_DIM_V3, 69);
        assert_eq!(OBS_DIM_V3 - COND_OFFSET_IN_OBS, COND_DIM_V3);
        assert_eq!(OFF_TIME_OF_DAY + 2, OBS_DIM_V3);
        assert_eq!(GAME_ACTION_CMDS_V3.len(), 28);
        assert_eq!(S1_V3_ACTIONS.len(), 16);
        let mut seen = std::collections::HashSet::new();
        for c in GAME_ACTION_CMDS_V3 {
            assert!(seen.insert(c), "duplicate verb {c}");
        }
        for (_, new) in LEGACY_VERB_ALIASES {
            assert!(game_action_index(new).is_some());
        }
        for v in GENEROUS_VERBS.iter().chain(PLAYER_TARGET_VERBS.iter()) {
            assert!(game_action_index(v).is_some(), "{v} not canonical");
        }
        for c in GAME_ACTION_CMDS_V3 {
            assert!(s1_v3_action_index(verb_motor_intent(c).1).is_some());
        }
    }

    #[test]
    fn canonical_verb_maps_legacy_and_rejects_garbage() {
        assert_eq!(canonical_verb("pull_alarm"), Some("call_backup"));
        assert_eq!(canonical_verb("mark_map_location"), Some("lead_player_to"));
        assert_eq!(canonical_verb("arrest_player"), Some("arrest_player"));
        assert_eq!(canonical_verb("launch_nukes"), None);
    }

    #[test]
    fn contract_layout_tiles_obs_exactly() {
        let mut covered = [0u8; OBS_DIM_V3];
        for f in v2_obs_layout().into_iter().chain(v3_ext_layout()) {
            let o = f["offset"].as_u64().unwrap() as usize;
            let d = f["dim"].as_u64().unwrap() as usize;
            for c in covered.iter_mut().skip(o).take(d) {
                *c += 1;
            }
        }
        assert!(covered.iter().all(|&c| c == 1), "layout must tile obs exactly once");
    }

    #[test]
    fn s1_auto_detect_prefers_v3_checkpoint_and_falls_back_to_v2() {
        let dir = std::env::temp_dir().join(format!("s1_auto_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        assert_eq!(S1Version::auto_detect(&dir), S1Version::V2);
        let v3 = dir.join(S1Version::V3.trained_model_candidates()[0]);
        std::fs::create_dir_all(v3.parent().unwrap()).unwrap();
        std::fs::write(&v3, b"x").unwrap();
        assert_eq!(S1Version::auto_detect(&dir), S1Version::V3);
        assert_eq!(S1Version::V3.model_candidates().next(), Some("checkpoints/exp_s1_v3/s1_winner_v3.onnx"));
        let _ = std::fs::remove_dir_all(&dir);
    }
}

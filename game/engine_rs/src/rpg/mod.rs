//! Living-World RPG mechanics (WP2.7) — deterministic Rust systems with hooks for S1, S2 and UI.
//!
//! | # | System                         | Module                         |
//! |---|--------------------------------|--------------------------------|
//! | 1 | Stealing & crime, fences       | [`crime`], [`items`]           |
//! | 2 | NPC trust, memory, gossip      | [`memory`]                     |
//! | 3 | Schedules + Tier-3 offline     | [`schedule`], [`clock`]        |
//! | 4 | NPC-initiated interaction      | [`interaction`]                |
//! | 5 | Reputation, wanted, hunters    | [`reputation`], [`wilds`]      |
//! | 6 | Survival & lodging             | [`survival`]                   |
//! | 7 | Camping (wilderness only)      | [`wilds`], [`zones`]           |
//! | + | Adventurer's Guild contracts   | [`guild`]                      |
//! | + | Wilderness melee + monster AI  | [`combat`]                     |
//! | 8 | Tavern minigames               | [`tavern`]                     |
//! | 9 | NPC secrets                    | [`secrets`]                    |
//! |10 | NPC theft                      | [`npc_theft`]                  |
//!
//! Dialogue immersion (turn lock, L3 feedback, talk-without-action, barks) lives in
//! [`dialogue`] / [`barks`]; legal verbs + anti-injection in [`affordance`].

pub mod affordance;
pub mod barks;
pub mod clock;
pub mod combat;
pub mod crime;
pub mod dialogue;
pub mod guild;
pub mod interaction;
pub mod items;
pub mod memory;
pub mod npc_theft;
pub mod reputation;
pub mod rng;
pub mod schedule;
pub mod secrets;
pub mod survival;
pub mod tavern;
pub mod turn_guard;
pub mod wilds;
pub mod zones;

use crate::content::Content;
use crate::contract::S1Version;
use affordance::InjectionGuard;
use barks::BarkScheduler;
use dialogue::{ConversationManager, L3Feedback};
use interaction::SalienceArbiter;
use items::ItemLedger;
use npc_theft::NpcTheftSystem;
use reputation::Reputation;
use rng::DetRng;
use schedule::{DaySchedule, Tier3Sim};
use secrets::SecretsSystem;
use serde::Serialize;
use serde_json::{Value, json};
use std::collections::HashMap;
use survival::Survival;
use tavern::TavernSystem;
use guild::GuildState;
use std::sync::Arc;
use wilds::{WildConfig, WildernessZone};
use zones::{ZoneGeom, ZoneType};

/// Generic engine-driven modal (fine/arrest prompt, tavern, inn, camp, invites...). The client
/// renders whatever options arrive and answers with `rpg_option {modal_id, option}`.
#[derive(Debug, Clone, Serialize)]
pub struct RpgModal {
    pub modal_id: u64,
    pub kind: String,
    pub title: String,
    pub body: String,
    pub npc_id: Option<String>,
    pub options: Vec<ModalOption>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModalOption {
    pub id: String,
    pub label: String,
    pub enabled: bool,
}

impl ModalOption {
    pub fn new(id: &str, label: impl Into<String>, enabled: bool) -> Self {
        Self {
            id: id.to_string(),
            label: label.into(),
            enabled,
        }
    }
}

/// Counters surfaced in telemetry / tests.
#[derive(Debug, Clone, Default, Serialize)]
pub struct RpgDiagnostics {
    pub talk_without_action: u64,
    pub talk_retries: u64,
    /// Anti-loop / contradiction retries spent by the S2 worker.
    pub anti_loop_retries: u64,
    pub actions_applied: u64,
    pub actions_rejected: u64,
    pub legacy_aliases: u64,
    pub sanitized_lines: u64,
    pub s2_wakes_by_reason: HashMap<String, u64>,
    pub beta_interrupts: u64,
    pub beta_initiates: u64,
    pub gossip_transfers: u64,
}

pub struct RpgState {
    pub seed: u64,
    pub s1_version: S1Version,
    /// Type of the zone the player is in (`town_safe` / `wilderness`).
    pub player_zone: ZoneType,
    /// Content id of the zone the player is in.
    pub zone_id: String,
    /// Geometry / service lookups for the active zone.
    pub geom: ZoneGeom,
    pub guild: GuildState,
    pub survival: Survival,
    pub reputation: Reputation,
    pub ledger: ItemLedger,
    pub wilds: WildernessZone,
    pub tavern: TavernSystem,
    pub secrets: SecretsSystem,
    pub npc_theft: NpcTheftSystem,
    pub arbiter: SalienceArbiter,
    pub conversation: ConversationManager,
    pub feedback: HashMap<String, L3Feedback>,
    pub injection: InjectionGuard,
    pub barks: BarkScheduler,
    pub schedules: HashMap<String, DaySchedule>,
    pub tier3: Tier3Sim,
    pub modal: Option<RpgModal>,
    modal_seq: u64,
    pub rng: DetRng,
    pub diag: RpgDiagnostics,
    pub day: i64,
    pub last_gossip_tick: i64,
    /// npc -> silver the NPC owes Kael (+) / Kael owes the NPC (-).
    pub debts: HashMap<String, i64>,
    /// Tavern invite awaiting the player's answer: (npc, game kind).
    pub pending_invite: Option<(String, tavern::GameKind)>,
    /// Gate entry denied until this tick (bounced back into the wilds).
    pub gate_denied_until: i64,
    pub sleeping: bool,
    /// Player waiting at a town gate for the gate guard's verdict (since tick).
    pub pending_gate: Option<i64>,
    /// The gate guard deciding `pending_gate`.
    pub pending_gate_guard: Option<String>,
    /// Zone of the cottage the player owns (`house_owned`).
    pub owned_cottage_zone: Option<String>,
    /// NPCs the player has accused (npc -> tick).
    pub accused: HashMap<String, i64>,
    /// Unnoticed pickpockets surface later: (tick_due, silver).
    pub purse_notices: Vec<(i64, i64)>,
    pub typing_until: i64,
    pub last_player_pos: [f64; 2],
    pub player_vel: [f64; 2],
    /// Black-market sessions the player has open (fence npc ids).
    pub black_market_open: Option<String>,
    /// Legitimate merchant shop session (npc id) the player has open.
    pub shop_open: Option<String>,
    pub last_survival_minute: f64,
    /// NPCs with an S2 request whose reply has not been applied yet (turn lock).
    pub s2_inflight: std::collections::HashSet<String>,
    /// Last classified Kael line per NPC (dialogue act / hostility / repeat), L3 + gating only.
    pub player_turns: HashMap<String, turn_guard::PlayerTurn>,
}

impl RpgState {
    pub fn new(content: &Content, seed: u64, s1_version: S1Version) -> Self {
        let mut arbiter = SalienceArbiter::default();
        arbiter.reset();
        let mut thieves: Vec<String> = content.npcs.iter().filter(|n| n.has_trait("thief")).map(|n| n.id.clone()).collect();
        thieves.sort();
        let reputation = Reputation { wanted_desc: content.world.player.title.to_lowercase(), ..Default::default() };
        Self {
            seed,
            s1_version,
            player_zone: ZoneType::TownSafe,
            zone_id: content.world.start_zone.clone(),
            geom: ZoneGeom::default(),
            guild: GuildState::new(content, seed),
            survival: Survival::from_player(&content.world.player),
            reputation,
            ledger: ItemLedger::default(),
            wilds: WildernessZone::new(Arc::new(WildConfig::from_content(content)), seed),
            tavern: TavernSystem::new(seed),
            secrets: SecretsSystem::from_content(content),
            npc_theft: NpcTheftSystem::new(seed, thieves),
            arbiter,
            conversation: ConversationManager::default(),
            feedback: HashMap::new(),
            injection: InjectionGuard::default(),
            barks: BarkScheduler::default(),
            schedules: HashMap::new(),
            tier3: Tier3Sim::default(),
            modal: None,
            modal_seq: 0,
            rng: DetRng::new(seed, 0xB0_0C),
            diag: RpgDiagnostics::default(),
            day: 0,
            last_gossip_tick: 0,
            debts: HashMap::new(),
            pending_invite: None,
            gate_denied_until: -1,
            sleeping: false,
            pending_gate: None,
            pending_gate_guard: None,
            owned_cottage_zone: None,
            accused: HashMap::new(),
            purse_notices: Vec::new(),
            typing_until: -1,
            last_player_pos: [0.0, 0.0],
            player_vel: [0.0, 0.0],
            black_market_open: None,
            shop_open: None,
            last_survival_minute: f64::NAN,
            s2_inflight: std::collections::HashSet::new(),
            player_turns: HashMap::new(),
        }
    }

    pub fn feedback_mut(&mut self, npc: &str) -> &mut L3Feedback {
        self.feedback.entry(npc.to_string()).or_default()
    }

    pub fn open_modal(&mut self, kind: &str, title: impl Into<String>, body: impl Into<String>, npc_id: Option<&str>, options: Vec<ModalOption>) -> &RpgModal {
        self.modal_seq += 1;
        self.modal = Some(RpgModal {
            modal_id: self.modal_seq,
            kind: kind.to_string(),
            title: title.into(),
            body: body.into(),
            npc_id: npc_id.map(str::to_string),
            options,
        });
        self.modal.as_ref().expect("just set")
    }

    pub fn close_modal(&mut self) {
        self.modal = None;
    }

    pub fn note_wake(&mut self, reason: dialogue::WakeReason) {
        *self.diag.s2_wakes_by_reason.entry(reason.as_str().to_string()).or_insert(0) += 1;
    }

    pub fn modal_wire(&self) -> Value {
        match self.modal.as_ref() {
            Some(m) => serde_json::to_value(m).unwrap_or(Value::Null),
            None => Value::Null,
        }
    }

    /// Frame payload consumed by the Bevy HUD.
    #[allow(clippy::too_many_arguments)]
    pub fn to_wire(&self, minutes: f64, wanted_level: i32, bounty: i64, heat_state: &str, appearance: &str, partner_name: Option<&str>, partner_thinking: bool) -> Value {
        let s = &self.survival;
        json!({
            "zone": self.player_zone.as_str(),
            "zone_id": self.zone_id,
            "zone_name": self.geom.name,
            "day": self.day + 1,
            "time_block": clock::TimeBlock::from_minutes(minutes).as_str(),
            "clock": clock::hhmm(minutes),
            "night": clock::is_night(minutes),
            "survival": {
                "hunger": s.hunger.round(),
                "thirst": s.thirst.round(),
                "fatigue": s.fatigue.round(),
                "drunk": s.drunk.round(),
                "clothing": s.clothing_label(),
                "house_owned": s.house_owned,
                "inn_room": s.has_inn_room(minutes),
            },
            "appearance": appearance,
            "reputation": {
                "regional": self.reputation.regional,
                "label": self.reputation.label(),
                "wanted_level": wanted_level,
                "bounty": bounty,
                "state": heat_state,
                "posters": self.reputation.posters,
            },
            "stolen_goods": self.ledger.player_stolen_count(),
            "conversation": self.conversation.active.as_ref().map(|c| json!({
                "npc_id": c.npc_id,
                "name": partner_name.unwrap_or(&c.npc_id),
                "turns": c.turns,
                "awaiting_reply": c.awaiting_reply || partner_thinking,
            })),
            "tavern": self.tavern.to_wire(),
            "wilds": if self.player_zone == ZoneType::Wilderness { self.wilds.to_wire(minutes) } else { Value::Null },
            "modal": self.modal_wire(),
            "secrets_known": self.secrets.known_by_player.len(),
            "thefts_unreturned": self.npc_theft.total_unreturned(),
            "tier3_offline": self.tier3.offline_count(),
            "s1_version": self.s1_version.as_str(),
        })
    }
}

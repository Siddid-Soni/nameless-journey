//! Shared client state, engine-message application, keyboard handling and player prediction.

use crate::interp::{
    CollisionWorld, DODGE_STAMINA_COST, NpcVisualFilter, PlayerPredictor, SnapshotBuffer,
};
use crate::net::{NetLink, mono_ms};
use crate::protocol::*;
use crate::sfx::{Sfx, SfxQueue};
use bevy::input::ButtonState;
use bevy::input::keyboard::{Key, KeyboardInput};
use bevy::input::mouse::MouseWheel;
use bevy::prelude::*;
use std::collections::{HashMap, VecDeque};

pub const MAX_TOASTS: usize = 3;
pub const TOAST_LIFE_S: f64 = 3.0;
/// Floating world damage / status callouts.
pub const FLOAT_LIFE_S: f64 = 0.85;
pub const MAX_FLOATERS: usize = 16;
/// Story-branch banner lifetime.
pub const BANNER_LIFE_S: f64 = 5.5;
/// Zone-entry banner lifetime.
pub const ZONE_BANNER_LIFE_S: f64 = 4.0;
/// Pickup / interact reach (m).
pub const PICKUP_RANGE_M: f32 = 1.8;
pub const INTERACT_RANGE_M: f32 = 1.6;
/// Light/heavy attacks aim at a target within this range (m).
pub const ATTACK_AIM_RANGE_M: f32 = 2.6;
pub const LIGHT_ATTACK_GAP_S: f64 = 0.26;
pub const HEAVY_ATTACK_GAP_S: f64 = 0.55;
/// Light-swing stamina when the equipped weapon has no `stamina_cost`; heavy costs 1.6x.
pub const DEFAULT_WEAPON_STAMINA_COST: f32 = 12.0;
pub const HEAVY_STAMINA_MULT: f32 = 1.6;
/// Window in which a light-attack press continues the 3-hit combo.
pub const COMBO_WINDOW_S: f64 = 0.9;
/// Server echoes of Kael's own swing / roll within this window are already presented locally.
pub const LOCAL_ECHO_S: f64 = 0.45;
/// Ambient NPC-to-NPC chatter within this range of Kael is logged as `[Overheard]`.
/// World events starting / resolving within this range get the atmospheric ticker callout.
pub const EVENT_NOTICE_RANGE_M: f32 = 16.0;
pub const EVENT_BANNER_LIFE_S: f64 = 6.0;
/// Wanted / witness HUD flash after a heat transition.
pub const HEAT_FLASH_S: f64 = 1.6;
/// Quickbar slots selectable with `1`-`6` and the mouse wheel.
pub const QUICKBAR_SLOTS: usize = 6;

// ---------------------------------------------------------------------------------------------
// Resources
// ---------------------------------------------------------------------------------------------

#[derive(Resource, Default)]
pub struct Session {
    pub layout: Option<LayoutMeta>,
    /// Bumped on every `world_meta` so static world geometry can be rebuilt.
    pub layout_gen: u32,
    pub latest: Option<WorldStateFrame>,
    pub npc_index: HashMap<String, usize>,
    pub telemetry: Option<Telemetry>,
    pub doors: Vec<DoorState>,
    pub journal: Vec<JournalEntry>,
    /// Focus picked locally by mouse click (takes priority over the server's focus).
    pub client_focus: Option<String>,
    pub frames_received: u64,
}

impl Session {
    pub fn npc(&self, id: &str) -> Option<&NpcState> {
        let f = self.latest.as_ref()?;
        self.npc_index.get(id).and_then(|&i| f.npcs.get(i))
    }

    pub fn beat(&self) -> &str {
        self.latest
            .as_ref()
            .map(|f| f.beat.as_str())
            .unwrap_or("calm")
    }

    /// The NPC that player commands are addressed to (None lets the engine pick the nearest).
    pub fn target_npc(&self) -> Option<String> {
        if let Some(id) = &self.client_focus
            && self.npc_index.contains_key(id)
        {
            return Some(id.clone());
        }
        self.latest
            .as_ref()
            .and_then(|f| f.player.focused_npc_id.clone())
    }

    /// Nearest living NPC within `range` metres, with a slight preference for whoever Kael faces.
    pub fn nearest_npc_facing(&self, player_pos: Vec2, yaw: f32, range: f32) -> Option<&NpcState> {
        let f = self.latest.as_ref()?;
        let fwd = Vec2::new(yaw.cos(), yaw.sin());
        f.npcs
            .iter()
            .filter(|n| !n.downed)
            .filter_map(|n| {
                let diff = Vec2::new(n.pos[0], n.pos[1]) - player_pos;
                let d = diff.length();
                if d > range {
                    return None;
                }
                let align = if d > 1e-4 { (diff / d).dot(fwd).max(0.0) } else { 1.0 };
                Some((n, d - 0.45 * align))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, _)| n)
    }

    /// Smart conversation target: active explicit/server focus if still in range, else nearest facing NPC.
    pub fn chat_target(&self, player_pos: Vec2, yaw: f32) -> Option<String> {
        if let Some(id) = self.target_npc()
            && let Some(n) = self.npc(&id)
            && !n.downed
            && Vec2::new(n.pos[0], n.pos[1]).distance(player_pos) <= 6.8
        {
            return Some(id);
        }
        self.nearest_npc_facing(player_pos, yaw, 6.2).map(|n| n.id.clone())
    }

    /// The NPC shown in the dialogue bar / inspector: explicit focus, else the nearest within 5.5 m.
    pub fn display_npc(&self, player_pos: Vec2) -> Option<&NpcState> {
        if let Some(id) = self.target_npc()
            && let Some(n) = self.npc(&id)
        {
            return Some(n);
        }
        let f = self.latest.as_ref()?;
        f.npcs
            .iter()
            .map(|n| (n, Vec2::new(n.pos[0], n.pos[1]).distance(player_pos)))
            .filter(|(_, d)| *d <= 5.5)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(n, _)| n)
    }

    pub fn player(&self) -> Option<&PlayerState> {
        self.latest.as_ref().map(|f| &f.player)
    }

    pub fn player_downed(&self) -> bool {
        self.player().is_some_and(|p| p.downed)
    }

    pub fn story(&self) -> Option<&StoryState> {
        self.latest.as_ref().map(|f| &f.story)
    }

    /// Nearest ground pickup within `range` metres of `pos`.
    pub fn nearest_pickup(&self, pos: Vec2, range: f32) -> Option<&PickupState> {
        let f = self.latest.as_ref()?;
        f.pickups
            .iter()
            .map(|p| (p, Vec2::new(p.x, p.y).distance(pos)))
            .filter(|(_, d)| *d <= range)
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(p, _)| p)
    }

    /// Interactables with their reach radius: live frame state when present, else layout metadata.
    pub fn interactables(&self) -> Vec<(InteractableState, f32)> {
        let metas: &[InteractableMeta] = self
            .layout
            .as_ref()
            .map(|l| l.interactables.as_slice())
            .unwrap_or(&[]);
        let radius_of = |id: &str| {
            metas
                .iter()
                .find(|m| m.id == id)
                .map(|m| m.radius)
                .filter(|r| *r > 0.05)
                .unwrap_or(INTERACT_RANGE_M)
        };
        match self.latest.as_ref() {
            Some(f) if !f.interactables.is_empty() => f
                .interactables
                .iter()
                .map(|i| (i.clone(), radius_of(&i.id)))
                .collect(),
            _ => metas
                .iter()
                .map(|m| {
                    (
                        InteractableState {
                            id: m.id.clone(),
                            kind: m.kind.clone(),
                            label: m.label.clone(),
                            x: m.x,
                            y: m.y,
                            used: m.used,
                            available: true,
                            prompt: String::new(),
                            prop: m.prop.clone(),
                        },
                        if m.radius > 0.05 { m.radius } else { INTERACT_RANGE_M },
                    )
                })
                .collect(),
        }
    }

    /// Nearest usable (unused + available) interactable whose reach covers `pos`.
    pub fn nearest_interactable(&self, pos: Vec2) -> Option<(InteractableState, f32)> {
        self.interactables()
            .into_iter()
            .filter(|(i, _)| i.available && !i.used)
            .map(|(i, r)| {
                let d = Vec2::new(i.x, i.y).distance(pos);
                (i, r, d)
            })
            .filter(|(_, r, d)| *d <= *r)
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .map(|(i, _, d)| (i, d))
    }

    pub fn backend_label(&self) -> String {
        match self.telemetry.as_ref() {
            Some(t) if t.backend == "live" => {
                if t.s2_status.contains("llamacpp") {
                    "LIVE NEURAL - llama.cpp Q4_K_M + onnx-bridge-v3".to_string()
                } else {
                    "LIVE NEURAL - Qwen3-4B NF4 + onnx-bridge-v3".to_string()
                }
            }
            Some(t) if t.backend == "fast-mock" => "FAST-MOCK".to_string(),
            Some(t) if !t.backend.is_empty() => t.backend.to_uppercase(),
            _ => "AWAITING SERVER".to_string(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineKind {
    Player,
    Npc,
    Interrupt,
    System,
}

#[derive(Debug, Clone)]
pub struct ChatLine {
    pub kind: LineKind,
    pub who: String,
    pub text: String,
    pub npc_id: Option<String>,
    pub streaming: bool,
}

#[derive(Resource, Default)]
pub struct ChatLog {
    pub lines: VecDeque<ChatLine>,
    pub version: u64,
}

impl ChatLog {
    pub fn push(&mut self, line: ChatLine) {
        self.lines.push_back(line);
        while self.lines.len() > 40 {
            self.lines.pop_front();
        }
        self.version += 1;
    }

    fn streaming_line_mut(&mut self, npc_id: &str) -> Option<&mut ChatLine> {
        self.lines
            .iter_mut()
            .rev()
            .take(6)
            .find(|l| l.streaming && l.npc_id.as_deref() == Some(npc_id))
    }
}

#[derive(Debug, Clone)]
pub struct ToastItem {
    pub kind: String,
    pub text: String,
    pub born_s: f64,
}

#[derive(Resource, Default)]
pub struct Toasts {
    pub items: Vec<ToastItem>,
    pub version: u64,
}

impl Toasts {
    pub fn push(&mut self, kind: &str, text: &str, now_s: f64) {
        self.items.push(ToastItem {
            kind: kind.to_string(),
            text: text.to_string(),
            born_s: now_s,
        });
        while self.items.len() > MAX_TOASTS {
            self.items.remove(0);
        }
        self.version += 1;
    }
}

#[derive(Resource, Default)]
pub struct TradeState {
    pub open: Option<TradeOpen>,
    pub version: u64,
}

#[derive(Resource, Default)]
pub struct UiState {
    pub started: bool,
    pub typing: bool,
    pub input: String,
    pub journal_open: bool,
    pub inspector_open: bool,
    pub muted: bool,
    /// Whether the in-game help / controls overlay is open.
    pub help_open: bool,
    /// Whether the client-side social-verb menu is open (`C`).
    pub social_open: bool,
    /// Currently selected quickbar slot (`0..QUICKBAR_SLOTS`), cycled with the mouse wheel or `1`-`6`.
    pub quickbar_selected: usize,
    /// Last `block` state sent to the engine (Ctrl / right mouse held, or a guard-button tap).
    pub blocking_sent: bool,
    /// A clicked guard button holds the block until this time (s).
    pub parry_tap_until: f64,
    /// Last `typing` state sent to the engine so engaged NPCs wait patiently while Kael types.
    pub typing_sent: bool,
    /// Last keepalive timestamp (s) for active typing.
    pub last_typing_ping_s: f64,
}

#[derive(Debug, Clone)]
pub struct BranchBanner {
    pub title: String,
    pub decided_by: String,
    pub reason: String,
    pub born_s: f64,
}

/// Story presentation state (branch banner + ending modal dismissal).
#[derive(Resource, Default)]
pub struct StoryUi {
    pub banner: Option<BranchBanner>,
    pub last_branch: String,
    /// Id of the ending the player chose to keep exploring past.
    pub ending_dismissed: Option<String>,
    pub ending_seen: Option<String>,
    pub was_downed: bool,
    /// A first state frame has established the baseline branch (no banner for it).
    pub branch_seen: bool,
}

impl StoryUi {
    pub fn show_banner(&mut self, title: &str, decided_by: &str, reason: &str, now_s: f64) {
        self.banner = Some(BranchBanner {
            title: title.to_string(),
            decided_by: decided_by.to_string(),
            reason: reason.to_string(),
            born_s: now_s,
        });
    }

    /// Ending modal visible: an ending exists and was not dismissed.
    pub fn ending_open<'a>(&self, session: &'a Session) -> Option<&'a StoryEnding> {
        let e = session.story()?.ending.as_ref()?;
        (self.ending_dismissed.as_deref() != Some(e.id.as_str())).then_some(e)
    }
}

/// Client-side combat cadence (local combo counter / attack rate limiting).
#[derive(Resource, Default)]
pub struct CombatClient {
    pub last_attack_s: f64,
    pub last_light_s: f64,
    pub combo: i32,
    /// World-space (m) cursor position of the last left click; consumed by the next attack.
    pub aim_world: Option<Vec2>,
}

#[derive(Debug, Clone)]
pub struct RingFx {
    pub pos: Vec2,
    pub radius: f32,
    pub kind: String,
    pub born_s: f64,
}

#[derive(Resource, Default)]
pub struct Fx {
    pub rings: Vec<RingFx>,
    pub shake_intensity: f32,
    pub shake_until_s: f64,
    pub shake_duration_s: f64,
    /// npc_id -> time (s) until which the crimson interrupt banner is shown.
    pub interrupt_banners: HashMap<String, f64>,
    /// Energy of the curfew bell swing (decays).
    pub bell_swing: f32,
    /// Combat VFX sprites to spawn this frame (drained by the world renderer).
    pub vfx: Vec<VfxReq>,
    /// Floating world damage / status callouts.
    pub floaters: Vec<FloatText>,
    /// character id -> time (s) until which it flashes red from a hit.
    pub hit_flash: HashMap<String, f64>,
    /// When Kael last swung / rolled locally (dedupes the server's echo of the same action).
    pub local_attack_s: f64,
    pub local_dodge_s: f64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VfxKind {
    Slash1,
    Slash2,
    Heavy,
    Parry,
    Hit,
    Dodge,
}

#[derive(Debug, Clone, Copy)]
pub struct VfxReq {
    pub kind: VfxKind,
    /// World position (m).
    pub pos: Vec2,
    /// Facing (rad, world frame).
    pub yaw: f32,
    pub scale: f32,
}

#[derive(Debug, Clone)]
pub struct FloatText {
    pub text: String,
    pub color: Color,
    /// Character the callout follows (`player` or an NPC id); falls back to `pos`.
    pub anchor: Option<String>,
    pub pos: Vec2,
    pub born_s: f64,
    pub big: bool,
    /// Small horizontal stagger so stacked callouts don't overlap.
    pub dx: f32,
}

pub const FLOAT_DAMAGE: Color = Color::srgb(1.0, 0.38, 0.32);
pub const FLOAT_CRIT: Color = Color::srgb(1.0, 0.2, 0.16);
pub const FLOAT_GOLD: Color = Color::srgb(1.0, 0.86, 0.4);
pub const FLOAT_TEAL: Color = Color::srgb(0.55, 0.85, 0.9);
pub const FLOAT_HEAL: Color = Color::srgb(0.45, 0.95, 0.5);
pub const FLOAT_INFO: Color = Color::srgb(0.93, 0.89, 0.8);

impl Fx {
    pub fn shake(&mut self, intensity: f32, duration_ms: f32, now_s: f64) {
        let d = (duration_ms.max(60.0) / 1000.0) as f64;
        if now_s + d > self.shake_until_s || intensity > self.shake_intensity {
            self.shake_intensity = self.shake_intensity.max(intensity).min(16.0);
            self.shake_until_s = now_s + d;
            self.shake_duration_s = d;
        }
    }

    pub fn float_text(&mut self, text: impl Into<String>, color: Color, anchor: Option<&str>, pos: Vec2, big: bool, now_s: f64) {
        let stacked = self
            .floaters
            .iter()
            .filter(|f| now_s - f.born_s < 0.25 && f.anchor.as_deref() == anchor)
            .count();
        self.floaters.push(FloatText {
            text: text.into(),
            color,
            anchor: anchor.filter(|a| !a.is_empty()).map(str::to_string),
            pos,
            born_s: now_s,
            big,
            dx: [0.0, 14.0, -14.0, 24.0][stacked % 4],
        });
        while self.floaters.len() > MAX_FLOATERS {
            self.floaters.remove(0);
        }
    }

    pub fn spawn_vfx(&mut self, kind: VfxKind, pos: Vec2, yaw: f32, scale: f32) {
        if self.vfx.len() < 24 {
            self.vfx.push(VfxReq {
                kind,
                pos,
                yaw,
                scale,
            });
        }
    }

    /// Current shake amplitude in pixels.
    pub fn shake_amp(&self, now_s: f64) -> f32 {
        if now_s >= self.shake_until_s || self.shake_duration_s <= 0.0 {
            return 0.0;
        }
        let k = ((self.shake_until_s - now_s) / self.shake_duration_s) as f32;
        self.shake_intensity * k * k
    }
}

/// Atmospheric ticker shown when a world encounter starts / resolves near Kael.
#[derive(Debug, Clone)]
pub struct WorldEventBanner {
    pub event_id: String,
    pub title: String,
    pub summary: String,
    pub phase: String,
    pub pos: Vec2,
    pub born_s: f64,
}

/// Wanted / witness flash state for the HUD heat banner.
#[derive(Debug, Clone, Default)]
pub struct HeatFx {
    /// Callout of the last transition (`WITNESS!`, `WANTED!`, `SEARCHING`, `CLEAR`, `STANDOFF`).
    pub label: String,
    pub flash_until_s: f64,
    /// Severity 0 = calm/clear, 1 = amber (searching / hail / standoff), 2 = crimson (witness / wanted).
    pub severity: u8,
}

impl HeatFx {
    pub fn flash(&mut self, label: &str, severity: u8, now_s: f64) {
        self.label = label.to_string();
        self.severity = severity;
        self.flash_until_s = now_s + HEAT_FLASH_S;
    }

    /// 0..1 flash intensity (decays over `HEAT_FLASH_S`).
    pub fn intensity(&self, now_s: f64) -> f32 {
        ((self.flash_until_s - now_s) / HEAT_FLASH_S).clamp(0.0, 1.0) as f32
    }
}

/// Living-world presentation state: event ticker, heat flash, speech tones, curfew hail, lanterns.
#[derive(Resource, Default)]
pub struct WorldFx {
    pub event_banner: Option<WorldEventBanner>,
    pub heat: HeatFx,
    /// npc_id -> (ambient, tone) of that NPC's most recent line (styles bubbles + chat).
    pub speech_tones: HashMap<String, (bool, String)>,
    /// Guard currently challenging Kael for walking after curfew.
    pub curfew_hail: Option<String>,
    /// lantern_id -> time (s) it was lit (flare animation).
    pub lantern_lit_s: HashMap<String, f64>,
}

impl WorldFx {
    pub fn tone_of(&self, npc_id: &str) -> (bool, &str) {
        self.speech_tones
            .get(npc_id)
            .map(|(a, t)| (*a, t.as_str()))
            .unwrap_or((false, ""))
    }

    pub fn event_banner_live(&self, now_s: f64) -> Option<&WorldEventBanner> {
        self.event_banner.as_ref().filter(|b| now_s - b.born_s < EVENT_BANNER_LIFE_S)
    }
}

/// What `X` does right now.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum FineAction {
    /// Yield / pay the fine or bounty to the nearest Watchman.
    Surrender,
    /// Pay a live shakedown's made-up "fee" for the victim (target id, if known).
    PayShakedown(Option<String>),
}

/// Kael owes the Watch something (wanted, unpaid bounty, or a live curfew hail).
pub fn fine_urgent(frame: Option<&WorldStateFrame>, curfew_hail: bool) -> bool {
    curfew_hail
        || frame.is_some_and(|f| f.heat.level > 0 || f.heat.bounty > 0 || f.heat.wanted())
}

/// `X`: settle with the Watch when wanted / hailed; otherwise pay a live shakedown's fee.
pub fn fine_action(frame: Option<&WorldStateFrame>, curfew_hail: bool, target: Option<&str>) -> FineAction {
    if fine_urgent(frame, curfew_hail) {
        return FineAction::Surrender;
    }
    let Some(ev) = frame.and_then(|f| f.live_events().find(|e| e.id.contains("shakedown"))) else {
        return FineAction::Surrender;
    };
    let who = target
        .filter(|t| ev.participants.iter().any(|p| p == t))
        .map(str::to_string)
        .or_else(|| ev.participants.first().cloned());
    FineAction::PayShakedown(who)
}

/// Where a `speech` line goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeechRoute {
    /// Addressed to Kael: chat log + blip.
    Direct,
    /// Ambient chatter / zero-LLM barks: floating pixel bubble over the sprite only. Ambient
    /// lines never enter Kael's dialogue box (no `[Overheard]` spam), whatever the distance.
    BubbleOnly,
}

pub fn route_speech(sp: &Speech, _player_pos: Option<Vec2>) -> SpeechRoute {
    if sp.ambient || sp.bark {
        SpeechRoute::BubbleOnly
    } else {
        SpeechRoute::Direct
    }
}

/// Zone-entry banner shown briefly after a `zone_change` message.
#[derive(Debug, Clone)]
pub struct ZoneBanner {
    pub title: String,
    pub subtitle: String,
    pub born_s: f64,
}

/// Client-side RPG presentation state (modal, NPC status icons, last action result).
#[derive(Resource, Default)]
pub struct RpgClient {
    pub modal: Option<crate::protocol::RpgModalState>,
    pub last_action: Option<(String, f64)>,
    pub zone: String,
    pub zone_banner: Option<ZoneBanner>,
    pub version: u64,
}

#[derive(Resource, Default)]
pub struct PerfStats {
    pub fps: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum UiAction {
    Start,
    Talk,
    Stare,
    Shove,
    Weapon,
    Bribe,
    Beat,
    Journal,
    Inspector,
    Mute,
    Reset,
    Buy(usize),
    CloseTrade,
    FocusInput,
    /// Left mouse: sword swing (3-hit combo).
    Attack,
    /// `Q` / middle mouse: heavy guard-break cleave.
    Heavy,
    /// Action-bar tap: holds the shield guard briefly (Ctrl / RMB blocks while held).
    Parry,
    /// `Space`: dodge roll.
    Dodge,
    /// `1`-`6` / mouse wheel / quickbar click: select a quickbar slot.
    SelectQuickbar(usize),
    /// Quickbar click: select and use slot `i`.
    UseQuickbar(usize),
    /// `F`: use the selected quickbar item.
    UseSelectedQuickbar,
    /// `R`: quick heal (first consumable).
    QuickHeal,
    /// Bag drawer `[Use]` / `[Equip]` for `player.items[i]`.
    UseItem(usize),
    /// Bag drawer `[Show]`: hand / show `player.items[i]` to the focused NPC.
    GiveItem(usize),
    /// Knocked-out overlay: wake at The Tarred Lantern.
    Respawn,
    /// Ending modal: keep exploring.
    DismissEnding,
    /// Social menu: greet the focused NPC.
    Greet,
    /// Social menu: antagonize (escalates over 3 rungs).
    Antagonize,
    /// Social menu: defuse / calm things down.
    Defuse,
    /// Social menu: inquire / ask for a rumor.
    Inquire,
    /// Social menu: surrender / pay fine (or pay a live shakedown's fee when Kael owes nothing).
    Surrender,
    /// `C` open the social-verb menu.
    SocialMenu,
    /// `G` open the Adventurer's Guild desk / contract board (inside the guild hall).
    Guild,
    /// `T` toggle the contract tracker panel.
    GuildTracker,
    /// `F1` toggle the in-game help / controls overlay.
    Help,
    /// `B` steal (stall goods in reach, else pickpocket the person in front of you).
    Steal,
    /// `Z` sleep (inn room / owned cottage / tent / rough in the wilds).
    Sleep,
    /// `V` daily-life menu (eat, drink, cook, rent a room, buy the cottage, change clothes).
    SurvivalMenu,
    /// `X` camp menu (wilderness only: tent, campfire, snare, cook).
    CampMenu,
    /// `` ` `` tavern games (dice, cards, drinking contest, arm wrestling).
    TavernMenu,
    /// Social menu: confront the person in front of you (theft, secrets, cheating).
    Confront,
    /// Social menu: search the spot you stand on for hidden clues.
    Search,
    /// `Esc` close any open modal / panel / chat overlay.
    CloseOverlays,
    /// Choose option `i` of the current RPG modal (keys `1..9` while it is open).
    RpgOption(usize),
    /// Close / dismiss the current RPG modal.
    CloseModal,
    /// Sell black-market row `i` to the fence.
    Sell(usize),
    /// `M` open the nearest merchant's shop.
    Trade,
}

#[derive(Message, Debug, Clone, Copy)]
pub struct UiActionMsg(pub UiAction);

/// Social-verb menu entries (`C`): label + action dispatched on pick.
pub const SOCIAL_OPTIONS: &[(&str, UiAction)] = &[
    ("Greet", UiAction::Greet),
    ("Inquire", UiAction::Inquire),
    ("Defuse", UiAction::Defuse),
    ("Antagonize", UiAction::Antagonize),
    ("Stare", UiAction::Stare),
    ("Shove", UiAction::Shove),
    ("Draw blade", UiAction::Weapon),
    ("Bribe (5s)", UiAction::Bribe),
    ("Confront", UiAction::Confront),
    ("Surrender / pay fine", UiAction::Surrender),
    ("Search", UiAction::Search),
];

/// Social-menu option `i` (0-based).
pub fn social_option(i: usize) -> Option<UiAction> {
    SOCIAL_OPTIONS.get(i).map(|(_, action)| *action)
}

/// Digit `1`-`9` in the social menu -> that option's action.
pub fn social_option_for_digit(code: KeyCode) -> Option<UiAction> {
    let i = match code {
        KeyCode::Digit1 => 0,
        KeyCode::Digit2 => 1,
        KeyCode::Digit3 => 2,
        KeyCode::Digit4 => 3,
        KeyCode::Digit5 => 4,
        KeyCode::Digit6 => 5,
        KeyCode::Digit7 => 6,
        KeyCode::Digit8 => 7,
        KeyCode::Digit9 => 8,
        _ => return None,
    };
    social_option(i)
}

/// Digit `1`-`9` while an engine RPG modal is open -> 0-based option index.
pub fn modal_option_for_digit(code: KeyCode) -> Option<usize> {
    match code {
        KeyCode::Digit1 => Some(0),
        KeyCode::Digit2 => Some(1),
        KeyCode::Digit3 => Some(2),
        KeyCode::Digit4 => Some(3),
        KeyCode::Digit5 => Some(4),
        KeyCode::Digit6 => Some(5),
        KeyCode::Digit7 => Some(6),
        KeyCode::Digit8 => Some(7),
        KeyCode::Digit9 => Some(8),
        _ => None,
    }
}

/// True for the gameplay actions offered by the client-side social menu.
pub fn is_social_option_action(action: UiAction) -> bool {
    matches!(
        action,
        UiAction::Greet
            | UiAction::Inquire
            | UiAction::Defuse
            | UiAction::Antagonize
            | UiAction::Stare
            | UiAction::Shove
            | UiAction::Weapon
            | UiAction::Bribe
            | UiAction::Confront
            | UiAction::Surrender
            | UiAction::Search
    )
}

/// Gameplay key bindings (normal context: not typing, no engine modal/social menu).
pub const NORMAL_BINDINGS: &[(KeyCode, UiAction)] = &[
    (KeyCode::KeyE, UiAction::Talk),
    (KeyCode::Enter, UiAction::FocusInput),
    (KeyCode::KeyQ, UiAction::Heavy),
    (KeyCode::KeyR, UiAction::QuickHeal),
    (KeyCode::KeyF, UiAction::UseSelectedQuickbar),
    (KeyCode::Digit1, UiAction::SelectQuickbar(0)),
    (KeyCode::Digit2, UiAction::SelectQuickbar(1)),
    (KeyCode::Digit3, UiAction::SelectQuickbar(2)),
    (KeyCode::Digit4, UiAction::SelectQuickbar(3)),
    (KeyCode::Digit5, UiAction::SelectQuickbar(4)),
    (KeyCode::Digit6, UiAction::SelectQuickbar(5)),
    (KeyCode::Space, UiAction::Dodge),
    (KeyCode::KeyC, UiAction::SocialMenu),
    (KeyCode::KeyG, UiAction::Guild),
    (KeyCode::KeyT, UiAction::GuildTracker),
    (KeyCode::Tab, UiAction::Journal),
    (KeyCode::KeyX, UiAction::CampMenu),
    (KeyCode::KeyZ, UiAction::Sleep),
    (KeyCode::KeyV, UiAction::SurvivalMenu),
    (KeyCode::Backquote, UiAction::TavernMenu),
    (KeyCode::KeyB, UiAction::Steal),
    (KeyCode::KeyM, UiAction::Trade),
    (KeyCode::Escape, UiAction::CloseOverlays),
    (KeyCode::F1, UiAction::Help),
    (KeyCode::F2, UiAction::Inspector),
    (KeyCode::F3, UiAction::Mute),
    (KeyCode::F4, UiAction::Beat),
    (KeyCode::F5, UiAction::Reset),
];

/// Left-click swings only when gameplay is active and the cursor is not over UI.
pub fn lmb_swings(ui: &UiState, downed: bool, ending_open: bool, over_ui: bool) -> bool {
    ui.started && !ui.typing && !downed && !ending_open && !over_ui
}

/// Step the selected quickbar slot by `dir` (+1 next, -1 previous), wrapping around.
pub fn cycle_quickbar(selected: usize, dir: i32) -> usize {
    let n = QUICKBAR_SLOTS as i32;
    (((selected as i32 + dir) % n + n) % n) as usize
}

// ---------------------------------------------------------------------------------------------
// Plugin
// ---------------------------------------------------------------------------------------------

pub struct StatePlugin;

#[derive(SystemSet, Debug, Clone, PartialEq, Eq, Hash)]
pub enum CoreSet {
    Net,
    Input,
    Simulate,
    Present,
}

impl Plugin for StatePlugin {
    fn build(&self, app: &mut App) {
        app.init_resource::<Session>()
            .init_resource::<RpgClient>()
            .init_resource::<ChatLog>()
            .init_resource::<Toasts>()
            .init_resource::<TradeState>()
            .init_resource::<UiState>()
            .init_resource::<Fx>()
            .init_resource::<PerfStats>()
            .init_resource::<StoryUi>()
            .init_resource::<CombatClient>()
            .init_resource::<WorldFx>()
            .init_resource::<SnapshotBuffer>()
            .init_resource::<NpcVisualFilter>()
            .init_resource::<PlayerPredictor>()
            .insert_resource(CollisionWorld::from_layout(&LayoutMeta::default()))
            .add_message::<UiActionMsg>()
            .configure_sets(
                Update,
                (
                    CoreSet::Net,
                    CoreSet::Input,
                    CoreSet::Simulate,
                    CoreSet::Present,
                )
                    .chain(),
            )
            .add_systems(Update, apply_net_events.in_set(CoreSet::Net))
            .add_systems(
                Update,
                (
                    keyboard_input,
                    mouse_gameplay_input,
                    handle_actions,
                    combat_hold_input,
                    sync_typing_and_focus,
                    predict_player,
                )
                    .chain()
                    .in_set(CoreSet::Input),
            )
            .add_systems(Update, (update_perf, expire_fx));
    }
}

// ---------------------------------------------------------------------------------------------
// Systems
// ---------------------------------------------------------------------------------------------

fn update_perf(time: Res<Time>, mut perf: ResMut<PerfStats>) {
    let dt = time.delta_secs();
    if dt > 0.0 {
        let inst = 1.0 / dt;
        perf.fps = if perf.fps <= 0.0 {
            inst
        } else {
            perf.fps + (inst - perf.fps) * 0.05
        };
    }
}

fn expire_fx(time: Res<Time>, mut fx: ResMut<Fx>, mut toasts: ResMut<Toasts>) {
    let now = time.elapsed_secs_f64();
    fx.rings.retain(|r| now - r.born_s < 1.6);
    fx.interrupt_banners.retain(|_, until| *until > now);
    fx.bell_swing *= (-time.delta_secs() * 0.6).exp();
    fx.floaters.retain(|f| now - f.born_s < FLOAT_LIFE_S);
    fx.hit_flash.retain(|_, until| *until > now);
    let before = toasts.items.len();
    toasts.items.retain(|t| now - t.born_s < TOAST_LIFE_S);
    if toasts.items.len() != before {
        toasts.version += 1;
    }
}

#[allow(clippy::too_many_arguments)]
pub fn apply_net_events(
    time: Res<Time>,
    mut net: ResMut<NetLink>,
    mut session: ResMut<Session>,
    mut buffer: ResMut<SnapshotBuffer>,
    mut predictor: ResMut<PlayerPredictor>,
    mut collision: ResMut<CollisionWorld>,
    mut chat: ResMut<ChatLog>,
    mut toasts: ResMut<Toasts>,
    mut trade: ResMut<TradeState>,
    mut fx: ResMut<Fx>,
    mut sfx: ResMut<SfxQueue>,
    mut story_ui: ResMut<StoryUi>,
    mut harbor: ResMut<WorldFx>,
    mut rpg: ResMut<RpgClient>,
) {
    let now_s = time.elapsed_secs_f64();
    // Bounded per frame so a burst can never stall rendering.
    for _ in 0..512 {
        let Ok(ev) = net.rx.try_recv() else { break };
        match ev {
            NetEvent::Connected => {
                net.connected = true;
                net.last_error.clear();
                toasts.push("info", "Neural engine ready - The Nameless Journey is live.", now_s);
            }
            NetEvent::Disconnected(e) => {
                if net.connected {
                    toasts.push("warn", "Neural engine stopped - see the engine log.", now_s);
                }
                net.connected = false;
                net.last_error = e;
            }
            NetEvent::Msg { msg, recv_ms } => match msg {
                ServerMsg::WorldMeta(meta) => {
                    if let Some(text) = world_meta_log_line(&meta.reason, &meta.layout.title) {
                        chat.push(ChatLine {
                            kind: LineKind::System,
                            who: String::new(),
                            text,
                            npc_id: None,
                            streaming: false,
                        });
                    }
                    *collision = CollisionWorld::from_layout(&meta.layout);
                    session.layout = Some(meta.layout);
                    session.layout_gen += 1;
                    session.journal = meta.journal;
                    buffer.clear();
                    predictor.initialized = false;
                    trade.open = None;
                    trade.version += 1;
                    story_ui.ending_dismissed = None;
                    story_ui.ending_seen = None;
                    story_ui.last_branch.clear();
                    story_ui.banner = None;
                    story_ui.was_downed = false;
                    story_ui.branch_seen = false;
                    fx.floaters.clear();
                    fx.hit_flash.clear();
                    *harbor = WorldFx::default();
                    rpg.zone_banner = None;
                }
                ServerMsg::State(frame) => {
                    if rpg.modal != frame.rpg.modal {
                        rpg.modal = frame.rpg.modal.clone();
                        rpg.version += 1;
                    }
                    rpg.zone = frame.rpg.zone.clone();
                    let flushed = buffer.push(&frame, recv_ms);
                    let server_pos = Vec2::new(frame.player.x, frame.player.y);
                    let server_seq = frame.player.seq.unwrap_or(0);
                    predictor.reconcile(server_pos, server_seq, flushed);
                    if flushed {
                        session.client_focus = None;
                    }
                    session.doors = frame.doors.clone();
                    session.npc_index = frame
                        .npcs
                        .iter()
                        .enumerate()
                        .map(|(i, n)| (n.id.clone(), i))
                        .collect();
                    on_story_and_vitals(&frame, &mut story_ui, &mut fx, &mut sfx, &mut chat, now_s);
                    // Bubble tone only lives as long as the line is on screen.
                    harbor
                        .speech_tones
                        .retain(|id, _| frame.npcs.iter().any(|n| &n.id == id && n.speaking));
                    session.latest = Some(*frame);
                    session.frames_received += 1;
                }
                ServerMsg::CombatEvent(ev) => on_combat_event(&ev, &mut fx, &mut sfx, &predictor, now_s),
                ServerMsg::StoryBranch(b) => {
                    let title = if b.title.is_empty() { pretty_id(&b.branch) } else { b.title.clone() };
                    story_ui.show_banner(&title, &b.decided_by, &b.reason, now_s);
                    if !b.branch.is_empty() {
                        story_ui.last_branch = b.branch.clone();
                    }
                    let by = if b.decided_by.is_empty() { String::new() } else { format!(" - decided by {}", pretty_id(&b.decided_by)) };
                    chat.push(ChatLine {
                        kind: LineKind::System,
                        who: String::new(),
                        text: format!("-- STORY BRANCH: {title}{by} --"),
                        npc_id: None,
                        streaming: false,
                    });
                    sfx.play(Sfx::Branch);
                    fx.shake(3.0, 260.0, now_s);
                }
                ServerMsg::Telemetry(t) => session.telemetry = Some(t),
                ServerMsg::SpeechToken(tok) => {
                    // Streaming tokens are always a direct reply to Kael.
                    harbor.speech_tones.insert(tok.npc_id.clone(), (false, String::new()));
                    if let Some(line) = chat.streaming_line_mut(&tok.npc_id) {
                        line.text = tok.text.clone();
                    } else {
                        chat.push(ChatLine {
                            kind: LineKind::Npc,
                            who: tok.name.clone(),
                            text: tok.text.clone(),
                            npc_id: Some(tok.npc_id.clone()),
                            streaming: true,
                        });
                    }
                    chat.version += 1;
                    sfx.play(Sfx::Blip);
                }
                ServerMsg::Speech(sp) if route_speech(&sp, None) == SpeechRoute::BubbleOnly => {
                    // Bubble only (rendered from the NPC's frame speech text); never the chat log.
                    harbor.speech_tones.insert(sp.npc_id.clone(), (true, sp.tone.clone()));
                    if sp.loud || sp.tone == "shout" {
                        fx.shake(1.5, 110.0, now_s);
                    }
                }
                ServerMsg::Speech(mut sp) => {
                    // Never render stage directions / asterisk narration in the dialogue box.
                    let Some(clean) = crate::protocol::strip_stage_directions(&sp.text) else { continue };
                    sp.text = clean;
                    harbor.speech_tones.insert(sp.npc_id.clone(), (false, sp.tone.clone()));
                    if let Some(line) = chat.streaming_line_mut(&sp.npc_id) {
                        line.text = sp.text.clone();
                        line.streaming = false;
                    } else {
                        chat.push(ChatLine {
                            kind: LineKind::Npc,
                            who: sp.name.clone(),
                            text: sp.text.clone(),
                            npc_id: Some(sp.npc_id.clone()),
                            streaming: false,
                        });
                    }
                    chat.version += 1;
                    sfx.play(Sfx::Blip);
                    if sp.loud {
                        fx.shake(3.0, 140.0, now_s);
                    }
                }
                ServerMsg::Interrupt(iv) => {
                    if let Some(line) = chat.streaming_line_mut(&iv.npc_id) {
                        line.streaming = false;
                        if !iv.clipped_text.is_empty() {
                            line.text = format!("{}--", iv.clipped_text);
                        }
                    }
                    chat.push(ChatLine {
                        kind: LineKind::Interrupt,
                        who: iv.name.clone(),
                        text: format!("[INTERRUPT] {} ({})", iv.name, iv.reason.replace('_', " ")),
                        npc_id: Some(iv.npc_id.clone()),
                        streaming: false,
                    });
                    fx.interrupt_banners.insert(iv.npc_id.clone(), now_s + 2.4);
                    fx.shake(4.0, 160.0, now_s);
                    sfx.play(Sfx::Sting);
                }
                ServerMsg::AcousticRing(r) => {
                    if r.kind == "bell" {
                        fx.bell_swing = 1.0;
                        sfx.play(Sfx::Bell);
                    }
                    if fx.rings.len() < 48 {
                        fx.rings.push(RingFx {
                            pos: Vec2::new(r.x, r.y),
                            radius: r.radius,
                            kind: r.kind,
                            born_s: now_s,
                        });
                    }
                }
                ServerMsg::TradeOpen(t) => {
                    trade.open = Some(t);
                    trade.version += 1;
                    sfx.play(Sfx::Coin);
                }
                ServerMsg::DoorState(d) => {
                    if let Some(ds) = session.doors.iter_mut().find(|x| x.id == d.door_id) {
                        ds.is_open = d.is_open;
                        ds.locked = d.locked;
                    } else {
                        session.doors.push(DoorState {
                            id: d.door_id.clone(),
                            locked: d.locked,
                            is_open: d.is_open,
                        });
                    }
                    if let Some(f) = session.latest.as_mut()
                        && let Some(ds) = f.doors.iter_mut().find(|x| x.id == d.door_id)
                    {
                        ds.is_open = d.is_open;
                        ds.locked = d.locked;
                    }
                    sfx.play(Sfx::Gate);
                    fx.shake(2.5, 120.0, now_s);
                }
                ServerMsg::StallState(s) => {
                    if let Some(f) = session.latest.as_mut()
                        && let Some(st) = f.stalls.iter_mut().find(|x| x.id == s.stall_id)
                    {
                        st.shuttered = s.shuttered;
                    }
                    if trade.open.as_ref().is_some_and(|t| t.npc_id == s.npc_id) {
                        trade.open = None;
                        trade.version += 1;
                    }
                }
                ServerMsg::JournalEntry(j) => {
                    session.journal.push(j.entry);
                    let n = session.journal.len();
                    if n > 40 {
                        session.journal.drain(0..n - 40);
                    }
                }
                ServerMsg::Toast(t) => {
                    match t.kind.as_str() {
                        "coin" => sfx.play(Sfx::Coin),
                        "pickup" | "item" | "loot" => sfx.play(Sfx::Pickup),
                        "heal" => sfx.play(Sfx::Heal),
                        "story" | "branch" => sfx.play(Sfx::Branch),
                        _ => {}
                    }
                    toasts.push(&t.kind, &t.text, now_s);
                }
                ServerMsg::CameraShake(c) => fx.shake(c.intensity, c.duration_ms, now_s),
                ServerMsg::WorldEvent(ev) => {
                    let me = player_pos(&predictor, &session);
                    if let Some(f) = session.latest.as_mut() {
                        upsert_event(f, &ev);
                    }
                    on_world_event(&ev, me, &mut harbor, &mut sfx, now_s);
                }
                ServerMsg::HeatEvent(ev) => {
                    if let Some(f) = session.latest.as_mut() {
                        f.heat = ev.heat();
                    }
                    on_heat_event(&ev, &mut harbor, &mut fx, &mut sfx, player_pos(&predictor, &session), now_s);
                }
                ServerMsg::LanternLit(l) => {
                    if let Some(f) = session.latest.as_mut()
                        && !f.lit_lanterns.contains(&l.lantern_id)
                    {
                        f.lit_lanterns.push(l.lantern_id.clone());
                    }
                    let at = session
                        .layout
                        .as_ref()
                        .and_then(|lay| lay.lanterns.iter().find(|x| x.id == l.lantern_id))
                        .map(|x| Vec2::new(x.x, x.y));
                    on_lantern_lit(&l, at, &mut harbor, &mut fx, &mut sfx, now_s);
                }
                ServerMsg::Clock(c) => {
                    if let Some(f) = session.latest.as_mut()
                        && !c.label.is_empty()
                    {
                        f.clock_label = c.label.clone();
                    }
                }
                ServerMsg::NpcReaction(r) => on_npc_reaction(&r, &mut fx, &mut sfx, now_s),
                ServerMsg::SocialVerb(v) => {
                    let at = session.npc(&v.target_npc_id).map(|n| Vec2::new(n.pos[0], n.pos[1])).unwrap_or_default();
                    on_social_verb(&v, at, &mut fx, &mut sfx, now_s);
                }
                ServerMsg::NpcIcon(ic) => {
                    // S1 whisper_icon / emote_social and stripped narration: a subtle glyph over the sprite.
                    let at = session.npc(&ic.npc_id).map(|n| Vec2::new(n.pos[0], n.pos[1])).unwrap_or_default();
                    let (glyph, col) = npc_icon_glyph(&ic.icon);
                    fx.float_text(glyph, col, Some(&ic.npc_id), at, false, now_s);
                }
                ServerMsg::RpgModal(m) => {
                    rpg.modal = m.modal;
                    rpg.version += 1;
                    if rpg.modal.is_some() {
                        sfx.play(Sfx::Blip);
                    }
                }
                ServerMsg::ActionResult(a) => {
                    let name = session.npc(&a.npc_id).map(|n| n.name.clone()).unwrap_or_else(|| a.npc_id.clone());
                    chat.push(ChatLine {
                        kind: LineKind::System,
                        who: String::new(),
                        text: format!("-> {name}: {}", pretty_id(&a.cmd)),
                        npc_id: Some(a.npc_id.clone()),
                        streaming: false,
                    });
                    rpg.last_action = Some((format!("{name}: {}", pretty_id(&a.cmd)), now_s));
                }
                ServerMsg::ZoneChange(z) => {
                    rpg.zone = z.zone.clone();
                    predictor.initialized = false;
                    buffer.clear();
                    let title = if z.banner.trim().is_empty() { z.name.to_uppercase() } else { z.banner.to_uppercase() };
                    let subtitle = if z.name.trim().is_empty() { String::new() } else { z.name.clone() };
                    rpg.zone_banner = Some(ZoneBanner { title, subtitle, born_s: now_s });
                    rpg.version += 1;
                }
                ServerMsg::Unknown => {}
            },
        }
    }
}


/// `grain_hoard_chest` -> `Grain hoard chest`.
pub fn pretty_id(s: &str) -> String {
    let t = s.replace('_', " ");
    let mut c = t.chars();
    match c.next() {
        Some(f) => f.to_uppercase().collect::<String>() + c.as_str(),
        None => String::new(),
    }
}

/// ASCII glyph + tint for an NPC status icon (fonts are ASCII-safe).
pub fn npc_icon_glyph(icon: &str) -> (&'static str, Color) {
    match icon {
        "whisper" => ("( ... )", FLOAT_MUTED),
        "suspicious" => ("?!", FLOAT_AMBER),
        _ => ("~ * ~", FLOAT_TEAL),
    }
}

fn player_pos(predictor: &PlayerPredictor, session: &Session) -> Option<Vec2> {
    if predictor.initialized {
        Some(predictor.pos)
    } else {
        session.player().map(|p| Vec2::new(p.x, p.y))
    }
}

/// Mirror a `world_event` into the cached frame so beacons / callouts react before the next frame.
fn upsert_event(frame: &mut WorldStateFrame, ev: &WorldEventEvt) {
    if ev.event_id.is_empty() {
        return;
    }
    let st = ActiveEventState {
        id: ev.event_id.clone(),
        title: ev.title.clone(),
        phase: ev.phase.clone(),
        pos: ev.pos,
        participants: ev.participants.clone(),
        summary: ev.summary.clone(),
    };
    match frame.active_events.iter_mut().find(|e| e.id == ev.event_id) {
        Some(e) => *e = st,
        None => frame.active_events.push(st),
    }
}

/// Atmospheric ticker + horn for encounters that start / end within earshot.
pub fn on_world_event(ev: &WorldEventEvt, me: Option<Vec2>, harbor: &mut WorldFx, sfx: &mut SfxQueue, now_s: f64) {
    let pos = Vec2::new(ev.pos[0], ev.pos[1]);
    let near = me.is_none_or(|p| p.distance(pos) <= EVENT_NOTICE_RANGE_M);
    let notable = matches!(ev.phase.as_str(), "started" | "resolved" | "interrupted");
    if !near || !notable || ev.title.is_empty() {
        return;
    }
    harbor.event_banner = Some(WorldEventBanner {
        event_id: ev.event_id.clone(),
        title: ev.title.clone(),
        summary: ev.summary.clone(),
        phase: ev.phase.clone(),
        pos,
        born_s: now_s,
    });
    if ev.phase == "started" {
        sfx.play(Sfx::Event);
    }
}

pub const FLOAT_WANTED: Color = Color::srgb(1.0, 0.24, 0.2);
pub const FLOAT_AMBER: Color = Color::srgb(1.0, 0.66, 0.26);
pub const FLOAT_MUTED: Color = Color::srgb(0.62, 0.68, 0.8);

/// Law transitions: HUD flash, floating callout over Kael (or the guard / witness), SFX.
pub fn on_heat_event(ev: &HeatEventEvt, harbor: &mut WorldFx, fx: &mut Fx, sfx: &mut SfxQueue, me: Option<Vec2>, now_s: f64) {
    let at = me.unwrap_or_default();
    let anchor_or = |id: &str| if id.is_empty() { Some("player".to_string()) } else { Some(id.to_string()) };
    // (label, color, severity, anchor, big)
    let call: Option<(&str, Color, u8, Option<String>, bool)> = match ev.kind.as_str() {
        "crime" if ev.state == "wanted" || ev.level > 0 => {
            sfx.play(Sfx::Wanted);
            fx.shake(4.0, 220.0, now_s);
            Some(("WANTED!", FLOAT_WANTED, 2, Some("player".into()), true))
        }
        "crime" => {
            sfx.play(Sfx::Witness);
            Some(("WITNESS!", FLOAT_WANTED, 2, Some("player".into()), true))
        }
        "reported" | "heat_up" => {
            sfx.play(Sfx::Wanted);
            fx.shake(4.0, 220.0, now_s);
            Some(("WANTED!", FLOAT_WANTED, 2, Some("player".into()), true))
        }
        "spotted" => {
            sfx.play(Sfx::Witness);
            Some(("SPOTTED!", FLOAT_WANTED, 2, Some("player".into()), true))
        }
        "searching" => {
            sfx.play(Sfx::Sting);
            Some(("SEARCHING", FLOAT_AMBER, 1, Some("player".into()), false))
        }
        "stand_down" | "witnesses_gone" | "witness_bribed" | "witness_defused" => {
            sfx.play(Sfx::Defuse);
            let who = if ev.kind.starts_with("witness_") { anchor_or(&ev.witness) } else { Some("player".into()) };
            Some(("CLEAR", FLOAT_TEAL, 0, who, false))
        }
        "witness_intimidated" => {
            sfx.play(Sfx::Antagonize);
            Some(("SILENCED", FLOAT_MUTED, 0, anchor_or(&ev.witness), false))
        }
        "standoff" if ev.stage <= 0 => {
            sfx.play(Sfx::Defuse);
            Some(("STAND DOWN", FLOAT_TEAL, 0, anchor_or(&ev.guard), false))
        }
        "standoff" => {
            sfx.play(if ev.stage >= 3 { Sfx::Wanted } else { Sfx::Witness });
            let sev = if ev.stage >= 2 { 2 } else { 1 };
            let col = if ev.stage >= 2 { FLOAT_WANTED } else { FLOAT_AMBER };
            Some(("STANDOFF", col, sev, anchor_or(&ev.guard), ev.stage >= 2))
        }
        "curfew_hail" => {
            harbor.curfew_hail = Some(ev.guard.clone());
            sfx.play(Sfx::Witness);
            Some(("CURFEW HAIL", FLOAT_AMBER, 1, anchor_or(&ev.guard), true))
        }
        "curfew_resolved" => {
            harbor.curfew_hail = None;
            if matches!(ev.how.as_str(), "pass" | "paid" | "bribed" | "defused") {
                sfx.play(Sfx::Defuse);
                Some(("CLEAR", FLOAT_TEAL, 0, Some("player".into()), false))
            } else {
                None
            }
        }
        "surrender" => {
            harbor.curfew_hail = None;
            sfx.play(Sfx::Coin);
            Some(("SETTLED", FLOAT_GOLD, 0, Some("player".into()), false))
        }
        _ => None,
    };
    if let Some((label, color, sev, anchor, big)) = call {
        harbor.heat.flash(label, sev, now_s);
        fx.float_text(label, color, anchor.as_deref(), at, big, now_s);
    }
}

/// Eamon trims a lantern: spark, flare and a breathy match whoosh.
pub fn on_lantern_lit(l: &LanternLitEvt, at: Option<Vec2>, harbor: &mut WorldFx, fx: &mut Fx, sfx: &mut SfxQueue, now_s: f64) {
    harbor.lantern_lit_s.insert(l.lantern_id.clone(), now_s);
    sfx.play(Sfx::Lantern);
    if let Some(p) = at {
        // The flame sits ~1.2 m above the post's foot.
        fx.spawn_vfx(VfxKind::Hit, p + Vec2::new(0.0, 1.2), 0.0, 0.55);
    }
}

/// Kael barged into someone: a subtle screen nudge and a cloth thump.
pub fn on_npc_reaction(r: &NpcReactionEvt, fx: &mut Fx, sfx: &mut SfxQueue, now_s: f64) {
    if r.kind == "bump" {
        sfx.play(Sfx::Bump);
        fx.shake(if r.count >= 3 { 3.0 } else { 1.6 }, 110.0, now_s);
    }
}

/// Audio + a small callout over the NPC Kael just greeted / provoked / calmed.
pub fn on_social_verb(v: &SocialVerbEvt, at: Vec2, fx: &mut Fx, sfx: &mut SfxQueue, now_s: f64) {
    let anchor = (!v.target_npc_id.is_empty()).then_some(v.target_npc_id.as_str());
    let (s, label, color) = match v.verb.as_str() {
        "greet" => (Sfx::Greet, "GREETED".to_string(), FLOAT_TEAL),
        "antagonize" => (Sfx::Antagonize, format!("PROVOKED {}/3", v.rung.clamp(1, 3)), FLOAT_AMBER),
        "defuse" => (Sfx::Defuse, "CALMED".to_string(), FLOAT_TEAL),
        "pay" => (Sfx::Coin, "PAID".to_string(), FLOAT_GOLD),
        "inquire" => (Sfx::Blip, "ASKED".to_string(), FLOAT_INFO),
        _ => return,
    };
    sfx.play(s);
    fx.float_text(label, color, anchor, at, false, now_s);
}

/// Branch / ending / knock-out transitions derived from consecutive state frames (works even
/// when the engine sends no explicit `story_branch` event).
fn on_story_and_vitals(
    frame: &WorldStateFrame,
    story_ui: &mut StoryUi,
    fx: &mut Fx,
    sfx: &mut SfxQueue,
    chat: &mut ChatLog,
    now_s: f64,
) {
    let st = &frame.story;
    let baseline = !story_ui.branch_seen;
    story_ui.branch_seen = true;
    if !st.branch.is_empty() && st.branch != story_ui.last_branch {
        story_ui.last_branch = st.branch.clone();
        let recent = story_ui.banner.as_ref().is_some_and(|b| now_s - b.born_s < 2.0);
        if !baseline && !recent {
            let title = if st.branch_title.is_empty() { pretty_id(&st.branch) } else { st.branch_title.clone() };
            story_ui.show_banner(&title, "", &st.summary, now_s);
            sfx.play(Sfx::Branch);
        }
    }
    match &st.ending {
        Some(e) if story_ui.ending_seen.as_deref() != Some(e.id.as_str()) => {
            story_ui.ending_seen = Some(e.id.clone());
            sfx.play(Sfx::Branch);
            sfx.play(Sfx::Bell);
            fx.bell_swing = 1.0;
            chat.push(ChatLine {
                kind: LineKind::System,
                who: String::new(),
                text: format!("-- ENDING: {} --", if e.title.is_empty() { pretty_id(&e.id) } else { e.title.clone() }),
                npc_id: None,
                streaming: false,
            });
        }
        None => story_ui.ending_seen = None,
        _ => {}
    }
    let downed = frame.player.downed;
    if downed && !story_ui.was_downed {
        fx.shake(7.0, 320.0, now_s);
        sfx.play(Sfx::Hit);
        sfx.play(Sfx::Sting);
    }
    story_ui.was_downed = downed;
}

/// System chat line for a `world_meta` (`reason`: `init` | `zone_change` | `reset`).
pub fn world_meta_log_line(reason: &str, title: &str) -> Option<String> {
    match reason {
        "reset" => Some("-- The Nameless Journey resets --".to_string()),
        "zone_change" => Some(format!("-- Entered {title} --")),
        _ => None,
    }
}

fn attacker_pos(ev: &CombatEvent, predictor: &PlayerPredictor) -> Vec2 {
    if ev.attacker_id == "player" && predictor.initialized && ev.x == 0.0 && ev.y == 0.0 {
        predictor.pos
    } else {
        Vec2::new(ev.x, ev.y)
    }
}

/// Present one authoritative combat event: VFX sprites, SFX, floating callouts, flashes, shake.
pub fn on_combat_event(ev: &CombatEvent, fx: &mut Fx, sfx: &mut SfxQueue, predictor: &PlayerPredictor, now_s: f64) {
    let pos = attacker_pos(ev, predictor);
    let fwd = Vec2::new(ev.yaw.cos(), ev.yaw.sin());
    let by_player = ev.attacker_id == "player";
    let swing_echo = by_player && now_s - fx.local_attack_s < LOCAL_ECHO_S;
    let victim = if ev.target_id.is_empty() { None } else { Some(ev.target_id.as_str()) };
    let actor = if ev.attacker_id.is_empty() { None } else { Some(ev.attacker_id.as_str()) };
    let label = ev.label.trim();
    match ev.kind.as_str() {
        "slash" | "light" | "attack" | "swing" => {
            if !swing_echo {
                let k = if ev.combo % 2 == 0 { VfxKind::Slash2 } else { VfxKind::Slash1 };
                fx.spawn_vfx(k, pos + fwd * 0.45, ev.yaw, if ev.combo >= 3 { 1.25 } else { 1.0 });
                sfx.play(Sfx::Slash);
            }
        }
        "heavy" | "heavy_cleave" | "cleave" => {
            if !swing_echo {
                fx.spawn_vfx(VfxKind::Heavy, pos + fwd * 0.5, ev.yaw, 1.0);
                sfx.play(Sfx::Heavy);
            }
        }
        "hit" | "damage" | "monster_hit" | "player_hit" => {
            let at = Vec2::new(ev.x, ev.y);
            fx.spawn_vfx(VfxKind::Hit, at, ev.yaw, if ev.damage >= 28.0 { 1.3 } else { 1.0 });
            sfx.play(Sfx::Hit);
            if let Some(v) = victim {
                fx.hit_flash.insert(v.to_string(), now_s + 0.16);
            }
            let crit = ev.damage >= 28.0 || ev.combo >= 3;
            if ev.damage > 0.0 {
                let txt = format!("-{:.0}{}", ev.damage, if crit { "!" } else { "" });
                fx.float_text(txt, if crit { FLOAT_CRIT } else { FLOAT_DAMAGE }, victim, at, crit, now_s);
            }
            if !label.is_empty() {
                fx.float_text(label.to_uppercase(), FLOAT_GOLD, victim, at, false, now_s);
            }
            let player_hit = ev.target_id == "player";
            fx.shake(if player_hit { 5.0 } else if crit { 3.0 } else { 1.6 }, if player_hit { 200.0 } else { 110.0 }, now_s);
        }
        "parry" | "parried" => {
            let at = Vec2::new(ev.x, ev.y);
            fx.spawn_vfx(VfxKind::Parry, at, ev.yaw, 1.0);
            sfx.play(Sfx::Parry);
            fx.float_text(if label.is_empty() { "PARRY!".to_string() } else { label.to_uppercase() }, FLOAT_GOLD, victim.or(actor), at, true, now_s);
            fx.shake(7.0, 190.0, now_s);
        }
        "block" | "blocked" | "player_block" => {
            sfx.play(Sfx::Block);
            let txt = if ev.damage > 0.0 { format!("-{:.0} BLOCKED", ev.damage) } else { "BLOCKED".to_string() };
            fx.float_text(txt, FLOAT_TEAL, victim.or(actor), Vec2::new(ev.x, ev.y), false, now_s);
            fx.shake(2.0, 90.0, now_s);
        }
        "dodge" | "evade" | "roll" => {
            let local_echo = by_player && now_s - fx.local_dodge_s < LOCAL_ECHO_S + 0.1;
            if !local_echo {
                fx.spawn_vfx(VfxKind::Dodge, pos, ev.yaw, 1.0);
                sfx.play(Sfx::Dodge);
            }
            if !by_player || victim.is_some() || !label.is_empty() {
                fx.float_text(if label.is_empty() { "DODGE!".to_string() } else { label.to_uppercase() }, FLOAT_TEAL, actor, pos, false, now_s);
            }
        }
        "stagger" | "staggered" | "guard_break" => {
            fx.float_text(if label.is_empty() { "STAGGERED".to_string() } else { label.to_uppercase() }, FLOAT_GOLD, victim.or(actor), Vec2::new(ev.x, ev.y), false, now_s);
            fx.shake(2.5, 120.0, now_s);
        }
        "ko" | "downed" | "knockout" | "knocked_out" => {
            fx.float_text("KO!", FLOAT_CRIT, victim.or(actor), Vec2::new(ev.x, ev.y), true, now_s);
            sfx.play(Sfx::Hit);
            fx.shake(6.0, 260.0, now_s);
        }
        "heal" => {
            let amount = if ev.damage.abs() > 0.0 { format!("+{:.0} HP", ev.damage.abs()) } else { "+HP".to_string() };
            fx.float_text(if label.is_empty() { amount } else { label.to_string() }, FLOAT_HEAL, victim.or(actor), pos, false, now_s);
            sfx.play(Sfx::Heal);
        }
        "miss" | "whiff" | "npc_whiff" => fx.float_text("MISS", FLOAT_INFO, victim.or(actor), Vec2::new(ev.x, ev.y), false, now_s),
        "surrender" | "surrendered" => fx.float_text("YIELDS!", FLOAT_TEAL, actor.or(victim), pos, true, now_s),
        "pickup" | "loot" | "gather" => {
            sfx.play(Sfx::Pickup);
            if !label.is_empty() {
                fx.float_text(label.to_string(), FLOAT_GOLD, actor, pos, false, now_s);
            }
        }
        "consume" | "npc_hostile" | "npc_windup" | "player_downed" => {}
        "respawn" => {
            sfx.play(Sfx::Heal);
            fx.float_text("BACK ON YOUR FEET", FLOAT_TEAL, Some("player"), pos, false, now_s);
        }
        _ => {
            if !label.is_empty() {
                fx.float_text(label.to_uppercase(), FLOAT_INFO, victim.or(actor), pos, false, now_s);
            }
        }
    }
}

fn movement_blocked(ui: &UiState) -> bool {
    !ui.started || ui.typing
}

#[allow(clippy::too_many_arguments)]
pub fn keyboard_input(
    time: Res<Time>,
    mut events: MessageReader<KeyboardInput>,
    mut ui: ResMut<UiState>,
    mut actions: MessageWriter<UiActionMsg>,
    net: Res<NetLink>,
    session: Res<Session>,
    predictor: Res<PlayerPredictor>,
    mut chat: ResMut<ChatLog>,
    mut toasts: ResMut<Toasts>,
    story_ui: Res<StoryUi>,
    rpg: Res<RpgClient>,
) {
    let now_s = time.elapsed_secs_f64();
    let downed = session.player_downed();
    let ending_open = story_ui.ending_open(&session).is_some();
    for ev in events.read() {
        if ev.state != ButtonState::Pressed {
            continue;
        }
        if !ui.started {
            if matches!(ev.key_code, KeyCode::Enter | KeyCode::Space) {
                actions.write(UiActionMsg(UiAction::Start));
            }
            continue;
        }
        if ui.typing {
            match &ev.logical_key {
                Key::Enter => {
                    let text = ui.input.trim().to_string();
                    ui.input.clear();
                    ui.typing = false;
                    if !text.is_empty() {
                        if net.connected {
                            let target = session.chat_target(predictor.pos, predictor.yaw);
                            net.send(cmd_chat(&text, target.as_deref()));
                            chat.push(ChatLine {
                                kind: LineKind::Player,
                                who: "Kael".into(),
                                text,
                                npc_id: None,
                                streaming: false,
                            });
                        } else {
                            toasts.push("warn", "Engine not ready - message not sent.", now_s);
                        }
                    }
                }
                Key::Escape => {
                    ui.typing = false;
                    ui.input.clear();
                }
                Key::Backspace => {
                    ui.input.pop();
                }
                _ => {
                    let typed =
                        ev.text
                            .as_ref()
                            .map(|t| t.to_string())
                            .or_else(|| match &ev.logical_key {
                                Key::Character(c) => Some(c.to_string()),
                                Key::Space => Some(" ".to_string()),
                                _ => None,
                            });
                    if let Some(t) = typed {
                        for c in t.chars().filter(|c| !c.is_control()) {
                            if ui.input.chars().count() < 200 {
                                ui.input.push(c);
                            }
                        }
                    }
                }
            }
            continue;
        }
        // RPG modal (fine/arrest, guild, tavern, camp, inn...) owns the digit keys while open.
        if rpg.modal.is_some() && !downed && !ending_open {
            let action = modal_option_for_digit(ev.key_code)
                .map(UiAction::RpgOption)
                .or(match ev.key_code {
                    KeyCode::Escape => Some(UiAction::CloseModal),
                    KeyCode::F1 => Some(UiAction::Help),
                    KeyCode::F2 => Some(UiAction::Inspector),
                    KeyCode::F3 => Some(UiAction::Mute),
                    KeyCode::F4 => Some(UiAction::Beat),
                    KeyCode::F5 => Some(UiAction::Reset),
                    _ => None,
                });
            if let Some(a) = action {
                actions.write(UiActionMsg(a));
            }
            continue;
        }
        // Ending card is modal: only its own controls respond.
        if ending_open {
            ui.social_open = false;
            let action = match ev.key_code {
                KeyCode::Enter | KeyCode::Escape | KeyCode::KeyE => Some(UiAction::DismissEnding),
                KeyCode::F1 => Some(UiAction::Help),
                KeyCode::F2 => Some(UiAction::Inspector),
                KeyCode::F3 => Some(UiAction::Mute),
                KeyCode::F4 => Some(UiAction::Beat),
                KeyCode::F5 => Some(UiAction::Reset),
                _ => None,
            };
            if let Some(a) = action {
                actions.write(UiActionMsg(a));
            }
            continue;
        }
        if downed {
            ui.social_open = false;
            let action = match ev.key_code {
                KeyCode::Enter | KeyCode::KeyE => Some(UiAction::Respawn),
                KeyCode::Tab => Some(UiAction::Journal),
                KeyCode::F1 => Some(UiAction::Help),
                KeyCode::F2 => Some(UiAction::Inspector),
                KeyCode::F3 => Some(UiAction::Mute),
                KeyCode::F4 => Some(UiAction::Beat),
                KeyCode::F5 => Some(UiAction::Reset),
                _ => None,
            };
            if let Some(a) = action {
                actions.write(UiActionMsg(a));
            }
            continue;
        }
        // Client-side social menu (`C`): 1-9 pick options, Esc/C close, F1-F5 stay global.
        if ui.social_open {
            let action = social_option_for_digit(ev.key_code).or(match ev.key_code {
                KeyCode::Escape | KeyCode::KeyC => Some(UiAction::CloseOverlays),
                KeyCode::F1 => Some(UiAction::Help),
                KeyCode::F2 => Some(UiAction::Inspector),
                KeyCode::F3 => Some(UiAction::Mute),
                KeyCode::F4 => Some(UiAction::Beat),
                KeyCode::F5 => Some(UiAction::Reset),
                _ => None,
            });
            if let Some(a) = action {
                actions.write(UiActionMsg(a));
            }
            continue;
        }
        if let Some(a) = normal_action(ev.key_code) {
            actions.write(UiActionMsg(a));
        }
    }
}

/// Gameplay key bindings (outside menus / typing).
fn normal_action(code: KeyCode) -> Option<UiAction> {
    NORMAL_BINDINGS
        .iter()
        .find(|(key, _)| *key == code)
        .map(|(_, action)| *action)
}

/// Mouse buttons and wheel: middle click = heavy cleave; wheel cycles the quickbar selection.
fn mouse_gameplay_input(
    mouse: Res<ButtonInput<MouseButton>>,
    mut wheel: MessageReader<MouseWheel>,
    ui: Res<UiState>,
    session: Res<Session>,
    trade: Res<TradeState>,
    rpg: Res<RpgClient>,
    story_ui: Res<StoryUi>,
    mut actions: MessageWriter<UiActionMsg>,
) {
    let mut scroll = 0.0;
    for ev in wheel.read() {
        scroll += ev.y;
    }
    if !ui.started
        || ui.typing
        || session.player_downed()
        || story_ui.ending_open(&session).is_some()
    {
        return;
    }
    // A modal or panel owns the mouse (it may scroll, and no gameplay action should leak through).
    if rpg.modal.is_some()
        || ui.social_open
        || trade.open.is_some()
        || ui.journal_open
        || ui.help_open
        || ui.inspector_open
    {
        return;
    }
    if mouse.just_pressed(MouseButton::Middle) {
        actions.write(UiActionMsg(UiAction::Heavy));
    }
    if scroll != 0.0 {
        let dir = if scroll > 0.0 { -1 } else { 1 };
        let next = cycle_quickbar(ui.quickbar_selected, dir);
        actions.write(UiActionMsg(UiAction::SelectQuickbar(next)));
    }
}

fn held_direction(keys: &ButtonInput<KeyCode>) -> Vec2 {
    let mut d = Vec2::ZERO;
    if keys.any_pressed([KeyCode::KeyW, KeyCode::ArrowUp]) {
        d.y += 1.0;
    }
    if keys.any_pressed([KeyCode::KeyS, KeyCode::ArrowDown]) {
        d.y -= 1.0;
    }
    if keys.any_pressed([KeyCode::KeyD, KeyCode::ArrowRight]) {
        d.x += 1.0;
    }
    if keys.any_pressed([KeyCode::KeyA, KeyCode::ArrowLeft]) {
        d.x -= 1.0;
    }
    d
}

/// Attack aim (`LMB` / `Q` / middle click).
///
/// Wilderness: a live monster/hunter near the clicked cursor (`aim_world`), else straight at the
/// cursor; without a cursor the nearest monster/hunter in reach, else `facing`.
/// Town: nearest hostile in reach, else focused NPC in reach, else the cursor, else `facing`.
pub fn pick_attack_target(session: &Session, me: Vec2, facing: f32, aim_world: Option<Vec2>) -> (f32, Option<String>) {
    let Some(f) = session.latest.as_ref() else {
        return (facing, None);
    };
    let aim_at = |p: Vec2| {
        let d = p - me;
        if d.length_squared() > 1e-6 { d.y.atan2(d.x) } else { facing }
    };
    if f.rpg.in_wilds() {
        let reach = ATTACK_AIM_RANGE_M + 0.8;
        let foes: Vec<(&WildEntity, Vec2)> = f
            .rpg
            .wilds
            .iter()
            .flat_map(|w| {
                w.monsters
                    .iter()
                    .filter(|m| m.hp > 0.0)
                    .chain(w.hunters.iter().filter(|h| h.hp > 0.0))
            })
            .map(|e| (e, Vec2::new(e.pos[0], e.pos[1])))
            .filter(|(_, p)| p.distance(me) <= reach)
            .collect();
        return match aim_world {
            Some(aw) => match foes
                .iter()
                .filter(|(_, p)| p.distance(aw) <= 2.2)
                .min_by(|a, b| a.1.distance(aw).total_cmp(&b.1.distance(aw)))
            {
                Some((e, p)) => (aim_at(*p), Some(e.id.clone())),
                None => (aim_at(aw), None),
            },
            None => match foes
                .iter()
                .min_by(|a, b| a.1.distance(me).total_cmp(&b.1.distance(me)))
            {
                Some((e, p)) => (aim_at(*p), Some(e.id.clone())),
                None => (facing, None),
            },
        };
    }
    let pos = |n: &NpcState| Vec2::new(n.pos[0], n.pos[1]);
    let fightable = |n: &&NpcState| !n.downed && !n.surrendered && pos(n).distance(me) <= ATTACK_AIM_RANGE_M;
    let hostile = f
        .npcs
        .iter()
        .filter(fightable)
        .filter(|n| n.hostile)
        .min_by(|a, b| pos(a).distance(me).total_cmp(&pos(b).distance(me)));
    let chosen = hostile.or_else(|| {
        session
            .target_npc()
            .and_then(|id| session.npc(&id))
            .filter(|n| fightable(n))
    });
    match (chosen, aim_world) {
        (Some(n), _) => (aim_at(pos(n)), Some(n.id.clone())),
        (None, Some(aw)) => (aim_at(aw), None),
        (None, None) => (facing, None),
    }
}

/// True for an NPC who runs a shop (`M` trade target).
pub fn is_merchant(n: &NpcState) -> bool {
    if n.archetype.contains("merchant") {
        return true;
    }
    let role = n.role_title.to_lowercase();
    ["merchant", "smith", "inn", "shop", "apothecary", "quartermaster"]
        .iter()
        .any(|k| role.contains(k))
}

/// Nearest living merchant within `range` metres of `me`.
pub fn nearest_merchant(session: &Session, me: Vec2, range: f32) -> Option<&NpcState> {
    let f = session.latest.as_ref()?;
    f.npcs
        .iter()
        .filter(|n| !n.downed && is_merchant(n))
        .map(|n| (n, Vec2::new(n.pos[0], n.pos[1]).distance(me)))
        .filter(|(_, d)| *d <= range)
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(n, _)| n)
}

/// What `E` does right now, in priority order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EAction {
    Travel,
    Pickup(String),
    Interact(Option<String>),
    InteractWorld(String),
    OpenChat,
}

/// Reach (m) of a ready wilderness gather node / an active delivery recipient for `E`.
pub const GATHER_RANGE_M: f32 = 1.7;
pub const DELIVER_RANGE_M: f32 = 3.2;

/// A ready wilderness gather node within reach of `me`.
pub fn ready_node_in_reach(session: &Session, me: Vec2) -> Option<&WildNode> {
    let f = session.latest.as_ref()?;
    if !f.rpg.in_wilds() {
        return None;
    }
    f.rpg
        .wilds
        .as_ref()?
        .nodes
        .iter()
        .find(|n| n.ready && Vec2::new(n.pos[0], n.pos[1]).distance(me) <= GATHER_RANGE_M)
}

/// The active delivery contract's recipient, when standing within reach of `me`.
pub fn delivery_recipient_in_reach(session: &Session, me: Vec2) -> Option<&NpcState> {
    let f = session.latest.as_ref()?;
    let id = f.rpg.guild.deliver_target_npc.as_deref()?;
    f.npcs
        .iter()
        .find(|n| n.id == id && Vec2::new(n.pos[0], n.pos[1]).distance(me) <= DELIVER_RANGE_M)
}

/// `E` context action: gate > pickup > gather node > delivery recipient > interactable > chat.
pub fn decide_e_action(session: &Session, me: Vec2, yaw: f32) -> EAction {
    if session.latest.as_ref().is_some_and(|f| f.rpg.gate_here.is_some()) {
        return EAction::Travel;
    }
    if let Some(p) = session.nearest_pickup(me, PICKUP_RANGE_M) {
        return EAction::Pickup(p.id.clone());
    }
    if ready_node_in_reach(session, me).is_some() {
        return EAction::Interact(None);
    }
    if let Some(n) = delivery_recipient_in_reach(session, me) {
        return EAction::Interact(Some(n.id.clone()));
    }
    if let Some((it, _)) = session.nearest_interactable(me) {
        return EAction::InteractWorld(it.id);
    }
    if session.chat_target(me, yaw).is_some() {
        return EAction::OpenChat;
    }
    EAction::Interact(session.chat_target(me, yaw))
}

/// Items without a heal/weapon role (keys, ledgers, passes) are used *on* the focused NPC.
fn use_target(item: &ItemStack, target: Option<&str>) -> Option<String> {
    if item.is_consumable() || item.is_equippable() {
        None
    } else {
        target.map(str::to_string)
    }
}

#[allow(clippy::too_many_arguments)]
fn handle_actions(
    time: Res<Time>,
    mut reader: MessageReader<UiActionMsg>,
    mut ui: ResMut<UiState>,
    net: Res<NetLink>,
    session: Res<Session>,
    mut trade: ResMut<TradeState>,
    mut toasts: ResMut<Toasts>,
    mut sfx: ResMut<SfxQueue>,
    mut predictor: ResMut<PlayerPredictor>,
    keys: Res<ButtonInput<KeyCode>>,
    mut fx: ResMut<Fx>,
    mut combat: ResMut<CombatClient>,
    mut story_ui: ResMut<StoryUi>,
    harbor: Res<WorldFx>,
    mut rpg: ResMut<RpgClient>,
) {
    let now_s = time.elapsed_secs_f64();
    for UiActionMsg(action) in reader.read() {
        let target = session.chat_target(predictor.pos, predictor.yaw);
        let need_net = !matches!(
            action,
            UiAction::Start
                | UiAction::Journal
                | UiAction::Inspector
                | UiAction::Mute
                | UiAction::Help
                | UiAction::CloseTrade
                | UiAction::FocusInput
                | UiAction::DismissEnding
                | UiAction::SocialMenu
                | UiAction::SelectQuickbar(_)
                | UiAction::CloseOverlays
        );
        if need_net && !net.connected {
            toasts.push("warn", "The neural engine is still starting...", now_s);
            continue;
        }
        let player = session.player();
        let downed = player.is_some_and(|p| p.downed);
        let combat_action = matches!(
            action,
            UiAction::Attack
                | UiAction::Heavy
                | UiAction::Parry
                | UiAction::Dodge
                | UiAction::Talk
                | UiAction::Greet
                | UiAction::Antagonize
                | UiAction::Defuse
                | UiAction::Inquire
                | UiAction::Surrender
        );
        if downed && combat_action {
            continue;
        }
        if ui.social_open && is_social_option_action(*action) {
            ui.social_open = false;
        }
        let mut click = true;
        match *action {
            UiAction::Start => {
                ui.started = true;
                sfx.play(Sfx::Bell);
            }
            UiAction::Talk => match decide_e_action(&session, predictor.pos, predictor.yaw) {
                EAction::Travel => net.send(cmd_rpg("travel", None)),
                EAction::Pickup(id) => {
                    net.send(cmd_pickup(Some(&id)));
                    sfx.play(Sfx::Pickup);
                    click = false;
                }
                EAction::Interact(npc) => net.send(cmd_interact(npc.as_deref())),
                EAction::InteractWorld(id) => net.send(cmd_interact_world(Some(&id))),
                EAction::OpenChat => ui.typing = true,
            },
            UiAction::Trade => {
                let merchant = nearest_merchant(&session, predictor.pos, 4.5).map(|n| n.id.clone());
                net.send(cmd_trade(merchant.or_else(|| target.clone()).as_deref()));
            }
            UiAction::SocialMenu => {
                if rpg.modal.is_none() {
                    ui.social_open = !ui.social_open;
                }
            }
            UiAction::CloseOverlays => {
                if trade.open.take().is_some() {
                    trade.version += 1;
                }
                ui.journal_open = false;
                ui.inspector_open = false;
                ui.help_open = false;
                ui.social_open = false;
            }
            UiAction::Stare => net.send(cmd_action("stare", target.as_deref())),
            UiAction::Shove => net.send(cmd_action("shove", target.as_deref())),
            UiAction::Weapon => net.send(cmd_action("weapon", target.as_deref())),
            UiAction::Bribe => net.send(cmd_action("bribe", target.as_deref())),
            UiAction::Beat => net.send(cmd_shift_beat()),
            UiAction::Reset => {
                net.send(cmd_reset_world());
                story_ui.ending_dismissed = None;
            }
            UiAction::Journal => ui.journal_open = !ui.journal_open,
            UiAction::Inspector => ui.inspector_open = !ui.inspector_open,
            UiAction::Mute => {
                ui.muted = !ui.muted;
                toasts.push(
                    "info",
                    if ui.muted {
                        "Audio muted."
                    } else {
                        "Audio on."
                    },
                    now_s,
                );
            }
            UiAction::Buy(i) => {
                if let Some(t) = &trade.open
                    && let Some(w) = t.wares.get(i)
                {
                    net.send(cmd_buy_item(&t.npc_id, &w.id));
                }
            }
            UiAction::CloseTrade => {
                trade.open = None;
                trade.version += 1;
            }
            UiAction::FocusInput => {
                if ui.started {
                    ui.typing = true;
                }
            }
            UiAction::Attack | UiAction::Heavy => {
                click = false;
                let heavy = *action == UiAction::Heavy;
                let gap = if heavy { HEAVY_ATTACK_GAP_S } else { LIGHT_ATTACK_GAP_S };
                if now_s - combat.last_attack_s < gap || predictor.is_dodging() {
                    continue;
                }
                let base = player
                    .and_then(|p| p.weapon())
                    .map(|w| w.stamina_cost)
                    .filter(|c| *c > 0.0)
                    .unwrap_or(DEFAULT_WEAPON_STAMINA_COST);
                let cost = if heavy { base * HEAVY_STAMINA_MULT } else { base };
                if !player.is_none_or(|p| p.stamina_ok(cost)) {
                    fx.float_text("WINDED", FLOAT_INFO, Some("player"), predictor.pos, false, now_s);
                    continue;
                }
                let (yaw, tgt) = pick_attack_target(&session, predictor.pos, predictor.yaw, combat.aim_world.take());
                predictor.yaw = yaw;
                net.send(cmd_attack(if heavy { "heavy" } else { "light" }, Some(yaw), tgt.as_deref()));
                combat.last_attack_s = now_s;
                fx.local_attack_s = now_s;
                let fwd = Vec2::new(yaw.cos(), yaw.sin());
                if heavy {
                    combat.combo = 0;
                    fx.spawn_vfx(VfxKind::Heavy, predictor.pos + fwd * 0.5, yaw, 1.0);
                    sfx.play(Sfx::Heavy);
                    fx.shake(1.5, 90.0, now_s);
                } else {
                    combat.combo = if now_s - combat.last_light_s < COMBO_WINDOW_S { combat.combo % 3 + 1 } else { 1 };
                    combat.last_light_s = now_s;
                    let kind = if combat.combo % 2 == 0 { VfxKind::Slash2 } else { VfxKind::Slash1 };
                    let scale = if combat.combo == 3 { 1.25 } else { 1.0 };
                    fx.spawn_vfx(kind, predictor.pos + fwd * 0.45, yaw, scale);
                    sfx.play(Sfx::Slash);
                }
            }
            UiAction::Parry => ui.parry_tap_until = now_s + 0.35,
            UiAction::Dodge => {
                click = false;
                if !predictor.can_dodge() {
                    continue;
                }
                if !player.is_none_or(|p| p.stamina_ok(DODGE_STAMINA_COST)) {
                    fx.float_text("WINDED", FLOAT_INFO, Some("player"), predictor.pos, false, now_s);
                    continue;
                }
                let origin = predictor.pos;
                if let Some(dir) = predictor.try_dodge(held_direction(&keys)) {
                    net.send(cmd_dodge(dir.x, dir.y));
                    fx.local_dodge_s = now_s;
                    fx.spawn_vfx(VfxKind::Dodge, origin, dir.y.atan2(dir.x), 1.0);
                    sfx.play(Sfx::Dodge);
                }
            }
            UiAction::SelectQuickbar(slot) => {
                ui.quickbar_selected = slot % QUICKBAR_SLOTS;
            }
            UiAction::UseQuickbar(slot) => {
                let slot = slot % QUICKBAR_SLOTS;
                ui.quickbar_selected = slot;
                match player.and_then(|p| p.quick_item(slot)) {
                    Some(it) => net.send(cmd_use_item(&it.id, use_target(it, target.as_deref()).as_deref())),
                    None => toasts.push("info", &format!("Quickbar slot {} is empty.", slot + 1), now_s),
                }
            }
            UiAction::UseSelectedQuickbar => {
                let slot = ui.quickbar_selected.min(QUICKBAR_SLOTS - 1);
                match player.and_then(|p| p.quick_item(slot)) {
                    Some(it) => net.send(cmd_use_item(&it.id, use_target(it, target.as_deref()).as_deref())),
                    None => toasts.push("info", &format!("Quickbar slot {} is empty.", slot + 1), now_s),
                }
            }
            UiAction::QuickHeal => match player.and_then(|p| p.first_consumable()) {
                Some(it) => net.send(cmd_use_item(&it.id, None)),
                None => toasts.push("info", "No food or drink to hand.", now_s),
            },
            UiAction::UseItem(i) => {
                if let Some(it) = player.and_then(|p| p.items.get(i)) {
                    net.send(cmd_use_item(&it.id, use_target(it, target.as_deref()).as_deref()));
                }
            }
            UiAction::GiveItem(i) => {
                if let Some(it) = player.and_then(|p| p.items.get(i)) {
                    match target.as_deref() {
                        Some(t) => net.send(cmd_give_item(&it.id, Some(t))),
                        None => toasts.push("warn", &format!("Focus someone first to show them the {}.", it.name), now_s),
                    }
                }
            }
            UiAction::Respawn => net.send(cmd_respawn()),
            UiAction::Greet => net.send(cmd_social("greet", target.as_deref())),
            UiAction::Antagonize => net.send(cmd_social("antagonize", target.as_deref())),
            UiAction::Defuse => net.send(cmd_social("defuse", target.as_deref())),
            UiAction::Inquire => net.send(cmd_social("inquire", target.as_deref())),
            UiAction::Surrender => {
                match fine_action(session.latest.as_ref(), harbor.curfew_hail.is_some(), target.as_deref()) {
                    FineAction::Surrender => net.send(cmd_surrender()),
                    FineAction::PayShakedown(who) => net.send(cmd_social("pay", who.as_deref())),
                }
            }
            UiAction::DismissEnding => {
                if let Some(e) = session.story().and_then(|s| s.ending.as_ref()) {
                    story_ui.ending_dismissed = Some(e.id.clone());
                }
            }
            UiAction::Guild => net.send(cmd_rpg("guild", None)),
            UiAction::GuildTracker => net.send(cmd_rpg("guild_tracker", None)),
            UiAction::Help => ui.help_open = !ui.help_open,
            UiAction::Steal => net.send(cmd_rpg("steal", target.as_deref())),
            UiAction::Sleep => net.send(cmd_rpg("sleep", None)),
            UiAction::SurvivalMenu => net.send(cmd_rpg("survival_menu", None)),
            UiAction::CampMenu => net.send(cmd_rpg("camp_menu", None)),
            UiAction::TavernMenu => net.send(cmd_rpg("tavern_menu", None)),
            UiAction::Confront => net.send(cmd_rpg("confront", target.as_deref())),
            UiAction::Search => net.send(cmd_rpg("search", None)),
            UiAction::RpgOption(i) => {
                if let Some(m) = rpg.modal.as_ref() {
                    if let Some(o) = m.options.get(i).filter(|o| o.enabled) {
                        net.send(cmd_rpg_option(m.modal_id, &o.id));
                    } else {
                        click = false;
                    }
                }
            }
            UiAction::CloseModal => {
                if let Some(m) = rpg.modal.take() {
                    net.send(cmd_rpg_option(m.modal_id, "close"));
                    rpg.version += 1;
                }
            }
            UiAction::Sell(i) => {
                if let Some(t) = &trade.open
                    && let Some(w) = t.sell.get(i)
                {
                    net.send(cmd_sell_item(&t.npc_id, &w.id));
                }
            }
        }
        if click && !matches!(action, UiAction::Start) {
            sfx.play(Sfx::Click);
        }
    }
}

/// Hold-to-guard: Ctrl or the right mouse button (or a clicked guard button) keeps `block` active.
fn combat_hold_input(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    mouse: Res<ButtonInput<MouseButton>>,
    mut ui: ResMut<UiState>,
    net: Res<NetLink>,
    session: Res<Session>,
    story_ui: Res<StoryUi>,
) {
    let now_s = time.elapsed_secs_f64();
    let want = ui.started
        && !ui.typing
        && net.connected
        && !session.player_downed()
        && story_ui.ending_open(&session).is_none()
        && (keys.any_pressed([KeyCode::ControlLeft, KeyCode::ControlRight])
            || mouse.pressed(MouseButton::Right)
            || ui.parry_tap_until > now_s);
    if want != ui.blocking_sent {
        ui.blocking_sent = want;
        if net.connected {
            net.send(cmd_block(want));
        }
    }
}

/// Keeps `client_focus` fresh (auto-clearing if Kael walks away) and notifies the engine while
/// Kael is actively typing so the engaged NPC stays planted and attentive instead of wandering off.
fn sync_typing_and_focus(
    time: Res<Time>,
    mut ui: ResMut<UiState>,
    net: Res<NetLink>,
    mut session: ResMut<Session>,
    predictor: Res<PlayerPredictor>,
) {
    if let Some(id) = session.client_focus.clone() {
        let too_far = session
            .npc(&id)
            .is_none_or(|n| n.downed || Vec2::new(n.pos[0], n.pos[1]).distance(predictor.pos) > 6.8);
        if too_far {
            session.client_focus = None;
        }
    }
    if !net.connected {
        return;
    }
    let now_s = time.elapsed_secs_f64();
    let need_ping = ui.typing && (now_s - ui.last_typing_ping_s >= 3.5);
    if ui.typing != ui.typing_sent || need_ping {
        ui.typing_sent = ui.typing;
        ui.last_typing_ping_s = now_s;
        let tgt = session.chat_target(predictor.pos, predictor.yaw);
        net.send(cmd_typing(ui.typing, tgt.as_deref()));
    }
}

#[allow(clippy::too_many_arguments)]
fn predict_player(
    time: Res<Time>,
    keys: Res<ButtonInput<KeyCode>>,
    ui: Res<UiState>,
    net: Res<NetLink>,
    session: Res<Session>,
    collision: Res<CollisionWorld>,
    mut predictor: ResMut<PlayerPredictor>,
    story_ui: Res<StoryUi>,
) {
    let dt = time.delta_secs().min(0.1);
    let mut dir = IVec2::ZERO;
    let mut sprint = false;
    let blocked = movement_blocked(&ui) || session.player_downed() || story_ui.ending_open(&session).is_some();
    if blocked && session.player_downed() {
        // Knocked out: cancel any roll in flight.
        predictor.dodge_timer = 0.0;
    }
    if !blocked {
        if keys.any_pressed([KeyCode::KeyW, KeyCode::ArrowUp]) {
            dir.y += 1;
        }
        if keys.any_pressed([KeyCode::KeyS, KeyCode::ArrowDown]) {
            dir.y -= 1;
        }
        if keys.any_pressed([KeyCode::KeyD, KeyCode::ArrowRight]) {
            dir.x += 1;
        }
        if keys.any_pressed([KeyCode::KeyA, KeyCode::ArrowLeft]) {
            dir.x -= 1;
        }
        sprint = keys.any_pressed([KeyCode::ShiftLeft, KeyCode::ShiftRight]) && !ui.blocking_sent;
    }
    let input = (dir.x as i8, dir.y as i8, sprint && dir != IVec2::ZERO);
    let now = mono_ms();

    // Predict first, then send the pose this frame ends on, so (seq, x, y) is exactly the
    // position the server will echo back for that seq.
    if predictor.initialized {
        let doors: &[DoorState] = &session.doors;
        predictor.step(dir.as_vec2(), input.2, dt, &collision, doors);
    }
    // Send on input change, every 33 ms while moving (incl. coasting to rest), once on release.
    if net.connected && predictor.should_send(input, now) {
        let pose = predictor
            .initialized
            .then(|| (predictor.pos.x, predictor.pos.y, predictor.yaw));
        let seq = if predictor.initialized {
            predictor.record_send(now)
        } else {
            predictor.seq += 1;
            predictor.last_send_ms = now;
            predictor.seq
        };
        net.send(cmd_move(input.0 as f32, input.1 as f32, input.2, seq, pose));
    }
    predictor.last_input = input;
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ev(kind: &str, attacker: &str, target: &str, damage: f32, combo: i32) -> CombatEvent {
        CombatEvent {
            kind: kind.into(),
            attacker_id: attacker.into(),
            target_id: target.into(),
            x: 5.0,
            y: 6.0,
            yaw: 0.0,
            damage,
            combo,
            ..Default::default()
        }
    }

    fn npc(id: &str, x: f32, y: f32, hostile: bool) -> NpcState {
        NpcState {
            id: id.into(),
            pos: [x, y],
            hostile,
            ..Default::default()
        }
    }

    fn session_with(npcs: Vec<NpcState>) -> Session {
        Session {
            npc_index: npcs.iter().enumerate().map(|(i, n)| (n.id.clone(), i)).collect(),
            latest: Some(WorldStateFrame {
                npcs,
                ..Default::default()
            }),
            ..Default::default()
        }
    }

    #[test]
    fn combat_events_spawn_vfx_floaters_and_flashes() {
        let (mut fx, mut sfx, pred) = (Fx::default(), SfxQueue::default(), PlayerPredictor::default());
        on_combat_event(&ev("hit", "player", "osric", 16.0, 1), &mut fx, &mut sfx, &pred, 10.0);
        assert_eq!(fx.vfx.last().unwrap().kind, VfxKind::Hit);
        assert_eq!(fx.floaters.last().unwrap().text, "-16");
        assert_eq!(fx.floaters.last().unwrap().anchor.as_deref(), Some("osric"));
        assert!(fx.hit_flash["osric"] > 10.0);
        assert!(sfx.pending.contains(&Sfx::Hit));
        // Third combo hit / big damage reads as a crit.
        on_combat_event(&ev("hit", "player", "osric", 34.0, 3), &mut fx, &mut sfx, &pred, 10.1);
        assert_eq!(fx.floaters.last().unwrap().text, "-34!");
        assert!(fx.floaters.last().unwrap().big);
        on_combat_event(&ev("parry", "osric", "player", 0.0, 0), &mut fx, &mut sfx, &pred, 10.2);
        assert_eq!(fx.vfx.last().unwrap().kind, VfxKind::Parry);
        assert_eq!(fx.floaters.last().unwrap().text, "PARRY!");
        assert!(fx.shake_amp(10.2) > 5.0, "parry must micro-shake");
        assert!(sfx.pending.contains(&Sfx::Parry));
        for (kind, text) in [("block", "BLOCKED"), ("stagger", "STAGGERED"), ("ko", "KO!"), ("miss", "MISS")] {
            on_combat_event(&ev(kind, "player", "brannoc", 0.0, 0), &mut fx, &mut sfx, &pred, 11.0);
            assert_eq!(fx.floaters.last().unwrap().text, text);
        }
        on_combat_event(&ev("heal", "player", "", 35.0, 0), &mut fx, &mut sfx, &pred, 11.0);
        assert_eq!(fx.floaters.last().unwrap().text, "+35 HP");
        assert_eq!(fx.floaters.last().unwrap().anchor.as_deref(), Some("player"));
        assert!(fx.floaters.len() <= MAX_FLOATERS);
    }

    #[test]
    fn local_swing_and_roll_are_not_presented_twice() {
        let (mut fx, mut sfx, pred) = (Fx::default(), SfxQueue::default(), PlayerPredictor::default());
        fx.local_attack_s = 20.0;
        fx.local_dodge_s = 20.0;
        on_combat_event(&ev("slash", "player", "", 0.0, 1), &mut fx, &mut sfx, &pred, 20.1);
        on_combat_event(&ev("heavy_cleave", "player", "", 0.0, 0), &mut fx, &mut sfx, &pred, 20.1);
        on_combat_event(&ev("dodge", "player", "", 0.0, 0), &mut fx, &mut sfx, &pred, 20.1);
        assert!(fx.vfx.is_empty() && sfx.pending.is_empty() && fx.floaters.is_empty());
        // An NPC's swing (or a late echo) is presented, alternating arcs by combo step.
        on_combat_event(&ev("slash", "brannoc", "player", 0.0, 2), &mut fx, &mut sfx, &pred, 20.1);
        assert_eq!(fx.vfx.last().unwrap().kind, VfxKind::Slash2);
        on_combat_event(&ev("slash", "player", "", 0.0, 1), &mut fx, &mut sfx, &pred, 21.0);
        assert_eq!(fx.vfx.last().unwrap().kind, VfxKind::Slash1);
        assert!(sfx.pending.contains(&Sfx::Slash));
    }

    #[test]
    fn attack_aim_prefers_hostiles_in_reach_then_focus_then_facing() {
        let mut down = npc("downed", 10.5, 10.0, true);
        down.downed = true;
        let s = session_with(vec![
            npc("friend", 10.8, 10.0, false),
            npc("far_hostile", 14.0, 10.0, true),
            down,
            npc("hostile", 10.0, 11.5, true),
        ]);
        let me = Vec2::new(10.0, 10.0);
        let (yaw, t) = pick_attack_target(&s, me, 0.0, None);
        assert_eq!(t.as_deref(), Some("hostile"));
        assert!((yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
        // No hostile in reach: the focused NPC (if in reach), else plain facing.
        let mut s2 = session_with(vec![npc("friend", 11.0, 10.0, false), npc("far_hostile", 14.0, 10.0, true)]);
        assert_eq!(pick_attack_target(&s2, me, 1.0, None), (1.0, None));
        s2.client_focus = Some("friend".into());
        let (yaw, t) = pick_attack_target(&s2, me, 1.0, None);
        assert_eq!(t.as_deref(), Some("friend"));
        assert!(yaw.abs() < 1e-4);
    }

    fn wilds_session(npcs: Vec<NpcState>) -> Session {
        let mut s = session_with(npcs);
        let f = s.latest.as_mut().unwrap();
        f.rpg.zone = "wilderness".into();
        f.rpg.wilds = Some(WildsState::default());
        s
    }

    fn wild(id: &str, x: f32, y: f32, hp: f32) -> WildEntity {
        WildEntity { id: id.into(), pos: [x, y], hp, max_hp: 30.0, ..Default::default() }
    }

    #[test]
    fn e_action_priority_beats_chat_for_pickup_gather_deliver_and_board() {
        let me = Vec2::new(10.0, 10.0);
        // An NPC 2 m away, straight ahead: on its own, E opens chat.
        let mut s = wilds_session(vec![npc("courier", 12.0, 10.0, false)]);
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::OpenChat);
        {
            let f = s.latest.as_mut().unwrap();
            f.rpg.gate_here = Some(GateHere { id: "west_gate".into(), label: "West Gate".into(), to_zone: "town".into() });
            f.pickups = vec![PickupState { id: "pelt".into(), x: 10.5, y: 10.0, ..Default::default() }];
            f.rpg.wilds.as_mut().unwrap().nodes = vec![
                WildNode { id: "n_spent".into(), item: "herb".into(), pos: [10.2, 10.0], ready: false, ..Default::default() },
                WildNode { id: "n1".into(), item: "herb".into(), pos: [11.0, 10.5], ready: true, ..Default::default() },
            ];
            f.rpg.guild.deliver_target_npc = Some("courier".into());
            f.interactables = vec![InteractableState {
                id: "board".into(),
                kind: "notice_board".into(),
                x: 10.0,
                y: 11.0,
                available: true,
                ..Default::default()
            }];
        }
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::Travel);
        s.latest.as_mut().unwrap().rpg.gate_here = None;
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::Pickup("pelt".into()));
        s.latest.as_mut().unwrap().pickups.clear();
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::Interact(None), "ready gather node");
        // Nodes only count in the wilderness.
        s.latest.as_mut().unwrap().rpg.zone = "town".into();
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::Interact(Some("courier".into())));
        s.latest.as_mut().unwrap().rpg.zone = "wilderness".into();
        s.latest.as_mut().unwrap().rpg.wilds.as_mut().unwrap().nodes[1].ready = false;
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::Interact(Some("courier".into())), "delivery recipient");
        s.latest.as_mut().unwrap().rpg.guild.deliver_target_npc = Some("someone_else".into());
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::InteractWorld("board".into()));
        s.latest.as_mut().unwrap().interactables.clear();
        assert_eq!(decide_e_action(&s, me, 0.0), EAction::OpenChat);
        // Nobody to talk to: plain server-side interact.
        let empty = wilds_session(vec![]);
        assert_eq!(decide_e_action(&empty, me, 0.0), EAction::Interact(None));
    }

    #[test]
    fn wilderness_combat_events_trigger_vfx_sfx_flash_and_floaters() {
        let parse = |j: &str| match serde_json::from_str::<ServerMsg>(j).unwrap() {
            ServerMsg::CombatEvent(e) => e,
            other => panic!("{other:?}"),
        };
        let (mut fx, mut sfx, pred) = (Fx::default(), SfxQueue::default(), PlayerPredictor::default());
        let e = parse(r#"{"type":"combat_event","tick":40,"kind":"monster_hit","attacker_id":"player","target_id":"wolf_1",
            "x":12.5,"y":8.0,"damage":18.0,"yaw":0.4,"combo":1,"label":"slain!"}"#);
        on_combat_event(&e, &mut fx, &mut sfx, &pred, 5.0);
        assert_eq!(fx.vfx.last().unwrap().kind, VfxKind::Hit);
        assert!(sfx.pending.contains(&Sfx::Hit));
        assert!(fx.hit_flash["wolf_1"] > 5.0);
        let texts: Vec<&str> = fx.floaters.iter().map(|f| f.text.as_str()).collect();
        assert!(texts.contains(&"-18") && texts.contains(&"SLAIN!"), "{texts:?}");
        assert!(fx.floaters.iter().all(|f| f.anchor.as_deref() == Some("wolf_1")));

        let e = parse(r#"{"type":"combat_event","kind":"player_hit","attacker_id":"wolf_1","target_id":"player",
            "x":10,"y":8,"damage":9,"yaw":3.1,"combo":0,"label":""}"#);
        on_combat_event(&e, &mut fx, &mut sfx, &pred, 6.0);
        assert_eq!(fx.floaters.last().unwrap().text, "-9");
        assert_eq!(fx.floaters.last().unwrap().anchor.as_deref(), Some("player"));
        assert!(fx.hit_flash["player"] > 6.0);
        assert!(fx.shake_amp(6.0) > 4.0, "taking a hit shakes hard");

        sfx.pending.clear();
        let e = parse(r#"{"type":"combat_event","kind":"player_block","attacker_id":"wolf_1","target_id":"player",
            "x":10,"y":8,"damage":3.4,"yaw":3.1,"combo":0,"label":""}"#);
        on_combat_event(&e, &mut fx, &mut sfx, &pred, 7.0);
        assert!(sfx.pending.contains(&Sfx::Block));
        assert_eq!(fx.floaters.last().unwrap().text, "-3 BLOCKED");
        let e = parse(r#"{"type":"combat_event","kind":"player_block","attacker_id":"wolf_1","target_id":"player","damage":0}"#);
        on_combat_event(&e, &mut fx, &mut sfx, &pred, 7.1);
        assert_eq!(fx.floaters.last().unwrap().text, "BLOCKED");

        let e = parse(r#"{"type":"combat_event","kind":"parry","attacker_id":"wolf_1","target_id":"player",
            "x":10,"y":8,"damage":0,"yaw":3.1,"combo":0,"label":""}"#);
        on_combat_event(&e, &mut fx, &mut sfx, &pred, 8.0);
        assert_eq!(fx.vfx.last().unwrap().kind, VfxKind::Parry);
        assert!(sfx.pending.contains(&Sfx::Parry));
        assert_eq!(fx.floaters.last().unwrap().text, "PARRY!");

        let e = parse(r#"{"type":"combat_event","kind":"gather","attacker_id":"player","target_id":"",
            "x":11,"y":9,"damage":0,"yaw":0,"combo":0,"label":"+1 Wild Herb"}"#);
        on_combat_event(&e, &mut fx, &mut sfx, &pred, 9.0);
        assert!(sfx.pending.contains(&Sfx::Pickup));
        assert_eq!(fx.floaters.last().unwrap().text, "+1 Wild Herb");
        assert_eq!(fx.floaters.last().unwrap().color, FLOAT_GOLD);
    }

    #[test]
    fn pick_attack_target_aims_at_wilds_monsters_and_cursor() {
        let me = Vec2::new(10.0, 10.0);
        let mut s = wilds_session(vec![npc("town_hostile", 11.0, 10.0, true)]);
        {
            let w = s.latest.as_mut().unwrap().rpg.wilds.as_mut().unwrap();
            w.monsters = vec![wild("wolf_near", 11.5, 10.0, 20.0), wild("wolf_dead", 10.5, 10.0, 0.0), wild("boar_far", 20.0, 10.0, 30.0)];
            w.hunters = vec![wild("hunter", 10.0, 12.5, 25.0)];
        }
        // No cursor: nearest live monster/hunter in reach (NPC hostiles are ignored in the wilds).
        let (yaw, t) = pick_attack_target(&s, me, 2.0, None);
        assert_eq!(t.as_deref(), Some("wolf_near"));
        assert!(yaw.abs() < 1e-4);
        // Cursor near the hunter: the hunter wins over the closer wolf.
        let (yaw, t) = pick_attack_target(&s, me, 2.0, Some(Vec2::new(10.2, 13.0)));
        assert_eq!(t.as_deref(), Some("hunter"));
        assert!((yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
        // Cursor on empty ground: swing straight at it.
        let (yaw, t) = pick_attack_target(&s, me, 2.0, Some(Vec2::new(10.0, 6.0)));
        assert!(t.is_none());
        assert!((yaw + std::f32::consts::FRAC_PI_2).abs() < 1e-4);
        // Cursor on an out-of-reach monster: no target, aim at the cursor.
        let (yaw, t) = pick_attack_target(&s, me, 2.0, Some(Vec2::new(20.0, 10.0)));
        assert!(t.is_none() && yaw.abs() < 1e-4);
        // Nothing alive in reach and no cursor: plain facing.
        s.latest.as_mut().unwrap().rpg.wilds.as_mut().unwrap().monsters.clear();
        s.latest.as_mut().unwrap().rpg.wilds.as_mut().unwrap().hunters.clear();
        assert_eq!(pick_attack_target(&s, me, 2.0, None), (2.0, None));
        // Town: the cursor is used only when no hostile / focused NPC is in reach.
        let town = session_with(vec![npc("friend", 11.0, 10.0, false)]);
        let (yaw, t) = pick_attack_target(&town, me, 0.0, Some(Vec2::new(10.0, 14.0)));
        assert!(t.is_none());
        assert!((yaw - std::f32::consts::FRAC_PI_2).abs() < 1e-4);
        let town = session_with(vec![npc("thug", 11.0, 10.0, true)]);
        let (_, t) = pick_attack_target(&town, me, 0.0, Some(Vec2::new(10.0, 14.0)));
        assert_eq!(t.as_deref(), Some("thug"));
    }

    #[test]
    fn world_meta_zone_change_does_not_log_reset() {
        let reason_of = |j: &str| match serde_json::from_str::<ServerMsg>(j).unwrap() {
            ServerMsg::WorldMeta(m) => (m.reason, m.layout.title),
            other => panic!("{other:?}"),
        };
        let (r, t) = reason_of(r#"{"type":"world_meta","reason":"zone_change","layout":{"title":"Whisperwood"},"journal":[]}"#);
        assert_eq!(r, "zone_change");
        let line = world_meta_log_line(&r, &t).unwrap();
        assert_eq!(line, "-- Entered Whisperwood --");
        assert!(!line.contains("resets"));
        let (r, t) = reason_of(r#"{"type":"world_meta","reason":"init","layout":{"title":"Oakwood"}}"#);
        assert_eq!(r, "init");
        assert_eq!(world_meta_log_line(&r, &t), None);
        let (r, t) = reason_of(r#"{"type":"world_meta","layout":{"title":"Oakwood"}}"#);
        assert!(r.is_empty());
        assert_eq!(world_meta_log_line(&r, &t), None);
        let (r, t) = reason_of(r#"{"type":"world_meta","reason":"reset","layout":{"title":"Oakwood"}}"#);
        assert_eq!(world_meta_log_line(&r, &t).as_deref(), Some("-- The Nameless Journey resets --"));
    }

    #[test]
    fn trade_key_targets_nearest_merchant() {
        let me = Vec2::new(10.0, 10.0);
        let mut smith = npc("smith", 13.0, 10.0, false);
        smith.role_title = "Village Blacksmith".into();
        let mut trader = npc("trader", 16.0, 10.0, false);
        trader.archetype = "merchant".into();
        let s = session_with(vec![npc("farmer", 10.5, 10.0, false), smith, trader]);
        assert_eq!(nearest_merchant(&s, me, 4.5).unwrap().id, "smith");
        assert!(nearest_merchant(&s, Vec2::new(30.0, 30.0), 4.5).is_none());
        assert_eq!(normal_action(KeyCode::KeyM), Some(UiAction::Trade));
    }

    #[test]
    fn pickup_and_interactable_reach() {
        let mut s = session_with(vec![]);
        let f = s.latest.as_mut().unwrap();
        f.pickups = vec![
            PickupState { id: "near".into(), x: 11.0, y: 10.0, silver: 7, ..Default::default() },
            PickupState { id: "far".into(), x: 13.0, y: 10.0, ..Default::default() },
        ];
        f.interactables = vec![
            InteractableState { id: "chest".into(), kind: "chest".into(), x: 10.0, y: 11.2, ..Default::default() },
            InteractableState { id: "board".into(), kind: "board".into(), x: 10.0, y: 10.5, used: true, ..Default::default() },
        ];
        let me = Vec2::new(10.0, 10.0);
        assert_eq!(s.nearest_pickup(me, PICKUP_RANGE_M).unwrap().id, "near");
        assert!(s.nearest_pickup(Vec2::new(5.0, 5.0), PICKUP_RANGE_M).is_none());
        // The used board is skipped even though it is closer.
        assert_eq!(s.nearest_interactable(me).unwrap().0.id, "chest");
        // Layout metadata supplies a custom reach radius.
        let mut layout = LayoutMeta::default();
        layout.interactables.push(InteractableMeta { id: "chest".into(), radius: 0.5, ..Default::default() });
        s.layout = Some(layout);
        assert!(s.nearest_interactable(me).is_none());
        // Without live state, the layout list itself is used.
        s.latest.as_mut().unwrap().interactables.clear();
        let list = s.interactables();
        assert_eq!(list.len(), 1);
        assert!(list[0].0.available && (list[0].1 - 0.5).abs() < 1e-6);
    }

    #[test]
    fn story_banner_ending_and_knockout_transitions() {
        let (mut story_ui, mut fx, mut sfx, mut chat) = (StoryUi::default(), Fx::default(), SfxQueue::default(), ChatLog::default());
        let mut f = WorldStateFrame::default();
        f.story.branch = "shadows".into();
        on_story_and_vitals(&f, &mut story_ui, &mut fx, &mut sfx, &mut chat, 1.0);
        assert!(story_ui.banner.is_none(), "the opening branch is not a branch *shift*");
        // An engine that starts with no branch (null) still banners its first decision.
        let mut fresh = StoryUi::default();
        let mut g = WorldStateFrame::default();
        on_story_and_vitals(&g, &mut fresh, &mut fx, &mut sfx, &mut chat, 1.0);
        g.story.branch = "guild".into();
        on_story_and_vitals(&g, &mut fresh, &mut fx, &mut sfx, &mut chat, 2.0);
        assert_eq!(fresh.banner.as_ref().unwrap().title, "Guild");
        f.story.branch = "watch".into();
        f.story.branch_title = "Watch Reckoning".into();
        on_story_and_vitals(&f, &mut story_ui, &mut fx, &mut sfx, &mut chat, 5.0);
        assert_eq!(story_ui.banner.as_ref().unwrap().title, "Watch Reckoning");
        assert!(sfx.pending.contains(&Sfx::Branch));

        f.player.downed = true;
        on_story_and_vitals(&f, &mut story_ui, &mut fx, &mut sfx, &mut chat, 6.0);
        assert!(story_ui.was_downed && fx.shake_amp(6.0) > 5.0);

        f.story.ending = Some(StoryEnding { id: "watch_end".into(), title: "The Bell Tolls".into(), ..Default::default() });
        on_story_and_vitals(&f, &mut story_ui, &mut fx, &mut sfx, &mut chat, 7.0);
        assert!(chat.lines.back().unwrap().text.contains("The Bell Tolls"));
        let session = Session {
            latest: Some(f),
            ..Default::default()
        };
        assert!(story_ui.ending_open(&session).is_some());
        story_ui.ending_dismissed = Some("watch_end".into());
        assert!(story_ui.ending_open(&session).is_none(), "Continue Exploring dismisses the card");
        assert_eq!(pretty_id("grain_hoard_chest"), "Grain hoard chest");
    }

    fn heat_ev(kind: &str, state: &str, level: i32) -> HeatEventEvt {
        HeatEventEvt { kind: kind.into(), state: state.into(), level, ..Default::default() }
    }

    #[test]
    fn heat_events_flash_hud_and_float_callouts() {
        let (mut harbor, mut fx, mut sfx) = (WorldFx::default(), Fx::default(), SfxQueue::default());
        let me = Some(Vec2::new(10.0, 10.0));
        on_heat_event(&heat_ev("crime", "witness", 0), &mut harbor, &mut fx, &mut sfx, me, 1.0);
        assert_eq!(fx.floaters.last().unwrap().text, "WITNESS!");
        assert_eq!(harbor.heat.severity, 2);
        assert!(harbor.heat.intensity(1.0) > 0.99 && harbor.heat.intensity(1.0 + HEAT_FLASH_S) == 0.0);
        assert!(sfx.pending.contains(&Sfx::Witness));
        on_heat_event(&heat_ev("reported", "wanted", 1), &mut harbor, &mut fx, &mut sfx, me, 2.0);
        assert_eq!(fx.floaters.last().unwrap().text, "WANTED!");
        assert!(sfx.pending.contains(&Sfx::Wanted) && fx.shake_amp(2.0) > 3.0);
        on_heat_event(&heat_ev("searching", "searching", 1), &mut harbor, &mut fx, &mut sfx, me, 3.0);
        assert_eq!((fx.floaters.last().unwrap().text.as_str(), harbor.heat.severity), ("SEARCHING", 1));
        on_heat_event(&heat_ev("stand_down", "clear", 0), &mut harbor, &mut fx, &mut sfx, me, 4.0);
        assert_eq!(fx.floaters.last().unwrap().text, "CLEAR");
        assert!(sfx.pending.contains(&Sfx::Defuse));
        let mut so = heat_ev("standoff", "wanted", 1);
        so.stage = 2;
        so.guard = "oak_g_rowan".into();
        on_heat_event(&so, &mut harbor, &mut fx, &mut sfx, me, 5.0);
        let f = fx.floaters.last().unwrap();
        assert_eq!((f.text.as_str(), f.anchor.as_deref()), ("STANDOFF", Some("oak_g_rowan")));
        // Curfew hail is remembered (X then settles with the Watch) until resolved.
        let mut hail = heat_ev("curfew_hail", "clear", 0);
        hail.guard = "oak_g_mira".into();
        on_heat_event(&hail, &mut harbor, &mut fx, &mut sfx, me, 6.0);
        assert_eq!(harbor.curfew_hail.as_deref(), Some("oak_g_mira"));
        let mut res = heat_ev("curfew_resolved", "clear", 0);
        res.how = "pass".into();
        on_heat_event(&res, &mut harbor, &mut fx, &mut sfx, me, 7.0);
        assert!(harbor.curfew_hail.is_none());
        assert_eq!(fx.floaters.last().unwrap().text, "CLEAR");
        // Unknown kinds are ignored quietly.
        let n = fx.floaters.len();
        on_heat_event(&heat_ev("mystery", "clear", 0), &mut harbor, &mut fx, &mut sfx, me, 8.0);
        assert_eq!(fx.floaters.len(), n);
    }

    #[test]
    fn x_key_settles_fines_or_pays_shakedowns() {
        let mut f = WorldStateFrame::default();
        assert_eq!(fine_action(Some(&f), false, None), FineAction::Surrender);
        assert!(!fine_urgent(Some(&f), false));
        f.active_events.push(ActiveEventState {
            id: "silas_shakedown".into(),
            phase: "started".into(),
            participants: vec!["oak_m_silas".into(), "oak_c_bertram".into()],
            ..Default::default()
        });
        // Heat 0 + live shakedown: X pays the fee (first participant unless the focus is a participant).
        assert_eq!(fine_action(Some(&f), false, None), FineAction::PayShakedown(Some("oak_m_silas".into())));
        assert_eq!(fine_action(Some(&f), false, Some("oak_c_bertram")), FineAction::PayShakedown(Some("oak_c_bertram".into())));
        assert_eq!(fine_action(Some(&f), false, Some("stranger")), FineAction::PayShakedown(Some("oak_m_silas".into())));
        // Wanted, unpaid bounty or a curfew hail: X always settles with the Watch.
        assert_eq!(fine_action(Some(&f), true, None), FineAction::Surrender);
        f.heat.bounty = 10;
        assert!(fine_urgent(Some(&f), false));
        assert_eq!(fine_action(Some(&f), false, None), FineAction::Surrender);
        f.heat.bounty = 0;
        f.active_events[0].phase = "resolved".into();
        assert_eq!(fine_action(Some(&f), false, None), FineAction::Surrender);
    }

    #[test]
    fn keymap_matches_spec() {
        assert_eq!(normal_action(KeyCode::KeyE), Some(UiAction::Talk));
        assert_eq!(normal_action(KeyCode::Enter), Some(UiAction::FocusInput));
        assert_eq!(normal_action(KeyCode::KeyQ), Some(UiAction::Heavy));
        assert_eq!(normal_action(KeyCode::KeyR), Some(UiAction::QuickHeal));
        assert_eq!(normal_action(KeyCode::KeyF), Some(UiAction::UseSelectedQuickbar));
        assert_eq!(normal_action(KeyCode::Space), Some(UiAction::Dodge));
        for (code, slot) in [
            (KeyCode::Digit1, 0),
            (KeyCode::Digit2, 1),
            (KeyCode::Digit3, 2),
            (KeyCode::Digit4, 3),
            (KeyCode::Digit5, 4),
            (KeyCode::Digit6, 5),
        ] {
            assert_eq!(normal_action(code), Some(UiAction::SelectQuickbar(slot)));
        }
        assert_eq!(normal_action(KeyCode::KeyC), Some(UiAction::SocialMenu));
        assert_eq!(normal_action(KeyCode::KeyG), Some(UiAction::Guild));
        assert_eq!(normal_action(KeyCode::KeyT), Some(UiAction::GuildTracker));
        assert_eq!(normal_action(KeyCode::Tab), Some(UiAction::Journal));
        assert_eq!(normal_action(KeyCode::KeyX), Some(UiAction::CampMenu));
        assert_eq!(normal_action(KeyCode::KeyZ), Some(UiAction::Sleep));
        assert_eq!(normal_action(KeyCode::KeyV), Some(UiAction::SurvivalMenu));
        assert_eq!(normal_action(KeyCode::Backquote), Some(UiAction::TavernMenu));
        assert_eq!(normal_action(KeyCode::KeyB), Some(UiAction::Steal));
        assert_eq!(normal_action(KeyCode::Escape), Some(UiAction::CloseOverlays));
        assert_eq!(normal_action(KeyCode::F1), Some(UiAction::Help));
        assert_eq!(normal_action(KeyCode::F2), Some(UiAction::Inspector));
        assert_eq!(normal_action(KeyCode::F3), Some(UiAction::Mute));
        assert_eq!(normal_action(KeyCode::F4), Some(UiAction::Beat));
        assert_eq!(normal_action(KeyCode::F5), Some(UiAction::Reset));
    }

    #[test]
    fn normal_bindings_have_no_duplicates() {
        for (i, (key, action)) in NORMAL_BINDINGS.iter().enumerate() {
            for (key2, action2) in &NORMAL_BINDINGS[i + 1..] {
                assert_ne!(key, key2, "key {key:?} is bound twice");
                assert_ne!(action, action2, "action {action:?} is bound twice");
            }
        }
    }

    #[test]
    fn no_right_hand_only_bindings() {
        for code in [
            KeyCode::KeyH,
            KeyCode::KeyJ,
            KeyCode::KeyK,
            KeyCode::KeyL,
            KeyCode::KeyY,
            KeyCode::KeyU,
            KeyCode::KeyI,
            KeyCode::KeyO,
            KeyCode::KeyP,
            KeyCode::KeyN,
            KeyCode::Digit7,
            KeyCode::Digit8,
            KeyCode::Digit9,
            KeyCode::Digit0,
            KeyCode::ArrowUp,
            KeyCode::ArrowDown,
            KeyCode::ArrowLeft,
            KeyCode::ArrowRight,
        ] {
            assert_eq!(normal_action(code), None, "{code:?} must not be a gameplay binding");
        }
        // `M` (shop) is the one deliberate right-hand binding, next to the mouse hand's reach.
        assert_eq!(normal_action(KeyCode::KeyM), Some(UiAction::Trade));
        // Every other gameplay action is bound on a left-hand key; Enter stays as a talk alias.
        for (code, action) in NORMAL_BINDINGS {
            assert!(*code == KeyCode::Enter || *code == KeyCode::KeyM || !matches!(
                code,
                KeyCode::KeyH
                    | KeyCode::KeyJ
                    | KeyCode::KeyK
                    | KeyCode::KeyL
                    | KeyCode::KeyY
                    | KeyCode::KeyU
                    | KeyCode::KeyI
                    | KeyCode::KeyO
                    | KeyCode::KeyP
                    | KeyCode::KeyN
                    | KeyCode::KeyM
                    | KeyCode::Digit7
                    | KeyCode::Digit8
                    | KeyCode::Digit9
                    | KeyCode::Digit0
            ), "right-hand key {code:?} is the only binding for {action:?}");
        }
    }

    #[test]
    fn social_menu_digits_and_options() {
        let expected = [
            UiAction::Greet,
            UiAction::Inquire,
            UiAction::Defuse,
            UiAction::Antagonize,
            UiAction::Stare,
            UiAction::Shove,
            UiAction::Weapon,
            UiAction::Bribe,
            UiAction::Confront,
            UiAction::Surrender,
            UiAction::Search,
        ];
        let actual: Vec<UiAction> = SOCIAL_OPTIONS.iter().map(|(_, a)| *a).collect();
        assert_eq!(actual, expected);
        for (i, code) in [
            KeyCode::Digit1,
            KeyCode::Digit2,
            KeyCode::Digit3,
            KeyCode::Digit4,
            KeyCode::Digit5,
            KeyCode::Digit6,
            KeyCode::Digit7,
            KeyCode::Digit8,
            KeyCode::Digit9,
        ]
        .into_iter()
        .enumerate()
        {
            assert_eq!(social_option_for_digit(code), Some(expected[i]));
            assert_eq!(modal_option_for_digit(code), Some(i));
        }
        assert_eq!(social_option_for_digit(KeyCode::Digit0), None);
        assert_eq!(modal_option_for_digit(KeyCode::Digit0), None);
        for action in expected {
            assert!(is_social_option_action(action));
        }
        assert!(!is_social_option_action(UiAction::Attack));
    }

    #[test]
    fn lmb_over_ui_does_not_swing() {
        let mut ui = UiState { started: true, ..Default::default() };
        assert!(lmb_swings(&ui, false, false, false));
        assert!(!lmb_swings(&ui, false, false, true), "clicks over UI must not swing");
        assert!(!lmb_swings(&ui, true, false, false));
        assert!(!lmb_swings(&ui, false, true, false));
        ui.typing = true;
        assert!(!lmb_swings(&ui, false, false, false));
        ui.typing = false;
        ui.started = false;
        assert!(!lmb_swings(&ui, false, false, false));
    }

    #[test]
    fn wheel_cycles_quickbar_selection() {
        assert_eq!(cycle_quickbar(0, 1), 1);
        assert_eq!(cycle_quickbar(QUICKBAR_SLOTS - 1, 1), 0);
        assert_eq!(cycle_quickbar(0, -1), QUICKBAR_SLOTS - 1);
        assert_eq!(cycle_quickbar(2, -1), 1);
    }

    #[test]
    fn ambient_speech_routes_by_earshot() {
        let mut sp = Speech { pos: [10.0, 10.0], text: "Keep it down.".into(), ..Default::default() };
        let near = Some(Vec2::new(12.0, 13.0));
        let far = Some(Vec2::new(20.0, 10.0));
        assert_eq!(route_speech(&sp, far), SpeechRoute::Direct);
        sp.ambient = true;
        // WP2.7: ambient chatter is bubble-only at any distance (no `[Overheard]` chat spam).
        assert_eq!(route_speech(&sp, near), SpeechRoute::BubbleOnly);
        assert_eq!(route_speech(&sp, far), SpeechRoute::BubbleOnly);
        assert_eq!(route_speech(&sp, None), SpeechRoute::BubbleOnly);
        let mut h = WorldFx::default();
        assert_eq!(h.tone_of("a"), (false, ""));
        h.speech_tones.insert("a".into(), (true, "whisper".into()));
        assert_eq!(h.tone_of("a"), (true, "whisper"));
    }

    #[test]
    fn world_events_lanterns_bumps_and_social_feedback() {
        let (mut harbor, mut fx, mut sfx) = (WorldFx::default(), Fx::default(), SfxQueue::default());
        let ev = WorldEventEvt {
            event_id: "market_quarrel".into(),
            title: "Market Square Quarrel".into(),
            phase: "started".into(),
            pos: [9.0, 10.0],
            summary: "Silas Crane argues with Dorran Ironside".into(),
            ..Default::default()
        };
        // Too far away: no ticker.
        on_world_event(&ev, Some(Vec2::new(40.0, 40.0)), &mut harbor, &mut sfx, 1.0);
        assert!(harbor.event_banner.is_none());
        on_world_event(&ev, Some(Vec2::new(10.0, 10.0)), &mut harbor, &mut sfx, 1.0);
        assert_eq!(harbor.event_banner_live(2.0).unwrap().title, "Market Square Quarrel");
        assert!(harbor.event_banner_live(1.0 + EVENT_BANNER_LIFE_S + 0.1).is_none());
        assert!(sfx.pending.contains(&Sfx::Event));
        // Mid-event updates don't re-banner.
        let upd = WorldEventEvt { phase: "updated".into(), title: "Other".into(), ..ev.clone() };
        on_world_event(&upd, Some(Vec2::new(10.0, 10.0)), &mut harbor, &mut sfx, 3.0);
        assert_eq!(harbor.event_banner.as_ref().unwrap().title, "Market Square Quarrel");
        // The cached frame mirrors the event immediately.
        let mut f = WorldStateFrame::default();
        upsert_event(&mut f, &ev);
        upsert_event(&mut f, &WorldEventEvt { phase: "resolved".into(), ..ev.clone() });
        assert_eq!(f.active_events.len(), 1);
        assert_eq!(f.active_events[0].phase, "resolved");

        let l = LanternLitEvt { lantern_id: "lantern_plaza".into(), by: "oak_c_bertram".into(), tick: 3 };
        on_lantern_lit(&l, Some(Vec2::new(8.6, 8.2)), &mut harbor, &mut fx, &mut sfx, 4.0);
        assert_eq!(harbor.lantern_lit_s["lantern_plaza"], 4.0);
        assert!(sfx.pending.contains(&Sfx::Lantern) && !fx.vfx.is_empty());

        on_npc_reaction(&NpcReactionEvt { kind: "bump".into(), count: 1, ..Default::default() }, &mut fx, &mut sfx, 5.0);
        assert!(sfx.pending.contains(&Sfx::Bump) && fx.shake_amp(5.0) > 1.0);

        let v = SocialVerbEvt { verb: "antagonize".into(), target_npc_id: "oak_g_rowan".into(), rung: 2, tick: 1 };
        on_social_verb(&v, Vec2::ZERO, &mut fx, &mut sfx, 6.0);
        let fl = fx.floaters.last().unwrap();
        assert_eq!((fl.text.as_str(), fl.anchor.as_deref()), ("PROVOKED 2/3", Some("oak_g_rowan")));
        assert!(sfx.pending.contains(&Sfx::Antagonize));
        on_social_verb(&SocialVerbEvt { verb: "greet".into(), ..v.clone() }, Vec2::ZERO, &mut fx, &mut sfx, 6.5);
        assert!(sfx.pending.contains(&Sfx::Greet));
    }
}

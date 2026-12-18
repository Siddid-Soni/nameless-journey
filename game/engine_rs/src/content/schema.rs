//! Serde schema for `game/content/*.json`. Every field an author may reasonably omit has a
//! default so drafts stay terse; `validate` catches the mistakes that matter (dangling ids).

use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};

pub type Rect4 = [f64; 4];

pub fn rect_contains(r: &Rect4, p: [f64; 2]) -> bool {
    p[0] >= r[0] && p[0] <= r[2] && p[1] >= r[1] && p[1] <= r[3]
}

// ------------------------------------------------------------------------------------ world.json

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WorldDef {
    #[serde(default)]
    pub schema_version: u32,
    pub title: String,
    #[serde(default)]
    pub subtitle: String,
    #[serde(default)]
    pub genre: String,
    #[serde(default)]
    pub philosophy: String,
    pub start_zone: String,
    pub zones: Vec<String>,
    #[serde(default)]
    pub currency: CurrencyDef,
    pub player: PlayerDef,
    #[serde(default)]
    pub clock: ClockDef,
    #[serde(default)]
    pub links: Vec<LinkDef>,
    #[serde(default)]
    pub chapters: Vec<ChapterDef>,
    #[serde(default)]
    pub lore: HashMap<String, LoreDef>,
    #[serde(default)]
    pub guild: Option<GuildDef>,
    #[serde(default)]
    pub defeat: DefeatDef,
    #[serde(default)]
    pub hunters: HuntersDef,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CurrencyDef {
    pub name: String,
    #[serde(default)]
    pub symbol: String,
}

impl Default for CurrencyDef {
    fn default() -> Self {
        Self { name: "silver".into(), symbol: "s".into() }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ItemQty {
    pub id: String,
    #[serde(default = "one")]
    pub qty: i32,
}

fn one() -> i32 {
    1
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct EquippedDef {
    #[serde(default)]
    pub weapon: Option<String>,
    #[serde(default)]
    pub shield: Option<String>,
    #[serde(default)]
    pub cloak: Option<String>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct SurvivalStart {
    #[serde(default)]
    pub hunger: f64,
    #[serde(default)]
    pub thirst: f64,
    #[serde(default)]
    pub fatigue: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PlayerDef {
    #[serde(default = "player_id")]
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub title: String,
    pub sprite_key: String,
    #[serde(default)]
    pub portrait_key: String,
    #[serde(default)]
    pub spawn: Option<[f64; 2]>,
    #[serde(default)]
    pub facing_deg: f64,
    #[serde(default)]
    pub silver: i64,
    #[serde(default = "hundred")]
    pub hp: f64,
    #[serde(default = "hundred")]
    pub stamina: f64,
    #[serde(default)]
    pub appearance: String,
    #[serde(default)]
    pub items: Vec<ItemQty>,
    #[serde(default)]
    pub equipped: EquippedDef,
    #[serde(default)]
    pub survival: SurvivalStart,
    #[serde(default)]
    pub backstory: String,
}

fn player_id() -> String {
    "player".into()
}

fn hundred() -> f64 {
    100.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BeatDef {
    pub id: String,
    pub from_minute: f64,
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ClockDef {
    #[serde(default = "d_start")]
    pub start_minute: f64,
    #[serde(default = "d_tpm")]
    pub ticks_per_game_minute: i64,
    #[serde(default = "d_dawn")]
    pub dawn_minute: f64,
    #[serde(default = "d_dusk")]
    pub dusk_minute: f64,
    #[serde(default = "d_night")]
    pub night_start_minute: f64,
    #[serde(default = "d_wake")]
    pub wake_minute: f64,
    #[serde(default)]
    pub beats: Vec<BeatDef>,
}

fn d_start() -> f64 {
    900.0
}
fn d_tpm() -> i64 {
    120
}
fn d_dawn() -> f64 {
    300.0
}
fn d_dusk() -> f64 {
    1110.0
}
fn d_night() -> f64 {
    1200.0
}
fn d_wake() -> f64 {
    420.0
}

impl Default for ClockDef {
    fn default() -> Self {
        Self {
            start_minute: d_start(),
            ticks_per_game_minute: d_tpm(),
            dawn_minute: d_dawn(),
            dusk_minute: d_dusk(),
            night_start_minute: d_night(),
            wake_minute: d_wake(),
            beats: Vec::new(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq, Eq, Hash)]
pub struct GateRef {
    pub zone: String,
    pub gate: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LinkDef {
    pub a: GateRef,
    pub b: GateRef,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChapterTrigger {
    pub kind: String,
    #[serde(default)]
    pub zone: Option<String>,
    #[serde(default)]
    pub count: Option<u32>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChapterDef {
    pub id: String,
    pub number: u32,
    pub title: String,
    #[serde(default)]
    pub summary: String,
    pub trigger: ChapterTrigger,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ArchetypeLore {
    pub faction_name: String,
    #[serde(default)]
    pub short_tag: String,
    #[serde(default)]
    pub public_duty: String,
    #[serde(default)]
    pub attitude_toward_strangers: String,
    #[serde(default)]
    pub rival_faction: String,
    #[serde(default)]
    pub jargon_terms: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoreDef {
    pub setting_summary: String,
    #[serde(default)]
    pub active_tension: String,
    #[serde(default)]
    pub laws: Vec<String>,
    #[serde(default)]
    pub public_facts: Vec<String>,
    #[serde(default)]
    pub beat_notes: HashMap<String, String>,
    #[serde(default)]
    pub archetypes: HashMap<String, ArchetypeLore>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GuildDef {
    pub zone: String,
    pub desk_spot: String,
    pub board_spot: String,
    pub clerk_npc: String,
    #[serde(default)]
    pub hall_building: String,
    #[serde(default)]
    pub registration_fee: i64,
    #[serde(default)]
    pub registration_title: String,
    #[serde(default = "two")]
    pub max_active_contracts: usize,
}

fn two() -> usize {
    2
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DefeatDef {
    #[serde(default = "d_toll_frac")]
    pub toll_fraction: f64,
    #[serde(default = "d_toll_min")]
    pub toll_min: i64,
    #[serde(default = "d_wake_hp")]
    pub wake_hp: f64,
    #[serde(default)]
    pub lose_items_kinds: Vec<String>,
    #[serde(default = "d_defeat_msg")]
    pub message: String,
}

fn d_toll_frac() -> f64 {
    0.15
}
fn d_toll_min() -> i64 {
    2
}
fn d_wake_hp() -> f64 {
    35.0
}
fn d_defeat_msg() -> String {
    "You wake wounded at {place}. The toll for your rescue: {toll} silver.".into()
}

impl Default for DefeatDef {
    fn default() -> Self {
        Self {
            toll_fraction: d_toll_frac(),
            toll_min: d_toll_min(),
            wake_hp: d_wake_hp(),
            lose_items_kinds: Vec::new(),
            message: d_defeat_msg(),
        }
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct HuntersDef {
    #[serde(default)]
    pub names: Vec<String>,
    #[serde(default)]
    pub sprite_key: String,
    #[serde(default = "d_hunter_hp")]
    pub hp: f64,
    #[serde(default = "d_hunter_dmg")]
    pub damage: f64,
}

fn d_hunter_hp() -> f64 {
    90.0
}
fn d_hunter_dmg() -> f64 {
    12.0
}

impl Default for HuntersDef {
    fn default() -> Self {
        Self { names: vec!["Bounty Hunter".into()], sprite_key: String::new(), hp: d_hunter_hp(), damage: d_hunter_dmg() }
    }
}

// ------------------------------------------------------------------------------------ zones/*.json

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Deserialize, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ZoneKind {
    #[default]
    TownSafe,
    Wilderness,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RegionDef {
    pub id: String,
    pub tile: String,
    pub rect: Rect4,
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WallDef {
    pub id: String,
    pub rect: Rect4,
    #[serde(default)]
    pub tile: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct DoorDef {
    #[serde(default = "south")]
    pub side: String,
    pub center: f64,
    #[serde(default = "d_door_w")]
    pub width: f64,
}

fn south() -> String {
    "south".into()
}
fn d_door_w() -> f64 {
    1.6
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct BuildingDef {
    pub id: String,
    pub label: String,
    #[serde(default)]
    pub kind: String,
    pub rect: Rect4,
    /// Walk-in building: perimeter walls with a door gap, floor tile inside.
    #[serde(default)]
    pub interior: bool,
    #[serde(default)]
    pub wall_tile: String,
    #[serde(default)]
    pub roof_tile: String,
    #[serde(default)]
    pub floor_tile: String,
    #[serde(default)]
    pub door: Option<DoorDef>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PropDef {
    pub id: String,
    pub prop: String,
    #[serde(default)]
    pub pos: Option<[f64; 2]>,
    #[serde(default)]
    pub rect: Option<Rect4>,
    #[serde(default)]
    pub size_m: Option<[f64; 2]>,
    #[serde(default)]
    pub blocks: bool,
    /// Collider radius for round props (trees, pillars); defaults to the box.
    #[serde(default)]
    pub radius: Option<f64>,
}

impl PropDef {
    /// Footprint rect (`[min_x, min_y, max_x, max_y]`).
    pub fn footprint(&self) -> Rect4 {
        if let Some(r) = self.rect {
            return r;
        }
        let p = self.pos.unwrap_or([0.0, 0.0]);
        if let Some(rad) = self.radius {
            return [p[0] - rad, p[1] - rad, p[0] + rad, p[1] + rad];
        }
        let s = self.size_m.unwrap_or([1.0, 1.0]);
        [p[0] - s[0] * 0.5, p[1] - s[1] * 0.25, p[0] + s[0] * 0.5, p[1] + s[1] * 0.25]
    }

    pub fn center(&self) -> [f64; 2] {
        if let Some(p) = self.pos {
            return p;
        }
        let r = self.footprint();
        [(r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5]
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ScatterDef {
    pub prop: String,
    pub rect: Rect4,
    pub count: usize,
    #[serde(default)]
    pub seed: u64,
    #[serde(default)]
    pub blocks: bool,
    #[serde(default)]
    pub radius: Option<f64>,
    #[serde(default)]
    pub size_m: Option<[f64; 2]>,
    #[serde(default)]
    pub avoid: Vec<Rect4>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StallDef {
    pub id: String,
    pub owner: String,
    pub rect: Rect4,
    pub label: String,
    #[serde(default)]
    pub prop: String,
    #[serde(default = "d_goods")]
    pub goods: i32,
}

fn d_goods() -> i32 {
    4
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LanternDef {
    pub id: String,
    pub pos: [f64; 2],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GateDef {
    pub id: String,
    pub label: String,
    pub pos: [f64; 2],
    #[serde(default = "d_gate_r")]
    pub radius: f64,
    pub arrive: [f64; 2],
    #[serde(default)]
    pub guard_npc: Option<String>,
    #[serde(default)]
    pub guard_spot: Option<String>,
}

fn d_gate_r() -> f64 {
    2.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpotDef {
    pub id: String,
    #[serde(default)]
    pub label: String,
    #[serde(default)]
    pub activity: String,
    pub pos: [f64; 2],
    #[serde(default = "d_cap")]
    pub capacity: usize,
    #[serde(default)]
    pub sheltered: bool,
    #[serde(default = "d_density")]
    pub social_density: f32,
    #[serde(default)]
    pub tags: Vec<String>,
}

fn d_cap() -> usize {
    2
}
fn d_density() -> f32 {
    0.3
}

impl SpotDef {
    pub fn has_tag(&self, t: &str) -> bool {
        self.tags.iter().any(|x| x == t)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InteractableDef {
    pub id: String,
    pub kind: String,
    pub label: String,
    pub pos: [f64; 2],
    #[serde(default)]
    pub prop: String,
    #[serde(default)]
    pub text: Vec<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct InnService {
    pub spot: String,
    #[serde(default)]
    pub keeper: Option<String>,
    #[serde(default = "d_room")]
    pub room_price: i64,
    #[serde(default)]
    pub sleep_spot: Option<String>,
}

fn d_room() -> i64 {
    6
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpotService {
    pub spot: String,
    #[serde(default)]
    pub label: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CottageService {
    pub spot: String,
    pub price: i64,
    #[serde(default)]
    pub building: String,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ServicesDef {
    #[serde(default)]
    pub inn: Option<InnService>,
    #[serde(default)]
    pub tavern: Option<SpotService>,
    #[serde(default)]
    pub cottage: Option<CottageService>,
    #[serde(default)]
    pub fence: Option<SpotService>,
    #[serde(default)]
    pub respawn: Option<SpotService>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PosterSpot {
    pub id: String,
    pub pos: [f64; 2],
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SubAreaDef {
    pub id: String,
    pub label: String,
    pub rect: Rect4,
    #[serde(default)]
    pub danger: f32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpawnRuleDef {
    pub monster: String,
    pub areas: Vec<String>,
    #[serde(default = "d_weight")]
    pub weight: u32,
    #[serde(default = "d_chance")]
    pub chance: f64,
}

fn d_weight() -> u32 {
    1
}
fn d_chance() -> f64 {
    0.3
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MaxAliveDef {
    pub day: usize,
    pub night: usize,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SpawningDef {
    #[serde(default = "d_check")]
    pub check_interval_s: f64,
    pub max_alive: MaxAliveDef,
    #[serde(default = "d_min_pd")]
    pub min_player_distance_m: f64,
    #[serde(default)]
    pub campfire_spawn_bonus: f64,
    #[serde(default)]
    pub day_spawns: Vec<SpawnRuleDef>,
    #[serde(default)]
    pub night_spawns: Vec<SpawnRuleDef>,
}

fn d_check() -> f64 {
    5.0
}
fn d_min_pd() -> f64 {
    6.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ResourceNodeDef {
    pub id: String,
    pub item: String,
    pub pos: [f64; 2],
    #[serde(default)]
    pub prop: String,
    #[serde(default = "d_qty")]
    pub qty: [i32; 2],
    #[serde(default = "d_respawn")]
    pub respawn_minutes: f64,
}

fn d_qty() -> [i32; 2] {
    [1, 1]
}
fn d_respawn() -> f64 {
    240.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CaravanDef {
    pub id: String,
    pub label: String,
    pub from_gate: String,
    pub to_gate: String,
    pub depart_minute: f64,
    pub speed_m_per_min: f64,
    #[serde(default)]
    pub sprite_key: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ZoneDef {
    pub id: String,
    pub name: String,
    pub zone_type: ZoneKind,
    #[serde(default)]
    pub chapter: u32,
    pub size_m: [f64; 2],
    pub ground_tile: String,
    #[serde(default)]
    pub banner: String,
    pub spawn: [f64; 2],
    #[serde(default)]
    pub regions: Vec<RegionDef>,
    #[serde(default)]
    pub walls: Vec<WallDef>,
    #[serde(default)]
    pub buildings: Vec<BuildingDef>,
    #[serde(default)]
    pub props: Vec<PropDef>,
    #[serde(default)]
    pub scatter: Vec<ScatterDef>,
    #[serde(default)]
    pub stalls: Vec<StallDef>,
    #[serde(default)]
    pub lanterns: Vec<LanternDef>,
    #[serde(default)]
    pub gates: Vec<GateDef>,
    #[serde(default)]
    pub spots: Vec<SpotDef>,
    #[serde(default)]
    pub patrols: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub interactables: Vec<InteractableDef>,
    #[serde(default)]
    pub services: ServicesDef,
    #[serde(default)]
    pub poster_spots: Vec<PosterSpot>,
    #[serde(default)]
    pub sub_areas: Vec<SubAreaDef>,
    #[serde(default)]
    pub spawning: Option<SpawningDef>,
    #[serde(default)]
    pub resource_nodes: Vec<ResourceNodeDef>,
    #[serde(default)]
    pub caravans: Vec<CaravanDef>,
}

impl ZoneDef {
    pub fn is_town(&self) -> bool {
        self.zone_type == ZoneKind::TownSafe
    }

    pub fn spot(&self, id: &str) -> Option<&SpotDef> {
        self.spots.iter().find(|s| s.id == id)
    }

    pub fn gate(&self, id: &str) -> Option<&GateDef> {
        self.gates.iter().find(|g| g.id == id)
    }

    pub fn spots_tagged<'a>(&'a self, tag: &'a str) -> impl Iterator<Item = &'a SpotDef> + 'a {
        self.spots.iter().filter(move |s| s.has_tag(tag))
    }

    pub fn sub_area(&self, id: &str) -> Option<&SubAreaDef> {
        self.sub_areas.iter().find(|a| a.id == id)
    }

    /// Label of the sub-area containing `p` (first match), else the zone name.
    pub fn area_label_at(&self, p: [f64; 2]) -> &str {
        self.sub_areas
            .iter()
            .find(|a| rect_contains(&a.rect, p))
            .map(|a| a.label.as_str())
            .unwrap_or(self.name.as_str())
    }

    pub fn building(&self, id: &str) -> Option<&BuildingDef> {
        self.buildings.iter().find(|b| b.id == id)
    }
}

// ------------------------------------------------------------------------------------ npcs.json

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct VoiceCard {
    pub speech_style: String,
    #[serde(default)]
    pub voice_rules: Vec<String>,
    #[serde(default)]
    pub disposition: String,
    #[serde(default = "one")]
    pub polarity: i32,
    #[serde(default)]
    pub rank: i32,
    #[serde(default)]
    pub tic: String,
    #[serde(default)]
    pub stake_kind: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ClueDef {
    pub id: String,
    /// `stash` (found by searching `0` within reach) or `night_sighting` (seen at night).
    pub kind: String,
    pub pos: [f64; 2],
    pub text: String,
    #[serde(default)]
    pub item: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NightStopDef {
    pub pos: [f64; 2],
    pub label: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct WareDef {
    pub item: String,
    #[serde(default)]
    pub price: Option<i64>,
    #[serde(default)]
    pub desc: Option<String>,
}

/// One routine block: a spot id, a named patrol route, or an off-map stop.
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum RoutineEntry {
    Spot(String),
    Patrol { patrol: String },
    Offsite { offsite: String },
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct RoutineDef {
    pub morning: RoutineEntry,
    pub work: RoutineEntry,
    pub evening_tavern: RoutineEntry,
    pub night_sleep: RoutineEntry,
}

impl RoutineDef {
    pub fn entries(&self) -> [(&'static str, &RoutineEntry); 4] {
        [
            ("morning", &self.morning),
            ("work", &self.work),
            ("evening_tavern", &self.evening_tavern),
            ("night_sleep", &self.night_sleep),
        ]
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct TieDef {
    pub to: String,
    #[serde(default)]
    pub relation: String,
    #[serde(default)]
    pub trust: f32,
    #[serde(default)]
    pub fear: f32,
    #[serde(default)]
    pub grudge: f32,
    #[serde(default)]
    pub note: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NpcDef {
    pub id: String,
    pub name: String,
    pub zone: String,
    pub archetype: String,
    pub social_group: String,
    pub role_title: String,
    pub sprite_key: String,
    #[serde(default)]
    pub portrait_key: String,
    pub voice_card: VoiceCard,
    #[serde(default)]
    pub persona: Option<crate::sim::types::PersonaVector>,
    pub personal_stake: String,
    #[serde(default)]
    pub secret_clues: Vec<ClueDef>,
    #[serde(default)]
    pub secret_night_stop: Option<NightStopDef>,
    #[serde(default)]
    pub is_black_market_fence: bool,
    #[serde(default)]
    pub traits: Vec<String>,
    #[serde(default)]
    pub shop_inventory: Vec<WareDef>,
    #[serde(default)]
    pub fence_inventory: Vec<WareDef>,
    pub routine: RoutineDef,
    #[serde(default)]
    pub ties: Vec<TieDef>,
    #[serde(default)]
    pub lines: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub purse: i64,
}

impl NpcDef {
    pub fn has_trait(&self, t: &str) -> bool {
        self.traits.iter().any(|x| x == t)
    }
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct NpcsFile {
    pub npcs: Vec<NpcDef>,
}

// ------------------------------------------------------------------------------------ items.json

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct WeaponStats {
    pub damage: f64,
    pub reach: f64,
    #[serde(default)]
    pub stagger: f64,
    #[serde(default)]
    pub stamina_cost: f64,
    #[serde(default)]
    pub knockback: f64,
    #[serde(default)]
    pub parry_bonus_s: f64,
    #[serde(default = "d_arc")]
    pub arc_deg: f64,
}

fn d_arc() -> f64 {
    110.0
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ShieldStats {
    pub block_reduction: f64,
    #[serde(default)]
    pub stamina_per_block: f64,
    #[serde(default)]
    pub parry_bonus_s: f64,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct CloakStats {
    pub appearance: String,
    #[serde(default)]
    pub warmth: i32,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct ConsumeStats {
    #[serde(default)]
    pub hunger: f64,
    #[serde(default)]
    pub thirst: f64,
    #[serde(default)]
    pub fatigue: f64,
    #[serde(default)]
    pub drunk: f64,
    #[serde(default)]
    pub heal_hp: f64,
    #[serde(default)]
    pub heal_stamina: f64,
    #[serde(default)]
    pub verb: String,
    #[serde(default)]
    pub buff: String,
    #[serde(default)]
    pub buff_duration_s: f64,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CookDef {
    pub into: String,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ItemContentDef {
    pub id: String,
    pub name: String,
    pub kind: String,
    #[serde(default)]
    pub icon: String,
    #[serde(default)]
    pub desc: String,
    #[serde(default)]
    pub base_price: i64,
    #[serde(default)]
    pub weapon: Option<WeaponStats>,
    #[serde(default)]
    pub shield: Option<ShieldStats>,
    #[serde(default)]
    pub cloak: Option<CloakStats>,
    #[serde(default)]
    pub consume: Option<ConsumeStats>,
    #[serde(default)]
    pub cook: Option<CookDef>,
    #[serde(default)]
    pub appearance: Option<String>,
    #[serde(default)]
    pub camp_fuel: bool,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ItemsFile {
    pub items: Vec<ItemContentDef>,
}

// ------------------------------------------------------------------------------------ monsters.json

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum TimeWindow {
    Day,
    Night,
    Any,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LootDef {
    pub item: String,
    #[serde(default = "d_chance1")]
    pub chance: f64,
    #[serde(default = "d_qty")]
    pub qty: [i32; 2],
}

fn d_chance1() -> f64 {
    1.0
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MonsterDef {
    pub id: String,
    pub name: String,
    pub time_window: TimeWindow,
    pub hp: f64,
    pub speed: f64,
    pub damage: f64,
    #[serde(default = "d_cd")]
    pub attack_cooldown_s: f64,
    #[serde(default = "d_ar")]
    pub attack_range_m: f64,
    pub aggro_radius: f64,
    #[serde(default = "d_leash")]
    pub leash_radius: f64,
    #[serde(default)]
    pub campfire_attraction_radius: f64,
    #[serde(default)]
    pub flee_hp_fraction: f64,
    #[serde(default)]
    pub knockback_resist: f64,
    #[serde(default = "d_mr")]
    pub radius_m: f64,
    pub sprite_key: String,
    #[serde(default)]
    pub loot: Vec<LootDef>,
}

fn d_cd() -> f64 {
    1.5
}
fn d_ar() -> f64 {
    1.1
}
fn d_leash() -> f64 {
    14.0
}
fn d_mr() -> f64 {
    0.4
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct MonstersFile {
    pub monsters: Vec<MonsterDef>,
}

// ------------------------------------------------------------------------------------ contracts.json

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ObjectiveDef {
    /// `collect_item` | `kill_monster` | `deliver`
    pub kind: String,
    #[serde(default)]
    pub item: Option<String>,
    #[serde(default)]
    pub monster: Option<String>,
    #[serde(default = "one")]
    pub qty: i32,
    #[serde(default)]
    pub to_zone: Option<String>,
    #[serde(default)]
    pub to_npc: Option<String>,
    #[serde(default)]
    pub before_minute: Option<f64>,
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct RewardDef {
    #[serde(default)]
    pub silver: i64,
    #[serde(default)]
    pub items: Vec<ItemQty>,
    #[serde(default)]
    pub familiarity: i32,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContractDef {
    pub id: String,
    /// `gathering` | `hunting` | `escort` | `ruin_expedition`
    #[serde(rename = "type")]
    pub kind: String,
    pub title: String,
    #[serde(default)]
    pub desc: String,
    #[serde(default)]
    pub giver: Option<String>,
    #[serde(default)]
    pub danger: String,
    pub objective: ObjectiveDef,
    #[serde(default)]
    pub grant_items: Vec<ItemQty>,
    #[serde(default)]
    pub reward: RewardDef,
    #[serde(default)]
    pub late_reward_fraction: Option<f64>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ContractsFile {
    #[serde(default = "d_board")]
    pub board_size: usize,
    #[serde(default = "d_rotate")]
    pub rotate_every_minutes: f64,
    pub contracts: Vec<ContractDef>,
}

fn d_board() -> usize {
    4
}
fn d_rotate() -> f64 {
    1440.0
}

// ------------------------------------------------------------------------------------ dialogue_lines.json

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct PairTalkDef {
    pub a: String,
    pub b: String,
    #[serde(default = "warm")]
    pub tone: String,
    /// `[speaker ("a"|"b"), text]` pairs.
    pub lines: Vec<[String; 2]>,
    #[serde(default)]
    pub secret_from: Vec<String>,
    #[serde(default)]
    pub cover: String,
}

fn warm() -> String {
    "warm".into()
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
pub struct DialogueLines {
    #[serde(default)]
    pub player_social: HashMap<String, String>,
    #[serde(default)]
    pub archetype_lines: HashMap<String, HashMap<String, Vec<String>>>,
    #[serde(default)]
    pub group_lines: HashMap<String, HashMap<String, Vec<String>>>,
    /// social_group -> time block -> barks.
    #[serde(default)]
    pub ambient: HashMap<String, HashMap<String, Vec<String>>>,
    #[serde(default)]
    pub pair_talks: Vec<PairTalkDef>,
    #[serde(default)]
    pub witness_shouts: HashMap<String, String>,
    #[serde(default)]
    pub mock_replies: HashMap<String, Vec<String>>,
    #[serde(default)]
    pub hunters: HashMap<String, String>,
}

// ------------------------------------------------------------------------------------ assets.json

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct FallbackDef {
    pub color: String,
    #[serde(default)]
    pub shape: String,
}

/// One manifest entry. Either `path` (+ geometry) or `alias_of` (+ optional `tint`).
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AssetEntry {
    #[serde(default)]
    pub path: Option<String>,
    #[serde(default)]
    pub alias_of: Option<String>,
    #[serde(default)]
    pub tint: Option<String>,
    #[serde(default)]
    pub cell: Option<[u32; 2]>,
    #[serde(default)]
    pub grid: Option<[u32; 2]>,
    #[serde(default)]
    pub size: Option<[u32; 2]>,
    #[serde(default)]
    pub anchor: Option<[f32; 2]>,
    #[serde(default)]
    pub scale: Option<f32>,
    #[serde(default)]
    pub draw_scale: Option<f32>,
    #[serde(default)]
    pub glow: Option<String>,
    pub fallback: FallbackDef,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct AssetManifest {
    #[serde(default)]
    pub version: u32,
    #[serde(default)]
    pub title: String,
    pub root: String,
    #[serde(default)]
    pub art_direction: Value,
    #[serde(default)]
    pub sprites: BTreeMap<String, AssetEntry>,
    #[serde(default)]
    pub portraits: BTreeMap<String, AssetEntry>,
    #[serde(default)]
    pub tiles: BTreeMap<String, AssetEntry>,
    #[serde(default)]
    pub props: BTreeMap<String, AssetEntry>,
    #[serde(default)]
    pub items: BTreeMap<String, AssetEntry>,
    #[serde(default)]
    pub vfx: BTreeMap<String, AssetEntry>,
}

impl AssetManifest {
    pub fn section(&self, name: &str) -> Option<&BTreeMap<String, AssetEntry>> {
        match name {
            "sprites" => Some(&self.sprites),
            "portraits" => Some(&self.portraits),
            "tiles" => Some(&self.tiles),
            "props" => Some(&self.props),
            "items" => Some(&self.items),
            "vfx" => Some(&self.vfx),
            _ => None,
        }
    }
}

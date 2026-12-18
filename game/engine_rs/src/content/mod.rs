//! Data-driven content layer: everything world-specific (zones, cast, items, monsters, contracts,
//! line banks, asset manifest) loads from `game/content/*.json` at boot and is validated for
//! dangling references before the engine starts. Rust code stays generic: rewriting the story,
//! renaming towns, swapping NPCs or dropping in new PNGs only touches JSON/PNG files.
//!
//! | file                      | type                 |
//! |---------------------------|----------------------|
//! | `world.json`              | [`WorldDef`]         |
//! | `zones/<id>.json`         | [`ZoneDef`]          |
//! | `npcs.json`               | [`NpcsFile`]         |
//! | `items.json`              | [`ItemsFile`]        |
//! | `monsters.json`           | [`MonstersFile`]     |
//! | `contracts.json`          | [`ContractsFile`]    |
//! | `dialogue_lines.json`     | [`DialogueLines`]    |
//! | `assets.json`             | [`AssetManifest`]    |

pub mod schema;

pub use schema::*;

use crate::sim::canon::{CharacterCard, FactionCanon, SocialTie, WorldCanon};
use crate::sim::types::{ActivitySpot, RoutineStop};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};

static PLAYER_NAME: RwLock<String> = RwLock::new(String::new());

/// Install the protagonist's name (`world.json` `player.name`) for engine-generated text.
pub fn set_player_name(name: &str) {
    *PLAYER_NAME.write().expect("player name lock") = name.to_string();
}

/// Placeholder in engine-generated text, filled with [`player_name`] (or "the stranger").
pub const PLAYER_TOKEN: &str = "{player}";

/// The protagonist's name as installed from content ("Traveler" before any content loads).
pub fn player_name() -> String {
    let n = PLAYER_NAME.read().expect("player name lock");
    if n.is_empty() { "Traveler".into() } else { n.clone() }
}

/// Archetypes System 1 understands (one-hot in the obs encoder); everything else is a social group.
pub const NPC_ARCHETYPES: [&str; 3] = ["guard", "merchant", "civilian"];
pub const CONTRACT_KINDS: [&str; 4] = ["gathering", "hunting", "escort", "ruin_expedition"];
pub const OBJECTIVE_KINDS: [&str; 3] = ["collect_item", "kill_monster", "deliver"];
pub const ITEM_KINDS: [&str; 8] = ["weapon", "shield", "cloak", "consumable", "material", "camp", "quest", "key"];
pub const LINE_KEYS: [&str; 8] = ["greet", "cold", "antag1", "antag2", "defuse", "rumor", "bump", "loiter"];

#[derive(Debug, Clone)]
pub struct Content {
    pub dir: PathBuf,
    pub world: WorldDef,
    pub zones: Vec<ZoneDef>,
    pub npcs: Vec<NpcDef>,
    pub items: Vec<ItemContentDef>,
    pub monsters: Vec<MonsterDef>,
    pub contracts: ContractsFile,
    pub lines: DialogueLines,
    pub assets: AssetManifest,
}

pub type SharedContent = Arc<Content>;

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let raw = fs::read_to_string(path).map_err(|e| format!("read {}: {e}", path.display()))?;
    serde_json::from_str(&raw).map_err(|e| format!("parse {}: {e}", path.display()))
}

impl Content {
    /// Default content directory under a repo root.
    pub fn default_dir(repo_root: &Path) -> PathBuf {
        repo_root.join("game/content")
    }

    /// The repo's own `game/content` (tests and tools; the game passes `--content-dir`).
    pub fn load_repo_default() -> Result<Self, String> {
        Self::load(&Path::new(env!("CARGO_MANIFEST_DIR")).join("../content"))
    }

    /// Parse every content file without cross-reference validation (tools / editors).
    pub fn load_unvalidated(dir: &Path) -> Result<Self, String> {
        let world: WorldDef = read_json(&dir.join("world.json"))?;
        let mut zones = Vec::new();
        for zid in &world.zones {
            let z: ZoneDef = read_json(&dir.join("zones").join(format!("{zid}.json")))?;
            if &z.id != zid {
                return Err(format!("zones/{zid}.json declares id {:?}", z.id));
            }
            zones.push(z);
        }
        let npcs: NpcsFile = read_json(&dir.join("npcs.json"))?;
        let items: ItemsFile = read_json(&dir.join("items.json"))?;
        let monsters: MonstersFile = read_json(&dir.join("monsters.json"))?;
        let contracts: ContractsFile = read_json(&dir.join("contracts.json"))?;
        let lines: DialogueLines = read_json(&dir.join("dialogue_lines.json"))?;
        let assets: AssetManifest = read_json(&dir.join("assets.json"))?;
        Ok(Self {
            dir: dir.to_path_buf(),
            world,
            zones,
            npcs: npcs.npcs,
            items: items.items,
            monsters: monsters.monsters,
            contracts,
            lines,
            assets,
        })
    }

    /// Parse + validate; any dangling reference is a hard error listing every problem.
    pub fn load(dir: &Path) -> Result<Self, String> {
        let c = Self::load_unvalidated(dir)?;
        let errs = c.validate();
        if errs.is_empty() {
            Ok(c)
        } else {
            Err(format!("content validation failed ({} problems):\n  - {}", errs.len(), errs.join("\n  - ")))
        }
    }

    // ------------------------------------------------------------------ lookups
    pub fn zone(&self, id: &str) -> Option<&ZoneDef> {
        self.zones.iter().find(|z| z.id == id)
    }

    pub fn npc(&self, id: &str) -> Option<&NpcDef> {
        self.npcs.iter().find(|n| n.id == id)
    }

    pub fn item(&self, id: &str) -> Option<&ItemContentDef> {
        self.items.iter().find(|i| i.id == id)
    }

    pub fn monster(&self, id: &str) -> Option<&MonsterDef> {
        self.monsters.iter().find(|m| m.id == id)
    }

    pub fn contract(&self, id: &str) -> Option<&ContractDef> {
        self.contracts.contracts.iter().find(|c| c.id == id)
    }

    /// NPC ids living in `zone`, in file order (stable cast order).
    pub fn cast_of(&self, zone: &str) -> Vec<String> {
        self.npcs.iter().filter(|n| n.zone == zone).map(|n| n.id.clone()).collect()
    }

    /// The gate on the other side of `(zone, gate)`.
    pub fn linked_gate(&self, zone: &str, gate: &str) -> Option<&GateRef> {
        self.world.links.iter().find_map(|l| {
            if l.a.zone == zone && l.a.gate == gate {
                Some(&l.b)
            } else if l.b.zone == zone && l.b.gate == gate {
                Some(&l.a)
            } else {
                None
            }
        })
    }

    /// Zones reachable in one gate hop from `zone`.
    pub fn neighbors(&self, zone: &str) -> Vec<String> {
        self.zone(zone)
            .map(|z| z.gates.iter().filter_map(|g| self.linked_gate(zone, &g.id)).map(|r| r.zone.clone()).collect())
            .unwrap_or_default()
    }

    /// Resolved line bank for an NPC: archetype defaults < social group < per-NPC lines.
    pub fn lines_for(&self, npc: &NpcDef) -> HashMap<String, Vec<String>> {
        let mut out: HashMap<String, Vec<String>> = HashMap::new();
        if let Some(a) = self.lines.archetype_lines.get(&npc.archetype) {
            out.extend(a.clone());
        }
        if let Some(g) = self.lines.group_lines.get(&npc.social_group) {
            for (k, v) in g {
                if !v.is_empty() {
                    out.insert(k.clone(), v.clone());
                }
            }
        }
        for (k, v) in &npc.lines {
            if !v.is_empty() {
                out.insert(k.clone(), v.clone());
            }
        }
        out
    }

    /// Engine-side character card (the L3 `[CHARACTER]` block + S1 persona) for an NPC.
    pub fn card(&self, npc: &NpcDef) -> CharacterCard {
        let persona = npc.persona.clone().unwrap_or_default();
        let routine = npc
            .routine
            .entries()
            .iter()
            .map(|(block, e)| RoutineStop {
                activity_type: match e {
                    RoutineEntry::Spot(s) => self
                        .zone(&npc.zone)
                        .and_then(|z| z.spot(s))
                        .map(|sp| sp.activity.clone())
                        .unwrap_or_else(|| "idle".into()),
                    RoutineEntry::Patrol { .. } => "patrol".into(),
                    RoutineEntry::Offsite { .. } => "offsite".into(),
                },
                purpose: block.to_string(),
                dwell_s: 30.0,
                retreat_on_beats: Vec::new(),
                time_block: Some(block.to_string()),
            })
            .collect();
        CharacterCard {
            card_id: npc.id.clone(),
            name: npc.name.clone(),
            role_title: npc.role_title.clone(),
            archetype: npc.archetype.clone(),
            voice_rules: npc.voice_card.voice_rules.clone(),
            personal_stake: npc.personal_stake.clone(),
            persona: persona.clone(),
            ties: npc
                .ties
                .iter()
                .map(|t| SocialTie {
                    target_card_id: t.to.clone(),
                    relation_type: t.relation.clone(),
                    trust: t.trust,
                    fear: t.fear,
                    grudge: t.grudge,
                    note: t.note.clone(),
                })
                .collect(),
            polarity: npc.voice_card.polarity,
            disposition: npc.voice_card.disposition.clone(),
            speech_style: npc.voice_card.speech_style.clone(),
            stake_kind: npc.voice_card.stake_kind.clone(),
            rank: npc.voice_card.rank,
            tic: npc.voice_card.tic.clone(),
            variant_of: None,
            routine,
            pace: persona.pace,
            linger: persona.linger,
            is_black_market_fence: npc.is_black_market_fence,
            social_group: npc.social_group.clone(),
            sprite_key: npc.sprite_key.clone(),
            portrait_key: npc.portrait_key.clone(),
            zone: npc.zone.clone(),
            traits: npc.traits.clone(),
            lines: self.lines_for(npc),
        }
    }

    /// Per-zone canon: `L1` lore (identical for every NPC in the zone) + `L2` archetype lore.
    pub fn canon_for_zone(&self, zone_id: &str) -> WorldCanon {
        let zone = self.zone(zone_id);
        let lore = self.world.lore.get(zone_id);
        let factions = lore
            .map(|l| {
                l.archetypes
                    .iter()
                    .map(|(k, a)| {
                        (
                            k.clone(),
                            FactionCanon {
                                faction_name: a.faction_name.clone(),
                                short_tag: a.short_tag.clone(),
                                public_duty: a.public_duty.clone(),
                                attitude_toward_strangers: a.attitude_toward_strangers.clone(),
                                rival_faction: a.rival_faction.clone(),
                                jargon_terms: a.jargon_terms.clone(),
                            },
                        )
                    })
                    .collect()
            })
            .unwrap_or_default();
        let roster = self.npcs.iter().filter(|n| n.zone == zone_id).map(|n| self.card(n)).collect();
        let activity_spots = zone
            .map(|z| {
                z.spots
                    .iter()
                    .map(|s| ActivitySpot {
                        spot_id: s.id.clone(),
                        activity_type: if s.activity.is_empty() { "idle".into() } else { s.activity.clone() },
                        pos: s.pos,
                        capacity: s.capacity.max(1),
                        sheltered: s.sheltered,
                        social_density: s.social_density,
                        allowed_roles: Vec::new(),
                    })
                    .collect()
            })
            .unwrap_or_default();
        let spot_nouns = zone
            .map(|z| z.spots.iter().map(|s| (s.activity.clone(), s.label.clone())).collect())
            .unwrap_or_default();
        WorldCanon {
            world_id: zone_id.to_string(),
            title: zone.map(|z| z.name.clone()).unwrap_or_else(|| self.world.title.clone()),
            split: "game".into(),
            setting_summary: lore.map(|l| l.setting_summary.clone()).unwrap_or_default(),
            active_tension: lore.map(|l| l.active_tension.clone()).unwrap_or_default(),
            local_taboos_or_laws: lore.map(|l| l.laws.clone()).unwrap_or_default(),
            public_facts: lore.map(|l| l.public_facts.clone()).unwrap_or_default(),
            forbidden_out_of_canon_terms: Vec::new(),
            signature_terms: Vec::new(),
            factions,
            roster,
            spare_names: Vec::new(),
            slots: HashMap::new(),
            activity_spots,
            beat_notes: lore.map(|l| l.beat_notes.clone()).unwrap_or_default(),
            beat_words: HashMap::new(),
            spot_nouns,
            tier: "game".into(),
        }
    }

    /// Beat id active at `minutes` (latest `from_minute` <= minute-of-day, wrapping).
    pub fn beat_at(&self, minutes: f64) -> String {
        let m = minutes.rem_euclid(1440.0);
        let beats = &self.world.clock.beats;
        if beats.is_empty() {
            return "day".into();
        }
        let mut sorted: Vec<&BeatDef> = beats.iter().collect();
        sorted.sort_by(|a, b| a.from_minute.total_cmp(&b.from_minute));
        sorted
            .iter()
            .rev()
            .find(|b| b.from_minute <= m)
            .or(sorted.last())
            .map(|b| b.id.clone())
            .unwrap_or_else(|| "day".into())
    }

    pub fn beat_label(&self, beat: &str) -> String {
        self.world
            .clock
            .beats
            .iter()
            .find(|b| b.id == beat)
            .map(|b| if b.label.is_empty() { b.id.clone() } else { b.label.clone() })
            .unwrap_or_else(|| beat.to_string())
    }

    /// Resolve an asset key through `alias_of` chains (max 4 hops).
    pub fn asset<'a>(&'a self, section: &str, key: &str) -> Option<&'a AssetEntry> {
        let sec = self.assets.section(section)?;
        let mut k = key;
        for _ in 0..4 {
            let e = sec.get(k)?;
            match e.alias_of.as_deref() {
                Some(a) if e.path.is_none() => k = a,
                _ => return Some(e),
            }
        }
        None
    }

    // ------------------------------------------------------------------ validation
    /// Every dangling reference / schema violation, one message each (empty = valid).
    pub fn validate(&self) -> Vec<String> {
        let mut e: Vec<String> = Vec::new();
        let w = &self.world;
        let zone_ids: HashSet<&str> = self.zones.iter().map(|z| z.id.as_str()).collect();
        let npc_ids: HashSet<&str> = self.npcs.iter().map(|n| n.id.as_str()).collect();
        let item_ids: HashSet<&str> = self.items.iter().map(|i| i.id.as_str()).collect();
        let monster_ids: HashSet<&str> = self.monsters.iter().map(|m| m.id.as_str()).collect();
        let a = &self.assets;
        let has_asset = |sec: &str, key: &str| a.section(sec).is_some_and(|s| s.contains_key(key));

        // Unique ids.
        let mut dup = |kind: &str, ids: Vec<&str>| {
            let mut seen = HashSet::new();
            for id in ids {
                if !seen.insert(id) {
                    e.push(format!("duplicate {kind} id {id:?}"));
                }
            }
        };
        dup("zone", self.zones.iter().map(|z| z.id.as_str()).collect());
        dup("npc", self.npcs.iter().map(|n| n.id.as_str()).collect());
        dup("item", self.items.iter().map(|i| i.id.as_str()).collect());
        dup("monster", self.monsters.iter().map(|m| m.id.as_str()).collect());
        dup("contract", self.contracts.contracts.iter().map(|c| c.id.as_str()).collect());
        if npc_ids.contains(w.player.id.as_str()) {
            e.push(format!("npc id {:?} collides with the player id", w.player.id));
        }

        // world.json
        if !zone_ids.contains(w.start_zone.as_str()) {
            e.push(format!("world.start_zone {:?} is not a zone", w.start_zone));
        }
        if !self.zones.iter().any(|z| z.is_town()) {
            e.push("world needs at least one town_safe zone".into());
        }
        for z in &w.zones {
            if !w.lore.contains_key(z) {
                e.push(format!("world.lore is missing an L1 entry for zone {z:?}"));
            }
        }
        for k in w.lore.keys() {
            if !zone_ids.contains(k.as_str()) {
                e.push(format!("world.lore has unknown zone {k:?}"));
            }
        }
        for (zid, l) in &w.lore {
            for arch in l.archetypes.keys() {
                if !NPC_ARCHETYPES.contains(&arch.as_str()) {
                    e.push(format!("world.lore.{zid}.archetypes has unknown archetype {arch:?}"));
                }
            }
            for text in std::iter::once(&l.setting_summary).chain(l.laws.iter()).chain(l.public_facts.iter()).chain(l.beat_notes.values()) {
                if has_two_decimal_number(text) {
                    e.push(format!("world.lore.{zid} text {text:?} contains a 2-decimal number (breaks KV leak checks)"));
                }
            }
        }
        for ln in &w.links {
            for r in [&ln.a, &ln.b] {
                match self.zone(&r.zone) {
                    None => e.push(format!("world.links references unknown zone {:?}", r.zone)),
                    Some(z) if z.gate(&r.gate).is_none() => e.push(format!("world.links references unknown gate {}/{}", r.zone, r.gate)),
                    _ => {}
                }
            }
            if ln.a.zone == ln.b.zone {
                e.push(format!("world.links links zone {:?} to itself", ln.a.zone));
            }
        }
        for z in &self.zones {
            for g in &z.gates {
                let n = w.links.iter().filter(|l| (l.a.zone == z.id && l.a.gate == g.id) || (l.b.zone == z.id && l.b.gate == g.id)).count();
                if n != 1 {
                    e.push(format!("gate {}/{} appears in {n} world.links (expected exactly 1)", z.id, g.id));
                }
            }
        }
        for c in &w.chapters {
            if let Some(ref zid) = c.trigger.zone
                && !zone_ids.contains(zid.as_str()) {
                    e.push(format!("chapter {:?} trigger zone {zid:?} unknown", c.id));
                }
            if !["start", "enter_zone", "talk_count", "contract_accepted", "guild_registered"].contains(&c.trigger.kind.as_str()) {
                e.push(format!("chapter {:?} has unknown trigger kind {:?}", c.id, c.trigger.kind));
            }
        }
        let p = &w.player;
        if !has_asset("sprites", &p.sprite_key) {
            e.push(format!("player.sprite_key {:?} not in assets.sprites", p.sprite_key));
        }
        if !p.portrait_key.is_empty() && !has_asset("portraits", &p.portrait_key) {
            e.push(format!("player.portrait_key {:?} not in assets.portraits", p.portrait_key));
        }
        for it in &p.items {
            if !item_ids.contains(it.id.as_str()) {
                e.push(format!("player.items references unknown item {:?}", it.id));
            }
        }
        for (slot, id, kind) in [("weapon", &p.equipped.weapon, "weapon"), ("shield", &p.equipped.shield, "shield"), ("cloak", &p.equipped.cloak, "cloak")] {
            if let Some(id) = id {
                match self.item(id) {
                    None => e.push(format!("player.equipped.{slot} unknown item {id:?}")),
                    Some(i) if i.kind != kind => e.push(format!("player.equipped.{slot} item {id:?} is a {}", i.kind)),
                    _ => {}
                }
            }
        }
        if let Some(sz) = self.zone(&w.start_zone)
            && let Some(sp) = p.spawn
            && !in_bounds(sz, sp) {
                e.push(format!("player.spawn {sp:?} outside {}", sz.id));
            }
        if let Some(ref g) = w.guild {
            match self.zone(&g.zone) {
                None => e.push(format!("guild.zone {:?} unknown", g.zone)),
                Some(z) => {
                    for (what, sid) in [("desk_spot", &g.desk_spot), ("board_spot", &g.board_spot)] {
                        if z.spot(sid).is_none() {
                            e.push(format!("guild.{what} {sid:?} not a spot in {}", z.id));
                        }
                    }
                    if !g.hall_building.is_empty() && z.building(&g.hall_building).is_none() {
                        e.push(format!("guild.hall_building {:?} not a building in {}", g.hall_building, z.id));
                    }
                }
            }
            if !npc_ids.contains(g.clerk_npc.as_str()) {
                e.push(format!("guild.clerk_npc {:?} unknown", g.clerk_npc));
            }
        }

        // zones
        for z in &self.zones {
            let zid = &z.id;
            let spot_ids: HashSet<&str> = z.spots.iter().map(|s| s.id.as_str()).collect();
            if spot_ids.len() != z.spots.len() {
                e.push(format!("zone {zid}: duplicate spot ids"));
            }
            if !has_asset("tiles", &z.ground_tile) {
                e.push(format!("zone {zid}: ground_tile {:?} not in assets.tiles", z.ground_tile));
            }
            if !in_bounds(z, z.spawn) {
                e.push(format!("zone {zid}: spawn outside bounds"));
            }
            for r in &z.regions {
                if !has_asset("tiles", &r.tile) {
                    e.push(format!("zone {zid}: region {} tile {:?} not in assets.tiles", r.id, r.tile));
                }
            }
            for wl in &z.walls {
                if !wl.tile.is_empty() && !has_asset("tiles", &wl.tile) {
                    e.push(format!("zone {zid}: wall {} tile {:?} not in assets.tiles", wl.id, wl.tile));
                }
            }
            for b in &z.buildings {
                for t in [&b.wall_tile, &b.roof_tile, &b.floor_tile] {
                    if !t.is_empty() && !has_asset("tiles", t) {
                        e.push(format!("zone {zid}: building {} tile {t:?} not in assets.tiles", b.id));
                    }
                }
                if b.interior && b.door.is_none() {
                    e.push(format!("zone {zid}: interior building {} has no door", b.id));
                }
            }
            for pr in &z.props {
                if !has_asset("props", &pr.prop) {
                    e.push(format!("zone {zid}: prop {} uses unknown prop key {:?}", pr.id, pr.prop));
                }
                if pr.pos.is_none() && pr.rect.is_none() {
                    e.push(format!("zone {zid}: prop {} needs pos or rect", pr.id));
                }
            }
            for sc in &z.scatter {
                if !has_asset("props", &sc.prop) {
                    e.push(format!("zone {zid}: scatter uses unknown prop key {:?}", sc.prop));
                }
            }
            for st in &z.stalls {
                match self.npc(&st.owner) {
                    None => e.push(format!("zone {zid}: stall {} owner {:?} unknown", st.id, st.owner)),
                    Some(n) if n.zone != *zid => e.push(format!("zone {zid}: stall {} owner {:?} lives in {}", st.id, st.owner, n.zone)),
                    _ => {}
                }
                if !st.prop.is_empty() && !has_asset("props", &st.prop) {
                    e.push(format!("zone {zid}: stall {} prop {:?} not in assets.props", st.id, st.prop));
                }
            }
            for g in &z.gates {
                if !in_bounds(z, g.pos) || !in_bounds(z, g.arrive) {
                    e.push(format!("zone {zid}: gate {} pos/arrive outside bounds", g.id));
                }
                if let Some(ref gn) = g.guard_npc {
                    match self.npc(gn) {
                        None => e.push(format!("zone {zid}: gate {} guard_npc {gn:?} unknown", g.id)),
                        Some(n) if n.zone != *zid => e.push(format!("zone {zid}: gate {} guard_npc {gn:?} lives in {}", g.id, n.zone)),
                        _ => {}
                    }
                }
                if let Some(ref gs) = g.guard_spot
                    && !spot_ids.contains(gs.as_str()) {
                        e.push(format!("zone {zid}: gate {} guard_spot {gs:?} unknown", g.id));
                    }
            }
            for s in &z.spots {
                if !in_bounds(z, s.pos) {
                    e.push(format!("zone {zid}: spot {} outside bounds", s.id));
                }
            }
            for (pid, route) in &z.patrols {
                if route.is_empty() {
                    e.push(format!("zone {zid}: patrol {pid} is empty"));
                }
                for sid in route {
                    if !spot_ids.contains(sid.as_str()) {
                        e.push(format!("zone {zid}: patrol {pid} spot {sid:?} unknown"));
                    }
                }
            }
            for it in &z.interactables {
                if !it.prop.is_empty() && !has_asset("props", &it.prop) {
                    e.push(format!("zone {zid}: interactable {} prop {:?} not in assets.props", it.id, it.prop));
                }
            }
            let sv = &z.services;
            let mut svc_spot = |what: &str, sid: &str| {
                if !spot_ids.contains(sid) {
                    e.push(format!("zone {zid}: services.{what} spot {sid:?} unknown"));
                }
            };
            if let Some(ref inn) = sv.inn {
                svc_spot("inn", &inn.spot);
                if let Some(ref s) = inn.sleep_spot {
                    svc_spot("inn.sleep_spot", s);
                }
            }
            if let Some(ref t) = sv.tavern {
                svc_spot("tavern", &t.spot);
            }
            if let Some(ref c) = sv.cottage {
                svc_spot("cottage", &c.spot);
            }
            if let Some(ref f) = sv.fence {
                svc_spot("fence", &f.spot);
            }
            if let Some(ref r) = sv.respawn {
                svc_spot("respawn", &r.spot);
            }
            if let Some(ref inn) = sv.inn
                && let Some(ref k) = inn.keeper
                && !npc_ids.contains(k.as_str()) {
                    e.push(format!("zone {zid}: services.inn.keeper {k:?} unknown"));
                }
            if z.is_town() {
                if z.spawning.is_some() || !z.caravans.is_empty() {
                    e.push(format!("zone {zid}: town_safe zones may not declare monster spawning or caravans"));
                }
                if sv.respawn.is_none() {
                    e.push(format!("zone {zid}: towns need services.respawn for defeat recovery"));
                }
            }
            let area_ids: HashSet<&str> = z.sub_areas.iter().map(|a| a.id.as_str()).collect();
            if let Some(ref sp) = z.spawning {
                for r in sp.day_spawns.iter().chain(sp.night_spawns.iter()) {
                    if !monster_ids.contains(r.monster.as_str()) {
                        e.push(format!("zone {zid}: spawn rule references unknown monster {:?}", r.monster));
                    }
                    for ar in &r.areas {
                        if !area_ids.contains(ar.as_str()) {
                            e.push(format!("zone {zid}: spawn rule area {ar:?} unknown"));
                        }
                    }
                }
            }
            for rn in &z.resource_nodes {
                if !item_ids.contains(rn.item.as_str()) {
                    e.push(format!("zone {zid}: resource node {} item {:?} unknown", rn.id, rn.item));
                }
                if !rn.prop.is_empty() && !has_asset("props", &rn.prop) {
                    e.push(format!("zone {zid}: resource node {} prop {:?} not in assets.props", rn.id, rn.prop));
                }
            }
            for cv in &z.caravans {
                if z.gate(&cv.from_gate).is_none() || z.gate(&cv.to_gate).is_none() {
                    e.push(format!("zone {zid}: caravan {} gate unknown", cv.id));
                }
                if !cv.sprite_key.is_empty() && !has_asset("props", &cv.sprite_key) && !has_asset("sprites", &cv.sprite_key) {
                    e.push(format!("zone {zid}: caravan {} sprite {:?} not in assets", cv.id, cv.sprite_key));
                }
            }
        }

        // npcs.json
        for n in &self.npcs {
            let nid = &n.id;
            let Some(z) = self.zone(&n.zone) else {
                e.push(format!("npc {nid}: zone {:?} unknown", n.zone));
                continue;
            };
            if !z.is_town() {
                e.push(format!("npc {nid}: must live in a town_safe zone (got {})", z.id));
            }
            if !NPC_ARCHETYPES.contains(&n.archetype.as_str()) {
                e.push(format!("npc {nid}: archetype {:?} not one of {NPC_ARCHETYPES:?}", n.archetype));
            }
            if n.social_group.trim().is_empty() {
                e.push(format!("npc {nid}: empty social_group"));
            }
            if !has_asset("sprites", &n.sprite_key) {
                e.push(format!("npc {nid}: sprite_key {:?} not in assets.sprites", n.sprite_key));
            }
            if !n.portrait_key.is_empty() && !has_asset("portraits", &n.portrait_key) {
                e.push(format!("npc {nid}: portrait_key {:?} not in assets.portraits", n.portrait_key));
            }
            for (block, entry) in n.routine.entries() {
                match entry {
                    RoutineEntry::Spot(s) if z.spot(s).is_none() => e.push(format!("npc {nid}: routine.{block} spot {s:?} not in {}", z.id)),
                    RoutineEntry::Patrol { patrol } if !z.patrols.contains_key(patrol) => {
                        e.push(format!("npc {nid}: routine.{block} patrol {patrol:?} not in {}", z.id))
                    }
                    _ => {}
                }
            }
            for t in &n.ties {
                if !npc_ids.contains(t.to.as_str()) {
                    e.push(format!("npc {nid}: tie to unknown npc {:?}", t.to));
                }
            }
            for wd in n.shop_inventory.iter().chain(n.fence_inventory.iter()) {
                if !item_ids.contains(wd.item.as_str()) {
                    e.push(format!("npc {nid}: ware {:?} not in items.json", wd.item));
                }
            }
            if !n.fence_inventory.is_empty() && !n.is_black_market_fence {
                e.push(format!("npc {nid}: fence_inventory without is_black_market_fence"));
            }
            if n.is_black_market_fence && n.archetype != "merchant" {
                e.push(format!("npc {nid}: black-market fences must be merchants (open_black_market is a merchant verb)"));
            }
            for c in &n.secret_clues {
                if !["stash", "night_sighting"].contains(&c.kind.as_str()) {
                    e.push(format!("npc {nid}: clue {} kind {:?} must be stash|night_sighting", c.id, c.kind));
                }
                if !in_bounds(z, c.pos) {
                    e.push(format!("npc {nid}: clue {} outside {}", c.id, z.id));
                }
                if let Some(ref it) = c.item
                    && !item_ids.contains(it.as_str()) {
                        e.push(format!("npc {nid}: clue {} item {it:?} unknown", c.id));
                    }
            }
            if let Some(ref ns) = n.secret_night_stop
                && !in_bounds(z, ns.pos) {
                    e.push(format!("npc {nid}: secret_night_stop outside {}", z.id));
                }
        }
        let mut clue_ids = HashSet::new();
        for c in self.npcs.iter().flat_map(|n| n.secret_clues.iter()) {
            if !clue_ids.insert(c.id.as_str()) {
                e.push(format!("duplicate clue id {:?}", c.id));
            }
        }

        // items.json
        for it in &self.items {
            if !ITEM_KINDS.contains(&it.kind.as_str()) {
                e.push(format!("item {}: kind {:?} not one of {ITEM_KINDS:?}", it.id, it.kind));
            }
            if !it.icon.is_empty() && !has_asset("items", &it.icon) {
                e.push(format!("item {}: icon {:?} not in assets.items", it.id, it.icon));
            }
            match it.kind.as_str() {
                "weapon" if it.weapon.is_none() => e.push(format!("item {}: weapon without weapon stats", it.id)),
                "shield" if it.shield.is_none() => e.push(format!("item {}: shield without shield stats", it.id)),
                "cloak" if it.cloak.is_none() => e.push(format!("item {}: cloak without cloak stats", it.id)),
                "consumable" if it.consume.is_none() => e.push(format!("item {}: consumable without consume stats", it.id)),
                _ => {}
            }
            if let Some(ref ck) = it.cook
                && !item_ids.contains(ck.into.as_str()) {
                    e.push(format!("item {}: cook.into {:?} unknown", it.id, ck.into));
                }
        }

        // monsters.json
        for m in &self.monsters {
            if !has_asset("sprites", &m.sprite_key) {
                e.push(format!("monster {}: sprite_key {:?} not in assets.sprites", m.id, m.sprite_key));
            }
            if m.hp <= 0.0 || m.speed <= 0.0 {
                e.push(format!("monster {}: hp and speed must be positive", m.id));
            }
            for l in &m.loot {
                if !item_ids.contains(l.item.as_str()) {
                    e.push(format!("monster {}: loot item {:?} unknown", m.id, l.item));
                }
            }
        }

        // contracts.json
        for c in &self.contracts.contracts {
            if !CONTRACT_KINDS.contains(&c.kind.as_str()) {
                e.push(format!("contract {}: type {:?} not one of {CONTRACT_KINDS:?}", c.id, c.kind));
            }
            let o = &c.objective;
            if !OBJECTIVE_KINDS.contains(&o.kind.as_str()) {
                e.push(format!("contract {}: objective.kind {:?} not one of {OBJECTIVE_KINDS:?}", c.id, o.kind));
            }
            match o.kind.as_str() {
                "collect_item" | "deliver" => match o.item.as_deref() {
                    Some(i) if item_ids.contains(i) => {}
                    other => e.push(format!("contract {}: objective item {other:?} unknown", c.id)),
                },
                "kill_monster" => match o.monster.as_deref() {
                    Some(m) if monster_ids.contains(m) => {}
                    other => e.push(format!("contract {}: objective monster {other:?} unknown", c.id)),
                },
                _ => {}
            }
            if o.kind == "deliver" {
                match (o.to_zone.as_deref(), o.to_npc.as_deref()) {
                    (Some(zid), Some(nid)) => {
                        if !zone_ids.contains(zid) {
                            e.push(format!("contract {}: deliver to_zone {zid:?} unknown", c.id));
                        }
                        if self.npc(nid).is_none_or(|n| n.zone != zid) {
                            e.push(format!("contract {}: deliver to_npc {nid:?} not in {zid}", c.id));
                        }
                    }
                    _ => e.push(format!("contract {}: deliver needs to_zone and to_npc", c.id)),
                }
            }
            if let Some(ref g) = c.giver
                && !npc_ids.contains(g.as_str()) {
                    e.push(format!("contract {}: giver {g:?} unknown", c.id));
                }
            for it in c.grant_items.iter().chain(c.reward.items.iter()) {
                if !item_ids.contains(it.id.as_str()) {
                    e.push(format!("contract {}: item {:?} unknown", c.id, it.id));
                }
            }
        }

        // dialogue_lines.json
        for pt in &self.lines.pair_talks {
            match (self.npc(&pt.a), self.npc(&pt.b)) {
                (Some(x), Some(y)) if x.zone == y.zone => {}
                (Some(_), Some(_)) => e.push(format!("pair_talk {}+{}: NPCs live in different zones", pt.a, pt.b)),
                _ => e.push(format!("pair_talk {}+{}: unknown npc", pt.a, pt.b)),
            }
            for s in &pt.secret_from {
                if !npc_ids.contains(s.as_str()) {
                    e.push(format!("pair_talk {}+{}: secret_from {s:?} unknown", pt.a, pt.b));
                }
            }
            for l in &pt.lines {
                if l[0] != "a" && l[0] != "b" {
                    e.push(format!("pair_talk {}+{}: speaker must be \"a\" or \"b\"", pt.a, pt.b));
                }
            }
        }
        for arch in NPC_ARCHETYPES {
            if !self.lines.archetype_lines.contains_key(arch) {
                e.push(format!("dialogue_lines.archetype_lines missing {arch:?}"));
            }
        }

        // assets.json
        for sec in ["sprites", "portraits", "tiles", "props", "items", "vfx"] {
            let Some(map) = a.section(sec) else { continue };
            for (k, ent) in map {
                if ent.path.is_none() && ent.alias_of.is_none() {
                    e.push(format!("assets.{sec}.{k}: needs path or alias_of"));
                }
                if let Some(ref al) = ent.alias_of
                    && !map.contains_key(al) {
                        e.push(format!("assets.{sec}.{k}: alias_of {al:?} unknown"));
                    }
                if parse_hex_color(&ent.fallback.color).is_none() {
                    e.push(format!("assets.{sec}.{k}: fallback color {:?} is not #rrggbb", ent.fallback.color));
                }
                if let Some(ref t) = ent.tint
                    && parse_hex_color(t).is_none() {
                        e.push(format!("assets.{sec}.{k}: tint {t:?} is not #rrggbb"));
                    }
            }
        }
        e
    }

    /// Absolute asset root (`assets.json` `root`, relative to the repo root).
    pub fn asset_root(&self, repo_root: &Path) -> PathBuf {
        let r = Path::new(&self.assets.root);
        if r.is_absolute() { r.to_path_buf() } else { repo_root.join(r) }
    }
}

fn in_bounds(z: &ZoneDef, p: [f64; 2]) -> bool {
    p[0] >= 0.0 && p[1] >= 0.0 && p[0] <= z.size_m[0] && p[1] <= z.size_m[1]
}

/// `#rrggbb` -> (r, g, b).
pub fn parse_hex_color(s: &str) -> Option<(u8, u8, u8)> {
    let h = s.strip_prefix('#')?;
    if h.len() != 6 {
        return None;
    }
    let v = u32::from_str_radix(h, 16).ok()?;
    Some(((v >> 16) as u8, (v >> 8) as u8, v as u8))
}

/// Shared prompt text must never contain `d.dd` numbers (the KV leak check is substring based).
fn has_two_decimal_number(s: &str) -> bool {
    let b = s.as_bytes();
    (0..b.len().saturating_sub(3)).any(|i| b[i].is_ascii_digit() && b[i + 1] == b'.' && b[i + 2].is_ascii_digit() && b[i + 3].is_ascii_digit())
}

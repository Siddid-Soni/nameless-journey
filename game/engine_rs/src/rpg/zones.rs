//! Zone typing + per-zone geometry queries. `ZoneType::TownSafe` zones are 100% monster-free by
//! construction (the single source of truth for the monster boundary); `ZoneType::Wilderness`
//! owns every monster, bounty hunter, campfire, tent and trap. [`ZoneGeom`] answers "am I at the
//! tavern / inn / cottage / gate?" from the zone file's tagged spots and services, so systems
//! never hardcode positions.

use crate::content::{Content, ZoneDef, ZoneKind, rect_contains};
use crate::contract::{ZONE_DANGER_TOWN, ZONE_DANGER_WILDERNESS_DAY, ZONE_DANGER_WILDERNESS_NIGHT};
use crate::sim::types::{ActivitySpot, dist2d};
use serde::Serialize;
use std::collections::HashMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum ZoneType {
    #[default]
    TownSafe,
    Wilderness,
}

impl ZoneType {
    pub fn as_str(self) -> &'static str {
        match self {
            ZoneType::TownSafe => "town_safe",
            ZoneType::Wilderness => "wilderness",
        }
    }

    pub fn from_kind(k: ZoneKind) -> Self {
        match k {
            ZoneKind::TownSafe => ZoneType::TownSafe,
            ZoneKind::Wilderness => ZoneType::Wilderness,
        }
    }

    /// The single source of truth for the monster boundary.
    pub fn monsters_allowed(self) -> bool {
        self == ZoneType::Wilderness
    }

    pub fn camping_allowed(self) -> bool {
        self == ZoneType::Wilderness
    }

    pub fn danger(self, night: bool) -> f32 {
        match (self, night) {
            (ZoneType::TownSafe, _) => ZONE_DANGER_TOWN,
            (ZoneType::Wilderness, false) => ZONE_DANGER_WILDERNESS_DAY,
            (ZoneType::Wilderness, true) => ZONE_DANGER_WILDERNESS_NIGHT,
        }
    }
}

/// Radius around a service / tagged spot that counts as "being there".
pub const SPOT_REACH_M: f64 = 2.2;

#[derive(Debug, Clone)]
pub struct GateGeom {
    pub id: String,
    pub label: String,
    pub pos: [f64; 2],
    pub arrive: [f64; 2],
    pub radius: f64,
    pub to_zone: String,
    pub to_gate: String,
    pub guard_npc: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ServiceGeom {
    pub pos: [f64; 2],
    pub price: i64,
    pub label: String,
    pub keeper: Option<String>,
}

/// Geometry + service lookups for one zone (built after spot snapping).
#[derive(Debug, Clone, Default)]
pub struct ZoneGeom {
    pub zone_id: String,
    pub name: String,
    pub kind: ZoneType,
    pub size: [f64; 2],
    pub spawn: [f64; 2],
    pub tagged: HashMap<String, Vec<(String, [f64; 2])>>,
    pub gates: Vec<GateGeom>,
    pub buildings: HashMap<String, [f64; 4]>,
    pub inn: Option<ServiceGeom>,
    pub inn_sleep: Option<[f64; 2]>,
    pub tavern: Option<[f64; 2]>,
    pub cottage: Option<ServiceGeom>,
    pub fence: Option<[f64; 2]>,
    pub respawn: Option<ServiceGeom>,
    pub posters: Vec<(String, [f64; 2])>,
    /// Named landmarks ("the inn counter", gates...) for `player_motion` phrasing.
    pub landmarks: Vec<(String, [f64; 2])>,
}

impl ZoneGeom {
    pub fn build(content: &Content, zone: &ZoneDef, snapped: &[ActivitySpot]) -> Self {
        let pos_of = |id: &str| snapped.iter().find(|s| s.spot_id == id).map(|s| s.pos).or_else(|| zone.spot(id).map(|s| s.pos));
        let mut tagged: HashMap<String, Vec<(String, [f64; 2])>> = HashMap::new();
        for s in &zone.spots {
            let p = pos_of(&s.id).unwrap_or(s.pos);
            for t in &s.tags {
                tagged.entry(t.clone()).or_default().push((s.id.clone(), p));
            }
        }
        let gates = zone
            .gates
            .iter()
            .map(|g| {
                let to = content.linked_gate(&zone.id, &g.id);
                GateGeom {
                    id: g.id.clone(),
                    label: g.label.clone(),
                    pos: g.pos,
                    arrive: g.arrive,
                    radius: g.radius,
                    to_zone: to.map(|r| r.zone.clone()).unwrap_or_default(),
                    to_gate: to.map(|r| r.gate.clone()).unwrap_or_default(),
                    guard_npc: g.guard_npc.clone(),
                }
            })
            .collect();
        let sv = &zone.services;
        let label_of = |id: &str| zone.spot(id).map(|s| s.label.clone()).unwrap_or_default();
        Self {
            zone_id: zone.id.clone(),
            name: zone.name.clone(),
            kind: ZoneType::from_kind(zone.zone_type),
            size: zone.size_m,
            spawn: zone.spawn,
            tagged,
            gates,
            buildings: zone.buildings.iter().map(|b| (b.id.clone(), b.rect)).collect(),
            inn: sv.inn.as_ref().and_then(|i| Some(ServiceGeom { pos: pos_of(&i.spot)?, price: i.room_price, label: label_of(&i.spot), keeper: i.keeper.clone() })),
            inn_sleep: sv.inn.as_ref().and_then(|i| i.sleep_spot.as_deref().and_then(pos_of)),
            tavern: sv.tavern.as_ref().and_then(|t| pos_of(&t.spot)),
            cottage: sv.cottage.as_ref().and_then(|c| {
                let label = zone.building(&c.building).map(|b| b.label.clone()).unwrap_or_else(|| label_of(&c.spot));
                Some(ServiceGeom { pos: pos_of(&c.spot)?, price: c.price, label, keeper: None })
            }),
            fence: sv.fence.as_ref().and_then(|f| pos_of(&f.spot)),
            respawn: sv.respawn.as_ref().and_then(|r| Some(ServiceGeom { pos: pos_of(&r.spot)?, price: 0, label: if r.label.is_empty() { label_of(&r.spot) } else { r.label.clone() }, keeper: None })),
            posters: zone.poster_spots.iter().map(|p| (p.id.clone(), p.pos)).collect(),
            landmarks: zone
                .spots
                .iter()
                .filter(|s| !s.label.is_empty())
                .map(|s| (format!("the {}", s.label), pos_of(&s.id).unwrap_or(s.pos)))
                .chain(zone.gates.iter().map(|g| (format!("the {}", g.label.to_lowercase()), g.pos)))
                .collect(),
        }
    }

    pub fn is_town(&self) -> bool {
        self.kind == ZoneType::TownSafe
    }

    pub fn near_tag(&self, tag: &str, pos: [f64; 2], r: f64) -> bool {
        self.tagged.get(tag).is_some_and(|v| v.iter().any(|(_, p)| dist2d(*p, pos) <= r))
    }

    pub fn nearest_tag(&self, tag: &str, pos: [f64; 2]) -> Option<[f64; 2]> {
        self.tagged.get(tag)?.iter().map(|(_, p)| *p).min_by(|a, b| dist2d(*a, pos).total_cmp(&dist2d(*b, pos)))
    }

    /// Tavern floor: the tavern service spot or any `tavern`-tagged spot.
    pub fn at_tavern(&self, pos: [f64; 2]) -> bool {
        self.tavern.is_some_and(|t| dist2d(t, pos) <= SPOT_REACH_M + 0.8) || self.near_tag("tavern", pos, SPOT_REACH_M)
    }

    pub fn at_inn(&self, pos: [f64; 2]) -> bool {
        self.inn.as_ref().is_some_and(|i| dist2d(i.pos, pos) <= SPOT_REACH_M) || self.inn_sleep.is_some_and(|s| dist2d(s, pos) <= SPOT_REACH_M) || self.at_tavern(pos)
    }

    pub fn at_cottage(&self, pos: [f64; 2]) -> bool {
        self.cottage.as_ref().is_some_and(|c| dist2d(c.pos, pos) <= SPOT_REACH_M)
    }

    pub fn gate_at(&self, pos: [f64; 2]) -> Option<&GateGeom> {
        self.gates.iter().filter(|g| dist2d(g.pos, pos) <= g.radius).min_by(|a, b| dist2d(a.pos, pos).total_cmp(&dist2d(b.pos, pos)))
    }

    pub fn nearest_gate(&self, pos: [f64; 2]) -> Option<&GateGeom> {
        self.gates.iter().min_by(|a, b| dist2d(a.pos, pos).total_cmp(&dist2d(b.pos, pos)))
    }

    pub fn gate(&self, id: &str) -> Option<&GateGeom> {
        self.gates.iter().find(|g| g.id == id)
    }

    pub fn in_building(&self, id: &str, pos: [f64; 2]) -> bool {
        self.buildings.get(id).is_some_and(|r| rect_contains(r, pos))
    }

    pub fn nearest_guard_post(&self, pos: [f64; 2]) -> Option<[f64; 2]> {
        self.nearest_tag("guard_post", pos)
    }

    /// Safe exits: gates plus the inn/tavern door.
    pub fn nearest_safe_exit(&self, pos: [f64; 2]) -> Option<[f64; 2]> {
        self.gates.iter().map(|g| g.arrive).chain(self.tavern).min_by(|a, b| dist2d(*a, pos).total_cmp(&dist2d(*b, pos)))
    }

    /// Where a defeated player wakes (inn / camp), else the zone spawn.
    pub fn respawn_point(&self) -> ([f64; 2], String) {
        self.respawn.as_ref().map(|r| (r.pos, r.label.clone())).unwrap_or((self.spawn, self.name.clone()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn monster_boundary_is_wilderness_only() {
        assert!(!ZoneType::TownSafe.monsters_allowed());
        assert!(ZoneType::Wilderness.monsters_allowed());
        assert!(!ZoneType::TownSafe.camping_allowed());
        assert_eq!(ZoneType::TownSafe.danger(true), 0.0);
        assert!(ZoneType::Wilderness.danger(true) > ZoneType::Wilderness.danger(false));
    }

    #[test]
    fn geom_answers_service_queries_from_content() {
        let c = Content::load_repo_default().unwrap();
        let z = c.zone("oakwood_village").unwrap();
        let g = ZoneGeom::build(&c, z, &[]);
        let inn = g.inn.clone().unwrap();
        assert!(g.at_inn(inn.pos) && g.at_tavern(g.tavern.unwrap()));
        assert!(g.at_cottage(g.cottage.as_ref().unwrap().pos));
        let gate = &g.gates[0];
        assert_eq!(gate.to_zone, "wilderness");
        assert!(g.gate_at(gate.pos).is_some());
        assert!(g.nearest_guard_post([1.0, 1.0]).is_some());
    }
}

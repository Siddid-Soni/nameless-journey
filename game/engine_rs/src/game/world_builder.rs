//! Generic zone world builder: turns one `game/content/zones/<id>.json` (+ its cast from
//! `npcs.json`) into a physics [`World`], nav grid, NPC agents and the client layout payload.
//! Nothing here knows about any particular town; every position, building and NPC is data.

use crate::content::{Content, NpcDef, Rect4, RoutineEntry, ZoneDef};
use crate::game::items::{build_interactables, item_def};
use crate::game::navigation::{NAV_CLEARANCE, NavGrid};
use crate::rpg::clock::TimeBlock;
use crate::rpg::rng::DetRng;
use crate::sim::canon::{CharacterCard, WorldCanon};
use crate::sim::mind::NpcAgent;
use crate::sim::types::{ActivitySpot, Archetype};
use crate::sim::world::World;
use serde_json::{Value, json};
use std::collections::HashMap;

/// Interior wall thickness for walk-in buildings (metres).
pub const INTERIOR_WALL_M: f64 = 0.4;

#[derive(Debug, Clone)]
pub struct WareSpec {
    pub id: String,
    pub base_price: i64,
    pub desc: String,
}

/// Shop inventory for an NPC from `npcs.json` (`shop_inventory`), priced from `items.json`.
pub fn wares_for_npc(content: &Content, npc_id: &str) -> Vec<WareSpec> {
    content.npc(npc_id).map(|n| wares_from(content, &n.shop_inventory)).unwrap_or_default()
}

/// Black-market stock for a fence (`fence_inventory`).
pub fn fence_wares_for_npc(content: &Content, npc_id: &str) -> Vec<WareSpec> {
    content.npc(npc_id).map(|n| wares_from(content, &n.fence_inventory)).unwrap_or_default()
}

fn wares_from(content: &Content, list: &[crate::content::WareDef]) -> Vec<WareSpec> {
    list.iter()
        .filter_map(|w| {
            let it = content.item(&w.item)?;
            Some(WareSpec {
                id: w.item.clone(),
                base_price: w.price.unwrap_or(it.base_price).max(1),
                desc: w.desc.clone().unwrap_or_else(|| it.desc.clone()),
            })
        })
        .collect()
}

pub fn ware_to_wire(w: &WareSpec, price_mult: f32) -> Value {
    let price = ((w.base_price as f32) * price_mult).round().max(1.0) as i64;
    let d = item_def(&w.id);
    json!({
        "id": w.id,
        "name": d.map(|x| x.name.as_str()).unwrap_or(w.id.as_str()),
        "icon": d.map(|x| x.icon.as_str()).unwrap_or(w.id.as_str()),
        "kind": d.map(|x| x.kind.as_str()).unwrap_or("quest"),
        "base_price": w.base_price,
        "price": price,
        "desc": w.desc,
    })
}

/// A prop after scatter expansion (what the client draws and what may collide).
#[derive(Debug, Clone)]
pub struct PlacedProp {
    pub id: String,
    pub prop: String,
    pub center: [f64; 2],
    pub size: [f64; 2],
    pub footprint: Rect4,
    pub blocks: bool,
}

pub struct BuiltWorld {
    pub zone_id: String,
    pub zone: ZoneDef,
    pub canon: WorldCanon,
    pub world: World,
    pub nav: NavGrid,
    pub agents: HashMap<String, NpcAgent>,
    pub cards_by_npc: HashMap<String, CharacterCard>,
    /// NPC ids living in this zone, in content order.
    pub cast: Vec<String>,
    pub props: Vec<PlacedProp>,
    pub layout_meta: Value,
}

impl BuiltWorld {
    pub fn is_town(&self) -> bool {
        self.zone.is_town()
    }

    pub fn spot_pos(&self, spot_id: &str) -> Option<[f64; 2]> {
        self.world.activity_spots.iter().find(|s| s.spot_id == spot_id).map(|s| s.pos)
    }

    pub fn card(&self, nid: &str) -> Option<&CharacterCard> {
        self.cards_by_npc.get(nid)
    }
}

/// Resolve the spot an NPC should stand at for a time block (patrol -> first waypoint,
/// offsite -> the zone's first gate).
pub fn routine_anchor(zone: &ZoneDef, npc: &NpcDef, block: TimeBlock) -> [f64; 2] {
    let entry = match block {
        TimeBlock::Morning => &npc.routine.morning,
        TimeBlock::Work => &npc.routine.work,
        TimeBlock::EveningTavern => &npc.routine.evening_tavern,
        TimeBlock::NightSleep => &npc.routine.night_sleep,
    };
    let fallback = zone.spawn;
    match entry {
        RoutineEntry::Spot(s) => zone.spot(s).map(|sp| sp.pos).unwrap_or(fallback),
        RoutineEntry::Patrol { patrol } => zone
            .patrols
            .get(patrol)
            .and_then(|r| r.first())
            .and_then(|s| zone.spot(s))
            .map(|sp| sp.pos)
            .unwrap_or(fallback),
        RoutineEntry::Offsite { .. } => zone.gates.first().map(|g| g.arrive).unwrap_or(fallback),
    }
}

fn expand_props(zone: &ZoneDef, seed: u64) -> Vec<PlacedProp> {
    let mut out: Vec<PlacedProp> = zone
        .props
        .iter()
        .map(|p| {
            let fp = p.footprint();
            let size = p.size_m.unwrap_or([(fp[2] - fp[0]).max(0.4), (fp[3] - fp[1]).max(0.4)]);
            PlacedProp { id: p.id.clone(), prop: p.prop.clone(), center: p.center(), size, footprint: fp, blocks: p.blocks }
        })
        .collect();
    // Keep scattered props off gates, spots and resource nodes so routes stay walkable.
    let keep_clear: Vec<([f64; 2], f64)> = zone
        .gates
        .iter()
        .flat_map(|g| [(g.pos, 3.2), (g.arrive, 2.2)])
        .chain(zone.spots.iter().map(|s| (s.pos, 1.8)))
        .chain(zone.resource_nodes.iter().map(|r| (r.pos, 1.4)))
        .chain(std::iter::once((zone.spawn, 2.0)))
        .collect();
    for (si, sc) in zone.scatter.iter().enumerate() {
        let mut rng = DetRng::new(seed ^ sc.seed, 0x5CA7 + si as u64);
        let size = sc.size_m.unwrap_or([1.0, 1.0]);
        let r = sc.radius.unwrap_or(size[0] * 0.3);
        let mut placed = 0;
        let mut tries = 0;
        while placed < sc.count && tries < sc.count * 40 {
            tries += 1;
            let x = sc.rect[0] + rng.next_f64() * (sc.rect[2] - sc.rect[0]);
            let y = sc.rect[1] + rng.next_f64() * (sc.rect[3] - sc.rect[1]);
            let p = [x, y];
            if sc.avoid.iter().any(|a| crate::content::rect_contains(a, p)) {
                continue;
            }
            if keep_clear.iter().any(|(c, d)| (c[0] - x).hypot(c[1] - y) < *d) {
                continue;
            }
            let min_gap = if sc.blocks { (r * 2.0 + 1.15).max(1.4) } else { (r * 2.0 + 0.5).max(1.1) };
            if out.iter().any(|o| (o.center[0] - x).hypot(o.center[1] - y) < min_gap) {
                continue;
            }
            out.push(PlacedProp {
                id: format!("scatter_{si}_{placed}"),
                prop: sc.prop.clone(),
                center: p,
                size,
                footprint: [x - r, y - r, x + r, y + r],
                blocks: sc.blocks,
            });
            placed += 1;
        }
    }
    out
}

fn interior_walls(b: &crate::content::BuildingDef) -> Vec<(String, Rect4)> {
    let [x0, y0, x1, y1] = b.rect;
    let t = INTERIOR_WALL_M;
    let mut sides: Vec<(&str, Rect4)> = vec![
        ("south", [x0, y0, x1, y0 + t]),
        ("north", [x0, y1 - t, x1, y1]),
        ("west", [x0, y0, x0 + t, y1]),
        ("east", [x1 - t, y0, x1, y1]),
    ];
    let mut out = Vec::new();
    let door = b.door.as_ref();
    for (side, r) in sides.drain(..) {
        match door.filter(|d| d.side == side) {
            Some(d) => {
                let half = d.width * 0.5;
                if side == "south" || side == "north" {
                    let (a, z) = (d.center - half, d.center + half);
                    if a > r[0] {
                        out.push((format!("{}_{side}_a", b.id), [r[0], r[1], a, r[3]]));
                    }
                    if z < r[2] {
                        out.push((format!("{}_{side}_b", b.id), [z, r[1], r[2], r[3]]));
                    }
                } else {
                    let (a, z) = (d.center - half, d.center + half);
                    if a > r[1] {
                        out.push((format!("{}_{side}_a", b.id), [r[0], r[1], r[2], a]));
                    }
                    if z < r[3] {
                        out.push((format!("{}_{side}_b", b.id), [r[0], z, r[2], r[3]]));
                    }
                }
            }
            None => out.push((format!("{}_{side}", b.id), r)),
        }
    }
    out
}

/// Build one zone. `minutes` places every resident at its routine spot for the current block.
pub fn build_zone_world(content: &Content, zone_id: &str, seed: u64, minutes: f64) -> Result<BuiltWorld, String> {
    let zone = content.zone(zone_id).ok_or_else(|| format!("unknown zone {zone_id:?}"))?.clone();
    let canon = content.canon_for_zone(zone_id);
    let mut w = World::new(seed, zone_id, zone.size_m[0], zone.size_m[1]);
    w.beat = content.beat_at(minutes);

    for wl in &zone.walls {
        let r = wl.rect;
        w.add_obstacle(&wl.id, r[0], r[1], r[2], r[3], "wall", true, true);
    }
    for b in &zone.buildings {
        if b.interior {
            for (id, r) in interior_walls(b) {
                w.add_obstacle(id, r[0], r[1], r[2], r[3], "wall", true, true);
            }
        } else {
            let r = b.rect;
            w.add_obstacle(&b.id, r[0], r[1], r[2], r[3], "building", true, true);
        }
    }
    let props = expand_props(&zone, seed);
    for p in props.iter().filter(|p| p.blocks) {
        let r = p.footprint;
        let occludes = p.prop.contains("wall") || p.prop.contains("pillar");
        w.add_obstacle(&p.id, r[0], r[1], r[2], r[3], "prop", occludes, true);
    }
    for it in zone.interactables.iter().filter(|it| it.kind == "notice_board") {
        let [x, y] = it.pos;
        w.add_obstacle(&it.id, x - 0.35, y - 0.15, x + 0.35, y + 0.15, "prop", false, true);
    }
    let mut owner_to_stall: HashMap<String, String> = HashMap::new();
    for st in &zone.stalls {
        let r = st.rect;
        w.add_stall(&st.id, r[0], r[1], r[2], r[3], &st.owner, st.goods);
        owner_to_stall.insert(st.owner.clone(), st.id.clone());
    }
    // Guard posts double as alarm points (call_backup / acoustic alarms).
    for sp in zone.spots_tagged("guard_post") {
        w.add_alarm(&sp.id, sp.pos);
    }

    let mut nav = NavGrid::new(w.width, w.height);
    nav.rebuild(&w);
    let spots = clear_activity_spots(&canon.activity_spots, &nav, zone.spawn);
    w.activity_spots = spots.clone();
    let spot_at = |id: &str| spots.iter().find(|s| s.spot_id == id).map(|s| s.pos);

    let spawn = nav.nearest_walkable(zone.spawn);
    w.add_body("player", Archetype::Player, spawn, 0.0, true, Archetype::Player.max_speed());

    let block = TimeBlock::from_minutes(minutes);
    let cast = content.cast_of(zone_id);
    let mut cards_by_npc = HashMap::new();
    let mut agents = HashMap::new();
    for nid in &cast {
        let npc = content.npc(nid).expect("cast member");
        let card = content.card(npc);
        let anchor = match routine_entry(npc, block) {
            RoutineEntry::Spot(s) => spot_at(s).unwrap_or_else(|| routine_anchor(&zone, npc, block)),
            _ => routine_anchor(&zone, npc, block),
        };
        let pos = nav.nearest_walkable(anchor);
        let arch = card.arch();
        let facing = crate::sim::types::crc32_str(nid) as f64 / u32::MAX as f64 * std::f64::consts::TAU;
        w.add_body(nid, arch, pos, facing, false, arch.max_speed());
        if arch == Archetype::Guard {
            w.give_item(nid, "weapon");
        }
        if npc.has_trait("keyholder") {
            w.give_item(nid, "key:gate");
        }
        if arch == Archetype::Merchant || npc.purse >= 10 {
            w.give_item(nid, "reward:coin_pouch");
        }
        let home_spot = match &npc.routine.night_sleep {
            RoutineEntry::Spot(s) => s.clone(),
            _ => zone.spots.first().map(|s| s.id.clone()).unwrap_or_default(),
        };
        let agent = NpcAgent::new(&card, pos, owner_to_stall.get(nid).cloned(), home_spot);
        agents.insert(nid.clone(), agent);
        cards_by_npc.insert(nid.clone(), card);
    }

    let layout_meta = layout_wire(content, &zone, &w, &props, &spots);
    Ok(BuiltWorld { zone_id: zone_id.to_string(), zone, canon, world: w, nav, agents, cards_by_npc, cast, props, layout_meta })
}

fn routine_entry(npc: &NpcDef, block: TimeBlock) -> &RoutineEntry {
    match block {
        TimeBlock::Morning => &npc.routine.morning,
        TimeBlock::Work => &npc.routine.work,
        TimeBlock::EveningTavern => &npc.routine.evening_tavern,
        TimeBlock::NightSleep => &npc.routine.night_sleep,
    }
}

fn r3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn rect_wire(r: &Rect4) -> Value {
    json!({"min_x": r3(r[0]), "min_y": r3(r[1]), "max_x": r3(r[2]), "max_y": r3(r[3])})
}

fn merge(mut base: Value, extra: Value) -> Value {
    if let (Some(b), Some(e)) = (base.as_object_mut(), extra.as_object()) {
        for (k, v) in e {
            b.insert(k.clone(), v.clone());
        }
    }
    base
}

/// Client layout payload (`world_meta.layout`): everything the renderer needs, all from content.
fn layout_wire(content: &Content, zone: &ZoneDef, w: &World, props: &[PlacedProp], spots: &[ActivitySpot]) -> Value {
    let colliders: Vec<Value> = w
        .obstacle_order
        .iter()
        .map(|id| {
            let o = &w.obstacles[id];
            json!({
                "id": o.obstacle_id, "min_x": r3(o.min_x), "min_y": r3(o.min_y), "max_x": r3(o.max_x), "max_y": r3(o.max_y),
                "kind": o.kind, "blocks_movement": o.blocks_movement,
            })
        })
        .collect();
    let gates: Vec<Value> = zone
        .gates
        .iter()
        .map(|g| {
            let to = content.linked_gate(&zone.id, &g.id);
            let to_name = to.and_then(|r| content.zone(&r.zone)).map(|z| z.name.clone()).unwrap_or_default();
            json!({
                "id": g.id, "label": g.label, "x": g.pos[0], "y": g.pos[1], "radius": g.radius,
                "to_zone": to.map(|r| r.zone.clone()), "to_name": to_name,
            })
        })
        .collect();
    let spot_label = |id: &str| zone.spot(id).map(|s| s.label.clone()).unwrap_or_default();
    let spot_tags = |id: &str| zone.spot(id).map(|s| s.tags.clone()).unwrap_or_default();
    json!({
        "world_id": zone.id,
        "zone_id": zone.id,
        "zone_type": if zone.is_town() { "town_safe" } else { "wilderness" },
        "title": zone.name,
        "banner": if zone.banner.is_empty() { zone.name.to_uppercase() } else { zone.banner.clone() },
        "world_title": content.world.title,
        "chapter": zone.chapter,
        "width_m": w.width,
        "height_m": w.height,
        "ground_tile": zone.ground_tile,
        "regions": zone.regions.iter().map(|r| merge(rect_wire(&r.rect), json!({"id": r.id, "tile": r.tile, "label": r.label}))).collect::<Vec<_>>(),
        "walls": zone.walls.iter().map(|x| merge(rect_wire(&x.rect), json!({"id": x.id, "tile": x.tile}))).collect::<Vec<_>>(),
        "buildings": zone.buildings.iter().map(|b| merge(rect_wire(&b.rect), json!({
            "id": b.id, "label": b.label, "kind": b.kind, "interior": b.interior,
            "wall_tile": b.wall_tile, "roof_tile": b.roof_tile, "floor_tile": b.floor_tile,
            "wall_m": INTERIOR_WALL_M,
            "door": b.door.as_ref().map(|d| json!({"side": d.side, "center": d.center, "width": d.width})),
        }))).collect::<Vec<_>>(),
        "props": props.iter().map(|p| merge(rect_wire(&p.footprint), json!({
            "id": p.id, "prop": p.prop, "x": r3(p.center[0]), "y": r3(p.center[1]), "w": p.size[0], "h": p.size[1], "blocks": p.blocks,
        }))).collect::<Vec<_>>(),
        "stalls": zone.stalls.iter().map(|s| merge(rect_wire(&s.rect), json!({
            "id": s.id, "owner_id": s.owner, "label": s.label, "prop": s.prop, "theme": s.prop, "shuttered": false,
        }))).collect::<Vec<_>>(),
        "lanterns": zone.lanterns.iter().map(|l| json!({"id": l.id, "x": l.pos[0], "y": l.pos[1], "has_bell": false})).collect::<Vec<_>>(),
        "gates": gates,
        "doors": [],
        "crates": [],
        "boats": [],
        "activity_spots": spots.iter().map(|sp| json!({
            "spot_id": sp.spot_id, "activity_type": sp.activity_type, "x": sp.pos[0], "y": sp.pos[1],
            "noun": spot_label(&sp.spot_id), "tags": spot_tags(&sp.spot_id),
        })).collect::<Vec<_>>(),
        "interactables": build_interactables(zone).iter().map(|i| i.to_wire()).collect::<Vec<_>>(),
        "resource_nodes": zone.resource_nodes.iter().map(|r| json!({"id": r.id, "item": r.item, "prop": r.prop, "x": r.pos[0], "y": r.pos[1]})).collect::<Vec<_>>(),
        "sub_areas": zone.sub_areas.iter().map(|a| merge(rect_wire(&a.rect), json!({"id": a.id, "label": a.label, "danger": a.danger}))).collect::<Vec<_>>(),
        "colliders": colliders,
        "beats": content.world.clock.beats.iter().map(|b| b.id.clone()).collect::<Vec<_>>(),
        "beat_notes": content.world.lore.get(&zone.id).map(|l| l.beat_notes.clone()).unwrap_or_default(),
        "water_y": 0.0,
    })
}

/// Snap every activity spot (and its capacity slots) onto reachable, well-cleared ground.
pub fn clear_activity_spots(spots: &[ActivitySpot], nav: &NavGrid, reach_from: [f64; 2]) -> Vec<ActivitySpot> {
    let reach = nav.reachable_cells(nav.nearest_walkable(reach_from));
    let stand_clear = NAV_CLEARANCE + 0.08;

    let ok = |center: [f64; 2], sp: &ActivitySpot| -> bool {
        if nav.clearance_at(center) < stand_clear {
            return false;
        }
        let mut probe = sp.clone();
        probe.pos = center;
        for k in 0..sp.capacity.max(1) {
            let p = World::slot_position(&probe, k);
            if !nav.walkable(p) || !reach.contains(&nav.flat(p)) || nav.clearance_at(p) < NAV_CLEARANCE {
                return false;
            }
        }
        true
    };

    let mut out = Vec::with_capacity(spots.len());
    for sp_orig in spots {
        let mut sp = sp_orig.clone();
        let base = sp.pos;
        if ok(base, &sp) {
            out.push(sp);
            continue;
        }
        let mut found = None;
        let mut r = 0.05;
        while r <= 3.0 && found.is_none() {
            let n_ang = ((std::f64::consts::TAU * r / 0.1) as usize).max(16);
            let mut best: Option<(f64, [f64; 2])> = None;
            for k in 0..n_ang {
                let ang = std::f64::consts::TAU * (k as f64) / (n_ang as f64);
                let c = [base[0] + r * ang.cos(), base[1] + r * ang.sin()];
                if ok(c, &sp) {
                    let sc = -nav.clearance_at(c);
                    if best.is_none_or(|b| sc < b.0) {
                        best = Some((sc, c));
                    }
                }
            }
            if let Some((_, c)) = best {
                found = Some([(c[0] * 100.0).round() / 100.0, (c[1] * 100.0).round() / 100.0]);
            }
            r += 0.05;
        }
        sp.pos = found.unwrap_or_else(|| nav.nearest_walkable(base));
        out.push(sp);
    }
    out
}

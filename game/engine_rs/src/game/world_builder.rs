//! Canon Saltmere Wharf world builder (16 named NPCs, harbor obstacles, stalls, gate, spots, wares).

use crate::game::items::{build_interactables, item_def};
use crate::game::navigation::{HarborNavGrid, NAV_CLEARANCE};
use crate::sim::canon::{CharacterCard, WorldCanon};
use crate::sim::mind::NpcAgent;
use crate::sim::types::{ActivitySpot, Archetype};
use crate::sim::world::World;
use serde_json::{Value, json};
use std::collections::HashMap;
use std::f64::consts::PI;

pub const CAST_ORDER: [&str; 16] = [
    // 4 Harbor Watch Guards
    "sw_g_ysolde",
    "sw_g_harl",
    "sw_g_pell",
    "sw_g_corwen",
    // 5 Harbor Guild Merchants
    "sw_m_osric",
    "sw_m_wenna",
    "sw_m_bram",
    "sw_m_hesk",
    "sw_m_liesel",
    // 7 Dockworkers & Townsfolk
    "sw_c_brannoc",
    "sw_c_nessa",
    "sw_c_aldo",
    "sw_c_sorcha",
    "sw_c_eamon",
    "sw_c_magda",
    "sw_c_una",
];

pub const KEYHOLDERS: &[&str] = &["sw_g_ysolde", "sw_g_corwen", "sw_m_osric"];
pub const COUNTER_VENDORS: &[&str] = &["sw_c_sorcha"];

pub fn sprite_archetype_for(card_id: &str) -> &'static str {
    match card_id {
        "sw_g_ysolde" | "sw_g_harl" | "sw_g_pell" | "sw_g_corwen" => "guard",
        "sw_m_osric" | "sw_m_wenna" | "sw_m_bram" | "sw_m_hesk" => "merchant",
        "sw_m_liesel" => "clerk",
        "sw_c_brannoc" | "sw_c_aldo" | "sw_c_eamon" => "docker",
        _ => "townsfolk",
    }
}

pub fn initial_spawn_for(card_id: &str) -> ([f64; 2], f64) {
    match card_id {
        "sw_g_ysolde" => ([15.4, 12.1], -PI * 0.55),
        "sw_g_harl" => ([16.4, 10.6], PI * 0.85),
        "sw_g_pell" => ([13.4, 8.8], -PI * 0.6),
        "sw_g_corwen" => ([16.2, 13.0], -PI * 0.5),
        "sw_m_osric" => ([14.2, 12.2], -PI * 0.65),
        "sw_m_wenna" => ([7.4, 8.5], -PI * 0.45),
        "sw_m_bram" => ([12.5, 14.3], -PI * 0.5),
        "sw_m_hesk" => ([9.9, 11.1], -PI * 0.5),
        "sw_m_liesel" => ([11.6, 13.4], -PI * 0.65),
        "sw_c_brannoc" => ([8.8, 10.2], 0.35),
        "sw_c_nessa" => ([9.4, 9.8], 1.1),
        "sw_c_aldo" => ([11.2, 6.7], -1.2),
        "sw_c_sorcha" => ([6.1, 13.6], -1.4),
        "sw_c_eamon" => ([14.5, 6.2], 2.4),
        "sw_c_magda" => ([8.2, 4.2], 0.8),
        "sw_c_una" => ([4.4, 7.6], -0.3),
        _ => ([10.0, 9.0], 0.0),
    }
}

pub struct StallSpec {
    pub id: &'static str,
    pub owner_id: &'static str,
    pub min_x: f64,
    pub min_y: f64,
    pub max_x: f64,
    pub max_y: f64,
    pub label: &'static str,
    pub theme: &'static str,
}

pub const STALL_SPECS: &[StallSpec] = &[
    StallSpec { id: "wenna_stall", owner_id: "sw_m_wenna", min_x: 6.6, min_y: 9.0, max_x: 8.2, max_y: 9.9, label: "Wenna's Fish Stall", theme: "fish" },
    StallSpec { id: "hesk_stall", owner_id: "sw_m_hesk", min_x: 9.1, min_y: 11.7, max_x: 10.7, max_y: 12.6, label: "Hesk's Bakery Stall", theme: "bread" },
    StallSpec { id: "bram_stall", owner_id: "sw_m_bram", min_x: 11.7, min_y: 14.9, max_x: 13.3, max_y: 15.8, label: "Bram's Rope & Tar", theme: "rope" },
    StallSpec { id: "osric_shed", owner_id: "sw_m_osric", min_x: 13.5, min_y: 12.8, max_x: 14.9, max_y: 13.5, label: "Guild Grain Counter", theme: "grain" },
];

#[derive(Debug, Clone)]
pub struct WareSpec {
    pub id: &'static str,
    pub base_price: i64,
    pub desc: &'static str,
}

pub fn wares_for_merchant(npc_id: &str) -> &'static [WareSpec] {
    match npc_id {
        "sw_m_hesk" => &[
            WareSpec { id: "barley_loaf", base_price: 4, desc: "Dense ration-day barley bread, still warm." },
            WareSpec { id: "salted_hardtack", base_price: 3, desc: "Sea-biscuit stamped with the Guild mark." },
            WareSpec { id: "bonded_grain_sack", base_price: 12, desc: "Heavy burlap sack of storm-saved barley." },
            WareSpec { id: "tavern_ale", base_price: 3, desc: "Stout swapped from Sorcha for day-old loaves." },
        ],
        "sw_m_wenna" => &[
            WareSpec { id: "smoked_herring", base_price: 3, desc: "Oak-smoked catch from the dawn tide." },
            WareSpec { id: "pickled_eels", base_price: 5, desc: "Jarred quay eels in brine and pepper." },
            WareSpec { id: "barley_loaf", base_price: 4, desc: "Traded from Hesk before the bell." },
        ],
        "sw_m_bram" => &[
            WareSpec { id: "tarred_rope", base_price: 5, desc: "Thirty feet of hemp hawser, freshly pitched." },
            WareSpec { id: "lantern_oil", base_price: 6, desc: "Tin flask of whale-oil for curfew nights." },
            WareSpec { id: "guild_wharf_pass", base_price: 10, desc: "Wax-sealed transit chit—asks few questions." },
            WareSpec { id: "belaying_pin", base_price: 9, desc: "Iron-banded hardwood club off a wrecked brig's rail." },
        ],
        "sw_m_osric" => &[
            WareSpec { id: "bonded_grain_sack", base_price: 12, desc: "Sealed Harbor Guild barley from the shed." },
            WareSpec { id: "guild_wharf_pass", base_price: 10, desc: "Stamped quay writ bearing Osric's tally." },
            WareSpec { id: "lantern_oil", base_price: 6, desc: "Watch-grade amber oil for the eastern pier." },
        ],
        "sw_m_liesel" => &[
            WareSpec { id: "guild_wharf_pass", base_price: 10, desc: "Properly ledgered wharf transit chit." },
            WareSpec { id: "barley_loaf", base_price: 4, desc: "Ration-line bread chit redeemable at Hesk's." },
            WareSpec { id: "lantern_oil", base_price: 6, desc: "Standard harbor watch-lantern refill." },
        ],
        "sw_c_sorcha" => &[
            WareSpec { id: "tavern_ale", base_price: 3, desc: "Dark harbor stout, poured from the tap." },
            WareSpec { id: "smoked_herring", base_price: 3, desc: "Bar-snack herring from the tavern smokehouse." },
        ],
        _ => &[
            WareSpec { id: "barley_loaf", base_price: 4, desc: "Ration-day barley bread." },
            WareSpec { id: "smoked_herring", base_price: 3, desc: "Tide-fresh smoked herring." },
            WareSpec { id: "tarred_rope", base_price: 5, desc: "Coiled hemp line for the docks." },
            WareSpec { id: "lantern_oil", base_price: 6, desc: "Tin flask of bright lantern oil." },
        ],
    }
}

pub fn ware_to_wire(w: &WareSpec, price_mult: f32) -> Value {
    let price = ((w.base_price as f32) * price_mult).round().max(1.0) as i64;
    let d = item_def(w.id);
    json!({
        "id": w.id,
        "name": d.map(|x| x.name).unwrap_or(w.id),
        "icon": d.map(|x| x.icon).unwrap_or(w.id),
        "kind": d.map(|x| x.kind).unwrap_or("quest"),
        "base_price": w.base_price,
        "price": price,
        "desc": w.desc,
    })
}

pub struct BuiltWorld {
    pub canon: WorldCanon,
    pub world: World,
    pub nav: HarborNavGrid,
    pub agents: HashMap<String, NpcAgent>,
    pub cards_by_npc: HashMap<String, CharacterCard>,
    pub layout_meta: Value,
}

pub fn build_saltmere_world(canon: WorldCanon, seed: u64) -> BuiltWorld {
    let mut w = World::new(seed, "saltmere_wharf", 20.0, 20.0);

    // Dockside Tavern
    w.add_obstacle("tavern_main", 1.8, 15.8, 7.6, 18.8, "building", true, true);
    // Bonded Grain Shed + south doorway
    w.add_obstacle("grain_shed_west", 14.0, 13.7, 15.2, 18.4, "building", true, true);
    w.add_obstacle("grain_shed_north", 15.2, 17.3, 18.8, 18.4, "building", true, true);
    w.add_obstacle("grain_shed_east", 17.7, 13.7, 18.8, 17.3, "building", true, true);
    w.add_obstacle("grain_shed_south_e", 16.6, 13.7, 17.7, 14.4, "building", true, true);
    w.add_door("shed_gate", 15.2, 13.55, 16.6, 13.95, false, true);

    // Net shed wall
    w.add_obstacle("net_shed_wall", 1.4, 8.6, 3.0, 10.4, "wall", true, true);

    // Crate clusters
    let crate_boxes = [
        ("crates_west", 2.8, 5.2, 3.8, 6.0),
        ("crates_mid", 11.8, 4.6, 12.8, 5.4),
        ("crates_pier", 17.6, 7.4, 18.6, 8.3),
        ("crates_alley", 8.6, 15.4, 9.6, 16.2),
    ];
    for (cid, x0, y0, x1, y1) in crate_boxes {
        w.add_obstacle(cid, x0, y0, x1, y1, "crates", false, true);
    }

    // Water along south shore leaving eastern pier walkway open x=15.4..18.4
    w.add_obstacle("harbor_water_west", 0.0, 0.0, 15.4, 2.2, "water", false, true);
    w.add_obstacle("harbor_water_east", 18.4, 0.0, 20.0, 2.2, "water", false, true);

    // Curfew bell
    w.add_alarm("curfew_bell", [15.0, 10.6]);

    // Stalls
    let mut owner_to_stall: HashMap<String, String> = HashMap::new();
    for st in STALL_SPECS {
        w.add_stall(st.id, st.min_x, st.min_y, st.max_x, st.max_y, st.owner_id, 4);
        owner_to_stall.insert(st.owner_id.to_string(), st.id.to_string());
    }

    let mut nav = HarborNavGrid::new(w.width, w.height);
    nav.rebuild(&w);

    let spots = clear_activity_spots(&canon.activity_spots, &nav);
    w.activity_spots = spots.clone();

    // Player body
    w.add_body("player", Archetype::Player, [10.0, 9.5], PI * 0.45, true, 4.2);
    w.give_item("player", "Tattered Dock Pass");

    // 16 canon NPCs
    let mut cards_by_npc = HashMap::new();
    let mut agents = HashMap::new();
    for (idx, &cid) in CAST_ORDER.iter().enumerate() {
        let card = canon
            .card(cid)
            .unwrap_or_else(|| panic!("missing canon card {cid}"))
            .clone();
        let (raw_pos, facing) = initial_spawn_for(cid);
        let pos = nav.nearest_walkable(raw_pos);
        let arch = card.arch();
        w.add_body(cid, arch, pos, facing, false, arch.max_speed());
        if arch == Archetype::Guard {
            w.give_item(cid, "weapon");
        }
        if KEYHOLDERS.contains(&cid) {
            w.give_item(cid, "key:shed_gate");
        }
        if arch == Archetype::Merchant || matches!(cid, "sw_c_brannoc" | "sw_c_una" | "sw_g_harl") {
            w.give_item(cid, "reward:coin_pouch");
        }
        if matches!(cid, "sw_m_osric" | "sw_m_liesel" | "sw_g_corwen") {
            w.give_item(cid, "reward:grain_chit");
        }
        let home_spot = if idx % 2 == 0 { "home_doorway_w" } else { "home_doorway_e" }.to_string();
        let agent = NpcAgent::new(&card, pos, owner_to_stall.get(cid).cloned(), home_spot);
        agents.insert(cid.to_string(), agent);
        cards_by_npc.insert(cid.to_string(), card);
    }

    let colliders: Vec<Value> = w
        .obstacle_order
        .iter()
        .map(|id| {
            let o = &w.obstacles[id];
            json!({
                "id": o.obstacle_id,
                "min_x": (o.min_x * 1000.0).round() / 1000.0,
                "min_y": (o.min_y * 1000.0).round() / 1000.0,
                "max_x": (o.max_x * 1000.0).round() / 1000.0,
                "max_y": (o.max_y * 1000.0).round() / 1000.0,
                "kind": o.kind,
                "blocks_movement": o.blocks_movement,
            })
        })
        .collect();

    let inters = build_interactables();
    let layout_meta = json!({
        "world_id": canon.world_id,
        "title": canon.title,
        "width_m": w.width,
        "height_m": w.height,
        "water_y": 2.2,
        "pier": {"min_x": 15.4, "min_y": 0.4, "max_x": 18.4, "max_y": 3.2},
        "buildings": [
            {"id": "tavern", "label": "The Tarred Lantern Tavern", "min_x": 1.8, "min_y": 15.8, "max_x": 7.6, "max_y": 18.8, "kind": "tavern"},
            {"id": "grain_shed", "label": "Bonded Grain Shed", "min_x": 14.0, "min_y": 13.7, "max_x": 18.8, "max_y": 18.4, "kind": "grain_shed"},
            {"id": "net_shed", "label": "Net-Mender's Shelter", "min_x": 1.4, "min_y": 8.6, "max_x": 3.0, "max_y": 10.4, "kind": "net_shed"},
        ],
        "doors": [
            {"id": "shed_gate", "label": "Bonded Shed Gate", "min_x": 15.2, "min_y": 13.55, "max_x": 16.6, "max_y": 13.95, "locked": true, "is_open": false},
        ],
        "stalls": STALL_SPECS.iter().map(|s| json!({
            "id": s.id, "owner_id": s.owner_id, "label": s.label, "theme": s.theme,
            "min_x": s.min_x, "min_y": s.min_y, "max_x": s.max_x, "max_y": s.max_y, "shuttered": false,
        })).collect::<Vec<_>>(),
        "crates": crate_boxes.iter().map(|(cid, x0, y0, x1, y1)| json!({
            "id": cid, "min_x": x0, "min_y": y0, "max_x": x1, "max_y": y1,
        })).collect::<Vec<_>>(),
        "lanterns": [
            {"id": "lantern_watch", "x": 15.0, "y": 10.6, "has_bell": true},
            {"id": "lantern_tavern", "x": 7.8, "y": 15.2, "has_bell": false},
            {"id": "lantern_plaza", "x": 8.6, "y": 8.2, "has_bell": false},
            {"id": "lantern_pier", "x": 15.6, "y": 3.4, "has_bell": false},
            {"id": "lantern_west", "x": 3.6, "y": 6.4, "has_bell": false},
            {"id": "lantern_north", "x": 11.4, "y": 16.6, "has_bell": false},
        ],
        "boats": [
            {"id": "boat_west", "x": 5.5, "y": 1.1},
            {"id": "boat_mid", "x": 12.2, "y": 1.0},
            {"id": "boat_pier", "x": 19.1, "y": 1.4},
        ],
        "activity_spots": spots.iter().map(|sp| json!({
            "spot_id": sp.spot_id,
            "activity_type": sp.activity_type,
            "x": sp.pos[0],
            "y": sp.pos[1],
            "noun": canon.spot_nouns.get(&sp.activity_type).cloned().unwrap_or_else(|| sp.spot_id.clone()),
        })).collect::<Vec<_>>(),
        "interactables": inters.iter().map(|i| i.to_wire()).collect::<Vec<_>>(),
        "colliders": colliders,
        "beats": ["calm", "rain", "dusk_curfew", "strike_march"],
        "beat_notes": canon.beat_notes,
    });

    BuiltWorld {
        canon,
        world: w,
        nav,
        agents,
        cards_by_npc,
        layout_meta,
    }
}

fn clear_activity_spots(spots: &[ActivitySpot], nav: &HarborNavGrid) -> Vec<ActivitySpot> {
    let reach = nav.reachable_cells([10.0, 9.0]);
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
        if sp.spot_id == "home_doorway_w" {
            sp.pos = [4.6, 14.6];
        } else if sp.spot_id == "home_doorway_e" {
            sp.pos = [18.7, 12.4];
        }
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

"""Canon Saltmere Wharf world builder (16 named NPCs, harbor obstacles, stalls, gate, spots)."""
from __future__ import annotations

import math
from dataclasses import dataclass, replace as dc_replace
from typing import Any, Optional, Sequence

from npc_bench.canon_pack import CanonBinding, CharacterCard, WorldCanon, get_world
from npc_bench.interfaces import BaseSystem1Policy, BaseSystem2Brain
from npc_bench.scheduler import AILODScheduler, KVPrefixFormatter, TickHarness
from npc_bench.scenarios import _canon_profile
from npc_bench.s2_data_pipeline import TeacherPromptFormatter
from npc_bench.types import ActivitySpot, Archetype
from npc_bench.world import World

from .items import INTERACTABLE_SPECS, ITEM_CATALOG
from .navigation import NAV_CLEARANCE, HarborNavGrid, box_signed_distance

# The locked 16-NPC cast for SALTMERE: CURFEW BELL.
CAST_ORDER: tuple[str, ...] = (
    # 4 Harbor Watch Guards
    "sw_g_ysolde",
    "sw_g_harl",
    "sw_g_pell",
    "sw_g_corwen",
    # 5 Harbor Guild Merchants
    "sw_m_osric",
    "sw_m_wenna",
    "sw_m_bram",
    "sw_m_hesk",
    "sw_m_liesel",
    # 7 Dockworkers & Townsfolk
    "sw_c_brannoc",
    "sw_c_nessa",
    "sw_c_aldo",
    "sw_c_sorcha",
    "sw_c_eamon",
    "sw_c_magda",
    "sw_c_una",
)

KEYHOLDERS: frozenset[str] = frozenset({"sw_g_ysolde", "sw_g_corwen", "sw_m_osric"})

# Sprite/portrait archetype mapping matching game/assets/processed/manifest.json
SPRITE_ARCHETYPE_BY_CARD: dict[str, str] = {
    "sw_g_ysolde": "guard",
    "sw_g_harl": "guard",
    "sw_g_pell": "guard",
    "sw_g_corwen": "guard",
    "sw_m_osric": "merchant",
    "sw_m_wenna": "merchant",
    "sw_m_bram": "merchant",
    "sw_m_hesk": "merchant",
    "sw_m_liesel": "clerk",
    "sw_c_brannoc": "docker",
    "sw_c_nessa": "townsfolk",
    "sw_c_aldo": "docker",
    "sw_c_sorcha": "townsfolk",
    "sw_c_eamon": "docker",
    "sw_c_magda": "townsfolk",
    "sw_c_una": "townsfolk",
}

# Initial spawn coordinates (meters on 20x20m world) and facing (radians).
# Carefully spaced clear of buildings, stalls, and water (y >= 2.2).
INITIAL_SPAWNS: dict[str, tuple[tuple[float, float], float]] = {
    # Guards
    "sw_g_ysolde": ((15.4, 12.1), -math.pi * 0.55),   # Watch-Sergeant near Bonded Grain Shed & checkpoint
    "sw_g_harl": ((16.4, 10.6), math.pi * 0.85),      # Watchman lounging near watch post
    "sw_g_pell": ((13.4, 8.8), -math.pi * 0.6),       # Rookie patrolling central quay
    "sw_g_corwen": ((16.2, 13.0), -math.pi * 0.5),    # Gate Watchman right beside shed_gate
    # Merchants
    "sw_m_osric": ((14.2, 12.2), -math.pi * 0.65),    # Guild Grain Factor outside osric_shed
    "sw_m_wenna": ((7.4, 8.5), -math.pi * 0.45),      # Fishwife at wenna_stall
    "sw_m_bram": ((12.5, 14.3), -math.pi * 0.5),      # Rope & Tar Chandler at bram_stall
    "sw_m_hesk": ((9.9, 11.1), -math.pi * 0.5),       # Baker at hesk_stall (ration line)
    "sw_m_liesel": ((11.6, 13.4), -math.pi * 0.65),   # Guild Tally-Clerk near chandlery & sheds
    # Civilians
    "sw_c_brannoc": ((8.8, 10.2), 0.35),              # Docker Gang Boss eyeing ration line & sheds
    "sw_c_nessa": ((9.4, 9.8), 1.1),                  # Docker's Widow in the ration queue
    "sw_c_aldo": ((11.2, 6.7), -1.2),                 # Retired Sailor on the quay porch bench
    "sw_c_sorcha": ((6.1, 13.6), -1.4),               # Tavern Server outside Dockside Tavern
    "sw_c_eamon": ((14.5, 6.2), 2.4),                 # Lamplighter near pier lantern
    "sw_c_magda": ((8.2, 4.2), 0.8),                  # Eel-Seller down by the shoreline slipway
    "sw_c_una": ((4.4, 7.6), -0.3),                   # Net-Weaver Grandmother under the shade shelter
}

# Stall definitions: (stall_id, owner_card_id, min_x, min_y, max_x, max_y, label, theme)
STALL_SPECS: tuple[tuple[str, str, float, float, float, float, str, str], ...] = (
    ("wenna_stall", "sw_m_wenna", 6.6, 9.0, 8.2, 9.9, "Wenna's Fish Stall", "fish"),
    ("hesk_stall", "sw_m_hesk", 9.1, 11.7, 10.7, 12.6, "Hesk's Bakery Stall", "bread"),
    ("bram_stall", "sw_m_bram", 11.7, 14.9, 13.3, 15.8, "Bram's Rope & Tar", "rope"),
    ("osric_shed", "sw_m_osric", 13.5, 12.8, 14.9, 13.5, "Guild Grain Counter", "grain"),
)

# Curated Saltmere Wharf wares per merchant (with shared default fallback).
MERCHANT_WARES: dict[str, list[dict[str, Any]]] = {
    "sw_m_hesk": [
        {"id": "barley_loaf", "name": "Barley Loaf", "base_price": 4, "desc": "Dense ration-day barley bread, still warm."},
        {"id": "salted_hardtack", "name": "Salted Hardtack", "base_price": 3, "desc": "Sea-biscuit stamped with the Guild mark."},
        {"id": "bonded_grain_sack", "name": "Bonded Grain Sack", "base_price": 12, "desc": "Heavy burlap sack of storm-saved barley."},
        {"id": "tavern_ale", "name": "Tarred Lantern Ale", "base_price": 3, "desc": "Stout swapped from Sorcha for day-old loaves."},
    ],
    "sw_m_wenna": [
        {"id": "smoked_herring", "name": "Smoked Herring", "base_price": 3, "desc": "Oak-smoked catch from the dawn tide."},
        {"id": "pickled_eels", "name": "Pickled Eels", "base_price": 5, "desc": "Jarred quay eels in brine and pepper."},
        {"id": "barley_loaf", "name": "Barley Loaf", "base_price": 4, "desc": "Traded from Hesk before the bell."},
    ],
    "sw_m_bram": [
        {"id": "tarred_rope", "name": "Tarred Rope", "base_price": 5, "desc": "Thirty feet of hemp hawser, freshly pitched."},
        {"id": "lantern_oil", "name": "Lantern Oil", "base_price": 6, "desc": "Tin flask of whale-oil for curfew nights."},
        {"id": "guild_wharf_pass", "name": "Guild Wharf Pass", "base_price": 10, "desc": "Wax-sealed transit chit—asks few questions."},
        {"id": "belaying_pin", "name": "Iron Belaying Pin", "base_price": 9, "desc": "Iron-banded hardwood club off a wrecked brig's rail."},
    ],
    "sw_m_osric": [
        {"id": "bonded_grain_sack", "name": "Bonded Grain Sack", "base_price": 12, "desc": "Sealed Harbor Guild barley from the shed."},
        {"id": "guild_wharf_pass", "name": "Guild Wharf Pass", "base_price": 10, "desc": "Stamped quay writ bearing Osric's tally."},
        {"id": "lantern_oil", "name": "Lantern Oil", "base_price": 6, "desc": "Watch-grade amber oil for the eastern pier."},
    ],
    "sw_m_liesel": [
        {"id": "guild_wharf_pass", "name": "Guild Wharf Pass", "base_price": 10, "desc": "Properly ledgered wharf transit chit."},
        {"id": "barley_loaf", "name": "Barley Loaf", "base_price": 4, "desc": "Ration-line bread chit redeemable at Hesk's."},
        {"id": "lantern_oil", "name": "Lantern Oil", "base_price": 6, "desc": "Standard harbor watch-lantern refill."},
    ],
    # Sorcha sells over the Tarred Lantern's counter (no stall: direct counter trade).
    "sw_c_sorcha": [
        {"id": "tavern_ale", "name": "Tarred Lantern Ale", "base_price": 3, "desc": "Dark harbor stout, poured from the tap."},
        {"id": "smoked_herring", "name": "Smoked Herring", "base_price": 3, "desc": "Bar-snack herring from the tavern smokehouse."},
    ],
}

DEFAULT_WARES: list[dict[str, Any]] = [
    {"id": "barley_loaf", "name": "Barley Loaf", "base_price": 4, "desc": "Ration-day barley bread."},
    {"id": "smoked_herring", "name": "Smoked Herring", "base_price": 3, "desc": "Tide-fresh smoked herring."},
    {"id": "tarred_rope", "name": "Tarred Rope", "base_price": 5, "desc": "Coiled hemp line for the docks."},
    {"id": "lantern_oil", "name": "Lantern Oil", "base_price": 6, "desc": "Tin flask of bright lantern oil."},
    {"id": "bonded_grain_sack", "name": "Bonded Grain Sack", "base_price": 12, "desc": "Heavy sack of Guild grain."},
    {"id": "guild_wharf_pass", "name": "Guild Wharf Pass", "base_price": 10, "desc": "Stamped harbor curfew writ."},
]
# Counter-trade vendors without a market stall (the S2 `open_trade` command needs an open stall).
COUNTER_VENDORS: frozenset[str] = frozenset({"sw_c_sorcha"})


def _sync_ware_names() -> None:
    """Display names / icons always come from the item catalog (inventory names == ware names)."""
    for wares in (*MERCHANT_WARES.values(), DEFAULT_WARES):
        for ware in wares:
            it = ITEM_CATALOG.get(ware["id"])
            if it is not None:
                ware["name"] = it.name
                ware["icon"] = it.icon
                ware["kind"] = it.kind


_sync_ware_names()


SPOT_STAND_CLEARANCE = NAV_CLEARANCE + 0.08     # spot centre keeps a little extra room
OPEN_PLAZA_POS: tuple[float, float] = (10.0, 9.0)
# Authored canon doorways sit *inside* the tavern / grain-shed walls; stand residents on the open cobbles in
# front of each building instead (the clearance check below still verifies these points).
SPOT_STAND_OVERRIDES: dict[str, tuple[float, float]] = {
    "home_doorway_w": (4.6, 14.6),     # south face of the Tarred Lantern Tavern
    "home_doorway_e": (18.7, 12.4),    # lane south-east of the Bonded Grain Shed
}


def _reachable_cells(nav: HarborNavGrid, seed_pos: tuple[float, float]) -> set[int]:
    """4-connected flood fill of walkable cells from the open plaza (gate shut)."""
    start = nav._flat(nav.nearest_walkable(seed_pos))
    seen = {start}
    stack = [start]
    bf = nav._blocked_flat
    ny, nx = nav.ny, nav.nx
    while stack:
        u = stack.pop()
        ui, uj = divmod(u, ny)
        for vi, vj in ((ui + 1, uj), (ui - 1, uj), (ui, uj + 1), (ui, uj - 1)):
            if 0 <= vi < nx and 0 <= vj < ny:
                v = vi * ny + vj
                if v not in seen and not bf[v]:
                    seen.add(v)
                    stack.append(v)
    return seen


def clear_activity_spots(spots: Sequence[ActivitySpot], nav: HarborNavGrid,
                         *, max_shift: float = 3.0) -> list[ActivitySpot]:
    """Shift any spot whose stand point / ring slots touch an inflated obstacle to the closest clear point.

    Only the server-side copy moves (npc_bench canon data is untouched).  Candidates are searched on
    growing rings around the authored position; the chosen point keeps the spot centre
    ``SPOT_STAND_CLEARANCE`` from every solid box and every occupant slot walkable and reachable.
    """
    reach = _reachable_cells(nav, OPEN_PLAZA_POS)

    def ok(center: tuple[float, float], sp: ActivitySpot) -> bool:
        if nav.clearance_at(center) < SPOT_STAND_CLEARANCE:
            return False
        probe = dc_replace(sp, pos=center)
        for k in range(sp.capacity):
            p = World.slot_position(probe, k)
            if not nav.walkable(p) or nav._flat(p) not in reach or nav.clearance_at(p) < NAV_CLEARANCE:
                return False
        return True

    out: list[ActivitySpot] = []
    for sp in spots:
        if sp.spot_id in SPOT_STAND_OVERRIDES:
            sp = dc_replace(sp, pos=SPOT_STAND_OVERRIDES[sp.spot_id])
        base = (float(sp.pos[0]), float(sp.pos[1]))
        if ok(base, sp):
            out.append(sp)
            continue
        found: Optional[tuple[float, float]] = None
        r = 0.05
        while r <= max_shift and found is None:
            n_ang = max(16, int(2 * math.pi * r / 0.1))
            best: Optional[tuple[float, tuple[float, float]]] = None
            for k in range(n_ang):
                ang = 2.0 * math.pi * k / n_ang
                c = (base[0] + r * math.cos(ang), base[1] + r * math.sin(ang))
                if ok(c, sp):
                    score = -nav.clearance_at(c)
                    if best is None or score < best[0]:
                        best = (score, c)
            if best is not None:
                found = (round(best[1][0], 2), round(best[1][1], 2))
            r += 0.05
        if found is None:
            found = nav.nearest_walkable(base)
        out.append(dc_replace(sp, pos=found))
    return out


def build_colliders(w: World) -> list[dict[str, Any]]:
    """Exact physics AABBs for client-side prediction (buildings, stalls, crates, water, shed_gate)."""
    cols: list[dict[str, Any]] = []
    for o in w.obstacles.values():
        cols.append({
            "id": o.obstacle_id,
            "min_x": round(o.min_x, 3),
            "min_y": round(o.min_y, 3),
            "max_x": round(o.max_x, 3),
            "max_y": round(o.max_y, 3),
            "kind": o.kind,
            "blocks_movement": bool(o.blocks_movement),
        })
    return cols


@dataclass
class BuiltWorld:
    canon: WorldCanon
    world: World
    harness: TickHarness
    binding: CanonBinding
    cards_by_npc: dict[str, CharacterCard]
    layout_meta: dict[str, Any]


def build_saltmere_world(
    s1: BaseSystem1Policy,
    s2: BaseSystem2Brain,
    *,
    seed: int = 42,
    prompt_mode: str = "lean",
) -> BuiltWorld:
    """Construct the live Saltmere Wharf TickHarness with 16 canon NPCs and harbor architecture."""
    canon = get_world("saltmere_wharf")
    w = World(seed=seed, scene_id="saltmere_wharf", width=20.0, height=20.0)

    # ------------------------------------------------------------------
    # Harbor architecture (walls, Bonded Grain Shed + locked gate, Tavern,
    # merchant stalls, crates, pier pilings, alarm curfew bell, shoreline)
    # ------------------------------------------------------------------
    # Dockside Tavern (NW building, doorway south toward hearth_table)
    w.add_obstacle("tavern_main", 1.8, 15.8, 7.6, 18.8, kind="building", occludes=True)

    # Bonded Grain Shed (NE building) with an open south doorway at x=[15.2, 16.6]
    w.add_obstacle("grain_shed_west", 14.0, 13.7, 15.2, 18.4, kind="building", occludes=True)
    w.add_obstacle("grain_shed_north", 15.2, 17.3, 18.8, 18.4, kind="building", occludes=True)
    w.add_obstacle("grain_shed_east", 17.7, 13.7, 18.8, 17.3, kind="building", occludes=True)
    w.add_obstacle("grain_shed_south_e", 16.6, 13.7, 17.7, 14.4, kind="building", occludes=True)
    # Interactive locked Bonded Grain Shed Gate!
    gate = w.add_door("shed_gate", 15.2, 13.55, 16.6, 13.95, is_open=False, locked=True)
    # A shut gate is a physical barrier (npc_bench doors default to blocks_movement=False).
    gate.blocks_movement = not bool(gate.metadata.get("open", False))

    # Shade net-shed awning posts on the west quay (does not block shade_shelter spot at 4.0, 8.0)
    w.add_obstacle("net_shed_wall", 1.4, 8.6, 3.0, 10.4, kind="wall", occludes=True)

    # Crate / barrel clusters along the harbor edge
    crate_boxes = [
        ("crates_west", 2.8, 5.2, 3.8, 6.0),
        ("crates_mid", 11.8, 4.6, 12.8, 5.4),
        ("crates_pier", 17.6, 7.4, 18.6, 8.3),
        ("crates_alley", 8.6, 15.4, 9.6, 16.2),
    ]
    for cid, x0, y0, x1, y1 in crate_boxes:
        w.add_obstacle(cid, x0, y0, x1, y1, kind="crates", occludes=False)

    # Water boundary along south shore (y < 2.2), leaving eastern pier walkway open around x=15.8..18.2
    w.add_obstacle("harbor_water_west", 0.0, 0.0, 15.4, 2.2, kind="water", occludes=False, blocks_movement=True)
    w.add_obstacle("harbor_water_east", 18.4, 0.0, 20.0, 2.2, kind="water", occludes=False, blocks_movement=True)

    # Curfew alarm bell at the Watch checkpoint lantern-post
    w.add_alarm("curfew_bell", (15.0, 10.6))

    # Merchant stalls
    owner_to_stall: dict[str, str] = {}
    for stall_id, owner_id, x0, y0, x1, y1, _label, _theme in STALL_SPECS:
        w.add_stall(stall_id, x0, y0, x1, y1, owner_id=owner_id, goods=4)
        owner_to_stall[owner_id] = stall_id

    # Activity spots: every stand point (spot + its occupant ring slots) must sit clear of solid geometry
    # and inside the open, reachable wharf, so routines never send NPCs to grind against a wall.
    nav = HarborNavGrid(w.width, w.height)
    nav.rebuild(w)
    spots = clear_activity_spots(canon.activity_spots, nav)
    w.add_activity_spots(spots)

    # ------------------------------------------------------------------
    # TickHarness with real AI-LOD scheduler + Lean TeacherPromptFormatter
    # ------------------------------------------------------------------
    formatter = TeacherPromptFormatter(canon=True, prompt_mode=prompt_mode)
    scheduler = AILODScheduler(max_tier0=3, max_tier1=8)
    layout_summary = (
        "Saltmere Wharf cobblestone harbor: Bonded Grain Shed with locked iron shed_gate to the northeast, "
        "Dockside Tavern northwest, four market stalls along the central ration plaza, Watch lantern-post east, "
        "and timber fishing pier above dark tidewater to the south."
    )
    h = TickHarness(
        w,
        s1,
        s2,
        seed=seed,
        scheduler=scheduler,
        formatter=formatter,
        s2_latency_ticks=2,
        kv_audit_every=30,
        layout_summary=layout_summary,
        player_id="player",
    )

    # Spawn Kael (player) at (10.0, 9.5) facing slightly north-east toward the plaza
    w.add_body("player", Archetype.PLAYER, (10.0, 9.5), math.pi * 0.45, scripted=True, max_speed=4.2)
    w.give_item("player", "Tattered Dock Pass")

    # Spawn all 16 canon NPCs
    cards_by_npc: dict[str, CharacterCard] = {}
    for card_id in CAST_ORDER:
        card = canon.card(card_id)
        pos, facing = INITIAL_SPAWNS[card_id]
        pos = nav.nearest_walkable(pos)
        stall_id = owner_to_stall.get(card_id)
        prof = _canon_profile(card_id, card, pos, facing, stall_id=stall_id)
        h.add_npc(prof, fov_deg=125.0, view_dist=11.5)
        cards_by_npc[card_id] = card

        # Inventory & tools matching canon role
        if card.archetype is Archetype.GUARD:
            w.give_item(card_id, "weapon")
        if card_id in KEYHOLDERS:
            w.give_item(card_id, "key:shed_gate")
        if card.archetype is Archetype.MERCHANT or card_id in ("sw_c_brannoc", "sw_c_una", "sw_g_harl"):
            w.give_item(card_id, "reward:coin_pouch")
        if card_id in ("sw_m_osric", "sw_m_liesel", "sw_g_corwen"):
            w.give_item(card_id, "reward:grain_chit")

    # Bind canon world + 16 cards (computes social ties & enables game_actions + living world)
    binding = CanonBinding(canon, cards_by_npc)
    h.bind_canon(binding)

    # Load real canon routines for every NPC so they live & move across activity spots
    for idx, card_id in enumerate(CAST_ORDER):
        card = cards_by_npc[card_id]
        if card.routine:
            home_spot = "home_doorway_w" if idx % 2 == 0 else "home_doorway_e"
            h.load_routine(card_id, card.routine, home_spot=home_spot, start_idx=0)

    # Static layout metadata sent to the HTML5 Canvas renderer so geometry matches physics 1:1
    layout_meta: dict[str, Any] = {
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
            {"id": "shed_gate", "label": "Bonded Shed Gate", "min_x": 15.2, "min_y": 13.55, "max_x": 16.6, "max_y": 13.95, "locked": True, "is_open": False},
        ],
        "stalls": [
            {
                "id": sid, "owner_id": oid, "label": label, "theme": theme,
                "min_x": x0, "min_y": y0, "max_x": x1, "max_y": y1, "shuttered": False,
            }
            for sid, oid, x0, y0, x1, y1, label, theme in STALL_SPECS
        ],
        "crates": [
            {"id": cid, "min_x": x0, "min_y": y0, "max_x": x1, "max_y": y1}
            for cid, x0, y0, x1, y1 in crate_boxes
        ],
        "lanterns": [
            {"id": "lantern_watch", "x": 15.0, "y": 10.6, "has_bell": True},
            {"id": "lantern_tavern", "x": 7.8, "y": 15.2, "has_bell": False},
            {"id": "lantern_plaza", "x": 8.6, "y": 8.2, "has_bell": False},
            {"id": "lantern_pier", "x": 15.6, "y": 3.4, "has_bell": False},
            {"id": "lantern_west", "x": 3.6, "y": 6.4, "has_bell": False},
            {"id": "lantern_north", "x": 11.4, "y": 16.6, "has_bell": False},
        ],
        "boats": [
            {"id": "boat_west", "x": 5.5, "y": 1.1},
            {"id": "boat_mid", "x": 12.2, "y": 1.0},
            {"id": "boat_pier", "x": 19.1, "y": 1.4},
        ],
        "activity_spots": [
            {
                "spot_id": sp.spot_id,
                "activity_type": sp.activity_type,
                "x": sp.pos[0],
                "y": sp.pos[1],
                "noun": canon.spot_nouns.get(sp.activity_type, sp.spot_id),
            }
            for sp in spots
        ],
        # Story / loot interactables (no colliders: they never alter the nav raster)
        "interactables": [
            {"id": spec["interactable_id"], "label": spec["label"], "kind": spec["kind"], "x": spec["x"],
             "y": spec["y"], "prompt": spec["prompt"], "requires_open_door": spec.get("requires_open_door") or None}
            for spec in INTERACTABLE_SPECS
        ],
        "colliders": build_colliders(w),
        "beats": list(canon.beat_notes.keys()),
        "beat_notes": dict(canon.beat_notes),
    }

    return BuiltWorld(
        canon=canon,
        world=w,
        harness=h,
        binding=binding,
        cards_by_npc=cards_by_npc,
        layout_meta=layout_meta,
    )

"""SALTMERE: CURFEW BELL item catalog, player inventory, ground loot and world interactables.

Pure game-side data (no npc_bench imports): the engine owns placement / side effects, this module owns
*what* items are and *how* the player's bag behaves.  Icon keys match the pixel-art item sheet.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Optional

ITEM_KINDS: tuple[str, ...] = ("weapon", "consumable", "quest")


@dataclass(frozen=True)
class ItemDef:
    item_id: str
    name: str
    kind: str
    icon: str
    desc: str
    # weapon stats
    damage: float = 0.0
    reach: float = 0.0
    stagger: float = 0.0
    stamina_cost: float = 0.0
    parry_bonus_s: float = 0.0
    # consumable effects
    heal_hp: float = 0.0
    heal_stamina: float = 0.0
    buff_id: str = ""
    buff_duration_s: float = 0.0
    tactical: str = ""
    # economy (merchant base price; 0 = not normally sold)
    base_price: int = 0

    @property
    def is_weapon(self) -> bool:
        return self.kind == "weapon"

    @property
    def is_consumable(self) -> bool:
        return self.kind == "consumable"

    @property
    def is_quest(self) -> bool:
        return self.kind == "quest"

    def to_wire(self, qty: int = 1, *, equipped: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "id": self.item_id,
            "name": self.name,
            "kind": self.kind,
            "icon": self.icon,
            "desc": self.desc,
            "qty": int(qty),
        }
        if self.is_weapon:
            out.update({
                "damage": self.damage, "reach": self.reach, "stagger": self.stagger,
                "stamina_cost": self.stamina_cost, "parry_bonus_s": self.parry_bonus_s, "equipped": equipped,
            })
        elif self.is_consumable:
            out.update({"heal_hp": self.heal_hp, "heal_stamina": self.heal_stamina})
            if self.buff_id:
                out.update({"buff_id": self.buff_id, "buff_duration_s": self.buff_duration_s})
            if self.tactical:
                out["tactical"] = self.tactical
        return out


def _w(item_id: str, name: str, icon: str, desc: str, *, damage: float, reach: float, stagger: float,
       stamina_cost: float, parry_bonus_s: float = 0.0, base_price: int = 0) -> ItemDef:
    return ItemDef(item_id, name, "weapon", icon, desc, damage=damage, reach=reach, stagger=stagger,
                   stamina_cost=stamina_cost, parry_bonus_s=parry_bonus_s, base_price=base_price)


def _c(item_id: str, name: str, icon: str, desc: str, *, heal_hp: float, heal_stamina: float, buff_id: str = "",
       buff_duration_s: float = 0.0, tactical: str = "", base_price: int = 0) -> ItemDef:
    return ItemDef(item_id, name, "consumable", icon, desc, heal_hp=heal_hp, heal_stamina=heal_stamina,
                   buff_id=buff_id, buff_duration_s=buff_duration_s, tactical=tactical, base_price=base_price)


def _q(item_id: str, name: str, icon: str, desc: str, *, base_price: int = 0) -> ItemDef:
    return ItemDef(item_id, name, "quest", icon, desc, base_price=base_price)


_ALL_ITEMS: tuple[ItemDef, ...] = (
    # --- weapons ------------------------------------------------------------------------------
    _w("dock_knife", "Harbor Dock-Knife", "dock_knife",
       "Curved salt-pitted steel blade. Fast three-hit harbor slash.",
       damage=14, reach=1.55, stagger=0.35, stamina_cost=12, base_price=6),
    _w("belaying_pin", "Iron Belaying Pin", "belaying_pin",
       "Heavy iron-banded hardwood club. Breaks guards and staggers Watchmen.",
       damage=21, reach=1.65, stagger=0.75, stamina_cost=18, base_price=9),
    _w("watch_truncheon", "Watch Brass Truncheon", "watch_truncheon",
       "Official Harbor Watch baton. Extended parry window and crisp counter strikes.",
       damage=18, reach=1.60, stagger=0.55, stamina_cost=14, parry_bonus_s=0.08, base_price=12),
    # --- consumables --------------------------------------------------------------------------
    _c("barley_loaf", "Barley Loaf", "barley_loaf",
       "Dense ration-day bread. Restores 35 HP and 20 Stamina.", heal_hp=35, heal_stamina=20, base_price=4),
    _c("smoked_herring", "Smoked Herring", "smoked_herring",
       "Oak-smoked dawn catch. Restores 25 HP.", heal_hp=25, heal_stamina=10, base_price=3),
    _c("pickled_eels", "Pickled Eels", "pickled_eels",
       "Brined quay eels. Restores 20 HP and boosts stamina regen for 20s.",
       heal_hp=20, heal_stamina=35, buff_id="swift_tide", buff_duration_s=20.0, base_price=5),
    _c("tavern_ale", "Tarred Lantern Ale", "tavern_ale",
       "Dark harbor stout. +50 Stamina and +25% attack damage for 25s.",
       heal_hp=10, heal_stamina=50, buff_id="docker_grit", buff_duration_s=25.0, base_price=3),
    _c("lantern_oil", "Lantern Oil Flask", "lantern_oil",
       "Amber whale-oil flask. Smash at feet to stagger nearby hostiles (2.8m) and break pursuit.",
       heal_hp=0, heal_stamina=0, tactical="flash", base_price=6),
    _c("salted_hardtack", "Salted Hardtack", "salted_hardtack",
       "Hard sea-biscuit stamped with the Guild mark. Restores 18 HP.", heal_hp=18, heal_stamina=15, base_price=3),
    # --- story / key / utility ----------------------------------------------------------------
    _q("tattered_dock_pass", "Tattered Dock Pass", "guild_wharf_pass", "Frayed courier pass—expired at dusk curfew."),
    _q("guild_wharf_pass", "Guild Wharf Pass", "guild_wharf_pass",
       "Wax-sealed curfew transit writ. Watch patrols respect it.", base_price=10),
    _q("shed_key", "Bonded Shed Key", "shed_key", "Heavy iron key to the Bonded Grain Shed gate."),
    _q("cooked_ledger", "Cooked Grain Ledger", "cooked_ledger",
       "Liesel Brand's inked proof that Osric Fenn is hoarding sealed barley."),
    _q("smuggler_manifest", "Eastern Pier Manifest", "cooked_ledger",
       "Salt-stained smuggler tally naming Magda, Bram, Corwen—and Ysolde's brother Teodric Marr."),
    _q("bonded_grain_sack", "Bonded Grain Sack", "bonded_grain_sack",
       "Heavy burlap sack of Guild-hoarded barley. Could feed Nessa's family or rally the dockers.", base_price=12),
    _q("guild_grain_chit", "Guild Grain Chit", "guild_wharf_pass",
       "Stamped Guild ration chit redeemable for barley or silver."),
    _q("tarred_rope", "Tarred Rope", "tarred_rope", "Thirty feet of hemp hawser, freshly pitched.", base_price=5),
)

ITEM_CATALOG: dict[str, ItemDef] = {it.item_id: it for it in _ALL_ITEMS}
ITEM_ID_BY_NAME: dict[str, str] = {it.name.lower(): it.item_id for it in _ALL_ITEMS}
# Legacy display names used by older clients / the pre-catalog engine.
ITEM_ID_BY_NAME.update({"lantern oil": "lantern_oil", "smuggler manifest": "smuggler_manifest"})

KEY_ITEM_IDS: frozenset[str] = frozenset({"cooked_ledger", "smuggler_manifest", "bonded_grain_sack", "shed_key"})
STARTING_WEAPON = "dock_knife"
QUICKBAR_SLOTS = 4


def item_def(item_id: str) -> Optional[ItemDef]:
    return ITEM_CATALOG.get(item_id)


def resolve_item_id(id_or_name: str) -> Optional[str]:
    """Accept a catalog id or a (case-insensitive) display name."""
    if not id_or_name:
        return None
    if id_or_name in ITEM_CATALOG:
        return id_or_name
    return ITEM_ID_BY_NAME.get(id_or_name.strip().lower())


# ==============================================================================================
# Player inventory
# ==============================================================================================
class PlayerInventory:
    """Kael's structured bag: ordered item counts, equipped weapon and an auto-maintained quickbar.

    ``to_legacy_names()`` keeps the pre-catalog ``player.inventory: list[str]`` wire field alive (one display
    name per unit, plus free-form tokens such as ``"Favor: Wenna Thorne"``).
    """

    def __init__(self) -> None:
        self.counts: dict[str, int] = {}
        self.equipped: Optional[str] = None
        self.extra_tokens: list[str] = []
        self.reset()

    def reset(self) -> None:
        self.counts = {}
        self.extra_tokens = []
        self.equipped = None
        self.add(STARTING_WEAPON, 1)
        self.equip_weapon(STARTING_WEAPON)
        self.add("tattered_dock_pass", 1)
        self.add("barley_loaf", 1)
        self.add("smoked_herring", 1)

    # ---------------------------------------------------------------- core bag ops
    def add(self, item_id: str, qty: int = 1) -> bool:
        iid = resolve_item_id(item_id)
        if iid is None or qty <= 0:
            return False
        self.counts[iid] = self.counts.get(iid, 0) + int(qty)
        if self.equipped is None and ITEM_CATALOG[iid].is_weapon:
            self.equipped = iid
        return True

    def remove(self, item_id: str, qty: int = 1) -> bool:
        iid = resolve_item_id(item_id)
        if iid is None or qty <= 0 or self.counts.get(iid, 0) < qty:
            return False
        left = self.counts[iid] - int(qty)
        if left <= 0:
            del self.counts[iid]
            if self.equipped == iid:
                self.equipped = next((k for k in self.counts if ITEM_CATALOG[k].is_weapon), None)
        else:
            self.counts[iid] = left
        return True

    def has(self, item_id: str, qty: int = 1) -> bool:
        iid = resolve_item_id(item_id)
        return iid is not None and self.counts.get(iid, 0) >= qty

    def count(self, item_id: str) -> int:
        iid = resolve_item_id(item_id)
        return self.counts.get(iid, 0) if iid else 0

    def add_token(self, token: str) -> None:
        if token and token not in self.extra_tokens:
            self.extra_tokens.append(token)

    def equip_weapon(self, item_id: str) -> bool:
        iid = resolve_item_id(item_id)
        if iid is None or not ITEM_CATALOG[iid].is_weapon or not self.has(iid):
            return False
        self.equipped = iid
        return True

    @property
    def weapon(self) -> ItemDef:
        return ITEM_CATALOG[self.equipped] if self.equipped in ITEM_CATALOG else ITEM_CATALOG[STARTING_WEAPON]

    def item_ids(self) -> list[str]:
        return list(self.counts)

    # ---------------------------------------------------------------- quickbar / wire
    def quickbar(self) -> list[str]:
        """Up to 4 hotkey ids: healing food first, then tactical oil, then spare weapons, topped up with food."""
        order = list(ITEM_CATALOG)
        owned = sorted(self.counts, key=order.index)
        food = [i for i in owned if ITEM_CATALOG[i].is_consumable and not ITEM_CATALOG[i].tactical]
        tactical = [i for i in owned if ITEM_CATALOG[i].is_consumable and ITEM_CATALOG[i].tactical]
        spare = [i for i in owned if ITEM_CATALOG[i].is_weapon and i != self.equipped]
        bar = food[:QUICKBAR_SLOTS - 1] + tactical + spare
        for i in food[QUICKBAR_SLOTS - 1:]:
            if len(bar) >= QUICKBAR_SLOTS:
                break
            bar.append(i)
        return bar[:QUICKBAR_SLOTS]

    def to_wire_items(self) -> list[dict[str, Any]]:
        return [ITEM_CATALOG[i].to_wire(q, equipped=(i == self.equipped)) for i, q in self.counts.items()]

    def to_legacy_names(self) -> list[str]:
        names: list[str] = []
        for iid, q in self.counts.items():
            names.extend([ITEM_CATALOG[iid].name] * q)
        return names + list(self.extra_tokens)

    def load_legacy_names(self, names: Iterable[str]) -> None:
        """Best-effort setter for code that still assigns ``engine.player_inventory = [...]``."""
        self.counts = {}
        self.extra_tokens = []
        keep_equipped = self.equipped
        for n in names:
            iid = resolve_item_id(str(n))
            if iid is not None:
                self.counts[iid] = self.counts.get(iid, 0) + 1
            else:
                self.add_token(str(n))
        self.equipped = keep_equipped if keep_equipped in self.counts else next(
            (k for k in self.counts if ITEM_CATALOG[k].is_weapon), None)


# ==============================================================================================
# Ground loot
# ==============================================================================================
COIN_AUTO_PICKUP_M = 0.95
PICKUP_INTERACT_M = 1.6


@dataclass
class GroundPickup:
    pickup_id: str
    x: float
    y: float
    item_id: Optional[str] = None
    qty: int = 1
    silver: int = 0
    source: str = ""
    tick: int = 0

    @property
    def is_coin_only(self) -> bool:
        return self.item_id is None and self.silver > 0

    @property
    def label(self) -> str:
        parts: list[str] = []
        if self.item_id and self.item_id in ITEM_CATALOG:
            parts.append(ITEM_CATALOG[self.item_id].name + (f" x{self.qty}" if self.qty > 1 else ""))
        if self.silver > 0:
            parts.append(f"{self.silver}s silver")
        return " + ".join(parts) or "Empty pouch"

    def dist_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)

    def to_wire(self) -> dict[str, Any]:
        icon = ITEM_CATALOG[self.item_id].icon if self.item_id in ITEM_CATALOG else "coin_pouch"
        return {
            "id": self.pickup_id, "x": round(self.x, 2), "y": round(self.y, 2), "item_id": self.item_id,
            "name": self.label, "qty": self.qty, "silver": self.silver, "icon": icon, "label": self.label,
            "source": self.source,
        }


# ==============================================================================================
# World interactables (no colliders: they never change the nav raster)
# ==============================================================================================
INTERACT_WORLD_M = 1.8
GATE_KEY_INTERACT_M = 2.2


@dataclass
class WorldInteractable:
    interactable_id: str
    label: str
    kind: str
    x: float
    y: float
    prompt: str
    requires_open_door: str = ""
    used: bool = False
    reusable: bool = False

    def dist_to(self, x: float, y: float) -> float:
        return math.hypot(self.x - x, self.y - y)

    def to_wire(self) -> dict[str, Any]:
        return {
            "id": self.interactable_id, "label": self.label, "kind": self.kind, "x": self.x, "y": self.y,
            "radius": 0.9, "prompt": self.prompt, "used": self.used, "available": (not self.used or self.reusable),
            "requires_open_door": self.requires_open_door or None,
        }


INTERACTABLE_SPECS: tuple[dict[str, Any], ...] = (
    {"interactable_id": "grain_hoard_chest", "label": "Guild Grain Hoard", "kind": "chest", "x": 16.4, "y": 16.0,
     "prompt": "Pry open the sealed barley crates", "requires_open_door": "shed_gate"},
    {"interactable_id": "smuggler_cache", "label": "Tarred Smuggler Cache", "kind": "cache", "x": 17.2, "y": 1.6,
     "prompt": "Search the tarred crate under the pier lantern"},
    {"interactable_id": "ration_board", "label": "Ration Notice Board", "kind": "board", "x": 10.6, "y": 10.3,
     "prompt": "Read the curfew & ration notices", "reusable": True},
)


def build_interactables() -> list[WorldInteractable]:
    return [WorldInteractable(**spec) for spec in INTERACTABLE_SPECS]

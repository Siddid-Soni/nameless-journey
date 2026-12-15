"""Gameplay & story tests for SALTMERE: CURFEW BELL (combat, items, loot, interactables, Curfew Conspiracy).

Direct-engine tests (no bridge): every combat check runs on the authoritative 30 Hz ``_step_once`` loop with a
still System-1 so NPC positions are deterministic.  Story integration tests run the real async System-2 worker
with the canon ``SaltmereMockBrain`` (``--backend fast-mock``), so NPC discretion flows end to end through
``L3_private_tail`` -> S2 decision -> ``_commit_s2_result`` -> ``StoryDirector.evaluate_npc_decision``.

    .venv/bin/python -m pytest -q tests/test_gameplay_and_story.py
"""
from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Callable

import pytest

from game.backend import combat as C
from game.backend.engine import CLIENT_SYNC_DODGE_MAX_STEP_M, CLIENT_SYNC_MAX_STEP_M, SaltmereGameEngine
from game.backend.items import ITEM_CATALOG, PlayerInventory
from game.backend.s2_worker import parse_story_l3
from game.backend.story import (
    BRANCH_IDS,
    ENDING_TITLES,
    NPC_STORY_PROFILES,
    PORTRAIT_KEY_BY_CARD,
    DecisionContext,
    StoryDirector,
    portrait_key,
)
from game.backend.world_builder import CAST_ORDER, MERCHANT_WARES
from npc_bench.canon_pack import get_world
from npc_bench.interfaces import BaseSystem1Policy
from npc_bench.types import MotorAction

ARENA_NPC = (12.0, 8.0)          # open plaza east of the ration line
ARENA_KAEL = (11.0, 8.0)


# ======================================================================================================
# Helpers
# ======================================================================================================
class _StillS1(BaseSystem1Policy):
    """Deterministic System 1: every NPC stands still (combat geometry stays exactly as placed)."""

    def step(self, obs):  # type: ignore[override]
        return MotorAction(0.0, 0.0, obs.self_facing)


def make_engine(*, still: bool = True, seed: int = 42) -> SaltmereGameEngine:
    e = SaltmereGameEngine(backend="fast-mock", seed=seed)
    if still:
        e.s1.inner = _StillS1()
    return e


def capture(e: SaltmereGameEngine) -> list[dict[str, Any]]:
    events: list[dict[str, Any]] = []
    orig = e._broadcast

    def spy(msg: dict[str, Any]) -> None:
        events.append(msg)
        orig(msg)

    e._broadcast = spy  # type: ignore[method-assign]
    return events


def send(e: SaltmereGameEngine, msg: dict[str, Any]) -> None:
    asyncio.run(e.handle_client_message(msg))


def park_cast(e: SaltmereGameEngine, keep: tuple[str, ...] = ()) -> None:
    """Move everyone not under test to the far west quay (well outside the arena)."""
    w = e.built.world
    k = 0
    for nid in CAST_ORDER:
        if nid in keep:
            continue
        w.bodies[nid].x, w.bodies[nid].y = 1.0 + (k % 6) * 0.9, 3.0 + (k // 6) * 0.9
        w.bodies[nid].vx = w.bodies[nid].vy = 0.0
        k += 1


def place(e: SaltmereGameEngine, eid: str, x: float, y: float) -> None:
    b = e.built.world.bodies[eid]
    b.x, b.y = x, y
    b.vx = b.vy = 0.0
    st = e.combat.npcs.get(eid)
    if st is not None and st.anchor is not None:
        st.anchor = (x, y)


def arena(e: SaltmereGameEngine, nid: str) -> None:
    park_cast(e, keep=(nid,))
    place(e, nid, *ARENA_NPC)
    place(e, "player", *ARENA_KAEL)
    e.built.world.bodies["player"].facing = 0.0


def steps(e: SaltmereGameEngine, n: int) -> None:
    for _ in range(n):
        e._step_once()


def swing(e: SaltmereGameEngine, nid: str, kind: str = "light") -> None:
    w = e.built.world
    pb, b = w.bodies["player"], w.bodies[nid]
    send(e, {"type": "attack", "kind": kind, "yaw": math.atan2(b.y - pb.y, b.x - pb.x)})
    steps(e, C.LIGHT_WINDUP_TICKS if kind == "light" else C.HEAVY_WINDUP_TICKS)


def kinds(events: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [m for m in events if m.get("type") == "combat_event" and m.get("kind") == kind]


def step_until(e: SaltmereGameEngine, pred: Callable[[], bool], max_ticks: int = 120) -> bool:
    for _ in range(max_ticks):
        if pred():
            return True
        e._step_once()
    return pred()


def pump(e: SaltmereGameEngine, pred: Callable[[], bool], timeout: float = 6.0) -> bool:
    """Run the sim with the real async S2 worker until ``pred`` holds."""
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        e._step_once()
        if pred():
            return True
        time.sleep(0.003)
    return pred()


def windup_until_strike(e: SaltmereGameEngine, nid: str, ticks_left: int) -> None:
    """Step until ``nid`` is mid-telegraph with exactly ``ticks_left`` windup ticks before its strike."""
    st = e.combat.npcs[nid]
    assert step_until(e, lambda: st.state == "windup" and st.state_left == ticks_left, 60), (st.state, st.state_left)


# ======================================================================================================
# Items & inventory
# ======================================================================================================
def test_item_catalog_exact_stats_icons_and_starting_bag() -> None:
    knife, pin, trunch = ITEM_CATALOG["dock_knife"], ITEM_CATALOG["belaying_pin"], ITEM_CATALOG["watch_truncheon"]
    assert (knife.name, knife.icon, knife.damage, knife.reach, knife.stagger, knife.stamina_cost) == (
        "Harbor Dock-Knife", "dock_knife", 14, 1.55, 0.35, 12)
    assert (pin.damage, pin.reach, pin.stagger, pin.stamina_cost) == (21, 1.65, 0.75, 18)
    assert (trunch.damage, trunch.reach, trunch.parry_bonus_s) == (18, 1.60, 0.08)
    assert ITEM_CATALOG["tavern_ale"].buff_id == "docker_grit" and ITEM_CATALOG["tavern_ale"].heal_stamina == 50
    assert ITEM_CATALOG["pickled_eels"].buff_id == "swift_tide" and ITEM_CATALOG["pickled_eels"].buff_duration_s == 20.0
    assert ITEM_CATALOG["lantern_oil"].tactical == "flash"
    assert ITEM_CATALOG["smuggler_manifest"].icon == "cooked_ledger"
    assert ITEM_CATALOG["tattered_dock_pass"].icon == "guild_wharf_pass"
    for qid in ("tattered_dock_pass", "guild_wharf_pass", "shed_key", "cooked_ledger", "smuggler_manifest",
                "bonded_grain_sack", "guild_grain_chit", "tarred_rope"):
        assert ITEM_CATALOG[qid].kind == "quest"

    inv = PlayerInventory()
    assert inv.equipped == "dock_knife"
    assert {i: inv.count(i) for i in ("dock_knife", "tattered_dock_pass", "barley_loaf", "smoked_herring")} == {
        "dock_knife": 1, "tattered_dock_pass": 1, "barley_loaf": 1, "smoked_herring": 1}
    assert "Tattered Dock Pass" in inv.to_legacy_names()                      # legacy list[str] view
    inv.add("lantern_oil"); inv.add("belaying_pin"); inv.add("tavern_ale"); inv.add("pickled_eels")
    bar = inv.quickbar()
    assert len(bar) == 4 and "lantern_oil" in bar and bar[0] == "barley_loaf"
    assert all(ITEM_CATALOG[i].kind in ("consumable", "weapon") for i in bar)
    assert inv.equip_weapon("belaying_pin") and inv.weapon.item_id == "belaying_pin"
    assert not inv.equip_weapon("barley_loaf")
    assert inv.remove("belaying_pin") and inv.equipped == "dock_knife"       # fallback weapon re-equipped
    wire = {d["id"]: d for d in inv.to_wire_items()}
    assert wire["dock_knife"]["equipped"] is True and wire["dock_knife"]["icon"] == "dock_knife"

    ids = lambda nid: {w["id"]: w for w in MERCHANT_WARES[nid]}                 # noqa: E731
    assert ids("sw_m_bram")["belaying_pin"]["base_price"] == 9
    assert ids("sw_m_hesk")["tavern_ale"]["base_price"] == 3
    assert ids("sw_c_sorcha")["tavern_ale"]["base_price"] == 3 and ids("sw_c_sorcha")["smoked_herring"]["base_price"] == 3
    for wares in MERCHANT_WARES.values():                                    # ware names == inventory names
        for w in wares:
            if w["id"] in ITEM_CATALOG:
                assert w["name"] == ITEM_CATALOG[w["id"]].name


def test_buy_equip_belaying_pin_and_counter_trade_with_sorcha() -> None:
    e = make_engine()
    ev = capture(e)
    send(e, {"type": "buy_item", "npc_id": "sw_m_bram", "item_id": "belaying_pin"})
    assert e.player_silver == 24 - 9 and e.inventory.has("belaying_pin")
    assert "Iron Belaying Pin" in e.build_state_frame()["player"]["inventory"]
    send(e, {"type": "use_item", "item_id": "belaying_pin"})                  # using a weapon equips it
    assert e.build_state_frame()["player"]["equipped_weapon"] == "belaying_pin"
    send(e, {"type": "equip", "item_id": "dock_knife"})
    assert e.inventory.equipped == "dock_knife"

    w = e.built.world
    sx, sy = w.bodies["sw_c_sorcha"].pos
    place(e, "player", sx + 0.6, sy)
    send(e, {"type": "chat", "target_npc_id": "sw_c_sorcha", "text": "Pour me an ale, Sorcha?"})
    trade = [m for m in ev if m.get("type") == "trade_open" and m.get("npc_id") == "sw_c_sorcha"]
    assert trade and {x["id"] for x in trade[-1]["wares"]} == {"tavern_ale", "smoked_herring"}
    send(e, {"type": "buy_item", "npc_id": "sw_c_sorcha", "item_id": "tavern_ale"})
    assert e.inventory.has("tavern_ale") and e.player_silver == 24 - 9 - 3


# ======================================================================================================
# Player combat
# ======================================================================================================
def test_light_three_hit_combo_damage_multipliers_and_finisher_interrupts_telegraph() -> None:
    e = make_engine()
    arena(e, "sw_g_pell")
    ev = capture(e)
    st = e.combat.npcs["sw_g_pell"]
    assert st.max_hp == C.GUARD_MAX_HP == 110.0 and e.built.world.bodies["sw_g_pell"].hp == 110.0
    hp = [st.hp]
    for _ in range(3):
        swing(e, "sw_g_pell")
        hp.append(st.hp)
        steps(e, 1)
    dmg = [round(a - b, 2) for a, b in zip(hp, hp[1:])]
    assert dmg == [14.0, round(14 * 1.15, 2), round(14 * 1.45, 2)], dmg
    slashes = kinds(ev, "slash")
    assert [s["combo_step"] for s in slashes] == [1, 2, 3]
    assert e.built.world.bodies["player"].armed                                 # attacking auto-draws
    # A guard fights back in self-defense: the telegraph started, and the combo finisher interrupted it.
    assert "sw_g_pell" in e.combat.hostile_npcs
    assert kinds(ev, "npc_windup")
    assert st.state == "staggered"
    assert e.built.world.bodies["sw_g_pell"].hp == pytest.approx(st.hp)       # npc_bench body hp in sync
    # The combo resets after the 0.85 s window.
    steps(e, C.COMBO_WINDOW_TICKS + 2)
    swing(e, "sw_g_pell")
    assert e.combat.combo_step == 1


def test_heavy_attack_cost_stagger_knockback_and_staggered_damage_bonus() -> None:
    e = make_engine()
    arena(e, "sw_c_brannoc")
    ev = capture(e)
    st = e.combat.npcs["sw_c_brannoc"]
    assert st.max_hp == C.DOCKER_MAX_HP == 90.0
    b = e.built.world.bodies["sw_c_brannoc"]
    x0 = b.x
    swing(e, "sw_c_brannoc", "heavy")
    assert st.hp == pytest.approx(90.0 - 14 * 1.75)
    assert e.combat.stamina < 100 - C.HEAVY_STAMINA + 1
    assert st.state == "staggered" and st.stagger_ticks >= C.HEAVY_STAGGER_TICKS - 2
    assert b.x - x0 >= 0.8, "heavy blow knocks the target back ~0.9 m"
    assert kinds(ev, "heavy_cleave") and kinds(ev, "heavy_cleave")[0]["hits"][0]["staggered"]
    # Staggered targets take 1.5x damage.
    place(e, "player", b.x - 1.0, b.y)
    hp0 = st.hp
    swing(e, "sw_c_brannoc")
    assert hp0 - st.hp == pytest.approx(14 * 1.5)
    # Stays rooted while staggered.
    pos = b.pos
    steps(e, 5)
    assert math.dist(pos, b.pos) < 1e-6


def test_dodge_roll_iframes_evade_telegraphed_strike_and_relaxes_client_sync() -> None:
    e = make_engine()
    arena(e, "sw_g_ysolde")
    ev = capture(e)
    pb = e.built.world.bodies["player"]
    e.combat.make_hostile("sw_g_ysolde", "test")
    windup_until_strike(e, "sw_g_ysolde", 1)
    hp0, st0 = e.combat.hp, e.combat.stamina
    start = pb.pos
    assert e.client_sync_max_step() == CLIENT_SYNC_MAX_STEP_M == 0.85
    send(e, {"type": "dodge", "dx": 0.0, "dy": 1.0})
    assert e.combat.is_player_dodging() and e.combat.is_player_invulnerable()
    assert e.client_sync_max_step() == CLIENT_SYNC_DODGE_MAX_STEP_M == 1.35
    assert e.build_state_frame()["player"]["dodging"] is True
    steps(e, 1)
    assert kinds(ev, "evade") and kinds(ev, "evade")[-1]["label"] == "DODGE!"
    assert e.combat.hp == hp0, "i-frames negate the hit"
    assert e.combat.stamina == pytest.approx(st0 - C.DODGE_STAMINA)
    steps(e, C.DODGE_TICKS)
    rolled = math.dist(start, pb.pos)
    assert 2.2 <= rolled <= 2.6, f"7.4 m/s x 0.34 s roll, got {rolled:.2f} m"
    assert not e.combat.is_player_dodging()
    send(e, {"type": "dodge", "dx": 1.0, "dy": 0.0})                            # 0.45 s cooldown
    assert not e.combat.is_player_dodging()
    steps(e, C.DODGE_COOLDOWN_TICKS + 8)
    assert e.client_sync_max_step() == CLIENT_SYNC_MAX_STEP_M


def test_block_chip_damage_and_timed_perfect_parry_staggers_attacker() -> None:
    e = make_engine()
    arena(e, "sw_g_pell")
    ev = capture(e)
    e.combat.make_hostile("sw_g_pell", "test")
    pell = e.combat.npcs["sw_g_pell"]

    # (1) Early block (outside the 0.20 s parry window): 70 % absorbed, 30 % chip.
    windup_until_strike(e, "sw_g_pell", 10)
    send(e, {"type": "block", "active": True})
    assert e.combat.blocking and e.build_state_frame()["player"]["blocking"] is True
    steps(e, 10)
    blocked = kinds(ev, "blocked")
    assert blocked and blocked[-1]["label"] == "BLOCKED"
    assert e.combat.hp == pytest.approx(100.0 - pell.damage * 0.30)
    send(e, {"type": "block", "active": False})

    # (2) Raise the guard 2 ticks before impact: PERFECT PARRY.
    pell.attack_cooldown_ticks = 0
    hp0 = e.combat.hp
    windup_until_strike(e, "sw_g_pell", 2)
    stam0 = e.combat.stamina
    send(e, {"type": "block", "active": True})
    steps(e, 2)
    parry = kinds(ev, "parry")
    assert parry and parry[-1]["label"] == "PARRY!"
    assert e.combat.hp == hp0
    assert e.combat.stamina >= stam0 - C.BLOCK_RAISE_STAMINA + C.PARRY_STAMINA_REFUND - 1e-6
    assert pell.state == "staggered" and pell.stagger_ticks >= C.PARRY_STAGGER_TICKS - 3
    assert any(m.get("type") == "camera_shake" for m in ev)
    send(e, {"type": "block", "active": False})
    hp_before = pell.hp
    swing(e, "sw_g_pell")
    assert hp_before - pell.hp == pytest.approx(14 * 1.15 * 1.5) or hp_before - pell.hp == pytest.approx(14 * 1.5)

    # The watch truncheon widens the parry window (0.20 s + 0.08 s).
    assert e.combat.parry_window_ticks == 6
    e.inventory.add("watch_truncheon")
    e.inventory.equip_weapon("watch_truncheon")
    assert e.combat.parry_window_ticks == 8


def test_npc_telegraph_hit_downs_player_then_respawn_preserves_world_and_story() -> None:
    e = make_engine()
    arena(e, "sw_g_ysolde")
    ev = capture(e)
    w = e.built.world
    pb = w.bodies["player"]
    # Story / world progress that must survive a knockdown.
    e.inventory.add("smuggler_manifest")
    e._apply_story_effects(e.story.on_world_flag("found_smuggler_manifest", w.tick))
    e._open_shed_gate("sw_g_corwen", journal=False)

    e.combat.make_hostile("sw_g_ysolde", "test")
    steps(e, 1)
    wind = kinds(ev, "npc_windup")
    assert wind and wind[0]["npc_id"] == "sw_g_ysolde"
    tele = []
    for _ in range(6):
        steps(e, 1)
        tele.append(next(n for n in e.build_state_frame()["npcs"] if n["id"] == "sw_g_ysolde")["attack_telegraph"])
    assert tele == sorted(tele) and 0.0 < tele[-1] < 1.0                      # telegraph ramps 0 -> 1
    x0 = pb.x
    assert step_until(e, lambda: bool(kinds(ev, "hit")), 30)
    hit = kinds(ev, "hit")[-1]
    ysolde_dmg = e.combat.npcs["sw_g_ysolde"].damage
    assert 14 <= ysolde_dmg <= 20 and hit["damage"] == ysolde_dmg
    assert e.combat.hp == pytest.approx(100.0 - ysolde_dmg)
    assert pb.x < x0, "knockback pushes Kael away from the attacker"
    assert pb.hp == pytest.approx(e.combat.hp)

    e.combat.hp = 5.0
    assert step_until(e, lambda: e.combat.downed, 150)
    assert kinds(ev, "player_downed")
    assert not e.combat.hostile_npcs, "downing Kael clears all combat aggro"
    frame = e.build_state_frame()["player"]
    assert frame["downed"] and frame["combat_state"] == "downed" and frame["hp"] == 0.0
    pos = pb.pos
    send(e, {"type": "move", "dx": 1.0, "dy": 0.0, "sprint": True, "seq": 1})
    steps(e, 10)
    assert math.dist(pos, pb.pos) < 1e-6, "a downed Kael cannot move"
    assert not e.combat.light_attack(w.tick)

    silver0 = e.player_silver
    send(e, {"type": "respawn"})
    assert not e.combat.downed and e.combat.hp == C.RESPAWN_HP and e.combat.stamina == 100.0
    assert math.dist(pb.pos, C.RESPAWN_POS) < 0.05
    assert e.player_silver == max(0, silver0 - 5)
    assert kinds(ev, "respawn")
    # World & story preserved
    assert "found_smuggler_manifest" in e.story.flags and e.story.branch == "smugglers_cove"
    assert e.inventory.has("smuggler_manifest")
    assert w.obstacles["shed_gate"].metadata.get("locked") is False


# ======================================================================================================
# Consumables, buffs, lantern oil
# ======================================================================================================
def test_consumables_heal_buffs_and_lantern_oil_flash() -> None:
    e = make_engine()
    arena(e, "sw_c_brannoc")
    ev = capture(e)
    e.combat.hp, e.combat.stamina = 40.0, 10.0
    send(e, {"type": "use_item", "item_id": "barley_loaf"})
    assert e.combat.hp == 75.0 and e.combat.stamina == 30.0 and not e.inventory.has("barley_loaf")
    assert kinds(ev, "consume")[-1]["hp"] == 35.0
    send(e, {"type": "use_item", "item_id": "smoked_herring"})
    assert e.combat.hp == 100.0

    # Tarred Lantern Ale: +50 stamina and +25 % damage
    e.inventory.add("tavern_ale")
    e.combat.stamina = 20.0
    send(e, {"type": "use_item", "item_id": "tavern_ale"})
    assert e.combat.stamina == 70.0 and e.combat.has_buff("docker_grit")
    assert {b["id"] for b in e.build_state_frame()["player"]["buffs"]} == {"docker_grit"}
    st = e.combat.npcs["sw_c_brannoc"]
    swing(e, "sw_c_brannoc")
    assert 90.0 - st.hp == pytest.approx(14 * 1.25)

    # Pickled eels: swift_tide regen 1.6x
    e2 = make_engine()
    park_cast(e2)
    e2.inventory.add("pickled_eels")
    send(e2, {"type": "use_item", "item_id": "pickled_eels"})
    assert e2.combat.has_buff("swift_tide")
    e2.combat.stamina = 0.0
    e2.combat.ticks_since_spend = C.STAMINA_REGEN_DELAY_TICKS
    steps(e2, 30)
    assert e2.combat.stamina == pytest.approx(28.0 * 1.6, abs=0.6)
    e3 = make_engine()
    park_cast(e3)
    e3.combat.stamina = 0.0
    e3.combat.ticks_since_spend = C.STAMINA_REGEN_DELAY_TICKS
    steps(e3, 30)
    assert e3.combat.stamina == pytest.approx(28.0, abs=0.6)

    # Lantern oil: staggers hostiles within 2.8 m mid-telegraph and breaks pursuit
    e.inventory.add("lantern_oil")
    st.attack_cooldown_ticks = 0
    e.combat.make_hostile("sw_c_brannoc", "test")
    place(e, "sw_c_brannoc", *ARENA_NPC)
    place(e, "player", *ARENA_KAEL)
    windup_until_strike(e, "sw_c_brannoc", 5)
    hp0 = e.combat.hp
    send(e, {"type": "use_item", "item_id": "lantern_oil"})
    assert st.state == "staggered" and st.pursuit_block_ticks > 0
    assert kinds(ev, "flash")[-1]["staggered"] == ["sw_c_brannoc"]
    steps(e, 8)
    assert e.combat.hp == hp0, "a flashed attacker never lands its strike"
    assert not e.inventory.has("lantern_oil")


def test_sprint_drains_stamina_then_regenerates_after_delay() -> None:
    e = make_engine()
    park_cast(e)
    place(e, "player", 10.0, 9.0)
    for _ in range(30):
        e.player_move_cmd = (1.0, 0.0, True)
        e.player_last_move_ts = time.monotonic()
        e._step_once()
    assert e.combat.stamina == pytest.approx(100.0 - 13.0, abs=0.6)
    e.player_move_cmd = (0.0, 0.0, False)
    steps(e, C.STAMINA_REGEN_DELAY_TICKS + 15)
    assert e.combat.stamina > 100.0 - 13.0 + 10.0


# ======================================================================================================
# NPC hostility, surrender, knockouts & loot
# ======================================================================================================
def test_coward_flees_or_surrenders_and_drops_silver_auto_pickup() -> None:
    e = make_engine()
    arena(e, "sw_m_osric")                              # keyholder, bravery 0.35 (coward)
    ev = capture(e)
    st = e.combat.npcs["sw_m_osric"]
    assert st.max_hp == C.CIVILIAN_MAX_HP == 70.0 and st.coward
    swing(e, "sw_m_osric")
    assert "sw_m_osric" not in e.combat.hostile_npcs and st.flee_ticks > 0       # cowards run, never duel
    rel = e.built.harness.agents["sw_m_osric"].memory.relationship("player")
    assert rel.grudge > 0.0 or rel.fear > 0.0
    assert any(m.get("type") == "interrupt" and m.get("npc_id") == "sw_m_osric" for m in ev)
    st.hp = 0.36 * st.max_hp
    place(e, "sw_m_osric", *ARENA_NPC)
    swing(e, "sw_m_osric")
    assert st.surrendered and st.state == "surrendered"
    assert kinds(ev, "surrender")
    pouch = [pk for pk in e.pickups if pk.source == "sw_m_osric" and pk.is_coin_only]
    assert pouch and 3 <= pouch[0].silver <= 6
    silver0 = e.player_silver
    place(e, "player", pouch[0].x + 0.3, pouch[0].y)
    steps(e, 1)
    assert e.player_silver == silver0 + pouch[0].silver and pouch[0] not in e.pickups    # auto coin pickup

    # Beat a surrendered keyholder senseless: knockout drops the shed key (gate still locked)
    place(e, "player", ARENA_NPC[0] - 1.0, ARENA_NPC[1])
    st.hp = 5.0
    swing(e, "sw_m_osric")
    assert st.downed and kinds(ev, "knockout")
    key = [pk for pk in e.pickups if pk.item_id == "shed_key"]
    assert key, "keyholders drop the Bonded Shed Key"
    frame = next(n for n in e.build_state_frame()["npcs"] if n["id"] == "sw_m_osric")
    assert frame["downed"] and frame["hp"] == 0.0 and frame["combat_state"] == "downed"
    assert e.built.world.bodies["sw_m_osric"].hp == 0.0
    pos = e.built.world.bodies["sw_m_osric"].pos
    steps(e, 10)
    assert math.dist(pos, e.built.world.bodies["sw_m_osric"].pos) < 1e-6      # out cold: no movement


def test_brave_docker_fights_back_and_knockout_drops_belaying_pin_picked_up_with_E() -> None:
    e = make_engine()
    arena(e, "sw_c_brannoc")                            # bravery 0.85: fights, never surrenders
    ev = capture(e)
    st = e.combat.npcs["sw_c_brannoc"]
    swing(e, "sw_c_brannoc")
    assert "sw_c_brannoc" in e.combat.hostile_npcs
    frame = next(n for n in e.build_state_frame()["npcs"] if n["id"] == "sw_c_brannoc")
    assert frame["hostile"] is True and frame["portrait_key"] == "brannoc"
    st.hp = 0.2 * st.max_hp
    steps(e, 50)
    place(e, "player", e.built.world.bodies["sw_c_brannoc"].x - 1.0, e.built.world.bodies["sw_c_brannoc"].y)
    e.combat.hp = 100.0
    swing(e, "sw_c_brannoc")
    assert not st.surrendered, "fanatics (bravery >= 0.75) never yield"
    st.hp = 1.0
    swing(e, "sw_c_brannoc", "heavy")
    assert st.downed and "sw_c_brannoc" not in e.combat.hostile_npcs
    drops = [pk for pk in e.pickups if pk.source == "sw_c_brannoc"]
    assert {pk.item_id for pk in drops} == {"belaying_pin", None}
    assert sum(pk.silver for pk in drops) == 4
    pin = next(pk for pk in drops if pk.item_id == "belaying_pin")
    place(e, "player", pin.x + 1.0, pin.y)
    send(e, {"type": "interact"})                       # E: ground pickup first
    assert e.inventory.has("belaying_pin")
    assert any(m.get("type") == "pickup_taken" for m in ev)


def test_s2_violent_game_action_turns_npc_hostile() -> None:
    e = make_engine()
    a = e.built.harness.agents["sw_c_aldo"]
    from npc_bench.types import GameAction

    e._execute_game_action_effects(a, GameAction("draw_weapon", "player", 0.0), e.built.world.tick,
                                   from_harness=False, aggression=0.5)
    assert "sw_c_aldo" not in e.combat.hostile_npcs                           # a bluff at low aggression
    e._execute_game_action_effects(a, GameAction("draw_weapon", "player", 0.0), e.built.world.tick,
                                   from_harness=False, aggression=0.8)
    assert "sw_c_aldo" in e.combat.hostile_npcs
    b = e.built.harness.agents["sw_c_eamon"]
    e._execute_game_action_effects(b, GameAction("shove_or_brawl", "player", 0.0), e.built.world.tick,
                                   from_harness=True)
    assert "sw_c_eamon" in e.combat.hostile_npcs


# ======================================================================================================
# World interactables & shed key
# ======================================================================================================
def test_world_interactables_and_direct_shed_key_unlock() -> None:
    e = make_engine()
    park_cast(e)
    ev = capture(e)
    w = e.built.world
    layout_ids = {i["id"] for i in e.built.layout_meta["interactables"]}
    assert layout_ids == {"grain_hoard_chest", "smuggler_cache", "ration_board"}
    assert {i["id"] for i in e.build_state_frame()["interactables"]} == layout_ids

    place(e, "player", 10.6, 9.4)                       # ration board
    send(e, {"type": "interact"})
    assert any(m.get("type") == "journal_entry" and m["entry"]["title"] == "Ration Notice Board" for m in ev)
    assert "read_ration_board" in e.story.flags

    place(e, "player", 16.9, 2.4)                       # eastern pier cache
    silver0 = e.player_silver
    send(e, {"type": "interact_world", "interactable_id": "smuggler_cache"})
    assert e.inventory.has("smuggler_manifest") and e.player_silver == silver0 + 6
    assert "found_smuggler_manifest" in e.story.flags and e.story.branch == "smugglers_cove"
    assert any(m.get("type") == "story_branch" and m["branch"] == "smugglers_cove" for m in ev)

    # The hoard is unreachable while the gate is barred.
    place(e, "player", 16.4, 15.0)
    assert not e._cmd_interact_world("grain_hoard_chest")
    assert not e.inventory.has("bonded_grain_sack")

    # Kael with the shed key presses E at the gate: unlocks & swings it open himself.
    gate = w.obstacles["shed_gate"]
    assert gate.metadata["locked"] is True
    e.inventory.add("shed_key")
    place(e, "player", 15.9, 12.2)
    send(e, {"type": "interact"})
    assert gate.metadata["locked"] is False and gate.metadata["open"] is True and not gate.blocks_movement
    door = [m for m in ev if m.get("type") == "door_state" and m.get("actor_id") == "player"]
    assert door and door[-1]["is_open"] is True

    place(e, "player", 16.4, 15.0)
    send(e, {"type": "interact"})
    assert e.inventory.has("bonded_grain_sack") and "inspected_grain_hoard" in e.story.flags
    assert next(i for i in e.interactables if i.interactable_id == "grain_hoard_chest").used


# ======================================================================================================
# Story profiles, L3 injection, KV prefix safety
# ======================================================================================================
def test_story_profiles_canon_secrets_portraits_for_all_16() -> None:
    canon = get_world("saltmere_wharf")
    assert set(NPC_STORY_PROFILES) == set(CAST_ORDER) and len(CAST_ORDER) == 16
    for nid, prof in NPC_STORY_PROFILES.items():
        assert prof.secret == canon.card(nid).personal_stake
        assert prof.allegiance in ("watch", "guild", "dockers", "smugglers", "neutral")
        assert prof.initial_goal and prof.discretion_stance
        assert all(b in BRANCH_IDS for b in prof.goal_by_branch)
    assert {portrait_key(n) for n in PORTRAIT_KEY_BY_CARD} == {"ysolde", "osric", "brannoc", "liesel", "corwen", "magda"}
    assert portrait_key("sw_m_hesk") == "merchant" and portrait_key("sw_c_una") == "townsfolk"
    d = StoryDirector()
    d.branch = "watch_reckoning"
    assert d.goal_for("sw_g_ysolde") == NPC_STORY_PROFILES["sw_g_ysolde"].goal_by_branch["watch_reckoning"]


def test_l3_story_block_is_compact_private_and_zero_telepathy() -> None:
    d = StoryDirector({nid: nid for nid in CAST_ORDER})
    for nid in CAST_ORDER:
        block = d.format_npc_story_l3(nid, t=100, within_earshot=("player", "sw_m_osric"))
        assert block.startswith("[STORY]")
        assert len(block) / 4 < 120 and len(block.split()) < 100, (nid, len(block))
        own = " ".join(NPC_STORY_PROFILES[nid].secret.split()[:6])
        assert own in block
        for other, prof in NPC_STORY_PROFILES.items():
            if other != nid:
                assert " ".join(prof.secret.split()[:8]) not in block, f"{other}'s secret leaked into {nid}"
    d.note_presented("sw_g_ysolde", "cooked_ledger", "give", 100)
    block = d.format_npc_story_l3("sw_g_ysolde", t=110, within_earshot=("sw_g_harl",))
    parsed = parse_story_l3(block)
    assert parsed["presented"] == "cooked_ledger" and parsed["mode"] == "give"
    assert parsed["overheard"] == ["sw_g_harl"]
    # Only the presented NPC sees the presentation.
    assert "[cooked_ledger]" not in d.format_npc_story_l3("sw_m_osric", t=110)
    # Presentations expire.
    assert "[cooked_ledger]" not in d.format_npc_story_l3("sw_g_ysolde", t=110 + 30 * 25)


def test_kv_prefix_l0_l1_l2_immutable_after_story_l3_injection() -> None:
    e = make_engine()
    a = e.built.harness.agents["sw_g_ysolde"]
    e.story.note_presented("sw_g_ysolde", "cooked_ledger", "show", e.built.world.tick)
    e.combat.npcs["sw_g_ysolde"].hp = 80.0
    req = e._build_s2_request(a, force_tier0=True)
    worker = e.s2_worker
    assert worker.enqueue(req, priority=0, forced_direct=True, player_text_hint="(shows you the ledger)")
    worker.record_exchange("sw_g_ysolde", "Evening, Sergeant.", "Courier.")
    out = worker._inject_dialogue_l3(req)
    p0, p1 = req.prompt, out.prompt
    assert (p1.L0_global, p1.L1_shared_scene, p1.L2_archetype) == (p0.L0_global, p0.L1_shared_scene, p0.L2_archetype)
    assert p1.L3_private_tail != p0.L3_private_tail
    assert "[STORY]" in p1.L3_private_tail and "[cooked_ledger]" in p1.L3_private_tail
    assert "Combat: hurt 80/110 hp." in p1.L3_private_tail
    assert "Evening, Sergeant." in p1.L3_private_tail                         # dialogue history still injected
    assert p1.L3_private_tail.rstrip("\n").splitlines()[-1].startswith("{")   # private JSON state stays last
    for blk in (p1.L0_global, p1.L1_shared_scene, p1.L2_archetype):
        assert "[STORY]" not in blk and "cooked_ledger" not in blk


# ======================================================================================================
# NPC-discretion branching: unit level (StoryDirector)
# ======================================================================================================
def _ctx(nid: str, t: int = 100, **kw: Any) -> DecisionContext:
    base: dict[str, Any] = dict(npc_id=nid, tick=t, stance={"trust": 0.7, "aggression": 0.1})
    base.update(kw)
    return DecisionContext(**base)


def _kinds(fx: list[dict[str, Any]]) -> list[str]:
    return [f["kind"] for f in fx]


def test_discretion_liesel_ledger_needs_trust_and_privacy_from_osric() -> None:
    d = StoryDirector()
    ask = "What's wrong with Osric's tallies?"
    assert d.evaluate_npc_decision(_ctx("sw_m_liesel", player_prompt=ask, within_earshot=("player", "sw_m_osric"))) \
        and "liesel_silenced" in d.flags
    assert "ledger_with_liesel" in d.flags                                    # she kept it with Osric listening
    assert d.evaluate_npc_decision(_ctx("sw_m_liesel", player_prompt=ask, stance={"trust": 0.4})) == []
    assert d.evaluate_npc_decision(_ctx("sw_m_liesel", player_prompt="Nice weather.")) == []
    fx = d.evaluate_npc_decision(_ctx("sw_m_liesel", player_prompt=ask, within_earshot=("player",)))
    assert {"kind": "give_player_item", "item_id": "cooked_ledger", "by": "sw_m_liesel"} in fx
    assert d.branch == "watch_reckoning" and d.act == 2


def test_discretion_ysolde_ledger_watch_reckoning_vs_refusal() -> None:
    d = StoryDirector()
    d.note_presented("sw_g_ysolde", "cooked_ledger", "give", 100)
    fx = d.evaluate_npc_decision(_ctx("sw_g_ysolde", t=110, hostile=True))
    assert "ending" not in _kinds(fx)                                         # hostile sergeant refuses
    d.note_presented("sw_g_ysolde", "cooked_ledger", "give", 120)
    fx = d.evaluate_npc_decision(_ctx("sw_g_ysolde", t=130, trust=0.1))
    k = _kinds(fx)
    assert "unlock_gate" in k and "ending" in k
    assert {f["item_id"] for f in fx if f["kind"] == "give_player_item"} == {"watch_truncheon", "guild_wharf_pass"}
    assert d.endings[0]["title"] == ENDING_TITLES["watch_reckoning"] == "Watch Reckoning: The Sealed Tallies"
    assert d.act == 3


def test_discretion_smugglers_manifest_private_vs_public_and_magda_pact() -> None:
    d = StoryDirector({"sw_g_harl": "Harl Dunmore"})
    d.note_presented("sw_g_ysolde", "smuggler_manifest", "show", 100)
    fx = d.evaluate_npc_decision(_ctx("sw_g_ysolde", t=105, within_earshot=("player", "sw_g_harl")))
    assert "ending" not in _kinds(fx) and "manifest_public" in d.flags
    assert "Harl Dunmore" in fx[0]["text"]
    d.note_presented("sw_g_ysolde", "smuggler_manifest", "show", 200)
    fx = d.evaluate_npc_decision(_ctx("sw_g_ysolde", t=205, within_earshot=("player",)))
    assert "ending" in _kinds(fx) and d.has_ending("smugglers_cove") and "teodric_protected" in d.flags

    d2 = StoryDirector()
    d2.note_presented("sw_c_magda", "smuggler_manifest", "give", 10)
    fx = d2.evaluate_npc_decision(_ctx("sw_c_magda", t=12))
    assert "ending" in _kinds(fx) and "smuggler_pact" in d2.flags
    assert ENDING_TITLES["smugglers_cove"] == "Tidewater Shadows: The Quiet Pier"
    # Corwen only sells out away from the sergeant
    d3 = StoryDirector()
    assert d3.evaluate_npc_decision(_ctx("sw_g_corwen", cmd="accept_bribe", within_earshot=("sw_g_ysolde",))) == []
    assert d3.evaluate_npc_decision(_ctx("sw_g_corwen", cmd="accept_bribe", within_earshot=("player",)))
    assert "corwen_bought" in d3.flags


def test_discretion_dockers_nessa_overheard_by_brannoc_and_grudge_refusal() -> None:
    d = StoryDirector()
    d.note_presented("sw_c_nessa", "bonded_grain_sack", "give", 50)
    fx = d.evaluate_npc_decision(_ctx("sw_c_nessa", t=55, within_earshot=("player",)))
    assert "nessa_fed" in d.flags and d.branch == "dockers_reckoning" and not d.has_ending("dockers_reckoning")
    # Brannoc only knows if told (zero telepathy) - and refuses a courier he holds a grudge against.
    assert d.evaluate_npc_decision(_ctx("sw_c_brannoc", t=60, player_prompt="Evening.")) == []
    assert d.evaluate_npc_decision(_ctx("sw_c_brannoc", t=61, grudge=0.6, player_prompt="I fed Nessa's family barley.")) == []
    fx = d.evaluate_npc_decision(_ctx("sw_c_brannoc", t=62, player_prompt="I fed Nessa's family barley."))
    assert "ending" in _kinds(fx) and {"kind": "set_beat", "beat": "strike_march"} in fx

    d2 = StoryDirector()
    d2.note_presented("sw_c_nessa", "bonded_grain_sack", "give", 50)
    fx = d2.evaluate_npc_decision(_ctx("sw_c_nessa", t=55, within_earshot=("player", "sw_c_brannoc")))
    assert d2.has_ending("dockers_reckoning") and "brannoc_heard_grain" in d2.flags
    d3 = StoryDirector()
    fx = d3.evaluate_npc_decision(_ctx("sw_c_brannoc", player_prompt="Eamon is an informer, he sells your gossip to the Watch."))
    assert d3.has_ending("dockers_reckoning") and "eamon_exposed" in d3.flags


def test_discretion_guild_enforcer_snitch_raid_to_osric() -> None:
    d = StoryDirector()
    assert d.evaluate_npc_decision(_ctx("sw_m_osric", player_prompt="Brannoc plans a raid on your shed tonight.",
                                        hostile=True)) == []
    fx = d.evaluate_npc_decision(_ctx("sw_m_osric", player_prompt="Brannoc plans a raid on your shed tonight."))
    assert {"kind": "silver", "amount": 30, "by": "sw_m_osric"} in fx
    assert any(f["kind"] == "hostile" and "sw_c_brannoc" in f["npc_ids"] for f in fx)
    assert d.has_ending("guild_enforcer")
    d2 = StoryDirector()
    fx = d2.evaluate_npc_decision(_ctx("sw_g_harl", player_prompt="Brannoc's crew will break into the shed tonight."))
    assert d2.branch == "guild_enforcer" and not d2.has_ending("guild_enforcer") and "harl_told_raid" in d2.flags


# ======================================================================================================
# NPC-discretion branching: end to end through the async S2 worker + canon mock brain
# ======================================================================================================
@pytest.fixture()
def live_engine():
    e = make_engine(still=True)
    e.s2_worker.start()
    try:
        yield e
    finally:
        e.s2_worker.stop()


def _spoke(ev: list[dict[str, Any]], nid: str, n0: int) -> bool:
    return any(m.get("type") == "speech" and m.get("npc_id") == nid for m in ev[n0:])


def test_e2e_watch_reckoning_liesel_earshot_then_ysolde(live_engine) -> None:
    e = live_engine
    ev = capture(e)
    w = e.built.world
    park_cast(e, keep=("sw_m_liesel", "sw_m_osric", "sw_g_ysolde"))
    place(e, "sw_m_liesel", 10.0, 8.0)
    place(e, "player", 10.0, 7.0)
    place(e, "sw_m_osric", 10.9, 7.1)                    # in Liesel's view, within earshot
    place(e, "sw_g_ysolde", 13.5, 4.0)
    w.bodies["sw_m_liesel"].facing = w.bodies["sw_m_liesel"].cmd_facing = -math.pi / 2
    steps(e, 8)
    assert "sw_m_osric" in e.built.harness.get_within_earshot("sw_m_liesel")

    n0 = len(ev)
    send(e, {"type": "chat", "target_npc_id": "sw_m_liesel", "text": "Liesel, are Osric's tallies cooked? I need proof."})
    assert pump(e, lambda: _spoke(ev, "sw_m_liesel", n0))
    assert "liesel_silenced" in e.story.flags and not e.inventory.has("cooked_ledger")

    # Osric walks off; Kael earns her trust with a gift, then asks again in private.
    place(e, "sw_m_osric", 19.3, 19.2)                  # behind the grain shed, > 10 m away
    steps(e, 10)
    assert "sw_m_osric" not in e.built.harness.get_within_earshot("sw_m_liesel")
    n0 = len(ev)
    send(e, {"type": "give_item", "npc_id": "sw_m_liesel", "item_id": "smoked_herring"})
    assert pump(e, lambda: _spoke(ev, "sw_m_liesel", n0))
    assert not e.inventory.has("cooked_ledger"), "a gift alone is not a question about the ledger"
    n0 = len(ev)
    send(e, {"type": "chat", "target_npc_id": "sw_m_liesel", "text": "Liesel, the ledger. Osric's tallies. Will you trust me?"})
    assert pump(e, lambda: e.inventory.has("cooked_ledger"))
    assert e.story.branch == "watch_reckoning"
    assert any(m.get("type") == "story_branch" and m.get("branch") == "watch_reckoning" for m in ev)

    # Present the ledger to Sergeant Ysolde.
    place(e, "sw_g_ysolde", 12.0, 7.0)
    place(e, "player", 11.2, 7.0)
    steps(e, 3)
    send(e, {"type": "give_item", "npc_id": "sw_g_ysolde", "item_id": "cooked_ledger"})
    assert pump(e, lambda: e.story.has_ending("watch_reckoning"))
    gate = w.obstacles["shed_gate"]
    assert gate.metadata["locked"] is False and gate.metadata["open"] is True
    assert e.inventory.has("watch_truncheon") and e.inventory.has("guild_wharf_pass")
    assert not e.inventory.has("cooked_ledger")
    frame = e.build_state_frame()
    assert frame["story"]["act"] == 3 and frame["story"]["endings"][0]["id"] == "watch_reckoning"
    ys = next(n for n in frame["npcs"] if n["id"] == "sw_g_ysolde")
    assert ys["goal"] == NPC_STORY_PROFILES["sw_g_ysolde"].goal_by_branch["watch_reckoning"]


def test_e2e_dockers_reckoning_grain_sack_to_brannoc(live_engine) -> None:
    e = live_engine
    ev = capture(e)
    park_cast(e, keep=("sw_c_brannoc",))
    place(e, "sw_c_brannoc", 12.0, 8.0)
    place(e, "player", 11.2, 8.0)
    e.inventory.add("bonded_grain_sack")
    steps(e, 3)
    send(e, {"type": "give_item", "npc_id": "sw_c_brannoc", "item_id": "bonded_grain_sack"})
    assert pump(e, lambda: e.story.has_ending("dockers_reckoning"))
    assert e.built.world.world_beat == "strike_march"
    assert e.inventory.has("belaying_pin") and not e.inventory.has("bonded_grain_sack")
    assert any(m.get("type") == "story_branch" and m.get("event") == "ending" for m in ev)


def test_e2e_guild_enforcer_ledger_to_osric_turns_dockers_hostile(live_engine) -> None:
    e = live_engine
    park_cast(e, keep=("sw_m_osric",))
    place(e, "sw_m_osric", 12.0, 8.0)
    place(e, "player", 11.2, 8.0)
    e.inventory.add("cooked_ledger")
    silver0 = e.player_silver
    steps(e, 3)
    send(e, {"type": "give_item", "npc_id": "sw_m_osric", "item_id": "cooked_ledger"})
    assert pump(e, lambda: e.story.has_ending("guild_enforcer"))
    assert e.player_silver >= silver0 + 30 and e.inventory.has("guild_wharf_pass")
    assert e.built.world.world_beat == "dusk_curfew"
    assert {"sw_c_brannoc", "sw_c_aldo"} <= e.combat.hostile_npcs
    assert "liesel_betrayed" in e.story.flags


def test_e2e_smugglers_cove_private_manifest_to_ysolde(live_engine) -> None:
    e = live_engine
    park_cast(e, keep=("sw_g_ysolde",))
    place(e, "sw_g_ysolde", 12.0, 8.0)
    place(e, "player", 11.2, 8.0)
    place(e, "sw_g_harl", 2.0, 18.5)
    place(e, "sw_g_pell", 1.0, 18.5)
    place(e, "sw_g_corwen", 3.0, 18.5)
    e.inventory.add("smuggler_manifest")
    steps(e, 8)
    send(e, {"type": "use_item", "item_id": "smuggler_manifest", "target_npc_id": "sw_g_ysolde"})   # show it
    assert pump(e, lambda: e.story.has_ending("smugglers_cove"))
    assert "teodric_protected" in e.story.flags and not e.inventory.has("smuggler_manifest")


def test_martial_curfew_violence_branch_and_ending() -> None:
    e = make_engine()
    ev = capture(e)
    for nid in ("sw_g_pell", "sw_g_harl"):
        arena(e, nid)
        e.combat.npcs[nid].hp = 1.0
        swing(e, nid, "heavy")
        assert e.combat.npcs[nid].downed
        assert any(pk.item_id == "watch_truncheon" for pk in e.pickups) or e.inventory.has("watch_truncheon")
        e.combat.hp = 100.0
    assert e.story.branch == "martial_curfew" and "martial_curfew" in e.story.flags
    assert e.built.world.world_beat == "dusk_curfew"
    assert {"sw_g_ysolde", "sw_g_corwen"} <= e.combat.hostile_npcs               # Watch crackdown
    assert "sw_m_hesk" in e.shuttered_npcs and "sw_m_wenna" in e.shuttered_npcs
    assert any(m.get("type") == "acoustic_ring" and m.get("kind") == "bell" for m in ev)
    assert e.build_state_frame()["story"]["guards_downed"] == 2
    arena(e, "sw_g_ysolde")
    e.combat.npcs["sw_g_ysolde"].hp = 1.0
    e.combat.npcs["sw_g_ysolde"].state = "idle"
    swing(e, "sw_g_ysolde", "heavy")
    assert e.combat.npcs["sw_g_ysolde"].downed
    assert e.story.has_ending("martial_curfew")
    assert e.story.endings[-1]["title"] == "Blood on the Cobbles: Curfew by Blade"


def test_martial_curfew_survival_ending_clock() -> None:
    d = StoryDirector()
    for g in ("sw_g_pell", "sw_g_harl"):
        d.on_npc_downed(g, 100, is_guard=True)
    assert d.branch == "martial_curfew"
    assert d.tick(100 + 30 * 30, player_downed=False) == []
    d.tick(100 + 30 * 40, player_downed=True)                                   # knocked down: clock restarts
    assert d.tick(100 + 30 * 100, player_downed=False) == []
    assert d.tick(100 + 30 * 40 + 90 * 30, player_downed=False)
    assert d.has_ending("martial_curfew")


# ======================================================================================================
# Wire format & reset
# ======================================================================================================
def test_state_frame_wire_fields_and_reset_world_clears_everything() -> None:
    e = make_engine()
    f = e.build_state_frame()
    pl = f["player"]
    for k in ("hp", "max_hp", "stamina", "max_stamina", "combat_state", "combo_step", "dodging", "blocking",
              "invulnerable", "downed", "equipped_weapon", "items", "quickbar", "buffs", "inventory", "silver"):
        assert k in pl, k
    assert isinstance(pl["inventory"], list) and all(isinstance(x, str) for x in pl["inventory"])
    for n in f["npcs"]:
        for k in ("hp", "max_hp", "combat_state", "hostile", "downed", "surrendered", "attack_telegraph",
                  "portrait_key", "goal", "secret", "allegiance", "discretion_stance"):
            assert k in n, k
    assert {"pickups", "interactables", "story"} <= set(f)
    assert "interactables" in e.built.layout_meta

    arena(e, "sw_c_brannoc")
    swing(e, "sw_c_brannoc")
    e.inventory.add("cooked_ledger")
    e._new_pickup(10.0, 9.0, silver=4)
    e._apply_story_effects(e.story.on_world_flag("found_smuggler_manifest", e.built.world.tick))
    e.combat.hp = 20.0
    send(e, {"type": "reset_world"})
    f2 = e.build_state_frame()
    assert f2["player"]["hp"] == 100.0 and f2["player"]["stamina"] == 100.0
    assert f2["pickups"] == [] and not any(i["used"] for i in f2["interactables"])
    assert f2["story"]["branch"] is None and f2["story"]["act"] == 1
    assert not e.combat.hostile_npcs and all(n["hp"] == n["max_hp"] for n in f2["npcs"])
    assert not e.inventory.has("cooked_ledger") and e.inventory.has("dock_knife")
    assert e.combat.world is e.built.world and e.player_silver == 24

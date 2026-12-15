"""Living harbor tests: flowing clock, role shifts, NPC<->NPC social life, harbor events, law & reactivity.

    PYTHONPATH=. .venv/bin/pytest tests/test_living_world.py -q

Determinism: most scenarios use a still System 1 (bodies stay exactly where the test puts them) and drive
the directors directly; the movement scenarios use the real HumanPrior System 1 through the nav assist.
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from typing import Any, Callable

import pytest

from game.backend.engine import SaltmereGameEngine
from game.backend.law_and_social import LawSystem
from game.backend.living_world import (
    ACTIVITY_STATES,
    BEAT_START_MIN,
    LANTERN_ROUND,
    MOODS,
    SCHEDULES,
    STATIONS,
    HarborClock,
)
from game.backend.world_builder import CAST_ORDER
from game.backend.world_events import PAIR_TALKS
from npc_bench.interfaces import BaseSystem1Policy
from npc_bench.types import MotorAction


class _StillS1(BaseSystem1Policy):
    def step(self, obs):  # type: ignore[override]
        return MotorAction(0.0, 0.0, obs.self_facing)


def make_engine(*, still: bool = True, seed: int = 42, quiet: bool = True) -> SaltmereGameEngine:
    e = SaltmereGameEngine(backend="fast-mock", seed=seed)
    if still:
        e.s1.inner = _StillS1()
    if quiet:                                   # scenario tests start their own scenes
        e.world_events.next_start_tick = 10**9
        e.social.next_convo_tick = 10**9
        e.social.next_bark_tick = 10**9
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


def place(e: SaltmereGameEngine, eid: str, x: float, y: float, facing: float | None = None) -> None:
    b = e.built.world.bodies[eid]
    b.x, b.y = x, y
    b.vx = b.vy = b.cmd_vx = b.cmd_vy = 0.0
    if facing is not None:
        b.facing = b.cmd_facing = facing


def park(e: SaltmereGameEngine, keep: tuple[str, ...] = ()) -> None:
    """Park everyone not under test in the north-west lane (far from every scenario below)."""
    k = 0
    for nid in CAST_ORDER:
        if nid in keep:
            continue
        place(e, nid, 1.0 + (k % 3) * 0.9, 10.8 + (k // 3) * 0.9, -math.pi / 2)
        k += 1


def steps(e: SaltmereGameEngine, n: int) -> None:
    for _ in range(n):
        e._step_once()


def step_until(e: SaltmereGameEngine, pred: Callable[[], bool], max_ticks: int = 300) -> bool:
    for _ in range(max_ticks):
        if pred():
            return True
        e._step_once()
    return pred()


def speeches(ev: list[dict[str, Any]], nid: str | None = None) -> list[dict[str, Any]]:
    return [m for m in ev if m.get("type") == "speech" and (nid is None or m.get("npc_id") == nid)]


def npc_frame(e: SaltmereGameEngine, nid: str) -> dict[str, Any]:
    return next(n for n in e.build_state_frame()["npcs"] if n["id"] == nid)


def journal_titles(e: SaltmereGameEngine) -> list[str]:
    return [j["title"] for j in e.journal]


def trust(e: SaltmereGameEngine, nid: str) -> float:
    return float(e.built.harness.agents[nid].memory.relationship("player").trust)


# ======================================================================================================
# Clock
# ======================================================================================================
def test_harbor_clock_flows_and_shifts_beats_only_forward() -> None:
    c = HarborClock()
    c.reset(0)
    assert c.label("calm") == "17:40 · Low Tide Dusk"
    assert c.advance(120, "calm") is None and c.label("calm") == "17:41 · Low Tide Dusk"
    assert c.advance(4199, "calm") is None                       # 18:14.99: squall not yet
    assert c.advance(4200, "calm") == "rain"                     # 18:15
    assert c.advance(9600, "rain") == "dusk_curfew"              # 19:00
    assert c.advance(9600, "dusk_curfew") is None
    assert c.advance(14000, "rain") == "strike_march"            # jumped past two thresholds: furthest due
    assert c.advance(12000, "police_cordon") is None             # off-cycle story beat holds the clock
    c.sync_to_beat("dusk_curfew", 500)
    assert c.hhmm() == "19:00" and c.advance(500 + 35 * 120, "dusk_curfew") == "strike_march"
    c.sync_to_beat("calm", 0)
    assert c.hhmm() == "17:40"


def test_engine_clock_ticks_minute_by_minute_auto_beats_and_manual_override() -> None:
    e = make_engine()
    ev = capture(e)
    f0 = e.build_state_frame()
    assert f0["clock_label"].startswith("17:40") and f0["clock"] == f0["clock_label"] == f0["time_of_day"]
    steps(e, 125)
    f1 = e.build_state_frame()
    assert f1["clock_label"] == "17:41 · Low Tide Dusk" and f1["beat"] == "calm"
    # Fast-forward the clock to the brink of the squall: the beat shifts on its own.
    w = e.built.world
    e.clock._anchor_min = BEAT_START_MIN["rain"] - 0.01
    e.clock._anchor_tick = w.tick
    steps(e, 3)
    assert w.world_beat == "rain" and "Harbor Squall" in journal_titles(e)
    assert any(m.get("type") == "clock" and m.get("source") == "clock" for m in ev)
    # Manual Tab still works and syncs the clock to that beat's hour.
    send(e, {"type": "shift_beat", "beat": "dusk_curfew"})
    f2 = e.build_state_frame()
    assert f2["beat"] == "dusk_curfew" and f2["clock_label"] == "19:00 · Curfew Bell"
    assert any(m.get("type") == "acoustic_ring" and m.get("kind") == "bell" for m in ev)
    send(e, {"type": "shift_beat", "beat": "calm"})
    steps(e, 1)
    assert e.build_state_frame()["clock_label"].startswith("17:40") and w.world_beat == "calm"


# ======================================================================================================
# Role shifts
# ======================================================================================================
def test_all_16_npcs_have_purposeful_shifts_and_valid_live_metadata() -> None:
    e = make_engine(still=False, quiet=False)
    assert set(SCHEDULES) == set(CAST_ORDER)
    for nid in CAST_ORDER:
        for beat in ("calm", "rain", "dusk_curfew", "strike_march"):
            key, plan = e.living.plan_for(nid, beat)
            assert plan, (nid, beat)
            for st in plan:
                assert st.label and st.state in ACTIVITY_STATES and st.mood in MOODS
                assert st.station.startswith("near:") or st.station in STATIONS
    nav = e.nav_grid
    for sid, (x, y, _f, _n) in STATIONS.items():
        p = e.living.snap((x, y))
        assert nav.walkable(p), sid
    steps(e, 60)
    f = e.build_state_frame()
    json.dumps(f)                                                  # wire-safe
    for n in f["npcs"]:
        assert isinstance(n["task_label"], str) and n["task_label"]
        assert n["activity_state"] in ACTIVITY_STATES and n["mood"] in MOODS
        assert n["partner_id"] is None or isinstance(n["partner_id"], str)
        assert n["witness_state"] in ("", "reporting", "intimidated")
        assert isinstance(n["alert_level"], float) and 0.0 <= n["alert_level"] <= 1.0
    assert {"clock_label", "heat", "active_events", "lit_lanterns"} <= set(f)
    assert set(f["heat"]) == {"level", "state", "bounty", "crime", "search_progress", "witness_count", "lkp"}
    hesk = npc_frame(e, "sw_m_hesk")["task_label"]
    assert hesk in {s.label for s in SCHEDULES["sw_m_hesk"]["default"]} or hesk.startswith(("Heading", "Talking"))


def test_npcs_walk_their_shifts_to_real_role_stations_with_real_s1() -> None:
    e = make_engine(still=False)
    place(e, "player", 2.0, 12.5)
    start_idx = {nid: e.living.shifts[nid].idx for nid in CAST_ORDER}
    advanced: set[str] = set()
    seen_working: dict[str, float] = {}
    for _ in range(900):
        e._step_once()
        for nid in CAST_ORDER:
            sh = e.living.shifts[nid]
            if sh.idx != start_idx[nid] or sh.cycle > 0:
                advanced.add(nid)
            if sh.phase == "working" and e.living.active_override(nid) is None and not e.living.combat_busy(nid):
                b = e.built.world.bodies[nid]
                seen_working[nid] = math.hypot(b.x - sh.target[0], b.y - sh.target[1])
    assert len(advanced) >= 12, sorted(set(CAST_ORDER) - advanced)
    assert len(seen_working) >= 12
    near = [nid for nid, d in seen_working.items() if d <= 1.5]
    assert len(near) >= 10, seen_working
    assert e.nav_s1.inner is e.s1 and e.built.harness.s1 is e.nav_s1      # real S1 still drives every step


def test_eamon_lights_harbor_lanterns_on_his_rounds() -> None:
    e = make_engine(still=False)
    ev = capture(e)
    place(e, "player", 2.0, 12.5)
    assert e.build_state_frame()["lit_lanterns"] == []
    assert step_until(e, lambda: len(e.living.lit_lanterns) >= 2, 1500), e.living.lit_lanterns
    lit = e.build_state_frame()["lit_lanterns"]
    assert lit[:2] == list(LANTERN_ROUND[:2])
    assert all(m["by"] == "sw_c_eamon" for m in ev if m.get("type") == "lantern_lit")


def test_liesel_steps_clear_when_osric_gets_close() -> None:
    e = make_engine()
    park(e, keep=("sw_m_liesel", "sw_m_osric"))
    sh = e.living.shifts["sw_m_liesel"]
    lb = e.built.world.bodies["sw_m_liesel"]
    place(e, "sw_m_liesel", *sh.target)
    steps(e, 3)
    assert sh.phase == "working"
    place(e, "sw_m_osric", lb.x + 0.9, lb.y)
    steps(e, 12)
    assert sh.flinch is not None
    assert math.dist(sh.flinch, e.built.world.bodies["sw_m_osric"].pos) >= 2.0
    assert npc_frame(e, "sw_m_liesel")["task_label"] == "Keeping clear of Osric"
    assert npc_frame(e, "sw_m_liesel")["mood"] == "nervous"


# ======================================================================================================
# NPC <-> NPC social life
# ======================================================================================================
def _pair(a: str, b: str):
    return next(p for p in PAIR_TALKS if (p.a, p.b) == (a, b))


def test_ambient_conversation_two_to_four_turns_both_face_each_other() -> None:
    e = make_engine(still=False)
    ev = capture(e)
    park(e, keep=("sw_m_hesk", "sw_m_wenna"))
    place(e, "sw_m_hesk", 12.0, 8.0, -math.pi / 2)
    place(e, "sw_m_wenna", 13.5, 8.0, math.pi / 2)
    place(e, "player", 12.7, 4.5)
    pair = _pair("sw_m_hesk", "sw_m_wenna")
    c = e.social._start(pair, pair.scripts["default"][0], e.built.world.tick)
    assert step_until(e, lambda: c not in e.social.convos, 900)
    lines = [m for m in speeches(ev) if m.get("ambient") and m.get("tone") == "casual"]
    assert 2 <= len(lines) <= 4
    assert {m["npc_id"] for m in lines} == {"sw_m_hesk", "sw_m_wenna"}
    assert all(m["partner_id"] in ("sw_m_hesk", "sw_m_wenna") and m["partner_id"] != m["npc_id"] for m in lines)
    gaps = [b["tick"] - a["tick"] for a, b in zip(lines, lines[1:])]
    assert all(g >= 90 for g in gaps), gaps                      # paced, never spammy
    # Re-run the opening and check body facing mid-conversation.
    e.social.pair_cool.clear()
    e.social.npc_cool.clear()
    c = e.social._start(pair, pair.scripts["default"][1], e.built.world.tick)
    steps(e, 75)
    w = e.built.world
    h, wn = w.bodies["sw_m_hesk"], w.bodies["sw_m_wenna"]
    to_w = math.atan2(wn.y - h.y, wn.x - h.x)
    to_h = math.atan2(h.y - wn.y, h.x - wn.x)
    assert abs(math.remainder(h.facing - to_w, math.tau)) < 0.6
    assert abs(math.remainder(wn.facing - to_h, math.tau)) < 0.6
    f = npc_frame(e, "sw_m_hesk")
    assert f["partner_id"] == "sw_m_wenna" and f["activity_state"] == "chatting"


def test_ambient_lines_only_shown_within_earshot_but_overheard_physically() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_c_brannoc", "sw_c_eamon", "sw_g_corwen"))
    place(e, "sw_c_brannoc", 10.0, 8.0)
    place(e, "sw_c_eamon", 11.5, 8.0)
    place(e, "sw_g_corwen", 18.5, 18.0)
    place(e, "player", 10.0, 17.6)                                # 9.6 m away: whisper never shown
    shown = e.social.say("sw_c_brannoc", "North wall. After the bell.", tone="whisper")
    assert not shown and not speeches(ev, "sw_c_brannoc")
    assert e.social.heard_recently("sw_c_eamon", "sw_c_brannoc") == "North wall. After the bell."
    assert e.social.heard_recently("sw_g_corwen", "sw_c_brannoc") is None        # zero telepathy
    place(e, "player", 10.0, 11.0)                                # 3 m: real words
    assert e.social.say("sw_c_brannoc", "North wall. After the bell.", tone="whisper")
    assert speeches(ev, "sw_c_brannoc")[-1]["text"] == "North wall. After the bell."
    place(e, "player", 10.0, 15.0)                                # 7 m: you see them whispering
    assert e.social.say("sw_c_brannoc", "Pass it on.", tone="whisper")
    assert speeches(ev, "sw_c_brannoc")[-1]["text"] == "*low whispers*"


def test_secret_talk_aborts_the_instant_ysolde_can_see_or_hear() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_osric", "sw_g_harl", "sw_g_ysolde"))
    place(e, "sw_m_osric", 12.0, 8.0, 0.0)
    place(e, "sw_g_harl", 13.2, 8.0, math.pi)
    place(e, "sw_g_ysolde", 19.0, 18.5, math.pi / 2)              # far, facing away
    place(e, "player", 12.5, 4.0)
    pair = _pair("sw_m_osric", "sw_g_harl")
    assert e.social._private(pair, "sw_m_osric", "sw_g_harl")
    c = e.social._start(pair, pair.scripts["default"][0], e.built.world.tick)
    assert step_until(e, lambda: c.idx >= 1, 200)
    assert c in e.social.convos
    place(e, "sw_g_ysolde", 12.6, 11.0, -math.pi / 2)             # walks into view
    steps(e, 8)
    assert c not in e.social.convos
    assert any("damp on these crates" in m["text"] for m in speeches(ev, "sw_m_osric"))
    assert npc_frame(e, "sw_m_osric")["partner_id"] is None


def test_wharf_is_alive_within_the_first_seconds() -> None:
    e = make_engine(still=False, quiet=False)
    ev = capture(e)
    steps(e, 270)                                                  # 9 s
    assert any(m.get("type") == "world_event" and m.get("phase") == "started" for m in ev)
    assert any(m.get("ambient") for m in speeches(ev))
    starts = [m["tick"] for m in ev if m.get("type") == "world_event" and m.get("phase") == "started"]
    assert min(starts) <= e.built.world.tick
    barks = [m for m in speeches(ev) if m.get("tone") == "bark" and not m.get("event_id")]
    ticks = [m["tick"] for m in barks]
    assert all(b - a >= 60 for a, b in zip(ticks, ticks[1:])) or len(ticks) <= 3


# ======================================================================================================
# Dynamic harbor events
# ======================================================================================================
def _begin(e: SaltmereGameEngine, event_id: str) -> Any:
    d = e.world_events
    ev = d.by_id(event_id)
    assert ev is not None
    d.begin(ev, e.built.world.tick, ev.summary)
    return ev


def test_silver_handoff_watched_by_kael_logs_lead_and_grants_leverage() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_osric", "sw_g_harl", "sw_g_ysolde"))
    place(e, "sw_m_osric", 18.55, 12.9, -math.pi / 2)
    place(e, "sw_g_harl", 18.55, 11.8, math.pi / 2)
    place(e, "sw_g_ysolde", 2.0, 3.0)
    place(e, "player", 15.3, 11.6, 0.0)
    handoff = _begin(e, "silver_handoff")
    assert step_until(e, lambda: handoff.phase == "resolved", 900), (handoff.phase, handoff.stage)
    assert "Caught Osric bribing Harl" in journal_titles(e)
    assert "osric_bribe" in e.world_events.leverage and "kael_saw_bribe" in e.story.flags
    assert any(m.get("type") == "world_event" and m["event_id"] == "silver_handoff" and m["phase"] == "resolved"
               for m in ev)
    # Leverage: lean on Osric and he pays hush money.
    place(e, "player", 17.6, 12.6)
    silver = e.player_silver
    send(e, {"type": "social", "verb": "inquire", "target_npc_id": "sw_m_osric"})
    assert e.player_silver == silver + 6 and "Hush Money" in journal_titles(e)


def test_silver_handoff_aborts_when_ysolde_comes_into_view() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_osric", "sw_g_harl", "sw_g_ysolde"))
    place(e, "sw_m_osric", 18.55, 12.9)
    place(e, "sw_g_harl", 18.55, 11.8)
    place(e, "sw_g_ysolde", 2.0, 3.0)
    place(e, "player", 14.0, 9.0)
    handoff = _begin(e, "silver_handoff")
    assert step_until(e, lambda: handoff.line_idx >= 1, 400)
    place(e, "sw_g_ysolde", 16.5, 12.3, 0.0)
    steps(e, 8)
    assert handoff.phase == "interrupted"
    assert any("damp" in m["text"] for m in speeches(ev, "sw_m_osric"))
    assert "Osric and Harl huddled" in " ".join(e.world_events.notes["sw_g_ysolde"])
    assert "Caught Osric bribing Harl" not in journal_titles(e)


def test_ration_flareup_defuse_calms_row_and_builds_trust() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_c_brannoc", "sw_c_nessa", "sw_m_osric", "sw_g_harl"))
    place(e, "sw_c_brannoc", 12.95, 11.45)
    place(e, "sw_c_nessa", 13.35, 10.95)
    place(e, "sw_m_osric", 14.2, 12.15)
    place(e, "sw_g_harl", 14.95, 11.15)
    place(e, "player", 11.5, 9.6)
    d = e.world_events
    fl = d.by_id("ration_flareup")
    assert fl.can_start(d, e.built.world.tick)
    _begin(e, "ration_flareup")
    assert set(fl.participants) >= {"sw_c_brannoc", "sw_c_nessa", "sw_m_osric"}
    assert step_until(e, lambda: fl.line_idx >= 2, 400)
    assert e.build_state_frame()["active_events"][0]["id"] == "ration_flareup"
    t0 = {n: trust(e, n) for n in ("sw_c_brannoc", "sw_c_nessa")}
    send(e, {"type": "social", "verb": "defuse", "target_npc_id": "sw_c_brannoc"})
    assert fl.phase == "resolved" and "Kael talked" in fl.summary
    assert all(trust(e, n) > t0[n] for n in t0)
    assert "Calmed the Ration Line" in journal_titles(e)
    steps(e, 1)
    assert npc_frame(e, "sw_c_brannoc")["task_label"] == "Talking with Kael"


def test_harl_shakedown_paid_by_kael_earns_trust_and_reputation() -> None:
    e = make_engine()
    park(e, keep=("sw_g_harl", "sw_c_nessa", "sw_g_ysolde", "sw_c_sorcha"))
    place(e, "sw_g_harl", 11.0, 8.0)
    place(e, "sw_c_nessa", 12.0, 8.0)
    place(e, "sw_c_sorcha", 0.8, 19.2)                            # out of Harl's reach: Nessa is the mark
    place(e, "sw_g_ysolde", 2.5, 3.5)
    place(e, "player", 11.5, 5.5, math.pi / 2)
    d = e.world_events
    sh = d.by_id("harl_shakedown")
    assert sh.can_start(d, e.built.world.tick)
    _begin(e, "harl_shakedown")
    assert sh.data["victim"] == "sw_c_nessa"
    assert step_until(e, lambda: sh.stage == "squeeze" and sh.line_idx >= 1, 400)
    t0, silver = trust(e, "sw_c_nessa"), e.player_silver
    send(e, {"type": "social", "verb": "pay", "target_npc_id": "sw_g_harl"})
    assert e.player_silver == silver - 3 and sh.phase == "resolved"
    assert trust(e, "sw_c_nessa") > t0 + 0.1
    assert any("curfew fee" in r for r in e.built.world.public_player_reputation)
    assert any(t.startswith("Paid Nessa") for t in journal_titles(e))


def test_informer_trail_overhears_then_runs_and_kael_can_make_him_spill() -> None:
    e = make_engine()
    park(e, keep=("sw_c_eamon", "sw_c_brannoc", "sw_g_corwen"))
    place(e, "sw_c_brannoc", 10.0, 8.0)
    place(e, "sw_c_eamon", 11.6, 8.0)
    place(e, "sw_g_corwen", 16.35, 12.95)
    place(e, "player", 11.0, 5.0)
    tr = _begin(e, "informer_trail")
    assert step_until(e, lambda: tr.stage == "run", 300), tr.stage
    g = tr.data["recipient"]                                        # whoever Eamon *believes* is nearest
    assert g in ("sw_g_corwen", "sw_g_ysolde")
    assert "north wall" in e.world_events.notes["sw_c_eamon"][-1]
    assert e.world_events.notes[g] == []                            # the Watch hasn't been told yet
    place(e, "player", 12.5, 8.0)
    send(e, {"type": "social", "verb": "antagonize", "target_npc_id": "sw_c_eamon"})
    assert tr.phase == "interrupted"
    assert "Eamon Sells Gossip to the Watch" in journal_titles(e)
    steps(e, 60)
    assert e.world_events.notes[g] == [] and "watch_tipped_raid" not in e.story.flags   # never reached the Watch


# ======================================================================================================
# Embodied reactivity
# ======================================================================================================
def test_sprinting_into_an_npc_bumps_recoils_and_escalates() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_wenna",))
    place(e, "sw_m_wenna", 12.0, 8.0)
    w = e.built.world
    pb = w.bodies["player"]
    for k in range(3):
        place(e, "player", 10.6, 8.0, 0.0)
        e.law.bump_cool.clear()
        pb.vx, pb.vy = 3.6, 0.0
        send(e, {"type": "move", "dx": 1.0, "dy": 0.0, "sprint": True, "seq": k})
        assert step_until(e, lambda: len([m for m in ev if m.get("type") == "npc_reaction"]) > k, 40)
        send(e, {"type": "move", "dx": 0.0, "dy": 0.0, "sprint": False, "seq": 100 + k})
    bumps = [m for m in ev if m.get("type") == "npc_reaction" and m["kind"] == "bump"]
    assert [m["count"] for m in bumps] == [1, 2, 3]
    lines = [m["text"] for m in speeches(ev, "sw_m_wenna")]
    assert "Oi! Mind the baskets, love!" in lines and "Do that again and you'll be swimming!" in lines
    mem = " ".join(m.summary for m in e.built.harness.agents["sw_m_wenna"].memory.hot_player_memories)
    assert "barged into me" in mem


def test_loitering_close_and_staring_makes_liesel_uneasy() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_liesel",))
    place(e, "sw_m_liesel", 12.0, 8.0)
    place(e, "player", 15.0, 8.0, math.pi)
    for k in range(20):                                       # Kael walks up to her...
        place(e, "player", 15.0 - k * 0.09, 8.0, math.pi)
        steps(e, 1)
    assert step_until(e, lambda: bool(speeches(ev, "sw_m_liesel")), 200)       # ...and stares
    assert "hovering" in speeches(ev, "sw_m_liesel")[-1]["text"]
    assert npc_frame(e, "sw_m_liesel")["task_label"] == "Edging away from the courier"


def _standoff_setup() -> tuple[SaltmereGameEngine, list[dict[str, Any]]]:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_g_ysolde",))
    place(e, "sw_g_ysolde", 12.0, 8.0, 0.0)
    place(e, "player", 15.0, 8.0, math.pi)
    steps(e, 2)
    send(e, {"type": "action", "kind": "weapon"})
    assert e.built.world.bodies["player"].armed
    return e, ev


def test_drawn_blade_standoff_three_stages_escalates_to_hostile() -> None:
    e, ev = _standoff_setup()
    assert step_until(e, lambda: "sw_g_ysolde" in e.law.standoffs, 10)
    assert any("Sheathe that steel" in m["text"] for m in speeches(ev, "sw_g_ysolde"))
    assert npc_frame(e, "sw_g_ysolde")["activity_state"] == "confronting"
    assert e.law.heat_level == 0
    assert step_until(e, lambda: e.law.standoffs["sw_g_ysolde"].stage == 2, 120)
    assert e.law.heat_level == 1 and e.law.crime_label == "Brandishing steel"
    assert any("Drop it now" in m["text"] for m in speeches(ev, "sw_g_ysolde"))
    assert npc_frame(e, "sw_g_ysolde")["alert_level"] >= 0.7
    assert step_until(e, lambda: "sw_g_ysolde" in e.combat.hostile_npcs, 130)
    assert e.law.heat_level == 2 and e.law.crime_label == "Refusing the Watch"
    assert [m["stage"] for m in ev if m.get("type") == "heat_event" and m["kind"] == "standoff"] == [1, 2, 3]


def test_sheathing_or_defuse_stands_the_guard_down() -> None:
    e, ev = _standoff_setup()
    assert step_until(e, lambda: e.law.standoffs.get("sw_g_ysolde") is not None
                      and e.law.standoffs["sw_g_ysolde"].stage == 2, 140)
    send(e, {"type": "action", "kind": "weapon"})                 # sheathe
    steps(e, 4)
    assert not e.law.standoffs and "sw_g_ysolde" not in e.combat.hostile_npcs
    assert e.law.heat_level == 0 and e.law.heat_state == "clear"
    assert any("Sensible" in m["text"] for m in speeches(ev, "sw_g_ysolde"))

    e2, ev2 = _standoff_setup()
    assert step_until(e2, lambda: "sw_g_ysolde" in e2.law.standoffs, 10)
    place(e2, "player", 13.5, 8.0, math.pi)
    send(e2, {"type": "social", "verb": "defuse", "target_npc_id": "sw_g_ysolde"})
    assert not e2.law.standoffs and not e2.built.world.bodies["player"].armed
    steps(e2, 240)
    assert "sw_g_ysolde" not in e2.combat.hostile_npcs and e2.law.heat_level == 0


def test_curfew_writ_challenge_pay_fine_or_defy() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_g_pell",))
    place(e, "sw_g_pell", 12.0, 8.0, 0.0)
    place(e, "player", 14.0, 8.0, math.pi)
    assert not e.inventory.has("guild_wharf_pass")
    send(e, {"type": "shift_beat", "beat": "dusk_curfew"})
    assert step_until(e, lambda: e.law.curfew_hail is not None, 12)
    assert any("Curfew's rung" in m["text"] for m in speeches(ev, "sw_g_pell"))
    silver = e.player_silver
    send(e, {"type": "surrender"})
    assert e.player_silver == silver - 4 and e.law.curfew_hail is None and e.law.heat_level == 0

    e2 = make_engine()
    park(e2, keep=("sw_g_ysolde",))
    place(e2, "sw_g_ysolde", 12.0, 8.0, 0.0)
    place(e2, "player", 14.0, 8.0, math.pi)
    send(e2, {"type": "shift_beat", "beat": "dusk_curfew"})
    assert step_until(e2, lambda: e2.law.curfew_hail is not None, 12)
    steps(e2, 310)                                                 # ignore the window: defiance
    assert e2.law.heat_level == 1 and e2.law.crime_label == "Curfew defiance"
    assert "sw_g_ysolde" in e2.law.aware_guards


def test_passing_greeting_from_someone_who_remembers_a_kindness() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_c_nessa",))
    place(e, "sw_c_nessa", 12.0, 8.0, 0.0)
    e.built.harness.agents["sw_c_nessa"].memory.log_player_episode(
        "gave me Smoked Herring as a gift", e.built.world.tick, salience=0.8, valence=0.9, tags=("gift",))
    pb = e.built.world.bodies["player"]
    for k in range(60):
        place(e, "player", 14.5 - k * 0.07, 9.0, math.pi)
        pb.vx = -2.0
        steps(e, 1)
    assert any("Bless you again" in m["text"] for m in speeches(ev, "sw_c_nessa"))


# ======================================================================================================
# Social verbs
# ======================================================================================================
def test_social_verbs_greet_antagonize_ladder_defuse_inquire() -> None:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_hesk", "sw_c_brannoc", "sw_c_una"))
    place(e, "sw_m_hesk", 10.0, 8.0)
    place(e, "sw_c_brannoc", 14.0, 8.0)
    place(e, "sw_c_una", 6.0, 8.0)
    place(e, "player", 11.0, 8.0)
    t0 = trust(e, "sw_m_hesk")
    send(e, {"type": "social", "verb": "greet", "target_npc_id": "sw_m_hesk"})
    hesk = speeches(ev, "sw_m_hesk")
    assert hesk and hesk[-1]["ambient"] and trust(e, "sw_m_hesk") > t0
    assert e.living.is_engaged("sw_m_hesk") and any(m.get("type") == "social_verb" for m in ev)
    send(e, {"type": "social", "verb": "greet", "target_npc_id": "sw_m_hesk"})
    assert speeches(ev, "sw_m_hesk")[-1]["text"].startswith("We've said our hellos")

    place(e, "player", 13.0, 8.0)
    for rung, needle in ((1, "We bite back"), (2, "settle it here")):
        send(e, {"type": "social", "verb": "antagonize", "target_npc_id": "sw_c_brannoc"})
        assert e.law.rungs["sw_c_brannoc"][0] == rung
        assert needle in speeches(ev, "sw_c_brannoc")[-1]["text"]
    send(e, {"type": "social", "verb": "antagonize", "target_npc_id": "sw_c_brannoc"})
    assert "sw_c_brannoc" in e.combat.hostile_npcs and "sw_c_brannoc" in e.law.provoked
    send(e, {"type": "social", "verb": "defuse", "target_npc_id": "sw_c_brannoc"})
    assert "sw_c_brannoc" not in e.combat.hostile_npcs and "sw_c_brannoc" not in e.law.rungs

    place(e, "player", 7.0, 8.0)
    send(e, {"type": "social", "verb": "inquire", "target_npc_id": "sw_c_una"})
    assert any(t.startswith("Word from Una") for t in journal_titles(e))
    send(e, {"type": "social", "verb": "inquire", "target_npc_id": "sw_c_una"})
    una = [m["text"] for m in speeches(ev, "sw_c_una")]
    assert len(set(una)) == len(una) >= 2                           # never the same line twice in a row


def test_antagonizing_a_coward_to_rung_three_sends_them_running_for_the_watch() -> None:
    e = make_engine()
    park(e, keep=("sw_m_liesel",))
    place(e, "sw_m_liesel", 12.0, 8.0)
    place(e, "player", 13.0, 8.0, math.pi)
    for _ in range(3):
        send(e, {"type": "social", "verb": "antagonize", "target_npc_id": "sw_m_liesel"})
    assert e.law.witnesses["sw_m_liesel"].state == "reporting"
    steps(e, 1)
    f = npc_frame(e, "sw_m_liesel")
    assert f["witness_state"] == "reporting" and f["activity_state"] == "witness_running"
    assert e.law.heat_state == "witness"


# ======================================================================================================
# Witness -> report -> heat -> search -> stand down / surrender (zero telepathy)
# ======================================================================================================
def _crime_setup(*, guard_near_witness: bool) -> tuple[SaltmereGameEngine, list[dict[str, Any]]]:
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_c_una", "sw_c_nessa", "sw_g_pell", "sw_g_corwen"))
    place(e, "sw_c_una", 16.6, 6.0)
    place(e, "player", 16.0, 6.0, 0.0)
    place(e, "sw_c_nessa", 8.6, 6.4, 0.0)                         # faces the quay: sees the shove
    place(e, "sw_g_pell", 7.4 if guard_near_witness else 1.2, 6.4 if guard_near_witness else 18.5, math.pi)
    place(e, "sw_g_corwen", 19.2, 18.8, math.pi / 2)              # far corner: must never learn anything
    steps(e, 3)
    return e, ev


def test_witness_reports_to_guard_heat_search_and_stand_down() -> None:
    e, ev = _crime_setup(guard_near_witness=True)
    send(e, {"type": "action", "kind": "shove", "target_npc_id": "sw_c_una"})
    assert "sw_c_nessa" in e.law.witnesses and "sw_g_pell" not in e.law.knowers
    assert e.law.heat_state in ("witness", "wanted")
    assert step_until(e, lambda: e.law.heat_level >= 1, 30)
    assert "sw_g_pell" in e.law.aware_guards and e.law.heat_state == "wanted"
    assert e.law.bounty == 5 and e.law.crime_label == "Shoving locals" and e.law.lkp is not None
    assert "sw_g_corwen" not in e.law.knowers and "sw_g_corwen" not in e.law.aware_guards
    heat = e.build_state_frame()["heat"]
    assert heat["level"] == 1 and heat["state"] == "wanted" and heat["bounty"] == 5
    # Pell faces away: nobody on the Watch can see Kael -> search, then stand down.
    assert step_until(e, lambda: e.law.heat_state == "searching", 120)
    progress: list[float] = []
    assert step_until(e, lambda: progress.append(e.law.search_progress) or e.law.heat_state == "clear", 700)
    assert progress == sorted(progress, reverse=True) and progress[0] > 0.9
    assert e.law.heat_level == 0 and e.law.bounty == 0              # minor level-1 heat decays fully
    kinds = [m["kind"] for m in ev if m.get("type") == "heat_event"]
    for k in ("crime", "reported", "heat_up", "searching", "stand_down"):
        assert k in kinds, kinds


def test_surrender_pays_the_fine_and_clears_heat() -> None:
    e, ev = _crime_setup(guard_near_witness=True)
    send(e, {"type": "action", "kind": "shove", "target_npc_id": "sw_c_una"})
    assert step_until(e, lambda: e.law.heat_level >= 1, 30)
    send(e, {"type": "surrender"})                                 # too far from any Watchman
    assert e.law.heat_level == 1
    place(e, "player", 8.4, 7.4)
    silver = e.player_silver
    send(e, {"type": "surrender"})
    assert e.player_silver == silver - 5 and e.law.heat_level == 0 and e.law.bounty == 0
    assert e.law.heat_state == "clear" and "Settled with the Watch" in journal_titles(e)


def test_witness_can_be_intercepted_before_reaching_the_watch() -> None:
    for verb, state in (("antagonize", "intimidated"), ("defuse", "silenced"), ("bribe", "silenced")):
        e, ev = _crime_setup(guard_near_witness=False)
        send(e, {"type": "action", "kind": "shove", "target_npc_id": "sw_c_una"})
        assert e.law.witnesses["sw_c_nessa"].state == "reporting"
        assert e.law.heat_state == "witness" and e.law.heat_level == 0
        place(e, "player", 9.6, 6.4, math.pi)
        silver = e.player_silver
        if verb == "bribe":
            send(e, {"type": "action", "kind": "bribe", "target_npc_id": "sw_c_nessa"})
            assert e.player_silver == silver - 5
        else:
            send(e, {"type": "social", "verb": verb, "target_npc_id": "sw_c_nessa"})
        assert e.law.witnesses["sw_c_nessa"].state == state, verb
        steps(e, 20)
        assert e.law.heat_level == 0 and e.law.heat_state == "clear" and not e.law.aware_guards


def test_guard_who_sees_an_assault_raises_heat_directly() -> None:
    e = make_engine()
    park(e, keep=("sw_c_aldo", "sw_g_ysolde"))
    place(e, "sw_c_aldo", 12.0, 8.0)
    place(e, "player", 11.0, 8.0, 0.0)
    place(e, "sw_g_ysolde", 14.0, 9.5, math.pi)
    steps(e, 3)
    e.law.report_crime("assault", "sw_c_aldo", (12.0, 8.0))
    assert e.law.heat_level == 2 and e.law.bounty == 12 and "sw_g_ysolde" in e.law.aware_guards
    steps(e, 1)
    assert npc_frame(e, "sw_g_ysolde")["activity_state"] == "searching"


# ======================================================================================================
# S2 context (L3 only), reset, perf
# ======================================================================================================
def test_scene_and_heat_context_reach_l3_only_and_l0_l2_stay_identical() -> None:
    e, _ev = _crime_setup(guard_near_witness=False)
    send(e, {"type": "action", "kind": "shove", "target_npc_id": "sw_c_una"})
    a = e.built.harness.agents["sw_c_nessa"]
    req = e._build_s2_request(a, force_tier0=True)
    worker = e.s2_worker
    assert worker.enqueue(req, priority=0, forced_direct=True, player_text_hint="(hello)")
    out = worker._inject_dialogue_l3(req)
    p0, p1 = req.prompt, out.prompt
    assert (p1.L0_global, p1.L1_shared_scene, p1.L2_archetype) == (p0.L0_global, p0.L1_shared_scene, p0.L2_archetype)
    l3 = p1.L3_private_tail
    assert "running to the Watch" in l3 and "Your task:" in l3 and "Now: 17:4" in l3
    assert l3.rstrip("\n").splitlines()[-1].startswith("{")
    for blk in (p1.L0_global, p1.L1_shared_scene, p1.L2_archetype):
        assert "running to the Watch" not in blk and "Your task" not in blk
    # A far-away NPC's L3 carries no knowledge of the crime (zero telepathy).
    far = e._story_l3_for_request(e._build_s2_request(e.built.harness.agents["sw_g_corwen"], force_tier0=True))
    assert "Watch: the courier" not in far and "running to the Watch" not in far


def test_mock_brain_answers_social_verbs_in_canon_voice() -> None:
    e = make_engine()
    park(e, keep=("sw_m_wenna",))
    place(e, "sw_m_wenna", 12.0, 8.0)
    place(e, "player", 13.0, 8.0)
    e.law.pending_social["sw_m_wenna"] = ("greet", e.built.world.tick, 0)
    e.built.harness.say("player", "Evening.", {"social": "greet"}, addressed_to="sw_m_wenna")
    steps(e, 1)
    a = e.built.harness.agents["sw_m_wenna"]
    req = e._build_s2_request(a, force_tier0=True)
    e.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint="Evening.")
    req2 = e.s2_worker._inject_dialogue_l3(req)
    assert "[SOCIAL] verb=greet" in req2.prompt.L3_private_tail
    from game.backend.s2_worker import SaltmereMockBrain
    brain = SaltmereMockBrain(e.built.canon, e.built.cards_by_npc)
    pkt, thought, _raw = brain.infer(req2, beat="calm", player_text_hint="Evening.")
    assert pkt.mode == "speak" and "love" in (pkt.say or "") and "greet" in thought


def test_reset_world_clears_living_world_events_and_law() -> None:
    e = make_engine(still=False, quiet=False)
    steps(e, 400)
    e.law.raise_heat(2, "assault", (10.0, 8.0), ["sw_g_pell"], e.built.world.tick, source="guard")
    e.living.lit_lanterns.append("lantern_pier")
    send(e, {"type": "shift_beat", "beat": "rain"})
    send(e, {"type": "reset_world"})
    f = e.build_state_frame()
    assert f["heat"] == {"level": 0, "state": "clear", "bounty": 0, "crime": "", "search_progress": 0.0,
                         "witness_count": 0, "lkp": None}
    assert f["active_events"] == [] and f["lit_lanterns"] == [] and f["beat"] == "calm"
    assert f["clock_label"].startswith("17:40")
    assert getattr(e.built.harness.routines, "_saltmere_living", None) is e.living
    steps(e, 5)
    assert all(n["task_label"] for n in e.build_state_frame()["npcs"])


def test_living_layer_overhead_is_small() -> None:
    e = make_engine(still=False, quiet=False)
    steps(e, 60)
    t0 = time.perf_counter()
    n = 0
    for _ in range(300):
        e._tick_living(e.built.world.tick)
        n += 1
    ms = (time.perf_counter() - t0) * 1000.0 / n
    assert ms < 1.0, f"living-world layer costs {ms:.3f} ms per tick"


# ======================================================================================================
# Multi-turn conversation hold, streaming stability, and non-sensitive collision regressions
# ======================================================================================================
def test_streaming_token_then_harness_speech_never_crashes_started_tick() -> None:
    """Regression: streamed speech tokens must initialize `started_tick` so _process_harness_events never KeyErrors."""
    e = make_engine()
    ev = capture(e)
    e.s2_worker._token_deltas.put(("sw_m_hesk", "Two coppers "))
    e.s2_worker._token_deltas.put(("sw_m_hesk", "for barley."))
    e._step_once()
    assert "started_tick" in e.active_speech["sw_m_hesk"]
    assert e.active_speech["sw_m_hesk"]["text"] == "Two coppers for barley."

    from npc_bench.scheduler import SpeechRecord
    e.built.harness.speech_records.append(
        SpeechRecord(tick=e.built.world.tick, npc_id="sw_m_hesk", text="Two coppers for barley.",
                     kind="dialogue", intent="converse", tier=0, loud=False, source="s2")
    )
    e._process_harness_events()
    # Deduplicated cleanly and never crashed with KeyError: 'started_tick'
    assert not speeches(ev, "sw_m_hesk")


def test_multi_turn_conversation_holds_npc_still_and_facing_player() -> None:
    """Engaged NPCs must stay planted facing Kael across multi-turn chats with real S1 and no duplicate S2 enqueues."""
    e = make_engine(still=False)
    ev = capture(e)
    park(e, keep=("sw_m_hesk",))
    place(e, "sw_m_hesk", 10.0, 9.0, 0.0)
    place(e, "player", 10.0, 7.6, math.pi / 2)
    e.s2_worker.start()
    try:
        steps(e, 5)
        hb = e.built.world.bodies["sw_m_hesk"]
        start_pos = hb.pos
        max_drift = 0.0
        for turn, line in enumerate((
            "Evening Hesk, how much is bread tonight?",
            "Why are the grain prices climbing so fast?",
            "Did Osric lock the bonded shed again?",
            "Alright, I'll let you get back to your loaves.",
        ), 1):
            before_ev = len(ev)
            before_calls = e.s2_worker.s2_calls
            send(e, {"type": "chat", "target_npc_id": "sw_m_hesk", "text": line})
            got_reply = False
            for _ in range(90):
                e._step_once()
                max_drift = max(max_drift, math.dist(hb.pos, start_pos))
                if speeches(ev[before_ev:], "sw_m_hesk"):
                    got_reply = True
                    break
                time.sleep(0.005)
            assert got_reply, f"Turn {turn} received no reply"
            assert len(e.s2_worker.recent_dialogue["sw_m_hesk"]) == turn, f"Turn {turn} duplicated direct S2 exchange"
            # Hold 60 more ticks between turns (2s reading/typing pause) while NPC stays planted
            for _ in range(60):
                e._step_once()
                max_drift = max(max_drift, math.dist(hb.pos, start_pos))
        assert max_drift < 0.20, f"Hesk walked away during conversation (drift={max_drift:.3f} m)"
        pb = e.built.world.bodies["player"]
        ang = math.atan2(pb.y - hb.y, pb.x - hb.x)
        assert abs(math.remainder(hb.facing - ang, math.tau)) < 0.45
        assert len(e.s2_worker.recent_dialogue["sw_m_hesk"]) == 4
    finally:
        e.s2_worker.stop()


def test_normal_walking_past_npc_never_triggers_bump() -> None:
    """Normal walking speed (2.85 m/s) or brushing past sideways must never trigger a bump reaction."""
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_wenna",))
    place(e, "sw_m_wenna", 12.0, 8.0)
    pb = e.built.world.bodies["player"]
    # 1. Normal walk straight toward / past Wenna (no sprint)
    place(e, "player", 10.8, 8.0, 0.0)
    send(e, {"type": "move", "dx": 1.0, "dy": 0.0, "sprint": False, "seq": 1})
    steps(e, 35)
    # 2. Sprint sideways past Wenna at 0.65 m offset (not charging into her)
    place(e, "player", 11.2, 8.65, 0.0)
    pb.vx, pb.vy = 4.2, 0.0
    send(e, {"type": "move", "dx": 1.0, "dy": 0.0, "sprint": True, "seq": 2})
    steps(e, 20)
    bumps = [m for m in ev if m.get("type") == "npc_reaction" and m["kind"] == "bump"]
    assert bumps == [], f"Unexpected false bumps during normal walk / sideways pass: {bumps}"


def test_typing_pauses_loiter_and_keeps_npc_engaged() -> None:
    """While Kael is typing, nearby NPCs stay engaged and never trigger angry loiter barks."""
    e = make_engine()
    ev = capture(e)
    park(e, keep=("sw_m_liesel",))
    place(e, "sw_m_liesel", 12.0, 8.0)
    place(e, "player", 15.0, 8.0, math.pi)
    for k in range(20):
        place(e, "player", 15.0 - k * 0.09, 8.0, math.pi)
        steps(e, 1)
    send(e, {"type": "typing", "active": True, "target_npc_id": "sw_m_liesel"})
    steps(e, 210)
    assert e.living.is_engaged("sw_m_liesel")
    assert not speeches(ev, "sw_m_liesel"), "Typing must never trigger loiter barks"
    assert npc_frame(e, "sw_m_liesel")["task_label"] != "Edging away from the courier"

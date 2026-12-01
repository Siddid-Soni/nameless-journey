"""WP2.6 - Living World, Routines & Embodied Movement (+ first-person lived identity)."""
from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from npc_bench.canon_pack import (
    BAYVIEW_SPOTS,
    SPEECH_STYLES,
    TRAIN_WORLDS,
    WORLDS,
    assign_canon_cast,
    forbidden_terms_for,
    list_world_ids,
    norm_term,
    resolve_worlds,
)
from npc_bench.data_gen import build_routine_episode, generate_dataset, is_routine_episode, run_episode
from npc_bench.data_gen import main as data_gen_main
from npc_bench.human_priors import HumanPriorSystem1, pace_speed_factor
from npc_bench.interfaces import contains_world_state
from npc_bench.metrics import routine_motion_stats
from npc_bench.mind_state import AffordanceFilter, RoutineScheduler, dwell_ticks_for, routine_kind
from npc_bench.obs_encoder import COND_DIM, COND_LAYOUT, OBS_DIM, OBS_LAYOUT, EgocentricObsEncoder
from npc_bench.reference_agents import ReferenceSystem1, ReferenceSystem2
from npc_bench.s2_data_pipeline import (
    REASON_CATEGORY,
    MockTeacher,
    TeacherPromptFormatter,
    make_routine_twin,
    meta_or_actor_leak,
    run_pipeline,
    sample_snapshots,
    validate_s2_sample,
)
from npc_bench.s2_data_pipeline import main as pipeline_main
from npc_bench.scenarios import LIVING_CAST, LivingNeighborhoodRoutine, RoutineEncounter, profile
from npc_bench.scheduler import KVPrefixFormatter, TickHarness
from npc_bench.types import (
    LEGAL_INTENTS,
    ROUTINE_INTENTS,
    ActivitySpot,
    Archetype,
    EscalationStage,
    IntentPacket,
    PersonaVector,
    RoutineStop,
    SalienceTier,
)
from npc_bench.viz import ReplayRecorder, export_replay_html
from npc_bench.world import World

ROOT = Path(__file__).resolve().parents[1]
BV = "bayview_promenade"


# ==========================================================================
# helpers
# ==========================================================================
def _street(spots: tuple[ActivitySpot, ...] = BAYVIEW_SPOTS, seed: int = 5) -> World:
    w = World(seed, scene_id="test_street")
    w.add_activity_spots(spots)
    return w


def _routine_harness(npcs: list[tuple[str, Archetype, PersonaVector, tuple[RoutineStop, ...], tuple[float, float]]],
                     s1: Any = None, player: bool = False, seed: int = 5) -> TickHarness:
    w = _street(seed=seed)
    h = TickHarness(w, s1 or ReferenceSystem1(seed + 1), ReferenceSystem2(seed + 2), seed=seed,
                    player_id="player" if player else None)
    for nid, arch, persona, _stops, pos in npcs:
        h.add_npc(profile(nid, arch, pos, 0.0, persona=persona))
    if player:
        w.add_body("player", Archetype.PLAYER, (10.0, 19.0), -math.pi / 2, scripted=True)
    for nid, _a, _p, stops, _pos in npcs:
        h.load_routine(nid, stops)
    h.finalize()
    return h


def _stop(act: str, dwell: float = 4.0, beats: tuple[str, ...] = ()) -> RoutineStop:
    return RoutineStop(act, f"do the {act.replace('_', ' ')} thing", dwell, beats)


# ==========================================================================
# 1. types, canon, holdout isolation
# ==========================================================================
def test_types_routine_contracts() -> None:
    p = PersonaVector()
    assert (p.pace, p.linger) == (0.5, 0.5) and len(p.as_tuple()) == 4 and len(p.traits()) == 5
    assert len(p.full()) == 10 and p.motion() == (0.5, 0.5)
    with pytest.raises(ValueError):
        PersonaVector(pace=1.2)
    with pytest.raises(ValueError):
        ActivitySpot("x", "spaceport", (1.0, 1.0))
    with pytest.raises(ValueError):
        RoutineStop("porch_bench", "sit", 5.0, ("hail",))
    assert set(ROUTINE_INTENTS) <= set(LEGAL_INTENTS) and {"confront", "flee", "call_guards"} <= set(LEGAL_INTENTS)
    sp = ActivitySpot("porch", "porch_bench", (1.0, 2.0))
    assert sp.capacity == 2 and sp.sheltered is False and sp.social_density == 0.5 and sp.allowed_roles == ()


def test_bayview_promenade_is_a_clean_train_world() -> None:
    w = WORLDS[BV]
    assert w.split == "train" and BV in list_world_ids("train") and BV in TRAIN_WORLDS
    assert len(w.roster) >= 22 and len({c.card_id for c in w.roster}) == len(w.roster)
    assert {c.speech_style for c in w.roster} == set(SPEECH_STYLES)
    mundane = sum(c.stake_kind == "mundane" for c in w.roster) / len(w.roster)
    assert 0.55 <= mundane <= 0.65
    assert {f.short_tag for f in w.factions.values()} == {"patrol", "vendors", "residents_visitors"}
    paces = [c.pace for c in w.roster]
    lingers = [c.linger for c in w.roster]
    assert min(paces) <= 0.25 and max(paces) >= 0.85 and float(np.std(paces)) > 0.15
    assert min(lingers) <= 0.2 and max(lingers) >= 0.85 and float(np.std(lingers)) > 0.15
    mabel = w.card("bv_c_mabel")
    assert (mabel.pace, mabel.linger) == (0.2, 0.85) and mabel.persona.pace == 0.2
    assert [s.activity_type for s in mabel.routine] == ["porch_bench", "corner_shop", "home_doorway"]
    # zero forbidden-term collisions: own explicit list vs. canon text, and every routine / beat string
    own = norm_term(w.canon_text())
    for term in w.forbidden_out_of_canon_terms:
        assert not re.search(r"(?<![a-z0-9])" + re.escape(norm_term(term)) + r"(?![a-z0-9])", own), term
    for term in ("chits", "scrip", "warden", "airlock", "docks guild"):
        assert term in forbidden_terms_for(BV)


@pytest.mark.parametrize("world_id", list(WORLDS))
def test_every_card_in_every_world_has_a_grounded_routine(world_id: str) -> None:
    w = WORLDS[world_id]
    forb = forbidden_terms_for(world_id)
    assert len(w.activity_spots) >= 8 and set(w.beat_notes) == {"rain", "dusk_curfew", "police_cordon", "strike_march"}
    texts = list(w.beat_notes.values()) + list(w.beat_words.values()) + list(w.spot_nouns.values())
    for c in w.roster:
        assert 2 <= len(c.routine) <= 3, c.card_id
        assert 0.0 <= c.pace <= 1.0 and 0.0 <= c.linger <= 1.0
        assert (c.persona.pace, c.persona.linger) == (c.pace, c.linger)
        for st in c.routine:
            assert any(sp.activity_type == st.activity_type and sp.allows(c.archetype.value) for sp in w.activity_spots)
            texts.append(st.purpose)
    for t in texts:
        low = norm_term(t)
        assert not [f for f in forb if re.search(r"(?<![a-z0-9])" + re.escape(f) + r"(?![a-z0-9])", low)], t
    assert float(np.std([c.pace for c in w.roster])) > 0.1


def test_holdout_world_stays_isolated() -> None:
    assert list_world_ids("eval_holdout") == ("ashfall_waystation",) and "ashfall_waystation" not in TRAIN_WORLDS
    assert len(TRAIN_WORLDS) == 5 and resolve_worlds("train") == TRAIN_WORLDS
    assert {assign_canon_cast("random", [], np.random.default_rng(s)).world_id for s in range(60)} == set(TRAIN_WORLDS)
    worlds = {build_routine_episode(e, 3, ticks=10, max_npcs=6)[2].world_id for e in range(30)}
    assert worlds <= set(TRAIN_WORLDS) and BV in worlds
    held = {build_routine_episode(e, 3, ticks=10, max_npcs=6, world_split="eval_holdout")[2].world_id
            for e in range(3)}
    assert held == {"ashfall_waystation"}


def test_no_mixed_split_jsonl_left_in_data() -> None:
    assert not (ROOT / "data" / "s2_canon_dryrun.jsonl").exists()
    for path in (ROOT / "data").glob("*.jsonl"):
        splits = {json.loads(line).get("split") for line in path.read_text(encoding="utf-8").splitlines() if line}
        splits.discard(None)
        assert len(splits) <= 1, (path.name, splits)


# ==========================================================================
# 2. world: spots, occupancy, beats
# ==========================================================================
def test_spot_occupancy_never_stacks_and_beats_are_public() -> None:
    w = _street()
    spot = w.spots["porch_bench"]                    # capacity 2
    a = w.claim_spot("a", "porch_bench")
    b = w.claim_spot("b", "porch_bench")
    c = w.claim_spot("c", "porch_bench")             # full: no other porch -> squeezes onto the ring
    assert a[0] == b[0] == "porch_bench" and len({a[1], b[1], c[1]}) == 3
    assert w.spot_occupants("porch_bench") == ("a", "b", "c") and a[1] == spot.pos
    s1 = w.claim_spot("x", "shoreline_spot_w")
    s2 = w.claim_spot("y", "shoreline_spot_w")
    s3 = w.claim_spot("z", "shoreline_spot_w")
    s4 = w.claim_spot("q", "shoreline_spot_w")       # capacity 3: the 4th goes to the other shoreline spot
    assert {s1[0], s2[0], s3[0]} == {"shoreline_spot_w"} and s4[0] == "shoreline_spot_e"
    w.release_spot("a")
    assert w.claim_spot("d", "porch_bench")[1] == spot.pos  # the freed slot is reused
    ev = w.set_world_beat("rain", "a squall blows in")
    assert ev is not None and ev.kind == "beat_rain" and ev.note == "a squall blows in" and w.world_beat == "rain"
    assert w.set_world_beat("rain") is None and len(w.beat_log) == 1
    with pytest.raises(ValueError):
        w.set_world_beat("blizzard")


# ==========================================================================
# 3. routine scheduler
# ==========================================================================
def test_routine_visits_stops_in_order_and_dwell_scales_with_linger() -> None:
    stops = (_stop("porch_bench", 3.0), _stop("corner_shop", 3.0), _stop("bus_stop", 3.0))
    h = _routine_harness([("civilian_1", Archetype.CIVILIAN, PersonaVector(linger=0.9), stops, (4.0, 14.0)),
                          ("civilian_2", Archetype.CIVILIAN, PersonaVector(linger=0.15), stops, (4.6, 14.4))])
    h.run(1100)
    for nid, linger in (("civilian_1", 0.9), ("civilian_2", 0.15)):
        hist = h.routines.history(nid)
        arrived = [e["spot"] for e in hist if e["event"] == "arrive"]
        assert arrived[:3] == ["porch_bench", "corner_shop", "bus_stop"], (nid, arrived)
        done = [e["dwell_ticks"] for e in hist if e["event"] == "done"]
        assert done and all(d == dwell_ticks_for(3.0, linger) for d in done)
    assert dwell_ticks_for(3.0, 0.9) / dwell_ticks_for(3.0, 0.15) > 2.0
    assert h.get_active_agenda_line("civilian_1") != "none" and h.get_active_agenda_line("nobody") == "none"
    line = h.routines.get_active_agenda_line("civilian_2")
    assert re.match(r"^(walking to|hurrying to|ambling to|at|heading to|sheltering at) \S+: .+ \(next: .+\)$", line)


def test_world_beat_shift_pivots_exposed_npcs_with_zero_system2_calls() -> None:
    shore = (RoutineStop("shoreline_spot", "relax by the water", 60.0, ("rain", "dusk_curfew")),
             _stop("drink_kiosk", 5.0))
    porch = (RoutineStop("porch_bench", "watch the street", 60.0, ("dusk_curfew",)), _stop("home_doorway", 5.0))
    guard = (RoutineStop("dock_lookout", "scan the swimmers", 60.0, ("rain",)), _stop("checkpoint_bench", 5.0))
    h = _routine_harness([("civilian_1", Archetype.CIVILIAN, PersonaVector(), shore, (4.0, 3.5)),
                          ("civilian_2", Archetype.CIVILIAN, PersonaVector(), porch, (4.6, 14.8)),
                          ("guard_1", Archetype.GUARD, PersonaVector(), guard, (17.0, 4.0))])
    h.run(120)
    assert h.routines.performing("civilian_1") and h.routines.performing("civilian_2")
    h.world.set_world_beat("rain", "a squall blows in")
    h.run(150)
    st = h.routines.state("civilian_1")
    assert st.mode == "retreat" and st.retreat_reason == "beat:rain" and h.world.spots[st.spot_id].sheltered
    assert h.routines.state("civilian_2").mode == "routine"           # sheltered porch: stays put in rain
    assert h.routines.state("guard_1").mode == "retreat"               # exposed guard shelters from rain
    assert all(a.tier == 2 for a in h.agents.values()) and h.s2_call_log == []   # Tier-2 crowd: zero LLM calls
    spot = h.world.spots[st.spot_id]
    f0 = h.frames[120]["civilian_1"]
    d0 = math.dist((f0.x, f0.y), spot.pos)
    d1 = math.dist((h.frames[-1]["civilian_1"].x, h.frames[-1]["civilian_1"].y), spot.pos)
    assert d1 < d0 - 1.0
    h.world.set_world_beat("dusk_curfew", "closing time")
    h.run(5)
    assert h.routines.state("civilian_2").mode == "retreat"           # listed dusk_curfew -> home
    assert h.routines.state("civilian_2").spot_id.startswith("home_doorway")
    h.world.set_world_beat("calm")
    h.run(5)
    assert h.routines.state("civilian_1").mode == "routine"           # the weather cleared: routine resumes
    assert any(b["beat"] == "calm" for b in h.routines.beat_shifts)


def test_survival_and_crisis_override_routine_then_resume_or_retreat() -> None:
    stops = (RoutineStop("shade_shelter", "rest in the shade", 60.0), _stop("corner_shop", 5.0))
    h = _routine_harness([("civilian_1", Archetype.CIVILIAN, PersonaVector(), stops, (5.0, 7.5)),
                          ("civilian_2", Archetype.CIVILIAN, PersonaVector(), stops, (6.0, 7.0))])
    h.run(90)
    assert routine_kind(h.agents["civilian_1"].decision.activity.activity_id) in ("perform", "travel")
    h.world.spawn_hazard("fire", (5.4, 6.0), 0.8)
    h.run(2)
    for nid in ("civilian_1", "civilian_2"):
        dec = h.agents[nid].decision.activity
        assert dec.tier >= SalienceTier.CRISIS_SOCIAL and not dec.activity_id.startswith("routine:")
        assert h.routines.state(nid).suspended
    h.world.extinguish_hazard("fire")
    h.agents["civilian_2"].internal.stress = 0.0
    h.agents["civilian_1"].internal.last_spike_tick = h.world.tick + 10 ** 6   # keep civilian_1 shaken
    h.agents["civilian_1"].internal.stress = 0.9
    h.run(800)
    s1, s2 = h.routines.state("civilian_1"), h.routines.state("civilian_2")
    assert not s1.suspended and not s2.suspended
    assert s1.mode == "retreat" and s1.retreat_reason == "shaken:crisis" and s1.spot_id.startswith("home_doorway")
    assert s2.mode == "routine" and any(e["event"] == "resumed" for e in s2.history)


def test_apply_agenda_change_rewrites_live_routine() -> None:
    w = _street()
    rs = RoutineScheduler(w)
    stops = (_stop("drink_kiosk"), _stop("shoreline_spot"), _stop("home_doorway"))
    rs.load("c1", Archetype.CIVILIAN, stops, start_pos=(9.0, 12.0))
    assert rs.destination("c1") == "drink_kiosk"
    assert rs.apply_agenda_change("c1", "change_agenda", 10, (9.0, 12.0), target_spot="shade_shelter")
    assert rs.destination("c1") == "shade_shelter" and rs.state("c1").mode == "redirect"
    assert rs.apply_agenda_change("c1", "change_agenda", 11, (9.0, 12.0), avoid_activity="shoreline_spot")
    assert "shoreline_spot" in rs.state("c1").avoid
    assert rs.apply_agenda_change("c1", "retreat_home", 12, (9.0, 12.0))
    assert rs.destination("c1").startswith("home_doorway") and rs.state("c1").phase == "retreat"
    assert not rs.apply_agenda_change("c1", "teleport", 13, (9.0, 12.0))
    assert not rs.apply_agenda_change("ghost", "retreat_home", 13, (9.0, 12.0))
    ev = [e["event"] for e in rs.history("c1")]
    assert ev.count("agenda_change") == 3


def test_system2_warning_emits_agenda_intent_that_physically_redirects() -> None:
    stops = (RoutineStop("porch_bench", "watch the street", 60.0), _stop("corner_shop", 6.0))
    h = _routine_harness([("civilian_1", Archetype.CIVILIAN, PersonaVector(), stops, (4.6, 15.0))], player=True)
    h.run(60)
    affs = {a.action_type for a in h.agents["civilian_1"].affordances}
    assert {"retreat_home", "change_agenda"} & affs and ("perform_activity" in affs or "travel_to_spot" in affs)
    h.world.bodies["player"].x, h.world.bodies["player"].y = 6.0, 15.5
    h.say("player", "Heads up, rain is coming in. Best get home.", {"request": "go_home", "salience": 0.6},
          addressed_to="civilian_1")
    t0 = h.world.tick
    h.run(150)
    rec = [r for r in h.agenda_log if r["npc"] == "civilian_1"]
    assert rec and rec[0]["intent"] == "retreat_home" and rec[0]["applied"]
    assert rec[0]["before"] == "porch_bench" and rec[0]["after"].startswith("home_doorway")
    home = h.world.spots[rec[0]["after"]].pos
    f0, f1 = h.frames[t0]["civilian_1"], h.frames[-1]["civilian_1"]
    assert math.dist((f1.x, f1.y), home) < math.dist((f0.x, f0.y), home) - 1.0
    # routine intents bind to legal affordances like any other intent
    affs = h.agents["civilian_1"].affordances
    home_aff = next((a for a in affs if a.action_type in ("travel_to_spot", "perform_activity")), None)
    if home_aff is not None:
        pkt = IntentPacket("silent", home_aff.action_type, EscalationStage.ROUTINE_AMBIENT,
                           {"fear": 0.0, "trust": 0.5, "urgency": 0.1}, home_aff.target_id, home_aff.target_pos, None, 0)
        assert AffordanceFilter.validate_intent(pkt, affs) == (True, "ok")


# ==========================================================================
# 4. System 1 embodiment, encoder, no-world byte identity
# ==========================================================================
def _gait_run(card_id: str) -> dict[str, Any]:
    card = WORLDS[BV].card(card_id)
    stops = (RoutineStop("home_doorway", "start", 10.0), RoutineStop("shoreline_spot", "walk to the water", 10.0))
    h = _routine_harness([("civilian_1", Archetype.CIVILIAN, card.persona, stops, (2.6, 17.0))],
                         s1=HumanPriorSystem1(9))
    h.run(1200)
    return dict(routine_motion_stats(h)["civilian_1"], pauses=len(h.s1.linger_log))  # type: ignore[attr-defined]


def test_low_pace_elderly_moves_slower_and_dwells_longer_than_courier() -> None:
    assert pace_speed_factor(0.5) == 1.0 and pace_speed_factor(0.0) == pytest.approx(0.55)
    assert pace_speed_factor(1.0) == pytest.approx(1.25)
    slow, fast = _gait_run("bv_c_mabel"), _gait_run("bv_c_theo")
    assert slow["cruise_speed"] < 0.75 * fast["cruise_speed"], (slow["cruise_speed"], fast["cruise_speed"])
    # completed dwells at the same 10 s stop (a visit cut off by the end of the run is only a lower bound)
    slow_d, fast_d = float(np.mean(slow["dwells_ticks"])), float(np.mean(fast["dwells_ticks"]))
    assert slow_d > 1.5 * fast_d, (slow["dwells_ticks"], fast["dwells_ticks"])
    assert slow_d == dwell_ticks_for(10.0, 0.85) and fast_d == dwell_ticks_for(10.0, WORLDS[BV].card("bv_c_theo").linger)
    # low-pace / high-linger walkers also stop and look around mid-errand; the courier never does
    assert slow["pauses"] >= 1 and fast["pauses"] == 0


def test_no_world_prompts_stay_byte_identical_to_wp2() -> None:
    w = World(3)
    h = TickHarness(w, ReferenceSystem1(1), ReferenceSystem2(2), seed=3)
    h.add_npc(profile("guard_1", Archetype.GUARD, (5.0, 5.0), 0.0))
    h.finalize()
    h.run(5)
    b = h.format_blocks(h.agents["guard_1"])
    fmt = KVPrefixFormatter()
    assert b.L0_global == fmt.format_global() == fmt.format_global(lived=False)
    assert "LIVED IDENTITY" not in b.L0_global and "world_beat" not in b.L1_shared_scene
    assert "active_agenda" not in b.L3_private_tail and "routine_intents" not in b.L2_archetype
    assert b.L3_private_tail.startswith("[L3_PRIVATE_TAIL]\n{")
    assert "LIVED IDENTITY" in fmt.format_global(lived=True) and "I4 Bizarre" in fmt.format_global(lived=True)


def test_encoder_routine_block_is_nan_free_and_belief_only() -> None:
    assert (OBS_DIM, COND_DIM) == (111, 55) and OBS_LAYOUT["cond"].stop == OBS_DIM
    sl = COND_LAYOUT["routine"]
    assert (sl.start, sl.stop) == (52, 55)
    stops = (RoutineStop("porch_bench", "watch", 30.0), _stop("corner_shop"))
    h = _routine_harness([("civilian_1", Archetype.CIVILIAN, PersonaVector(pace=0.2, linger=0.85), stops, (4.6, 15.4))])
    w = h.world
    w.add_body("stranger", Archetype.CIVILIAN, (18.0, 2.0), 0.0, scripted=True)
    h.run(60)
    a = h.agents["civilian_1"]
    obs = h._s1_observation(a, w.tick)
    assert not contains_world_state(obs)
    enc = EgocentricObsEncoder().encode(obs)
    assert np.all(np.isfinite(enc.obs)) and enc.obs.shape == (OBS_DIM,) and enc.cond.shape == (COND_DIM,)
    assert enc.cond[sl].tolist() == pytest.approx([0.2, 0.85, 1.0])
    assert "stranger" not in a.view.entities                        # never perceived
    w.bodies["stranger"].x, w.bodies["stranger"].y = 15.0, 1.0       # moving it changes nothing
    enc2 = EgocentricObsEncoder().encode(h._s1_observation(a, w.tick))
    assert enc.obs.tobytes() == enc2.obs.tobytes()
    default = EgocentricObsEncoder().encode(dataclasses.replace(obs, profile=dataclasses.replace(
        obs.profile, persona=PersonaVector())))
    assert default.cond[sl].tolist()[:2] == [0.5, 0.5]


# ==========================================================================
# 5. KV prefix invariance: 25 NPCs x 6 worlds, world_beat in L1, active_agenda in L3
# ==========================================================================
@pytest.mark.parametrize("world_id", list(WORLDS))
def test_kv_prefix_identical_across_25_npcs_in_every_world(world_id: str) -> None:
    sc = LivingNeighborhoodRoutine(world_id=world_id, canon_split=WORLDS[world_id].split, crowd=25, audit=False)
    h = sc.setup()
    h.run(45)
    h.world.set_world_beat("rain", WORLDS[world_id].beat_notes["rain"])
    h.run(15)
    assert len(h.agents) == 25 and len(h.routines.npc_ids()) == 25
    blocks = {nid: h.format_blocks(a) for nid, a in h.agents.items()}
    fmt = KVPrefixFormatter
    assert len({fmt.block_hash(b.L0_global) for b in blocks.values()}) == 1
    assert len({fmt.block_hash(b.L1_shared_scene) for b in blocks.values()}) == 1
    for arch in (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN):
        assert len({fmt.block_hash(blocks[n].L2_archetype) for n, a in h.agents.items() if a.archetype is arch}) == 1
    assert len({fmt.block_hash(b.L3_private_tail) for b in blocks.values()}) == 25
    any_b = next(iter(blocks.values()))
    assert "LIVED IDENTITY" in any_b.L0_global and "world_beat: rain" in any_b.L1_shared_scene
    assert "routine_intents: travel_to_spot perform_activity retreat_home change_agenda" in any_b.L2_archetype
    for nid, b in blocks.items():
        line = next(x for x in b.L3_private_tail.splitlines() if x.startswith("active_agenda: "))
        assert line == f"active_agenda: {h.get_active_agenda_line(nid)}" and line != "active_agenda: none"
        prefix = b.L0_global + b.L1_shared_scene + b.L2_archetype
        assert h.routines.state(nid).purpose not in prefix and h.canon.card(nid).name not in prefix
    assert h.kv_audit.leak_violations == 0 and h.kv_audit.l0_l1_match_rate == 1.0


# ==========================================================================
# 6. Scenario 8 and its replay
# ==========================================================================
@pytest.fixture(scope="module")
def living_bayview() -> tuple[LivingNeighborhoodRoutine, Any, dict[str, Any]]:
    sc = LivingNeighborhoodRoutine(world_id=BV, s1_factory=lambda s: HumanPriorSystem1(s))
    rec = ReplayRecorder("scenario 8 test")
    res = sc.run(attach=rec.attach)
    return sc, res, rec.to_trace(sc.harness)


def test_scenario8_living_neighborhood_passes_every_gate(living_bayview) -> None:
    sc, res, _trace = living_bayview
    assert res.number == 8 and res.scenario == "living_neighborhood_routine"
    failed = [(g.name, g.measured) for g in res.gates if not g.passed]
    assert not failed, failed
    m = res.metrics
    assert m["slow_cruise_mps"] < 0.75 * m["fast_cruise_mps"] and m["linger_dwell_s"] > 1.5 * m["hurry_dwell_s"]
    assert m["beat"] == "rain" and set(m["exposed_at_beat"]) <= set(m["pivoted"]) and m["tier2_s2_calls"] == 0
    intents = {a["intent"] for a in m["agenda_mutations"] if a["applied"]}
    assert intents == {"retreat_home", "change_agenda"}
    assert sc.canon is not None and sc.canon.card("civilian_01").card_id == "bv_c_mabel"
    assert len(sc.ctx["cast"]) == len(LIVING_CAST)


def test_scenario8_generic_spots_without_a_world() -> None:
    sc = LivingNeighborhoodRoutine(s1_factory=lambda s: HumanPriorSystem1(s), beat="dusk_curfew")
    res = sc.run()
    assert sc.canon is None and res.metrics["world"] == "generic" and res.metrics["beat"] == "dusk_curfew"
    failed = [(g.name, g.measured) for g in res.gates if not g.passed]
    assert not failed, failed
    b = sc.harness.format_blocks(sc.harness.agents["civilian_01"])
    assert "world_beat: dusk_curfew" in b.L1_shared_scene and "active_agenda: " in b.L3_private_tail


def test_scenario8_replay_html_is_self_contained(living_bayview, tmp_path: Path) -> None:
    _sc, _res, trace = living_bayview
    assert len(trace["spots"]) == len(BAYVIEW_SPOTS) and any(s["sheltered"] for s in trace["spots"])
    assert [b["beat"] for b in trace["beats"]] == ["calm", "rain"] and trace["agendas"] and trace["agenda_events"]
    path = export_replay_html(trace, tmp_path / "s8.html")
    text = path.read_text(encoding="utf-8")
    assert "http://" not in text and "https://" not in text and "<script src" not in text
    assert "world_beat" in text and "activity spots" in text and "Selected NPC" in text
    assert "bayview_promenade" in text


# ==========================================================================
# 7. data_gen routine episodes
# ==========================================================================
def test_routine_episodes_share_the_npz_schema_and_audit(tmp_path: Path) -> None:
    eps = [e for e in range(40) if is_routine_episode(e, 4, 0.2)]
    assert 0 < len(eps) < 40
    crisis = next(e for e in range(40) if not is_routine_episode(e, 4, 0.2))
    a = run_episode(crisis, 4, ticks=30, routine_ratio=0.2)
    b = run_episode(crisis, 4, ticks=30, routine_ratio=0.0)
    for k in a.arrays:
        assert np.array_equal(a.arrays[k], b.arrays[k]), k          # crisis episodes are untouched by the ratio
    out = tmp_path / "s1_routine.npz"
    code = data_gen_main(["--episodes", "6", "--ticks", "90", "--seed", "4", "--routine-ratio", "0.5", "--out", str(out),
                          "--stride", "2"])
    assert code == 0
    data = np.load(out)
    assert data["obs"].shape[1] == OBS_DIM and data["cond"].shape[1] == COND_DIM
    assert all(np.all(np.isfinite(data[k])) for k in data.files if data[k].dtype.kind == "f")
    audit = json.loads(out.with_name("s1_routine_audit.json").read_text())
    r = audit["routine"]
    assert audit["obs_dim"] == OBS_DIM and r["episodes"] >= 1 and 0.0 < r["calm_routine_frame_frac"] <= 1.0
    assert r["cruise_mps_low_pace"] is not None and r["cruise_mps_high_pace"] is not None
    assert r["cruise_mps_low_pace"] < r["cruise_mps_high_pace"]
    assert set(audit["canon"]["worlds"]) <= set(TRAIN_WORLDS)


def test_generate_dataset_routine_ratio_mixes_calm_episodes() -> None:
    arrays, audit = generate_dataset(5, seed=4, ticks=150, max_npcs=8, routine_ratio=0.2, stride=3)
    perf = arrays["cond"][:, COND_LAYOUT["routine"]]
    assert audit["routine"]["episodes"] == sum(is_routine_episode(e, 4, 0.2) for e in range(5)) >= 1
    assert np.any(perf[:, 2] == 1.0) and np.all((perf >= 0.0) & (perf <= 1.0))
    assert audit["nan_free"]


# ==========================================================================
# 8. System 2: lived identity, check 10, routine rows, probes, pairs
# ==========================================================================
def test_teacher_l0_carries_lived_identity_rules() -> None:
    for canon in (True, False):
        l0 = TeacherPromptFormatter(canon=canon).format_global()
        assert "LIVED IDENTITY" in l0 and "I1 You ARE this person" in l0 and "first-person" in l0
        assert "not an actor, assistant" in l0 and "passer-by" in l0 and "Never break character" in l0
        assert ("A1 active_agenda" in l0) == canon
    assert TeacherPromptFormatter(canon=True).format_global().startswith("[L0_GLOBAL npc-bench/wp25-teacher]")
    assert REASON_CATEGORY["meta_or_actor_leak"] == 10


@pytest.fixture(scope="module")
def routine_snaps() -> list[Any]:
    return sample_snapshots(per_regime=0, regimes=[], worlds=[BV, "saltmere_wharf"], routine_snapshots=6,
                            routine_pairs=2, probe_rate=0.3)


def test_check10_rejects_meta_actor_and_tic_spam(routine_snaps) -> None:
    snap = next(s for s in routine_snaps if s.routine_pattern == "walk_up" and s.pair_kind is None)
    aff = next(a for a in snap.affordances if a.speech_allowed)

    def cand(say: Any, reasoning: str = "I just want to get on with my day.") -> str:
        return json.dumps({"reasoning": reasoning, "mode": "speak" if say else "silent", "intent": aff.action_type,
                           "stance": {"fear": 0.1, "trust": 0.4, "urgency": 0.3, "aggression": 0.1},
                           "target_id": aff.target_id, "say": say})

    name = snap.canon.name.split()[0]
    bad = [(cand("Can't stop, I'm late.", f"As {name}, I should brush them off."), "third-person"),
           (cand("Can't stop, I'm late.", "The character should stay curt here."), "third-person"),
           (cand("Can't stop, I'm late.", "Given my persona and voice rules, deflect."), "persona"),
           (cand("Can't stop, I'm late.", "My stress is high so I snap."), "stress"),
           (cand("Can't stop, I'm late.", "trust 0.4, so keep it short."), "0.4"),
           (cand("Are you a player? Go away.", "I'm busy."), "player"),
           (cand("I'm just an NPC, leave me be.", "I'm busy."), "npc"),
           (cand("Can't stop, I'm late.", "The player wants a quest, ignore the affordance."), "player")]
    for raw, hint in bad:
        r = validate_s2_sample(raw, snap, replay=False)
        assert r.reason == "meta_or_actor_leak" and r.category == 10, (hint, r)
    ok = validate_s2_sample(cand("Losing my patience. Ask someone else."), snap, replay=False)
    assert ok.reason != "meta_or_actor_leak", ok
    chain = dataclasses.replace(snap, chain_id="ch-test", history=[{"tick": 1, "intent": "converse", "mode": "speak",
                                                                    "say": "Look, I— not now."}])
    sample = json.loads(cand("Look, I— go ask someone else."))
    assert "same opening filler" in (meta_or_actor_leak(sample, chain) or "")
    assert meta_or_actor_leak(json.loads(cand("Fine. Go ask someone else.")), chain) is None
    assert meta_or_actor_leak(sample, snap) is None                    # outside a chain repetition is fine


def test_routine_snapshots_patterns_probes_and_pairs(routine_snaps) -> None:
    pats = {s.routine_pattern for s in routine_snaps}
    assert {"walk_up", "story", "agenda", "probe"} <= pats
    assert {s.canon.world_id for s in routine_snaps} <= {BV, "saltmere_wharf"}
    for s in routine_snaps:
        assert s.active_agenda not in (None, "none") and s.world_beat is not None
        assert s.prompt.L3_private_tail.count("active_agenda: ") == 1
    story = [s for s in routine_snaps if s.routine_pattern == "story"]
    assert story and all(s.world_beat != "calm" for s in story)
    pairs: dict[str, list[Any]] = {}
    for s in routine_snaps:
        if s.pair_kind == "routine":
            pairs.setdefault(s.contrastive_group_id, []).append(s)
    assert len(pairs) == 2
    t = MockTeacher(0)
    for a, b in pairs.values():
        assert a.prompt.L0_global == b.prompt.L0_global and a.prompt.L2_archetype == b.prompt.L2_archetype
        assert a.beliefs is b.beliefs and a.affordances == b.affordances
        kind = a.pair_role.split(":")[0]
        if kind == "agenda":
            assert a.prompt.L1_shared_scene == b.prompt.L1_shared_scene and a.active_agenda != b.active_agenda
            da = [x for x in a.prompt.L3_private_tail.splitlines() if x not in b.prompt.L3_private_tail.splitlines()]
            assert len(da) == 1 and da[0].startswith("active_agenda: ")
        else:
            assert a.prompt.L3_private_tail == b.prompt.L3_private_tail and a.world_beat != b.world_beat
            da = [x for x in a.prompt.L1_shared_scene.splitlines() if x not in b.prompt.L1_shared_scene.splitlines()]
            assert len(da) == 1 and da[0].startswith("world_beat: ")
        ca, cb = json.loads(t.generate(a, 5)[0]), json.loads(t.generate(b, 5)[0])
        assert (ca["intent"], ca["say"]) != (cb["intent"], cb["say"])
    with pytest.raises(ValueError):
        make_routine_twin(next(iter(pairs.values()))[0], "weather")


def test_mock_pipeline_routine_rows_validate_and_never_leak_holdout() -> None:
    res = run_pipeline(MockTeacher(0), per_regime=1, candidates=5, seed=0, regimes=["busy_npc_bark_discipline"],
                       worlds=resolve_worlds("train"), routine_snapshots=6, routine_pairs=1, probe_rate=0.08)
    rows = res.rows
    assert rows and all(r["world_id"] in TRAIN_WORLDS and r["split"] == "train" for r in rows)
    assert not any("ashfall" in json.dumps(r) for r in rows)
    rr = res.report["routine"]
    assert rr["rows"] >= 6 and rr["probe_rows"] >= 1 and rr["routine_pairs"] == 1
    assert rr["agenda_mutation_rows"] >= 1 and rr["agenda_replay_validated"] == rr["agenda_mutation_rows"]
    for r in rows:
        if r["completion"]["intent"] in ("retreat_home", "change_agenda"):
            ag = r["replay"]["agenda"]
            assert ag["applied"] and (ag["dest_after"] != ag["dest_before"] or ag["closing_m"] > 0.3)
        if r.get("routine_pattern"):
            reasoning = r["completion"]["reasoning"]
            assert re.search(r"\b(I|I'm|I'll|I've|I'd|me|my)\b", reasoning), reasoning
            assert meta_or_actor_leak(r["completion"], next(s for s in res.snapshots if s.snapshot_id == r["id"])) is None
        if r.get("routine_pattern") == "probe" and r["completion"]["say"]:
            say = r["completion"]["say"].lower()
            assert not re.search(r"\b(quest|npc|ai|game|player|help you)\b", say), say
    assert any(x["reason"] == "meta_or_actor_leak" for x in res.rejections)    # the adversaries are caught


def test_pipeline_cli_mock_routine_dry_run(tmp_path: Path) -> None:
    out = tmp_path / "s2_wp26.jsonl"
    code = pipeline_main(["--mode", "mock", "--count", "18", "--worlds", "train", "--contrastive-pairs",
                          "--multiturn-ratio", "0.2", "--routine-ratio", "0.30", "--inspect", "--no-replay",
                          "--out", str(out)])
    assert code == 0
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert rows and {r["split"] for r in rows} == {"train"}
    assert any(r.get("routine_pattern") for r in rows) and any(r.get("world_id") == BV for r in rows)
    text = (tmp_path / "s2_wp26_inspect.txt").read_text(encoding="utf-8")
    assert "AMBIENT / ROUTINE & PROACTIVE STORY ROWS" in text and "ROUTINE CONTRASTIVE PAIRS" in text
    report = json.loads((tmp_path / "s2_wp26_report.json").read_text())
    assert report["routine"]["rows"] >= 1 and "ashfall_waystation" not in report["worlds"]

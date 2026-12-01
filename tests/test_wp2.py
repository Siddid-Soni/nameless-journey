"""Unit and integration tests for npc-bench Work Package 2.

Covers the egocentric observation encoder, the human-prior System-1 expert,
the trajectory factory, the anti-chatbot System-2 data pipeline, the HTML5
replay exporter and the run_bench stress / replay additions.
"""
from __future__ import annotations

import ast
import dataclasses
import http.server
import json
import math
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from npc_bench.data_gen import (
    CHUNK_LEN,
    RecordingSystem1,
    generate_dataset,
    sample_latency_ms,
    save_npz,
)
from npc_bench.human_priors import (
    MAX_DV_PER_TICK,
    MAX_HEAD_RATE,
    STARTLE_WINDOWS_MS,
    URGENT_LIMITS,
    HumanPriorSystem1,
    limit_velocity,
)
from npc_bench.interfaces import BaseSystem1Policy, System1Observation, contains_world_state
from npc_bench.metrics import gaze_lead_events
from npc_bench.obs_encoder import (
    ACTION_DIM,
    BASE_OBS_DIM,
    COND_DIM,
    COND_LAYOUT,
    OBS_DIM,
    OBS_LAYOUT,
    EgocentricObsEncoder,
    decode_action,
    encode_action,
    staleness_pe,
)
from npc_bench.reference_agents import ReferenceSystem1, ReferenceSystem2
from npc_bench.s2_data_pipeline import (
    REASON_CATEGORY,
    DecisionSnapshot,
    MockTeacher,
    OpenAICompatibleTeacher,
    SceneDedupLedger,
    TeacherPromptFormatter,
    fork_harness,
    export,
    parse_sample,
    run_pipeline,
    sample_snapshots,
    validate_s2_sample,
)
from npc_bench.scenarios import (
    ALL_SCENARIOS,
    AmbushMidSentence,
    MarketPanic25NPCs,
    profile,
    run_all,
)
from npc_bench.scheduler import TickHarness
from npc_bench.types import (
    DT,
    MISC_ACTIONS,
    MS_PER_TICK,
    Archetype,
    HabitSpec,
    InterruptEvent,
    MotorAction,
    PersonaVector,
    angle_diff,
)
from npc_bench.viz import ReplayRecorder, export_replay_html, render_replay_html
from npc_bench.world import World

PKG = Path(__file__).resolve().parents[1] / "npc_bench"


# ==========================================================================
# helpers
# ==========================================================================
class Probe(BaseSystem1Policy):
    """Records (observation, action) pairs of a wrapped policy."""

    def __init__(self, inner: BaseSystem1Policy) -> None:
        super().__init__()
        self.inner = inner
        self.pairs: list[tuple[System1Observation, MotorAction]] = []

    def step(self, obs: System1Observation) -> MotorAction:
        act = self.inner.step(obs)
        self.pairs.append((obs, act))
        return act


def _speaking_affordance(snap: DecisionSnapshot, kinds: tuple[str, ...] = ("converse", "turn_to_face", "warn",
                                                                            "back_away", "greet")):
    for k in kinds:
        for a in snap.affordances:
            if a.action_type == k and a.speech_allowed:
                return a
    return next((a for a in snap.affordances if a.speech_allowed), None)


def _candidate(aff, say, mode="speak", fear=0.1, trust=0.4, urgency=0.2, reasoning="nothing unusual",
               **extra: Any) -> str:
    d = {"reasoning": reasoning, "mode": mode, "intent": aff.action_type,
         "stance": {"fear": fear, "trust": trust, "urgency": urgency}, "target_id": aff.target_id,
         "say": say if mode == "speak" else None}
    d.update(extra)
    return json.dumps(d)


# ==========================================================================
# 1. Egocentric observation encoder
# ==========================================================================
def test_encoder_dimensions_and_layout_are_consistent() -> None:
    assert OBS_DIM == BASE_OBS_DIM + COND_DIM
    assert BASE_OBS_DIM == 16 + 6 + 18 + 16
    assert COND_LAYOUT["staleness_pe"].stop - COND_LAYOUT["staleness_pe"].start == 8
    assert COND_LAYOUT["traits"].stop - COND_LAYOUT["traits"].start == 5
    assert ACTION_DIM == 2 + 2 + len(MISC_ACTIONS) + 2
    spans = sorted((s.start, s.stop) for s in OBS_LAYOUT.values())
    assert spans[0][0] == 0 and spans[-1][1] == OBS_DIM
    assert all(a[1] == b[0] for a, b in zip(spans, spans[1:]))


@pytest.fixture(scope="module")
def market_observations() -> list[System1Observation]:
    sc = MarketPanic25NPCs()
    h = sc.setup()
    h.run(100)  # past the theft: crisis, broadcasts, LKPs and intents are all populated
    return [h._s1_observation(h.agents[aid], h.world.tick - 1) for aid in sorted(h.agents)]


def test_encoder_batch_shapes_ranges_and_nan_free(market_observations) -> None:
    enc = EgocentricObsEncoder().encode_batch(market_observations)
    n = len(market_observations)
    assert n == 25
    assert enc.obs.shape == (n, OBS_DIM) and enc.obs.dtype == np.float32
    assert enc.cond.shape == (n, COND_DIM) and enc.cond.dtype == np.float32
    assert np.all(np.isfinite(enc.obs)) and np.all(np.isfinite(enc.cond))
    assert np.array_equal(enc.obs[:, OBS_LAYOUT["cond"]], enc.cond)
    geo = enc.obs[:, OBS_LAYOUT["geometry"]]
    assert geo.min() >= 0.0 and geo.max() <= 1.0 and geo.min() < 1.0  # something is within 5 m of someone
    # one-hot blocks are exactly one-hot
    arch = enc.cond[:, COND_LAYOUT["archetype"]]
    assert np.all(arch.sum(axis=1) == 1.0)
    intent = enc.cond[:, COND_LAYOUT["intent"]]
    assert np.all(intent.sum(axis=1) == 1.0)
    # crisis is live: some NPCs see a broadcast and hold an LKP
    assert enc.cond[:, COND_LAYOUT["broadcast"].start].max() == 1.0
    assert enc.obs[:, OBS_LAYOUT["beliefs"].start + 7].max() == 1.0


def test_encoder_single_matches_batch_row(market_observations) -> None:
    batch = EgocentricObsEncoder().encode_batch(market_observations)
    for i in (0, 7, 24):
        single = EgocentricObsEncoder().encode(market_observations[i])
        assert np.array_equal(single.obs, batch.obs[i])
        assert np.array_equal(single.cond, batch.cond[i])


def test_encoder_rejects_world_state() -> None:
    with pytest.raises(TypeError):
        EgocentricObsEncoder().encode_batch([World(1)])  # type: ignore[list-item]
    assert not contains_world_state(EgocentricObsEncoder())


def test_staleness_positional_encoding() -> None:
    pe0 = staleness_pe(0.0)
    assert pe0.shape == (8,)
    assert np.allclose(pe0, [0, 1, 0, 1, 0, 1, 0, 1])
    assert np.array_equal(staleness_pe(math.inf), staleness_pe(1500.0))
    assert np.array_equal(staleness_pe(9000.0), staleness_pe(1500.0))
    a, b, c = staleness_pe(0.0), staleness_pe(500.0), staleness_pe(1000.0)
    assert not np.allclose(a, b) and not np.allclose(b, c)
    assert np.all(np.abs(staleness_pe(733.0)) <= 1.0)


def test_action_encode_decode_round_trip() -> None:
    rng = np.random.default_rng(5)
    for i in range(300):
        heading = float(rng.uniform(-math.pi, math.pi))
        misc = MISC_ACTIONS[i % len(MISC_ACTIONS)]
        interrupt = InterruptEvent("x", None, 3, float(rng.uniform(0, 1))) if i % 3 == 0 else None
        a = MotorAction(float(rng.uniform(-3.8, 3.8)), float(rng.uniform(-3.8, 3.8)),
                        float(rng.uniform(-math.pi, math.pi)), misc, interrupt)  # type: ignore[arg-type]
        vec = encode_action(a, heading)
        assert vec.shape == (ACTION_DIM,) and vec.dtype == np.float32
        b = decode_action(vec, heading)
        assert abs(a.vx - b.vx) < 1e-5 and abs(a.vy - b.vy) < 1e-5
        assert abs(angle_diff(a.facing_rad, b.facing_rad)) < 1e-5
        assert a.misc_action == b.misc_action
        assert (a.interrupt_triggered is None) == (b.interrupt_triggered is None)
        if a.interrupt_triggered is not None:
            assert abs(a.interrupt_triggered.urgency - b.interrupt_triggered.urgency) < 1e-6
    with pytest.raises(ValueError):
        decode_action(np.zeros(ACTION_DIM - 1))


def _occlusion_run(hidden_pos: tuple[float, float]) -> tuple[np.ndarray, np.ndarray, list[str], TickHarness]:
    w = World(17, scene_id="occlusion")
    w.add_obstacle("long_wall", 9.6, 0.5, 10.0, 19.5)
    h = TickHarness(w, RecordingSystem1(HumanPriorSystem1(4)), ReferenceSystem2(5), seed=17)
    h.add_npc(profile("guard", Archetype.GUARD, (5.0, 10.0), math.pi,
                      habits=[HabitSpec("stand_guard", 0.8, (5.0, 10.0), math.pi)]))
    h.add_npc(profile("walker", Archetype.CIVILIAN, (6.5, 6.0), 0.0, habits=[HabitSpec("wander", 0.5, (6.5, 6.0),
                                                                                         None, 1.5)]))
    h.add_npc(profile("seller", Archetype.MERCHANT, (3.0, 14.0), 0.0,
                      habits=[HabitSpec("rest", 0.7, (3.0, 14.0), 0.0)]))
    w.add_body("hidden", Archetype.HOSTILE, hidden_pos, 0.0, scripted=True)
    h.run(120)
    rec: RecordingSystem1 = h.s1  # type: ignore[assignment]
    fps = [h.agents[a].beliefs.fingerprint() for a in sorted(h.agents)]
    return np.stack(rec.obs_rows), np.stack(rec.cond_rows), fps, h


def test_epistemic_isolation_occluded_entity_moves_bitwise_identical() -> None:
    obs_a, cond_a, fp_a, h_a = _occlusion_run((15.0, 4.0))
    obs_b, cond_b, fp_b, h_b = _occlusion_run((17.5, 15.5))
    assert h_a.world.bodies["hidden"].pos != h_b.world.bodies["hidden"].pos
    assert all(not h_a.agents[a].beliefs.knows_about("hidden") for a in h_a.agents)
    assert obs_a.shape == obs_b.shape == (120 * 3, OBS_DIM)
    assert np.array_equal(obs_a, obs_b)
    assert np.array_equal(cond_a, cond_b)
    assert fp_a == fp_b
    assert not contains_world_state(h_a.s1)


def test_epistemic_isolation_visible_entity_does_change_obs() -> None:
    obs_a, _, _, _ = _occlusion_run((7.0, 10.0))     # same side of the wall as the NPCs: perceivable
    obs_b, _, _, _ = _occlusion_run((15.0, 4.0))
    assert not np.array_equal(obs_a, obs_b)


@pytest.mark.parametrize("module", ["obs_encoder.py", "human_priors.py"])
def test_wall_modules_never_import_world_or_engine(module: str) -> None:
    tree = ast.parse((PKG / module).read_text(encoding="utf-8"))
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            assert mod.split(".")[-1] not in ("world", "scheduler"), f"{module} imports {mod}"
            assert all(alias.name not in ("World", "Body", "Prop", "Obstacle") for alias in node.names)
        if isinstance(node, ast.Name):
            assert node.id not in ("World", "TickHarness"), f"{module} references {node.id}"


# ==========================================================================
# 2. HumanPriorSystem1
# ==========================================================================
def test_limit_velocity_never_snaps() -> None:
    v = (3.0, 0.0)
    target = (-3.0, 0.0)  # a full 180-degree reversal
    trace = [v]
    for _ in range(90):
        v = limit_velocity(v, target, URGENT_LIMITS, 3.6)
        trace.append(v)
    for a, b in zip(trace, trace[1:]):
        assert math.hypot(b[0] - a[0], b[1] - a[1]) <= URGENT_LIMITS.max_dv_per_tick + 1e-9
    assert trace[-1][0] < -2.9  # but it does get there


@pytest.fixture(scope="module")
def market_probe() -> tuple[Probe, Probe]:
    out = []
    for inner in (HumanPriorSystem1, ReferenceSystem1):
        sc = MarketPanic25NPCs(s1_factory=lambda s, c=inner: Probe(c(s)))
        sc.run()
        out.append(sc.harness.s1)
    return out[0], out[1]  # type: ignore[return-value]


def test_biomechanical_caps_no_velocity_or_turn_teleport(market_probe) -> None:
    human, reference = market_probe
    dvs, turns = [], []
    for obs, act in human.pairs:
        dvs.append(math.hypot(act.vx - obs.self_vel[0], act.vy - obs.self_vel[1]))
        turns.append(abs(angle_diff(act.facing_rad, obs.self_facing)))
    assert max(dvs) <= MAX_DV_PER_TICK + 1e-9
    assert max(turns) <= MAX_HEAD_RATE * DT + 1e-9
    non_reflex = [d for (o, a), d in zip(human.pairs, dvs) if a.misc_action != "dodge"]
    assert max(non_reflex) <= URGENT_LIMITS.max_dv_per_tick + 1e-9
    # the WP1 reference controller does teleport its commanded velocity (the test is meaningful)
    ref_dv = max(math.hypot(a.vx - o.self_vel[0], a.vy - o.self_vel[1]) for o, a in reference.pairs)
    assert ref_dv > 3.0 * MAX_DV_PER_TICK


def _startle_harness(seed: int) -> TickHarness:
    w = World(seed, scene_id="plaza")
    h = TickHarness(w, Probe(HumanPriorSystem1(seed)), ReferenceSystem2(seed + 1), seed=seed)
    h.add_npc(profile("guard", Archetype.GUARD, (6.0, 10.0), math.pi,
                      habits=[HabitSpec("stand_guard", 0.8, (6.0, 10.0), math.pi)],
                      persona=PersonaVector(bravery=0.8)))
    h.add_npc(profile("merchant", Archetype.MERCHANT, (10.0, 6.0), -math.pi / 2,
                      habits=[HabitSpec("rest", 0.6, (10.0, 6.0), -math.pi / 2)]))
    h.add_npc(profile("civ_a", Archetype.CIVILIAN, (14.0, 10.0), 0.0,
                      habits=[HabitSpec("rest", 0.6, (14.0, 10.0), 0.0)], persona=PersonaVector(bravery=0.3)))
    h.add_npc(profile("civ_b", Archetype.CIVILIAN, (10.0, 14.0), math.pi / 2,
                      habits=[HabitSpec("rest", 0.6, (10.0, 14.0), math.pi / 2)], persona=PersonaVector(bravery=0.6)))
    w.add_body("crier", Archetype.PLAYER, (10.0, 10.0), 0.0, scripted=True)

    def hook(hh: TickHarness, t: int) -> None:
        if t == 30:
            hh.say("crier", "Help! Fire!", {"alarm": True, "salience": 0.9}, loud=True)
    h.pre_tick_hooks.append(hook)
    return h


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_startle_pause_windows_freeze_and_head_whip(seed: int) -> None:
    h = _startle_harness(seed)
    h.run(60)
    probe: Probe = h.s1  # type: ignore[assignment]
    pol: HumanPriorSystem1 = probe.inner  # type: ignore[assignment]
    log = {e["npc"]: e for e in pol.startle_log if e["tick"] == 30}
    assert set(log) == {"guard", "merchant", "civ_a", "civ_b"}
    for npc, e in log.items():
        lo, hi = STARTLE_WINDOWS_MS[Archetype(e["archetype"])]
        assert lo - 1e-6 <= e["pause_ms"] <= hi + 1e-6, (npc, e)
        n = int(round(e["pause_ms"] / MS_PER_TICK))
        acts = [(o, a) for o, a in probe.pairs if o.npc_id == npc and 30 <= o.tick < 30 + n]
        assert len(acts) == n
        assert all(math.hypot(a.vx, a.vy) <= math.hypot(*o.self_vel) + 1e-9 for o, a in acts)  # body freezes
        stim = (10.0, 10.0)
        err = [abs(angle_diff(math.atan2(stim[1] - o.self_pos[1], stim[0] - o.self_pos[0]), a.facing_rad))
               for o, a in acts]
        assert err[-1] < err[0] - 0.5  # head whips toward the sound during the pause
    assert log["guard"]["pause_ms"] <= 200.0 + 1e-6 and log["civ_a"]["pause_ms"] >= 200.0 - 1e-6


def _walk_harness(policy: BaseSystem1Policy) -> TickHarness:
    w = World(9, scene_id="lane")
    h = TickHarness(w, policy, ReferenceSystem2(9), seed=9)
    h.add_npc(profile("walker", Archetype.CIVILIAN, (6.0, 10.0), 0.0,
                      habits=[HabitSpec("rest", 0.6, (1.5, 10.0), math.pi)]))
    h.run(60)
    return h


def _first(seq, pred):
    return next(i for i, x in enumerate(seq) if pred(x))


def test_gaze_leads_body_by_150_to_300_ms_plus_turn() -> None:
    leads = {}
    for name, pol in (("human", HumanPriorSystem1(2)), ("reference", ReferenceSystem1(2))):
        h = _walk_harness(pol)
        recs = [f["walker"] for f in h.frames]
        t_face = _first(recs, lambda r: abs(angle_diff(r.facing, math.pi)) < math.radians(30))
        t_body = _first(recs, lambda r: math.hypot(r.vx, r.vy) > 0.3 and
                        abs(angle_diff(math.atan2(r.vy, r.vx), math.pi)) < math.radians(30))
        leads[name] = (t_body - t_face) * MS_PER_TICK
        if name == "human":
            assert t_body < 30  # still sets off within a second
            commits = [g["lead_ms"] for g in pol.gaze_log]
            assert commits and all(150.0 - 1e-6 <= c <= 300.0 + 1e-6 for c in commits)
            vx = [r.vx for r in recs]
            vy = [r.vy for r in recs]
            assert gaze_lead_events(vx, vy, [r.facing for r in recs])[0] >= 150.0
    assert leads["human"] >= 150.0
    assert leads["reference"] < leads["human"] - 100.0


def _report_run(seed: int) -> tuple[float, float, HumanPriorSystem1]:
    w = World(seed, scene_id="yard")
    pol = HumanPriorSystem1(seed)
    h = TickHarness(w, pol, ReferenceSystem2(seed + 1), seed=seed)
    h.add_npc(profile("guard", Archetype.GUARD, (3.0, 10.0), 0.0,
                      habits=[HabitSpec("stand_guard", 0.8, (3.0, 10.0), 0.0)],
                      persona=PersonaVector(bravery=0.6, caution=0.6)))
    w.add_body("reporter", Archetype.CIVILIAN, (4.5, 11.0), 0.0, scripted=True)
    lkp = (15.0, 10.0)

    def hook(hh: TickHarness, t: int) -> None:
        if t == 5:
            hh.world.emit_sound("reporter", "shout", hh.world.bodies["reporter"].pos, {
                "text": "Thief! He went east!", "tags": {"alarm": True}, "speaker_role": "civilian",
                "report": {"subject_id": "thief", "crime": "steal", "lkp": lkp, "lkp_tick": 5}})
    h.pre_tick_hooks.append(hook)
    h.run(150)
    start = (3.0, 10.0)
    ux, uy = lkp[0] - start[0], lkp[1] - start[1]
    n = math.hypot(ux, uy)
    devs = [((f["guard"].x - start[0]) * -uy + (f["guard"].y - start[1]) * ux) / n for f in h.frames]
    lateral = max(devs, key=abs)
    end = h.frames[-1]["guard"]
    return lateral, math.hypot(end.x - lkp[0], end.y - lkp[1]), pol


def test_multimodal_tactics_differ_across_seeds() -> None:
    results = [_report_run(seed) for seed in range(12)]
    laterals = [r[0] for r in results]
    assert any(d > 0.3 for d in laterals) and any(d < -0.3 for d in laterals)  # flank left AND flank right
    tactics = {m["tactic"] for _l, _d, pol in results for m in pol.mode_log if m["tactical"]}
    assert tactics == {"push", "hold_perimeter"}
    finals = sorted(r[1] for r in results)
    assert finals[-1] - finals[0] > 0.5  # push vs hold-perimeter end points differ
    # every guard still converges on the reported LKP
    assert all(d < 4.0 for d in finals)
    # same seed -> same mode (determinism)
    assert _report_run(3)[0] == results[3][0]


def test_interrupt_label_on_ambush_within_100ms() -> None:
    sc = AmbushMidSentence(s1_factory=lambda s: HumanPriorSystem1(s))
    res = sc.run()
    at = sc.ctx["attack_tick"]
    ints = [e for e in sc.harness.events if e["type"] == "interrupt" and e["npc"] == "guard" and e["tick"] >= at]
    assert ints and (ints[0]["tick"] - at) * MS_PER_TICK < 100.0
    assert res.passed


def test_close_threat_interrupt_is_edge_triggered() -> None:
    w = World(3, scene_id="gate")
    pol = HumanPriorSystem1(3)
    h = TickHarness(w, pol, ReferenceSystem2(4), seed=3)
    h.add_npc(profile("civ", Archetype.CIVILIAN, (10.0, 10.0), 0.0,
                      habits=[HabitSpec("rest", 0.6, (10.0, 10.0), 0.0)]))
    b = w.add_body("brute", Archetype.HOSTILE, (13.0, 10.0), math.pi, scripted=True)
    b.armed = True
    h.run(40)
    close = [e for e in pol.interrupt_log if e["event"] == "close_threat"]
    assert len(close) <= 1
    first = min((e["tick"] for e in pol.interrupt_log), default=None)
    assert first is not None and first <= 20  # flagged as soon as the armed stranger is recognised


def test_human_prior_preserves_all_wp1_gates() -> None:
    results = run_all(s1_factory=lambda s: HumanPriorSystem1(s))
    failed = [(r.scenario, [g.name for g in r.gates if not g.passed]) for r in results if not r.passed]
    assert not failed, failed
    assert len(results) == len(ALL_SCENARIOS)


# ==========================================================================
# 3. data_gen
# ==========================================================================
@pytest.fixture(scope="module")
def small_dataset() -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    return generate_dataset(10, seed=3, ticks=60, max_npcs=8)


def test_data_gen_npz_schema_and_chunks(small_dataset, tmp_path: Path) -> None:
    arrays, audit = small_dataset
    path = save_npz(tmp_path / "s1_small.npz", arrays)
    data = np.load(path)
    n = data["obs"].shape[0]
    assert n > 0 and n == audit["frames"]
    assert data["obs"].shape == (n, OBS_DIM) and data["obs"].dtype == np.float32
    assert data["cond"].shape == (n, COND_DIM) and data["cond"].dtype == np.float32
    assert data["action_chunks"].shape == (n, CHUNK_LEN, ACTION_DIM) and data["action_chunks"].dtype == np.float32
    assert data["chunk_mask"].shape == (n, CHUNK_LEN)
    assert data["interrupt_label"].shape == (n,) and data["interrupt_label"].dtype == np.float32
    for key in ("episode_ids", "npc_ids", "archetype_ids", "ticks", "staleness_ms", "injected_latency_ms"):
        assert data[key].shape == (n,), key
    assert set(np.unique(data["episode_ids"]).tolist()) == set(range(10))
    assert set(np.unique(data["interrupt_label"]).tolist()) <= {0.0, 1.0}
    assert int(data["obs_dim"]) == OBS_DIM and int(data["chunk_len"]) == CHUNK_LEN
    assert json.loads(str(data["layout_json"]))["cond_dim"] == COND_DIM
    for key in data.files:
        if data[key].dtype.kind == "f":
            assert np.all(np.isfinite(data[key])), key
    assert np.array_equal(data["obs"][:, OBS_LAYOUT["cond"]], data["cond"])
    # chunk step 0 is the action taken at t: its facing is expressed relative to the heading at t
    misc = data["action_chunks"][:, :, 4:4 + len(MISC_ACTIONS)]
    assert np.all(misc.sum(axis=2) == 1.0)
    # the last frame of each NPC track is padded after step 0
    ep, npc, tick = data["episode_ids"], data["npc_ids"], data["ticks"]
    last = np.where((tick == 59))[0]
    assert np.all(data["chunk_mask"][last, 0] == 1.0) and np.all(data["chunk_mask"][last, 1:] == 0.0)
    # chunk[t, k] == chunk[t+k, 0] up to the frame rotation: compare speeds (rotation invariant)
    i = int(np.where((ep == 0) & (npc == 0) & (tick == 10))[0][0])
    j = int(np.where((ep == 0) & (npc == 0) & (tick == 13))[0][0])
    s_chunk = np.hypot(*data["action_chunks"][i, 3, :2])
    s_next = np.hypot(*data["action_chunks"][j, 0, :2])
    assert abs(float(s_chunk) - float(s_next)) < 1e-5


def test_data_gen_staleness_is_logged_into_pe(small_dataset) -> None:
    arrays, audit = small_dataset
    stale = arrays["staleness_ms"]
    inj = arrays["injected_latency_ms"]
    assert inj.min() >= 0.0 and inj.max() <= 1500.0
    assert np.any(inj == 0.0) and np.any((inj >= 200.0) & (inj <= 600.0))
    pe = arrays["cond"][:, COND_LAYOUT["staleness_pe"]]
    for k in np.linspace(0, len(stale) - 1, 50).astype(int):
        expected = staleness_pe(math.inf if stale[k] < 0 else float(stale[k]))
        assert np.allclose(pe[k], expected, atol=1e-6)
    assert audit["nan_free"] is True
    assert sum(audit["latency_mode_npcs"].values()) > 0


def test_stride_keeps_every_interrupt_positive() -> None:
    full, _ = generate_dataset(3, seed=21, ticks=90, max_npcs=10, stride=1)
    sub, _ = generate_dataset(3, seed=21, ticks=90, max_npcs=10, stride=3)
    assert full["interrupt_label"].sum() > 0
    assert sub["interrupt_label"].sum() == full["interrupt_label"].sum()
    assert sub["obs"].shape[0] < full["obs"].shape[0] / 2
    key_full = set(zip(full["episode_ids"].tolist(), full["npc_ids"].tolist(), full["ticks"].tolist()))
    key_sub = list(zip(sub["episode_ids"].tolist(), sub["npc_ids"].tolist(), sub["ticks"].tolist()))
    assert set(key_sub) <= key_full and len(set(key_sub)) == len(key_sub)


def test_latency_mixture_distribution() -> None:
    rng = np.random.default_rng(0)
    draws = [sample_latency_ms(rng) for _ in range(4000)]
    modes = [m for m, _ in draws]
    assert abs(modes.count("zero") / 4000 - 0.2) < 0.03
    assert abs(modes.count("typical") / 4000 - 0.55) < 0.03
    assert abs(modes.count("spike") / 4000 - 0.25) < 0.03
    assert all(ms == 0.0 for m, ms in draws if m == "zero")
    assert all(200.0 <= ms <= 600.0 for m, ms in draws if m == "typical")
    assert all(800.0 <= ms <= 1500.0 for m, ms in draws if m == "spike")


def test_data_gen_is_deterministic_across_workers() -> None:
    a, _ = generate_dataset(2, seed=11, ticks=45, max_npcs=6, workers=1)
    b, _ = generate_dataset(2, seed=11, ticks=45, max_npcs=6, workers=2)
    assert a.keys() == b.keys()
    for k in a:
        assert np.array_equal(a[k], b[k]), k


def test_data_gen_audit_fields(small_dataset) -> None:
    _arrays, audit = small_dataset
    for key in ("jerk_mean", "jerk_p95", "startle_ms", "flank", "interrupt_positive_ratio", "nan_free",
                "mode_entropy_bits", "gaze_lead_ms"):
        assert key in audit
    assert 0.0 <= audit["interrupt_positive_ratio"] < 0.5
    assert 0.0 <= audit["flank"]["entropy_bits"] <= 1.0
    for arch, st in audit["startle_ms"].items():
        lo, hi = STARTLE_WINDOWS_MS[Archetype(arch)]
        assert lo - 1e-6 <= st["min"] and st["max"] <= hi + 1e-6


# ==========================================================================
# 4. s2_data_pipeline
# ==========================================================================
@pytest.fixture(scope="module")
def snapshots() -> list[DecisionSnapshot]:
    return sample_snapshots(per_regime=3, seed=0, regimes=["ambush_mid_sentence", "emergency_over_habit",
                                                           "deception_persuasion", "busy_npc_bark_discipline"])


def _find(snaps, pred) -> DecisionSnapshot:
    for s in snaps:
        if pred(s):
            return s
    pytest.skip("no matching snapshot sampled")


def test_snapshots_are_kv_formatted_and_belief_scoped(snapshots) -> None:
    assert len(snapshots) == 12
    l0 = TeacherPromptFormatter().format_global()
    for s in snapshots:
        blocks = s.prompt.ordered()
        assert blocks[0] == l0 and "[L0_GLOBAL" in blocks[0]
        assert blocks[1].startswith("[L1_SHARED_SCENE]") and blocks[2].startswith("[L2_ARCHETYPE")
        assert blocks[3].startswith("[L3_PRIVATE_TAIL]")
        tail = json.loads(blocks[3].split("\n", 1)[1])
        assert tail["tick_kind"] == s.tick_kind and tail["word_limit"] in (12, 22)
        assert s.replay_state is not None
        assert s.npc_id not in s.hidden_terms
    assert len({s.prompt.L0_global for s in snapshots}) == 1


def test_rejects_schema_violations(snapshots) -> None:
    s = snapshots[0]
    assert validate_s2_sample("not json {", s).reason == "schema_invalid"
    assert validate_s2_sample('{"mode": "silent", "intent": "hold_position"}', s).reason == "schema_invalid"
    hold = s.affordances[0]
    bad = json.loads(_candidate(hold, None, mode="silent"))
    bad["stance"]["fear"] = 1.7
    assert validate_s2_sample(json.dumps(bad), s).reason == "schema_invalid"
    assert parse_sample("```json\n" + _candidate(hold, None, mode="silent") + "\n```")[0] is not None


def test_rejects_illegal_affordance(snapshots) -> None:
    s = snapshots[0]
    hold = s.affordances[0]
    r = validate_s2_sample(json.dumps({"reasoning": "x", "mode": "silent", "intent": "teleport",
                                       "stance": {"fear": 0, "trust": 0.5, "urgency": 0}, "target_id": None,
                                       "say": None}), s)
    assert r.reason == "illegal_affordance" and REASON_CATEGORY[r.reason] == 1
    r = validate_s2_sample(_candidate(hold, "Hm."), s)  # hold_position is NO_SPEECH
    assert r.reason == "illegal_affordance"
    aff = _speaking_affordance(s)
    if aff is not None and aff.target_id is not None:
        r = validate_s2_sample(json.dumps(dict(json.loads(_candidate(aff, "Hm.")), target_id="nobody")), s)
        assert r.reason == "illegal_affordance"


def test_rejects_epistemic_leaks(snapshots) -> None:
    s = _find(snapshots, lambda x: x.regime == "deception_persuasion" and "hidden_civ" in x.hidden_terms)
    hold = s.affordances[0]
    r = validate_s2_sample(_candidate(hold, None, mode="silent", reasoning="hidden_civ is behind the back wall"), s)
    assert r.reason == "epistemic_leak" and "hidden_civ" in r.detail
    aff = _speaking_affordance(s)
    r = validate_s2_sample(_candidate(aff, "Check by the phantom goods."), s)
    assert r.reason == "epistemic_leak"
    quiet = _find(snapshots, lambda x: not x.event_knowledge()["theft"] and _speaking_affordance(x) is not None)
    r = validate_s2_sample(_candidate(_speaking_affordance(quiet), "The thief ran east!"), quiet)
    assert r.reason == "epistemic_leak" and "theft" in r.detail


@pytest.mark.parametrize("line,reason", [
    ("Certainly! How can I help you today?", "chatbot_ese"),
    ("As a merchant, I understand your concern.", "chatbot_ese"),
    ("Feel free to look around.", "chatbot_ese"),
    ("I am feeling suspicious because you lied.", "self_narration"),
    ("My trust level is low.", "self_narration"),
    ("I feel threatened right now.", "self_narration"),
])
def test_rejects_chatbot_ese_and_self_narration(snapshots, line: str, reason: str) -> None:
    s = _find(snapshots, lambda x: _speaking_affordance(x) is not None and not x.interrupt)
    r = validate_s2_sample(_candidate(_speaking_affordance(s), line), s)
    assert r.reason == reason, r
    assert REASON_CATEGORY[r.reason] == 3


def test_rejects_verbosity_by_tick_kind(snapshots) -> None:
    s = _find(snapshots, lambda x: _speaking_affordance(x) is not None and x.tick_kind != "negotiation")
    line = " ".join(["stand"] * 13)
    assert validate_s2_sample(_candidate(_speaking_affordance(s), line), s).reason == "verbosity"
    neg = dataclasses.replace(s, tick_kind="negotiation")
    r = validate_s2_sample(_candidate(_speaking_affordance(neg), line), neg, replay=False)
    assert r.reason != "verbosity"
    r = validate_s2_sample(_candidate(_speaking_affordance(neg), " ".join(["stand"] * 23)), neg)
    assert r.reason == "verbosity"


def test_rejects_split_brain_from_stance_and_interrupt(snapshots) -> None:
    s = _find(snapshots, lambda x: any(a.action_type in ("flee", "back_away") and a.speech_allowed
                                       for a in x.affordances) and not x.interrupt)
    flee = next(a for a in s.affordances if a.action_type in ("flee", "back_away") and a.speech_allowed)
    r = validate_s2_sample(_candidate(flee, "Welcome, friend! Come in!", fear=0.9, urgency=0.9), s)
    assert r.reason == "split_brain" and REASON_CATEGORY["split_brain"] == 4
    talk = _speaking_affordance(s)
    intr = dataclasses.replace(s, interrupt=True)
    r = validate_s2_sample(_candidate(talk, "Nice weather today."), intr)
    assert r.reason == "split_brain" and "INTERRUPT" in r.detail
    r = validate_s2_sample(_candidate(talk, "Wait, I didn't—", urgency=0.9), intr)
    assert r.reason != "split_brain"


def test_rejects_split_brain_via_30_tick_replay(snapshots) -> None:
    s = _find(snapshots, lambda x: any(a.action_type == "flee" and a.speech_allowed for a in x.affordances)
              and not x.interrupt)
    flee = next(a for a in s.affordances if a.action_type == "flee")
    # stance alone looks calm, so only the physical replay can expose the contradiction
    r = validate_s2_sample(_candidate(flee, "Lovely morning, friend.", fear=0.2, urgency=0.2), s)
    assert r.reason == "split_brain", r
    assert r.physical is not None and r.physical["label"] == "fleeing" and r.physical["ticks"] == 30
    assert "replay" in r.detail
    # the frozen snapshot state is not mutated by the replay
    assert s.replay_state is not None and not s.replay_state.frames


def test_bark_discipline_scene_dedup(snapshots) -> None:
    s = _find(snapshots, lambda x: _speaking_affordance(x) is not None and not x.interrupt)
    aff = _speaking_affordance(s)
    ledger = SceneDedupLedger()
    line = "Hm. Later."
    first = validate_s2_sample(_candidate(aff, line), s, scene_ledger=ledger)
    assert first.accepted, first
    ledger.commit(s.scene_key, line, s.tick)
    second = validate_s2_sample(_candidate(aff, line), s, scene_ledger=ledger)
    assert second.reason == "scene_dedup" and REASON_CATEGORY["scene_dedup"] == 5


def test_engine_bark_cooldown_rejects_repeats(snapshots) -> None:
    s = _find(snapshots, lambda x: _speaking_affordance(x) is not None and not x.interrupt)
    aff = _speaking_affordance(s)
    line = "Hm. Later."
    assert validate_s2_sample(_candidate(aff, line), s, replay=False).accepted
    state = fork_harness(s.replay_state)
    mem = state.agents[s.npc_id].memory
    for kind in ("ambient", "dialogue", "crisis"):
        mem._last_bark[kind] = s.tick - 1          # the NPC barked a moment ago
    mem._own_lines[SceneDedupLedger.norm(line)] = s.tick - 1
    r = validate_s2_sample(_candidate(aff, line), dataclasses.replace(s, replay_state=state))
    assert r.reason == "bark_cooldown" and r.category == 5, r
    assert "npc_" in r.detail


def test_accepts_clean_terse_and_silent_samples(snapshots) -> None:
    accepted = 0
    for s in snapshots:
        r = validate_s2_sample(_candidate(s.affordances[0], None, mode="silent", reasoning="watching, nothing new"), s)
        assert r.accepted, (s.snapshot_id, r)
        accepted += 1
    s = _find(snapshots, lambda x: _speaking_affordance(x) is not None and not x.interrupt)
    r = validate_s2_sample(_candidate(_speaking_affordance(s), "Not now."), s)
    assert r.accepted, r
    assert accepted == len(snapshots)


def test_mock_pipeline_end_to_end_and_export(tmp_path: Path) -> None:
    res = run_pipeline(MockTeacher(1), per_regime=2, candidates=10, seed=1,
                       regimes=["ambush_mid_sentence", "deception_persuasion", "busy_npc_bark_discipline"])
    rep = res.report
    assert rep["snapshots"] == 6 and rep["accepted_rows"] >= 6
    cats = {r["category"] for r in res.rejections}
    assert {1, 2, 3, 4}.issubset(cats)
    assert 0.0 <= rep["silent_ratio"] <= 1.0
    assert rep["batch_flag_low_silence"] == (rep["silent_ratio"] < 0.25)
    out, rp = export(res, tmp_path / "s2.jsonl", tmp_path / "rej.json")
    rows = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()]
    assert len(rows) == rep["accepted_rows"]
    l0_hashes = {r["kv_block_sha256"]["L0"] for r in rows}
    assert len(l0_hashes) == 1
    snap_by_id = {s.snapshot_id: s for s in res.snapshots}
    for r in rows:
        assert [m["role"] for m in r["messages"]] == ["system", "user", "assistant"]
        sample, err = parse_sample(r["messages"][-1]["content"])
        assert sample is not None, err
        again = validate_s2_sample(sample, snap_by_id[r["id"]])
        assert again.accepted, (r["id"], again)
    assert json.loads(rp.read_text())["rejections_by_reason"]


def test_openai_compatible_teacher_against_local_stub(snapshots) -> None:
    seen: dict[str, Any] = {}
    reply = _candidate(snapshots[0].affordances[0], None, mode="silent")

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen["auth"] = self.headers.get("Authorization")
            seen["body"] = body
            payload = json.dumps({"choices": [{"message": {"content": reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        teacher = OpenAICompatibleTeacher(f"http://127.0.0.1:{srv.server_port}/v1", "qwen-test", api_key="k123")
        outs = teacher.generate(snapshots[0], 2)  # stub ignores n -> client falls back to repeated calls
    finally:
        srv.shutdown()
    assert outs == [reply, reply]
    assert seen["auth"] == "Bearer k123"
    msgs = seen["body"]["messages"]
    assert msgs[0]["role"] == "system" and msgs[0]["content"] == snapshots[0].prompt.L0_global
    assert msgs[1]["content"].startswith("[L1_SHARED_SCENE]") and "[L3_PRIVATE_TAIL]" in msgs[1]["content"]
    assert seen["body"]["response_format"] == {"type": "json_object"}
    assert validate_s2_sample(outs[0], snapshots[0]).accepted


# ==========================================================================
# 5. viz
# ==========================================================================
@pytest.fixture(scope="module")
def ambush_trace() -> dict[str, Any]:
    sc = AmbushMidSentence(s1_factory=lambda s: HumanPriorSystem1(s))
    rec = ReplayRecorder("ambush test")
    sc.run(attach=rec.attach)
    return rec.to_trace(sc.harness)


def test_viz_trace_contents(ambush_trace) -> None:
    t = ambush_trace
    assert t["meta"]["n_ticks"] == AmbushMidSentence.duration_ticks + 1 == len(t["frames"])
    ids = [e["id"] for e in t["entities"]]
    assert {"guard", "player", "hostile"} <= set(ids)
    gi = ids.index("guard")
    assert len(t["frames"][100]["b"][gi]) == 6  # x, y, facing, vx, vy, active
    assert any(s["trunc"] and s["e"] == gi for s in t["speech"])  # cut off mid-sentence
    assert any(i["e"] == gi for i in t["interrupts"])
    assert {o["kind"] for o in t["static"]} >= {"wall", "cover"}


def test_viz_html_is_self_contained(ambush_trace, tmp_path: Path) -> None:
    path = export_replay_html(ambush_trace, tmp_path / "replay.html")
    html = path.read_text(encoding="utf-8")
    assert html.startswith("<!DOCTYPE html>") and "<canvas" in html
    for needle in ("0.25x", "1x", "2x", 'id="play"', 'id="scrub"', "requestAnimationFrame", "staleness",
                   "[INTERRUPT]", "head gaze", "velocity vector"):
        assert needle in html, needle
    low = html.lower()
    assert "http://" not in low and "https://" not in low and "//cdn" not in low
    assert "<link" not in low and "src=" not in low and "@import" not in low
    m = re.search(r'<script id="trace" type="application/json">(.*?)</script>', html, re.S)
    assert m is not None
    data = json.loads(m.group(1))
    assert len(data["frames"]) == len(ambush_trace["frames"])


def test_viz_rejects_incomplete_trace() -> None:
    with pytest.raises(ValueError):
        render_replay_html({"meta": {}, "frames": []})


# ==========================================================================
# 6. run_bench additions
# ==========================================================================
def test_run_bench_stress_rows_show_human_prior_headroom() -> None:
    import run_bench

    rows = run_bench.run_stress([0])
    assert len(rows) == 3 * 2
    by = {(r["scenario"], r["policy"]): r for r in rows}
    m_ref = by[("market_panic_25_npcs", "ReferenceSystem1")]
    m_hp = by[("market_panic_25_npcs", "HumanPriorSystem1")]
    assert m_hp["jerk_moving_mean"] < m_ref["jerk_moving_mean"]
    assert m_hp["gaze_lead_mean_ms"] > m_ref["gaze_lead_mean_ms"] + 100.0
    assert m_hp["oscillations"] <= m_ref["oscillations"]
    assert "crowd_heading_entropy_bits" in m_hp and "encoder_batch_ms" in m_hp
    assert m_hp["s1_ms_per_frame"] < 2.0
    assert all(r["gates_passed"] == r["gates_total"] for r in rows)
    text = run_bench.format_stress(rows)
    assert "HumanPriorSystem1" in text and "Gaze lead" in text


def test_run_bench_replay_flag_exports_html(tmp_path: Path) -> None:
    import run_bench

    code = run_bench.main(["--no-stress", "--replay", "--replay-dir", str(tmp_path / "replays"),
                           "--output", str(tmp_path / "score.json")])
    assert code == 0
    files = sorted(p.name for p in (tmp_path / "replays").glob("*.html"))
    assert len(files) == 9                       # WP2.6: + the Scenario 8 living-world replay
    for n in ("s1_", "s3_", "s5_", "s6_"):
        assert sum(f.startswith(n) for f in files) == 2
    assert sum(f.startswith("s8_living_neighborhood_routine") for f in files) == 1
    report = json.loads((tmp_path / "score.json").read_text())
    assert report["all_passed"] and len(report["replays"]) == 9

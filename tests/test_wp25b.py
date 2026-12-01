"""WP2.5b: stress / patience, within_earshot, aggression stance, canon rebalance + holdout world, L1 split,
multi-turn chains, audience code-switching pairs, stance-aggression check and multi-teacher routing."""
from __future__ import annotations

import http.server
import json
import math
import re
import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from npc_bench.canon_pack import (
    HOLDOUT_WORLDS,
    SPEECH_STYLES,
    TRAIN_WORLDS,
    WORLDS,
    apply_canon_cast,
    assign_canon_cast,
    list_world_ids,
    resolve_worlds,
)
from npc_bench.data_gen import build_episode
from npc_bench.human_priors import HumanPriorSystem1
from npc_bench.interfaces import BaseSystem2Brain, System2Request
from npc_bench.obs_encoder import COND_DIM, COND_LAYOUT, OBS_DIM, OBS_LAYOUT, EgocentricObsEncoder
from npc_bench.reference_agents import ReferenceSystem1, ReferenceSystem2
from npc_bench.s2_data_pipeline import (
    MockTeacher,
    TeacherRouter,
    load_teachers_config,
    main as pipeline_main,
    run_chain,
    run_pipeline,
    sample_snapshots,
    stance_aggression_mismatch,
    validate_s2_sample,
)
from npc_bench.scenarios import AudienceCodeSwitch, MarketPanic25NPCs, ScriptedMover, profile
from npc_bench.scheduler import KVPrefixFormatter, TickHarness
from npc_bench.types import STANCE_KEYS, Archetype, EscalationStage, HabitSpec, IntentPacket
from npc_bench.world import World


# ==========================================================================
# 1. aggression stance
# ==========================================================================
def test_intent_packet_aggression_is_optional_bounded_and_serialised() -> None:
    legacy = IntentPacket("silent", "hold_position", EscalationStage.ROUTINE_AMBIENT,
                          {"fear": 0.2, "trust": 0.5, "urgency": 0.1}, None, None, None, 0)
    assert legacy.stance == {"fear": 0.2, "trust": 0.5, "urgency": 0.1, "aggression": 0.0}
    full = IntentPacket("silent", "warn", EscalationStage.WARNING_DEFUSABLE,
                        {"fear": 0.1, "trust": 0.2, "urgency": 0.6, "aggression": 0.8}, None, None, None, 0)
    assert set(full.to_dict()["stance"]) == set(STANCE_KEYS) and full.stance["aggression"] == 0.8
    assert IntentPacket.from_dict(full.to_dict()) == full
    for bad in ({"fear": 0.1, "trust": 0.2, "urgency": 0.6, "aggression": 1.4},
                {"fear": 0.1, "trust": 0.2, "urgency": 0.6, "rage": 0.3}):
        with pytest.raises(ValueError):
            IntentPacket("silent", "warn", EscalationStage.ROUTINE_AMBIENT, bad, None, None, None, 0)


def test_cond_vector_carries_aggression_and_stress() -> None:
    # WP2.6 appended routine(3) = pace, linger, performing_activity: 52 -> 55 / 108 -> 111
    assert COND_DIM == 55 and OBS_DIM == 111 and OBS_LAYOUT["cond"].stop == OBS_DIM
    assert COND_LAYOUT["stance"].stop - COND_LAYOUT["stance"].start == 4
    assert COND_LAYOUT["internal"].stop - COND_LAYOUT["internal"].start == 1
    h, brain = _affect_harness({"fear": 0.1, "trust": 0.4, "urgency": 0.5, "aggression": 0.9})
    h.run(20)
    a = h.agents["guard_1"]
    a.internal.stress = 0.37
    obs = h._s1_observation(a, h.world.tick)
    enc = EgocentricObsEncoder().encode(obs)
    base = OBS_LAYOUT["cond"].start
    assert enc.cond[COND_LAYOUT["stance"].start + 3] == pytest.approx(0.9)
    assert enc.cond[COND_LAYOUT["internal"].start] == pytest.approx(0.37, abs=1e-6)
    assert np.array_equal(enc.obs[base:], enc.cond)


# ==========================================================================
# 2. stress / patience
# ==========================================================================
def _stress_world(attack: bool = True, pester: bool = False) -> tuple[TickHarness, dict[int, float], dict[int, float]]:
    w = World(31, scene_id="stress")
    h = TickHarness(w, ReferenceSystem1(1), ReferenceSystem2(2), seed=31)
    h.add_npc(profile("merchant_1", Archetype.MERCHANT, (10.0, 10.0), math.pi,
                      habits=[HabitSpec("rest", 0.7, (10.0, 10.0), math.pi)]))
    w.add_body("player", Archetype.PLAYER, (7.0, 10.0), 0.0, scripted=True)
    w.add_body("hostile", Archetype.HOSTILE, (8.4, 10.6), 0.0, scripted=True)
    w.add_body("stranger", Archetype.CIVILIAN, (7.5, 8.5), 0.5, scripted=True)
    if not attack:
        w.set_active("hostile", False)
    stress: dict[int, float] = {}
    patience: dict[int, float] = {}

    def script(hh: TickHarness, t: int) -> None:
        if attack and t == 30:
            hh.world.begin_attack("hostile", "merchant_1", windup_ticks=6, damage=5.0)
        if attack and t == 60:
            hh.world.set_active("hostile", False)
        if pester and 20 <= t <= 380 and t % 45 == 20:
            hh.say("player", "Hey.", {"vague": True, "salience": 0.1}, addressed_to="merchant_1")
        if attack and t == 296:      # an unrelated stranger walks up to wherever the merchant is now
            mx, my = hh.world.bodies["merchant_1"].pos
            hh.world.set_active("stranger", True, (mx - 1.6, my))
        if attack and t == 300:
            hh.say("stranger", "Excuse me, is this the way out?", {"salience": 0.4}, addressed_to="merchant_1")
        a = hh.agents["merchant_1"]
        if a.internal is not None:
            stress[t] = a.internal.stress
            patience[t] = a.internal.patience
        for b in ("player", "stranger"):
            hh.world.command_velocity(b, 0.0, 0.0)

    h.pre_tick_hooks.append(script)
    h.finalize()
    return h, stress, patience


def test_stress_spikes_on_crisis_decays_gradually_and_carries_over() -> None:
    h, stress, _p = _stress_world(attack=True)
    captured: list[System2Request] = []
    inner = h.s2

    class Spy(BaseSystem2Brain):
        def think(self, req: System2Request) -> IntentPacket:
            if req.npc_id == "merchant_1":
                captured.append(req)
            return inner.think(req)

    h.s2 = Spy()
    h.run(30 * 50)
    peak_t = max(range(30, 120), key=lambda t: stress[t])
    peak = stress[peak_t]
    assert peak >= 0.45
    assert stress[peak_t + 30] >= 0.9 * peak                       # 2 s grace, then a gradual decay
    assert 0.15 * peak < stress[peak_t + 30 * 20] < 0.5 * peak     # still tense 20 s later
    assert stress[peak_t + 30 * 45] < 0.05                         # calm after ~45 s
    vals = [stress[t] for t in range(peak_t + 70, peak_t + 900, 30)]
    assert all(a >= b for a, b in zip(vals, vals[1:]))            # monotone decay, no snaps
    # carry-over: an unrelated stranger asks a question 9 s after the attack
    req = next(r for r in captured if r.tick >= 300 and any(u.speaker_id == "stranger" for u in r.beliefs.utterances))
    assert req.internal.stress > 0.3
    l3 = h.format_blocks(h.agents["merchant_1"], t=300).L3_private_tail
    assert l3.startswith("[L3_PRIVATE_TAIL]\n{")                   # no canon -> legacy L3 untouched


def test_repeated_pestering_drains_patience_progressively() -> None:
    h, stress, patience = _stress_world(attack=False, pester=True)
    h.run(400)
    p = [patience[t] for t in sorted(patience)]
    assert min(p) < 0.6 and patience[21] < 1.0
    drops = [patience[t] - patience[t + 2] for t in range(19, 380, 45) if t + 2 in patience]
    assert drops[3] > drops[0]                                      # each poke hurts more than the last
    assert max(stress.values()) < 0.4                               # irritation, not panic


# ==========================================================================
# 3. within_earshot
# ==========================================================================
def _earshot(captain_pos: tuple[float, float]) -> tuple[TickHarness, tuple[str, ...]]:
    w = World(41, scene_id="earshot")
    w.add_obstacle("wall", 11.0, 2.0, 11.4, 18.0)
    h = TickHarness(w, ReferenceSystem1(1), ReferenceSystem2(2), seed=41)
    h.add_npc(profile("guard_1", Archetype.GUARD, (9.0, 10.0), 0.0,
                      habits=[HabitSpec("stand_guard", 0.8, (9.0, 10.0), 0.0)]))
    h.add_npc(profile("guard_2", Archetype.GUARD, captain_pos, math.pi,
                      habits=[HabitSpec("stand_guard", 0.8, captain_pos, math.pi)]))
    w.add_body("player", Archetype.PLAYER, (6.5, 10.0), 0.0, scripted=True)
    binding = assign_canon_cast("redrock_basin", [], np.random.default_rng(0),
                                fixed={"guard_1": "rr_g_boone", "guard_2": "rr_g_mccrae"})
    apply_canon_cast(h, binding)
    h.run(60)
    return h, h.get_within_earshot("guard_1")


def test_within_earshot_obeys_the_epistemic_wall() -> None:
    hidden, ids_hidden = _earshot((12.5, 10.0))      # 3.5 m away, behind the wall
    assert "guard_2" not in ids_hidden and not hidden.agents["guard_1"].beliefs.knows_about("guard_2")
    seen, ids_seen = _earshot((10.5, 11.2))          # 1.8 m away in plain view
    assert "guard_2" in ids_seen
    l3_h = hidden.format_blocks(hidden.agents["guard_1"]).L3_private_tail
    l3_s = seen.format_blocks(seen.agents["guard_1"]).L3_private_tail
    assert "audience=superior_present" in l3_s and "Silas McCrae (ally; outranks you)" in l3_s
    assert "audience=superior_present" not in l3_h
    assert all(i in ("guard_2", "player") for i in ids_seen)


# ==========================================================================
# 4. aggression vs fear in HumanPriorSystem1
# ==========================================================================
class _FixedStance(BaseSystem2Brain):
    def __init__(self, stance: dict[str, float]) -> None:
        self.stance = stance

    def think(self, req: System2Request) -> IntentPacket:
        aff = next((a for a in req.affordances if a.action_type == "turn_to_face" and a.target_id == "player"),
                   req.affordances[0])
        tgt = aff.target_id if aff.action_type == "turn_to_face" else None
        return IntentPacket("silent", aff.action_type, EscalationStage.CURIOUS_SUSPICIOUS, dict(self.stance), tgt,
                            aff.target_pos, None, req.tick)


def _affect_harness(stance: dict[str, float]) -> tuple[TickHarness, _FixedStance]:
    w = World(51, scene_id="affect")
    w.add_obstacle("crate", 4.0, 13.0, 5.0, 14.0, kind="cover")
    brain = _FixedStance(stance)
    h = TickHarness(w, HumanPriorSystem1(3), brain, seed=51, s2_latency_ticks=0)
    h.add_npc(profile("guard_1", Archetype.GUARD, (10.0, 10.0), 0.0,
                      habits=[HabitSpec("stand_guard", 0.8, (10.0, 10.0), 0.0)]))
    w.add_body("player", Archetype.PLAYER, (13.2, 10.0), math.pi, scripted=True)
    h.finalize()
    return h, brain


def _affect_run(stance: dict[str, float]) -> tuple[float, float]:
    h, _ = _affect_harness(stance)
    d, align = [], []
    for t in range(240):
        h.step()
        if t >= 120:
            g, p = h.world.bodies["guard_1"], h.world.bodies["player"]
            d.append(h.world.distance("guard_1", "player"))
            ang = math.atan2(p.y - g.y, p.x - g.x)
            align.append(math.cos(ang - g.facing))
    return float(np.mean(d)), float(np.mean(align))


def test_aggression_and_fear_produce_distinct_spacing_under_equal_urgency_and_trust() -> None:
    angry_d, angry_face = _affect_run({"fear": 0.1, "trust": 0.3, "urgency": 0.5, "aggression": 0.9})
    scared_d, scared_face = _affect_run({"fear": 0.9, "trust": 0.3, "urgency": 0.5, "aggression": 0.1})
    neutral_d, _ = _affect_run({"fear": 0.3, "trust": 0.3, "urgency": 0.5, "aggression": 0.3})
    assert angry_d < neutral_d - 0.5 < scared_d - 1.0
    assert angry_d < 2.4 and scared_d > 3.4
    assert angry_face > 0.9 and scared_face > 0.7              # both keep the other person in sight


# ==========================================================================
# 5. canon rebalance, holdout split
# ==========================================================================
def test_four_train_worlds_one_holdout_world() -> None:
    # WP2.6 adds a 5th train world (bayview_promenade); the single holdout world is unchanged
    assert list_world_ids("train") == TRAIN_WORLDS and len(TRAIN_WORLDS) == 5
    assert list_world_ids("eval_holdout") == HOLDOUT_WORLDS == ("ashfall_waystation",)
    assert "ashfall_waystation" not in list_world_ids("train")
    assert len(WORLDS["ashfall_waystation"].roster) >= 20 and len(WORLDS["ashfall_waystation"].factions) == 3
    assert WORLDS["ashfall_waystation"].forbidden_out_of_canon_terms
    assert resolve_worlds(None) == TRAIN_WORLDS and resolve_worlds("train") == TRAIN_WORLDS
    assert resolve_worlds("eval_holdout") == ("ashfall_waystation",) and len(resolve_worlds("all")) == 6
    assert resolve_worlds("saltmere_wharf,ring4_quarantine") == ("saltmere_wharf", "ring4_quarantine")
    with pytest.raises(ValueError):
        resolve_worlds("atlantis")
    with pytest.raises(ValueError):
        list_world_ids("test")


@pytest.mark.parametrize("world_id", list(WORLDS))
def test_speech_styles_and_mundane_stakes_are_balanced(world_id: str) -> None:
    roster = WORLDS[world_id].roster
    styles = {s: sum(c.speech_style == s for c in roster) for s in SPEECH_STYLES}
    assert all(n >= 3 for n in styles.values()), styles
    mundane = sum(c.stake_kind == "mundane" for c in roster) / len(roster)
    # WP2.6: the everyday bayview street is deliberately ~60% mundane / ~40% minor friction
    lo, hi = (0.55, 0.65) if world_id == "bayview_promenade" else (0.35, 0.45)
    assert lo <= mundane <= hi
    assert {c.stake_kind for c in roster} == {"mundane", "friction"}


def test_training_pipelines_never_draw_the_holdout_world() -> None:
    worlds = {build_episode(e, 7, ticks=10, max_npcs=6)[2].world_id for e in range(24)}
    assert worlds and worlds <= set(TRAIN_WORLDS)
    held = {build_episode(e, 7, ticks=10, max_npcs=6, world_split="eval_holdout")[2].world_id for e in range(3)}
    assert held == {"ashfall_waystation"}
    rnd = {assign_canon_cast("random", [], np.random.default_rng(s)).world_id for s in range(40)}
    assert rnd == set(TRAIN_WORLDS)
    snaps = sample_snapshots(per_regime=1, regimes=["ambush_mid_sentence"], worlds=resolve_worlds("train"),
                             seeds_per_regime=2)
    assert all(s.canon.split == "train" and "ashfall" not in s.prompt.L1_shared_scene for s in snaps)


# ==========================================================================
# 6. L1 split + L3 internal_state / within_earshot
# ==========================================================================
def test_l1_split_and_l3_state_lines_keep_kv_invariance() -> None:
    sc = MarketPanic25NPCs(world_id="ashfall_waystation", canon_split="eval_holdout")
    h = sc.setup()
    h.run(90)
    blocks = {nid: h.format_blocks(a) for nid, a in h.agents.items()}
    l1 = next(iter(blocks.values())).L1_shared_scene
    i_w, i_d = l1.index("[WORLD_CANON_IMMUTABLE"), l1.index("[SCENE_STATE_DELTA]")
    assert 0 < i_w < i_d
    immutable, delta = l1[i_w:i_d], l1[i_d:]
    assert "beats:" in delta and "t=" in delta and "beats: none" not in delta    # the theft made beats
    assert not re.search(r"\bt=\d", immutable) and "beats" not in immutable
    fmt = KVPrefixFormatter
    assert len({fmt.block_hash(b.L0_global) for b in blocks.values()}) == 1
    assert len({fmt.block_hash(b.L1_shared_scene) for b in blocks.values()}) == 1
    for arch in (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN):
        assert len({fmt.block_hash(blocks[n].L2_archetype) for n, a in h.agents.items() if a.archetype is arch}) == 1
    for nid, b in blocks.items():
        lines = b.L3_private_tail.splitlines()
        st = next(x for x in lines if x.startswith("internal_state: "))
        assert st.startswith("internal_state: stress=") and ", patience=" in st
        ear = next(x for x in lines if x.startswith("within_earshot: "))
        assert ear.endswith(("audience=private", "audience=witnesses", "audience=superior_present",
                             "audience=rival_present"))
        visible = set(h.get_within_earshot(nid))
        for other in h.agents:
            if other != nid and other in ear and other not in visible:
                pytest.fail(f"{nid} lists {other} within earshot without perceiving it")
    assert h.kv_audit.leak_violations == 0 and h.kv_audit.l0_l1_match_rate == 1.0


# ==========================================================================
# 7. multi-turn chains, audience pairs, stance-aggression check
# ==========================================================================
def test_carryover_chain_preserves_chain_id_and_carries_state_forward() -> None:
    rows, rejections, snaps = run_chain(MockTeacher(0), "redrock_basin", "carryover", 2012)
    assert 3 <= len(rows) <= 4
    assert len({r["chain_id"] for r in rows}) == 1 and [r["turn_index"] for r in rows] == list(range(len(rows)))
    stress = [r["stress"] for r in rows]
    assert stress[1] > 0.4 and all(a >= b for a, b in zip(stress[1:], stress[2:]))
    for prev, nxt in zip(snaps, snaps[1:]):
        assert nxt.tick > prev.tick and nxt.chain_id == prev.chain_id
        row = next(r for r in rows if r["id"] == prev.snapshot_id)
        hist = [h["intent"] for h in nxt.private["my_recent"]]
        assert row["completion"]["intent"] in hist                   # the teacher's own last decision
    heard = [x["text"] for x in snaps[2].private["heard"]]
    assert any("which way" in t for t in heard)                     # a new, innocent speaker on turn 2


def test_escalation_and_evasion_chains_track_stress() -> None:
    rows, _r, _s = run_chain(MockTeacher(0), "ring4_quarantine", "escalation", 2011)   # defy variant
    assert len(rows) >= 3 and rows[-1]["stress"] > rows[0]["stress"]
    rows, _r, snaps = run_chain(MockTeacher(0), "sector9_relay", "lie", 2011)           # npc_evades variant
    assert len(rows) >= 3 and rows[2]["stress"] > rows[0]["stress"]
    assert all(r["polarity"] < 0 for r in rows)


def test_audience_pairs_toggle_only_within_earshot() -> None:
    snaps = sample_snapshots(per_regime=0, regimes=[], worlds=["saltmere_wharf"], audience_pairs=1)
    assert len(snaps) == 2
    alone, observed = sorted(snaps, key=lambda s: s.pair_role)
    assert (alone.pair_role, observed.pair_role) == ("alone", "observed")
    assert alone.contrastive_group_id == observed.contrastive_group_id and alone.pair_kind == "audience"
    assert alone.canon.card_id == observed.canon.card_id and alone.npc_id == observed.npc_id
    assert alone.canon.audience == "private" and observed.canon.audience == "superior_present"
    assert "guard_2" in [e["id"] for e in observed.canon.earshot] and "guard_2" not in [e["id"] for e in alone.canon.earshot]
    heard = lambda s: [h["text"] for h in s.private["heard"] if h.get("to_me")]  # noqa: E731
    assert heard(alone) == heard(observed)
    card = lambda s: s.prompt.L3_private_tail.split("internal_state:")[0]  # noqa: E731
    assert card(alone) == card(observed)
    assert alone.prompt.L1_shared_scene == observed.prompt.L1_shared_scene
    t = MockTeacher(0)
    a = json.loads(t.generate(alone, 5)[0])
    o = json.loads(t.generate(observed, 5)[0])
    assert (a["intent"], a["say"]) != (o["intent"], o["say"])


def test_stance_aggression_mismatch_and_aggression_required() -> None:
    snaps = sample_snapshots(per_regime=1, regimes=["deception_persuasion"], worlds=["saltmere_wharf"])
    s = snaps[0]
    aff = next(a for a in s.affordances if a.speech_allowed)

    def cand(say: str, **st: float) -> str:
        stance = {"fear": 0.2, "trust": 0.4, "urgency": 0.5, "aggression": 0.3}
        stance.update(st)
        return json.dumps({"reasoning": "watching", "mode": "speak", "intent": aff.action_type, "stance": stance,
                           "target_id": aff.target_id, "say": say})

    r = validate_s2_sample(cand("Try me. I dare you.", fear=0.9, aggression=0.0), s, replay=False)
    assert r.reason == "stance_aggression_mismatch"
    r = validate_s2_sample(cand("Sorry, please don't hurt me.", fear=0.1, aggression=0.9), s, replay=False)
    assert r.reason == "stance_aggression_mismatch"
    assert stance_aggression_mismatch({"intent": "confront", "say": None,
                                       "stance": {"fear": 0.9, "trust": 0, "urgency": 1, "aggression": 0.05}})
    assert stance_aggression_mismatch({"intent": "warn", "say": "Try me.",
                                       "stance": {"fear": 0.9, "trust": 0, "urgency": 1}}) is None   # legacy
    legacy = json.loads(cand("Back to the quay, sailor."))
    del legacy["stance"]["aggression"]
    r = validate_s2_sample(json.dumps(legacy), s, replay=False)
    assert r.reason == "schema_invalid" and "aggression" in r.detail
    bad = json.loads(cand("x"))
    bad["stance"]["aggression"] = 1.3
    assert validate_s2_sample(json.dumps(bad), s, replay=False).reason == "schema_invalid"


# ==========================================================================
# 8. multi-teacher routing
# ==========================================================================
def _stub(tag: str, seen: list[str]) -> http.server.HTTPServer:
    reply = json.dumps({"reasoning": f"{tag}: watching", "mode": "silent", "intent": "hold_position",
                        "stance": {"fear": 0.1, "trust": 0.5, "urgency": 0.2, "aggression": 0.05},
                        "target_id": None, "say": None})

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append(body["model"])
            payload = json.dumps({"choices": [{"message": {"content": "<think>hm</think>\n" + reply}}]}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args: Any) -> None:
            return

    srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    return srv


def test_router_distributes_by_weight_and_keeps_pairs_on_one_teacher() -> None:
    t_a, t_b = MockTeacher(1), MockTeacher(2)
    t_a.name, t_b.name = "a", "b"
    router = TeacherRouter([t_a, t_b], [3.0, 1.0], seed=0)
    snaps = sample_snapshots(per_regime=1, regimes=["deception_persuasion", "busy_npc_bark_discipline"],
                             worlds=["saltmere_wharf", "redrock_basin"], seeds_per_regime=2, contrastive_rate=1.0)
    picks = [router.pick(s).name for s in snaps]
    groups: dict[str, set[str]] = {}
    for s, p in zip(snaps, picks):
        if s.contrastive_group_id:
            groups.setdefault(s.contrastive_group_id, set()).add(p)
    assert groups and all(len(v) == 1 for v in groups.values())
    keys = [f"scene-{i}" for i in range(400)]
    from types import SimpleNamespace
    share = sum(router.pick(SimpleNamespace(route_key=k)).name == "a" for k in keys) / len(keys)  # type: ignore[arg-type]
    assert 0.65 <= share <= 0.85
    with pytest.raises(ValueError):
        TeacherRouter([t_a], [0.0])


def test_teachers_config_cli_routes_live_requests_and_logs_teacher_model(tmp_path: Path) -> None:
    seen_a: list[str] = []
    seen_b: list[str] = []
    srv_a, srv_b = _stub("A", seen_a), _stub("B", seen_b)
    cfg = tmp_path / "teachers.json"
    cfg.write_text(json.dumps([
        {"name": "qwen", "base_url": f"http://127.0.0.1:{srv_a.server_port}/v1", "model": "qwen3-32b",
         "api_key_env": "NPC_BENCH_TEST_KEY_A", "weight": 1},
        {"name": "raon", "base_url": f"http://127.0.0.1:{srv_b.server_port}/v1", "model": "raon-1-mini",
         "api_key_env": "NPC_BENCH_TEST_KEY_B", "weight": 1}]))
    router = load_teachers_config(cfg)
    assert [t.model for t in router.teachers] == ["qwen3-32b", "raon-1-mini"]   # type: ignore[attr-defined]
    out = tmp_path / "live.jsonl"
    try:
        code = pipeline_main(["--mode", "live", "--teachers-config", str(cfg), "--count", "8", "--worlds",
                              "saltmere_wharf,sector9_relay", "--multiturn-ratio", "0", "--candidates", "1",
                              "--no-replay", "--out", str(out)])
    finally:
        srv_a.shutdown()
        srv_b.shutdown()
    assert code == 0
    rows = [json.loads(x) for x in out.read_text(encoding="utf-8").splitlines()]
    assert rows and {r["teacher_model"] for r in rows} == {"qwen3-32b", "raon-1-mini"}
    assert seen_a and seen_b and set(seen_a) == {"qwen3-32b"} and set(seen_b) == {"raon-1-mini"}
    report = json.loads((tmp_path / "live_report.json").read_text())
    assert set(report["teacher_models"]) == {"qwen3-32b", "raon-1-mini"}


def test_pipeline_report_counts_chains_and_pairs() -> None:
    res = run_pipeline(MockTeacher(0), per_regime=1, candidates=5, seed=0, regimes=["deception_persuasion"],
                       worlds=["saltmere_wharf", "ring4_quarantine"], contrastive_rate=1.0, audience_pairs=1,
                       chains=2, replay=False)
    rep = res.report
    assert rep["chains"]["n"] == 2 and rep["chains"]["complete_3plus"] >= 1
    assert rep["audience_pairs"] == 1 and rep["personality_pairs"] == 1
    assert all(r.get("teacher_model") == "mock" for r in res.rows)

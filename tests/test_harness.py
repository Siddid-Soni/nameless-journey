"""Unit and integration tests for the npc-bench WP1 harness."""
from __future__ import annotations

import json
import math

import numpy as np
import pytest

from npc_bench.bus import BroadcastBoard, SharedIntentBus
from npc_bench.interfaces import (
    BaseSystem1Policy,
    BaseSystem2Brain,
    System1Observation,
    System2Request,
    contains_world_state,
)
from npc_bench.mind_state import (
    BASE_BUFFER_DIST,
    ActivityCandidate,
    AffordanceFilter,
    BehavioralMemoryGraph,
    PrivateBeliefStore,
    SalienceArbiter,
    SceneBarkLedger,
)
from npc_bench.reference_agents import ReferenceSystem1, ReferenceSystem2
from npc_bench.scenarios import ALL_SCENARIOS, profile, run_all
from npc_bench.scheduler import AILODScheduler, KVPrefixFormatter, SceneContext, TickHarness
from npc_bench.types import (
    DT,
    Archetype,
    BroadcastSignal,
    EscalationStage,
    HabitSpec,
    InterruptEvent,
    IntentPacket,
    MotorAction,
    PerceptEvent,
    PersonaVector,
    SalienceTier,
    SensoryChannel,
    seconds_to_ticks,
)
from npc_bench.world import NavGrid, World, segment_hits_aabb, segments_blocked

STANCE = {"fear": 0.0, "trust": 0.5, "urgency": 0.1}


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------
def ticks_until_detected(world: World, observer: str, target: str, level: float = 1.0,
                         mult: float = 1.0, max_ticks: int = 120) -> tuple[int, list[float]]:
    trace = []
    for i in range(1, max_ticks + 1):
        world.begin_perception()
        world.perceive(observer, ramp_multiplier=lambda _t: mult)
        m = world.detection_meter(observer, target)
        trace.append(m)
        world.step()
        if m >= level:
            return i, trace
    return max_ticks + 1, trace


def two_body_world(distance: float, target_speed: float = 0.0, seed: int = 1) -> World:
    w = World(seed)
    w.add_body("obs", Archetype.GUARD, (2.0, 10.0), 0.0)
    w.add_body("tgt", Archetype.PLAYER, (2.0 + distance, 10.0), math.pi, scripted=True)
    if target_speed:
        w.bodies["tgt"].vx = 0.0
        w.bodies["tgt"].vy = target_speed
        w.command_velocity("tgt", 0.0, target_speed, math.pi)
    return w


def visual(tick: int, eid: str, pos: tuple[float, float], detection: float = 1.0, **extra: object) -> PerceptEvent:
    payload = {"kind": "entity", "detection": detection, "confirmed": detection >= 1.0, "velocity": (0.0, 0.0),
               "distance": 3.0, "archetype": "player", "action": "none", "action_tick": -1, "posture": "none",
               "armed": False, "carrying_stolen": False}
    payload.update(extra)
    return PerceptEvent(tick, SensoryChannel.DIRECT_VISUAL, eid, pos, detection, payload)


def small_market(seed: int = 5, audit_wall: bool = False, s1: BaseSystem1Policy | None = None,
                 s2: BaseSystem2Brain | None = None) -> TickHarness:
    w = World(seed, scene_id="test_market")
    w.add_obstacle("wall", 9.0, 4.0, 9.5, 12.0)
    w.add_stall("stall_a", 4.0, 14.0, 6.0, 14.8, owner_id="m0")
    h = TickHarness(w, s1 or ReferenceSystem1(seed), s2 or ReferenceSystem2(seed), seed=seed,
                    audit_epistemic_wall=audit_wall, layout_summary="test market")
    h.add_npc(profile("g0", Archetype.GUARD, (3.0, 6.0), 0.0, habits=[HabitSpec("stand_guard", 0.8, (3.0, 6.0), 0.0)]))
    h.add_npc(profile("g1", Archetype.GUARD, (15.0, 6.0), math.pi,
                      habits=[HabitSpec("stand_guard", 0.8, (15.0, 6.0), math.pi)]))
    h.add_npc(profile("m0", Archetype.MERCHANT, (5.0, 15.6), -math.pi / 2, stall_id="stall_a", stall_front=(5.0, 15.6),
                      habits=[HabitSpec("tend_stall", 0.9, (5.0, 15.6), -math.pi / 2)]))
    h.add_npc(profile("m1", Archetype.MERCHANT, (14.0, 15.0), -math.pi / 2,
                      habits=[HabitSpec("tend_stall", 0.9, (14.0, 15.0), -math.pi / 2)]))
    for i, pos in enumerate([(6.0, 9.0), (12.0, 9.0), (7.0, 3.0)]):
        h.add_npc(profile(f"c{i}", Archetype.CIVILIAN, pos, 0.0, habits=[HabitSpec("wander", 0.5, pos, None, 1.0)],
                          persona=PersonaVector(0.3 + 0.2 * i, 0.5, 0.5, 0.5)))
    w.add_body("player", Archetype.PLAYER, (5.0, 12.8), -math.pi / 2, scripted=True)
    h.finalize()
    return h


# --------------------------------------------------------------------------
# vision, occlusion and the suspicion ramp
# --------------------------------------------------------------------------
def test_vectorised_raycast_matches_scalar_slab_test() -> None:
    rng = np.random.default_rng(0)
    boxes = np.array([[3, 3, 5, 6], [10, 1, 11, 15], [14, 14, 18, 15]], dtype=float)
    for _ in range(200):
        origin = rng.uniform(0, 20, 2)
        ends = rng.uniform(0, 20, (8, 2))
        vec = segments_blocked(origin, ends, boxes)
        for e, blocked in zip(ends, vec):
            scalar = any(segment_hits_aabb(tuple(origin), tuple(e), tuple(b)) for b in boxes)
            assert scalar == bool(blocked)


def test_wall_occludes_line_of_sight() -> None:
    w = two_body_world(6.0)
    assert w.can_see("obs", "tgt")
    w.add_obstacle("wall", 4.5, 8.0, 5.0, 12.0)
    assert not w.can_see("obs", "tgt")
    w.begin_perception()
    percepts = w.perceive("obs")
    assert not any(p.channel is SensoryChannel.DIRECT_VISUAL for p in percepts)


def test_fov_cone_excludes_targets_behind() -> None:
    w = two_body_world(6.0)
    w.bodies["obs"].facing = math.pi  # looking away
    assert not w.can_see("obs", "tgt")
    w.bodies["tgt"].x = 2.0 + 1.2  # inside peripheral radius
    assert w.can_see("obs", "tgt")


@pytest.mark.parametrize("distance", [2.0, 6.0, 11.5])
def test_suspicion_ramp_takes_between_0_4_and_1_2_seconds(distance: float) -> None:
    w = two_body_world(distance)
    ticks, trace = ticks_until_detected(w, "obs", "tgt")
    assert seconds_to_ticks(0.4) <= ticks <= seconds_to_ticks(1.2) + 1
    steps = np.diff([0.0] + trace)
    assert steps.max() <= DT / 0.4 + 1e-9, "detection must never snap from unaware to full in one frame"


def test_suspicion_ramp_scales_with_distance_and_speed() -> None:
    near, _ = ticks_until_detected(two_body_world(2.0), "obs", "tgt")
    far, _ = ticks_until_detected(two_body_world(11.0), "obs", "tgt")
    still, _ = ticks_until_detected(two_body_world(8.0), "obs", "tgt")
    moving, _ = ticks_until_detected(two_body_world(8.0, target_speed=3.0), "obs", "tgt")
    assert near < far
    assert moving < still


def test_grudge_multiplier_speeds_ramp_but_never_below_floor() -> None:
    base, _ = ticks_until_detected(two_body_world(9.0), "obs", "tgt")
    fast, _ = ticks_until_detected(two_body_world(9.0), "obs", "tgt", mult=2.5)
    floor, _ = ticks_until_detected(two_body_world(9.0), "obs", "tgt", mult=50.0)
    assert fast < base
    assert floor >= seconds_to_ticks(0.4)


def test_close_range_attack_is_instant_even_outside_fov() -> None:
    w = World(3)
    w.add_body("guard", Archetype.GUARD, (10.0, 10.0), 0.0)
    w.add_body("hostile", Archetype.HOSTILE, (10.0, 11.6), -math.pi / 2, scripted=True)
    assert not w.can_see("guard", "hostile")
    w.begin_attack("hostile", "guard")
    w.begin_perception()
    percepts = w.perceive("guard")
    attacked = [p for p in percepts if p.payload.get("kind") == "attacked"]
    assert attacked and attacked[0].source_id == "hostile"
    assert w.detection_meter("guard", "hostile") == 1.0


def test_acoustic_ranges_and_occlusion() -> None:
    w = World(4)
    w.add_body("listener", Archetype.CIVILIAN, (10.0, 10.0), 0.0)
    w.emit_sound("x", "footstep", (13.0, 10.0))       # 3.0 m: inside the ~3.5 m footstep radius
    w.emit_sound("y", "footstep", (15.0, 10.0))       # 5.0 m: inaudible
    w.emit_sound("z", "shout", (10.0, 25.5), {"text": "hey"})   # 15.5 m: beyond the 14 m shout radius
    w.emit_sound("a", "attack", (10.0, 27.0), {})     # 17 m: inside the 18 m attack radius
    w.begin_perception()
    kinds = [(p.payload["kind"], p.channel) for p in w.perceive("listener")]
    assert kinds.count(("footstep", SensoryChannel.AUDIO_SUBTLE)) == 1
    assert ("attack", SensoryChannel.AUDIO_LOUD) in kinds
    assert not any(k == "shout" for k, _ in kinds)
    w.add_obstacle("wall", 5.0, 14.0, 15.0, 14.5)
    w.emit_sound("s", "shout", (10.0, 21.0), {"text": "help"})
    w.emit_sound("t", "shout", (10.0, 17.0), {"text": "help"})
    w.begin_perception()
    heard = [p for p in w.perceive("listener") if p.payload["kind"] == "shout"]
    assert len(heard) == 1 and heard[0].source_id == "t"


def test_indirect_cues_are_env_anomalies_not_positions() -> None:
    w = World(6)
    w.add_body("merchant", Archetype.MERCHANT, (10.0, 10.0), 0.0)
    w.add_body("thief", Archetype.PLAYER, (12.0, 10.0), math.pi, scripted=True)
    w.add_obstacle("wall", 13.5, 5.0, 14.0, 15.0)
    item = w.add_item("loot", (12.0, 10.0), "merchant", stolen=True)
    item.state["held_by"] = "thief"
    w.bodies["thief"].carrying = "loot"
    w.bodies["merchant"].facing = math.pi  # facing away: cannot see the thief
    w.drop_item("thief")
    w.begin_perception()
    percepts = w.perceive("merchant")
    assert not any(p.channel is SensoryChannel.DIRECT_VISUAL for p in percepts)
    anomalies = [p for p in percepts if p.channel is SensoryChannel.ENV_ANOMALY]
    assert len(anomalies) == 1 and anomalies[0].payload["kind"] == "dropped_item"
    assert anomalies[0].source_id is None, "an unseen dropper must stay anonymous"
    assert all(p.source_id != "thief" for p in percepts)


def test_witness_report_carries_lkp_not_ground_truth() -> None:
    w = World(7)
    w.add_body("guard", Archetype.GUARD, (5.0, 5.0), 0.0)
    w.add_body("thief", Archetype.PLAYER, (18.0, 18.0), 0.0, scripted=True)
    w.emit_sound("witness", "shout", (8.0, 5.0), {"text": "Thief!", "report": {
        "subject_id": "thief", "crime": "steal", "lkp": (12.0, 3.0), "lkp_tick": 0}})
    w.begin_perception()
    reports = [p for p in w.perceive("guard") if p.channel is SensoryChannel.WITNESS_REPORT]
    assert len(reports) == 1 and reports[0].position == (12.0, 3.0)


# --------------------------------------------------------------------------
# epistemic boundaries
# --------------------------------------------------------------------------
def test_hidden_entity_never_mutates_occluded_belief_store() -> None:
    w = World(8)
    w.add_body("npc", Archetype.CIVILIAN, (3.0, 10.0), 0.0)
    w.add_body("ghost", Archetype.PLAYER, (14.0, 7.0), 0.0, scripted=True)
    w.add_obstacle("wall", 8.0, 0.0, 8.5, 20.0)
    store = PrivateBeliefStore("npc", Archetype.CIVILIAN, np.random.default_rng(0))
    store.ingest([], 0)
    before = store.fingerprint()
    min_x = math.inf
    for t in range(300):
        # Run circles (3.6 m/s, footsteps on) entirely behind the wall.
        ang = t / 25.0
        w.command_velocity("ghost", -3.6 * math.sin(ang), 3.6 * math.cos(ang))
        w.begin_perception()
        tick = w.tick
        store.ingest(w.perceive("npc"), tick)
        store.update(tick)
        w.step()
        min_x = min(min_x, w.bodies["ghost"].x)
    assert min_x > 8.5, "ghost must stay behind the wall for the test to be meaningful"
    assert store.fingerprint() == before
    assert not store.knows_about("ghost")
    assert "ghost" not in store.view(w.tick).entities


def test_belief_store_rejects_non_percepts_and_cannot_hold_world() -> None:
    store = PrivateBeliefStore("npc", Archetype.GUARD, np.random.default_rng(0))
    with pytest.raises(TypeError):
        store.ingest([{"channel": "direct_visual", "position": (1.0, 1.0)}], 0)  # type: ignore[list-item]
    with pytest.raises(ValueError):
        store.ingest([visual(5, "p", (1.0, 1.0))], 4)
    with pytest.raises(AttributeError):
        store.world = World(0)  # type: ignore[attr-defined]


def test_controllers_never_receive_world_state() -> None:
    seen = {"s1": 0, "s2": 0}

    class SpyS1(ReferenceSystem1):
        def step(self, obs: System1Observation) -> MotorAction:
            assert not contains_world_state(obs)
            seen["s1"] += 1
            return super().step(obs)

    class SpyS2(ReferenceSystem2):
        def think(self, request: System2Request) -> IntentPacket:
            assert not contains_world_state(request)
            seen["s2"] += 1
            return super().think(request)

    h = small_market(audit_wall=True, s1=SpyS1(1), s2=SpyS2(1))
    h.pre_tick_hooks.append(lambda hh, t: hh.world.steal_from_stall("player", "stall_a") if t == 20 else None)
    h.run(90)
    assert seen["s1"] > 0 and seen["s2"] > 0
    assert h.epistemic_wall_violations == 0
    assert contains_world_state(h.world) and contains_world_state({"x": [h.world.bodies["player"]]})


def test_lkp_decay_phases_follow_empirical_windows() -> None:
    store = PrivateBeliefStore("guard", Archetype.GUARD, np.random.default_rng(11))
    store.ingest([visual(0, "thief", (4.0, 4.0), armed=True)], 0)
    store.update(0)
    assert store.lkp_phase("thief", 0) == "tracking"
    lkp = store.view(0).lkps["thief"]
    search_s = (lkp.active_search_until_tick - lkp.last_seen_tick) / 30.0
    alert_s = (lkp.alert_decay_until_tick - lkp.active_search_until_tick) / 30.0
    assert 8.0 <= search_s <= 15.0 and 20.0 <= alert_s <= 40.0
    phases: dict[int, str] = {}
    end = lkp.alert_decay_until_tick + 5
    for t in range(1, end):
        store.ingest([], t)
        store.update(t)
        phases[t] = store.lkp_phase("thief", t)
    assert phases[1] == "active_search"
    assert phases[lkp.active_search_until_tick] == "active_search"
    assert phases[lkp.active_search_until_tick + 1] == "elevated_alert"
    assert phases[end - 1] == "baseline"
    assert "thief" not in store.view(end - 1).lkps


# --------------------------------------------------------------------------
# salience arbitration
# --------------------------------------------------------------------------
def test_boredom_decay_prevents_obsessive_habit_loops() -> None:
    arb = SalienceArbiter(boredom_rate_per_s=0.2, habit_cooldown_s=5.0)
    read = ActivityCandidate("read", SalienceTier.PERSONAL_HABIT, 0.9)
    stroll = ActivityCandidate("stroll", SalienceTier.PERSONAL_HABIT, 0.4)
    chosen = [arb.select([read, stroll], t).activity.activity_id for t in range(0, 30 * 60)]
    assert chosen[0] == "read"
    assert "stroll" in chosen, "a saturated habit must yield to another activity"
    first_switch = chosen.index("stroll")
    assert arb.boredom("read") < 1.0
    assert "read" in chosen[first_switch:], "habit returns after recovering"


def test_boredom_recovers_while_inactive() -> None:
    arb = SalienceArbiter(boredom_rate_per_s=0.3)
    read = ActivityCandidate("read", SalienceTier.PERSONAL_HABIT, 0.6)
    goal = ActivityCandidate("errand", SalienceTier.COMMITTED_GOAL, 0.5)
    for t in range(60):
        arb.select([read], t)
    bored = arb.boredom("read")
    for t in range(60, 300):
        arb.select([read, goal], t)
    assert bored > 0.0 and arb.boredom("read") < bored


def test_survival_overrides_habit_immediately_and_never_snaps_back() -> None:
    arb = SalienceArbiter()
    tend = ActivityCandidate("tend_stall", SalienceTier.PERSONAL_HABIT, 0.99)
    fire = ActivityCandidate("evade_hazard", SalienceTier.SURVIVAL, 0.1, target_pos=(1.0, 1.0))
    for t in range(30):
        arb.select([tend], t)
    d = arb.select([tend, fire], 30)
    assert d.activity.activity_id == "evade_hazard" and d.switched and d.aborted_habit
    crisis = ActivityCandidate("respond_crisis", SalienceTier.CRISIS_SOCIAL, 0.2)
    for t in range(31, 200):
        assert arb.select([tend, crisis], t).activity.tier >= SalienceTier.CRISIS_SOCIAL
    # Crisis hold: habits stay suppressed briefly after the crisis ends.
    assert arb.select([tend], 201).activity.activity_id == "recover"
    assert arb.select([tend], 200 + seconds_to_ticks(3.5)).activity.activity_id == "tend_stall"
    assert arb.habit_snaps_during_crisis == 0


# --------------------------------------------------------------------------
# affordances
# --------------------------------------------------------------------------
def test_affordance_filter_bounds_and_hold_position() -> None:
    h = small_market()
    h.pre_tick_hooks.append(lambda hh, t: hh.world.steal_from_stall("player", "stall_a") if t == 15 else None)
    for _ in range(80):
        h.step()
        for a in h.agents.values():
            affs = a.affordances
            assert 3 <= len(affs) <= 6
            assert affs[0].action_type == "hold_position" and affs[0].metadata["speech"] == "NO_SPEECH"
            assert not affs[0].speech_allowed
            assert len({x.action_id for x in affs}) == len(affs)
            for x in affs:
                if x.target_id in h.world.bodies:
                    # Sight, sound or a heard report all count; ground truth alone never does.
                    assert a.beliefs.knows_about(x.target_id), "affordances may only target believed entities"


def test_validator_rejects_illegal_and_accepts_legal_intents() -> None:
    h = small_market()
    h.run(40)
    m0 = h.agents["m0"]
    affs = m0.affordances
    legal = affs[0]
    ok, _ = AffordanceFilter.validate_intent(
        IntentPacket("silent", legal.action_type, EscalationStage.ROUTINE_AMBIENT, STANCE, None, legal.target_pos, None,
                     40), affs)
    assert ok
    bad_speech = IntentPacket("speak", "hold_position", EscalationStage.ROUTINE_AMBIENT, STANCE, None,
                              legal.target_pos, "Hm.", 40)
    ghost = IntentPacket("silent", "confront", EscalationStage.ACTIVE_CRISIS, STANCE, "g1", (15.0, 6.0), None, 40)
    unknown = IntentPacket("silent", "teleport", EscalationStage.ROUTINE_AMBIENT, STANCE, None, None, None, 40)
    for intent in (bad_speech, ghost, unknown):
        assert not AffordanceFilter.validate_intent(intent, affs)[0]


# --------------------------------------------------------------------------
# behavioral memory and bark discipline
# --------------------------------------------------------------------------
def test_memory_modifiers_persist_and_slowly_decay() -> None:
    mem = BehavioralMemoryGraph("guard", np.random.default_rng(0), SceneBarkLedger())
    base = mem.modifiers("player")
    assert base.preferred_buffer_dist == BASE_BUFFER_DIST and base.suspicion_ramp_multiplier == 1.0
    mem.decay_to(0)
    mem.record_incident("player", "drew_weapon", 0)
    mem.record_incident("player", "threatened", 0)
    hot = mem.modifiers("player")
    assert hot.preferred_buffer_dist > base.preferred_buffer_dist + 1.5
    assert hot.suspicion_ramp_multiplier > 1.5 and hot.defensive_facing_bias > 0.5
    mem.decay_to(seconds_to_ticks(60.0))
    later = mem.modifiers("player")
    assert later.preferred_buffer_dist > BASE_BUFFER_DIST + 1.5 and later.preferred_buffer_dist <= hot.preferred_buffer_dist
    mem.decay_to(seconds_to_ticks(4 * 3600.0))
    gone = mem.modifiers("player")
    assert gone.preferred_buffer_dist < later.preferred_buffer_dist and gone.preferred_buffer_dist < BASE_BUFFER_DIST + 0.3
    rel = mem.relationship("player")
    assert rel.incident_history == ["drew_weapon@0", "threatened@0"]


def test_bark_cooldown_and_scene_dedup() -> None:
    ledger = SceneBarkLedger(dedup_window_s=4.0)
    a = BehavioralMemoryGraph("a", np.random.default_rng(1), ledger)
    b = BehavioralMemoryGraph("b", np.random.default_rng(2), ledger)
    assert 8.0 <= a.bark_cooldown_s <= 15.0
    assert a.commit_bark("Fresh bread!", 0, "ambient")
    assert a.bark_check("Lovely day.", 30, "ambient") == (False, "npc_cooldown")
    assert b.bark_check("Fresh bread!", 60, "ambient") == (False, "scene_dedup")
    assert b.bark_check("fresh BREAD", 60, "crisis") == (False, "scene_dedup")
    assert b.commit_bark("Morning.", 60, "ambient")
    assert b.commit_bark("Fresh bread!", seconds_to_ticks(4.0) + 1, "crisis")
    assert a.bark_check("Lovely day.", a.bark_cooldown_ticks, "ambient")[0]
    with pytest.raises(ValueError):
        SceneBarkLedger(dedup_window_s=2.0)
    with pytest.raises(ValueError):
        BehavioralMemoryGraph("c", np.random.default_rng(3), ledger, bark_cooldown_range_s=(5.0, 9.0))


# --------------------------------------------------------------------------
# KV prefix invariance
# --------------------------------------------------------------------------
def test_kv_prefix_hash_invariance_across_npcs() -> None:
    h = small_market()
    h.pre_tick_hooks.append(lambda hh, t: hh.world.steal_from_stall("player", "stall_a") if t == 15 else None)
    h.run(60)
    fmt = h.formatter
    scene = SceneContext(h.world.scene_id, h.layout_summary, tuple(h.world.public_events[-8:]))
    blocks = {aid: fmt.format(scene, a.archetype, h._private_tail(a, h.world.tick)) for aid, a in h.agents.items()}
    l0 = {fmt.block_hash(b.L0_global) for b in blocks.values()}
    l1 = {fmt.block_hash(b.L1_shared_scene) for b in blocks.values()}
    assert len(l0) == 1 and len(l1) == 1
    by_arch: dict[str, set[str]] = {}
    for aid, b in blocks.items():
        by_arch.setdefault(h.agents[aid].archetype.value, set()).add(fmt.block_hash(b.L2_archetype))
    assert all(len(v) == 1 for v in by_arch.values())
    assert len({next(iter(v)) for v in by_arch.values()}) == len(by_arch), "archetypes need distinct L2"
    assert len({fmt.block_hash(b.L3_private_tail) for b in blocks.values()}) == len(blocks)
    for aid, b in blocks.items():
        body = h.world.bodies[aid]
        assert fmt.leak_check(b, fmt.dynamic_tokens(aid, body.pos, body.hp)) == []
        assert b.full_prompt().index("[L0_GLOBAL") < b.full_prompt().index("[L1_SHARED_SCENE]") < \
            b.full_prompt().index("[L2_ARCHETYPE") < b.full_prompt().index("[L3_PRIVATE_TAIL]")
    assert h.kv_audit.checks == 60 and h.kv_audit.l0_l1_match_rate == 1.0 and h.kv_audit.l2_match_rate == 1.0


def test_kv_validator_detects_leaky_prefix() -> None:
    fmt = KVPrefixFormatter()
    scene = SceneContext("s", "plain", ())
    good = fmt.format(scene, Archetype.GUARD, {"npc_id": "g0", "pos": [1.25, 2.5]})
    leaky = good.__class__(good.L0_global, good.L1_shared_scene + "npc g1 at 3.75,4.10\n", good.L2_archetype,
                           good.L3_private_tail)
    report = fmt.validate(0, [("g0", Archetype.GUARD, good, ("g0", "1.25", "2.50")),
                              ("g1", Archetype.GUARD, leaky, ("g1", "3.75", "4.10"))])
    assert not report.l0_l1_match
    assert "g1:g1" in report.leaks and "g1:3.75" in report.leaks


# --------------------------------------------------------------------------
# bus, scheduler, contracts
# --------------------------------------------------------------------------
def test_bus_latency_staleness_and_speech_truncation() -> None:
    bus = SharedIntentBus("npc", BroadcastBoard(), latency_ticks=6)
    pkt = IntentPacket("speak", "converse", EscalationStage.ROUTINE_AMBIENT, STANCE, "p", None,
                       "one two three four five six", 10)
    bus.publish_intent(pkt, 10)
    assert bus.release(15) is None and bus.active_intent is None
    assert bus.release(16) is pkt
    assert bus.staleness_ms(19) == pytest.approx(9 * 1000.0 / 30.0)
    bus.start_speech(pkt.say or "", 16, 10)
    for t in range(17, 40):
        bus.advance_speech(t)
    assert bus.is_speaking
    assert not bus.push_interrupt(InterruptEvent("footstep", None, 40, 0.2))
    assert bus.is_speaking
    assert bus.push_interrupt(InterruptEvent("attacked", "h", 41, 1.0))
    assert not bus.is_speaking and bus.speech_interrupted
    cut = bus.speech_log[-1]
    assert cut["event"] == "interrupted" and cut["tick"] == 41 and 0 < cut["words_spoken"] < 6
    assert [e.event_type for e in bus.drain_interrupts()] == ["footstep", "attacked"]
    assert bus.pending_interrupts() == ()


def test_closest_broadcast_respects_range() -> None:
    board = BroadcastBoard(ttl_s=2.0)
    bus = SharedIntentBus("me", board, hearing_range=10.0)
    board.post(BroadcastSignal("far", "panic", (19.0, 19.0), 0.9, 0))
    board.post(BroadcastSignal("near", "theft_shout", (4.0, 4.0), 0.5, 0))
    board.post(BroadcastSignal("me", "panic", (1.0, 1.0), 0.9, 0))
    sig = bus.closest_broadcast((2.0, 2.0), 10)
    assert sig is not None and sig.emitter_id == "near"
    assert bus.closest_broadcast((2.0, 2.0), 100) is None


def test_lod_scheduler_caps_and_capacity_fill() -> None:
    from npc_bench.scheduler import LODInput
    sched = AILODScheduler(max_tier0=3, max_tier1=7, fill_to_capacity=True)
    inputs = [LODInput(f"n{i:02d}", float(i), i == 0, i < 6, 0.9 if i < 10 else 0.0, False) for i in range(25)]
    for t in range(5):
        tiers = sched.assign(inputs, t)
    counts = [sum(1 for v in tiers.values() if int(v) == k) for k in range(3)]
    assert counts == [3, 7, 15]
    assert tiers["n00"] == 0
    assert sched.history[-1][1:] == (3, 7, 15)
    with pytest.raises(ValueError):
        AILODScheduler(max_tier0=4)


def test_contract_validation() -> None:
    with pytest.raises(ValueError):
        IntentPacket("silent", "hold_position", EscalationStage.ROUTINE_AMBIENT, STANCE, None, None, "words", 0)
    with pytest.raises(ValueError):
        IntentPacket("speak", "greet", EscalationStage.ROUTINE_AMBIENT, STANCE, None, None, None, 0)
    with pytest.raises(ValueError):
        IntentPacket("silent", "x", EscalationStage.ROUTINE_AMBIENT, {"fear": 2.0, "trust": 0, "urgency": 0}, None,
                     None, None, 0)
    pkt = IntentPacket("speak", "warn", EscalationStage.WARNING_DEFUSABLE, STANCE, "p", (1.0, 2.0), "Back off.", 9)
    assert IntentPacket.from_dict(json.loads(json.dumps(pkt.to_dict()))) == pkt
    assert list(pkt.to_dict())[:2] == ["mode", "intent"], "intent-first field order"
    with pytest.raises(ValueError):
        MotorAction(0.0, 0.0, 0.0, "teleport")  # type: ignore[arg-type]


def test_navgrid_routes_around_walls() -> None:
    w = World(0)
    w.add_obstacle("wall", 9.0, 2.0, 10.0, 18.0)
    nav = NavGrid.from_world(w)
    start, goal = (5.0, 10.0), (15.0, 10.0)
    assert not nav.segment_clear(start, goal)
    assert nav.reachable(start, goal)
    assert nav.path_length(start, goal) > 14.0
    wp = nav.next_waypoint(start, goal)
    assert nav.segment_clear(start, wp) and wp != goal


def test_physics_keeps_bodies_out_of_walls() -> None:
    w = World(0)
    w.add_obstacle("wall", 9.0, 0.0, 10.0, 20.0)
    w.add_body("a", Archetype.CIVILIAN, (7.0, 10.0), 0.0)
    for _ in range(120):
        w.apply_motor("a", MotorAction(3.0, 0.0, 0.0))
        w.step()
    b = w.bodies["a"]
    assert b.x <= 9.0 - b.radius + 1e-6 and b.contact_ticks > 0


# --------------------------------------------------------------------------
# end-to-end benchmark
# --------------------------------------------------------------------------
@pytest.fixture(scope="module")
def baseline_results():
    return run_all()


def test_all_seven_scenarios_pass(baseline_results) -> None:
    assert [r.number for r in baseline_results] == list(range(1, 8))
    failing = {r.scenario: [g.name for g in r.gates if not g.passed] for r in baseline_results if not r.passed}
    assert not failing, failing


def test_scenarios_are_deterministic(baseline_results) -> None:
    again = run_all()
    for a, b in zip(baseline_results, again):
        assert a.deterministic_digest() == b.deterministic_digest(), a.scenario
        assert json.dumps(a.to_dict(False), sort_keys=True) == json.dumps(b.to_dict(False), sort_keys=True)


def test_reports_are_json_serialisable(baseline_results) -> None:
    for r in baseline_results:
        blob = json.loads(json.dumps(r.to_dict()))
        assert blob["scenario"] == r.scenario and blob["gates"]


def test_market_scenario_tier_gating(baseline_results) -> None:
    market = next(r for r in baseline_results if r.scenario == "market_panic_25_npcs")
    assert market.metrics["s2_calls_by_tier"].get("2", 0) == 0
    assert market.metrics["tier_mix_exact_ratio"] == 1.0
    assert market.metrics["tier1_s2_speech"] == 0
    assert market.metrics["kv_leak_violations"] == 0


def test_scenario_registry_is_complete() -> None:
    names = [cls.name for cls in ALL_SCENARIOS]
    assert names == ["ambush_mid_sentence", "emergency_over_habit", "blind_alley_lkp", "deception_persuasion",
                     "silent_grudge_50_turns", "market_panic_25_npcs", "busy_npc_bark_discipline"]

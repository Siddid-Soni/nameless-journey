"""Automated System-1 trajectory factory: randomized 30 Hz episodes -> Colab-ready ``.npz``.

Usage::

    python -m npc_bench.data_gen --episodes 1000 --out data/s1_train.npz [--workers 8]

Every episode is a freshly randomized 20 x 20 m scene driven by
:class:`~npc_bench.human_priors.HumanPriorSystem1` (System 1) and
:class:`~npc_bench.reference_agents.ReferenceSystem2` (System 2):

* **domain randomization** - wall / cover / stall / notice-board layouts,
  3-25 NPCs with random archetype mixes, per-NPC personality traits
  ``[bravery, irritability, curiosity, caution, loyalty]``, pre-existing
  grudges or trust toward the player, and 1-3 mid-episode surprise events
  (flank ambush, stolen item dropped, sudden shout, pestering, crowding,
  fire, weapon drawn near a guard);
* **injected intent staleness** - each NPC's SharedIntentBus latency is drawn
  from a mixture of 0 ms, 200-600 ms (typical SLM lag) and 800-1500 ms
  (spike lag) and re-drawn mid-episode; the encoder's ``PE(staleness_ms)``
  always sees the *true* bus staleness, which is also exported.

Exported arrays (``N`` = recorded NPC-frames)::

    obs              (N, OBS_DIM)            float32  egocentric features + cond
    cond             (N, COND_DIM)           float32  FiLM conditioning slice
    action_chunks    (N, 16, ACTION_DIM)     float32  next 16 actions, in the frame of the NPC heading at t
    chunk_mask       (N, 16)                 float32  1 = real step, 0 = padding past episode end
    interrupt_label  (N,)                    float32  y_interrupt target for beta_omega(s)
    episode_ids, npc_ids, archetype_ids, ticks   int32
    staleness_ms     (N,)                    float32  true bus staleness (-1 = no active intent)
    injected_latency_ms (N,)                 float32  System-2 latency injected for that NPC

WP2.5 ``--canon-mix`` (default on): each episode is additionally bound to one
:class:`~npc_bench.canon_pack.WorldCanon` drawn from ``--world-split`` (``train`` by default -
the ``eval_holdout`` world never enters training data unless explicitly requested for a held-out
validation file).  Card personas replace the random persona draws and named ally / rival ties seed
each NPC's behavioral memory, so System 1 sees realistic trait clusters and pre-existing grudge
graphs - as numbers only.  Canon casting uses its own RNG stream, so geometry, events and latencies
are identical with and without ``--canon-mix``.

WP2.6 ``--routine-ratio`` (default 0.20): that share of episodes are **calm living-world routine
episodes** - the world's ``activity_spots`` layout (mirrored / jittered), 4-16 NPCs running their own
self-directed errands with diverse ``pace`` / ``linger``, an occasional mid-episode world-beat shift
(``rain`` / ``dusk_curfew`` / ``police_cordon``) and casual stranger walk-ups (directions, a warning to
head home, a "that spot is closed").  Frames use the exact same ``.npz`` schema; the realism audit gains
routine statistics (cruising speed of low- vs high-pace cohorts, calm routine frame share, beat pivots).
Whether an episode is a routine episode uses its own RNG stream, so crisis episodes are unchanged.

Everything is a pure function of ``(seed, episode_id)``: the output is
bit-identical regardless of the number of worker processes.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

from .canon_pack import BAYVIEW_SPOTS, CanonBinding, apply_canon_cast, assign_canon_cast, get_world, list_world_ids
from .human_priors import HumanPriorSystem1, HumanPriorSystem1V3
from .interfaces import BaseSystem1Policy, System1Observation
from .metrics import gaze_lead_analysis, jerk_series, percentile, routine_motion_stats
from .mind_state import DEFAULT_DWELL_S
from .obs_encoder import (
    ACTION_DIM,
    ARCHETYPE_ORDER,
    COND_DIM,
    OBS_DIM,
    EgocentricObsEncoder,
    describe_layout,
    encode_action,
)
from .s1_v3_contract import (
    COND_V3_DIM,
    GATE_DIM_V3,
    MOTOR_DIM_V3,
    N_ACTIONS_V3,
    OBS_V3_DIM,
    S1_V3_ACTIONS,
    EgocentricObsEncoderV3,
    S1V3Context,
    contract_dict as s1_v3_contract_dict,
    encode_motor_v3,
)
from .reference_agents import ReferenceSystem2
from .scenarios import GENERIC_PURPOSES, ScriptedMover, blocked_line, spot_safe_obstacles
from .scheduler import TickHarness
from .types import (
    HOME_ACTIVITY_TYPES,
    MS_PER_TICK,
    TICK_HZ,
    ActivitySpot,
    Archetype,
    HabitSpec,
    MotorAction,
    NPCProfile,
    PersonaVector,
    RoutineStop,
    Vec2,
    clamp,
    v_dist,
    v_norm,
    v_sub,
)
from .world import NavGrid, World

CHUNK_LEN = 16
FORMAT_VERSION = "npc-bench-wp2-s1-v1"
EVENT_TYPES: tuple[str, ...] = ("flank_ambush", "theft_drop", "sudden_shout", "pester", "crowding", "hazard",
                                "weapon_draw")
LATENCY_MODES: tuple[str, ...] = ("zero", "typical", "spike")
INCIDENT_PRIORS: tuple[tuple[str, float], ...] = (
    ("threatened", 0.22), ("stole", 0.18), ("lied", 0.12), ("drew_weapon", 0.1), ("attacked", 0.08),
    ("friendly", 0.2), ("complied", 0.1),
)
ARCH_INDEX = {a: i for i, a in enumerate(ARCHETYPE_ORDER)}


def sample_latency_ms(rng: np.random.Generator) -> tuple[str, float]:
    """Mixture: 20% 0 ms, 55% 200-600 ms typical SLM lag, 25% 800-1500 ms spike."""
    u = float(rng.random())
    if u < 0.2:
        return "zero", 0.0
    if u < 0.75:
        return "typical", float(rng.uniform(200.0, 600.0))
    return "spike", float(rng.uniform(800.0, 1500.0))


# ==========================================================================
# Recording wrapper
# ==========================================================================
class RecordingSystem1(BaseSystem1Policy):
    """Wraps a System-1 policy; encodes every observation and logs the action taken."""

    def __init__(self, inner: BaseSystem1Policy, encoder: Optional[EgocentricObsEncoder] = None) -> None:
        super().__init__()
        self.inner = inner
        self.encoder = encoder or EgocentricObsEncoder()
        self.rows: list[tuple[str, int, float, float, MotorAction]] = []
        self.obs_rows: list[np.ndarray] = []
        self.cond_rows: list[np.ndarray] = []
        self.encode_ms: list[float] = []

    def step(self, obs: System1Observation) -> MotorAction:
        return self._step_batch_impl([obs])[0]

    def _step_batch_impl(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        t0 = time.perf_counter()
        enc = self.encoder.encode_batch(observations)
        self.encode_ms.append((time.perf_counter() - t0) * 1000.0)
        actions = self.inner.step_batch(observations)
        for o, a, row, crow in zip(observations, actions, enc.obs, enc.cond):
            st = o.intent_staleness_ms
            self.rows.append((o.npc_id, o.tick, o.self_facing, st if math.isfinite(st) else -1.0, a))
            self.obs_rows.append(row)
            self.cond_rows.append(crow)
        return actions


# ==========================================================================
# Episode construction
# ==========================================================================
@dataclass
class EpisodeSpec:
    episode_id: int
    seed: int
    ticks: int
    n_npcs: int
    counts: dict[str, int]
    n_walls: int
    n_cover: int
    events: list[tuple[int, str]]
    latency_modes: dict[str, str] = field(default_factory=dict)
    incidents: dict[str, list[str]] = field(default_factory=dict)
    world_id: Optional[str] = None
    tie_pairs: list[tuple[str, str, str, str]] = field(default_factory=list)
    kind: str = "crisis"                     # "crisis" | "routine" (WP2.6 living-world episode)


class _Layout:
    """Rejection-sampled non-overlapping static geometry."""

    def __init__(self, rng: np.random.Generator, world: World) -> None:
        self.rng = rng
        self.world = world
        self.boxes: list[tuple[float, float, float, float]] = []

    def free_box(self, w: float, h: float, margin: float = 0.9, tries: int = 60
                 ) -> Optional[tuple[float, float, float, float]]:
        W, H = self.world.width, self.world.height
        for _ in range(tries):
            x0 = float(self.rng.uniform(1.2, W - 1.2 - w))
            y0 = float(self.rng.uniform(1.2, H - 1.2 - h))
            box = (x0, y0, x0 + w, y0 + h)
            if all(box[2] + margin <= b[0] or b[2] + margin <= box[0] or box[3] + margin <= b[1] or
                   b[3] + margin <= box[1] for b in self.boxes):
                self.boxes.append(box)
                return box
        return None


def _free_point(rng: np.random.Generator, nav: NavGrid, taken: Sequence[Vec2], min_sep: float = 1.2,
                tries: int = 200, around: Optional[Vec2] = None, radius: float = 0.0) -> Optional[Vec2]:
    for _ in range(tries):
        if around is not None:
            ang = float(rng.uniform(-math.pi, math.pi))
            r = float(rng.uniform(0.3, radius))
            q = (around[0] + math.cos(ang) * r, around[1] + math.sin(ang) * r)
        else:
            q = (float(rng.uniform(1.0, nav.width - 1.0)), float(rng.uniform(1.0, nav.height - 1.0)))
        if nav.point_clear(q) and all(v_dist(q, p) >= min_sep for p in taken):
            return (round(q[0], 2), round(q[1], 2))
    return None


def _persona(rng: np.random.Generator, arch: Archetype) -> PersonaVector:
    u = lambda lo, hi: round(float(rng.uniform(lo, hi)), 3)  # noqa: E731
    if arch is Archetype.GUARD:
        bravery, caution = u(0.55, 0.95), u(0.15, 0.7)
    elif arch is Archetype.MERCHANT:
        bravery, caution = u(0.2, 0.7), u(0.3, 0.9)
    else:
        bravery, caution = u(0.05, 0.95), u(0.05, 0.95)
    return PersonaVector(bravery=bravery, vigilance=u(0.3, 0.8), sociability=u(0.2, 0.9), talkativeness=u(0.2, 0.8),
                         irritability=u(0.05, 0.95), curiosity=u(0.05, 0.95), caution=caution, loyalty=u(0.05, 0.95))


def build_episode(episode_id: int, seed: int, ticks: int = 240, min_npcs: int = 3, max_npcs: int = 25,
                  kv_audit_every: int = 60, canon_mix: bool = True, world_split: str = "train"
                  ) -> tuple[TickHarness, "EpisodeDirector", EpisodeSpec]:
    """Create one randomized scene (geometry, NPCs, memories, latencies, an event schedule and - with
    ``canon_mix`` - a world-canon cast drawn from ``world_split``)."""
    rng = np.random.default_rng([int(seed), int(episode_id), 0xE9])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    w = World(ep_seed, scene_id=f"gen_{episode_id:05d}")
    lay = _Layout(rng, w)
    n_walls = int(rng.integers(0, 4))
    for i in range(n_walls):
        length = float(rng.uniform(3.0, 7.0))
        box = lay.free_box(length, 0.4) if rng.random() < 0.5 else lay.free_box(0.4, length)
        if box is not None:
            w.add_obstacle(f"wall_{i}", *box, kind="wall")
    n_cover = int(rng.integers(1, 5))
    for i in range(n_cover):
        s = float(rng.uniform(0.8, 1.3))
        box = lay.free_box(s, s)
        if box is not None:
            w.add_obstacle(f"cover_{i}", *box, kind="cover")
    notice: Optional[tuple[float, float, float, float]] = None
    if rng.random() < 0.4:
        notice = lay.free_box(2.0, 0.3)
        if notice is not None:
            w.add_obstacle("notice_board", *notice, kind="notice", occludes=True)

    n = int(rng.integers(min_npcs, max_npcs + 1))
    n_guards = max(1, int(round(n * float(rng.uniform(0.1, 0.3)))))
    n_merch = min(6, int(round(n * float(rng.uniform(0.0, 0.3)))), max(0, n - n_guards - 1))
    stalls: list[tuple[str, tuple[float, float, float, float]]] = []
    for i in range(n_merch):
        box = lay.free_box(1.8, 0.8, margin=1.6)
        if box is None:
            break
        stalls.append((f"merchant_{i}", box))
    n_merch = len(stalls)
    h = TickHarness(w, RecordingSystem1(HumanPriorSystem1(ep_seed + 1)), ReferenceSystem2(ep_seed + 2), seed=ep_seed,
                    kv_audit_every=kv_audit_every, layout_summary=f"randomized scene {episode_id}")
    for mid, box in stalls:
        w.add_stall(f"stall_{mid}", *box, owner_id=mid)
    nav = NavGrid.from_world(w)
    taken: list[Vec2] = []
    profiles: list[NPCProfile] = []
    guard_posts: list[Vec2] = []
    for i in range(n_guards):
        pos = _free_point(rng, nav, taken, 1.5)
        if pos is None:
            continue
        taken.append(pos)
        guard_posts.append(pos)
        face = float(rng.uniform(-math.pi, math.pi))
        profiles.append(NPCProfile(f"guard_{i}", Archetype.GUARD, _persona(rng, Archetype.GUARD), pos, face,
                                   (HabitSpec("stand_guard", 0.8, pos, face),), landmarks=(("guard_post", pos),)))
    post_for = lambda p: (("guard_post", min(guard_posts, key=lambda g: v_dist(g, p))),) if guard_posts else ()  # noqa
    for mid, box in stalls:
        cx = (box[0] + box[2]) * 0.5
        front = None
        for fy, face in ((box[1] - 1.0, math.pi / 2), (box[3] + 1.0, -math.pi / 2)):
            if nav.point_clear((cx, fy)) and all(v_dist((cx, fy), p) >= 1.0 for p in taken):
                front = ((round(cx, 2), round(fy, 2)), face)
                break
        if front is None:
            continue
        taken.append(front[0])
        profiles.append(NPCProfile(mid, Archetype.MERCHANT, _persona(rng, Archetype.MERCHANT), front[0], front[1],
                                   (HabitSpec("tend_stall", float(rng.uniform(0.8, 0.95)), front[0], front[1]),),
                                   stall_id=f"stall_{mid}", stall_front=front[0], landmarks=post_for(front[0])))
    for i in range(max(0, n - len(profiles))):
        pos = _free_point(rng, nav, taken, 1.2)
        if pos is None:
            continue
        taken.append(pos)
        face = float(rng.uniform(-math.pi, math.pi))
        roll = float(rng.random())
        if notice is not None and roll < 0.15:
            anchor = (round((notice[0] + notice[2]) * 0.5 + float(rng.uniform(-0.6, 0.6)), 2), round(notice[1] - 0.6, 2))
            habit = HabitSpec("read_notice", float(rng.uniform(0.6, 0.9)), anchor, math.pi / 2) \
                if nav.point_clear(anchor) else HabitSpec("wander", 0.5, pos, None, 1.2)
        elif roll < 0.6:
            habit = HabitSpec("wander", 0.5, pos, None, float(rng.uniform(0.8, 2.0)))
        elif roll < 0.8:
            habit = HabitSpec("people_watch", 0.5, pos, face)
        else:
            habit = HabitSpec("rest", float(rng.uniform(0.5, 0.7)), pos, face)
        profiles.append(NPCProfile(f"civilian_{i:02d}", Archetype.CIVILIAN, _persona(rng, Archetype.CIVILIAN), pos, face,
                                   (habit,), landmarks=post_for(pos)))
    binding: Optional[CanonBinding] = None
    if canon_mix:
        crng = np.random.default_rng([int(seed), int(episode_id), 0xCA])
        worlds = list_world_ids(world_split)
        world_id = worlds[int(crng.integers(len(worlds)))]
        binding = assign_canon_cast(world_id, [(pr.npc_id, pr.archetype) for pr in profiles], crng,
                                    split=world_split)
        profiles = [replace(pr, persona=binding.cards[pr.npc_id].persona) for pr in profiles]
    for prof in profiles:
        h.add_npc(prof)
    if binding is not None:
        apply_canon_cast(h, binding)
    player_pos = _free_point(rng, nav, taken, 2.0) or (1.0, 1.0)
    w.add_body("player", Archetype.PLAYER, player_pos, float(rng.uniform(-math.pi, math.pi)), scripted=True,
               max_speed=4.2)
    w.add_body("hostile", Archetype.HOSTILE, (0.5, 0.5), 0.0, scripted=True)
    w.set_active("hostile", False)

    counts = {"guard": sum(p.archetype is Archetype.GUARD for p in profiles),
              "merchant": sum(p.archetype is Archetype.MERCHANT for p in profiles),
              "civilian": sum(p.archetype is Archetype.CIVILIAN for p in profiles)}
    # Pre-existing relationships toward the player.
    incidents: dict[str, list[str]] = {}
    kinds = [k for k, _ in INCIDENT_PRIORS]
    probs = np.array([p for _, p in INCIDENT_PRIORS])
    probs = probs / probs.sum()
    for prof in profiles:
        if rng.random() < 0.35:
            picks = [kinds[int(rng.choice(len(kinds), p=probs))] for _ in range(int(rng.integers(1, 3)))]
            for k in picks:
                h.agents[prof.npc_id].memory.record_incident("player", k, 0)
            incidents[prof.npc_id] = picks
    # Injected System-2 latency per NPC.
    lat_rng = np.random.default_rng([int(seed), int(episode_id), 0x1A7])
    latency_modes: dict[str, str] = {}
    for nid in sorted(h.agents):
        mode, ms = sample_latency_ms(lat_rng)
        latency_modes[nid] = mode
        h.agents[nid].bus.set_latency(int(round(ms / MS_PER_TICK)))
    # Event schedule.
    n_events = int(rng.integers(1, 4))
    weights = np.array([0.2, 0.2 if n_merch else 0.0, 0.2, 0.15, 0.1, 0.1, 0.05 if n_guards else 0.0])
    weights = weights / weights.sum()
    events = sorted((int(rng.integers(20, max(21, ticks - 40))), EVENT_TYPES[int(rng.choice(len(EVENT_TYPES), p=weights))])
                    for _ in range(n_events))
    spec = EpisodeSpec(episode_id, ep_seed, ticks, len(profiles), counts, n_walls, n_cover, events, latency_modes,
                       incidents, binding.world_id if binding is not None else None,
                       binding.tie_pairs() if binding is not None else [])
    director = EpisodeDirector(np.random.default_rng([int(seed), int(episode_id), 0xD1]), spec, nav, lat_rng)
    h.pre_tick_hooks.append(director)
    return h, director, spec


# ==========================================================================
# WP2.6 calm living-world routine episodes
# ==========================================================================
ROUTINE_BEATS: tuple[str, ...] = ("rain", "dusk_curfew", "police_cordon")
WALKUP_KINDS: tuple[str, ...] = ("question", "go_home", "avoid_spot")


GOLDEN = (math.sqrt(5.0) - 1.0) / 2.0


def is_routine_episode(episode_id: int, seed: int, routine_ratio: float) -> bool:
    """Low-discrepancy (golden-ratio) schedule: any run of N episodes holds ~``routine_ratio * N`` routine
    episodes, spread irregularly.  A pure function of ``(seed, episode_id)`` with its own seed-derived phase,
    so toggling ``routine_ratio`` never perturbs the crisis episodes."""
    if routine_ratio <= 0.0:
        return False
    phase = float(np.random.default_rng([int(seed), 0x2B]).random())
    return (phase + GOLDEN * int(episode_id)) % 1.0 < routine_ratio


def _random_routine(rng: np.random.Generator, arch: Archetype, spots: Sequence[ActivitySpot]) -> tuple[RoutineStop, ...]:
    from .canon_pack import _retreat_beats
    types = sorted({sp.activity_type for sp in spots if sp.allows(arch.value)})
    k = min(len(types), int(rng.integers(2, 4)))
    picks = [types[int(i)] for i in rng.choice(len(types), size=k, replace=False)]
    out = []
    for act in picks:
        spot = next(sp for sp in spots if sp.activity_type == act)
        out.append(RoutineStop(act, GENERIC_PURPOSES[act], round(DEFAULT_DWELL_S[act] * float(rng.uniform(0.5, 1.2)), 1),
                               _retreat_beats(arch, act, spot)))
    return tuple(out)


def build_routine_episode(episode_id: int, seed: int, ticks: int = 240, min_npcs: int = 3, max_npcs: int = 25,
                          kv_audit_every: int = 60, canon_mix: bool = True, world_split: str = "train"
                          ) -> tuple[TickHarness, "RoutineDirector", EpisodeSpec]:
    """A calm everyday scene: activity spots, self-directed routines, an optional beat shift and walk-ups."""
    rng = np.random.default_rng([int(seed), int(episode_id), 0x2E])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    crng = np.random.default_rng([int(seed), int(episode_id), 0xCB])
    world_id: Optional[str] = None
    if canon_mix:
        worlds = list_world_ids(world_split)
        world_id = worlds[int(crng.integers(len(worlds)))]
        template = get_world(world_id).activity_spots
    else:
        template = BAYVIEW_SPOTS
    mirror = bool(rng.random() < 0.5)
    spots = []
    for sp in template:
        x = 20.0 - sp.pos[0] if mirror else sp.pos[0]
        x = float(np.clip(x + rng.uniform(-0.6, 0.6), 1.0, 19.0))
        y = float(np.clip(sp.pos[1] + rng.uniform(-0.6, 0.6), 1.0, 19.0))
        spots.append(replace(sp, pos=(round(x, 2), round(y, 2))))
    w = World(ep_seed, scene_id=f"routine_{episode_id:05d}")
    w.add_activity_spots(spots)
    lay = _Layout(rng, w)
    boxes: list[tuple[str, str, tuple[float, float, float, float]]] = []
    for i in range(int(rng.integers(1, 4))):
        length = float(rng.uniform(2.5, 5.0))
        box = lay.free_box(length, 0.4) if rng.random() < 0.5 else lay.free_box(0.4, length)
        if box is not None:
            boxes.append((f"wall_{i}", "wall", box))
    for i in range(int(rng.integers(1, 4))):
        sz = float(rng.uniform(0.7, 1.2))
        box = lay.free_box(sz, sz)
        if box is not None:
            boxes.append((f"cover_{i}", "cover", box))
    spot_safe_obstacles(w, boxes)
    n = int(rng.integers(max(min_npcs, 4), max(max(min_npcs, 4), min(max_npcs, 16)) + 1))
    n_guards = 1 if n < 8 else int(rng.integers(1, 3))
    n_merch = int(rng.integers(0, min(3, n - n_guards - 2) + 1))
    archs = [Archetype.GUARD] * n_guards + [Archetype.MERCHANT] * n_merch + \
        [Archetype.CIVILIAN] * (n - n_guards - n_merch)
    h = TickHarness(w, RecordingSystem1(HumanPriorSystem1(ep_seed + 1)), ReferenceSystem2(ep_seed + 2), seed=ep_seed,
                    kv_audit_every=kv_audit_every, layout_summary=f"everyday street {episode_id}")
    profiles: list[NPCProfile] = []
    starts: dict[str, Vec2] = {}
    counters = {a: 0 for a in (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN)}
    for arch in archs:
        nid = f"{arch.value}_{counters[arch]:02d}" if arch is Archetype.CIVILIAN else f"{arch.value}_{counters[arch]}"
        counters[arch] += 1
        pace = round(float(rng.uniform(0.12, 0.95)), 3)
        linger = round(float(np.clip(1.05 - pace + rng.normal(0.0, 0.15), 0.08, 0.95)), 3)
        base = _persona(rng, arch)
        allowed = [sp for sp in spots if sp.allows(arch.value)]
        start = allowed[int(rng.integers(len(allowed)))].pos
        starts[nid] = (round(start[0] + float(rng.uniform(-0.8, 0.8)), 2), round(start[1] + float(rng.uniform(-0.8, 0.8)), 2))
        profiles.append(NPCProfile(nid, arch, replace(base, pace=pace, linger=linger), starts[nid],
                                   float(rng.uniform(-math.pi, math.pi))))
    binding: Optional[CanonBinding] = None
    if world_id is not None:
        binding = assign_canon_cast(world_id, [(pr.npc_id, pr.archetype) for pr in profiles], crng, split=world_split)
        profiles = [replace(pr, persona=binding.cards[pr.npc_id].persona) for pr in profiles]
    for prof in profiles:
        h.add_npc(prof)
    if binding is not None:
        apply_canon_cast(h, binding)
    for prof in profiles:
        card = binding.cards.get(prof.npc_id) if binding is not None else None
        stops = card.routine if (card is not None and card.routine) else _random_routine(rng, prof.archetype, spots)
        h.load_routine(prof.npc_id, stops, start_idx=int(rng.integers(len(stops))))
    nav = NavGrid.from_world(w)
    player_pos = _free_point(rng, nav, list(starts.values()), 2.0) or (1.0, 1.0)
    w.add_body("player", Archetype.PLAYER, player_pos, float(rng.uniform(-math.pi, math.pi)), scripted=True,
               max_speed=4.2)
    lat_rng = np.random.default_rng([int(seed), int(episode_id), 0x1A7])
    latency_modes: dict[str, str] = {}
    for nid in sorted(h.agents):
        mode, ms = sample_latency_ms(lat_rng)
        latency_modes[nid] = mode
        h.agents[nid].bus.set_latency(int(round(ms / MS_PER_TICK)))
    events: list[tuple[int, str]] = []
    if rng.random() < 0.65:
        events.append((int(rng.integers(int(ticks * 0.3), max(int(ticks * 0.3) + 1, int(ticks * 0.7)))),
                       "beat:" + ROUTINE_BEATS[int(rng.integers(len(ROUTINE_BEATS)))]))
    if rng.random() < 0.6:
        events.append((int(rng.integers(int(ticks * 0.05), max(int(ticks * 0.05) + 1, int(ticks * 0.35)))),
                       "walkup:" + WALKUP_KINDS[int(rng.integers(len(WALKUP_KINDS)))]))
    events.sort()
    counts = {a.value: sum(p.archetype is a for p in profiles) for a in (Archetype.GUARD, Archetype.MERCHANT,
                                                                        Archetype.CIVILIAN)}
    spec = EpisodeSpec(episode_id, ep_seed, ticks, len(profiles), counts, sum(1 for b in boxes if b[1] == "wall"),
                       sum(1 for b in boxes if b[1] == "cover"), events, latency_modes, {},
                       world_id, binding.tie_pairs() if binding is not None else [], kind="routine")
    director = RoutineDirector(np.random.default_rng([int(seed), int(episode_id), 0xD2]), spec, nav, lat_rng)
    h.pre_tick_hooks.append(director)
    return h, director, spec


class RoutineDirector:
    """Drives the stranger (casual walk-ups) and the world-beat shift of a routine episode."""

    def __init__(self, rng: np.random.Generator, spec: EpisodeSpec, nav: NavGrid,
                 latency_rng: np.random.Generator) -> None:
        self.rng = rng
        self.spec = spec
        self.nav = nav
        self.lat_rng = latency_rng
        self.queue = list(spec.events)
        self.player = ScriptedMover("player")
        self.walkup: Optional[dict[str, Any]] = None
        self.fired: list[tuple[int, str]] = []
        self.latency_by_npc: dict[str, float] = {}
        self.latency_at: dict[str, list[float]] = {}

    def __call__(self, h: TickHarness, t: int) -> None:
        w = h.world
        if t == 0:
            for nid, a in h.agents.items():
                self.latency_by_npc[nid] = a.bus.latency_ticks * MS_PER_TICK
        elif t % 90 == 0:
            for nid in sorted(h.agents):
                if self.lat_rng.random() < 0.3:
                    _mode, ms = sample_latency_ms(self.lat_rng)
                    h.agents[nid].bus.set_latency(int(round(ms / MS_PER_TICK)))
                    self.latency_by_npc[nid] = int(round(ms / MS_PER_TICK)) * MS_PER_TICK
        for nid, ms in self.latency_by_npc.items():
            self.latency_at.setdefault(nid, []).append(ms)
        while self.queue and self.queue[0][0] <= t:
            _tick, kind = self.queue.pop(0)
            self.fired.append((t, kind))
            if kind.startswith("beat:"):
                beat = kind.split(":", 1)[1]
                note = get_world(self.spec.world_id).beat_notes.get(beat, "") if self.spec.world_id else ""
                w.set_world_beat(beat, note)
            else:
                cands = [nid for nid in sorted(h.agents) if h.agents[nid].archetype is not Archetype.GUARD]
                if cands:
                    self.walkup = {"kind": kind.split(":", 1)[1], "target": cands[int(self.rng.integers(len(cands)))],
                                   "t0": t}
        if self.walkup is not None:
            self._walkup(h, t)
        elif self.player.idle and self.rng.random() < 0.04:
            q = _free_point(self.rng, self.nav, [], 0.0)
            if q is not None:
                self.player.go([q], float(self.rng.uniform(1.0, 1.6)))
        self.player.update(w)

    def _walkup(self, h: TickHarness, t: int) -> None:
        w = h.world
        ev = self.walkup
        assert ev is not None
        nid = ev["target"]
        tb = w.bodies[nid].pos
        if t % 10 == 0:
            d = v_norm(v_sub(w.bodies["player"].pos, tb))
            d = d if d != (0.0, 0.0) else (-1.0, 0.0)
            goal = (tb[0] + d[0] * 2.0, tb[1] + d[1] * 2.0)
            self.player.go([goal if self.nav.point_clear(goal) else tb], 2.8)
        if v_dist(w.bodies["player"].pos, tb) <= 3.0 or t - ev["t0"] > 150:
            kind = ev["kind"]
            st = h.routines.state(nid)
            act = st.activity_type if st is not None else "corner_shop"
            if kind == "avoid_spot" and act in HOME_ACTIVITY_TYPES:
                kind = "question"                 # nobody warns you that your own front door is closed
            world = get_world(self.spec.world_id) if self.spec.world_id else None
            noun = world.spot_noun(act) if world else "that spot"
            if kind == "question":
                post = world.slots["post"] if world else "the bus stop"
                h.say("player", f"Excuse me, which way to {post}?", {"question": True, "salience": 0.5}, addressed_to=nid)
            elif kind == "go_home":
                word = world.beat_words.get("rain", "the weather") if world else "the rain"
                h.say("player", f"Heads up, {word} is coming in. Best get home.",
                      {"request": "go_home", "salience": 0.6, "friendly": True}, addressed_to=nid)
            else:
                text = blocked_line(act, noun)
                h.say("player", text, {"request": "avoid_spot", "blocked_activity": act, "salience": 0.6},
                      addressed_to=nid)
            self.walkup = None
            self.player.go([], 0.0)


# ==========================================================================
# Scripted surprise events (engine-side: may read ground truth)
# ==========================================================================
SHOUT_LINES = ("Fire!", "Help! Thief!", "Watch out!", "Run!", "Somebody help!")
PESTER_LINES = ("Hey.", "Got a minute?", "What's that?", "Psst.", "You busy?", "Seen anything odd?")


class EpisodeDirector:
    """Drives the player / hostile and fires the sampled surprise events."""

    def __init__(self, rng: np.random.Generator, spec: EpisodeSpec, nav: NavGrid,
                 latency_rng: np.random.Generator) -> None:
        self.rng = rng
        self.spec = spec
        self.nav = nav
        self.lat_rng = latency_rng
        self.queue = list(spec.events)
        self.player = ScriptedMover("player")
        self.hostile = ScriptedMover("hostile")
        self.active: Optional[dict[str, Any]] = None
        self.hazards: list[tuple[str, int]] = []
        self.fired: list[tuple[int, str]] = []
        self.latency_by_npc: dict[str, float] = {}
        self.latency_at: dict[str, list[float]] = {}

    def __call__(self, h: TickHarness, t: int) -> None:
        w = h.world
        if t == 0:
            for nid, a in h.agents.items():
                self.latency_by_npc[nid] = a.bus.latency_ticks * MS_PER_TICK
        elif t % 90 == 0:
            for nid in sorted(h.agents):
                if self.lat_rng.random() < 0.3:
                    _mode, ms = sample_latency_ms(self.lat_rng)
                    h.agents[nid].bus.set_latency(int(round(ms / MS_PER_TICK)))
                    self.latency_by_npc[nid] = int(round(ms / MS_PER_TICK)) * MS_PER_TICK
        for nid, ms in self.latency_by_npc.items():
            self.latency_at.setdefault(nid, []).append(ms)
        for hid, until in list(self.hazards):
            if t >= until:
                w.extinguish_hazard(hid)
                self.hazards.remove((hid, until))
        while self.queue and self.queue[0][0] <= t and (self.active is None or self.queue[0][1] == "hazard"):
            _tick, kind = self.queue.pop(0)
            self._start(h, t, kind)
        if self.active is not None:
            self._update(h, t)
        elif self.player.idle and self.rng.random() < 0.05:
            q = _free_point(self.rng, self.nav, [], 0.0)
            if q is not None:
                self.player.go([q], float(self.rng.uniform(1.1, 1.6)))
        self.player.update(w)
        if w.bodies["hostile"].active:
            self.hostile.update(w)

    # ----------------------------------------------------------- events
    def _npcs(self, h: TickHarness, arch: Optional[Archetype] = None) -> list[str]:
        return [nid for nid in sorted(h.agents) if arch is None or h.agents[nid].archetype is arch]

    def _start(self, h: TickHarness, t: int, kind: str) -> None:
        w = h.world
        rng = self.rng
        self.fired.append((t, kind))
        if kind == "hazard":
            q = _free_point(rng, self.nav, [b.pos for b in w.bodies.values() if b.active], 1.8)
            if q is not None:
                hid = f"fire_{t}"
                w.spawn_hazard(hid, q, float(rng.uniform(0.6, 1.1)))
                self.hazards.append((hid, t + int(rng.integers(90, 181))))
            return
        if kind == "sudden_shout":
            h.say("player", SHOUT_LINES[int(rng.integers(len(SHOUT_LINES)))], {"alarm": True, "salience": 0.9},
                  loud=True)
            return
        if kind == "flank_ambush":
            npcs = self._npcs(h)
            victim = npcs[int(rng.integers(len(npcs)))]
            vb = w.bodies[victim]
            spawn = None
            for _ in range(30):
                ang = vb.facing + math.pi + float(rng.uniform(-0.6, 0.6))
                dist = float(rng.uniform(3.0, 5.0))
                q = (vb.x + math.cos(ang) * dist, vb.y + math.sin(ang) * dist)
                if self.nav.point_clear(q):
                    spawn = q
                    break
            if spawn is None:
                return
            w.set_active("hostile", True, spawn)
            self.active = {"kind": kind, "victim": victim, "phase": "approach", "t0": t}
            return
        if kind == "theft_drop":
            merchants = self._npcs(h, Archetype.MERCHANT)
            if not merchants:
                return
            mid = merchants[int(rng.integers(len(merchants)))]
            stall = w.stall_of(mid)
            if stall is None:
                return
            front = h.agents[mid].profile.stall_front or stall.center
            cx = stall.center[0]
            other_y = stall.min_y - 0.6 if front[1] > stall.center[1] else stall.max_y + 0.6
            spot = (cx + float(rng.uniform(-0.6, 0.6)), other_y)
            if not self.nav.point_clear(spot):
                spot = front
            self.player.go([spot], 1.5)
            self.active = {"kind": kind, "stall": stall.obstacle_id, "phase": "walk", "t0": t}
            return
        if kind == "pester":
            npcs = self._npcs(h)
            self.active = {"kind": kind, "target": npcs[int(rng.integers(len(npcs)))], "t0": t,
                           "until": t + int(rng.integers(120, 241)), "next_say": t}
            return
        if kind == "crowding":
            npcs = self._npcs(h)
            picks = [npcs[int(i)] for i in rng.choice(len(npcs), size=min(3, len(npcs)), replace=False)]
            pts = [w.bodies[p].pos for p in picks]
            self.player.go([(p[0] + 0.5, p[1] + 0.5) for p in pts], 1.3)
            self.active = {"kind": kind, "t0": t, "until": t + 240}
            return
        if kind == "weapon_draw":
            guards = self._npcs(h, Archetype.GUARD)
            if not guards:
                return
            g = guards[int(rng.integers(len(guards)))]
            self.active = {"kind": kind, "guard": g, "phase": "approach", "t0": t}
            return

    def _update(self, h: TickHarness, t: int) -> None:
        w = h.world
        ev = self.active
        assert ev is not None
        kind = ev["kind"]
        p = w.bodies["player"]
        if kind == "flank_ambush":
            hb = w.bodies["hostile"]
            vb = w.bodies[ev["victim"]]
            if ev["phase"] == "approach":
                self.hostile.go([vb.pos], 3.0)
                if v_dist(hb.pos, vb.pos) <= 1.9:
                    w.begin_attack("hostile", ev["victim"], windup_ticks=6)
                    ev["phase"], ev["t_attack"] = "strike", t
                elif t - ev["t0"] > 150:
                    ev["phase"], ev["t_attack"] = "strike", t
            elif ev["phase"] == "strike" and t - ev["t_attack"] >= 45:
                edge = (0.6 if hb.x < 10.0 else 19.4, hb.y)
                self.hostile.go([edge], 3.2)
                ev["phase"] = "leave"
            elif ev["phase"] == "leave" and (self.hostile.idle or t - ev["t_attack"] > 200):
                w.set_active("hostile", False, (0.5, 0.5))
                self.active = None
            return
        if kind == "theft_drop":
            if ev["phase"] == "walk":
                if self.player.idle or t - ev["t0"] > 150:
                    stall = w.obstacles[ev["stall"]]
                    if stall.distance_to(p.pos) > 1.6:
                        w.set_active("player", True, (stall.center[0], stall.min_y - 0.6))
                    if w.steal_from_stall("player", ev["stall"]) is None:
                        self.active = None
                        return
                    flee = _free_point(self.rng, self.nav, [], 0.0, around=p.pos, radius=8.0) or (1.0, 1.0)
                    self.player.go([flee], 4.0)
                    ev["phase"], ev["t_steal"] = "run", t
                    ev["drop_at"] = t + int(self.rng.integers(25, 61))
            elif ev["phase"] == "run" and t >= ev["drop_at"]:
                w.drop_item("player")
                ev["phase"] = "walk_away"
            elif ev["phase"] == "walk_away" and (self.player.idle or t - ev["drop_at"] > 120):
                self.active = None
            return
        if kind == "pester":
            tb = w.bodies[ev["target"]]
            if v_dist(p.pos, tb.pos) > 1.0:
                self.player.go([tb.pos], 1.3)
            else:
                self.player.go([], 0.0)
            if v_dist(p.pos, tb.pos) <= 2.5 and t >= ev["next_say"]:
                h.say("player", PESTER_LINES[int(self.rng.integers(len(PESTER_LINES)))],
                      {"vague": True, "salience": round(float(self.rng.uniform(0.1, 0.3)), 2)},
                      addressed_to=ev["target"])
                ev["next_say"] = t + int(self.rng.integers(45, 76))
            if t >= ev["until"]:
                self.active = None
            return
        if kind == "crowding":
            if self.player.idle or t >= ev["until"]:
                self.active = None
            return
        if kind == "weapon_draw":
            gb = w.bodies[ev["guard"]]
            if ev["phase"] == "approach":
                if v_dist(p.pos, gb.pos) > 4.0 and t - ev["t0"] < 150:
                    self.player.go([gb.pos], 1.4)
                else:
                    self.player.go([], 0.0)
                    p.armed = True
                    w.set_action("player", "draw_weapon", 20)
                    ev["phase"], ev["t_draw"] = "armed", t
                    ev["until"] = t + int(self.rng.integers(60, 91))
            elif ev["phase"] == "armed" and t >= ev["until"]:
                p.armed = False
                self.active = None
            return


# ==========================================================================
# Episode execution and dataset assembly
# ==========================================================================
@dataclass
class EpisodeResult:
    episode_id: int
    arrays: dict[str, np.ndarray]
    stats: dict[str, Any]


def _chunks(actions: list[MotorAction], facings: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Next-16 action chunks for every step, expressed in the heading frame of step ``t``."""
    n = len(actions)
    out = np.zeros((n, CHUNK_LEN, ACTION_DIM), dtype=np.float32)
    mask = np.zeros((n, CHUNK_LEN), dtype=np.float32)
    for i in range(n):
        h = facings[i]
        for k in range(CHUNK_LEN):
            j = i + k
            if j < n:
                out[i, k] = encode_action(actions[j], h)
                mask[i, k] = 1.0
            else:
                out[i, k] = out[i, k - 1] if k else encode_action(actions[n - 1], h)
    return out, mask


class RecordingSystem1V3(BaseSystem1Policy):
    """System-1 v3 recorder: logs 125-d obs_v3, 60-d cond_v3, 16-way action_label, and dual gates."""

    def __init__(
        self,
        inner: HumanPriorSystem1V3,
        encoder: Optional[EgocentricObsEncoderV3] = None,
        *,
        time_of_day_base: float = 0.25,
    ) -> None:
        super().__init__()
        self.inner = inner
        self.encoder = encoder or EgocentricObsEncoderV3()
        self.time_of_day_base = float(time_of_day_base) % 1.0
        self.rows: list[tuple[str, int, float, float, MotorAction]] = []
        self.obs_rows: list[np.ndarray] = []
        self.cond_rows: list[np.ndarray] = []
        self.action_labels: list[int] = []
        self.initiate_labels: list[float] = []
        self.encode_ms: list[float] = []

    def step(self, obs: System1Observation) -> MotorAction:
        return self._step_batch_impl([obs])[0]

    def _step_batch_impl(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        ctxs = [
            S1V3Context(time_of_day=(self.time_of_day_base + o.tick / 21600.0) % 1.0)
            for o in observations
        ]
        for o, ctx in zip(observations, ctxs):
            self.inner.last_v3_ctx[o.npc_id] = ctx
        t0 = time.perf_counter()
        enc = self.encoder.encode_batch(observations, ctxs)
        self.encode_ms.append((time.perf_counter() - t0) * 1000.0)
        actions = self.inner.step_batch(observations)
        for o, a, row, crow in zip(observations, actions, enc.obs, enc.cond):
            st = o.intent_staleness_ms
            self.rows.append((o.npc_id, o.tick, o.self_facing, st if math.isfinite(st) else -1.0, a))
            self.obs_rows.append(row)
            self.cond_rows.append(crow)
            self.action_labels.append(int(self.inner.last_v3_action_idx.get(o.npc_id, 0)))
            self.initiate_labels.append(float(self.inner.last_v3_initiate.get(o.npc_id, 0.0)))
        return actions


def _motor_chunks_v3(actions: list[MotorAction], facings: list[float]) -> tuple[np.ndarray, np.ndarray]:
    """Next-16 continuous 4-dim motor chunks ``(N, 16, 4)`` in step-t heading frame."""
    n = len(actions)
    out = np.zeros((n, CHUNK_LEN, MOTOR_DIM_V3), dtype=np.float32)
    mask = np.zeros((n, CHUNK_LEN), dtype=np.float32)
    for i in range(n):
        h = facings[i]
        for k in range(CHUNK_LEN):
            j = i + k
            if j < n:
                a = actions[j]
                out[i, k] = encode_motor_v3(a.vx, a.vy, a.facing_rad, h)
                mask[i, k] = 1.0
            else:
                a_last = actions[n - 1]
                out[i, k] = out[i, k - 1] if k else encode_motor_v3(a_last.vx, a_last.vy, a_last.facing_rad, h)
    return out, mask


def _inject_v3_landmarks_and_variants(
    h: TickHarness,
    director: Any,
    spec: EpisodeSpec,
    episode_id: int,
    seed: int,
    routine: bool,
) -> float:
    """Attach safe_exit landmarks, randomized time-of-day, and v3 behavioral variants (stealth/witness/initiate)."""
    vrng = np.random.default_rng([int(seed), int(episode_id), 0x7333])
    w = h.world
    corners = ((1.5, 1.5), (w.width - 1.5, 1.5), (1.5, w.height - 1.5), (w.width - 1.5, w.height - 1.5))
    guard_pos = next((w.bodies[aid].pos for aid, ag in h.agents.items() if ag.archetype is Archetype.GUARD), (2.5, 18.5))
    for aid, ag in h.agents.items():
        pos = w.bodies[aid].pos
        lm = dict(ag.profile.landmarks)
        if "guard_post" not in lm:
            lm["guard_post"] = guard_pos
        if "safe_exit" not in lm:
            lm["safe_exit"] = min(corners, key=lambda c: v_dist(c, pos))
        ag.profile = replace(ag.profile, landmarks=tuple(lm.items()))

    tod_base = float(vrng.uniform(0.0, 1.0))
    roll = float(vrng.random())

    # Variant A (~18%): Night/crowd stealth pickpocket setup
    if roll < 0.18:
        tod_base = float(vrng.uniform(0.80, 0.96))
        civs = [aid for aid, ag in h.agents.items() if ag.archetype is Archetype.CIVILIAN]
        if civs and "player" in w.bodies:
            rogue_id = civs[0]
            ag = h.agents[rogue_id]
            ag.profile = replace(ag.profile, persona=replace(ag.profile.persona, loyalty=0.15, caution=0.75))
            pb = w.bodies["player"]
            # Place rogue ~1.9 m behind the player's facing direction looking at player's back
            for dist_try in (1.9, 2.5, 3.2):
                bx = clamp(pb.x - math.cos(pb.facing) * dist_try, 1.2, w.width - 1.2)
                by = clamp(pb.y - math.sin(pb.facing) * dist_try, 1.2, w.height - 1.2)
                if h.nav is not None and h.nav.point_clear((bx, by)):
                    w.bodies[rogue_id].x, w.bodies[rogue_id].y = bx, by
                    w.bodies[rogue_id].facing = math.atan2(pb.y - by, pb.x - bx)
                    break

    # Variant B (~18%): Long-range witness-to-guard blind-alley setup (guard_post > 14m away)
    elif (not routine) and roll < 0.36:
        guards = [aid for aid, ag in h.agents.items() if ag.archetype is Archetype.GUARD]
        civs = [aid for aid, ag in h.agents.items() if ag.archetype is Archetype.CIVILIAN]
        stalls = [oid for oid, ob in w.obstacles.items() if ob.kind == "stall"]
        if guards and civs and h.nav is not None:
            gid, wid = guards[0], civs[0]
            far_post = (2.0, 18.5) if h.nav.point_clear((2.0, 18.5)) else w.bodies[gid].pos
            w.bodies[gid].x, w.bodies[gid].y = far_post
            for ag in h.agents.values():
                lm = dict(ag.profile.landmarks)
                lm["guard_post"] = far_post
                ag.profile = replace(ag.profile, landmarks=tuple(lm.items()))
            if "player" in w.bodies and stalls:
                st_ob = w.obstacles[stalls[0]]
                sx, sy = (st_ob.min_x + st_ob.max_x) * 0.5, st_ob.min_y - 1.0
                if h.nav.point_clear((sx, sy)):
                    w.bodies["player"].x, w.bodies["player"].y = sx, sy
                    wx, wy = clamp(sx + 2.2, 1.2, w.width - 1.2), clamp(sy - 1.2, 1.2, w.height - 1.2)
                    if h.nav.point_clear((wx, wy)):
                        w.bodies[wid].x, w.bodies[wid].y = wx, wy
                        w.bodies[wid].facing = math.atan2(sy - wy, sx - wx)
                    # Trigger a real theft at tick 18 so witness sees crime & sprints to far guard_post
                    _orig_pre = director.__call__
                    _fired = [False]
                    def _with_theft(har: TickHarness, t_now: int, _o=_orig_pre, _f=_fired, _sid=stalls[0]) -> None:
                        _o(har, t_now)
                        if (not _f[0]) and t_now == 18:
                            _f[0] = True
                            har.world.steal_from_stall("player", _sid)
                    h.pre_tick = _with_theft

    # Variant C (~18%): Earned beta_initiate setup (player near guard w/ grudge or high-trust regular)
    elif roll < 0.54 and "player" in w.bodies:
        pb = w.bodies["player"]
        candidates = list(h.agents.keys())
        if candidates:
            target_id = candidates[int(vrng.integers(len(candidates)))]
            ag = h.agents[target_id]
            tb = w.bodies[target_id]
            for dist_try in (2.0, 2.6, 3.0):
                px = clamp(tb.x + math.cos(tb.facing) * dist_try, 1.2, w.width - 1.2)
                py = clamp(tb.y + math.sin(tb.facing) * dist_try, 1.2, w.height - 1.2)
                if h.nav is not None and h.nav.point_clear((px, py)):
                    pb.x, pb.y = px, py
                    pb.facing = math.atan2(tb.y - py, tb.x - px)
                    if ag.archetype is Archetype.GUARD:
                        ag.memory.record_incident("player", "stole", 0)
                        ag.memory.record_incident("player", "threatened", 0)
                    else:
                        ag.memory.record_incident("player", "friendly", 0)
                        ag.memory.record_incident("player", "friendly", 0)
                        ag.memory.record_incident("player", "complied", 0)
                    break
    return tod_base


def run_episode(episode_id: int, seed: int, ticks: int = 240, stride: int = 1, min_npcs: int = 3,
                max_npcs: int = 25, replay_path: Optional[str] = None, canon_mix: bool = True,
                world_split: str = "train", routine_ratio: float = 0.20,
                s1_version: str = "v2") -> EpisodeResult:
    """Simulate one randomized episode (crisis or, with probability ``routine_ratio``, a calm routine
    episode) and return its training arrays plus audit statistics."""
    routine = is_routine_episode(episode_id, seed, routine_ratio)
    builder = build_routine_episode if routine else build_episode
    h, director, spec = builder(episode_id, seed, ticks, min_npcs, max_npcs, canon_mix=canon_mix,  # type: ignore[operator]
                                world_split=world_split)
    is_v3 = (s1_version == "v3")
    if is_v3:
        tod_base = _inject_v3_landmarks_and_variants(h, director, spec, episode_id, seed, routine)
        ep_seed = int(np.random.default_rng([int(seed), int(episode_id), 0x51]).integers(0, 2 ** 31 - 1))
        h.s1 = RecordingSystem1V3(HumanPriorSystem1V3(ep_seed + 1), time_of_day_base=tod_base)
    recorder = None
    if replay_path is not None:
        from .viz import ReplayRecorder
        recorder = ReplayRecorder(title=f"data_gen episode {episode_id}")
        recorder.attach(h)
    h.finalize()
    h.run(ticks)
    if recorder is not None:
        from .viz import export_replay_html
        export_replay_html(recorder.to_trace(h), replay_path)
    rec: Any = h.s1
    policy: HumanPriorSystem1 = rec.inner
    by_npc: dict[str, list[int]] = {}
    for idx, row in enumerate(rec.rows):
        by_npc.setdefault(row[0], []).append(idx)
    npc_names = sorted(by_npc)
    if is_v3:
        part_keys = (
            "obs", "cond", "motor_chunks", "chunk_mask", "action_label", "action_label_chunks",
            "gate_labels", "interrupt_label", "initiate_label", "episode_ids", "npc_ids",
            "archetype_ids", "ticks", "staleness_ms", "injected_latency_ms",
        )
    else:
        part_keys = (
            "obs", "cond", "action_chunks", "chunk_mask", "interrupt_label", "episode_ids",
            "npc_ids", "archetype_ids", "ticks", "staleness_ms", "injected_latency_ms",
        )
    parts: dict[str, list[np.ndarray]] = {k: [] for k in part_keys}
    jerks: list[float] = []
    leads: list[float] = []
    lat_hist = director.latency_by_npc
    for k, nid in enumerate(npc_names):
        idxs = by_npc[nid]
        actions = [rec.rows[i][4] for i in idxs]
        facings = [rec.rows[i][2] for i in idxs]
        if is_v3:
            m_chunks, mask = _motor_chunks_v3(actions, facings)
            v3_acts = np.array([rec.action_labels[i] for i in idxs], dtype=np.int64)
            n_t = len(v3_acts)
            act_chunks = np.zeros((n_t, CHUNK_LEN), dtype=np.int64)
            for t_i in range(n_t):
                end_i = min(n_t, t_i + CHUNK_LEN)
                act_chunks[t_i, :end_i - t_i] = v3_acts[t_i:end_i]
            v3_init = np.array([rec.initiate_labels[i] for i in idxs], dtype=np.float32)
            v3_int = np.array([1.0 if a.interrupt_triggered is not None else 0.0 for a in actions], dtype=np.float32)
            # Keep every rare positive frame (interrupt, initiate, or rare action like pickpocket/report_guard/dodge)
            rare_set = set(np.flatnonzero((v3_int > 0.5) | (v3_init > 0.5) | np.isin(v3_acts, [6, 7, 8, 9, 10, 11, 12, 15])).tolist())
            keep = np.array(sorted(set(range(0, len(idxs), max(1, stride))) | rare_set), dtype=np.int64)
            parts["obs"].append(np.stack([rec.obs_rows[i] for i in idxs])[keep])
            parts["cond"].append(np.stack([rec.cond_rows[i] for i in idxs])[keep])
            parts["motor_chunks"].append(m_chunks[keep])
            parts["chunk_mask"].append(mask[keep])
            parts["action_label"].append(v3_acts[keep])
            parts["action_label_chunks"].append(act_chunks[keep])
            parts["gate_labels"].append(np.stack([v3_int[keep], v3_init[keep]], axis=-1))
            parts["interrupt_label"].append(v3_int[keep])
            parts["initiate_label"].append(v3_init[keep])
        else:
            chunks, mask = _chunks(actions, facings)
            positives = [i for i, a in enumerate(actions) if a.interrupt_triggered is not None]
            # Stride subsampling never drops a (rare) positive interrupt frame.
            keep = np.array(sorted(set(range(0, len(idxs), max(1, stride))) | set(positives)), dtype=np.int64)
            parts["obs"].append(np.stack([rec.obs_rows[i] for i in idxs])[keep])
            parts["cond"].append(np.stack([rec.cond_rows[i] for i in idxs])[keep])
            parts["action_chunks"].append(chunks[keep])
            parts["chunk_mask"].append(mask[keep])
            parts["interrupt_label"].append(np.array([1.0 if a.interrupt_triggered is not None else 0.0
                                                      for a in actions], dtype=np.float32)[keep])
        parts["episode_ids"].append(np.full(keep.shape[0], episode_id, dtype=np.int32))
        parts["npc_ids"].append(np.full(keep.shape[0], k, dtype=np.int32))
        parts["archetype_ids"].append(np.full(keep.shape[0], ARCH_INDEX[h.agents[nid].archetype], dtype=np.int32))
        parts["ticks"].append(np.array([rec.rows[i][1] for i in idxs], dtype=np.int32)[keep])
        parts["staleness_ms"].append(np.array([rec.rows[i][3] for i in idxs], dtype=np.float32)[keep])
        lat = director.latency_at.get(nid, [])
        parts["injected_latency_ms"].append(np.array(
            [lat[min(rec.rows[i][1], len(lat) - 1)] if lat else 0.0 for i in idxs], dtype=np.float32)[keep])
        frames = [f[nid] for f in h.frames]
        vx = [r.vx for r in frames]
        vy = [r.vy for r in frames]
        jerks.extend(jerk_series(vx, vy))
        leads.extend(gaze_lead_analysis(vx, vy, [r.facing for r in frames])[0])
    arrays = {k: np.concatenate(v) if v else np.zeros((0,), dtype=np.float32) for k, v in parts.items()}
    stats = {
        "spec": {"episode_id": spec.episode_id, "n_npcs": spec.n_npcs, "counts": spec.counts,
                 "events": director.fired, "n_walls": spec.n_walls, "n_cover": spec.n_cover,
                 "incidents": spec.incidents},
        "latency_modes": list(spec.latency_modes.values()),
        "latency_ms_initial": list(lat_hist.values()),
        "latency_ms_all": [ms for v in director.latency_at.values() for ms in v[::30]],
        "jerk": np.asarray(jerks, dtype=np.float32),
        "gaze_lead_ms": leads,
        "policy_gaze_lead_ms": [g["lead_ms"] for g in policy.gaze_log],
        "startles": [(s["archetype"], s["pause_ms"]) for s in policy.startle_log],
        "flank": [m["flank_side"] for m in policy.mode_log if m["tactical"]],
        "modes": [(m["route_style"], m["tactic"], m["flee_style"], m["cover_rank"]) for m in policy.mode_log],
        "hesitations": len(policy.hesitation_log),
        "glances": len(policy.glance_log),
        "encode_ms": float(np.mean(rec.encode_ms)) if rec.encode_ms else 0.0,
        "s1_ms": policy.mean_batch_ms(),
        "canon": _tie_spacing(h, spec),
        "routine": _routine_stats(h, spec, policy),
    }
    return EpisodeResult(episode_id, arrays, stats)


def _routine_stats(h: TickHarness, spec: EpisodeSpec, policy: HumanPriorSystem1) -> dict[str, Any]:
    """Per-episode living-world numbers (frames of routine activity, cruising speed by pace, beat pivots)."""
    frames = sum(len(f) for f in h.frames)
    routine_frames = sum(1 for f in h.frames for r in f.values() if r.activity_id.startswith("routine:"))
    out: dict[str, Any] = {"is_routine": spec.kind == "routine", "frames": frames, "routine_frames": routine_frames,
                           "npcs": [], "beats": [b["beat"] for b in h.routines.beat_shifts],
                           "pivots": sum(len(b["pivoted"]) for b in h.routines.beat_shifts),
                           "agenda_changes": sum(1 for r in h.agenda_log if r["applied"]),
                           "walkups": [k for _t, k in spec.events if k.startswith("walkup:")],
                           "linger_pauses": len(policy.linger_log)}
    for nid, st in routine_motion_stats(h).items():
        out["npcs"].append({"pace": st["pace"], "linger": st["linger"], "cruise": st["cruise_speed"],
                            "dwell_s": st["mean_dwell_s"]})
    return out


def _tie_spacing(h: TickHarness, spec: EpisodeSpec) -> dict[str, Any]:
    """Mean distance between co-present ally / rival tie partners over the episode (numbers only)."""
    out: dict[str, Any] = {"world_id": spec.world_id, "ally": [], "rival": []}
    seen: set[tuple[str, str]] = set()
    for a, b, kind, _rel in spec.tie_pairs:
        key = (min(a, b), max(a, b))
        if kind not in ("ally", "rival") or key in seen:
            continue
        seen.add(key)
        d = [math.hypot(f[a].x - f[b].x, f[a].y - f[b].y) for f in h.frames[::5]]
        if d:
            out[kind].append(float(np.mean(d)))
    return out


def _worker(args: tuple[Any, ...]) -> EpisodeResult:
    return run_episode(*args)


def generate_dataset(episodes: int, seed: int = 0, ticks: int = 240, stride: int = 1, workers: int = 1,
                     min_npcs: int = 3, max_npcs: int = 25, replay_dir: Optional[str] = None, replays: int = 0,
                     progress: bool = False, canon_mix: bool = True, world_split: str = "train",
                     routine_ratio: float = 0.20, s1_version: str = "v2") -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Generate ``episodes`` randomized episodes; returns ``(arrays, audit)``."""
    jobs = []
    for e in range(episodes):
        rp = str(Path(replay_dir) / f"episode_{e:05d}.html") if (replay_dir and e < replays) else None
        jobs.append((e, seed, ticks, stride, min_npcs, max_npcs, rp, canon_mix, world_split, routine_ratio, s1_version))
    if replay_dir:
        Path(replay_dir).mkdir(parents=True, exist_ok=True)
    results: list[EpisodeResult] = []
    t0 = time.perf_counter()
    if workers > 1 and episodes > 1:
        import multiprocessing as mp
        with mp.get_context("spawn").Pool(workers) as pool:
            for i, r in enumerate(pool.imap(_worker, jobs, chunksize=1)):
                results.append(r)
                if progress and (i + 1) % max(1, episodes // 10) == 0:
                    print(f"  ... {i + 1}/{episodes} episodes ({time.perf_counter() - t0:.1f} s)", flush=True)
    else:
        for i, job in enumerate(jobs):
            results.append(_worker(job))
            if progress and (i + 1) % max(1, episodes // 10) == 0:
                print(f"  ... {i + 1}/{episodes} episodes ({time.perf_counter() - t0:.1f} s)", flush=True)
    keys = list(results[0].arrays) if results else []
    arrays = {k: np.concatenate([r.arrays[k] for r in results]) for k in keys}
    audit = realism_audit(arrays, [r.stats for r in results])
    audit["elapsed_s"] = time.perf_counter() - t0
    audit["episodes"] = episodes
    audit["seed"] = seed
    audit["canon_mix"] = canon_mix
    audit["world_split"] = world_split if canon_mix else None
    audit["routine_ratio"] = routine_ratio
    audit["s1_version"] = s1_version
    if s1_version == "v3":
        audit["obs_dim"] = OBS_V3_DIM
        audit["cond_dim"] = COND_V3_DIM
        audit["action_dim"] = MOTOR_DIM_V3
        if "action_label" in arrays and arrays["action_label"].size:
            cnts = np.bincount(arrays["action_label"], minlength=N_ACTIONS_V3)
            audit["v3_action_counts"] = {S1_V3_ACTIONS[i]: int(cnts[i]) for i in range(N_ACTIONS_V3)}
        if "initiate_label" in arrays and arrays["initiate_label"].size:
            audit["initiate_positives"] = int(arrays["initiate_label"].sum())
            audit["initiate_positive_ratio"] = float(arrays["initiate_label"].mean())
    return arrays, audit


# ==========================================================================
# Realism audit
# ==========================================================================
def _entropy_bits(values: Sequence[Any]) -> float:
    if not values:
        return 0.0
    counts: dict[Any, int] = {}
    for v in values:
        counts[v] = counts.get(v, 0) + 1
    n = len(values)
    return -sum((c / n) * math.log2(c / n) for c in counts.values())


def realism_audit(arrays: dict[str, np.ndarray], stats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """Dataset quality statistics (motion smoothness, startle, multi-modality, labels, NaNs)."""
    jerk = np.concatenate([s["jerk"] for s in stats]) if stats else np.zeros(0)
    startles: dict[str, list[float]] = {}
    for s in stats:
        for arch, ms in s["startles"]:
            startles.setdefault(arch, []).append(ms)
    flank = [f for s in stats for f in s["flank"]]
    modes = [m for s in stats for m in s["modes"]]
    leads = [x for s in stats for x in s["gaze_lead_ms"]]
    pleads = [x for s in stats for x in s["policy_gaze_lead_ms"]]
    lat_modes = [m for s in stats for m in s["latency_modes"]]
    stale = arrays.get("staleness_ms", np.zeros(0))
    inj = arrays.get("injected_latency_ms", np.zeros(0))
    events: dict[str, int] = {}
    for s in stats:
        for _t, kind in s["spec"]["events"]:
            events[kind] = events.get(kind, 0) + 1
    nan_free = all(bool(np.all(np.isfinite(v))) for v in arrays.values() if v.dtype.kind == "f")
    labels = arrays.get("interrupt_label", np.zeros(0))
    arch_ids = arrays.get("archetype_ids", np.zeros(0, dtype=np.int32))
    n_npcs = [s["spec"]["n_npcs"] for s in stats]
    return {
        "frames": int(labels.shape[0]),
        "obs_dim": OBS_DIM, "cond_dim": COND_DIM, "action_dim": ACTION_DIM, "chunk_len": CHUNK_LEN,
        "npcs_per_episode": {"min": min(n_npcs, default=0), "max": max(n_npcs, default=0),
                             "mean": float(np.mean(n_npcs)) if n_npcs else 0.0},
        "archetype_frames": {a.value: int(np.sum(arch_ids == i)) for i, a in enumerate(ARCHETYPE_ORDER)
                             if np.any(arch_ids == i)},
        "events": events,
        "jerk_mean": float(jerk.mean()) if jerk.size else 0.0,
        "jerk_p95": float(np.percentile(jerk, 95)) if jerk.size else 0.0,
        "jerk_p99": float(np.percentile(jerk, 99)) if jerk.size else 0.0,
        "startle_ms": {arch: {"n": len(v), "min": min(v), "p50": percentile(v, 50), "p95": percentile(v, 95),
                              "max": max(v), "mean": float(np.mean(v))} for arch, v in sorted(startles.items())},
        "gaze_lead_ms": {"n": len(leads), "mean": float(np.mean(leads)) if leads else None,
                         "p50": percentile(leads, 50), "policy_mean": float(np.mean(pleads)) if pleads else None},
        "flank": {"n": len(flank), "left": sum(1 for f in flank if f > 0), "right": sum(1 for f in flank if f < 0),
                  "entropy_bits": _entropy_bits(flank)},
        "mode_entropy_bits": {
            "route_style": _entropy_bits([m[0] for m in modes]), "tactic": _entropy_bits([m[1] for m in modes]),
            "flee_style": _entropy_bits([m[2] for m in modes]), "cover_rank": _entropy_bits([m[3] for m in modes])},
        "interrupt_positive_ratio": float(labels.mean()) if labels.size else 0.0,
        "interrupt_positives": int(labels.sum()) if labels.size else 0,
        "latency_mode_npcs": {m: lat_modes.count(m) for m in LATENCY_MODES},
        "injected_latency_ms": {"min": float(inj.min()) if inj.size else 0.0, "max": float(inj.max()) if inj.size else 0.0,
                                "mean": float(inj.mean()) if inj.size else 0.0},
        "staleness_ms": {"no_intent_frac": float(np.mean(stale < 0)) if stale.size else 0.0,
                         "p50": float(np.percentile(stale[stale >= 0], 50)) if np.any(stale >= 0) else 0.0,
                         "p95": float(np.percentile(stale[stale >= 0], 95)) if np.any(stale >= 0) else 0.0,
                         "in_0_1500_frac": float(np.mean((stale >= 0) & (stale <= 1500))) if stale.size else 0.0},
        "hesitations": sum(s["hesitations"] for s in stats), "glances": sum(s["glances"] for s in stats),
        "canon": _canon_audit(stats),
        "routine": _routine_audit(stats),
        "s1_ms_per_frame": float(np.mean([s["s1_ms"] for s in stats])) if stats else 0.0,
        "encoder_ms_per_frame": float(np.mean([s["encode_ms"] for s in stats])) if stats else 0.0,
        "nan_free": nan_free,
    }


def _canon_audit(stats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    worlds: dict[str, int] = {}
    ally: list[float] = []
    rival: list[float] = []
    for s in stats:
        c = s.get("canon") or {}
        if c.get("world_id"):
            worlds[c["world_id"]] = worlds.get(c["world_id"], 0) + 1
        ally += c.get("ally", [])
        rival += c.get("rival", [])
    return {"worlds": worlds, "ally_pairs": len(ally), "rival_pairs": len(rival),
            "ally_pair_mean_dist_m": float(np.mean(ally)) if ally else None,
            "rival_pair_mean_dist_m": float(np.mean(rival)) if rival else None}


def _routine_audit(stats: Sequence[dict[str, Any]]) -> dict[str, Any]:
    rs = [s.get("routine") or {} for s in stats]
    npcs = [n for r in rs for n in r.get("npcs", []) if n.get("cruise") is not None]
    cohort = lambda lo, hi: [n["cruise"] for n in npcs if lo <= n["pace"] <= hi]  # noqa: E731
    low, mid, high = cohort(0.0, 0.35), cohort(0.35, 0.75), cohort(0.75, 1.0)
    dwell_hi = [n["dwell_s"] for r in rs for n in r.get("npcs", []) if n["linger"] >= 0.7 and n.get("dwell_s")]
    dwell_lo = [n["dwell_s"] for r in rs for n in r.get("npcs", []) if n["linger"] <= 0.3 and n.get("dwell_s")]
    frames = sum(r.get("frames", 0) for r in rs)
    beats: dict[str, int] = {}
    walkups: dict[str, int] = {}
    for r in rs:
        for b in r.get("beats", []):
            beats[b] = beats.get(b, 0) + 1
        for k in r.get("walkups", []):
            walkups[k.split(":", 1)[1]] = walkups.get(k.split(":", 1)[1], 0) + 1
    n_ep = sum(1 for r in rs if r.get("is_routine"))
    f = lambda v: float(np.mean(v)) if v else None  # noqa: E731
    return {
        "episodes": n_ep, "episode_frac": n_ep / len(rs) if rs else 0.0,
        "calm_routine_frame_frac": sum(r.get("routine_frames", 0) for r in rs) / frames if frames else 0.0,
        "cruise_mps_low_pace": f(low), "cruise_mps_mid_pace": f(mid), "cruise_mps_high_pace": f(high),
        "npcs_low_pace": len(low), "npcs_high_pace": len(high),
        "dwell_s_high_linger": f(dwell_hi), "dwell_s_low_linger": f(dwell_lo),
        "pace_quantiles": [float(x) for x in np.percentile([n["pace"] for r in rs for n in r.get("npcs", [])],
                                                            [10, 50, 90])] if any(r.get("npcs") for r in rs) else [],
        "beat_shifts": beats, "beat_pivots": sum(r.get("pivots", 0) for r in rs), "walkups": walkups,
        "agenda_changes": sum(r.get("agenda_changes", 0) for r in rs),
        "linger_pauses": sum(r.get("linger_pauses", 0) for r in rs),
    }


def format_audit(audit: dict[str, Any]) -> str:
    st = audit["startle_ms"]
    lines = [
        f"  frames recorded          : {audit['frames']:,}  (obs {audit['obs_dim']}, cond {audit['cond_dim']}, "
        f"chunks 16 x {audit['action_dim']})",
        f"  NPCs / episode           : {audit['npcs_per_episode']['min']}-{audit['npcs_per_episode']['max']} "
        f"(mean {audit['npcs_per_episode']['mean']:.1f}); archetype frames {audit['archetype_frames']}",
        f"  surprise events          : {audit['events']}",
        f"  linear jerk (m/s^3)      : mean {audit['jerk_mean']:.2f}  p95 {audit['jerk_p95']:.2f}  "
        f"p99 {audit['jerk_p99']:.2f}",
    ]
    for arch, s in st.items():
        lines.append(f"  startle pause {arch:<9}  : n={s['n']:<4d} min {s['min']:.0f}  p50 {s['p50']:.0f}  "
                     f"p95 {s['p95']:.0f}  max {s['max']:.0f} ms")
    g = audit["gaze_lead_ms"]
    lines += [
        f"  gaze-before-body lead    : mean {g['mean'] if g['mean'] is None else round(g['mean'], 1)} ms "
        f"over {g['n']} gaze shifts (policy commit lead {g['policy_mean'] and round(g['policy_mean'], 1)} ms)",
        f"  flank L/R balance        : {audit['flank']['left']} / {audit['flank']['right']}  "
        f"entropy {audit['flank']['entropy_bits']:.3f} bits (max 1.0)",
        "  other mode entropies     : " + ", ".join(f"{k} {v:.3f}" for k, v in audit["mode_entropy_bits"].items()),
        f"  interrupt positive ratio : {audit['interrupt_positive_ratio']:.4f} ({audit['interrupt_positives']} frames)",
        f"  injected S2 latency      : NPC modes {audit['latency_mode_npcs']}  range "
        f"{audit['injected_latency_ms']['min']:.0f}-{audit['injected_latency_ms']['max']:.0f} ms",
        f"  true bus staleness       : p50 {audit['staleness_ms']['p50']:.0f} ms  p95 {audit['staleness_ms']['p95']:.0f}"
        f" ms  no-intent {audit['staleness_ms']['no_intent_frac']:.1%}",
        f"  hesitations / glances    : {audit['hesitations']} / {audit['glances']}",
        f"  S1 / encoder ms per frame: {audit['s1_ms_per_frame']:.3f} / {audit['encoder_ms_per_frame']:.3f}",
        f"  zero-NaN check           : {'PASS' if audit['nan_free'] else 'FAIL'}",
    ]
    r = audit.get("routine") or {}
    if r.get("episodes"):
        fmt2 = lambda v: "n/a" if v is None else f"{v:.2f}"  # noqa: E731
        lines.insert(4, f"  living-world routine     : {r['episodes']} episodes ({r['episode_frac']:.0%}); calm routine "
                        f"frames {r['calm_routine_frame_frac']:.1%}; cruise m/s low-pace {fmt2(r['cruise_mps_low_pace'])}"
                        f" (n={r['npcs_low_pace']}) vs high-pace {fmt2(r['cruise_mps_high_pace'])} "
                        f"(n={r['npcs_high_pace']}); dwell s high-linger {fmt2(r['dwell_s_high_linger'])} vs low "
                        f"{fmt2(r['dwell_s_low_linger'])}")
        lines.insert(5, f"  world beats / walk-ups   : {r['beat_shifts']} ({r['beat_pivots']} pivots) / {r['walkups']} "
                        f"({r['agenda_changes']} agenda changes); stop-and-look pauses {r['linger_pauses']}")
    c = audit.get("canon") or {}
    if c.get("worlds"):
        fmt = lambda v: "n/a" if v is None else f"{v:.2f} m"  # noqa: E731
        lines.insert(3, f"  canon worlds (ties)      : {c['worlds']}  ally pairs {c['ally_pairs']} "
                        f"(mean gap {fmt(c['ally_pair_mean_dist_m'])}) / rival pairs {c['rival_pairs']} "
                        f"(mean gap {fmt(c['rival_pair_mean_dist_m'])})")
    return "\n".join(lines)


def save_npz(path: str | Path, arrays: dict[str, np.ndarray], compress: bool = False,
             s1_version: str = "v2") -> Path:
    """Write the dataset plus dimension metadata (loadable with ``np.load(path)``, no pickle)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if s1_version == "v3":
        meta = {
            "format_version": np.array("npc-bench-wp2.7-s1-v3"),
            "s1_version": np.array("v3"),
            "tick_hz": np.array(TICK_HZ, dtype=np.int32),
            "obs_dim": np.array(OBS_V3_DIM, dtype=np.int32),
            "cond_dim": np.array(COND_V3_DIM, dtype=np.int32),
            "motor_dim": np.array(MOTOR_DIM_V3, dtype=np.int32),
            "n_actions": np.array(N_ACTIONS_V3, dtype=np.int32),
            "gate_dim": np.array(GATE_DIM_V3, dtype=np.int32),
            "chunk_len": np.array(CHUNK_LEN, dtype=np.int32),
            "layout_json": np.array(json.dumps(s1_v3_contract_dict()["s1_v3_contract"])),
            "archetype_names": np.array([a.value for a in ARCHETYPE_ORDER]),
            "v3_action_names": np.array(list(S1_V3_ACTIONS)),
        }
    else:
        meta = {
            "format_version": np.array(FORMAT_VERSION), "tick_hz": np.array(TICK_HZ, dtype=np.int32),
            "obs_dim": np.array(OBS_DIM, dtype=np.int32), "cond_dim": np.array(COND_DIM, dtype=np.int32),
            "action_dim": np.array(ACTION_DIM, dtype=np.int32), "chunk_len": np.array(CHUNK_LEN, dtype=np.int32),
            "layout_json": np.array(json.dumps(describe_layout())),
            "archetype_names": np.array([a.value for a in ARCHETYPE_ORDER]),
        }
    (np.savez_compressed if compress else np.savez)(path, **arrays, **meta)
    return path


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="npc-bench WP2 human-like System-1 trajectory factory")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--out", type=Path, default=Path("data/s1_train.npz"))
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--ticks", type=int, default=240, help="ticks per episode (30 Hz)")
    parser.add_argument("--stride", type=int, default=3,
                        help="keep every k-th NPC-frame plus every interrupt-positive frame (chunks still use every "
                             "tick); 1 = all frames (~5.7 GB for 1000 episodes)")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--min-npcs", type=int, default=3)
    parser.add_argument("--max-npcs", type=int, default=25)
    parser.add_argument("--compress", action="store_true")
    parser.add_argument("--replay-dir", type=str, default=None, help="export HTML replays of the first episodes")
    parser.add_argument("--replays", type=int, default=2)
    parser.add_argument("--audit-json", type=Path, default=None)
    parser.add_argument("--canon-mix", action=argparse.BooleanOptionalAction, default=True,
                        help="bind each episode to a world-canon cast (personas + named ally/rival ties)")
    parser.add_argument("--world-split", choices=("train", "eval_holdout"), default="train",
                        help="canon worlds to draw from; eval_holdout is for held-out validation files ONLY")
    parser.add_argument("--routine-ratio", type=float, default=0.20,
                        help="WP2.6 share of calm living-world routine episodes (0 = crisis episodes only)")
    parser.add_argument("--s1-version", choices=("v2", "v3"), default="v2",
                        help="System-1 observation/action schema version (v2=111/55/8-misc, v3=125/60/16-act+dual-gate)")
    args = parser.parse_args(argv)
    if not 0.0 <= args.routine_ratio <= 1.0:
        parser.error("--routine-ratio must be within [0, 1]")
    if not 3 <= args.min_npcs <= args.max_npcs <= 25:
        parser.error("NPC counts must satisfy 3 <= min <= max <= 25")
    print(f"npc-bench data_gen ({args.s1_version}): {args.episodes} episodes x {args.ticks} ticks, seed {args.seed}, "
          f"{args.workers} worker(s), canon-mix {'on (' + args.world_split + ')' if args.canon_mix else 'off'}, "
          f"routine-ratio {args.routine_ratio:.2f}")
    arrays, audit = generate_dataset(args.episodes, args.seed, args.ticks, args.stride, args.workers, args.min_npcs,
                                     args.max_npcs, args.replay_dir, args.replays if args.replay_dir else 0,
                                     progress=True, canon_mix=args.canon_mix, world_split=args.world_split,
                                     routine_ratio=args.routine_ratio, s1_version=args.s1_version)
    path = save_npz(args.out, arrays, args.compress, s1_version=args.s1_version)
    size_mb = path.stat().st_size / 1e6
    print(f"\nWrote {path} ({size_mb:.1f} MB) in {audit['elapsed_s']:.1f} s")
    preview_keys = ("obs", "cond", "motor_chunks", "action_label", "gate_labels", "episode_ids") if args.s1_version == "v3" else (
        "obs", "cond", "action_chunks", "interrupt_label", "episode_ids", "staleness_ms"
    )
    for k in preview_keys:
        if k in arrays:
            print(f"  {k:<16} {arrays[k].shape} {arrays[k].dtype}")
    print("\nAutomated realism audit")
    print(format_audit(audit))
    audit_json = args.audit_json if args.audit_json is not None else path.with_name(path.stem + "_audit.json")
    audit_json.parent.mkdir(parents=True, exist_ok=True)
    audit_json.write_text(json.dumps(audit, indent=2, default=float) + "\n", encoding="utf-8")
    print(f"Realism audit JSON written to {audit_json}")
    return 0 if audit["nan_free"] else 1


if __name__ == "__main__":
    sys.exit(main())

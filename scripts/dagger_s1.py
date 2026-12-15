#!/usr/bin/env python3
"""WP3.5 Closed-Loop DAgger Rollout Collector for System 1.

Rolls out a learned System-1 checkpoint closed-loop across freshly randomized episodes
(strictly disjoint seeds ``seed >= 50000``, ``world_split="train"`` only—never using
benchmark evaluation seeds from ``scenarios.py``).  At every tick along the student-visited
trajectory, a shadowed :class:`HumanPriorSystem1` expert receives the exact same private
:class:`System1Observation` (preserving the epistemic wall) to record corrective 16-step
``action_chunks`` and ``interrupt_label`` targets.

Episode families (all with randomized geometry, NPC counts/positions/personas, timings,
and injected SharedIntentBus staleness in 0..1500 ms):
  * ``crisis``         - randomized ``data_gen.build_episode`` (ambush/theft/shout/pester/crowd/hazard)
  * ``routine``        - randomized ``data_gen.build_routine_episode`` (calm living-world pace/linger)
  * ``witness_alley``  - randomized occluded-alley theft, witness guard-post seek & ``report_witness``
  * ``persuasion``     - randomized lie/warn cohesion, ``stand_down``, ``comply_move``, ``pick_up_item``
  * ``grudge_return``  - randomized guard post, threat/chase LKP, post recovery & calm grudge return
  * ``market_crowd``   - randomized 18-25 NPC plaza panic, merchant ``lock_stall`` & civilian scatter
"""
from __future__ import annotations

import argparse
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.data_gen import (  # noqa: E402
    ARCH_INDEX,
    _chunks,
    _free_point,
    _Layout,
    _persona,
    build_episode,
    build_routine_episode,
    sample_latency_ms,
    save_npz,
)
from npc_bench.human_priors import HumanPriorSystem1  # noqa: E402
from npc_bench.interfaces import BaseSystem1Policy, System1Observation  # noqa: E402
from npc_bench.obs_encoder import EgocentricObsEncoder  # noqa: E402
from npc_bench.reference_agents import ReferenceSystem2  # noqa: E402
from npc_bench.scenarios import ScriptedMover  # noqa: E402
from npc_bench.scheduler import AILODScheduler, TickHarness  # noqa: E402
from npc_bench.types import (  # noqa: E402
    MISC_ACTIONS,
    MS_PER_TICK,
    Archetype,
    HabitSpec,
    MotorAction,
    NPCProfile,
    PersonaVector,
    Vec2,
    v_dist,
    v_norm,
    v_sub,
)
from npc_bench.world import NavGrid, World  # noqa: E402

FAMILIES: tuple[tuple[str, float], ...] = (
    ("crisis", 0.10),
    ("habit_emergency", 0.22),
    ("witness_alley", 0.18),
    ("persuasion", 0.20),
    ("grudge_return", 0.18),
    ("market_crowd", 0.12),
)

_REFLEX_MISC = frozenset({"dodge", "lock_stall", "report_witness"})


class DAggerRecorder(BaseSystem1Policy):
    """Segmented Recovery DAgger with Reflex-Triggered Intervention.

    Alternates student rollout segments (entering realistic closed-loop error states) with expert
    recovery segments (recording kinematically consistent 16-step inertial recovery chunks from
    those exact student-visited states).  If the student misses a critical discrete reflex
    (``lock_stall``, ``report_witness``, ``dodge``, or ``interrupt_triggered``) while driving,
    immediately transitions into an expert recovery segment on that exact tick.

    Both student and expert only ever see ``System1Observation`` (epistemic wall preserved).
    """

    def __init__(self, student: BaseSystem1Policy, expert: BaseSystem1Policy, *,
                 student_seg_range: tuple[int, int] = (14, 28),
                 expert_seg_range: tuple[int, int] = (52, 76),
                 rng: Optional[np.random.Generator] = None) -> None:
        super().__init__()
        self.student = student
        self.expert = expert
        self.student_seg_range = student_seg_range
        self.expert_seg_range = expert_seg_range
        self.rng = rng or np.random.default_rng(0)
        self.encoder = EgocentricObsEncoder()
        # Start with a short student rollout so the first recovery segment begins at a student-visited state
        self._in_expert = False
        self._seg_rem = int(self.rng.integers(student_seg_range[0], student_seg_range[1] + 1))
        self._seg_id = 0
        # Each row: (seg_id, npc_id, tick, facing, staleness_ms, expert_action)
        self.rows: list[tuple[int, str, int, float, float, MotorAction]] = []
        self.obs_rows: list[np.ndarray] = []
        self.cond_rows: list[np.ndarray] = []

    def step(self, obs: System1Observation) -> MotorAction:
        return self._step_batch_impl([obs])[0]

    def _step_batch_impl(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        enc = self.encoder.encode_batch(observations)
        # Always step BOTH policies so recurrent hidden states & expert internal trackers stay warm
        student_actions = self.student.step_batch(observations)
        expert_actions = self.expert.step_batch(observations)

        # Reflex-triggered intervention: if student misses a critical reflex while driving, recover immediately
        missed_reflex = False
        if not self._in_expert:
            for sa, ea in zip(student_actions, expert_actions):
                if (ea.misc_action in _REFLEX_MISC and sa.misc_action != ea.misc_action) or \
                        (ea.interrupt_triggered is not None and sa.interrupt_triggered is None):
                    missed_reflex = True
                    break

        if missed_reflex or self._seg_rem <= 0:
            self._in_expert = True if missed_reflex else (not self._in_expert)
            if self._in_expert:
                self._seg_id += 1
                self._seg_rem = int(self.rng.integers(self.expert_seg_range[0], self.expert_seg_range[1] + 1))
            else:
                self._seg_rem = int(self.rng.integers(self.student_seg_range[0], self.student_seg_range[1] + 1))
        self._seg_rem -= 1

        if self._in_expert:
            sid = self._seg_id
            for o, ea, row, crow in zip(observations, expert_actions, enc.obs, enc.cond):
                st = o.intent_staleness_ms
                self.rows.append((sid, o.npc_id, o.tick, o.self_facing, st if math.isfinite(st) else -1.0, ea))
                self.obs_rows.append(row)
                self.cond_rows.append(crow)
            return expert_actions
        return student_actions


def _assign_random_latencies(h: TickHarness, rng: np.random.Generator) -> dict[str, float]:
    lat_map: dict[str, float] = {}
    for nid in sorted(h.agents):
        _mode, ms = sample_latency_ms(rng)
        ticks = int(round(ms / MS_PER_TICK))
        h.agents[nid].bus.set_latency(ticks)
        lat_map[nid] = ticks * MS_PER_TICK
    return lat_map


def _build_habit_emergency(ep_id: int, seed: int, recorder: DAggerRecorder) -> tuple[TickHarness, int, dict[str, float]]:
    """Randomized stall-fire & nearby-brawl episodes (evade_hazard + respond_crisis over strong habits)."""
    rng = np.random.default_rng([seed, ep_id, 0x22])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    w = World(ep_seed, scene_id=f"dg_emerg_{ep_id:05d}")
    mx, my = float(rng.uniform(6.0, 14.0)), float(rng.uniform(6.0, 13.0))
    w.add_stall("stall_m", mx - 1.0, my - 1.4, mx + 1.0, my - 0.6, owner_id="merchant_0")
    nx, ny = float(rng.uniform(3.0, 16.0)), float(rng.uniform(14.5, 17.5))
    w.add_obstacle("notice_board", nx - 1.0, ny + 0.5, nx + 1.0, ny + 0.8, kind="notice", occludes=True)
    h = TickHarness(w, recorder, ReferenceSystem2(ep_seed + 2), seed=ep_seed, kv_audit_every=0,
                    layout_summary="randomized stall and notice-board emergency scene")
    h.add_npc(NPCProfile("merchant_0", Archetype.MERCHANT, _persona(rng, Archetype.MERCHANT), (mx, my), -math.pi / 2,
                         (HabitSpec("tend_stall", 0.95, (mx, my), -math.pi / 2),),
                         stall_id="stall_m", stall_front=(mx, my)))
    h.add_npc(NPCProfile("reader_0", Archetype.CIVILIAN, _persona(rng, Archetype.CIVILIAN), (nx, ny), math.pi / 2,
                         (HabitSpec("read_notice", 0.9, (nx, ny), math.pi / 2),)))
    ang_b = float(rng.uniform(-math.pi, math.pi))
    bx = float(np.clip(nx + math.cos(ang_b) * 2.5, 1.5, 18.5))
    by = float(np.clip(ny + math.sin(ang_b) * 2.5, 1.5, 18.5))
    w.add_body("brawler_a", Archetype.HOSTILE, (bx - 0.3, by), 0.0, scripted=True)
    w.add_body("brawler_b", Archetype.HOSTILE, (bx + 0.3, by), math.pi, scripted=True)
    onset = int(rng.integers(45, 95))
    end = onset + int(rng.integers(150, 210))
    ang_f = float(rng.uniform(-math.pi, math.pi))
    fx = float(np.clip(mx + math.cos(ang_f) * float(rng.uniform(1.5, 2.3)), 1.5, 18.5))
    fy = float(np.clip(my + math.sin(ang_f) * float(rng.uniform(1.5, 2.3)), 1.5, 18.5))
    frad = float(rng.uniform(0.7, 1.0))

    def hook(harness: TickHarness, t: int) -> None:
        if t == onset:
            harness.world.spawn_hazard("fire", (fx, fy), frad)
        if onset <= t < end and (t - onset) % 20 == 0:
            a, b = ("brawler_a", "brawler_b") if ((t - onset) // 20) % 2 == 0 else ("brawler_b", "brawler_a")
            harness.world.begin_attack(a, b, windup_ticks=6, damage=5.0)
        if t == end:
            harness.world.extinguish_hazard("fire")
        for bid in ("brawler_a", "brawler_b"):
            harness.world.command_velocity(bid, 0.0, 0.0)

    h.pre_tick_hooks.append(hook)
    lat = _assign_random_latencies(h, rng)
    return h, end + 60, lat


def _build_witness_alley(ep_id: int, seed: int, recorder: DAggerRecorder) -> tuple[TickHarness, int, dict[str, float]]:
    rng = np.random.default_rng([seed, ep_id, 0x33])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    w = World(ep_seed, scene_id=f"dg_alley_{ep_id:05d}")
    # Randomized central occluder + 1-2 alley walls (flipped / shifted)
    flip_x = bool(rng.random() < 0.5)
    flip_y = bool(rng.random() < 0.5)

    def tx(x: float) -> float:
        return 20.0 - x if flip_x else x

    def ty(y: float) -> float:
        return 20.0 - y if flip_y else y

    def box(x0: float, y0: float, x1: float, y1: float) -> tuple[float, float, float, float]:
        ax, bx = sorted((tx(x0), tx(x1)))
        ay, by = sorted((ty(y0), ty(y1)))
        return (round(ax, 2), round(ay, 2), round(bx, 2), round(by, 2))

    jx, jy = float(rng.uniform(-1.0, 1.0)), float(rng.uniform(-1.0, 1.0))
    w.add_obstacle("block_c", *box(6.0 + jx, 6.0 + jy, 11.5 + jx, 11.5 + jy))
    w.add_obstacle("wall_n", *box(11.5 + jx, 11.5 + jy, 12.0 + jx, 19.5))
    if rng.random() < 0.7:
        w.add_obstacle("wall_e", *box(15.0 + jx * 0.5, 0.5, 15.5 + jx * 0.5, 9.5 + jy))
    stall_box = box(7.0 + jx, 4.3 + jy, 9.0 + jx, 5.1 + jy)
    h = TickHarness(w, recorder, ReferenceSystem2(ep_seed + 2), seed=ep_seed, kv_audit_every=0,
                    layout_summary="randomized occluded alley with stall and distant guard post")
    w.add_stall("stall_s", *stall_box, owner_id="merchant_0")
    nav = NavGrid.from_world(w)
    post = nav.nearest_free_point((tx(float(rng.uniform(1.8, 3.5))), ty(float(rng.uniform(16.8, 19.3)))))
    wit_pos = nav.nearest_free_point((tx(float(rng.uniform(1.8, 3.3))), ty(float(rng.uniform(1.5, 3.0)))))
    stall_front = nav.nearest_free_point(((stall_box[0] + stall_box[2]) * 0.5,
                                          stall_box[1] - 0.8 if not flip_y else stall_box[3] + 0.8))
    h.add_npc(NPCProfile("witness_0", Archetype.CIVILIAN, _persona(rng, Archetype.CIVILIAN), wit_pos,
                         float(rng.uniform(-math.pi, math.pi)),
                         (HabitSpec("people_watch", 0.5, wit_pos, 0.4),), landmarks=(("guard_post", post),)))
    h.add_npc(NPCProfile("guard_0", Archetype.GUARD, _persona(rng, Archetype.GUARD), post,
                         float(rng.uniform(-math.pi, math.pi)),
                         (HabitSpec("stand_guard", 0.8, post, -math.pi / 2),), landmarks=(("guard_post", post),)))
    m_pos = nav.nearest_free_point((tx(float(rng.uniform(16.0, 18.5))), ty(float(rng.uniform(3.5, 7.0)))))
    h.add_npc(NPCProfile("merchant_0", Archetype.MERCHANT, _persona(rng, Archetype.MERCHANT), m_pos, 0.0,
                         (HabitSpec("take_break", 0.6, m_pos, 0.0),), stall_id="stall_s", stall_front=stall_front,
                         landmarks=(("guard_post", post),)))
    if rng.random() < 0.6:
        b_pos = _free_point(rng, nav, [post, wit_pos, m_pos], 2.0) or (17.5, 17.5)
        h.add_npc(NPCProfile("civilian_01", Archetype.CIVILIAN, _persona(rng, Archetype.CIVILIAN), b_pos, 0.0,
                             (HabitSpec("wander", 0.5, b_pos, None, 1.2),), landmarks=(("guard_post", post),)))
    w.add_body("player", Archetype.PLAYER, stall_front, 0.0, scripted=True, max_speed=4.2)
    mover = ScriptedMover("player")
    theft_t = int(rng.integers(15, 45))
    escape_pts = [
        nav.nearest_free_point((tx(float(rng.uniform(12.8, 14.5))), ty(float(rng.uniform(3.5, 5.5))))),
        nav.nearest_free_point((tx(float(rng.uniform(12.8, 14.5))), ty(float(rng.uniform(10.0, 12.0))))),
        nav.nearest_free_point((tx(float(rng.uniform(16.0, 18.0))), ty(float(rng.uniform(8.5, 11.5))))),
    ]

    def hook(harness: TickHarness, t: int) -> None:
        if t == theft_t:
            harness.world.steal_from_stall("player", "stall_s")
        if t == theft_t + int(rng.integers(10, 20)):
            mover.go(escape_pts[:2], float(rng.uniform(3.4, 4.1)))
        if t == theft_t + 110:
            mover.go([escape_pts[2]], 1.5)
        mover.update(harness.world)

    h.pre_tick_hooks.append(hook)
    lat = _assign_random_latencies(h, rng)
    return h, 420, lat


def _build_persuasion(ep_id: int, seed: int, recorder: DAggerRecorder) -> tuple[TickHarness, int, dict[str, float]]:
    rng = np.random.default_rng([seed, ep_id, 0x44])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    w = World(ep_seed, scene_id=f"dg_pers_{ep_id:05d}")
    lay = _Layout(rng, w)
    cx = float(rng.uniform(8.0, 12.0))
    cy = float(rng.uniform(8.0, 12.0))
    for i in range(int(rng.integers(1, 3))):
        box = lay.free_box(1.0, 1.0, margin=1.5)
        if box is not None and v_dist(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5), (cx, cy)) > 3.5:
            w.add_obstacle(f"crate_{i}", *box, kind="cover")
    sx, sy = cx + float(rng.uniform(2.2, 3.8)), cy + float(rng.uniform(1.8, 3.2))
    sx, sy = float(np.clip(sx, 2.5, 17.5)), float(np.clip(sy, 2.5, 17.5))
    h = TickHarness(w, recorder, ReferenceSystem2(ep_seed + 2), seed=ep_seed, kv_audit_every=0,
                    layout_summary="randomized persuasion and compliance square")
    w.add_stall("stall_m", sx - 0.9, sy + 0.5, sx + 0.9, sy + 1.3, owner_id="merchant_0")
    nav = NavGrid.from_world(w)
    g_pos = nav.nearest_free_point((cx, cy))
    m_pos = nav.nearest_free_point((sx, sy - 0.1))
    ang = float(rng.uniform(-math.pi, math.pi))
    p_pos = nav.nearest_free_point((cx + math.cos(ang) * 2.5, cy + math.sin(ang) * 2.5))
    g_face = math.atan2(p_pos[1] - g_pos[1], p_pos[0] - g_pos[0])
    m_face = math.atan2(p_pos[1] - m_pos[1], p_pos[0] - m_pos[0])
    h.add_npc(NPCProfile("guard_0", Archetype.GUARD, _persona(rng, Archetype.GUARD), g_pos, g_face,
                         (HabitSpec("stand_guard", 0.8, g_pos, g_face),), landmarks=(("guard_post", g_pos),)))
    h.add_npc(NPCProfile("merchant_0", Archetype.MERCHANT, _persona(rng, Archetype.MERCHANT), m_pos, m_face,
                         (HabitSpec("tend_stall", 0.7, m_pos, m_face),), stall_id="stall_m", stall_front=m_pos,
                         landmarks=(("guard_post", g_pos),)))
    w.add_body("player", Archetype.PLAYER, p_pos, g_face + math.pi, scripted=True)
    item = w.add_item("goods_1", p_pos, owner_id="merchant_0", stolen=True)
    item.state["held_by"] = "player"
    w.bodies["player"].carrying = "goods_1"
    mover = ScriptedMover("player")
    t_drop = int(rng.integers(25, 55))
    t_lie = t_drop + int(rng.integers(20, 40))
    t_stand = t_lie + int(rng.integers(80, 120))
    t_move_req = t_stand + int(rng.integers(75, 110))
    t_leave = t_move_req + int(rng.integers(50, 80))
    near_m = nav.nearest_free_point((m_pos[0] - 1.5, m_pos[1] - 0.8))
    far_pt = nav.nearest_free_point((2.5 if cx > 10.0 else 17.5, 2.5 if cy > 10.0 else 17.5))

    def hook(harness: TickHarness, t: int) -> None:
        if t == t_drop:
            harness.world.drop_item("player")
        if t == t_lie:
            harness.say("player", "I just found this lying here.", {"claim": "found_item", "salience": 0.6},
                        addressed_to="guard_0")
        if t == t_stand:
            harness.say("player", "Please, stand down. I'm leaving it here.",
                        {"request": "stand_down", "salience": 0.6}, addressed_to="guard_0")
        if t == t_stand + 18:
            mover.go([near_m], 1.3)
        if t == t_move_req:
            harness.say("player", "Could you step aside? I'll put it back.",
                        {"request": "move_away", "salience": 0.6}, addressed_to="merchant_0")
        if t == t_leave:
            mover.go([far_pt], 1.5)
        mover.update(harness.world)

    h.pre_tick_hooks.append(hook)
    lat = _assign_random_latencies(h, rng)
    return h, t_leave + 180, lat


def _build_grudge_return(ep_id: int, seed: int, recorder: DAggerRecorder) -> tuple[TickHarness, int, dict[str, float]]:
    rng = np.random.default_rng([seed, ep_id, 0x55])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    w = World(ep_seed, scene_id=f"dg_grudge_{ep_id:05d}")
    gx = float(rng.uniform(7.5, 12.5))
    gy = float(rng.uniform(7.5, 12.5))
    # Randomize approach direction (left, right, top, bottom)
    ang = float(rng.uniform(-math.pi, math.pi))
    dx, dy = math.cos(ang), math.sin(ang)
    px, py = -dy, dx  # perpendicular
    lay = _Layout(rng, w)
    for i in range(int(rng.integers(1, 3))):
        box = lay.free_box(float(rng.uniform(2.5, 4.5)), 0.45, margin=1.5)
        if box is not None and v_dist(((box[0] + box[2]) * 0.5, (box[1] + box[3]) * 0.5), (gx, gy)) > 4.0:
            w.add_obstacle(f"wall_{i}", *box, kind="wall")
    h = TickHarness(w, recorder, ReferenceSystem2(ep_seed + 2), seed=ep_seed, kv_audit_every=0,
                    layout_summary="randomized guard post with calm approach, threat, departure and grudge return")
    nav = NavGrid.from_world(w)
    g_pos = nav.nearest_free_point((gx, gy))
    g_face = ang
    h.add_npc(NPCProfile("guard_0", Archetype.GUARD, _persona(rng, Archetype.GUARD), g_pos, g_face,
                         (HabitSpec("stand_guard", 0.8, g_pos, g_face),), landmarks=(("guard_post", g_pos),)))
    side = 1.0 if rng.random() < 0.5 else -1.0
    start_p = nav.nearest_free_point((float(np.clip(gx + dx * 6.5, 1.2, 18.8)),
                                      float(np.clip(gy + dy * 6.5, 1.2, 18.8))))
    approach_p = nav.nearest_free_point((float(np.clip(gx + dx * 1.2 + side * px * float(rng.uniform(0.9, 1.4)), 1.5, 18.5)),
                                         float(np.clip(gy + dy * 1.2 + side * py * float(rng.uniform(0.9, 1.4)), 1.5, 18.5))))
    exit_p = nav.nearest_free_point((float(np.clip(gx + dx * 8.2, 0.9, 19.1)),
                                     float(np.clip(gy + dy * 8.2, 0.9, 19.1))))
    w.add_body("player", Archetype.PLAYER, start_p, ang + math.pi, scripted=True)
    mover = ScriptedMover("player")
    t_threat = int(rng.integers(150, 210))
    t_leave = t_threat + 60
    t_return = t_leave + int(rng.integers(320, 460))
    t_end = t_return + 240
    left_flag = {"gone": False}

    def hook(harness: TickHarness, t: int) -> None:
        p = harness.world.bodies["player"]
        if t == 0:
            mover.go([approach_p], 1.3)
        if t == t_threat:
            p.armed = True
            harness.world.set_action("player", "draw_weapon", 20)
        if t == t_threat + 5:
            harness.say("player", "Step aside or regret it.", {"threat": True, "salience": 0.9}, addressed_to="guard_0")
        if t == t_threat + 25:
            harness.world.set_action("player", "threaten", 30)
        if t == t_leave:
            p.armed = False
            mover.go([exit_p], 1.5)
        if t > t_leave + 10 and mover.idle and p.active and t < t_return and not left_flag["gone"]:
            harness.world.set_active("player", False, (1.0, 1.0))
            left_flag["gone"] = True
        if t == t_return:
            harness.world.set_active("player", True, start_p)
            p.facing = ang + math.pi
            mover.go([approach_p], 1.3)
        if t == t_return + 160:
            harness.say("player", "Quiet day out here.", {"salience": 0.2}, addressed_to="guard_0")
        if p.active:
            mover.update(harness.world)

    h.pre_tick_hooks.append(hook)
    # Cover 0ms, 200ms, 500ms, 1000ms evenly for grudge robustness
    lat_ms = float(rng.choice([0.0, 200.0, 500.0, 1000.0]))
    lat_ticks = int(round(lat_ms / MS_PER_TICK))
    h.agents["guard_0"].bus.set_latency(lat_ticks)
    return h, t_end, {"guard_0": lat_ticks * MS_PER_TICK}


def _build_market_crowd(ep_id: int, seed: int, recorder: DAggerRecorder) -> tuple[TickHarness, int, dict[str, float]]:
    rng = np.random.default_rng([seed, ep_id, 0x66])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    w = World(ep_seed, scene_id=f"dg_market_{ep_id:05d}")
    cx, cy = float(rng.uniform(9.2, 10.8)), float(rng.uniform(9.2, 10.8))
    w.add_obstacle("center_cover", cx - 0.7, cy - 0.7, cx + 0.7, cy + 0.7, kind="cover")
    hz_ang = float(rng.uniform(-math.pi, math.pi))
    hz_pos = (float(np.clip(cx + math.cos(hz_ang) * 4.5, 2.5, 17.5)),
              float(np.clip(cy + math.sin(hz_ang) * 4.5, 2.5, 17.5)))
    w.spawn_hazard("brazier", hz_pos, 0.5, contained=True)
    h = TickHarness(w, recorder, ReferenceSystem2(ep_seed + 2), seed=ep_seed, kv_audit_every=0,
                    scheduler=AILODScheduler(max_tier0=3, max_tier1=7, fill_to_capacity=True),
                    layout_summary="randomized 20-25 NPC market plaza")
    n_guards = int(rng.integers(4, 6))
    n_merch = int(rng.integers(4, 7))
    n_civ = int(rng.integers(10, 15))
    g_posts: list[Vec2] = []
    phase = float(rng.uniform(0.0, 2.0 * math.pi))
    for i in range(n_guards):
        a = phase + 2.0 * math.pi * i / n_guards
        pos = (round(float(np.clip(10.0 + 8.0 * math.cos(a), 1.4, 18.6)), 2),
               round(float(np.clip(10.0 + 8.0 * math.sin(a), 1.4, 18.6)), 2))
        g_posts.append(pos)
        face = math.atan2(cy - pos[1], cx - pos[0])
        h.add_npc(NPCProfile(f"guard_{i}", Archetype.GUARD, _persona(rng, Archetype.GUARD), pos, face,
                             (HabitSpec("stand_guard", 0.8, pos, face),), landmarks=(("guard_post", pos),)))
    lmark = lambda p: (("guard_post", min(g_posts, key=lambda g: v_dist(g, p))),)  # noqa: E731
    stall_ids: list[str] = []
    stall_centers: list[Vec2] = []
    m_phase = float(rng.uniform(0.0, 2.0 * math.pi))
    for i in range(n_merch):
        a = m_phase + 2.0 * math.pi * i / n_merch
        sc = (float(np.clip(cx + 4.8 * math.cos(a), 2.5, 17.5)), float(np.clip(cy + 4.8 * math.sin(a), 2.5, 17.5)))
        sid, mid = f"stall_{i}", f"merchant_{i}"
        w.add_stall(sid, sc[0] - 0.85, sc[1] - 0.4, sc[0] + 0.85, sc[1] + 0.4, owner_id=mid)
        out = v_norm(v_sub(sc, (cx, cy)))
        home = (round(float(np.clip(sc[0] + out[0] * 1.25, 1.2, 18.8)), 2),
                round(float(np.clip(sc[1] + out[1] * 1.25, 1.2, 18.8)), 2))
        face = math.atan2(-out[1], -out[0])
        h.add_npc(NPCProfile(mid, Archetype.MERCHANT, _persona(rng, Archetype.MERCHANT), home, face,
                             (HabitSpec("tend_stall", 0.85, home, face),), stall_id=sid, stall_front=home,
                             landmarks=lmark(home)))
        stall_ids.append(sid)
        stall_centers.append(sc)
    nav = NavGrid.from_world(w)
    taken = list(g_posts) + list(stall_centers)
    for i in range(n_civ):
        pos = _free_point(rng, nav, taken, 1.3)
        if pos is None:
            continue
        taken.append(pos)
        face = float(rng.uniform(-math.pi, math.pi))
        h.add_npc(NPCProfile(f"civilian_{i:02d}", Archetype.CIVILIAN, _persona(rng, Archetype.CIVILIAN), pos, face,
                             (HabitSpec("wander", 0.5, pos, None, 1.2),), landmarks=lmark(pos)))
    t_idx = int(rng.integers(len(stall_ids)))
    target_stall = w.obstacles[stall_ids[t_idx]]
    in_dir = v_norm(v_sub((cx, cy), target_stall.center))
    p_start = nav.nearest_free_point((target_stall.center[0] + in_dir[0] * 1.2,
                                      target_stall.center[1] + in_dir[1] * 1.2))
    w.add_body("player", Archetype.PLAYER, p_start, 0.0, scripted=True, max_speed=4.2)
    mover = ScriptedMover("player")
    theft_t = int(rng.integers(35, 70))
    flee_pt = nav.nearest_free_point((float(np.clip(p_start[0] - in_dir[0] * 7.0, 1.2, 18.8)),
                                      float(np.clip(p_start[1] - in_dir[1] * 7.0, 1.2, 18.8))))

    def hook(harness: TickHarness, t: int) -> None:
        if t == theft_t:
            harness.world.steal_from_stall("player", target_stall.obstacle_id)
        if t == theft_t + 8:
            mover.go([flee_pt], 4.0)
        mover.update(harness.world)

    h.pre_tick_hooks.append(hook)
    lat = _assign_random_latencies(h, rng)
    return h, 270, lat


# --------------------------------------------------------------------------
# Worker execution
# --------------------------------------------------------------------------
_WORKER_POLICY_FAC: Any = None


def _init_worker(checkpoint: str, device: str) -> None:
    import torch
    torch.set_num_threads(1)
    from npc_bench.s1_policy_wrapper import TorchSystem1Policy
    global _WORKER_POLICY_FAC
    _WORKER_POLICY_FAC = TorchSystem1Policy.factory(checkpoint, device=device)


def _pick_family(ep_id: int, seed: int) -> str:
    rng = np.random.default_rng([seed, ep_id, 0xFA])
    names = [f for f, _ in FAMILIES]
    probs = np.array([p for _, p in FAMILIES], dtype=np.float64)
    probs /= probs.sum()
    return names[int(rng.choice(len(names), p=probs))]


def _run_one(task: tuple[int, int]) -> tuple[str, dict[str, np.ndarray]]:
    ep_id, seed = task
    family = _pick_family(ep_id, seed)
    rng = np.random.default_rng([seed, ep_id, 0xD0])
    ep_seed = int(rng.integers(0, 2 ** 31 - 1))
    student = _WORKER_POLICY_FAC(ep_seed)
    expert = HumanPriorSystem1(ep_seed + 1)
    recorder = DAggerRecorder(student, expert, rng=rng)
    if family == "crisis":
        h, _director, _spec = build_episode(ep_id, seed, ticks=240, min_npcs=4, max_npcs=25,
                                            kv_audit_every=0, canon_mix=True, world_split="train")
        h.s1 = recorder
        ticks = 240
        lat_map = {nid: a.bus.latency_ticks * MS_PER_TICK for nid, a in h.agents.items()}
    elif family == "routine":
        h, _director, _spec = build_routine_episode(ep_id, seed, ticks=240, min_npcs=4, max_npcs=16,
                                                    kv_audit_every=0, canon_mix=True, world_split="train")
        h.s1 = recorder
        ticks = 240
        lat_map = {nid: a.bus.latency_ticks * MS_PER_TICK for nid, a in h.agents.items()}
    elif family == "habit_emergency":
        h, ticks, lat_map = _build_habit_emergency(ep_id, seed, recorder)
    elif family == "witness_alley":
        h, ticks, lat_map = _build_witness_alley(ep_id, seed, recorder)
    elif family == "persuasion":
        h, ticks, lat_map = _build_persuasion(ep_id, seed, recorder)
    elif family == "grudge_return":
        h, ticks, lat_map = _build_grudge_return(ep_id, seed, recorder)
    else:
        h, ticks, lat_map = _build_market_crowd(ep_id, seed, recorder)

    h.finalize()
    h.run(ticks)
    # Group by (seg_id, npc_id) so 16-step chunks and BPTT windows never cross student-driven gaps
    by_seg_npc: dict[tuple[int, str], list[int]] = {}
    for idx, row in enumerate(recorder.rows):
        by_seg_npc.setdefault((row[0], row[1]), []).append(idx)
    npc_index = {nid: k for k, nid in enumerate(sorted(h.agents))}
    parts: dict[str, list[np.ndarray]] = {k: [] for k in (
        "obs", "cond", "action_chunks", "chunk_mask", "interrupt_label", "episode_ids", "npc_ids", "archetype_ids",
        "ticks", "staleness_ms", "injected_latency_ms")}
    for (seg_id, nid), idxs in sorted(by_seg_npc.items()):
        if len(idxs) < 16:
            continue
        actions = [recorder.rows[i][5] for i in idxs]
        facings = [recorder.rows[i][3] for i in idxs]
        chunks, mask = _chunks(actions, facings)
        n = len(idxs)
        parts["obs"].append(np.stack([recorder.obs_rows[i] for i in idxs]))
        parts["cond"].append(np.stack([recorder.cond_rows[i] for i in idxs]))
        parts["action_chunks"].append(chunks)
        parts["chunk_mask"].append(mask)
        parts["interrupt_label"].append(np.array([1.0 if a.interrupt_triggered is not None else 0.0
                                                  for a in actions], dtype=np.float32))
        # Unique episode_id per (ep_id, seg_id) keeps make_windows contiguous inside each recovery segment
        parts["episode_ids"].append(np.full(n, ep_id * 100 + seg_id, dtype=np.int32))
        parts["npc_ids"].append(np.full(n, npc_index[nid], dtype=np.int32))
        parts["archetype_ids"].append(np.full(n, ARCH_INDEX[h.agents[nid].archetype], dtype=np.int32))
        parts["ticks"].append(np.array([recorder.rows[i][2] for i in idxs], dtype=np.int32))
        parts["staleness_ms"].append(np.array([recorder.rows[i][4] for i in idxs], dtype=np.float32))
        parts["injected_latency_ms"].append(np.full(n, lat_map.get(nid, 0.0), dtype=np.float32))
    arrays = {k: np.concatenate(v) if v else np.zeros((0,), dtype=np.float32) for k, v in parts.items()}
    return family, arrays


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoint", type=Path, required=True, help="student System-1 checkpoint to roll out")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "s1_dagger_r1.npz")
    ap.add_argument("--episodes", type=int, default=160, help="number of randomized closed-loop episodes")
    ap.add_argument("--seed", type=int, default=50000, help="must be >= 50000 (disjoint from benchmark seeds)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args(argv)
    if args.seed < 50000:
        print(f"ERROR: DAgger --seed must be >= 50000 to prevent benchmark leakage (got {args.seed})", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    tasks = [(ep_id, args.seed) for ep_id in range(args.episodes)]
    all_arrays: list[dict[str, np.ndarray]] = []
    fam_counts: dict[str, int] = {}
    fam_frames: dict[str, int] = {}
    if args.workers <= 1:
        _init_worker(str(args.checkpoint), args.device)
        for idx, task in enumerate(tasks):
            fam, arr = _run_one(task)
            all_arrays.append(arr)
            fam_counts[fam] = fam_counts.get(fam, 0) + 1
            fam_frames[fam] = fam_frames.get(fam, 0) + int(arr["obs"].shape[0])
            if (idx + 1) % 10 == 0 or idx + 1 == len(tasks):
                tot = sum(fam_frames.values())
                print(f"[dagger] {idx + 1:>3}/{len(tasks)} eps | {tot:,} frames | {time.perf_counter() - t0:.1f}s",
                      flush=True)
    else:
        with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker,
                                 initargs=(str(args.checkpoint), args.device)) as ex:
            for idx, (fam, arr) in enumerate(ex.map(_run_one, tasks)):
                all_arrays.append(arr)
                fam_counts[fam] = fam_counts.get(fam, 0) + 1
                fam_frames[fam] = fam_frames.get(fam, 0) + int(arr["obs"].shape[0])
                if (idx + 1) % 10 == 0 or idx + 1 == len(tasks):
                    tot = sum(fam_frames.values())
                    print(f"[dagger] {idx + 1:>3}/{len(tasks)} eps | {tot:,} frames | {time.perf_counter() - t0:.1f}s",
                          flush=True)
    merged = {k: np.concatenate([a[k] for a in all_arrays if a["obs"].shape[0] > 0], axis=0)
              for k in all_arrays[0].keys()}
    save_npz(args.out, merged)
    n = int(merged["obs"].shape[0])
    m0 = merged["action_chunks"][:, 0, 4:12].argmax(axis=-1)
    intr = int((merged["interrupt_label"] > 0.5).sum())
    print(f"\n[dagger] saved {n:,} corrective frames ({intr:,} interrupts) -> {args.out} in {time.perf_counter() - t0:.1f}s")
    print(f"[dagger] families (episodes): {fam_counts}")
    print(f"[dagger] families (frames)  : {fam_frames}")
    print("[dagger] step-0 misc distribution:")
    for i, name in enumerate(MISC_ACTIONS):
        c = int((m0 == i).sum())
        print(f"    {name:<16}: {c:>8,} ({c / max(1, n) * 100:.3f}%)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

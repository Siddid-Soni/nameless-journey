"""Fixed-size egocentric ``float32`` observation encoder for learned System-1 policies.

The encoder turns one :class:`~npc_bench.interfaces.System1Observation` into a
fixed-dimension vector that GRU, CfC and Flow-Matching + ACT policies can
consume directly, plus a separate conditioning vector for FiLM layers.

**Epistemic wall.**  The only inputs are the fields of ``System1Observation``:
the NPC's private belief view, its own egocentric percepts, behavioural-memory
modifiers, the SharedIntentBus state (intent, staleness, broadcast), the legal
affordance list and the static, baked level geometry.  The encoder never sees
a ``World`` and raises ``TypeError`` if handed anything other than an
observation.  Moving an entity the NPC cannot perceive therefore cannot change
a single bit of the output (tested).

Layout (all in the NPC's local frame: +x forward along the heading, +y left):

====================  ====  ==========================================================
block                 dims  content
====================  ====  ==========================================================
geometry                16  egocentric raycasts to static geometry / world edge, [0, 1]
self                     6  v_fwd, v_lat, angular velocity, speed, alert level, busy
beliefs                 18  threat(4) LKP(6: +confidence, decay age) intent target(4) cover(4)
social                  16  4 nearest perceived neighbours x (rel_x, rel_y, rel_vx, rel_vy)
cond (FiLM)             55  traits(5) archetype(5) memory(3) intent(21)
                            stance(4: fear, trust, urgency, aggression) broadcast(5)
                            PE(staleness)(8) internal(1: stress)
                            routine(3: pace, linger, performing_activity)  [WP2.6]
====================  ====  ==========================================================

WP2.6 schema lock: ``OBS_DIM = 111`` / ``COND_DIM = 55``.  ``pace`` / ``linger`` come from the
persona (0.5 / 0.5 by default) and ``performing_activity`` is 1.0 while the NPC dwells at an active
routine spot (``routine:perform`` / ``routine:shelter`` activity), else 0.0.

``OBS_DIM`` is the full concatenated vector (base + cond); ``COND_DIM`` is the
conditioning slice that is also returned separately.
"""
from __future__ import annotations

import math
from typing import Any, Mapping, NamedTuple, Optional, Sequence

import numpy as np

from .interfaces import System1Observation
from .mind_state import BehaviorModifiers, is_hostile, routine_kind
from .types import (
    DT,
    MISC_ACTIONS,
    STANCE_KEYS,
    Archetype,
    InterruptEvent,
    MotorAction,
    SalienceTier,
    Vec2,
    clamp,
)

# --------------------------------------------------------------------------
# Dimensions and vocabularies
# --------------------------------------------------------------------------
N_RAYS: int = 16
RAY_RANGE_M: float = 5.0            # matches the 5 m radius of EgoSpatial.nearby_obstacles
BELIEF_RANGE_M: float = 12.0
SOCIAL_RANGE_M: float = 6.0
SPEED_NORM: float = 4.0             # m/s; above every archetype's max speed
ANG_VEL_NORM: float = 10.0          # rad/s
STALENESS_MAX_MS: float = 1500.0
N_NEIGHBOURS: int = 4
STALENESS_PE_DIM: int = 8

GEOMETRY_DIM = N_RAYS
SELF_DIM = 6
BELIEF_DIM = 18
SOCIAL_DIM = 4 * N_NEIGHBOURS
BASE_OBS_DIM = GEOMETRY_DIM + SELF_DIM + BELIEF_DIM + SOCIAL_DIM

ARCHETYPE_ORDER: tuple[Archetype, ...] = (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN,
                                          Archetype.HOSTILE, Archetype.PLAYER)
INTENT_VOCAB: tuple[str, ...] = (
    "none", "hold_position", "observe", "look_around", "turn_to_face", "greet", "converse", "warn", "confront",
    "approach", "back_away", "stand_down", "comply_move", "flee", "seek_cover", "call_guards", "lock_stall",
    "tend_stall", "pick_up_item", "investigate_lkp", "other",
)
BROADCAST_TYPES: tuple[str, ...] = ("theft_shout", "attack_shout", "threaten_shout", "panic", "hazard", "brawl")
_INTENT_INDEX = {name: i for i, name in enumerate(INTENT_VOCAB)}
_ARCH_INDEX = {a: i for i, a in enumerate(ARCHETYPE_ORDER)}
_BCAST_INDEX = {name: i + 1 for i, name in enumerate(BROADCAST_TYPES)}
_MISC_INDEX = {name: i for i, name in enumerate(MISC_ACTIONS)}

TRAIT_DIM = 5
ARCH_DIM = len(ARCHETYPE_ORDER)
MEMORY_DIM = 3
INTENT_DIM = len(INTENT_VOCAB)
STANCE_DIM = len(STANCE_KEYS)
BROADCAST_DIM = 5
INTERNAL_DIM = 1                    # WP2.5b: transient stress (patience stays System-2 side)
ROUTINE_DIM = 3                     # WP2.6: pace, linger, performing_activity
COND_DIM = TRAIT_DIM + ARCH_DIM + MEMORY_DIM + INTENT_DIM + STANCE_DIM + BROADCAST_DIM + STALENESS_PE_DIM + \
    INTERNAL_DIM + ROUTINE_DIM
OBS_DIM = BASE_OBS_DIM + COND_DIM

# action vector: [v_fwd, v_lat] / SPEED_NORM, [cos, sin] of facing relative to the frame heading,
# misc one-hot (8), interrupt flag, interrupt urgency
ACTION_DIM = 2 + 2 + len(MISC_ACTIONS) + 2


def _layout(blocks: Sequence[tuple[str, int]], start: int = 0) -> dict[str, slice]:
    out: dict[str, slice] = {}
    i = start
    for name, n in blocks:
        out[name] = slice(i, i + n)
        i += n
    return out


OBS_LAYOUT: Mapping[str, slice] = _layout([
    ("geometry", GEOMETRY_DIM), ("self", SELF_DIM), ("beliefs", BELIEF_DIM), ("social", SOCIAL_DIM),
    ("cond", COND_DIM)])
COND_LAYOUT: Mapping[str, slice] = _layout([
    ("traits", TRAIT_DIM), ("archetype", ARCH_DIM), ("memory", MEMORY_DIM), ("intent", INTENT_DIM),
    ("stance", STANCE_DIM), ("broadcast", BROADCAST_DIM), ("staleness_pe", STALENESS_PE_DIM),
    ("internal", INTERNAL_DIM), ("routine", ROUTINE_DIM)])
ACTION_LAYOUT: Mapping[str, slice] = _layout([
    ("velocity", 2), ("facing", 2), ("misc", len(MISC_ACTIONS)), ("interrupt", 2)])

USE_HABITS = frozenset({"tend_stall", "read_notice"})
_RAY_ANGLES = np.arange(N_RAYS, dtype=float) * (2.0 * math.pi / N_RAYS)


# --------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------
def staleness_pe(staleness_ms: float, dim: int = STALENESS_PE_DIM) -> np.ndarray:
    """Sinusoidal encoding of SharedIntentBus staleness, normalised over 0-1500 ms.

    ``s = clip(staleness, 0, 1500) / 1500``; pairs ``(sin(w_k s), cos(w_k s))`` with
    ``w_k = (pi / 2) * 2**k``.  Absent intents (infinite staleness) saturate at 1.
    """
    if dim % 2:
        raise ValueError("PE dimension must be even")
    s = staleness_ms if math.isfinite(staleness_ms) else STALENESS_MAX_MS
    s = clamp(float(s), 0.0, STALENESS_MAX_MS) / STALENESS_MAX_MS
    out = np.empty(dim, dtype=np.float32)
    for k in range(dim // 2):
        w = 0.5 * math.pi * (2.0 ** k)
        out[2 * k] = math.sin(w * s)
        out[2 * k + 1] = math.cos(w * s)
    return out


def _to_local(dx: float, dy: float, c: float, s: float) -> Vec2:
    """Rotate a world-frame vector into the frame whose +x axis has heading (c, s)."""
    return (dx * c + dy * s, -dx * s + dy * c)


def raycast_boxes(origins: np.ndarray, headings: np.ndarray, boxes: np.ndarray, width: float, height: float,
                  max_range: float = RAY_RANGE_M, n_rays: int = N_RAYS) -> np.ndarray:
    """Vectorised egocentric raycasts.  Returns ``(N, n_rays)`` hit distances clipped to ``max_range``.

    Ray ``k`` points at ``heading + 2*pi*k/n_rays``.  Static AABBs and the world
    boundary are both treated as solid.  An origin inside a box reports 0.
    """
    angles = headings[:, None] + (np.arange(n_rays, dtype=float) * (2.0 * math.pi / n_rays))[None, :]
    dx = np.cos(angles)
    dy = np.sin(angles)
    eps = 1e-12
    dxs = np.where(np.abs(dx) < eps, eps, dx)
    dys = np.where(np.abs(dy) < eps, eps, dy)
    ox = origins[:, 0:1]
    oy = origins[:, 1:2]
    # world edge: distance to the boundary the ray exits through
    tx = np.where(dx > 0, (width - ox) / dxs, (0.0 - ox) / dxs)
    ty = np.where(dy > 0, (height - oy) / dys, (0.0 - oy) / dys)
    dist = np.minimum(np.minimum(tx, ty), max_range)
    if boxes.shape[0]:
        bx0 = boxes[None, None, :, 0]
        by0 = boxes[None, None, :, 1]
        bx1 = boxes[None, None, :, 2]
        by1 = boxes[None, None, :, 3]
        idx = 1.0 / dxs[:, :, None]
        idy = 1.0 / dys[:, :, None]
        t1x = (bx0 - ox[:, :, None]) * idx
        t2x = (bx1 - ox[:, :, None]) * idx
        t1y = (by0 - oy[:, :, None]) * idy
        t2y = (by1 - oy[:, :, None]) * idy
        tnear = np.maximum(np.minimum(t1x, t2x), np.minimum(t1y, t2y))
        tfar = np.minimum(np.maximum(t1x, t2x), np.maximum(t1y, t2y))
        hit = (tfar >= np.maximum(tnear, 0.0)) & (tnear <= max_range)
        tb = np.where(hit, np.maximum(tnear, 0.0), np.inf).min(axis=2)
        dist = np.minimum(dist, tb)
    return np.clip(dist, 0.0, max_range)


def encode_action(action: MotorAction, heading: float = 0.0, speed_norm: float = SPEED_NORM) -> np.ndarray:
    """Encode a :class:`MotorAction` relative to a frame heading (0 = world frame)."""
    c, s = math.cos(heading), math.sin(heading)
    v_fwd, v_lat = _to_local(action.vx, action.vy, c, s)
    rel = action.facing_rad - heading
    out = np.zeros(ACTION_DIM, dtype=np.float32)
    out[0] = v_fwd / speed_norm
    out[1] = v_lat / speed_norm
    out[2] = math.cos(rel)
    out[3] = math.sin(rel)
    out[4 + _MISC_INDEX[action.misc_action]] = 1.0
    if action.interrupt_triggered is not None:
        out[4 + len(MISC_ACTIONS)] = 1.0
        out[5 + len(MISC_ACTIONS)] = clamp(float(action.interrupt_triggered.urgency), 0.0, 1.0)
    return out


def decode_action(vec: np.ndarray, heading: float = 0.0, speed_norm: float = SPEED_NORM, tick: int = 0,
                  interrupt_threshold: float = 0.5) -> MotorAction:
    """Inverse of :func:`encode_action` (round-trips up to float32 precision)."""
    v = np.asarray(vec, dtype=np.float64).reshape(-1)
    if v.shape[0] != ACTION_DIM:
        raise ValueError(f"action vector must have {ACTION_DIM} entries, got {v.shape[0]}")
    if not np.all(np.isfinite(v)):
        raise ValueError("action vector contains non-finite values")
    c, s = math.cos(heading), math.sin(heading)
    v_fwd, v_lat = float(v[0]) * speed_norm, float(v[1]) * speed_norm
    vx = v_fwd * c - v_lat * s
    vy = v_fwd * s + v_lat * c
    facing = heading + math.atan2(float(v[3]), float(v[2]))
    facing = (facing + math.pi) % (2.0 * math.pi) - math.pi
    misc = MISC_ACTIONS[int(np.argmax(v[4:4 + len(MISC_ACTIONS)]))]
    interrupt: Optional[InterruptEvent] = None
    if float(v[4 + len(MISC_ACTIONS)]) > interrupt_threshold:
        interrupt = InterruptEvent("learned_interrupt", None, int(tick),
                                   clamp(float(v[5 + len(MISC_ACTIONS)]), 0.0, 1.0))
    return MotorAction(vx, vy, facing, misc, interrupt)  # type: ignore[arg-type]


class EncodedObs(NamedTuple):
    obs: np.ndarray    # (OBS_DIM,) or (N, OBS_DIM); base features followed by cond
    cond: np.ndarray   # (COND_DIM,) or (N, COND_DIM)


# --------------------------------------------------------------------------
# Encoder
# --------------------------------------------------------------------------
class EgocentricObsEncoder:
    """Deterministic belief-only encoder.

    The only internal state is the previous facing of each NPC (to derive the
    angular-velocity feature), so successive calls must be made in tick order;
    :meth:`reset` clears it between episodes.
    """

    obs_dim: int = OBS_DIM
    cond_dim: int = COND_DIM
    action_dim: int = ACTION_DIM

    def __init__(self) -> None:
        self._last_facing: dict[str, tuple[int, float]] = {}

    def reset(self) -> None:
        self._last_facing.clear()

    # ----------------------------------------------------------------- API
    def encode(self, obs: System1Observation) -> EncodedObs:
        enc = self.encode_batch([obs])
        return EncodedObs(enc.obs[0], enc.cond[0])

    def encode_batch(self, observations: Sequence[System1Observation]) -> EncodedObs:
        """Encode a frame of observations into ``(N, OBS_DIM)`` and ``(N, COND_DIM)`` arrays."""
        n = len(observations)
        out = np.zeros((n, OBS_DIM), dtype=np.float32)
        if n == 0:
            return EncodedObs(out, np.zeros((0, COND_DIM), dtype=np.float32))
        for o in observations:
            if not isinstance(o, System1Observation):
                raise TypeError("EgocentricObsEncoder only accepts System1Observation (never world state)")
        origins = np.array([o.self_pos for o in observations], dtype=float)
        headings = np.array([o.self_facing for o in observations], dtype=float)
        boxes: dict[str, tuple[float, float, float, float]] = {}
        for o in observations:
            for ov in o.spatial.nearby_obstacles:
                boxes[ov.obstacle_id] = (ov.min_x, ov.min_y, ov.max_x, ov.max_y)
        box_arr = np.array([boxes[k] for k in sorted(boxes)], dtype=float).reshape(-1, 4)
        nav = observations[0].spatial.nav
        rays = raycast_boxes(origins, headings, box_arr, nav.width, nav.height)
        out[:, OBS_LAYOUT["geometry"]] = rays / RAY_RANGE_M
        for i, o in enumerate(observations):
            self._encode_row(o, out[i])
        cond = out[:, OBS_LAYOUT["cond"]].copy()
        if not np.all(np.isfinite(out)):
            raise FloatingPointError("encoder produced non-finite values")
        return EncodedObs(out, cond)

    # ------------------------------------------------------------- blocks
    def _encode_row(self, o: System1Observation, row: np.ndarray) -> None:
        c, s = math.cos(o.self_facing), math.sin(o.self_facing)
        pos = o.self_pos
        view = o.beliefs
        # --- self state --------------------------------------------------
        i0 = OBS_LAYOUT["self"].start
        v_fwd, v_lat = _to_local(o.self_vel[0], o.self_vel[1], c, s)
        prev = self._last_facing.get(o.npc_id)
        ang_vel = 0.0
        if prev is not None and prev[0] == o.tick - 1:
            d = (o.self_facing - prev[1] + math.pi) % (2.0 * math.pi) - math.pi
            ang_vel = d / DT
        self._last_facing[o.npc_id] = (o.tick, o.self_facing)
        speed = math.hypot(o.self_vel[0], o.self_vel[1])
        alert = (int(o.activity.tier) - 1) / 3.0
        if any(p == "elevated_alert" for p in view.lkp_phases.values()):
            alert = max(alert, 1.0 / 3.0)
        if any(p in ("active_search", "tracking") for p in view.lkp_phases.values()):
            alert = max(alert, 2.0 / 3.0)
        busy = o.speaking or o.activity.activity_id in USE_HABITS or (
            o.activity.tier == SalienceTier.PERSONAL_HABIT and o.activity.weight >= 0.8)
        row[i0:i0 + SELF_DIM] = (clamp(v_fwd / SPEED_NORM, -1.0, 1.0), clamp(v_lat / SPEED_NORM, -1.0, 1.0),
                                 clamp(ang_vel / ANG_VEL_NORM, -1.0, 1.0), clamp(speed / SPEED_NORM, 0.0, 1.0),
                                 clamp(alert, 0.0, 1.0), 1.0 if busy else 0.0)
        # --- relative belief vectors -------------------------------------
        b0 = OBS_LAYOUT["beliefs"].start
        threat = self._closest_threat(o)
        self._put_target(row, b0, pos, threat, c, s)
        lkp = None
        best = math.inf
        for eid in sorted(view.lkps):
            lk = view.lkps[eid]
            d = math.hypot(lk.last_known_pos[0] - pos[0], lk.last_known_pos[1] - pos[1])
            if d < best:
                best, lkp = d, lk
        if lkp is not None:
            self._put_target(row, b0 + 4, pos, lkp.last_known_pos, c, s)
            span = max(1, lkp.alert_decay_until_tick - lkp.last_seen_tick)
            row[b0 + 8] = clamp(lkp.confidence, 0.0, 1.0)
            row[b0 + 9] = clamp((o.tick - lkp.last_seen_tick) / span, 0.0, 1.0)
        self._put_target(row, b0 + 10, pos, self._intent_target(o), c, s)
        self._put_target(row, b0 + 14, pos, self._cover_point(o, threat), c, s)
        # --- local social context ----------------------------------------
        s0 = OBS_LAYOUT["social"].start
        neigh: list[tuple[float, str]] = []
        for eid in view.recently_seen(10):
            if eid == o.npc_id:
                continue
            e = view.entities[eid]
            d = math.hypot(e.position[0] - pos[0], e.position[1] - pos[1])
            if d <= SOCIAL_RANGE_M:
                neigh.append((d, eid))
        neigh.sort()
        for k, (_d, eid) in enumerate(neigh[:N_NEIGHBOURS]):
            e = view.entities[eid]
            rx, ry = _to_local(e.position[0] - pos[0], e.position[1] - pos[1], c, s)
            rvx, rvy = _to_local(e.velocity[0] - o.self_vel[0], e.velocity[1] - o.self_vel[1], c, s)
            j = s0 + 4 * k
            row[j] = clamp(rx / SOCIAL_RANGE_M, -1.0, 1.0)
            row[j + 1] = clamp(ry / SOCIAL_RANGE_M, -1.0, 1.0)
            row[j + 2] = clamp(rvx / SPEED_NORM, -2.0, 2.0)
            row[j + 3] = clamp(rvy / SPEED_NORM, -2.0, 2.0)
        # --- conditioning --------------------------------------------------
        self._encode_cond(o, row, c, s, threat)

    def _encode_cond(self, o: System1Observation, row: np.ndarray, c: float, s: float,
                     threat: Optional[Vec2]) -> None:
        base = OBS_LAYOUT["cond"].start
        L = COND_LAYOUT
        row[base + L["traits"].start: base + L["traits"].stop] = o.profile.persona.traits()
        ai = _ARCH_INDEX.get(o.archetype)
        if ai is not None:
            row[base + L["archetype"].start + ai] = 1.0
        mods = self._focal_modifiers(o)
        if mods is not None:
            m0 = base + L["memory"].start
            row[m0] = clamp(mods.trust, -1.0, 1.0)
            row[m0 + 1] = clamp(mods.fear, 0.0, 1.0)
            row[m0 + 2] = clamp(mods.grudge, 0.0, 1.0)
        it = o.intent
        name = "none" if it is None else (it.intent if it.intent in _INTENT_INDEX else "other")
        row[base + L["intent"].start + _INTENT_INDEX[name]] = 1.0
        if it is not None:
            st0 = base + L["stance"].start
            for k, key in enumerate(STANCE_KEYS):
                row[st0 + k] = clamp(float(it.stance.get(key, 0.0)), 0.0, 1.0)
        bc = o.broadcast
        if bc is not None:
            b0 = base + L["broadcast"].start
            rx, ry = _to_local(bc.origin_pos[0] - o.self_pos[0], bc.origin_pos[1] - o.self_pos[1], c, s)
            row[b0] = 1.0
            row[b0 + 1] = clamp(rx / BELIEF_RANGE_M * 0.75, -1.0, 1.0)
            row[b0 + 2] = clamp(ry / BELIEF_RANGE_M * 0.75, -1.0, 1.0)
            row[b0 + 3] = clamp(bc.urgency, 0.0, 1.0)
            row[b0 + 4] = _BCAST_INDEX.get(bc.event_type, 0) / len(BROADCAST_TYPES)
        pe0 = base + L["staleness_pe"].start
        row[pe0: pe0 + STALENESS_PE_DIM] = staleness_pe(o.intent_staleness_ms)
        row[base + L["internal"].start] = clamp(float(o.internal.stress), 0.0, 1.0)
        r0 = base + L["routine"].start
        persona = o.profile.persona
        row[r0] = clamp(float(persona.pace), 0.0, 1.0)
        row[r0 + 1] = clamp(float(persona.linger), 0.0, 1.0)
        row[r0 + 2] = 1.0 if routine_kind(o.activity.activity_id) in ("perform", "shelter") else 0.0

    # ------------------------------------------------------------ helpers
    @staticmethod
    def _put_target(row: np.ndarray, i: int, pos: Vec2, target: Optional[Vec2], c: float, s: float) -> None:
        if target is None:
            return
        dx, dy = target[0] - pos[0], target[1] - pos[1]
        lx, ly = _to_local(dx, dy, c, s)
        row[i] = clamp(lx / BELIEF_RANGE_M, -1.0, 1.0)
        row[i + 1] = clamp(ly / BELIEF_RANGE_M, -1.0, 1.0)
        row[i + 2] = clamp(math.hypot(dx, dy) / BELIEF_RANGE_M, 0.0, 1.0)
        row[i + 3] = 1.0

    @staticmethod
    def _closest_threat(o: System1Observation) -> Optional[Vec2]:
        view = o.beliefs
        pos = o.self_pos
        best: Optional[Vec2] = None
        best_d = math.inf
        att = view.attacked
        if att is not None and o.tick - att.tick <= 45:
            p = view.entity_pos(att.attacker_id) or att.position
            best, best_d = p, math.hypot(p[0] - pos[0], p[1] - pos[1])
        for eid in sorted(view.recently_seen(15)):
            if eid == o.npc_id:
                continue
            e = view.entities[eid]
            if not (is_hostile(e) or view.suspicion.get(eid, 0.0) >= 0.5):
                continue
            d = math.hypot(e.position[0] - pos[0], e.position[1] - pos[1])
            if d < best_d:
                best, best_d = e.position, d
        return best

    @staticmethod
    def _intent_target(o: System1Observation) -> Optional[Vec2]:
        it = o.intent
        if it is None or o.intent_staleness_ms > 8000.0:
            return None
        if it.target_id is not None:
            e = o.beliefs.entities.get(it.target_id)
            if e is not None and o.tick - e.last_seen_tick <= 30:
                return e.position
        if it.target_pos is not None:
            return it.target_pos
        return None

    @staticmethod
    def _cover_point(o: System1Observation, threat: Optional[Vec2]) -> Optional[Vec2]:
        pos = o.self_pos
        best: Optional[Vec2] = None
        best_d = math.inf
        for ov in o.spatial.nearby_obstacles:
            if ov.kind != "cover":
                continue
            if threat is not None:
                cx, cy = (ov.min_x + ov.max_x) * 0.5, (ov.min_y + ov.max_y) * 0.5
                ax, ay = cx - threat[0], cy - threat[1]
                n = math.hypot(ax, ay) or 1.0
                hx, hy = (ov.max_x - ov.min_x) * 0.5, (ov.max_y - ov.min_y) * 0.5
                p = (cx + ax / n * (hx + 0.6), cy + ay / n * (hy + 0.6))
            else:
                p = (clamp(pos[0], ov.min_x, ov.max_x), clamp(pos[1], ov.min_y, ov.max_y))
            d = math.hypot(p[0] - pos[0], p[1] - pos[1])
            if d < best_d:
                best, best_d = p, d
        return best

    @staticmethod
    def _focal_modifiers(o: System1Observation) -> Optional[BehaviorModifiers]:
        """Modifiers toward the focal entity: intent target, else threat, else most-distrusted neighbour."""
        mods = o.modifiers
        if not mods:
            return None
        it = o.intent
        if it is not None and it.target_id in mods:
            return mods[it.target_id]
        att = o.beliefs.attacked
        if att is not None and att.attacker_id in mods:
            return mods[att.attacker_id]
        best_key: Optional[tuple[float, str]] = None
        for eid, m in mods.items():
            key = (max(m.fear, m.grudge, -m.trust, abs(m.trust) * 0.5), eid)
            if best_key is None or key > best_key:
                best_key = key
        return mods[best_key[1]] if best_key is not None else None


def describe_layout() -> dict[str, Any]:
    """Human-readable layout summary (exported alongside datasets)."""
    return {
        "obs_dim": OBS_DIM, "cond_dim": COND_DIM, "action_dim": ACTION_DIM, "base_obs_dim": BASE_OBS_DIM,
        "obs_layout": {k: [v.start, v.stop] for k, v in OBS_LAYOUT.items()},
        "cond_layout": {k: [v.start, v.stop] for k, v in COND_LAYOUT.items()},
        "action_layout": {k: [v.start, v.stop] for k, v in ACTION_LAYOUT.items()},
        "intent_vocab": list(INTENT_VOCAB), "archetypes": [a.value for a in ARCHETYPE_ORDER],
        "broadcast_types": list(BROADCAST_TYPES), "misc_actions": list(MISC_ACTIONS),
    }


__all__ = [
    "ACTION_DIM", "BASE_OBS_DIM", "COND_DIM", "COND_LAYOUT", "ROUTINE_DIM", "EgocentricObsEncoder", "EncodedObs", "INTENT_VOCAB",
    "OBS_DIM", "OBS_LAYOUT", "decode_action", "describe_layout", "encode_action", "raycast_boxes", "staleness_pe",
]

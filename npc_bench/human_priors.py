"""Non-robotic, multi-modal human-like System-1 expert for automated dataset generation.

:class:`HumanPriorSystem1` is a two-layer controller:

1. **Tactical layer** (:class:`TacticalPlanner`) - the WP1 reference behaviour
   repertoire (crisis responses, witness duty, intent goals, personal space)
   re-wired with *multi-modal tactical sampling*: on every new episode/intent
   it samples discrete modes conditioned on ``[bravery, caution, seed]`` -
   flank left vs right, cover A vs B, hug wall vs cut across, push forward vs
   hold a cautious perimeter, open flight vs ducking behind cover - and bends
   paths into smooth curves instead of A* kinks.
2. **Motor layer** - human movement priors applied to the tactical target:

   * biomechanical inertia: finite acceleration, deceleration, centripetal
     (turn-radius) and head-turn limits; no velocity teleports or 180-degree
     snaps (only the dodge reflex gets higher - still finite - limits);
   * startle: an unaware NPC hit by a sudden alarm/threat freezes for an
     archetype-dependent 100-350 ms while its head whips to the stimulus;
   * gaze-before-body: the head settles on a new direction 150-300 ms before
     the velocity vector is allowed to commit to it; distrusted entities get
     shoulder glances, and a nearby distrusted player is never shown one's back;
   * social-force proxemics with anticipatory (time-to-collision) avoidance,
     a fear/grudge-widened personal-space bubble and micro-hesitations or
     sidesteps when passing a suspicious stranger;
   * clean ``interrupt_triggered`` labels (``y_interrupt``) on the very tick a
     close threat, ambush or survival override appears (0 ms < 100 ms).

WP2.5 / WP2.5b additions (numbers only - System 1 never sees lore text):

* **anger vs fear decoupled** from the active intent's stance: high ``aggression`` + low ``fear``
  squares up to the focal entity, closes to a tight confrontational perimeter or plants its feet;
  high ``fear`` + low ``aggression`` widens the buffer and backs away while keeping the threat in
  sight, angling toward cover;
* **transient stress** (``obs.internal.stress``) lowers startle thresholds and raises
  micro-hesitation / alertness when ``stress > 0.5``;
* **named ties**: trusted NPC allies get a smaller social-force bubble and a weak cohesion pull while
  wandering; rivals (grudge) already widen the bubble through ``BehaviorModifiers``.

WP2.6 embodied everyday movement (``pace`` / ``linger`` - seeded from the :class:`CharacterCard` through
the persona when a world canon is bound; 0.5 / 0.5 otherwise, which reproduces WP2.5 bit-for-bit):

* ``pace`` scales the cruising walk speed (0.55x at 0.0, 1.0x at 0.5, 1.25x at 1.0) and the routine
  turn / head-turn cadence; crisis and survival movement keep their own, bounded urgent limits;
* low ``pace`` / high ``linger`` NPCs take brief stop-and-look pauses mid-walk on their errands and do
  slow ambient head sweeps while dwelling at an activity spot; low ``linger`` NPCs walk straight through;
* ``retreat_home`` walks deliberately (faster when stressed) and glances back over the shoulder while
  ``stress > 0.3``.

**Epistemic wall.**  Both layers read only the :class:`System1Observation`
(private beliefs, own percepts, memory modifiers, bus state, affordances and
baked static geometry).  All randomness comes from explicitly seeded
``np.random.Generator`` streams keyed on ``(seed, npc_id)``.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .interfaces import BaseSystem1Policy, System1Observation
from .mind_state import FAMILIAR_ARCHETYPES, BehaviorModifiers, is_hostile, routine_kind
from .reference_agents import HURRY, RUN, ReferenceSystem1, _S1State
from .types import (
    DT,
    MS_PER_TICK,
    Archetype,
    InterruptEvent,
    MotorAction,
    SalienceTier,
    SensoryChannel,
    Vec2,
    angle_diff,
    clamp,
    stable_hash,
    v_dist,
    v_norm,
    v_perp,
    v_sub,
    wrap_angle,
)


# ==========================================================================
# Biomechanical limits
# ==========================================================================
@dataclass(frozen=True)
class MotorLimits:
    """Human locomotion limits (SI units)."""

    accel: float       # m/s^2 speed gain
    decel: float       # m/s^2 speed loss
    lateral: float     # m/s^2 centripetal limit -> turn radius grows with speed
    omega: float       # rad/s cap on velocity-heading rate
    head_rate: float   # rad/s cap on gaze (facing) rotation

    @property
    def max_dv_per_tick(self) -> float:
        """Upper bound on ``|v_t - v_{t-1}|`` produced under these limits."""
        return (max(self.accel, self.decel) + self.lateral) * DT


ROUTINE_LIMITS = MotorLimits(accel=3.0, decel=4.5, lateral=4.0, omega=4.0, head_rate=8.0)
URGENT_LIMITS = MotorLimits(accel=5.5, decel=7.0, lateral=6.5, omega=6.0, head_rate=12.0)
REFLEX_LIMITS = MotorLimits(accel=14.0, decel=14.0, lateral=14.0, omega=20.0, head_rate=16.0)
STARTLE_HEAD_RATE = 15.0
BACKPEDAL_SPEED = 1.3
PIVOT_SPEED = 0.3
# Reflexes use a plain clamp on |dv| (no centripetal term), so the global bound is the larger of the two.
MAX_DV_PER_TICK: float = max(REFLEX_LIMITS.accel * DT, URGENT_LIMITS.max_dv_per_tick, ROUTINE_LIMITS.max_dv_per_tick)
MAX_HEAD_RATE: float = max(REFLEX_LIMITS.head_rate, STARTLE_HEAD_RATE, URGENT_LIMITS.head_rate)

STARTLE_WINDOWS_MS: dict[Archetype, tuple[float, float]] = {
    Archetype.GUARD: (100.0, 200.0),
    Archetype.MERCHANT: (150.0, 300.0),
    Archetype.CIVILIAN: (200.0, 350.0),
}
DEFAULT_STARTLE_MS = (150.0, 350.0)
GAZE_LEAD_MS = (150.0, 300.0)
GAZE_LEAD_URGENT_MS = (150.0, 200.0)
GAZE_TRIGGER_RAD = math.radians(40.0)
GAZE_ALIGNED_RAD = math.radians(30.0)
CLOSE_THREAT_M = 4.0
VOCAL_REFLEXES = frozenset({"report_witness"})
TACTICAL_ACTIVITIES = frozenset({"investigate_lkp", "respond_crisis", "intent:confront", "intent:approach",
                                 "intent:investigate_lkp", "watch_suspect", "defend_self"})


def pace_speed_factor(pace: float) -> float:
    """Cruising-speed multiplier: 0.55x (pace 0) -> 1.0x (pace 0.5, exact) -> 1.25x (pace 1)."""
    if pace == 0.5:
        return 1.0
    if pace < 0.5:
        return 0.55 + 0.9 * clamp(pace, 0.0, 0.5)
    return 1.0 + 0.5 * (clamp(pace, 0.5, 1.0) - 0.5)


def pace_limits(lim: MotorLimits, pace: float) -> MotorLimits:
    """Routine motor limits for a gait: brisk walkers accelerate / turn their heads faster (0.5 = unchanged)."""
    if pace == 0.5:
        return lim
    k = 0.75 + 0.5 * clamp(pace, 0.0, 1.0)
    return MotorLimits(accel=lim.accel * k, decel=lim.decel, lateral=lim.lateral, omega=lim.omega * k,
                       head_rate=lim.head_rate * k)


def limit_velocity(cur: Vec2, target: Vec2, lim: MotorLimits, max_speed: float) -> Vec2:
    """One tick of inertial velocity tracking.

    Speed changes at most ``accel``/``decel``; above walking-pivot speed the
    heading may rotate at most ``min(omega, lateral / speed)``, and a target
    that still needs a large turn is approached by braking first (no snaps).
    """
    tx, ty = target
    ts = math.hypot(tx, ty)
    if ts > max_speed:
        tx, ty, ts = tx * max_speed / ts, ty * max_speed / ts, max_speed
    cx, cy = cur
    cs = math.hypot(cx, cy)
    if cs < PIVOT_SPEED or ts < 0.05:
        if ts < 0.05 and cs >= PIVOT_SPEED:
            ns = max(0.0, cs - lim.decel * DT)
            return (cx * ns / cs, cy * ns / cs)
        dvx, dvy = tx - cx, ty - cy
        dv = math.hypot(dvx, dvy)
        cap = (lim.accel if ts >= cs else lim.decel) * DT
        if dv > cap:
            dvx, dvy = dvx * cap / dv, dvy * cap / dv
        return (cx + dvx, cy + dvy)
    ch = math.atan2(cy, cx)
    th = math.atan2(ty, tx)
    dh = angle_diff(th, ch)
    w = min(lim.omega, lim.lateral / cs) * DT
    step = clamp(dh, -w, w)
    rem = abs(dh) - abs(step)
    s_goal = ts * max(0.0, math.cos(min(rem, math.pi / 2.0)))
    if s_goal >= cs:
        ns = min(s_goal, cs + lim.accel * DT)
    else:
        ns = max(s_goal, cs - lim.decel * DT)
    nh = ch + step
    return (math.cos(nh) * ns, math.sin(nh) * ns)


def turn_head(current: float, target: float, rate: float) -> float:
    """Rotate gaze toward ``target`` by at most ``rate * DT``."""
    return wrap_angle(current + clamp(angle_diff(target, current), -rate * DT, rate * DT))


# ==========================================================================
# Tactical modes (multi-modal sampling)
# ==========================================================================
@dataclass
class TacticalModes:
    key: tuple[object, ...]
    tick: int
    flank_side: int            # +1 = left of the approach line, -1 = right
    route_style: str           # "hug_wall" | "cut_across"
    tactic: str                # "push" | "hold_perimeter"
    cover_rank: int            # 0 = nearest cover (A), 1 = second-nearest (B)
    flee_style: str            # "open" | "duck_cover"
    standoff: float            # perimeter radius around a search point
    confront_standoff: float   # stand-off distance from a confronted entity
    wall_side: Optional[int] = None


def sample_modes(rng: np.random.Generator, traits: tuple[float, float, float, float, float],
                 key: tuple[object, ...], tick: int) -> TacticalModes:
    """Draw one discrete tactical mode set conditioned on ``[bravery, caution]`` (and loyalty).

    Always consumes exactly seven variates so the stream stays aligned.
    """
    bravery, _irritability, _curiosity, caution, loyalty = traits
    u = rng.random(5)
    standoff = float(rng.uniform(2.0, 2.5))
    confront = float(rng.uniform(3.0, 4.0))
    p_hug = clamp(0.25 + 0.6 * caution - 0.25 * bravery, 0.05, 0.95)
    p_push = clamp(0.25 + 0.6 * bravery - 0.45 * caution + 0.2 * loyalty, 0.05, 0.95)
    p_cover_a = clamp(0.35 + 0.5 * caution, 0.05, 0.95)
    p_duck = clamp(0.1 + 0.55 * caution - 0.25 * bravery, 0.02, 0.8)
    return TacticalModes(
        key=key, tick=tick,
        flank_side=1 if u[0] < 0.5 else -1,
        route_style="hug_wall" if u[1] < p_hug else "cut_across",
        tactic="push" if u[2] < p_push else "hold_perimeter",
        cover_rank=0 if u[3] < p_cover_a else 1,
        flee_style="duck_cover" if u[4] < p_duck else "open",
        standoff=standoff, confront_standoff=confront,
    )


class TacticalPlanner(ReferenceSystem1):
    """WP1 behaviour repertoire with multi-modal tactics and curved, smoothed paths.

    Startle and obstacle/agent avoidance are delegated to the motor layer of
    :class:`HumanPriorSystem1`; ``motor_hold`` lists NPCs whose body the motor
    layer is deliberately holding still (so stuck-detection does not fire).
    """

    def __init__(self, seed: int) -> None:
        super().__init__(seed)
        self.motor_hold: set[str] = set()
        self.modes: dict[str, TacticalModes] = {}
        self.mode_log: list[dict[str, object]] = []
        self._mode_rng: dict[str, np.random.Generator] = {}

    # ----------------------------------------------------------- state
    def _state(self, obs: System1Observation) -> _S1State:
        st = super()._state(obs)
        st.startle_ticks = 0  # the motor layer owns the startle response
        return st

    def step(self, obs: System1Observation) -> MotorAction:
        self._update_modes(obs)
        return super().step(obs)

    def _update_modes(self, obs: System1Observation) -> None:
        act = obs.activity
        it = obs.intent
        key = (act.activity_id, act.target_id, act.crisis_kind, it.intent if it is not None else None,
               it.target_id if it is not None else None)
        cur = self.modes.get(obs.npc_id)
        if cur is not None and cur.key == key:
            return
        rng = self._mode_rng.get(obs.npc_id)
        if rng is None:
            rng = np.random.default_rng([self.seed, stable_hash(obs.npc_id), 21])
            self._mode_rng[obs.npc_id] = rng
        m = sample_modes(rng, obs.profile.persona.traits(), key, obs.tick)
        self.modes[obs.npc_id] = m
        st = self._state(obs)
        st.flee_bias = m.flank_side * abs(st.flee_bias)
        self.mode_log.append({"tick": obs.tick, "npc": obs.npc_id, "archetype": obs.archetype.value,
                              "activity": act.activity_id, "tactical": self._is_tactical(obs),
                              "flank_side": m.flank_side, "route_style": m.route_style, "tactic": m.tactic,
                              "cover_rank": m.cover_rank, "flee_style": m.flee_style})

    @staticmethod
    def _is_tactical(obs: System1Observation) -> bool:
        aid = obs.activity.activity_id
        if obs.archetype is Archetype.GUARD:
            return aid in TACTICAL_ACTIVITIES or obs.activity.tier >= SalienceTier.CRISIS_SOCIAL
        return aid in ("intent:confront", "intent:approach")

    # ---------------------------------------------------------- avoidance
    def _avoid(self, obs: System1Observation, v: Vec2) -> Vec2:  # type: ignore[override]
        return v  # social forces are applied by the motor layer

    # ------------------------------------------------------------ paths
    def _goto(self, obs: System1Observation, target: Vec2, speed: float,  # type: ignore[override]
              arrive: float = 0.6) -> Vec2:
        pos = obs.self_pos
        d = v_dist(pos, target)
        if d <= 0.12:
            return (0.0, 0.0)
        nav = obs.spatial.nav
        wp = nav.next_waypoint(pos, target)
        carrot = wp
        m = self.modes.get(obs.npc_id)
        if wp == target:
            if m is not None and d > 2.0:
                carrot = self._curved_carrot(obs, m, target, d)
        elif v_dist(pos, wp) < 1.5:
            # Corner smoothing: blend toward the waypoint after this one.
            wp2 = nav.next_waypoint(wp, target)
            blend = (wp[0] + (wp2[0] - wp[0]) * 0.4, wp[1] + (wp2[1] - wp[1]) * 0.4)
            if nav.point_clear(blend) and nav.segment_clear(pos, blend):
                carrot = blend
        direction = v_norm(v_sub(carrot, pos))
        s = speed if d > arrive else speed * max(0.25, d / arrive)
        return (direction[0] * s, direction[1] * s)

    def _curved_carrot(self, obs: System1Observation, m: TacticalModes, target: Vec2, d: float) -> Vec2:
        pos = obs.self_pos
        nav = obs.spatial.nav
        to = v_norm(v_sub(target, pos))
        perp = v_perp(to)
        if self._is_tactical(obs):
            side, k, cap = m.flank_side, 0.35, 2.0
        elif m.route_style == "hug_wall":
            if m.wall_side is None:
                left = nav.ray_clearance(pos, perp, 4.0)
                right = nav.ray_clearance(pos, (-perp[0], -perp[1]), 4.0)
                if min(left, right) >= 4.0:
                    m.wall_side = m.flank_side
                else:
                    m.wall_side = 1 if left < right else -1
            side, k, cap = m.wall_side, 0.25, 1.5
        else:
            side, k, cap = m.flank_side, 0.08, 0.5
        off = min(cap, k * (d - 2.0))
        for _ in range(3):
            if off < 0.05:
                break
            cand = (target[0] + perp[0] * side * off, target[1] + perp[1] * side * off)
            if nav.point_clear(cand) and nav.segment_clear(pos, cand):
                return cand
            off *= 0.5
        return target

    # ------------------------------------------------------- tactics
    def _converge(self, obs: System1Observation, st: _S1State, target: Vec2,  # type: ignore[override]
                  target_id: Optional[str]) -> tuple[Vec2, float, str]:
        m = self.modes.get(obs.npc_id)
        if m is None or m.tactic != "hold_perimeter":
            return super()._converge(obs, st, target, target_id)
        tp = self._entity_pos(obs, target_id, None) if target_id in obs.beliefs.visible_now else None
        goal = tp if tp is not None else target
        d = v_dist(obs.self_pos, goal)
        if d > m.standoff + 0.3:
            phase = obs.beliefs.lkp_phases.get(target_id or "", "active_search")
            speed = RUN if phase in ("active_search", "tracking") else HURRY
            v = self._goto(obs, goal, speed, arrive=1.0)
            st.scan_start = -1
            return v, self._motion_facing(obs, v), "investigate"
        if st.scan_start < 0:
            st.scan_start = obs.tick
            st.scan_base = self._face_towards(obs, goal)
        phase_t = (obs.tick - st.scan_start) / 30.0
        return (0.0, 0.0), st.scan_base + 0.9 * math.sin(phase_t * 1.4), "investigate"

    def _intent_goal(self, obs: System1Observation, st: _S1State, kind: str) -> tuple[Vec2, float, str]:
        m = self.modes.get(obs.npc_id)
        if kind in ("confront", "approach") and m is not None and m.tactic == "hold_perimeter":
            act = obs.activity
            ent = self._entity_pos(obs, act.target_id, None)
            goal = ent or act.target_pos or obs.self_pos
            v = self._goto(obs, goal, HURRY) if v_dist(obs.self_pos, goal) > m.confront_standoff else (0.0, 0.0)
            tb = obs.beliefs.entities.get(act.target_id) if act.target_id is not None else None
            armed = tb is not None and is_hostile(tb)
            misc = "draw_weapon" if obs.archetype is Archetype.GUARD and armed else "none"
            return v, self._face_towards(obs, goal), misc
        return super()._intent_goal(obs, st, kind)

    def _flee(self, obs: System1Observation, st: _S1State, origin: Vec2, distance: float,
              speed: float) -> tuple[Vec2, float, str]:
        if obs.npc_id in self.motor_hold:
            st.stuck_ticks = 0
        out = super()._flee(obs, st, origin, distance, speed)
        if obs.npc_id in self.motor_hold:
            st.stuck_ticks = 0
        return out

    def _flee_target(self, obs: System1Observation, st: _S1State, origin: Vec2, distance: float) -> Vec2:
        m = self.modes.get(obs.npc_id)
        hazard = any(v_dist(h.position, origin) < 0.2 for h in obs.beliefs.hazards.values())
        if m is not None and m.flee_style == "duck_cover" and not hazard:
            hide = self._cover_hide(obs, origin, m.cover_rank)
            pos = obs.self_pos
            if hide is not None and v_dist(hide, origin) >= v_dist(pos, origin) + 1.0 and \
                    obs.spatial.nav.reachable(pos, hide):
                return hide
        return super()._flee_target(obs, st, origin, distance)

    @staticmethod
    def _cover_hide(obs: System1Observation, origin: Vec2, rank: int) -> Optional[Vec2]:
        pos = obs.self_pos
        covers = sorted((ov for ov in obs.spatial.nearby_obstacles if ov.kind == "cover"),
                        key=lambda ov: (v_dist(pos, ((ov.min_x + ov.max_x) * 0.5, (ov.min_y + ov.max_y) * 0.5)),
                                        ov.obstacle_id))
        if not covers:
            return None
        ov = covers[min(rank, len(covers) - 1)]
        cx, cy = (ov.min_x + ov.max_x) * 0.5, (ov.min_y + ov.max_y) * 0.5
        away = v_norm((cx - origin[0], cy - origin[1]))
        if away == (0.0, 0.0):
            return None
        hx, hy = (ov.max_x - ov.min_x) * 0.5, (ov.max_y - ov.min_y) * 0.5
        hide = (cx + away[0] * (hx + 0.6), cy + away[1] * (hy + 0.6))
        return hide if obs.spatial.nav.point_clear(hide) else None


# ==========================================================================
# Motor layer
# ==========================================================================
@dataclass
class _GazePending:
    heading: float
    start_tick: int
    lead_ticks: int
    ready_tick: Optional[int]


@dataclass
class _MotorState:
    rng: np.random.Generator
    pass_side: int
    last_tier: int = 0
    startle_until: int = -1
    startle_focus: Optional[Vec2] = None
    alert_until: int = -1
    committed: Optional[float] = None
    stopped_ticks: int = 0
    pending: Optional[_GazePending] = None
    hesitate_until: int = -1
    hesitate_kind: str = ""
    hesitate_dir: Vec2 = (0.0, 0.0)
    hesitate_target: Optional[str] = None
    hesitated: dict[str, int] = field(default_factory=dict)
    glance_until: int = -1
    glance_pos: Optional[Vec2] = None
    next_curious_tick: int = 0
    shoulder_next: int = -1
    shoulder_until: int = -1
    close_threats: set[str] = field(default_factory=set)
    flagged: dict[str, int] = field(default_factory=dict)
    # WP2.6 everyday embodiment
    look_until: int = -1
    look_heading: float = 0.0
    next_look_check: int = -1
    back_glance_until: int = -1
    next_back_glance: int = -1


class HumanPriorSystem1(BaseSystem1Policy):
    """Automated human-like System-1 expert (see module docstring)."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.seed = int(seed)
        self.planner = TacticalPlanner(self.seed)
        self._states: dict[str, _MotorState] = {}
        self.startle_log: list[dict[str, object]] = []
        self.gaze_log: list[dict[str, object]] = []
        self.hesitation_log: list[dict[str, object]] = []
        self.glance_log: list[dict[str, object]] = []
        self.interrupt_log: list[dict[str, object]] = []
        self.linger_log: list[dict[str, object]] = []

    @property
    def mode_log(self) -> list[dict[str, object]]:
        return self.planner.mode_log

    def _mstate(self, obs: System1Observation) -> _MotorState:
        st = self._states.get(obs.npc_id)
        if st is None:
            rng = np.random.default_rng([self.seed, stable_hash(obs.npc_id), 31])
            st = _MotorState(rng=rng, pass_side=1 if rng.random() < 0.5 else -1)
            st.last_tier = int(obs.activity.tier)
            self._states[obs.npc_id] = st
        return st

    # ------------------------------------------------------------------ step
    def step(self, obs: System1Observation) -> MotorAction:
        st = self._mstate(obs)
        raw = self.planner.step(obs)
        t = obs.tick
        act = obs.activity
        prev_tier = st.last_tier
        st.last_tier = int(act.tier)
        interrupt = raw.interrupt_triggered
        extra = self._close_threat_interrupt(obs, st)
        if interrupt is None:
            interrupt = extra
        if interrupt is not None:
            self.interrupt_log.append({"tick": t, "npc": obs.npc_id, "event": interrupt.event_type,
                                       "urgency": interrupt.urgency})
        urgent = act.tier >= SalienceTier.CRISIS_SOCIAL

        # --- reflex: dodge within the same frame ------------------------------
        if raw.misc_action == "dodge":
            st.startle_until = -1
            st.pending = None
            st.alert_until = max(st.alert_until, t + 150)
            self.planner.motor_hold.discard(obs.npc_id)
            v = self._reflex_velocity(obs, (raw.vx, raw.vy))
            st.committed = math.atan2(v[1], v[0]) if math.hypot(*v) > 0.2 else st.committed
            face = turn_head(obs.self_facing, raw.facing_rad, REFLEX_LIMITS.head_rate)
            return MotorAction(v[0], v[1], face, "dodge", interrupt)

        # --- startle / assess pause -------------------------------------------
        stim = self._startle_stimulus(obs, st, prev_tier)
        if stim is not None:
            self._begin_startle(obs, st, stim)
        if urgent:
            st.alert_until = max(st.alert_until, t + 90)
        if t < st.startle_until:
            self.planner.motor_hold.add(obs.npc_id)
            focus = st.startle_focus or obs.self_pos
            v = limit_velocity(obs.self_vel, (0.0, 0.0), URGENT_LIMITS, obs.max_speed)
            face_t = math.atan2(focus[1] - obs.self_pos[1], focus[0] - obs.self_pos[0]) \
                if v_dist(focus, obs.self_pos) > 1e-6 else obs.self_facing
            face = turn_head(obs.self_facing, face_t, STARTLE_HEAD_RATE)
            # The body freezes but vocal reflexes (a witness yelling "Thief!") are not suppressed.
            misc = raw.misc_action if raw.misc_action in VOCAL_REFLEXES else "none"
            return MotorAction(v[0], v[1], face, misc, interrupt)

        pace = obs.profile.persona.pace
        lim = URGENT_LIMITS if urgent else pace_limits(ROUTINE_LIMITS, pace)
        v_des: Vec2 = (raw.vx, raw.vy)
        if not urgent:
            k = pace_speed_factor(pace)
            if k != 1.0:
                v_des = (v_des[0] * k, v_des[1] * k)
        face_des = raw.facing_rad
        sp = math.hypot(v_des[0], v_des[1])
        explicit = sp < 0.2 or abs(angle_diff(face_des, math.atan2(v_des[1], v_des[0]))) > 1e-3
        rkind = routine_kind(act.activity_id) if not urgent else ""
        look = self._linger_pause(obs, st, rkind, v_des)
        if look is not None:
            v_des, explicit, face_des = (0.0, 0.0), True, look

        v_des, social_glance = self._proxemics(obs, st, v_des, urgent)
        v_des = self._social_force(obs, st, v_des)
        v_des, affect_face = self._affect_shaping(obs, v_des)
        if self._evasion_needed(obs):
            # Reflexive hazard evasion is never delayed by the gaze lead.
            st.pending = None
            spd = math.hypot(v_des[0], v_des[1])
            st.committed = math.atan2(v_des[1], v_des[0]) if spd > 0.2 else st.committed
            gaze_heading, holding = None, False
        else:
            v_des, gaze_heading, holding = self._gaze_gate(obs, st, v_des, explicit, urgent)
        if holding:
            self.planner.motor_hold.add(obs.npc_id)
        else:
            self.planner.motor_hold.discard(obs.npc_id)
        face_target, backpedal = self._facing_target(obs, st, v_des, face_des, explicit, gaze_heading,
                                                     social_glance, urgent)
        if affect_face is not None:
            face_target, backpedal = affect_face, True
        elif social_glance is None and rkind == "retreat":
            back = self._back_glance(obs, st, v_des)
            if back is not None:
                face_target, backpedal = back, False
        if backpedal:
            spd = math.hypot(v_des[0], v_des[1])
            if spd > BACKPEDAL_SPEED and abs(angle_diff(face_target, math.atan2(v_des[1], v_des[0]))) > \
                    math.radians(100.0):
                v_des = (v_des[0] * BACKPEDAL_SPEED / spd, v_des[1] * BACKPEDAL_SPEED / spd)
        v = limit_velocity(obs.self_vel, v_des, lim, obs.max_speed)
        face = turn_head(obs.self_facing, face_target, lim.head_rate)
        return MotorAction(v[0], v[1], face, raw.misc_action, interrupt)

    # ------------------------------------------------- everyday embodiment
    def _linger_pause(self, obs: System1Observation, st: _MotorState, rkind: str, v_des: Vec2) -> Optional[float]:
        """Brief stop-and-look pauses mid-errand for unhurried, lingering walkers (returns a look heading)."""
        t = obs.tick
        if rkind != "travel":
            st.look_until = -1
            return None
        if t < st.look_until:
            self.planner.motor_hold.add(obs.npc_id)
            return st.look_heading
        p = obs.profile.persona
        chance = clamp((p.linger - 0.45) * 0.6 * (1.25 - p.pace), 0.0, 0.35)
        if chance <= 0.0 or math.hypot(v_des[0], v_des[1]) < 0.3:
            return None
        if st.next_look_check < 0:
            st.next_look_check = t + int(st.rng.integers(20, 45))
        if t < st.next_look_check:
            return None
        st.next_look_check = t + int(st.rng.integers(28, 40))
        if float(st.rng.random()) >= chance:
            return None
        heading = math.atan2(v_des[1], v_des[0])
        side = 1.0 if float(st.rng.random()) < 0.5 else -1.0
        st.look_heading = wrap_angle(heading + side * float(st.rng.uniform(0.9, 1.8)))
        st.look_until = t + int(st.rng.integers(18, 46))
        self.linger_log.append({"tick": t, "npc": obs.npc_id, "kind": "stop_and_look", "ticks": st.look_until - t,
                                "pace": p.pace, "linger": p.linger})
        self.planner.motor_hold.add(obs.npc_id)
        return st.look_heading

    def _back_glance(self, obs: System1Observation, st: _MotorState, v_des: Vec2) -> Optional[float]:
        """While retreating home with ``stress > 0.3``, glance back over the shoulder now and then."""
        t = obs.tick
        if float(obs.internal.stress) <= 0.3 or math.hypot(v_des[0], v_des[1]) < 0.3:
            return None
        heading = math.atan2(v_des[1], v_des[0])
        if t < st.back_glance_until:
            return st.look_heading
        if st.next_back_glance < 0:
            st.next_back_glance = t + int(st.rng.integers(10, 30))
        if t >= st.next_back_glance:
            side = 1.0 if float(st.rng.random()) < 0.5 else -1.0
            st.look_heading = wrap_angle(heading + side * float(st.rng.uniform(2.3, 2.8)))
            st.back_glance_until = t + int(st.rng.integers(8, 13))
            st.next_back_glance = st.back_glance_until + int(st.rng.integers(40, 71))
            self.glance_log.append({"tick": t, "npc": obs.npc_id, "kind": "over_shoulder", "target": None})
            return st.look_heading
        return None

    # ------------------------------------------------------------- reflex
    @staticmethod
    def _reflex_velocity(obs: System1Observation, target: Vec2) -> Vec2:
        tx, ty = target
        ts = math.hypot(tx, ty)
        if ts > obs.max_speed:
            tx, ty = tx * obs.max_speed / ts, ty * obs.max_speed / ts
        dvx, dvy = tx - obs.self_vel[0], ty - obs.self_vel[1]
        dv = math.hypot(dvx, dvy)
        cap = REFLEX_LIMITS.accel * DT
        if dv > cap:
            dvx, dvy = dvx * cap / dv, dvy * cap / dv
        return (obs.self_vel[0] + dvx, obs.self_vel[1] + dvy)

    @staticmethod
    def _evasion_needed(obs: System1Observation) -> bool:
        pos = obs.self_pos
        for hz in obs.beliefs.hazards.values():
            if v_dist(pos, hz.position) - hz.radius < 1.5:
                return True
        return False

    # ---------------------------------------------------------- interrupts
    def _close_threat_interrupt(self, obs: System1Observation, st: _MotorState) -> Optional[InterruptEvent]:
        """Sudden close threat: a hostile first perceived inside 4 m (edge-triggered)."""
        t = obs.tick
        view = obs.beliefs
        now: set[str] = set()
        fired: Optional[InterruptEvent] = None
        for eid in view.visible_now:
            e = view.entities[eid]
            if not is_hostile(e) or v_dist(obs.self_pos, e.position) > CLOSE_THREAT_M:
                continue
            now.add(eid)
            if eid not in st.close_threats and t - st.flagged.get(eid, -10 ** 6) > 90 and fired is None:
                st.flagged[eid] = t
                fired = InterruptEvent("close_threat", eid, t, 0.85)
        st.close_threats = now
        return fired

    # ------------------------------------------------------------- startle
    def _startle_stimulus(self, obs: System1Observation, st: _MotorState, prev_tier: int) -> Optional[Vec2]:
        t = obs.tick
        if t < st.startle_until or t < st.alert_until:
            return None
        view = obs.beliefs
        if view.attacked is not None and view.attacked.tick >= t - 1:
            return None
        act = obs.activity
        stress = float(obs.internal.stress)
        loud_floor = 0.6 - (0.15 if stress > 0.5 else 0.0)
        hostile_radius = 6.0 + (2.0 * stress if stress > 0.5 else 0.0)
        loud: Optional[Vec2] = None
        for p in obs.percepts:
            if p.channel is SensoryChannel.AUDIO_LOUD and p.salience >= loud_floor and p.source_id != obs.npc_id:
                loud = p.position
                break
        if act.tier >= SalienceTier.CRISIS_SOCIAL and prev_tier < SalienceTier.CRISIS_SOCIAL:
            return act.target_pos or loud or obs.self_pos
        if loud is not None:
            return loud
        for eid in view.visible_now:
            e = view.entities[eid]
            if is_hostile(e) and v_dist(obs.self_pos, e.position) <= hostile_radius:
                return e.position
        return None

    def _begin_startle(self, obs: System1Observation, st: _MotorState, stim: Vec2) -> None:
        lo, hi = STARTLE_WINDOWS_MS.get(obs.archetype, DEFAULT_STARTLE_MS)
        bravery = obs.profile.persona.bravery
        frac = clamp(0.4 * (1.0 - bravery) + 0.6 * float(st.rng.random()), 0.0, 1.0)
        ms = lo + (hi - lo) * frac
        t_lo = math.ceil(lo / MS_PER_TICK - 1e-9)
        t_hi = math.floor(hi / MS_PER_TICK + 1e-9)
        ticks = int(clamp(round(ms / MS_PER_TICK), t_lo, t_hi))
        st.startle_until = obs.tick + ticks
        st.startle_focus = stim
        st.alert_until = obs.tick + ticks + 150
        st.pending = None
        self.startle_log.append({"tick": obs.tick, "npc": obs.npc_id, "archetype": obs.archetype.value,
                                 "pause_ms": ticks * MS_PER_TICK, "sampled_ms": ms,
                                 "stimulus": (round(stim[0], 2), round(stim[1], 2))})

    # ------------------------------------------------------- anger vs fear
    AFFECT_INTENTS = frozenset({"turn_to_face", "hold_position", "warn", "confront", "approach", "back_away",
                                "converse", "greet", "stand_down", "observe", "look_around"})

    @staticmethod
    def _affect_focal(obs: System1Observation) -> Optional[Vec2]:
        view = obs.beliefs
        it = obs.intent
        if it is not None and it.target_id is not None:
            e = view.entities.get(it.target_id)
            if e is not None and obs.tick - e.last_seen_tick <= 15:
                return e.position
        best: Optional[tuple[float, Vec2]] = None
        for eid in view.visible_now:
            e = view.entities[eid]
            if is_hostile(e) or view.suspicion.get(eid, 0.0) >= 0.5:
                d = v_dist(obs.self_pos, e.position)
                if best is None or d < best[0]:
                    best = (d, e.position)
        return best[1] if best is not None else None

    def _affect_shaping(self, obs: System1Observation, v_des: Vec2) -> tuple[Vec2, Optional[float]]:
        """Decouple anger from fear using the active stance (no-op unless one clearly dominates)."""
        it = obs.intent
        if it is None or it.intent not in self.AFFECT_INTENTS or obs.activity.tier >= SalienceTier.SURVIVAL:
            return v_des, None
        aggr = float(it.stance.get("aggression", 0.0))
        fear = float(it.stance.get("fear", 0.0))
        if abs(aggr - fear) < 0.4:
            return v_des, None
        focal = self._affect_focal(obs)
        if focal is None:
            return v_des, None
        pos = obs.self_pos
        dx, dy = focal[0] - pos[0], focal[1] - pos[1]
        d = math.hypot(dx, dy)
        if d < 1e-6 or d > 8.0:
            return v_des, None
        ux, uy = dx / d, dy / d
        toward = math.atan2(dy, dx)
        if aggr > fear:
            # squared up; brisk direct approach to a tight perimeter, then planted
            standoff = 1.5 + 1.3 * (1.0 - aggr)
            if d > standoff + 0.25:
                speed = min(obs.max_speed * 0.75, (0.7 + 1.1 * aggr) * min(1.0, (d - standoff) / 1.0))
                lat = -v_des[0] * uy + v_des[1] * ux
                return (ux * speed - uy * lat * 0.2, uy * speed + ux * lat * 0.2), toward
            return (v_des[0] * 0.15, v_des[1] * 0.15), toward
        # fearful: wide buffer, back away keeping the threat in sight, angle toward cover / open space
        buffer = 2.6 + 2.2 * fear
        if d >= buffer:
            return (v_des[0] * 0.5, v_des[1] * 0.5), toward
        ax, ay = -ux, -uy
        cover = next((a.target_pos for a in obs.affordances if a.action_type in ("seek_cover", "flee")
                      and a.target_pos is not None), None)
        if cover is not None:
            cx, cy = cover[0] - pos[0], cover[1] - pos[1]
            cn = math.hypot(cx, cy)
            if cn > 1e-6 and (cx * ux + cy * uy) / cn < 0.2:
                ax, ay = 0.65 * ax + 0.35 * cx / cn, 0.65 * ay + 0.35 * cy / cn
                an = math.hypot(ax, ay) or 1.0
                ax, ay = ax / an, ay / an
        speed = min(obs.max_speed * 0.6, (0.6 + 1.4 * fear) * (buffer - d) / buffer + 0.3)
        return (ax * speed, ay * speed), toward

    # ------------------------------------------------------------ proxemics
    @staticmethod
    def _threat_memory(m: Optional[BehaviorModifiers]) -> float:
        if m is None:
            return 0.0
        return max(m.fear, m.grudge, -m.trust)

    def _is_stranger(self, obs: System1Observation, eid: str) -> bool:
        view = obs.beliefs
        e = view.entities[eid]
        m = obs.modifiers.get(eid)
        if m is not None and m.trust > 0.2:
            return False
        if view.suspicion.get(eid, 0.0) >= 0.25 or self._threat_memory(m) >= 0.15:
            return True
        return e.archetype in ("unknown", "hostile") or (e.archetype == "player" and view.suspicion.get(eid, 0.0)
                                                         >= 0.15)

    def _proxemics(self, obs: System1Observation, st: _MotorState, v_des: Vec2,
                   urgent: bool) -> tuple[Vec2, Optional[Vec2]]:
        """Micro-hesitation or subtle sidestep when passing close to a suspicious stranger."""
        t = obs.tick
        view = obs.beliefs
        pos = obs.self_pos
        sp = math.hypot(v_des[0], v_des[1])
        if not urgent and sp > 0.5 and t >= st.hesitate_until:
            dx, dy = v_des[0] / sp, v_des[1] / sp
            caution = obs.profile.persona.caution
            edgy = 0.5 * max(0.0, float(obs.internal.stress) - 0.5)   # 0 unless stress > 0.5
            for eid in sorted(view.visible_now):
                e = view.entities[eid]
                rx, ry = e.position[0] - pos[0], e.position[1] - pos[1]
                d = math.hypot(rx, ry)
                bubble = 0.9 + 0.8 * self._threat_memory(obs.modifiers.get(eid)) + 0.3 * caution + 2.0 * edgy
                if d < 1e-6 or d > bubble + 1.2 or (rx * dx + ry * dy) / d < 0.3:
                    continue
                if not self._is_stranger(obs, eid) or t - st.hesitated.get(eid, -10 ** 6) < 150:
                    continue
                st.hesitated[eid] = t
                st.hesitate_target = eid
                if float(st.rng.random()) < 0.35 + 0.4 * caution + edgy:
                    st.hesitate_kind = "pause"
                    st.hesitate_until = t + int(st.rng.integers(6, 13))
                else:
                    st.hesitate_kind = "sidestep"
                    side = (-dy, dx) if (-dy * rx + dx * ry) < 0 else (dy, -dx)
                    st.hesitate_dir = side
                    st.hesitate_until = t + int(st.rng.integers(10, 19))
                self.hesitation_log.append({"tick": t, "npc": obs.npc_id, "target": eid, "kind": st.hesitate_kind,
                                            "ticks": st.hesitate_until - t})
                break
        if t < st.hesitate_until and not urgent:
            tgt = view.entities.get(st.hesitate_target or "")
            glance = tgt.position if tgt is not None else None
            if st.hesitate_kind == "pause":
                return (v_des[0] * 0.35, v_des[1] * 0.35), glance
            return (v_des[0] + st.hesitate_dir[0] * 0.55, v_des[1] + st.hesitate_dir[1] * 0.55), glance
        return v_des, None

    def _social_force(self, obs: System1Observation, st: _MotorState, v_des: Vec2) -> Vec2:
        """Helbing-style social forces + anticipatory avoidance + obstacle/hazard repulsion."""
        pos = obs.self_pos
        view = obs.beliefs
        sx, sy = v_des
        sp = math.hypot(sx, sy)
        moving = sp > 0.15
        dxn, dyn = (sx / sp, sy / sp) if moving else (0.0, 0.0)
        caution = obs.profile.persona.caution
        fx = fy = 0.0
        for eid in view.visible_now:
            e = view.entities[eid]
            ox, oy = pos[0] - e.position[0], pos[1] - e.position[1]
            d = math.hypot(ox, oy)
            if d > 3.0 or d < 1e-6:
                continue
            nx, ny = ox / d, oy / d
            mods = obs.modifiers.get(eid)
            ally = max(0.0, mods.trust - 0.2) if (mods is not None and e.archetype in FAMILIAR_ARCHETYPES) else 0.0
            bubble = 0.65 + 0.5 * self._threat_memory(mods) + 0.15 * caution - 0.25 * ally
            if not moving and d > bubble:
                continue
            mag = 1.2 * math.exp((bubble - d) / 0.3)
            if moving:
                cosphi = -(nx * dxn + ny * dyn)
                mag *= 0.3 + 0.35 * (1.0 + cosphi)
                # anticipatory: steer around the predicted closest approach
                rvx, rvy = sx - e.velocity[0], sy - e.velocity[1]
                rv2 = rvx * rvx + rvy * rvy
                if rv2 > 0.01:
                    px, py = -ox, -oy
                    tca = (px * rvx + py * rvy) / rv2
                    if 0.0 < tca < 2.5:
                        cx, cy = px - rvx * tca, py - rvy * tca
                        miss = math.hypot(cx, cy)
                        if miss < bubble + 0.25:
                            if miss > 1e-3:
                                lx, ly = -cx / miss, -cy / miss
                            else:
                                lx, ly = -dyn * st.pass_side, dxn * st.pass_side
                            k = (bubble + 0.25 - miss) * (2.5 - tca) / 2.5 * 1.4
                            fx += lx * k
                            fy += ly * k
            mag = min(mag, 3.0)
            fx += nx * mag
            fy += ny * mag
        if obs.activity.activity_id == "wander" and obs.activity.tier <= SalienceTier.PERSONAL_HABIT:
            # named allies drift together while idling (trust seeded from canon ties; 0 in baseline runs)
            for eid in view.visible_now:
                e = view.entities[eid]
                m = obs.modifiers.get(eid)
                if m is None or m.trust < 0.3 or e.archetype not in FAMILIAR_ARCHETYPES:
                    continue
                ax, ay = e.position[0] - pos[0], e.position[1] - pos[1]
                d = math.hypot(ax, ay)
                if 1.8 < d < 7.0:
                    k = 0.35 * m.trust * min(1.0, (d - 1.8) / 2.0)
                    fx += ax / d * k
                    fy += ay / d * k
        if moving:
            for ov in obs.spatial.nearby_obstacles:
                cx = clamp(pos[0], ov.min_x, ov.max_x)
                cy = clamp(pos[1], ov.min_y, ov.max_y)
                ox, oy = pos[0] - cx, pos[1] - cy
                d = math.hypot(ox, oy)
                if 1e-6 < d < 0.8:
                    nx, ny = ox / d, oy / d
                    into = -(dxn * nx + dyn * ny)
                    k = (0.8 - d) / 0.8 * sp * (0.6 + 0.6 * max(0.0, into))
                    fx += nx * k
                    fy += ny * k
        for hz in view.hazards.values():
            ox, oy = pos[0] - hz.position[0], pos[1] - hz.position[1]
            d = math.hypot(ox, oy)
            gap = d - hz.radius
            if d > 1e-6 and gap < 1.3:
                k = (1.3 - gap) * 4.0
                fx += ox / d * k
                fy += oy / d * k
            elif moving and d > 1e-6:
                # look-ahead: curve around a hazard lying on the path
                ax, ay = hz.position[0] - pos[0], hz.position[1] - pos[1]
                along = ax * dxn + ay * dyn
                if 0.0 < along < 1.8:
                    lat = ax * -dyn + ay * dxn
                    if abs(lat) < hz.radius + 0.6:
                        side = -1.0 if lat > 0 else 1.0
                        fx += -dyn * side * sp
                        fy += dxn * side * sp
        out = (sx + fx, sy + fy)
        osp = math.hypot(out[0], out[1])
        if osp > obs.max_speed:
            out = (out[0] * obs.max_speed / osp, out[1] * obs.max_speed / osp)
        return out

    # ----------------------------------------------------- gaze before body
    def _gaze_gate(self, obs: System1Observation, st: _MotorState, v_des: Vec2, explicit: bool,
                   urgent: bool) -> tuple[Vec2, Optional[float], bool]:
        """Hold the body on its current course until the head has led into the new direction."""
        t = obs.tick
        cur_sp = math.hypot(obs.self_vel[0], obs.self_vel[1])
        st.stopped_ticks = st.stopped_ticks + 1 if cur_sp < 0.2 else 0
        if st.stopped_ticks > 10:
            st.committed = None
        sp = math.hypot(v_des[0], v_des[1])
        if sp < 0.2:
            st.pending = None
            return v_des, None, False
        h = math.atan2(v_des[1], v_des[0])
        if st.committed is not None and abs(angle_diff(h, st.committed)) <= GAZE_TRIGGER_RAD:
            st.committed = h
            st.pending = None
            return v_des, None, False
        p = st.pending
        if p is None or abs(angle_diff(h, p.heading)) > GAZE_TRIGGER_RAD:
            if not explicit and abs(angle_diff(obs.self_facing, h)) <= GAZE_ALIGNED_RAD:
                st.committed = h  # already looking that way: just go
                st.pending = None
                st.stopped_ticks = 0
                return v_des, None, False
            lo, hi = GAZE_LEAD_URGENT_MS if urgent else GAZE_LEAD_MS
            ms = float(st.rng.uniform(lo, hi))
            lead = int(clamp(round(ms / MS_PER_TICK), math.ceil(lo / MS_PER_TICK - 1e-9),
                             math.floor(hi / MS_PER_TICK + 1e-9)))
            p = _GazePending(h, t, lead, t if explicit else None)
            st.pending = p
        p.heading = h
        if p.ready_tick is None and abs(angle_diff(obs.self_facing, h)) <= GAZE_ALIGNED_RAD:
            p.ready_tick = t
        if p.ready_tick is not None and t - p.ready_tick >= p.lead_ticks:
            st.committed = h
            st.pending = None
            st.stopped_ticks = 0
            self.gaze_log.append({"tick": t, "npc": obs.npc_id, "lead_ms": (t - p.ready_tick) * MS_PER_TICK,
                                  "total_ms": (t - p.start_tick) * MS_PER_TICK, "urgent": urgent})
            return v_des, None, False
        if cur_sp > PIVOT_SPEED:
            ch = math.atan2(obs.self_vel[1], obs.self_vel[0])
            keep = min(sp, cur_sp)
            return (math.cos(ch) * keep, math.sin(ch) * keep), h, True
        return (0.0, 0.0), h, True

    # --------------------------------------------------------------- facing
    def _facing_target(self, obs: System1Observation, st: _MotorState, v_des: Vec2, face_des: float,
                       explicit: bool, gaze_heading: Optional[float], social_glance: Optional[Vec2],
                       urgent: bool) -> tuple[float, bool]:
        """Return ``(facing target, backpedal_cap)`` following the human gaze priority stack."""
        t = obs.tick
        pos = obs.self_pos
        view = obs.beliefs
        sp = math.hypot(v_des[0], v_des[1])
        survival = obs.activity.tier >= SalienceTier.SURVIVAL
        # 1) distrusted / threatening entity nearby: never turn the back; shoulder glances when leaving.
        worst: Optional[tuple[float, float, str]] = None
        for eid in view.visible_now:
            e = view.entities[eid]
            d = v_dist(pos, e.position)
            if d > 8.0:
                continue
            m = obs.modifiers.get(eid)
            score = max(m.defensive_facing_bias if m is not None else 0.0, self._threat_memory(m) * 0.8)
            if is_hostile(e):
                score = max(score, 0.6)
            if score >= 0.3 and (worst is None or (score, -d) > (worst[0], -worst[1])):
                worst = (score, d, eid)
        if worst is not None:
            e = view.entities[worst[2]]
            toward = math.atan2(e.position[1] - pos[1], e.position[0] - pos[0])
            if worst[1] <= 3.5 and not survival:
                return toward, True
            leaving = sp > 0.4 and abs(angle_diff(math.atan2(v_des[1], v_des[0]), toward)) > math.radians(100.0)
            if leaving:
                if st.shoulder_next < 0:
                    st.shoulder_next = t + int(st.rng.integers(6, 20))
                if t >= st.shoulder_next and t >= st.shoulder_until:
                    st.shoulder_until = t + int(st.rng.integers(8, 14))
                    fear = obs.modifiers[worst[2]].fear if worst[2] in obs.modifiers else 0.5
                    st.shoulder_next = st.shoulder_until + int(st.rng.integers(24, 49) * (1.3 - 0.5 * fear))
                    self.glance_log.append({"tick": t, "npc": obs.npc_id, "kind": "shoulder", "target": worst[2]})
                if t < st.shoulder_until:
                    return toward, False
        else:
            st.shoulder_next = -1
        # 2) hesitation glance at a stranger
        if social_glance is not None:
            return math.atan2(social_glance[1] - pos[1], social_glance[0] - pos[0]), False
        # 3) curiosity glance toward an anomaly / footstep outside the field of view (routine only)
        if not urgent:
            if t >= st.glance_until and t >= st.next_curious_tick:
                src = self._curious_source(obs)
                if src is not None:
                    st.next_curious_tick = t + 60
                    if float(st.rng.random()) < 0.3 + 0.6 * obs.profile.persona.curiosity:
                        st.glance_until = t + int(st.rng.integers(12, 28))
                        st.glance_pos = src
                        self.glance_log.append({"tick": t, "npc": obs.npc_id, "kind": "curious",
                                                "target": (round(src[0], 2), round(src[1], 2))})
            if t < st.glance_until and st.glance_pos is not None:
                return math.atan2(st.glance_pos[1] - pos[1], st.glance_pos[0] - pos[0]), False
        else:
            st.glance_until = -1
        # 4) explicit look target from the tactical layer
        if explicit:
            return face_des, False
        # 5) gaze leads into the new direction / look where you walk
        if gaze_heading is not None:
            return gaze_heading, False
        if sp > 0.2:
            return math.atan2(v_des[1], v_des[0]), False
        return face_des, False

    @staticmethod
    def _curious_source(obs: System1Observation) -> Optional[Vec2]:
        pos = obs.self_pos
        for p in obs.percepts:
            if p.channel not in (SensoryChannel.AUDIO_SUBTLE, SensoryChannel.ENV_ANOMALY):
                continue
            if p.payload.get("kind") == "hazard" and p.payload.get("contained"):
                continue
            d = v_dist(pos, p.position)
            if d < 0.3 or d > 6.0:
                continue
            ang = math.atan2(p.position[1] - pos[1], p.position[0] - pos[0])
            if abs(angle_diff(ang, obs.self_facing)) > math.radians(60.0):
                return p.position
        return None


# ==========================================================================
# System 1 v3 Teacher (16-way discrete actions + dual gate beta_interrupt/beta_initiate)
# ==========================================================================
@dataclass
class _V3TeacherState:
    pickpocket_phase: str = "idle"      # "idle" | "approach" | "escape"
    pickpocket_cd_until: int = -1
    pickpocket_escape_until: int = -1
    last_initiate_tick: int = -999


class HumanPriorSystem1V3(HumanPriorSystem1):
    """System 1 v3 expert teacher extending :class:`HumanPriorSystem1`.

    Preserves all v2 biomechanical priors (inertia, startle, gaze-before-body,
    social forces, pace/linger separation) while additionally teaching:
    1. Autonomous routine stops (`work`, `patrol`, `tavern`, `sleep`, `shop`) using
       ``activity.target_pos`` with ``sit_or_drink`` / ``interact_prop`` / ``hold_guard``.
    2. Witness-to-guard long-range sprint & ``report_guard`` using the ``guard_post``
       landmark vector (fixing S3 blind-alley) and ``safe_exit`` ``flee_sprint`` (S6).
    3. Silent socializing (``sit_or_drink``, ``emote_social``, ``whisper_icon``,
       ``glance_suspicious``) in calm tavern / market / routine spots.
    4. Stealth opportunistic ``pickpocket`` when ``player_looking_at_me == 0`` in crowds
       or outdoors at night, followed by brisk walk-away toward ``safe_exit``.
    5. Earned ``beta_initiate`` wakeup labels (positive ONLY when proximity + facing +
       active bounty/debt/favor/tavern-invite warrants waking System 2; calm FPR < 1%).
    """

    def __init__(self, seed: int = 0) -> None:
        super().__init__(seed)
        self._v3_state: dict[str, _V3TeacherState] = {}
        self.last_v3_action: dict[str, str] = {}
        self.last_v3_action_idx: dict[str, int] = {}
        self.last_v3_initiate: dict[str, float] = {}
        self.last_v3_ctx: dict[str, Any] = {}

    def _v3st(self, npc_id: str) -> _V3TeacherState:
        st = self._v3_state.get(npc_id)
        if st is None:
            st = _V3TeacherState()
            self._v3_state[npc_id] = st
        return st

    def _compute_pickpocket_override(
        self,
        obs: System1Observation,
        st: _V3TeacherState,
        player_looking: float,
        crowd_density: float,
        is_night: bool,
    ) -> Optional[tuple[MotorAction, str]]:
        """Opportunistic stealth pickpocket trajectory for rogue/low-loyalty NPCs."""
        from .s1_v3_contract import _nearest_safe_exit_v3

        eligible = (obs.archetype is Archetype.HOSTILE) or (
            obs.archetype is Archetype.CIVILIAN
            and obs.profile.persona.loyalty < 0.30
            and obs.profile.persona.caution >= 0.35
        )
        if not eligible or obs.activity.tier >= SalienceTier.CRISIS_SOCIAL:
            st.pickpocket_phase = "idle"
            return None
        t = obs.tick
        pos = obs.self_pos
        # Escape phase: briskly walk away toward safe_exit
        if st.pickpocket_phase == "escape":
            if t >= st.pickpocket_escape_until:
                st.pickpocket_phase = "idle"
                return None
            exit_pt = _nearest_safe_exit_v3(obs, None, None) or (1.5, 1.5)
            dx, dy = exit_pt[0] - pos[0], exit_pt[1] - pos[1]
            d = math.hypot(dx, dy)
            if d > 0.3:
                spd = min(obs.max_speed, 2.6)
                vx, vy = (dx / d) * spd, (dy / d) * spd
                facing = math.atan2(vy, vx)
            else:
                vx, vy, facing = 0.0, 0.0, obs.self_facing
            return MotorAction(vx, vy, facing, "none", None), "none"

        if t < st.pickpocket_cd_until:
            return None
        # Need perceived player within 5.5 m, NOT looking at us, in crowd or at night
        player_e = None
        for eid, e in obs.beliefs.entities.items():
            if e.archetype == "player" and (obs.beliefs.tick - e.last_seen_tick) <= 6:
                player_e = e
                break
        if player_e is None:
            st.pickpocket_phase = "idle"
            return None
        if player_looking > 0.5 or not (crowd_density >= 0.15 or is_night):
            st.pickpocket_phase = "idle"
            return None
        px, py = player_e.position
        dx, dy = px - pos[0], py - pos[1]
        d = math.hypot(dx, dy)
        if d > 6.5:
            st.pickpocket_phase = "idle"
            return None
        toward = math.atan2(dy, dx)
        if d <= 1.85:
            # 6-tick clean pickpocket execution window before escaping toward safe_exit
            if st.pickpocket_phase != "steal":
                st.pickpocket_phase = "steal"
                st.pickpocket_escape_until = t + 6
            if t < st.pickpocket_escape_until:
                return MotorAction(0.0, 0.0, toward, "use_affordance", None), "pickpocket"
            st.pickpocket_phase = "escape"
            st.pickpocket_escape_until = t + 45
            st.pickpocket_cd_until = t + 180
            return MotorAction(0.0, 0.0, toward, "use_affordance", None), "pickpocket"
        # Approach smoothly
        st.pickpocket_phase = "approach"
        spd = min(obs.max_speed, 2.35)
        vx, vy = (dx / d) * spd, (dy / d) * spd
        return MotorAction(vx, vy, toward, "none", None), "none"

    @staticmethod
    def _compute_beta_initiate(
        obs: System1Observation,
        st: _V3TeacherState,
        act_kind: Optional[str],
        player_looking: float,
        base_interrupt: bool,
    ) -> float:
        """Earned proactive S2 wakeup label (pure function of current obs; rising-edge handled by runtime)."""
        if base_interrupt or obs.speaking or obs.activity.tier >= SalienceTier.CRISIS_SOCIAL:
            return 0.0
        player_e = None
        player_id = None
        for eid, e in obs.beliefs.entities.items():
            if e.archetype == "player" and (obs.beliefs.tick - e.last_seen_tick) <= 6:
                player_e = e
                player_id = eid
                break
        if player_e is None or player_id is None:
            return 0.0
        dx = player_e.position[0] - obs.self_pos[0]
        dy = player_e.position[1] - obs.self_pos[1]
        dist = math.hypot(dx, dy)
        if dist > 3.6:
            return 0.0
        toward = math.atan2(dy, dx)
        if abs(angle_diff(toward, obs.self_facing)) > math.radians(45.0):
            return 0.0
        mods = obs.modifiers.get(player_id)
        susp = obs.beliefs.suspicion.get(player_id, 0.0)
        # Trigger 1: Guard facing bounty / grudge / stolen-carrying / high-suspicion player
        if obs.archetype is Archetype.GUARD and (
            susp >= 0.40 or player_e.carrying_stolen or (mods is not None and mods.grudge >= 0.25)
        ):
            return 1.0
        # Trigger 2: Active grudge/debt or strong trust/favor relationship
        if mods is not None and (mods.grudge >= 0.35 or (mods.trust >= 0.35 and dist <= 3.0)):
            return 1.0
        # Trigger 3: Tavern social invite (sociable NPC at tavern when player faces them close-up)
        if (
            act_kind == "tavern"
            and obs.profile.persona.sociability >= 0.55
            and dist <= 3.0
            and player_looking > 0.5
        ):
            return 1.0
        return 0.0

    def step(self, obs: System1Observation) -> MotorAction:
        from .s1_v3_contract import (
            DAY_CYCLE_TICKS,
            S1_V3_ACTION_INDEX,
            SOCIAL_RANGE_M,
            _player_looking_at_me_v3,
            _zone_danger_v3,
            infer_activity_kind,
        )

        st = self._v3st(obs.npc_id)
        ctx = self.last_v3_ctx.get(obs.npc_id)
        act_kind = infer_activity_kind(obs, ctx.activity_kind if ctx is not None else None)
        player_looking = _player_looking_at_me_v3(obs, ctx)
        zone_danger = _zone_danger_v3(obs, ctx)
        tod = ctx.time_of_day if (ctx is not None and ctx.time_of_day is not None) else (
            (obs.tick % DAY_CYCLE_TICKS) / float(DAY_CYCLE_TICKS)
        )
        is_night = (tod >= 0.78) or (tod <= 0.18)
        n_near = sum(
            1
            for eid, e in obs.beliefs.entities.items()
            if eid != obs.npc_id
            and (obs.beliefs.tick - e.last_seen_tick) <= 10
            and v_dist(obs.self_pos, e.position) <= SOCIAL_RANGE_M
        )
        crowd_density = clamp(n_near / 6.0, 0.0, 1.0)

        # Check stealth pickpocket override first
        pk = self._compute_pickpocket_override(obs, st, player_looking, crowd_density, is_night)
        if pk is not None:
            act, v3_name = pk
            self.last_v3_action[obs.npc_id] = v3_name
            self.last_v3_action_idx[obs.npc_id] = S1_V3_ACTION_INDEX[v3_name]
            self.last_v3_initiate[obs.npc_id] = 0.0
            return act

        # Base human-prior step (handles all v2 reflexes, inertia, startle, pace/linger, S3/S5/S6/S8)
        act = super().step(obs)
        spd = math.hypot(act.vx, act.vy)
        v3_name = "none"

        # Map legacy misc + v3 semantic state into crisp 16-way S1_V3_ACTIONS label
        misc = act.misc_action
        intent_name = obs.intent.intent if obs.intent is not None else ""
        stance = obs.intent.stance if obs.intent is not None else {}
        fear = float(stance.get("fear", 0.0))
        aggr = float(stance.get("aggression", 0.0))

        if misc == "dodge":
            v3_name = "dodge"
        elif misc == "report_witness" or (
            obs.archetype is not Archetype.HOSTILE
            and obs.report_count == 0
            and (intent_name == "call_guards" or obs.activity.activity_id in ("report_witness", "call_guards") or bool(obs.beliefs.recent_crimes()))
            and any(
                e.archetype == "guard" and (obs.beliefs.tick - e.last_seen_tick) <= 30 and v_dist(obs.self_pos, e.position) <= 7.5
                for eid, e in obs.beliefs.entities.items()
                if eid != obs.npc_id
            )
        ):
            v3_name = "report_guard"
        elif misc == "lock_stall":
            v3_name = "lock_stall"
        elif misc == "draw_weapon":
            # Differentiate draw_weapon vs aim_warning vs shove_or_brawl by range/aggression
            closest_th_d = math.inf
            for eid in obs.beliefs.visible_now:
                e = obs.beliefs.entities[eid]
                if is_hostile(e) or obs.beliefs.suspicion.get(eid, 0.0) >= 0.5:
                    closest_th_d = min(closest_th_d, v_dist(obs.self_pos, e.position))
            if closest_th_d <= 2.5 and (aggr >= 0.35 or obs.profile.persona.irritability >= 0.55):
                v3_name = "shove_or_brawl"
            elif 2.5 < closest_th_d <= 6.5 and intent_name in ("warn", "confront"):
                v3_name = "aim_warning"
            else:
                v3_name = "draw_weapon"
        elif intent_name == "stand_down" or (
            fear >= 0.55 and zone_danger >= 0.70 and obs.profile.persona.bravery < 0.40 and spd < 0.5
        ):
            v3_name = "surrender"
        elif (
            obs.archetype in (Archetype.GUARD, Archetype.HOSTILE)
            and zone_danger >= 0.65
            and any(
                v_dist(obs.self_pos, obs.beliefs.entities[eid].position) <= 2.2
                and (is_hostile(obs.beliefs.entities[eid]) or obs.beliefs.suspicion.get(eid, 0.0) >= 0.6)
                for eid in obs.beliefs.visible_now
            )
            and (aggr >= 0.45 or obs.profile.persona.irritability >= 0.60)
        ):
            v3_name = "shove_or_brawl"
        elif misc == "seek_cover" or (
            zone_danger >= 0.6
            and spd >= 1.8
            and (
                obs.activity.activity_id in ("flee", "flee_hazard", "seek_cover")
                or intent_name in ("flee", "seek_cover")
            )
        ):
            v3_name = "flee_sprint"
        elif misc == "investigate" or (
            any(obs.beliefs.suspicion.get(eid, 0.0) >= 0.25 for eid in obs.beliefs.visible_now)
            and zone_danger < 0.75
            and obs.tick % 9 == 0
        ):
            v3_name = "glance_suspicious"
        elif misc == "use_affordance":
            v3_name = "sit_or_drink" if act_kind in ("tavern", "sleep") else "interact_prop"
        else:
            # Calm autonomous routine & silent socializing actions
            performing = (
                routine_kind(obs.activity.activity_id) in ("perform", "shelter")
                or (obs.activity.target_pos is not None and v_dist(obs.self_pos, obs.activity.target_pos) <= 1.2)
            )
            if zone_danger < 0.25 and spd < 0.45:
                near_ally = False
                near_peer = False
                for eid, e in obs.beliefs.entities.items():
                    if eid == obs.npc_id or (obs.beliefs.tick - e.last_seen_tick) > 10:
                        continue
                    if e.archetype == "hostile":
                        continue
                    if v_dist(obs.self_pos, e.position) <= 3.2:
                        near_peer = True
                        m = obs.modifiers.get(eid)
                        if m is not None and m.trust >= 0.15:
                            near_ally = True
                if act_kind == "patrol" and obs.archetype is Archetype.GUARD and performing:
                    v3_name = "hold_guard"
                elif act_kind == "tavern" and performing:
                    if near_peer and obs.profile.persona.curiosity >= 0.55 and (obs.tick % 12 < 3):
                        v3_name = "whisper_icon"
                    elif near_ally and (obs.tick % 12 < 5):
                        v3_name = "emote_social"
                    else:
                        v3_name = "sit_or_drink"
                elif act_kind in ("work", "shop") and performing:
                    if near_peer and obs.profile.persona.sociability >= 0.6 and (obs.tick % 15 < 3):
                        v3_name = "emote_social"
                    elif near_peer and obs.profile.persona.curiosity >= 0.65 and (obs.tick % 15 < 5):
                        v3_name = "whisper_icon"
                    else:
                        v3_name = "interact_prop"
                elif act_kind == "sleep" and performing:
                    v3_name = "sit_or_drink"

        beta_init = self._compute_beta_initiate(
            obs, st, act_kind, player_looking, act.interrupt_triggered is not None
        )
        self.last_v3_action[obs.npc_id] = v3_name
        self.last_v3_action_idx[obs.npc_id] = S1_V3_ACTION_INDEX[v3_name]
        self.last_v3_initiate[obs.npc_id] = beta_init
        return act


__all__ = [
    "GAZE_LEAD_MS", "HumanPriorSystem1", "HumanPriorSystem1V3", "MAX_DV_PER_TICK", "MAX_HEAD_RATE", "MotorLimits",
    "ROUTINE_LIMITS", "pace_limits", "pace_speed_factor",
    "STARTLE_WINDOWS_MS", "TacticalModes", "TacticalPlanner", "URGENT_LIMITS", "limit_velocity", "sample_modes",
    "turn_head",
]

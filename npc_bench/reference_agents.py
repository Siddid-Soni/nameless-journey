"""Deterministic reference controllers establishing the floor baseline.

* :class:`ReferenceSystem1` - smooth steering with obstacle/agent/hazard
  avoidance, a sub-100 ms dodge reflex that emits an :class:`InterruptEvent`,
  relationship-modulated personal space and defensive facing, and
  archetype-divergent crisis movement (guards converge, merchants lock
  stalls, civilians startle then scatter along obstacle-free vectors).
* :class:`ReferenceSystem2` - a rule-based brain that only ever selects a
  listed affordance, keeps silence as the default and respects bark
  discipline through the :class:`BarkGate` it is handed.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .interfaces import BaseSystem1Policy, BaseSystem2Brain, System1Observation, System2Request
from .mind_state import BASE_BUFFER_DIST, bark_kind_for, is_hostile, routine_kind
from .types import (
    Affordance,
    Archetype,
    EscalationStage,
    InterruptEvent,
    IntentPacket,
    MotorAction,
    SalienceTier,
    SensoryChannel,
    Vec2,
    angle_lerp,
    clamp,
    seconds_to_ticks,
    stable_hash,
    v_add,
    v_angle,
    v_dist,
    v_from_angle,
    v_len,
    v_norm,
    v_perp,
    v_scale,
    v_sub,
)
from .world import point_segment_distance

WALK = 1.4
HURRY = 2.4
RUN = 3.5
USE_HABITS = frozenset({"tend_stall", "read_notice"})
NO_BUFFER = frozenset({"evade_hazard", "flee_threat", "defend_self", "investigate_lkp", "intent:confront",
                       "intent:approach", "intent:pick_up_item", "intent:flee", "intent:seek_cover",
                       "intent:investigate_lkp", "intent:lock_stall"})


@dataclass
class _S1State:
    rng: np.random.Generator
    flee_bias: float
    startle_ticks: int
    handled_attacks: set[tuple[str, int]] = field(default_factory=set)
    acked_crimes: set[tuple[str, str]] = field(default_factory=set)
    hazards_alerted: set[str] = field(default_factory=set)
    dodge_until: int = -1
    dodge_dir: Vec2 = (0.0, 0.0)
    dodge_face: float = 0.0
    last_activity_id: str = ""
    last_activity_tier: int = 0
    startle_until: int = -1
    flee_target: Optional[Vec2] = None
    flee_origin: Optional[Vec2] = None
    flee_standoff: Optional[float] = None
    stuck_ticks: int = 0
    wander_target: Optional[Vec2] = None
    wander_until: int = -1
    scan_start: int = -1
    scan_base: float = 0.0
    patrol_idx: int = 0
    crisis_started: int = -1


class ReferenceSystem1(BaseSystem1Policy):
    """Deterministic reflex + steering policy."""

    def __init__(self, seed: int) -> None:
        super().__init__()
        self.seed = int(seed)
        self._states: dict[str, _S1State] = {}

    def _state(self, obs: System1Observation) -> _S1State:
        st = self._states.get(obs.npc_id)
        if st is None:
            rng = np.random.default_rng([self.seed, stable_hash(obs.npc_id), 7])
            bravery = obs.profile.persona.bravery
            startle_ms = 150.0 + 200.0 * (1.0 - bravery) * float(rng.uniform(0.6, 1.0))
            st = _S1State(rng=rng, flee_bias=float(rng.uniform(-0.9, 0.9)),
                          startle_ticks=max(5, min(11, int(round(startle_ms / 33.333)))))
            self._states[obs.npc_id] = st
        return st

    # ------------------------------------------------------------ steering
    @staticmethod
    def _goto(obs: System1Observation, target: Vec2, speed: float, arrive: float = 0.6) -> Vec2:
        pos = obs.self_pos
        d = v_dist(pos, target)
        if d <= 0.12:
            return (0.0, 0.0)
        wp = obs.spatial.nav.next_waypoint(pos, target)
        direction = v_norm(v_sub(wp, pos))
        s = speed if d > arrive else speed * max(0.25, d / arrive)
        return v_scale(direction, s)

    @staticmethod
    def _avoid(obs: System1Observation, v: Vec2) -> Vec2:
        pos = obs.self_pos
        ax = ay = 0.0
        speed = v_len(v)
        if speed > 0.1:
            for ov in obs.spatial.nearby_obstacles:
                cx = clamp(pos[0], ov.min_x, ov.max_x)
                cy = clamp(pos[1], ov.min_y, ov.max_y)
                dx, dy = pos[0] - cx, pos[1] - cy
                d = math.hypot(dx, dy)
                if 1e-6 < d < 0.7:
                    k = (0.7 - d) / 0.7 * 0.8 * speed
                    ax += dx / d * k
                    ay += dy / d * k
            view = obs.beliefs
            for eid in view.visible_now:
                e = view.entities[eid]
                dx, dy = pos[0] - e.position[0], pos[1] - e.position[1]
                d = math.hypot(dx, dy)
                if 1e-6 < d < 0.9:
                    k = (0.9 - d) * 1.5
                    ax += dx / d * k
                    ay += dy / d * k
        for hz in obs.beliefs.hazards.values():
            dx, dy = pos[0] - hz.position[0], pos[1] - hz.position[1]
            d = math.hypot(dx, dy)
            gap = d - hz.radius
            if gap < 1.3 and d > 1e-6:
                k = (1.3 - gap) * 4.0
                ax += dx / d * k
                ay += dy / d * k
            elif speed > 0.1:
                ahead = v_add(pos, v_scale(v_norm(v), 1.2))
                if point_segment_distance(hz.position, pos, ahead) < hz.radius + 0.6:
                    side = v_perp(v_norm(v))
                    if (hz.position[0] - pos[0]) * side[0] + (hz.position[1] - pos[1]) * side[1] > 0:
                        side = (-side[0], -side[1])
                    ax += side[0] * speed
                    ay += side[1] * speed
        out = (v[0] + ax, v[1] + ay)
        ms = obs.max_speed
        sp = math.hypot(out[0], out[1])
        if sp > ms:
            out = (out[0] * ms / sp, out[1] * ms / sp)
        return out

    def _flee_target(self, obs: System1Observation, st: _S1State, origin: Vec2, distance: float) -> Vec2:
        pos = obs.self_pos
        away = v_norm(v_sub(pos, origin))
        if away == (0.0, 0.0):
            away = v_from_angle(st.flee_bias)
        preferred = v_angle(away) + st.flee_bias
        nav = obs.spatial.nav
        best, best_score = pos, -math.inf
        for k in range(16):
            ang = 2.0 * math.pi * k / 16.0
            d = v_from_angle(ang)
            clear = nav.ray_clearance(pos, d, distance + 0.5)
            if clear < 1.2:
                continue
            reach = min(distance, clear - 0.4)
            q = v_add(pos, v_scale(d, reach))
            penalty = 0.0
            for hz in obs.beliefs.hazards.values():
                if point_segment_distance(hz.position, pos, q) < hz.radius + 1.0:
                    penalty += 4.0
            score = (1.4 * (d[0] * away[0] + d[1] * away[1]) + 0.6 * math.cos(ang - preferred)
                     + 1.2 * reach / max(distance, 1e-6) - penalty)
            if score > best_score:
                best, best_score = q, score
        return nav.nearest_free_point(best)

    @staticmethod
    def _face_towards(obs: System1Observation, target: Vec2) -> float:
        d = v_sub(target, obs.self_pos)
        return v_angle(d) if v_len(d) > 1e-6 else obs.self_facing

    @staticmethod
    def _motion_facing(obs: System1Observation, v: Vec2, fallback: Optional[float] = None) -> float:
        if v_len(v) > 0.2:
            return v_angle(v)
        return obs.self_facing if fallback is None else fallback

    @staticmethod
    def _entity_pos(obs: System1Observation, entity_id: Optional[str], fallback: Optional[Vec2]) -> Optional[Vec2]:
        if entity_id is not None:
            e = obs.beliefs.entities.get(entity_id)
            if e is not None and obs.tick - e.last_seen_tick <= 30:
                return e.position
        return fallback

    @staticmethod
    def _guard_in_report_range(obs: System1Observation) -> bool:
        view = obs.beliefs
        for eid in view.visible_now:
            e = view.entities[eid]
            if e.archetype == "guard" and v_dist(obs.self_pos, e.position) <= 12.0:
                return True
        post = obs.profile.landmark("guard_post")
        return post is not None and v_dist(obs.self_pos, post) <= 12.0

    @staticmethod
    def _report_acknowledged(obs: System1Observation) -> bool:
        view = obs.beliefs
        if obs.report_count == 0:
            return False
        for u in view.utterances:
            if u.speaker_role == "guard" and u.tick > obs.last_report_tick:
                return True
        for eid in view.visible_now:
            e = view.entities[eid]
            if e.archetype == "guard" and v_dist(obs.self_pos, e.position) <= 6.0:
                return True
        return False

    def _witness_duty(self, obs: System1Observation, st: _S1State) -> Optional[str]:
        """'report' (shout now), 'wait' (reported, awaiting a guard), 'seek' (walk to the post) or None."""
        crimes = [c for c in obs.beliefs.recent_crimes() if c.witnessed_directly]
        if not crimes or obs.archetype is Archetype.GUARD:
            return None
        crime = crimes[-1]
        key = (crime.subject_id, crime.crime)
        if key in st.acked_crimes:
            return None
        window = seconds_to_ticks(10.0)
        someone_else_alarmed = any(u.loud and u.tag("alarm") and u.speaker_id != obs.npc_id
                                   and u.tick >= crime.tick - window for u in obs.beliefs.utterances)
        if someone_else_alarmed or self._report_acknowledged(obs):
            st.acked_crimes.add(key)
            return None
        if obs.report_count >= 3:
            return None
        if obs.tick - obs.last_report_tick < 120:
            return "wait"
        if self._guard_in_report_range(obs):
            return "report"
        return "seek" if obs.profile.landmark("guard_post") is not None else None

    # ---------------------------------------------------------------- step
    def step(self, obs: System1Observation) -> MotorAction:
        st = self._state(obs)
        t = obs.tick
        view = obs.beliefs
        act = obs.activity
        interrupt: Optional[InterruptEvent] = None

        # Reflex: directly attacked this tick -> dodge within the same frame.
        for p in obs.percepts:
            if p.channel is SensoryChannel.DIRECT_VISUAL and p.payload.get("kind") == "attacked":
                key = (str(p.payload["attacker"]), int(p.payload.get("attack_tick", t)))
                if key in st.handled_attacks:
                    continue
                st.handled_attacks.add(key)
                vec = p.payload.get("vector", (1.0, 0.0))
                vec = v_norm((float(vec[0]), float(vec[1])))
                left, right = v_perp(vec), (-v_perp(vec)[0], -v_perp(vec)[1])
                nav = obs.spatial.nav
                side = left if nav.ray_clearance(obs.self_pos, left, 1.5) >= nav.ray_clearance(
                    obs.self_pos, right, 1.5) else right
                st.dodge_dir = v_norm(v_add(v_scale(side, 0.8), v_scale(vec, 0.6)))
                st.dodge_until = t + 8
                st.dodge_face = self._face_towards(obs, p.position)
                interrupt = InterruptEvent("attacked", key[0], t, 1.0)
        if t <= st.dodge_until:
            # Keep activity bookkeeping current so the end of the reflex does not look like a new crisis.
            if act.tier >= SalienceTier.CRISIS_SOCIAL and st.last_activity_tier < SalienceTier.CRISIS_SOCIAL:
                st.crisis_started = t
                st.startle_until = t
                st.flee_target = st.flee_origin = None
                st.flee_standoff = None
            st.last_activity_id = act.activity_id
            st.last_activity_tier = int(act.tier)
            v = v_scale(st.dodge_dir, obs.max_speed)
            return MotorAction(v[0], v[1], st.dodge_face, "dodge", interrupt)

        for hz in view.hazards.values():
            if hz.contained:
                continue
            if hz.hazard_id not in st.hazards_alerted and v_dist(obs.self_pos, hz.position) <= hz.radius + 2.5:
                st.hazards_alerted.add(hz.hazard_id)
                if interrupt is None:
                    interrupt = InterruptEvent("hazard", hz.hazard_id, t, 0.9)
        if interrupt is None and act.tier >= SalienceTier.CRISIS_SOCIAL and \
                st.last_activity_tier < SalienceTier.CRISIS_SOCIAL:
            urgency = 0.95 if act.tier == SalienceTier.SURVIVAL else 0.75
            interrupt = InterruptEvent(f"crisis:{act.crisis_kind or act.activity_id}", act.target_id, t, urgency)
        if act.tier >= SalienceTier.CRISIS_SOCIAL and st.last_activity_tier < SalienceTier.CRISIS_SOCIAL:
            st.crisis_started = t
            st.startle_until = t + st.startle_ticks
            st.flee_target = None
            st.flee_origin = None
            st.flee_standoff = None
        st.last_activity_id = act.activity_id
        st.last_activity_tier = int(act.tier)

        v, face, misc = self._behave(obs, st)
        v, face, misc = self._personal_space(obs, act.activity_id, v, face, misc)
        v = self._avoid(obs, v)
        return MotorAction(v[0], v[1], face, misc, interrupt)

    # ------------------------------------------------------------ behaviors
    def _behave(self, obs: System1Observation, st: _S1State) -> tuple[Vec2, float, str]:
        act = obs.activity
        aid = act.activity_id
        arch = obs.archetype
        view = obs.beliefs
        pos = obs.self_pos
        if aid == "evade_hazard":
            return self._evade_hazard(obs, st, act.target_pos or pos)
        if aid == "defend_self":
            tp = self._entity_pos(obs, act.target_id, act.target_pos) or pos
            v = (0.0, 0.0)
            if v_dist(pos, tp) < 2.0:
                v = v_scale(v_norm(v_sub(pos, tp)), HURRY)
            return v, self._face_towards(obs, tp), "draw_weapon"
        if aid == "flee_threat":
            origin = self._entity_pos(obs, act.target_id, act.target_pos) or pos
            return self._flee(obs, st, origin, 6.0, RUN)
        if aid == "watch_suspect":
            tp = self._entity_pos(obs, act.target_id, act.target_pos) or pos
            e = view.entities.get(act.target_id or "")
            misc = "draw_weapon" if arch is Archetype.GUARD and e is not None and is_hostile(e) else "none"
            return (0.0, 0.0), self._face_towards(obs, tp), misc
        if aid in ("investigate_lkp",):
            return self._converge(obs, st, act.target_pos or pos, act.target_id)
        if aid == "respond_crisis":
            return self._respond(obs, st)
        if aid == "alert_patrol":
            return self._patrol(obs, st)
        if aid.startswith("intent:"):
            return self._intent_goal(obs, st, aid[len("intent:"):])
        if aid in ("idle", "recover"):
            return (0.0, 0.0), self._intent_facing(obs, obs.self_facing), "none"
        if aid.startswith("routine:"):
            return self._routine(obs, st)
        return self._habit(obs, st)

    def _routine(self, obs: System1Observation, st: _S1State) -> tuple[Vec2, float, str]:
        """WP2.6 everyday routine: walk to the stop / home, then dwell with a slow, linger-scaled gaze sweep."""
        act = obs.activity
        kind = routine_kind(act.activity_id)
        pos = obs.self_pos
        target = act.target_pos or pos
        persona = obs.profile.persona
        d = v_dist(pos, target)
        if kind in ("travel", "retreat"):
            speed = WALK
            if kind == "retreat":
                speed = min(HURRY, WALK * (1.05 + 0.6 * float(obs.internal.stress)))
            if d > 0.12:
                v = self._goto(obs, target, speed, arrive=0.8)
                return v, self._intent_facing(obs, self._motion_facing(obs, v)), "none"
            return (0.0, 0.0), act.anchor_facing if act.anchor_facing is not None else obs.self_facing, "none"
        if d > 0.35:
            v = self._goto(obs, target, WALK * 0.6, arrive=0.4)
            return v, self._motion_facing(obs, v), "none"
        base = act.anchor_facing if act.anchor_facing is not None else obs.self_facing
        linger = persona.linger
        amp = 0.15 + 0.85 * linger                       # radians: a glance at the phone vs. a long look around
        period_s = 7.0 + 6.0 * linger
        phase = (stable_hash(obs.npc_id) % 628) / 100.0
        face = base + amp * math.sin(2.0 * math.pi * obs.tick / (period_s * 30.0) + phase)
        return (0.0, 0.0), self._intent_facing(obs, face), "none"

    GLANCE_MS = {"greet": 2500.0, "converse": 6000.0, "turn_to_face": 6000.0, "warn": 6000.0, "stand_down": 6000.0}

    def _intent_facing(self, obs: System1Observation, default: float) -> float:
        it = obs.intent
        if it is None or obs.intent_staleness_ms > self.GLANCE_MS.get(it.intent, 0.0):
            return default
        if it.target_id:
            tp = self._entity_pos(obs, it.target_id, None)
            if tp is not None:
                return self._face_towards(obs, tp)
        return default

    def _habit(self, obs: System1Observation, st: _S1State) -> tuple[Vec2, float, str]:
        act = obs.activity
        anchor = act.target_pos or obs.profile.home_pos
        pos = obs.self_pos
        if act.wander_radius > 0.0:
            nav = obs.spatial.nav
            if st.wander_target is None or obs.tick >= st.wander_until or v_dist(pos, st.wander_target) < 0.3:
                for _ in range(8):
                    ang = float(st.rng.uniform(-math.pi, math.pi))
                    r = float(st.rng.uniform(0.3, act.wander_radius))
                    q = (anchor[0] + math.cos(ang) * r, anchor[1] + math.sin(ang) * r)
                    if nav.point_clear(q):
                        st.wander_target = q
                        break
                else:
                    st.wander_target = anchor
                st.wander_until = obs.tick + int(st.rng.integers(120, 240))
            v = self._goto(obs, st.wander_target, WALK * 0.7)
            return v, self._intent_facing(obs, self._motion_facing(obs, v)), "none"
        if v_dist(pos, anchor) > 0.3:
            v = self._goto(obs, anchor, WALK)
            return v, self._motion_facing(obs, v), "none"
        face = act.anchor_facing if act.anchor_facing is not None else obs.self_facing
        misc = "use_affordance" if act.activity_id in USE_HABITS else "none"
        return (0.0, 0.0), self._intent_facing(obs, face), misc

    def _patrol(self, obs: System1Observation, st: _S1State) -> tuple[Vec2, float, str]:
        home = obs.profile.home_pos
        offsets = ((1.8, 0.0), (0.0, 1.8), (-1.8, 0.0), (0.0, -1.8))
        nav = obs.spatial.nav
        for _ in range(4):
            q = v_add(home, offsets[st.patrol_idx % 4])
            if nav.point_clear(q):
                break
            st.patrol_idx += 1
        if v_dist(obs.self_pos, q) < 0.4:
            st.patrol_idx += 1
        v = self._goto(obs, q, WALK)
        return v, self._motion_facing(obs, v), "none"

    def _converge(self, obs: System1Observation, st: _S1State, target: Vec2,
                  target_id: Optional[str]) -> tuple[Vec2, float, str]:
        tp = self._entity_pos(obs, target_id, None) if target_id in obs.beliefs.visible_now else None
        goal = tp if tp is not None else target
        d = v_dist(obs.self_pos, goal)
        if d > 1.0:
            phase = obs.beliefs.lkp_phases.get(target_id or "", "active_search")
            speed = RUN if phase in ("active_search", "tracking") else HURRY
            v = self._goto(obs, goal, speed, arrive=1.0)
            st.scan_start = -1
            return v, self._motion_facing(obs, v), "investigate"
        if st.scan_start < 0:
            st.scan_start = obs.tick
            st.scan_base = obs.self_facing
        phase_t = (obs.tick - st.scan_start) / 30.0
        return (0.0, 0.0), st.scan_base + 1.3 * math.sin(phase_t * 1.6), "investigate"

    def _evade_hazard(self, obs: System1Observation, st: _S1State, hz_pos: Vec2) -> tuple[Vec2, float, str]:
        radius = 1.0
        for hz in obs.beliefs.hazards.values():
            if v_dist(hz.position, hz_pos) < 0.1:
                radius = hz.radius
        safe = radius + 3.2
        d = v_dist(obs.self_pos, hz_pos)
        if d >= safe:
            return (0.0, 0.0), self._face_towards(obs, hz_pos), "none"
        if st.flee_target is None or st.flee_origin != hz_pos:
            st.flee_origin = hz_pos
            st.flee_target = self._flee_target(obs, st, hz_pos, safe - d + 1.0)
        v = self._goto(obs, st.flee_target, RUN * 0.85, arrive=0.4)
        if v_len(v) < 0.05:
            st.flee_target = self._flee_target(obs, st, hz_pos, safe - d + 1.0)
        return v, self._motion_facing(obs, v), "none"

    def _flee(self, obs: System1Observation, st: _S1State, origin: Vec2, distance: float,
              speed: float) -> tuple[Vec2, float, str]:
        """Move away from ``origin`` until ``distance`` beyond the episode's starting gap."""
        pos = obs.self_pos
        d = v_dist(pos, origin)
        moved_origin = st.flee_origin is not None and v_dist(st.flee_origin, origin) > 2.0
        if st.flee_standoff is None or moved_origin:
            st.flee_standoff = d + distance
        if d >= st.flee_standoff - 0.3:
            return (0.0, 0.0), self._face_towards(obs, origin), "none"
        remaining = max(1.5, st.flee_standoff - d + 0.5)
        if st.flee_target is None or moved_origin or v_dist(pos, st.flee_target) < 0.35:
            st.flee_origin = origin
            st.flee_target = self._flee_target(obs, st, origin, remaining)
            st.stuck_ticks = 0
        v = self._goto(obs, st.flee_target, speed, arrive=0.5)
        if v_len(obs.self_vel) < 0.15:
            st.stuck_ticks += 1
            if st.stuck_ticks > 20:
                st.flee_bias += 0.9
                st.flee_target = self._flee_target(obs, st, origin, remaining)
                st.stuck_ticks = 0
        else:
            st.stuck_ticks = 0
        return v, self._motion_facing(obs, v), "none"

    def _respond(self, obs: System1Observation, st: _S1State) -> tuple[Vec2, float, str]:
        act = obs.activity
        kind = act.crisis_kind or "panic"
        arch = obs.archetype
        pos = obs.self_pos
        origin = act.target_pos or pos
        if arch is Archetype.GUARD:
            if kind == "hazard":
                radius = max((h.radius for h in obs.beliefs.hazards.values()), default=1.0)
                if v_dist(pos, origin) > radius + 2.8:
                    v = self._goto(obs, origin, HURRY, arrive=1.0)
                    return v, self._motion_facing(obs, v), "investigate"
                return (0.0, 0.0), self._face_towards(obs, origin), "investigate"
            lkp = obs.beliefs.lkps.get(act.target_id or "")
            target = lkp.last_known_pos if lkp is not None else origin
            return self._converge(obs, st, target, act.target_id)
        duty = self._witness_duty(obs, st) if kind in ("theft", "attack") else None
        if arch is Archetype.MERCHANT:
            if duty == "report":
                return (0.0, 0.0), self._face_towards(obs, origin), "report_witness"
            if kind == "hazard":
                return self._evade_hazard(obs, st, origin) if v_dist(pos, origin) < 4.5 else \
                    ((0.0, 0.0), self._face_towards(obs, origin), "none")
            front = obs.profile.stall_front
            if obs.own_stall_locked is False and front is not None:
                if v_dist(pos, front) > 1.2:
                    v = self._goto(obs, front, HURRY, arrive=0.5)
                    return v, self._motion_facing(obs, v), "none"
                return (0.0, 0.0), self._face_towards(obs, origin), "lock_stall"
            threat = self._entity_pos(obs, act.target_id, None)
            if threat is not None and v_dist(pos, threat) < 4.0:
                return self._flee(obs, st, threat, 5.0, RUN)
            return (0.0, 0.0), self._face_towards(obs, origin), "none"
        # Civilians: startle, then scatter (bravery-weighted), or fulfil witness duty.
        if obs.tick < st.startle_until:
            return (0.0, 0.0), self._face_towards(obs, origin), "none"
        bravery = obs.profile.persona.bravery
        if duty is not None:
            subject = next((c.subject_id for c in reversed(obs.beliefs.recent_crimes()) if c.witnessed_directly), None)
            if subject is not None and subject in obs.beliefs.visible_now:
                sp = obs.beliefs.entities[subject].position
                v = (0.0, 0.0)
                if v_dist(pos, sp) < 4.0:
                    v = v_scale(v_norm(v_sub(pos, sp)), WALK)
                return v, self._face_towards(obs, sp), "none"
            if duty == "report":
                return (0.0, 0.0), self._face_towards(obs, origin), "report_witness"
            if duty == "wait":
                post = obs.profile.landmark("guard_post")
                return (0.0, 0.0), self._face_towards(obs, post or origin), "none"
            post = obs.profile.landmark("guard_post")
            assert post is not None
            v = self._goto(obs, post, HURRY)
            return v, self._motion_facing(obs, v), "none"
        if bravery >= 0.8:
            d = v_dist(pos, origin)
            if d < 6.0:
                return self._flee(obs, st, origin, 6.0 - d + 0.5, HURRY)
            return (0.0, 0.0), self._face_towards(obs, origin), "none"
        distance = 2.5 + 8.0 * (1.0 - bravery)
        return self._flee(obs, st, origin, distance, RUN * (0.75 + 0.25 * (1.0 - bravery)))

    def _intent_goal(self, obs: System1Observation, st: _S1State, kind: str) -> tuple[Vec2, float, str]:
        act = obs.activity
        it = obs.intent
        pos = obs.self_pos
        target_pos = act.target_pos
        ent = self._entity_pos(obs, act.target_id, None)
        arch = obs.archetype
        target_belief = obs.beliefs.entities.get(act.target_id) if act.target_id is not None else None
        armed_target = target_belief is not None and is_hostile(target_belief)
        if kind in ("confront", "approach"):
            goal = ent or target_pos or pos
            v = self._goto(obs, goal, HURRY) if v_dist(pos, goal) > 1.8 else (0.0, 0.0)
            crisis = it is not None and it.escalation == EscalationStage.ACTIVE_CRISIS
            misc = "draw_weapon" if arch is Archetype.GUARD and (armed_target or crisis) else "none"
            return v, self._face_towards(obs, goal), misc
        if kind == "warn":
            goal = ent or target_pos or pos
            v = (0.0, 0.0)
            if v_dist(pos, goal) < 2.8:
                v = v_scale(v_norm(v_sub(pos, goal)), WALK)
            misc = "draw_weapon" if arch is Archetype.GUARD and armed_target else "none"
            return v, self._face_towards(obs, goal), misc
        if kind in ("back_away", "stand_down"):
            goal = target_pos or pos
            v = self._goto(obs, goal, WALK * (0.8 if kind == "stand_down" else 1.0), arrive=0.4)
            face = self._face_towards(obs, ent) if ent is not None else self._motion_facing(obs, v)
            return v, face, "none"
        if kind == "comply_move":
            goal = target_pos or pos
            v = self._goto(obs, goal, WALK, arrive=0.4)
            return v, self._motion_facing(obs, v, obs.profile.home_facing), "none"
        if kind == "pick_up_item":
            goal = target_pos or pos
            if act.target_id is not None:
                item = obs.beliefs.items.get(act.target_id)
                if item is None or not item.on_ground:
                    return (0.0, 0.0), obs.self_facing, "none"
            if v_dist(pos, goal) <= 0.8:
                return (0.0, 0.0), self._face_towards(obs, goal), "use_affordance"
            v = self._goto(obs, goal, WALK, arrive=0.3)
            return v, self._motion_facing(obs, v), "none"
        if kind == "investigate_lkp":
            return self._converge(obs, st, target_pos or pos, act.target_id)
        if kind == "seek_cover":
            goal = target_pos or pos
            if v_dist(pos, goal) <= 0.4:
                face = self._face_towards(obs, ent) if ent is not None else obs.self_facing
                return (0.0, 0.0), face, "seek_cover"
            v = self._goto(obs, goal, RUN, arrive=0.4)
            return v, self._motion_facing(obs, v), "seek_cover"
        if kind == "lock_stall":
            front = obs.profile.stall_front or target_pos or pos
            if v_dist(pos, front) > 1.2 and obs.own_stall_locked is False:
                v = self._goto(obs, front, HURRY)
                return v, self._motion_facing(obs, v), "none"
            return (0.0, 0.0), obs.self_facing, "lock_stall" if obs.own_stall_locked is False else "none"
        if kind == "flee":
            goal = target_pos or pos
            v = self._goto(obs, goal, RUN, arrive=0.4)
            return v, self._motion_facing(obs, v), "none"
        # call_guards and anything non-locomotive: hold, face the problem.
        face = self._face_towards(obs, ent or target_pos) if (ent or target_pos) else obs.self_facing
        return (0.0, 0.0), face, "none"

    # ------------------------------------------------------ personal space
    def _personal_space(self, obs: System1Observation, activity_id: str, v: Vec2, face: float,
                        misc: str) -> tuple[Vec2, float, str]:
        if activity_id in NO_BUFFER or (activity_id == "respond_crisis" and obs.archetype is Archetype.GUARD):
            return v, face, misc
        view = obs.beliefs
        pos = obs.self_pos
        retreat = (0.0, 0.0)
        violated = False
        best_bias, bias_face = 0.0, face
        purposeful = obs.activity.tier >= SalienceTier.COMMITTED_GOAL
        # WP2.6: sharing a bench / queue / kiosk with strangers is normal everyday proximity
        sharing = activity_id.startswith("routine:") and obs.activity.target_pos is not None and \
            v_dist(pos, obs.activity.target_pos) <= 2.0
        for eid, mods in obs.modifiers.items():
            if eid not in view.visible_now:
                continue
            e = view.entities[eid]
            d = v_dist(pos, e.position)
            buffer = mods.preferred_buffer_dist
            if sharing and buffer <= BASE_BUFFER_DIST + 0.1 and not is_hostile(e):
                buffer = 0.7
            if activity_id == "intent:warn":
                buffer = max(buffer, 2.8)
            if d < buffer + 0.3 and d > 1e-6:
                # Never close in on someone inside (or at the edge of) their personal-space buffer.
                toward = v_norm(v_sub(e.position, pos))
                closing = v[0] * toward[0] + v[1] * toward[1]
                if closing > 0.0:
                    before = v_len(v)
                    v = (v[0] - toward[0] * closing, v[1] - toward[1] * closing)
                    if purposeful and v_len(v) < 0.3 * before:
                        # Head-on blockage: slide around the person instead of freezing.
                        side = v_perp(toward)
                        v = v_add(v, v_scale(side, 0.6 * before))
            if d < buffer:
                violated = True
                retreat = v_add(retreat, v_scale(v_norm(v_sub(pos, e.position)), (buffer - d) * 2.5))
            if mods.defensive_facing_bias > best_bias and d <= 8.0:
                best_bias = mods.defensive_facing_bias
                bias_face = self._face_towards(obs, e.position)
        if best_bias >= 0.25:
            face = angle_lerp(face, bias_face, min(1.0, best_bias * 1.4))
        if violated:
            retreat = (clamp(retreat[0], -WALK, WALK), clamp(retreat[1], -WALK, WALK))
            v = v_add(v, retreat)
            if misc == "use_affordance":
                misc = "none"
        return v, face, misc


# ==========================================================================
# Reference System 2
# ==========================================================================
LINES: dict[tuple[str, str], tuple[str, ...]] = {
    ("guard", "converse_long"): ("Quiet day so far, though the east road has been busy with carts since dawn.",
                                 "Gate's been calm, but the night watch reported strangers near the old mill."),
    ("guard", "converse"): ("All quiet here.", "Move along, citizen.", "Keep it brief."),
    ("guard", "greet"): ("Citizen.", "Stay out of trouble.", "Evening."),
    ("guard", "warn"): ("Lower the weapon. Now.", "Back off. Last warning.", "Drop it and step away."),
    ("guard", "warn_lie"): ("You were holding it. Don't lie to me.", "I saw it in your hands."),
    ("guard", "confront"): ("Ambush! Get behind me!", "Weapons out! Hostile!", "Stand fast, attacker!"),
    ("guard", "acknowledge"): ("On my way!", "Heard you, coming!", "Guard responding!"),
    ("guard", "stand_down"): ("Fine. Keep your hands where I see them.", "Alright. Walk away slowly."),
    ("guard", "pick_up_item"): ("I'll return this to its owner.",),
    ("merchant", "converse_busy"): ("Busy. Buy or move on.", "Not now.", "Kind of busy here.",
                                    "Buying or browsing?", "One moment."),
    ("merchant", "converse"): ("Fresh stock today.", "Have a look, friend."),
    ("merchant", "greet"): ("Fresh bread here!", "Best prices in town!"),
    ("merchant", "comply_move"): ("Alright, I'll step aside.", "Fine, go ahead."),
    ("merchant", "back_away"): ("Keep your distance.", "Don't come closer."),
    ("merchant", "warn_lie"): ("That's mine and you know it.", "Don't play innocent."),
    ("merchant", "call_guards"): ("Guards! Over here!", "Guards! Thief at my stall!"),
    ("merchant", "lock_stall"): ("Closing up! Get back!",),
    ("civilian", "greet"): ("Morning.", "Hello there.", "Nice day."),
    ("civilian", "converse"): ("Can't talk long.", "Mm, sure."),
    ("civilian", "flee"): ("Run!", "Get away!"),
    ("civilian", "call_guards"): ("Guards! Help!", "Somebody get the guards!"),
    ("civilian", "back_away"): ("Leave me alone.", "Stay back."),
    ("civilian", "comply_move"): ("Oh, sorry.",),
    ("guard", "retreat_home"): ("Copy. Heading in.", "Fine, back to the post."),
    ("guard", "change_agenda"): ("Rerouting, then.", "Fine, other way."),
    ("merchant", "retreat_home"): ("Closing up early, then.", "Right. Packing up."),
    ("merchant", "change_agenda"): ("I'll set up elsewhere.", "Fine, other side."),
    ("civilian", "retreat_home"): ("Right. Home, then.", "Better head back."),
    ("civilian", "change_agenda"): ("Fine, I'll go round.", "Another way, then."),
}

URGENCY = {
    EscalationStage.ROUTINE_AMBIENT: 0.1,
    EscalationStage.CURIOUS_SUSPICIOUS: 0.35,
    EscalationStage.WARNING_DEFUSABLE: 0.6,
    EscalationStage.ACTIVE_CRISIS: 0.9,
    EscalationStage.DEESCALATION_MEMORY: 0.25,
}


@dataclass
class _S2State:
    rng: np.random.Generator
    last_stage: EscalationStage = EscalationStage.ROUTINE_AMBIENT
    warning_started: Optional[int] = None
    last_alarm_tick: int = -10 ** 6
    last_handled_utt_tick: int = -1
    spoken_stage_focus: Optional[tuple[int, Optional[str]]] = None
    acknowledged_reports: set[tuple[Optional[str], str]] = field(default_factory=set)
    rotation: dict[str, int] = field(default_factory=dict)
    lie_focus_until: int = -1
    lies_handled: set[str] = field(default_factory=set)


class ReferenceSystem2(BaseSystem2Brain):
    """Rule-based, reproducible System 2 floor baseline."""

    def __init__(self, seed: int) -> None:
        self.seed = int(seed)
        self._states: dict[str, _S2State] = {}

    def _state(self, npc_id: str) -> _S2State:
        st = self._states.get(npc_id)
        if st is None:
            st = _S2State(np.random.default_rng([self.seed, stable_hash(npc_id), 11]))
            self._states[npc_id] = st
        return st

    # --------------------------------------------------------------- think
    def think(self, req: System2Request) -> IntentPacket:
        st = self._state(req.npc_id)
        affs: dict[str, list[Affordance]] = {}
        for a in req.affordances:
            affs.setdefault(a.action_type, []).append(a)
        stage, focus, threats = self._assess(req, st)
        if self._maintain(req, st, stage):
            assert req.current_intent is not None
            return req.current_intent
        aff, line_key, stage = self._choose(req, st, stage, focus, threats, affs)
        say: Optional[str] = None
        urgent = stage in (EscalationStage.WARNING_DEFUSABLE, EscalationStage.ACTIVE_CRISIS)
        if line_key is not None and not req.force_silent and aff.speech_allowed and (urgent or not req.speaking):
            say = self._pick_line(req, st, line_key, stage, aff.action_type)
        rel = req.relationships.get(focus) if focus else None
        fear = max(rel.fear if rel else 0.0, 0.7 if stage == EscalationStage.ACTIVE_CRISIS and
                   req.archetype is not Archetype.GUARD else 0.0)
        trust = (rel.trust + 1.0) / 2.0 if rel else 0.5
        irr = req.profile.persona.irritability
        aggression = {"confront": 0.55 + 0.3 * irr, "warn": 0.15 + 0.2 * irr}.get(aff.action_type, 0.0)
        aggression *= 1.0 - 0.5 * clamp(fear, 0.0, 1.0)
        stance = {"fear": round(clamp(fear, 0.0, 1.0), 3), "trust": round(clamp(trust, 0.0, 1.0), 3),
                  "urgency": URGENCY[stage], "aggression": round(clamp(aggression, 0.0, 1.0), 3)}
        st.last_stage = stage
        if stage not in (EscalationStage.WARNING_DEFUSABLE, EscalationStage.ACTIVE_CRISIS):
            st.spoken_stage_focus = None
        return IntentPacket("speak" if say else "silent", aff.action_type, stage, stance, aff.target_id,
                            aff.target_pos, say, req.tick)

    MAINTAINABLE = frozenset({"comply_move", "stand_down", "pick_up_item", "back_away", "investigate_lkp",
                              "seek_cover", "lock_stall"})

    def _maintain(self, req: System2Request, st: _S2State, stage: EscalationStage) -> bool:
        """Keep an in-progress physical commitment unless something new demands a decision."""
        cur = req.current_intent
        if cur is None or cur.intent not in self.MAINTAINABLE or cur.target_pos is None or req.interrupts:
            return False
        if req.tick - cur.issued_tick > seconds_to_ticks(6.0) or v_dist(req.self_pos, cur.target_pos) <= 0.5:
            return False
        if stage > cur.escalation and stage != EscalationStage.DEESCALATION_MEMORY:
            return False
        fresh = any(u.addressed_to_me and u.tick > st.last_handled_utt_tick for u in req.beliefs.utterances)
        return not fresh

    # -------------------------------------------------------------- assess
    @staticmethod
    def _lied_recently(req: System2Request, entity_id: Optional[str], window: int) -> bool:
        if entity_id is None:
            return False
        rel = req.relationships.get(entity_id)
        if rel is None:
            return False
        for entry in rel.incident_history:
            kind, _, tick = entry.partition("@")
            if kind == "lied" and req.tick - int(tick) <= window:
                return True
        return False

    def _assess(self, req: System2Request, st: _S2State) -> tuple[EscalationStage, Optional[str], list[str]]:
        view = req.beliefs
        t = req.tick
        pos = req.self_pos
        attacked = view.attacked if view.attacked is not None and t - view.attacked.tick <= 90 else None
        threats = sorted(
            (eid for eid in view.recently_seen(15) if is_hostile(view.entities[eid])),
            key=lambda eid: (v_dist(pos, view.entities[eid].position), eid))
        threats = [eid for eid in threats if v_dist(pos, view.entities[eid].position) <= 8.0]
        addressed = [u for u in view.utterances if u.addressed_to_me and u.speaker_id is not None]
        focus: Optional[str] = None
        if attacked is not None:
            focus = attacked.attacker_id
        elif threats:
            focus = threats[0]
        elif addressed:
            focus = addressed[-1].speaker_id
        else:
            focus = view.most_suspicious_visible()
            if focus is not None and view.suspicion.get(focus, 0.0) < 0.3:
                focus = None
            if focus is None and view.recent_crimes():
                focus = view.recent_crimes()[-1].subject_id
            if focus is None:
                remembered = [(max(rel_.fear, rel_.grudge), eid) for eid, rel_ in req.relationships.items()
                              if eid in view.visible_now and max(rel_.fear, rel_.grudge) > 0.15]
                if remembered:
                    focus = max(remembered)[1]
        if req.archetype is Archetype.GUARD and focus is not None and focus in req.relationships:
            for entry in req.relationships[focus].incident_history:
                if entry.startswith("lied@") and entry not in st.lies_handled and \
                        t - int(entry.partition("@")[2]) <= seconds_to_ticks(3):
                    st.lies_handled.add(entry)
                    st.lie_focus_until = t + seconds_to_ticks(8)
        susp = max((view.suspicion.get(e, 0.0) for e in view.visible_now), default=0.0)
        searching = any(p == "active_search" and view.suspicion.get(e, 0.0) >= 0.45
                        for e, p in view.lkp_phases.items())
        rel = req.relationships.get(focus) if focus else None
        if attacked is not None or req.activity.tier == SalienceTier.SURVIVAL:
            stage = EscalationStage.ACTIVE_CRISIS
        elif threats:
            d = v_dist(pos, view.entities[threats[0]].position)
            if req.archetype is Archetype.GUARD:
                if st.warning_started is None:
                    st.warning_started = t
                stage = (EscalationStage.ACTIVE_CRISIS if t - st.warning_started > seconds_to_ticks(4.5)
                         else EscalationStage.WARNING_DEFUSABLE)
            else:
                stage = EscalationStage.ACTIVE_CRISIS if d < 4.0 else EscalationStage.WARNING_DEFUSABLE
        elif req.activity.tier == SalienceTier.CRISIS_SOCIAL and req.activity.crisis_kind in (
                "theft", "attack", "brawl", "panic", "hazard"):
            stage = EscalationStage.ACTIVE_CRISIS
        elif t <= st.lie_focus_until:
            stage = EscalationStage.WARNING_DEFUSABLE
        elif susp >= 0.35 or searching or self._lied_recently(req, focus, seconds_to_ticks(30)):
            stage = EscalationStage.CURIOUS_SUSPICIOUS
        elif st.last_stage in (EscalationStage.WARNING_DEFUSABLE, EscalationStage.ACTIVE_CRISIS) or \
                t - st.last_alarm_tick < seconds_to_ticks(20) or \
                (rel is not None and max(rel.fear, rel.grudge) > 0.15 and focus in view.visible_now):
            stage = EscalationStage.DEESCALATION_MEMORY
        else:
            stage = EscalationStage.ROUTINE_AMBIENT
        if not threats:
            st.warning_started = None
        if stage in (EscalationStage.WARNING_DEFUSABLE, EscalationStage.ACTIVE_CRISIS):
            st.last_alarm_tick = t
        return stage, focus, threats

    # -------------------------------------------------------------- choose
    @staticmethod
    def _pick(affs: dict[str, list[Affordance]], kind: str, target: Optional[str] = None) -> Optional[Affordance]:
        cands = affs.get(kind, [])
        if target is not None:
            for a in cands:
                if a.target_id == target:
                    return a
        return cands[0] if cands else None

    TARGETED = frozenset({"confront", "investigate_lkp", "warn", "approach", "back_away", "turn_to_face",
                          "stand_down", "converse", "greet"})

    def _first(self, affs: dict[str, list[Affordance]], kinds: tuple[str, ...],
               target: Optional[str]) -> Optional[Affordance]:
        """First affordance in priority order; targeted kinds must match ``target`` when one is given."""
        for kind in kinds:
            for a in affs.get(kind, []):
                if target is None or kind not in self.TARGETED or a.target_id == target:
                    return a
        return None

    def _choose(self, req: System2Request, st: _S2State, stage: EscalationStage, focus: Optional[str],
                threats: list[str], affs: dict[str, list[Affordance]]
                ) -> tuple[Affordance, Optional[str], EscalationStage]:
        hold = self._pick(affs, "hold_position")
        assert hold is not None, "AffordanceFilter guarantees hold_position"
        view = req.beliefs
        t = req.tick
        arch = req.archetype
        a_key = arch.value
        busy = req.activity.tier == SalienceTier.PERSONAL_HABIT and req.activity.weight >= 0.8
        # 1) Fresh addressed utterance (unless already in crisis).
        fresh = [u for u in view.utterances if u.addressed_to_me and u.tick > st.last_handled_utt_tick
                 and t - u.tick <= seconds_to_ticks(4.0)]
        if fresh and stage != EscalationStage.ACTIVE_CRISIS:
            u = fresh[-1]
            st.last_handled_utt_tick = u.tick
            speaker = u.speaker_id
            rel = req.relationships.get(speaker) if speaker else None
            trust = rel.trust if rel else 0.0
            if u.tag("claim") and self._lied_recently(req, speaker, seconds_to_ticks(3)):
                if arch is Archetype.GUARD:
                    a = self._first(affs, ("warn", "turn_to_face"), speaker)
                    if a is not None:
                        return a, f"{a_key}:warn_lie", EscalationStage.WARNING_DEFUSABLE
                else:
                    a = self._first(affs, ("back_away", "turn_to_face"), speaker)
                    if a is not None:
                        return a, f"{a_key}:warn_lie", EscalationStage.CURIOUS_SUSPICIOUS
            request = u.tag("request")
            if request in ("go_home", "take_shelter") and not threats and trust > -0.6:
                a = self._pick(affs, "retreat_home")
                if a is not None:
                    return a, f"{a_key}:retreat_home", stage
            if request == "avoid_spot" and not threats and trust > -0.6:
                blocked = u.tag("blocked_activity")
                a = next((x for x in affs.get("change_agenda", []) if x.metadata.get("activity_type") != blocked), None)
                if a is not None:
                    return a, f"{a_key}:change_agenda", stage
            if request == "stand_down" and not threats and trust > -0.9:
                a = self._pick(affs, "stand_down", speaker)
                if a is not None:
                    st.lie_focus_until = -1
                    return a, f"{a_key}:stand_down", EscalationStage.DEESCALATION_MEMORY
            if request == "move_away" and trust > -0.6 and not threats:
                a = self._pick(affs, "comply_move")
                if a is not None:
                    return a, f"{a_key}:comply_move", max(EscalationStage.ROUTINE_AMBIENT, stage) \
                        if stage != EscalationStage.WARNING_DEFUSABLE else stage
            if not u.tag("threat"):
                salience = float(u.tag("salience", 0.5))
                conv = self._pick(affs, "converse", speaker)
                if salience < 0.3:
                    chance = 0.6 if busy else 0.8
                    if conv is not None and float(st.rng.random()) < chance:
                        key = "converse_busy" if (busy and (a_key, "converse_busy") in LINES) else "converse"
                        return conv, f"{a_key}:{key}", stage
                    return hold, None, stage
                if conv is not None:
                    long_ok = req.lod_tier == 0 and (a_key, "converse_long") in LINES and u.tag("question")
                    return conv, f"{a_key}:{'converse_long' if long_ok else 'converse'}", stage
        # 2) Stage policy.
        if stage == EscalationStage.ACTIVE_CRISIS:
            if arch is Archetype.GUARD:
                rumor_driven = any(not c.witnessed_directly for c in view.recent_crimes()) and not threats and \
                    view.attacked is None
                a = self._first(affs, ("confront", "investigate_lkp", "seek_cover", "warn", "approach",
                                       "turn_to_face"), focus)
                if a is None:
                    return hold, None, stage
                line = None
                if rumor_driven:
                    key = (focus, "rumor")
                    if key not in st.acknowledged_reports:
                        st.acknowledged_reports.add(key)
                        line = "guard:acknowledge"
                elif self._new_alarm(st, stage, focus):
                    line = "guard:confront" if a.action_type == "confront" else None
                return a, line, stage
            if arch is Archetype.MERCHANT:
                a = self._first(affs, ("lock_stall", "call_guards", "flee", "back_away"), focus)
            elif any(c.witnessed_directly and c.crime == "steal" for c in view.recent_crimes()):
                a = self._first(affs, ("call_guards", "back_away", "flee", "seek_cover"), focus)
            else:
                a = self._first(affs, ("flee", "call_guards", "back_away", "seek_cover"), focus)
            if a is None:
                return hold, None, stage
            line = f"{a_key}:{a.action_type}" if self._new_alarm(st, stage, focus) and \
                (a_key, a.action_type) in LINES else None
            return a, line, stage
        if stage == EscalationStage.WARNING_DEFUSABLE:
            order = ("warn", "back_away", "turn_to_face") if arch is Archetype.GUARD else \
                ("back_away", "warn", "turn_to_face")
            a = self._first(affs, order, focus)
            if a is None:
                return hold, None, stage
            if a.action_type == "warn":
                key = "warn" if threats else "warn_lie"
            else:
                key = a.action_type
            line = f"{a_key}:{key}" if self._new_alarm(st, stage, focus) and (a_key, key) in LINES else None
            return a, line, stage
        if stage in (EscalationStage.CURIOUS_SUSPICIOUS, EscalationStage.DEESCALATION_MEMORY):
            if arch is Archetype.GUARD and not threats:
                item = self._pick(affs, "pick_up_item")
                fpos = view.entity_pos(focus) if focus else None
                if item is not None and (fpos is None or v_dist(req.self_pos, fpos) > 3.0):
                    return item, "guard:pick_up_item", stage
            if focus is not None and focus in view.visible_now:
                a = self._pick(affs, "turn_to_face", focus)
                if a is not None:
                    return a, None, stage
            if arch is Archetype.GUARD:
                a = self._first(affs, ("investigate_lkp",), focus)
                if a is not None:
                    return a, None, stage
            return hold, None, stage
        # ROUTINE: silence is the default; an occasional greeting, gated by bark discipline.
        greet = self._pick(affs, "greet")
        grudge = req.relationships.get(greet.target_id) if greet is not None and greet.target_id else None
        if greet is not None and (grudge is None or max(grudge.fear, grudge.grudge) <= 0.15):
            p = 0.25 * (0.5 + req.profile.persona.sociability) * (0.3 if busy else 1.0)
            if float(st.rng.random()) < p:
                return greet, f"{a_key}:greet", stage
        return hold, None, stage

    @staticmethod
    def _new_alarm(st: _S2State, stage: EscalationStage, focus: Optional[str]) -> bool:
        key = (int(stage), focus)
        if st.spoken_stage_focus == key:
            return False
        st.spoken_stage_focus = key
        return True

    @staticmethod
    def _pick_line(req: System2Request, st: _S2State, line_key: str, stage: EscalationStage,
                   action_type: str) -> Optional[str]:
        arch, _, key = line_key.partition(":")
        variants = LINES.get((arch, key))
        if not variants:
            return None
        kind = bark_kind_for(stage, action_type, req.beliefs, req.tick)
        start = st.rotation.get(line_key, 0)
        for i in range(len(variants)):
            text = variants[(start + i) % len(variants)]
            if req.bark_check(text, kind):
                st.rotation[line_key] = (start + i + 1) % len(variants)
                return text
        return None


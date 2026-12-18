"""Canonical WP2.7 RPG & System 1 v3 shared contract (Python <-> Rust parity lock).

This module mirrors the Rust source of truth in ``game/engine_rs/src/contract.rs``,
``contracts/s1_v3_rpg_contract.json``, and ``contracts/s1_v3_parity_fixture.json``
(``max_abs_diff < 1e-5``).

Backwards compatibility:
- Legacy System 1 v2 (``OBS_DIM = 111``, ``COND_DIM = 55``, 8 ``MISC_ACTIONS``) in
  ``npc_bench/obs_encoder.py`` and legacy 23 ``GAME_ACTION_CMDS`` in ``npc_bench/types.py``
  remain untouched.
- System 1 v3 uses ``OBS_V3_DIM = 125`` (``obs_v2 [0..111] ++ v3_ext [111..125]``),
  ``COND_V3_DIM = 69`` (``obs_v3[56:125]``), ``ACTION_DIM_V3 = 20`` (4 motor + 16 discrete
  ``S1_V3_ACTIONS`` logits), and dual event gates ``(beta_interrupt, beta_initiate)``.
- System 2 WP2.7 RPG contract defines the canonical 28 ``RPG_GAME_ACTION_CMDS`` verbs and
  4 new ``L3_private_tail`` lines (``player_motion``, ``player_appearance``,
  ``active_context``, ``recent_action_result``).
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, NamedTuple, Optional, Sequence

import numpy as np

from .interfaces import System1Observation
from .mind_state import is_hostile
from .obs_encoder import (
    ARCHETYPE_ORDER,
    BASE_OBS_DIM,
    BELIEF_RANGE_M,
    BROADCAST_TYPES,
    COND_DIM,
    INTENT_VOCAB,
    N_RAYS,
    OBS_DIM,
    RAY_RANGE_M,
    SOCIAL_RANGE_M,
    SPEED_NORM,
    STALENESS_MAX_MS,
    EgocentricObsEncoder,
)
from .types import (
    Archetype,
    MiscAction,
    SensoryChannel,
    Vec2,
    clamp,
    wrap_angle,
)

CONTRACT_VERSION = "s1-v3-rpg-1"

# ==========================================================================
# System 2 WP2.7 RPG Contract: 28 game_action.cmd verbs + 4 new L3 lines
# ==========================================================================
RPG_EXISTING_17_VERBS: tuple[str, ...] = (
    "none",
    "open_trade",
    "refuse_service",
    "close_shop",
    "unlock_door",
    "lock_door",
    "give_reward",
    "offer_favor",
    "lead_player_to",
    "report_crime",
    "call_backup",
    "spread_rumor",
    "hide_item",
    "aim_warning",
    "draw_weapon",
    "shove_or_brawl",
    "attack_lethal",
)

RPG_NEW_11_VERBS: tuple[str, ...] = (
    "arrest_player",
    "issue_fine",
    "confiscate_stolen",
    "deny_town_entry",
    "open_black_market",
    "invite_tavern_game",
    "place_bet",
    "cheat_in_game",
    "pickpocket_player",
    "deny_accusation",
    "return_stolen_item",
)

RPG_GAME_ACTION_CMDS: tuple[str, ...] = RPG_EXISTING_17_VERBS + RPG_NEW_11_VERBS
assert len(RPG_GAME_ACTION_CMDS) == 28

RPG_PLAYER_TARGET_CMDS: frozenset[str] = frozenset({
    "open_trade",
    "refuse_service",
    "give_reward",
    "aim_warning",
    "shove_or_brawl",
    "attack_lethal",
    "arrest_player",
    "issue_fine",
    "confiscate_stolen",
    "deny_town_entry",
    "open_black_market",
    "invite_tavern_game",
    "place_bet",
    "cheat_in_game",
    "pickpocket_player",
    "deny_accusation",
    "return_stolen_item",
})

RPG_NUMERIC_VALUE_CMDS: Mapping[str, tuple[float, float]] = {
    "open_trade": (0.75, 1.50),
    "open_black_market": (0.80, 1.60),
    "issue_fine": (1.0, 200.0),
    "place_bet": (1.0, 100.0),
}

L3_RPG_TAIL_LINES: tuple[str, ...] = (
    "player_motion",
    "player_appearance",
    "active_context",
    "recent_action_result",
)

# ==========================================================================
# System 1 v3 Contract: 125-d obs_v3, 69-d cond_v3 (obs[56:125]), 20-d step
# ==========================================================================
ACTIVITY_KIND_VOCAB: tuple[str, ...] = (
    "work",
    "patrol",
    "tavern",
    "sleep",
    "shop",
)
_ACTIVITY_KIND_INDEX = {name: i for i, name in enumerate(ACTIVITY_KIND_VOCAB)}

S1_V3_ACTIONS: tuple[str, ...] = (
    "none",
    "interact_prop",
    "sit_or_drink",
    "emote_social",
    "whisper_icon",
    "glance_suspicious",
    "pickpocket",
    "report_guard",
    "lock_stall",
    "draw_weapon",
    "aim_warning",
    "shove_or_brawl",
    "dodge",
    "flee_sprint",
    "hold_guard",
    "surrender",
)
assert len(S1_V3_ACTIONS) == 16
S1_V3_ACTION_INDEX: Mapping[str, int] = {name: i for i, name in enumerate(S1_V3_ACTIONS)}

S1_V3_GATES: tuple[str, ...] = ("beta_interrupt", "beta_initiate")

# Exact offsets & normalization constants matching game/engine_rs/src/contract.rs
COND_OFFSET_IN_OBS: int = 56
OFF_TARGET_VEC: int = 32
OFF_ACTIVITY_KIND: int = 111
OFF_GUARD_POST: int = 116
OFF_SAFE_EXIT: int = 118
OFF_PLAYER_LOOKING: int = 120
OFF_CROWD_DENSITY: int = 121
OFF_ZONE_DANGER: int = 122
OFF_TIME_OF_DAY: int = 123

LANDMARK_RANGE_M: float = 12.0
CROWD_RADIUS_M: float = 4.0
CROWD_NORM: float = 6.0
LOOK_RANGE_M: float = 8.0
LOOK_HALF_ANGLE_DEG: float = 25.0
LOOK_HALF_ANGLE_RAD: float = math.radians(LOOK_HALF_ANGLE_DEG)
MINUTES_PER_DAY: float = 1440.0
DAY_CYCLE_TICKS: int = 21600  # 12 real minutes -> 1440 in-game minutes at 30 Hz
ANG_VEL_NORM: float = 10.0

ACTIVITY_KIND_DIM: int = len(ACTIVITY_KIND_VOCAB)  # 5
V3_EXT_DIM: int = ACTIVITY_KIND_DIM + 2 + 2 + 1 + 1 + 1 + 2  # 14

BASE_OBS_V3_DIM: int = BASE_OBS_DIM              # 56
OBS_V3_DIM: int = OBS_DIM + V3_EXT_DIM           # 111 + 14 = 125
COND_V3_DIM: int = COND_DIM + V3_EXT_DIM         # 55 + 14 = 69

MOTOR_DIM_V3: int = 4                            # (v_fwd/4, v_lat/4, cos_rel, sin_rel)
N_ACTIONS_V3: int = len(S1_V3_ACTIONS)           # 16
ACTION_DIM_V3: int = MOTOR_DIM_V3 + N_ACTIONS_V3 # 20
GATE_DIM_V3: int = len(S1_V3_GATES)              # 2 (beta_interrupt, beta_initiate)
CHUNK_LEN_V3: int = 16

ONNX_V2_INITIALIZERS: tuple[str, ...] = (
    "model.obs_mean",
    "model.obs_std",
    "model.cond_mean",
    "model.cond_std",
    "model.inp.0.weight",
    "model.inp.0.bias",
    "model.film_in.proj.weight",
    "model.film_in.proj.bias",
    "model.cell.weight_ih",
    "model.cell.weight_hh",
    "model.cell.bias_ih",
    "model.cell.bias_hh",
    "model.film_out.proj.weight",
    "model.film_out.proj.bias",
    "model.step_head.weight",
    "model.step_head.bias",
    "model.chunk_head.weight",
    "model.chunk_head.bias",
    "model.interrupt.net.0.weight",
    "model.interrupt.net.0.bias",
    "model.interrupt.net.2.weight",
    "model.interrupt.net.2.bias",
)

ONNX_V3_EXTRA_INITIALIZERS: tuple[str, ...] = (
    "model.initiate.net.0.weight",
    "model.initiate.net.0.bias",
    "model.initiate.net.2.weight",
    "model.initiate.net.2.bias",
)


def _slices(blocks: Sequence[tuple[str, int]], start: int = 0) -> dict[str, slice]:
    out: dict[str, slice] = {}
    i = start
    for name, n in blocks:
        out[name] = slice(i, i + n)
        i += n
    return out


OBS_V3_LAYOUT: Mapping[str, slice] = _slices([
    ("geometry", 16),
    ("self", 6),
    ("beliefs", 18),
    ("social", 16),
    ("cond_v2", COND_DIM),
    ("activity_kind", ACTIVITY_KIND_DIM),
    ("guard_post", 2),
    ("safe_exit", 2),
    ("player_looking_at_me", 1),
    ("crowd_density", 1),
    ("zone_danger", 1),
    ("time_of_day", 2),
])

COND_V3_LAYOUT: Mapping[str, slice] = _slices([
    ("traits", 5),
    ("archetype", 5),
    ("memory", 3),
    ("intent", len(INTENT_VOCAB)),
    ("stance", 4),
    ("broadcast", 5),
    ("staleness_pe", 8),
    ("internal", 1),
    ("routine", 3),
    ("activity_kind", ACTIVITY_KIND_DIM),
    ("guard_post", 2),
    ("safe_exit", 2),
    ("player_looking_at_me", 1),
    ("crowd_density", 1),
    ("zone_danger", 1),
    ("time_of_day", 2),
])

assert OBS_V3_LAYOUT["time_of_day"].stop == OBS_V3_DIM
assert COND_V3_LAYOUT["time_of_day"].stop == COND_V3_DIM
assert OBS_V3_DIM - COND_OFFSET_IN_OBS == COND_V3_DIM


def map_v3_action_to_legacy_misc(action_name: str) -> MiscAction:
    """Map a 16-way ``S1_V3_ACTIONS`` label to the nearest Python legacy 8-way ``MiscAction``."""
    mapping: dict[str, MiscAction] = {
        "none": "none",
        "interact_prop": "use_affordance",
        "sit_or_drink": "use_affordance",
        "emote_social": "none",
        "whisper_icon": "none",
        "glance_suspicious": "investigate",
        "pickpocket": "use_affordance",
        "report_guard": "report_witness",
        "lock_stall": "lock_stall",
        "draw_weapon": "draw_weapon",
        "aim_warning": "draw_weapon",
        "shove_or_brawl": "draw_weapon",
        "dodge": "dodge",
        "flee_sprint": "seek_cover",
        "hold_guard": "none",
        "surrender": "none",
    }
    return mapping.get(action_name, "none")


def infer_activity_kind(obs: System1Observation, override: Optional[str] = None) -> str:
    """Deterministically infer one of the 5 ``ACTIVITY_KIND_VOCAB`` labels from private obs."""
    if override is not None and override in _ACTIVITY_KIND_INDEX:
        return override
    aid = (obs.activity.activity_id or "").lower()
    if any(k in aid for k in ("tavern", "drink", "bar", "inn", "bench", "plaza", "social", "people_watch", "rest")):
        return "tavern"
    if any(k in aid for k in ("sleep", "home", "shelter", "porch", "retreat", "bunk", "bed")):
        return "sleep"
    if any(k in aid for k in ("shop", "stall", "kiosk", "market", "merchant", "counter", "buy", "browse", "trade")):
        return "shop"
    if any(k in aid for k in ("patrol", "guard", "watch", "post", "investigate", "confront", "gate")):
        return "patrol"
    if any(k in aid for k in ("work", "tend", "ledger", "haul", "crate", "dock", "sweep", "read", "routine", "errand")):
        return "work"
    if obs.archetype is Archetype.GUARD:
        return "patrol"
    if obs.archetype is Archetype.MERCHANT:
        return "shop"
    return "work"


@dataclass(frozen=True)
class S1V3Context:
    """Optional auxiliary v3 fields from a game engine (all purely egocentric/public)."""

    activity_kind: Optional[str] = None
    minutes_of_day: Optional[float] = None  # [0, 1440); None -> derived from tick % DAY_CYCLE_TICKS
    time_of_day: Optional[float] = None     # legacy alias in [0, 1) -> minutes_of_day = tod * 1440
    guard_post_pos: Optional[Vec2] = None
    safe_exit_pos: Optional[Vec2] = None
    player_looking_at_me: Optional[float] = None
    zone_danger: Optional[float] = None


class EncodedObsV3(NamedTuple):
    obs: np.ndarray   # (OBS_V3_DIM,) or (N, OBS_V3_DIM) float32
    cond: np.ndarray  # (COND_V3_DIM,) or (N, COND_V3_DIM) float32


def _nearest_guard_post_v3(o: System1Observation, ctx: Optional[S1V3Context]) -> Optional[Vec2]:
    if ctx is not None and ctx.guard_post_pos is not None:
        return ctx.guard_post_pos
    px, py = o.self_pos
    view = o.beliefs
    # When witnessing or reporting a crime, prefer the closest recently-seen guard if visible
    recent_crimes = view.recent_crimes()
    if (
        (bool(recent_crimes) and o.archetype is not Archetype.HOSTILE)
        or o.activity.activity_id in ("report_witness", "call_guards", "intent:call_guards")
        or (o.intent is not None and o.intent.intent == "call_guards")
    ):
        best_g: Optional[Vec2] = None
        best_d = math.inf
        for eid, e in view.entities.items():
            if eid == o.npc_id or e.archetype != "guard":
                continue
            if view.tick - e.last_seen_tick <= 30:
                d = math.hypot(e.position[0] - px, e.position[1] - py)
                if d < best_d:
                    best_d = d
                    best_g = e.position
        if best_g is not None:
            return best_g
    return o.profile.landmark("guard_post")


def _nearest_safe_exit_v3(
    o: System1Observation,
    ctx: Optional[S1V3Context],
    threat: Optional[Vec2],
) -> Optional[Vec2]:
    if ctx is not None and ctx.safe_exit_pos is not None:
        return ctx.safe_exit_pos
    lm = o.profile.landmark("safe_exit")
    if lm is not None:
        return lm
    # Synthesize deterministic map-edge safe exit away from threat/broadcast when fleeing/alarmed
    want_exit = (
        threat is not None
        or o.activity.activity_id in ("flee", "flee_hazard", "seek_cover", "routine:shelter", "retreat_home")
        or (o.intent is not None and o.intent.intent in ("flee", "seek_cover", "retreat_home"))
        or (o.broadcast is not None and o.broadcast.event_type in ("panic", "hazard", "attack_shout"))
    )
    if not want_exit:
        return None
    ref = threat or (o.broadcast.origin_pos if o.broadcast is not None else None)
    nav = o.spatial.nav
    corners = (
        (1.5, 1.5),
        (nav.width - 1.5, 1.5),
        (1.5, nav.height - 1.5),
        (nav.width - 1.5, nav.height - 1.5),
    )
    if ref is not None:
        return max(corners, key=lambda pt: math.hypot(pt[0] - ref[0], pt[1] - ref[1]))
    px, py = o.self_pos
    return min(corners, key=lambda pt: math.hypot(pt[0] - px, pt[1] - py))


def _player_looking_at_me_v3(o: System1Observation, ctx: Optional[S1V3Context]) -> float:
    """Return 1.0 iff a visible player within 8.0 m is facing within 25.0 deg of this NPC."""
    if ctx is not None and ctx.player_looking_at_me is not None:
        return float(clamp(ctx.player_looking_at_me, 0.0, 1.0))
    px, py = o.self_pos
    for p in o.percepts:
        if p.channel is SensoryChannel.DIRECT_VISUAL and p.payload.get("archetype") == "player":
            pf = p.payload.get("facing")
            if pf is not None:
                dx = px - p.position[0]
                dy = py - p.position[1]
                dist = math.hypot(dx, dy)
                if 1e-6 < dist <= LOOK_RANGE_M:
                    to_me = math.atan2(dy, dx)
                    return 1.0 if abs(wrap_angle(float(pf) - to_me)) <= LOOK_HALF_ANGLE_RAD else 0.0
    for eid, e in o.beliefs.entities.items():
        if e.archetype == "player" and (o.beliefs.tick - e.last_seen_tick) == 0 and eid in o.beliefs.visible_now:
            dx = px - e.position[0]
            dy = py - e.position[1]
            dist = math.hypot(dx, dy)
            if 1e-6 < dist <= LOOK_RANGE_M:
                spd = math.hypot(e.velocity[0], e.velocity[1])
                if spd > 0.25:
                    vel_ang = math.atan2(e.velocity[1], e.velocity[0])
                    to_me = math.atan2(dy, dx)
                    return 1.0 if abs(wrap_angle(vel_ang - to_me)) <= LOOK_HALF_ANGLE_RAD else 0.0
    return 0.0


def _zone_danger_v3(o: System1Observation, ctx: Optional[S1V3Context]) -> float:
    """Compute purely egocentric ``zone_danger`` in ``[0, 1]``."""
    if ctx is not None and ctx.zone_danger is not None:
        return float(clamp(ctx.zone_danger, 0.0, 1.0))
    view = o.beliefs
    danger = 0.0
    if view.attacked is not None and (o.tick - view.attacked.tick) <= 60:
        danger = 1.0
    if any(not h.contained for h in view.hazards.values()):
        danger = max(danger, 0.95)
    if view.recent_crimes():
        danger = max(danger, 0.85)
    if o.broadcast is not None and o.broadcast.event_type in (
        "attack_shout", "hazard", "panic", "brawl", "threaten_shout", "theft_shout",
    ):
        danger = max(danger, clamp(float(o.broadcast.urgency), 0.0, 1.0))
    for eid, e in view.entities.items():
        if eid == o.npc_id or (view.tick - e.last_seen_tick) > 15:
            continue
        if is_hostile(e):
            danger = max(danger, 0.75)
        sv = view.suspicion.get(eid, 0.0)
        if sv > 0.0:
            danger = max(danger, clamp(sv * 0.65, 0.0, 0.65))
    alert = (int(o.activity.tier) - 1) / 3.0
    danger = max(danger, clamp(alert * 0.5, 0.0, 0.5))
    return float(clamp(danger, 0.0, 1.0))


class EgocentricObsEncoderV3:
    """System 1 v3 encoder (``OBS_V3_DIM = 125``, ``COND_V3_DIM = 69``), strictly belief-only.

    Matches ``game/engine_rs/src/sim/obs_encoder_v3.rs`` layout:
    ``obs_v3 = obs_v2 [0..111] ++ v3_ext [111..125]`` and ``cond_v3 = obs_v3[56:125]``.
    """

    obs_dim: int = OBS_V3_DIM
    cond_dim: int = COND_V3_DIM

    def __init__(self) -> None:
        self._v2 = EgocentricObsEncoder()
        self._out_buf: Optional[np.ndarray] = None

    def reset(self) -> None:
        self._v2.reset()

    def encode(self, obs: System1Observation, ctx: Optional[S1V3Context] = None) -> EncodedObsV3:
        enc = self.encode_batch([obs], [ctx] if ctx is not None else None)
        return EncodedObsV3(enc.obs[0], enc.cond[0])

    def encode_batch(
        self,
        observations: Sequence[System1Observation],
        contexts: Optional[Sequence[Optional[S1V3Context]]] = None,
    ) -> EncodedObsV3:
        n = len(observations)
        if n == 0:
            return EncodedObsV3(
                np.zeros((0, OBS_V3_DIM), dtype=np.float32),
                np.zeros((0, COND_V3_DIM), dtype=np.float32),
            )
        enc_v2 = self._v2.encode_batch(observations)
        if self._out_buf is None or self._out_buf.shape[0] != n:
            self._out_buf = np.zeros((n, OBS_V3_DIM), dtype=np.float32)
        out = self._out_buf
        out[:, :OBS_DIM] = enc_v2.obs
        out[:, OBS_DIM:] = 0.0

        for i, o in enumerate(observations):
            ctx = contexts[i] if (contexts is not None and i < len(contexts)) else None
            px, py = o.self_pos
            sf = o.self_facing
            c = math.cos(sf)
            s = math.sin(sf)
            row = out[i]

            # 1. activity.target_pos fallback in target_vec [32..36] when intent_target absent
            if row[OFF_TARGET_VEC + 3] < 0.5 and o.activity.target_pos is not None:
                tx, ty = o.activity.target_pos
                dx, dy = tx - px, ty - py
                row[OFF_TARGET_VEC] = clamp((dx * c + dy * s) / BELIEF_RANGE_M, -1.0, 1.0)
                row[OFF_TARGET_VEC + 1] = clamp((-dx * s + dy * c) / BELIEF_RANGE_M, -1.0, 1.0)
                row[OFF_TARGET_VEC + 2] = clamp(math.hypot(dx, dy) / BELIEF_RANGE_M, 0.0, 1.0)
                row[OFF_TARGET_VEC + 3] = 1.0

            # Recover threat from v2 threat slot [22..26]
            threat: Optional[Vec2] = None
            if row[25] > 0.5:
                lx = float(row[22]) * BELIEF_RANGE_M
                ly = float(row[23]) * BELIEF_RANGE_M
                threat = (px + lx * c - ly * s, py + lx * s + ly * c)

            # 2. activity_kind_onehot [111..116]
            ak = infer_activity_kind(o, ctx.activity_kind if ctx is not None else None)
            row[OFF_ACTIVITY_KIND + _ACTIVITY_KIND_INDEX[ak]] = 1.0

            # Single fast pass over beliefs for guard_post, crowd_density, zone_danger, player_looking
            view = o.beliefs
            vtick = view.tick
            vis_now = view.visible_now
            nid = o.npc_id
            intent_name = o.intent.intent if o.intent is not None else ""
            aid = o.activity.activity_id
            recent_crimes = view.recent_crimes()
            want_guard = (
                (bool(recent_crimes) and o.archetype is not Archetype.HOSTILE)
                or aid in ("report_witness", "call_guards", "intent:call_guards")
                or intent_name == "call_guards"
            )
            best_g: Optional[Vec2] = None
            best_gd = math.inf
            n_near = 0
            danger = 0.0
            has_ctx_danger = ctx is not None and ctx.zone_danger is not None
            if has_ctx_danger:
                assert ctx is not None and ctx.zone_danger is not None
                danger = clamp(ctx.zone_danger, 0.0, 1.0)
            else:
                if view.attacked is not None and (o.tick - view.attacked.tick) <= 60:
                    danger = 1.0
                if view.hazards and any(not h.contained for h in view.hazards.values()):
                    danger = max(danger, 0.95)
                if recent_crimes:
                    danger = max(danger, 0.85)
                if o.broadcast is not None and o.broadcast.event_type in (
                    "attack_shout", "hazard", "panic", "brawl", "threaten_shout", "theft_shout",
                ):
                    danger = max(danger, clamp(float(o.broadcast.urgency), 0.0, 1.0))

            susp_map = view.suspicion
            for eid, e in view.entities.items():
                if eid == nid:
                    continue
                age = vtick - e.last_seen_tick
                if age > 30:
                    continue
                ex, ey = e.position
                dx_e = ex - px
                dy_e = ey - py
                d2 = dx_e * dx_e + dy_e * dy_e
                if want_guard and e.archetype == "guard" and d2 < best_gd:
                    best_gd = d2
                    best_g = e.position
                if age == 0 and d2 <= 16.0 and eid in vis_now:
                    n_near += 1
                if not has_ctx_danger and age <= 15:
                    if is_hostile(e):
                        danger = max(danger, 0.75)
                    sv = susp_map.get(eid, 0.0)
                    if sv > 0.0:
                        danger = max(danger, clamp(sv * 0.65, 0.0, 0.65))

            if not has_ctx_danger:
                alert = (int(o.activity.tier) - 1) / 3.0
                danger = max(danger, clamp(alert * 0.5, 0.0, 0.5))

            # 3. guard_post_vec [116..118]
            gp = (
                ctx.guard_post_pos
                if (ctx is not None and ctx.guard_post_pos is not None)
                else (best_g if best_g is not None else o.profile.landmark("guard_post"))
            )
            if gp is not None:
                dx, dy = gp[0] - px, gp[1] - py
                row[OFF_GUARD_POST] = clamp((dx * c + dy * s) / LANDMARK_RANGE_M, -1.0, 1.0)
                row[OFF_GUARD_POST + 1] = clamp((-dx * s + dy * c) / LANDMARK_RANGE_M, -1.0, 1.0)

            # 4. safe_exit_vec [118..120]
            se = (
                ctx.safe_exit_pos
                if (ctx is not None and ctx.safe_exit_pos is not None)
                else o.profile.landmark("safe_exit")
            )
            if se is None and (
                threat is not None
                or aid in ("flee", "flee_hazard", "seek_cover", "routine:shelter", "retreat_home")
                or intent_name in ("flee", "seek_cover", "retreat_home")
                or (o.broadcast is not None and o.broadcast.event_type in ("panic", "hazard", "attack_shout"))
            ):
                ref = threat or (o.broadcast.origin_pos if o.broadcast is not None else None)
                nav = o.spatial.nav
                corners = (
                    (1.5, 1.5),
                    (nav.width - 1.5, 1.5),
                    (1.5, nav.height - 1.5),
                    (nav.width - 1.5, nav.height - 1.5),
                )
                if ref is not None:
                    rx, ry = ref
                    se = max(corners, key=lambda pt: (pt[0] - rx) ** 2 + (pt[1] - ry) ** 2)
                else:
                    se = min(corners, key=lambda pt: (pt[0] - px) ** 2 + (pt[1] - py) ** 2)
            if se is not None:
                dx, dy = se[0] - px, se[1] - py
                row[OFF_SAFE_EXIT] = clamp((dx * c + dy * s) / LANDMARK_RANGE_M, -1.0, 1.0)
                row[OFF_SAFE_EXIT + 1] = clamp((-dx * s + dy * c) / LANDMARK_RANGE_M, -1.0, 1.0)

            # 5. player_looking_at_me [120]
            row[OFF_PLAYER_LOOKING] = _player_looking_at_me_v3(o, ctx)

            # 6. crowd_density [121] & 7. zone_danger [122]
            row[OFF_CROWD_DENSITY] = clamp(n_near / CROWD_NORM, 0.0, 1.0)
            row[OFF_ZONE_DANGER] = clamp(danger, 0.0, 1.0)

            # 8. time_of_day sin/cos [123..125]
            if ctx is not None and ctx.minutes_of_day is not None:
                mins = float(ctx.minutes_of_day) % MINUTES_PER_DAY
            elif ctx is not None and ctx.time_of_day is not None:
                mins = (float(ctx.time_of_day) % 1.0) * MINUTES_PER_DAY
            else:
                mins = ((o.tick % DAY_CYCLE_TICKS) / float(DAY_CYCLE_TICKS)) * MINUTES_PER_DAY
            ang = 2.0 * math.pi * mins / MINUTES_PER_DAY
            row[OFF_TIME_OF_DAY] = math.sin(ang)
            row[OFF_TIME_OF_DAY + 1] = math.cos(ang)

        cond = np.ascontiguousarray(out[:, COND_OFFSET_IN_OBS:])
        return EncodedObsV3(out.copy(), cond)


def encode_obs_v3(
    obs: System1Observation,
    *,
    encoder: Optional[EgocentricObsEncoderV3] = None,
    ctx: Optional[S1V3Context] = None,
) -> EncodedObsV3:
    """Stateless convenience wrapper around :class:`EgocentricObsEncoderV3`."""
    enc = encoder if encoder is not None else EgocentricObsEncoderV3()
    return enc.encode(obs, ctx=ctx)


def encode_motor_v3(vx: float, vy: float, facing_rad: float, heading: float = 0.0) -> np.ndarray:
    """Encode 4-dim continuous motor target ``[v_fwd/4, v_lat/4, cos(rel), sin(rel)]``."""
    c, s = math.cos(heading), math.sin(heading)
    v_fwd = (vx * c + vy * s) / SPEED_NORM
    v_lat = (-vx * s + vy * c) / SPEED_NORM
    rel = facing_rad - heading
    return np.array([v_fwd, v_lat, math.cos(rel), math.sin(rel)], dtype=np.float32)


# ==========================================================================
# Pure snapshot encoder mirroring game/engine_rs/src/sim/obs_encoder_v3.rs
# ==========================================================================
def _put_target(row: np.ndarray, idx: int, pos: Sequence[float], target: Sequence[float], c: float, s: float) -> None:
    dx = float(target[0]) - float(pos[0])
    dy = float(target[1]) - float(pos[1])
    lx = dx * c + dy * s
    ly = -dx * s + dy * c
    row[idx] = np.float32(clamp(lx / BELIEF_RANGE_M, -1.0, 1.0))
    row[idx + 1] = np.float32(clamp(ly / BELIEF_RANGE_M, -1.0, 1.0))
    row[idx + 2] = np.float32(clamp(math.hypot(dx, dy) / BELIEF_RANGE_M, 0.0, 1.0))
    row[idx + 3] = np.float32(1.0)


def _put_ego2(row: np.ndarray, idx: int, pos: Sequence[float], target: Sequence[float], c: float, s: float) -> None:
    dx = float(target[0]) - float(pos[0])
    dy = float(target[1]) - float(pos[1])
    row[idx] = np.float32(clamp((dx * c + dy * s) / LANDMARK_RANGE_M, -1.0, 1.0))
    row[idx + 1] = np.float32(clamp((-dx * s + dy * c) / LANDMARK_RANGE_M, -1.0, 1.0))


def encode_obs_from_rust_inputs(inp: Mapping[str, Any], *, v3: bool = True) -> EncodedObsV3:
    """Pure math mirror of ``game/engine_rs/src/sim/obs_encoder_v3.rs::encode_core``."""
    row = np.zeros(OBS_V3_DIM if v3 else OBS_DIM, dtype=np.float32)
    px, py = float(inp["self_pos"][0]), float(inp["self_pos"][1])
    sf = float(inp["facing"])
    c = math.cos(sf)
    s = math.sin(sf)
    wx, wy = float(inp["world_size"][0]), float(inp["world_size"][1])
    obstacles = inp.get("obstacles", ())

    # 1. Rays [0..16]
    for k in range(N_RAYS):
        ang = sf + (2.0 * math.pi) * k / N_RAYS
        dx = math.cos(ang)
        dy = math.sin(ang)
        dxs = 1e-12 if abs(dx) < 1e-12 else dx
        dys = 1e-12 if abs(dy) < 1e-12 else dy
        tx = (wx - px) / dxs if dx > 0.0 else -px / dxs
        ty = (wy - py) / dys if dy > 0.0 else -py / dys
        dist = min(tx, ty, RAY_RANGE_M)
        idx_x = 1.0 / dxs
        idx_y = 1.0 / dys
        for bx0, by0, bx1, by1 in obstacles:
            t1x = (float(bx0) - px) * idx_x
            t2x = (float(bx1) - px) * idx_x
            t1y = (float(by0) - py) * idx_y
            t2y = (float(by1) - py) * idx_y
            tnear = max(min(t1x, t2x), min(t1y, t2y))
            tfar = min(max(t1x, t2x), max(t1y, t2y))
            if tfar >= max(tnear, 0.0) and tnear <= RAY_RANGE_M:
                tb = max(tnear, 0.0)
                if tb < dist:
                    dist = tb
        row[k] = np.float32(clamp(clamp(dist, 0.0, RAY_RANGE_M) / RAY_RANGE_M, 0.0, 1.0))

    # 2. Self [16..22]
    svx, svy = float(inp["self_vel"][0]), float(inp["self_vel"][1])
    v_fwd = svx * c + svy * s
    v_lat = -svx * s + svy * c
    speed = math.hypot(svx, svy)
    row[16] = np.float32(clamp(v_fwd / SPEED_NORM, -1.0, 1.0))
    row[17] = np.float32(clamp(v_lat / SPEED_NORM, -1.0, 1.0))
    row[18] = np.float32(clamp(float(inp["ang_vel"]) / ANG_VEL_NORM, -1.0, 1.0))
    row[19] = np.float32(clamp(speed / SPEED_NORM, 0.0, 1.0))
    row[20] = np.float32(clamp(float(inp["alert"]), 0.0, 1.0))
    row[21] = np.float32(1.0 if inp["busy"] else 0.0)

    # 3. Beliefs [22..40]
    b0 = 22
    if inp.get("threat") is not None:
        _put_target(row, b0, (px, py), inp["threat"], c, s)
    lk = inp.get("lkp")
    if lk is not None:
        _put_target(row, b0 + 4, (px, py), lk["pos"], c, s)
        span = float(max(int(lk["span_ticks"]), 1))
        row[b0 + 8] = np.float32(clamp(float(lk["confidence"]), 0.0, 1.0))
        row[b0 + 9] = np.float32(clamp(float(lk["age_ticks"]) / span, 0.0, 1.0))
    target = (inp.get("intent_target") or inp.get("activity_target")) if v3 else inp.get("intent_target")
    if target is not None:
        _put_target(row, b0 + 10, (px, py), target, c, s)
    if inp.get("cover") is not None:
        _put_target(row, b0 + 14, (px, py), inp["cover"], c, s)

    # Social [40..56]
    for k, nb in enumerate(inp.get("neighbors", ())[:4]):
        dx = float(nb["pos"][0]) - px
        dy = float(nb["pos"][1]) - py
        dvx = float(nb["vel"][0]) - svx
        dvy = float(nb["vel"][1]) - svy
        j = 40 + 4 * k
        row[j] = np.float32(clamp((dx * c + dy * s) / SOCIAL_RANGE_M, -1.0, 1.0))
        row[j + 1] = np.float32(clamp((-dx * s + dy * c) / SOCIAL_RANGE_M, -1.0, 1.0))
        row[j + 2] = np.float32(clamp((dvx * c + dvy * s) / SPEED_NORM, -2.0, 2.0))
        row[j + 3] = np.float32(clamp((-dvx * s + dvy * c) / SPEED_NORM, -2.0, 2.0))

    # 4. Conditioning [56..111]
    cb = COND_OFFSET_IN_OBS
    for k, tv in enumerate(inp["traits"]):
        row[cb + k] = np.float32(tv)
    row[cb + 5 + min(int(inp["archetype_idx"]), 4)] = np.float32(1.0)
    row[cb + 10] = np.float32(clamp(float(inp["rel"][0]), -1.0, 1.0))
    row[cb + 11] = np.float32(clamp(float(inp["rel"][1]), 0.0, 1.0))
    row[cb + 12] = np.float32(clamp(float(inp["rel"][2]), 0.0, 1.0))
    it = inp.get("intent")
    if it is not None:
        row[cb + 13 + min(int(it["vocab_idx"]), len(INTENT_VOCAB) - 1)] = np.float32(1.0)
        for k in range(4):
            row[cb + 34 + k] = np.float32(clamp(float(it["stance"][k]), 0.0, 1.0))
    else:
        row[cb + 13] = np.float32(1.0)
    bc = inp.get("broadcast")
    if bc is not None:
        b_idx = cb + 38
        dx = float(bc["origin"][0]) - px
        dy = float(bc["origin"][1]) - py
        rx = dx * c + dy * s
        ry = -dx * s + dy * c
        row[b_idx] = np.float32(1.0)
        row[b_idx + 1] = np.float32(clamp((rx / BELIEF_RANGE_M) * 0.75, -1.0, 1.0))
        row[b_idx + 2] = np.float32(clamp((ry / BELIEF_RANGE_M) * 0.75, -1.0, 1.0))
        row[b_idx + 3] = np.float32(clamp(float(bc["urgency"]), 0.0, 1.0))
        row[b_idx + 4] = np.float32(float(bc["type_idx"]) / float(len(BROADCAST_TYPES)))
    pe0 = cb + 43
    sm = inp.get("staleness_ms")
    sv = clamp(float(sm), 0.0, STALENESS_MAX_MS) / STALENESS_MAX_MS if (sm is not None and math.isfinite(float(sm))) else 1.0
    for k in range(4):
        w = 0.5 * math.pi * (2.0 ** k)
        ws = w * sv
        row[pe0 + 2 * k] = np.float32(math.sin(ws))
        row[pe0 + 2 * k + 1] = np.float32(math.cos(ws))
    row[cb + 51] = np.float32(clamp(float(inp["stress"]), 0.0, 1.0))
    row[cb + 52] = np.float32(clamp(float(inp["pace"]), 0.0, 1.0))
    row[cb + 53] = np.float32(clamp(float(inp["linger"]), 0.0, 1.0))
    row[cb + 54] = np.float32(1.0 if inp["performing"] else 0.0)

    if v3:
        # 5. v3 extension [111..125]
        row[OFF_ACTIVITY_KIND + min(int(inp["activity_kind"]), ACTIVITY_KIND_DIM - 1)] = np.float32(1.0)
        if inp.get("guard_post") is not None:
            _put_ego2(row, OFF_GUARD_POST, (px, py), inp["guard_post"], c, s)
        if inp.get("safe_exit") is not None:
            _put_ego2(row, OFF_SAFE_EXIT, (px, py), inp["safe_exit"], c, s)
        row[OFF_PLAYER_LOOKING] = np.float32(1.0 if inp["player_looking_at_me"] else 0.0)
        row[OFF_CROWD_DENSITY] = np.float32(clamp(float(inp["crowd_count"]) / CROWD_NORM, 0.0, 1.0))
        row[OFF_ZONE_DANGER] = np.float32(clamp(float(inp["zone_danger"]), 0.0, 1.0))
        ang = 2.0 * math.pi * (float(inp["minutes_of_day"]) % MINUTES_PER_DAY) / MINUTES_PER_DAY
        row[OFF_TIME_OF_DAY] = np.float32(math.sin(ang))
        row[OFF_TIME_OF_DAY + 1] = np.float32(math.cos(ang))

    cond = row[COND_OFFSET_IN_OBS:].copy()
    return EncodedObsV3(row, cond)


def verify_parity_fixture(fixture_path: Path, tol: float = 1e-5) -> dict[str, Any]:
    """Verify Python ``encode_obs_from_rust_inputs`` matches Rust ``contracts/s1_v3_parity_fixture.json``."""
    data = json.loads(fixture_path.read_text(encoding="utf-8"))
    max_diff = 0.0
    checked = 0
    for snap in data["snapshots"]:
        inp = snap["inputs"]
        obs_exp = np.asarray(snap["obs_v3"], dtype=np.float32)
        cond_exp = np.asarray(snap["cond_v3"], dtype=np.float32)
        v2_exp = np.asarray(snap["obs_v2"], dtype=np.float32)

        got_v3 = encode_obs_from_rust_inputs(inp, v3=True)
        got_v2 = encode_obs_from_rust_inputs(inp, v3=False)

        diff_o = float(np.max(np.abs(got_v3.obs - obs_exp)))
        diff_c = float(np.max(np.abs(got_v3.cond - cond_exp)))
        diff_v2 = float(np.max(np.abs(got_v2.obs - v2_exp)))
        tail_diff = float(np.max(np.abs(got_v3.obs[COND_OFFSET_IN_OBS:] - got_v3.cond)))
        max_diff = max(max_diff, diff_o, diff_c, diff_v2, tail_diff)
        checked += 1
        if max(diff_o, diff_c, diff_v2, tail_diff) >= tol:
            raise AssertionError(
                f"Parity fixture mismatch on {snap['name']}: "
                f"diff_obs_v3={diff_o:.3e}, diff_cond_v3={diff_c:.3e}, diff_obs_v2={diff_v2:.3e} >= {tol}"
            )
    return {"checked": checked, "max_abs_diff": max_diff, "passed": max_diff < tol}


def contract_dict() -> dict[str, Any]:
    """Compact summary dict for dataset metadata matching ``contracts/s1_v3_rpg_contract.json``."""
    return {
        "contract": CONTRACT_VERSION,
        "s1_v3_contract": {
            "obs_dim": OBS_V3_DIM,
            "cond_dim": COND_V3_DIM,
            "action_dim": ACTION_DIM_V3,
            "motor_dim": MOTOR_DIM_V3,
            "n_actions": N_ACTIONS_V3,
            "gate_dim": GATE_DIM_V3,
            "chunk_len": CHUNK_LEN_V3,
            "cond_offset_in_obs": COND_OFFSET_IN_OBS,
            "activity_kind_vocab": list(ACTIVITY_KIND_VOCAB),
            "s1_v3_actions": list(S1_V3_ACTIONS),
            "gates": list(S1_V3_GATES),
            "obs_layout": {k: [v.start, v.stop] for k, v in OBS_V3_LAYOUT.items()},
            "cond_layout": {k: [v.start, v.stop] for k, v in COND_V3_LAYOUT.items()},
        },
        "s2_rpg_contract": {
            "game_action_cmds": list(RPG_GAME_ACTION_CMDS),
            "l3_new_tail_lines": list(L3_RPG_TAIL_LINES),
        },
    }


__all__ = [
    "ACTION_DIM_V3",
    "ACTIVITY_KIND_DIM",
    "ACTIVITY_KIND_VOCAB",
    "BASE_OBS_V3_DIM",
    "CHUNK_LEN_V3",
    "COND_OFFSET_IN_OBS",
    "COND_V3_DIM",
    "COND_V3_LAYOUT",
    "CONTRACT_VERSION",
    "CROWD_NORM",
    "CROWD_RADIUS_M",
    "DAY_CYCLE_TICKS",
    "EncodedObsV3",
    "EgocentricObsEncoderV3",
    "GATE_DIM_V3",
    "L3_RPG_TAIL_LINES",
    "LANDMARK_RANGE_M",
    "LOOK_HALF_ANGLE_DEG",
    "LOOK_RANGE_M",
    "MINUTES_PER_DAY",
    "MOTOR_DIM_V3",
    "N_ACTIONS_V3",
    "OBS_V3_DIM",
    "OBS_V3_LAYOUT",
    "OFF_ACTIVITY_KIND",
    "OFF_CROWD_DENSITY",
    "OFF_GUARD_POST",
    "OFF_PLAYER_LOOKING",
    "OFF_SAFE_EXIT",
    "OFF_TARGET_VEC",
    "OFF_TIME_OF_DAY",
    "OFF_ZONE_DANGER",
    "ONNX_V2_INITIALIZERS",
    "ONNX_V3_EXTRA_INITIALIZERS",
    "RPG_EXISTING_17_VERBS",
    "RPG_GAME_ACTION_CMDS",
    "RPG_NEW_11_VERBS",
    "RPG_NUMERIC_VALUE_CMDS",
    "RPG_PLAYER_TARGET_CMDS",
    "S1_V3_ACTIONS",
    "S1_V3_ACTION_INDEX",
    "S1_V3_GATES",
    "S1V3Context",
    "V3_EXT_DIM",
    "contract_dict",
    "encode_motor_v3",
    "encode_obs_from_rust_inputs",
    "encode_obs_v3",
    "infer_activity_kind",
    "map_v3_action_to_legacy_misc",
    "verify_parity_fixture",
]

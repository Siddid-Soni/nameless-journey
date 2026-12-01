"""Headless 20 x 20 m continuous world: geometry, physics and perception.

The :class:`World` is the only object that holds ground truth.  It is owned
by the engine (``scheduler.TickHarness``) and is never handed to an NPC
controller.  NPCs learn about it exclusively through :class:`PerceptEvent`
objects produced by :meth:`World.perceive`.

Also defined here is :class:`NavGrid`, an immutable navigation raster built
from *static* level geometry only (the equivalent of a baked navmesh).  It
contains no entity state and is therefore safe to hand to System 1.
"""
from __future__ import annotations

import heapq
import math
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Optional, Sequence

import numpy as np

from .types import (
    DT,
    TICK_HZ,
    WORLD_BEATS,
    ActivitySpot,
    Archetype,
    MotorAction,
    PerceptEvent,
    SensoryChannel,
    Vec2,
    angle_diff,
    clamp,
    v_dist,
    v_norm,
    v_sub,
    wrap_angle,
)

# --------------------------------------------------------------------------
# Empirical perception / acoustic constants
# --------------------------------------------------------------------------
DETECTION_MIN_S: float = 0.4
DETECTION_MAX_S: float = 1.2
DETECTION_DECAY_PER_S: float = 0.35
FOOTSTEP_RADIUS: float = 3.5          # normal/running footsteps
FOOTSTEP_SOFT_RADIUS: float = 1.5     # slow shuffling
SPEECH_RADIUS: float = 4.0
SHOUT_RADIUS: float = 14.0            # 12-15 m band
ATTACK_RADIUS: float = 18.0
OCCLUDED_SOUND_FACTOR: float = 0.55
ATTACK_TOUCH_RANGE: float = 3.0
HAZARD_PROXIMITY_SENSE: float = 3.0   # heat / crackle, any facing
HAZARD_VISUAL_SENSE: float = 10.0

ACCEL_LIMIT: float = 30.0             # m/s^2
TURN_RATE: float = 14.0               # rad/s
STEAL_ACTION_TICKS: int = 30
LOUD_KINDS: frozenset[str] = frozenset({"shout", "attack", "impact"})


# --------------------------------------------------------------------------
# Geometry helpers
# --------------------------------------------------------------------------
Box = tuple[float, float, float, float]


def segment_hits_aabb(p0: Vec2, p1: Vec2, box: Box) -> bool:
    """Slab test: does segment ``p0 -> p1`` pass through ``box`` interior?"""
    tmin, tmax = 0.0, 1.0
    for p, d, lo, hi in ((p0[0], p1[0] - p0[0], box[0], box[2]), (p0[1], p1[1] - p0[1], box[1], box[3])):
        if abs(d) < 1e-12:
            if p <= lo or p >= hi:
                return False
            continue
        inv = 1.0 / d
        t1 = (lo - p) * inv
        t2 = (hi - p) * inv
        if t1 > t2:
            t1, t2 = t2, t1
        if t1 > tmin:
            tmin = t1
        if t2 < tmax:
            tmax = t2
        if tmax - tmin <= 1e-9:
            return False
    return True


def segments_blocked(origin: np.ndarray, ends: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """Vectorised slab test of ``K`` segments from one origin against ``M`` boxes."""
    k = ends.shape[0]
    if k == 0 or boxes.shape[0] == 0:
        return np.zeros(k, dtype=bool)
    d = ends - origin[None, :]
    dx = d[:, 0:1]
    dy = d[:, 1:2]
    eps = 1e-12
    dxs = np.where(np.abs(dx) < eps, eps, dx)
    dys = np.where(np.abs(dy) < eps, eps, dy)
    tx1 = (boxes[None, :, 0] - origin[0]) / dxs
    tx2 = (boxes[None, :, 2] - origin[0]) / dxs
    ty1 = (boxes[None, :, 1] - origin[1]) / dys
    ty2 = (boxes[None, :, 3] - origin[1]) / dys
    tmin = np.maximum(np.minimum(tx1, tx2), np.minimum(ty1, ty2))
    tmax = np.minimum(np.maximum(tx1, tx2), np.maximum(ty1, ty2))
    lo = np.maximum(tmin, 0.0)
    hi = np.minimum(tmax, 1.0)
    return ((hi - lo) > 1e-9).any(axis=1)


def closest_point_on_box(p: Vec2, box: Box) -> Vec2:
    return (clamp(p[0], box[0], box[2]), clamp(p[1], box[1], box[3]))


def point_segment_distance(p: Vec2, a: Vec2, b: Vec2) -> float:
    ab = (b[0] - a[0], b[1] - a[1])
    denom = ab[0] * ab[0] + ab[1] * ab[1]
    if denom < 1e-12:
        return v_dist(p, a)
    t = clamp(((p[0] - a[0]) * ab[0] + (p[1] - a[1]) * ab[1]) / denom, 0.0, 1.0)
    return math.hypot(p[0] - (a[0] + ab[0] * t), p[1] - (a[1] + ab[1] * t))


# --------------------------------------------------------------------------
# World entities
# --------------------------------------------------------------------------
@dataclass
class Obstacle:
    """Axis-aligned box: wall, cover, stall, notice board or door."""

    obstacle_id: str
    min_x: float
    min_y: float
    max_x: float
    max_y: float
    kind: str = "wall"
    occludes: bool = True
    blocks_movement: bool = True
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def box(self) -> Box:
        return (self.min_x, self.min_y, self.max_x, self.max_y)

    @property
    def center(self) -> Vec2:
        return ((self.min_x + self.max_x) * 0.5, (self.min_y + self.max_y) * 0.5)

    @property
    def half_extents(self) -> Vec2:
        return ((self.max_x - self.min_x) * 0.5, (self.max_y - self.min_y) * 0.5)

    def distance_to(self, p: Vec2) -> float:
        return v_dist(p, closest_point_on_box(p, self.box))


@dataclass
class Prop:
    """Interactable prop: item, or hazard zone."""

    prop_id: str
    kind: str
    position: Vec2
    radius: float = 0.25
    state: dict[str, Any] = field(default_factory=dict)


@dataclass
class Body:
    """Circular agent body (NPC, player or hostile)."""

    entity_id: str
    archetype: Archetype
    x: float
    y: float
    facing: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    radius: float = 0.3
    max_speed: float = 3.6
    hp: float = 100.0
    armed: bool = False
    carrying: Optional[str] = None
    action: str = "none"
    action_tick: int = -1
    action_until_tick: int = -1
    posture: str = "none"
    fov_deg: float = 120.0
    view_dist: float = 12.0
    peripheral_dist: float = 1.5
    scripted: bool = False
    active: bool = True
    cmd_vx: float = 0.0
    cmd_vy: float = 0.0
    cmd_facing: float = 0.0
    last_footstep_tick: int = -999
    contact_ticks: int = 0
    hazard_ticks: int = 0
    last_contact_tick: int = -1

    @property
    def pos(self) -> Vec2:
        return (self.x, self.y)

    @property
    def speed(self) -> float:
        return math.hypot(self.vx, self.vy)


@dataclass(frozen=True)
class SoundEvent:
    tick: int
    source_id: Optional[str]
    kind: str
    position: Vec2
    radius: float
    payload: dict[str, Any]


@dataclass(frozen=True)
class AnomalyEvent:
    tick: int
    kind: str
    position: Vec2
    payload: dict[str, Any]
    visible_radius: float
    proximity_radius: float
    source_id: Optional[str] = None


@dataclass
class PendingAttack:
    attacker_id: str
    target_id: str
    start_tick: int
    resolve_tick: int
    strike_pos: Vec2
    vector: Vec2
    damage: float
    resolved: bool = False
    hit: Optional[bool] = None


@dataclass(frozen=True)
class PublicEvent:
    """Room-level public knowledge.  Deliberately coarse: no ids, no coordinates."""

    seq: int
    kind: str
    region: str
    tick: int = -1          # WP2.5b: when it first became public (used by the L1 SCENE_STATE_DELTA)
    note: str = ""          # WP2.6: optional public note (world-beat shifts)


SPOT_SLOT_RADIUS: float = 1.0    # occupants of one spot stand on a small ring around it


# --------------------------------------------------------------------------
# World
# --------------------------------------------------------------------------
class World:
    """Ground-truth 2D world stepped at a fixed 30 Hz."""

    def __init__(self, seed: int, width: float = 20.0, height: float = 20.0, scene_id: str = "scene") -> None:
        self.seed = int(seed)
        self.rng = np.random.default_rng(self.seed)
        self.width = float(width)
        self.height = float(height)
        self.scene_id = scene_id
        self.tick = 0
        self.bodies: dict[str, Body] = {}
        self.obstacles: dict[str, Obstacle] = {}
        self.props: dict[str, Prop] = {}
        self.public_events: list[PublicEvent] = []
        self.attack_log: list[PendingAttack] = []
        self.audit_log: list[tuple[int, str, str, Optional[str], Optional[str]]] = []
        self.audit_enabled = True
        self._pending_sounds: list[SoundEvent] = []
        self._pending_anomalies: list[AnomalyEvent] = []
        self._pending_attack_starts: list[PendingAttack] = []
        self._delivering_sounds: list[SoundEvent] = []
        self._delivering_anomalies: list[AnomalyEvent] = []
        self._delivering_attacks: list[PendingAttack] = []
        self._active_attacks: list[PendingAttack] = []
        self._meters: dict[str, dict[str, float]] = {}
        self._occ_boxes = np.zeros((0, 4), dtype=float)
        self._occ_dirty = True
        self._snap_ids: list[str] = []
        self._snap_index: dict[str, int] = {}
        self._snap_pos = np.zeros((0, 2), dtype=float)
        self._public_seq = 0
        # WP2.6 living world: semantic activity spots, the live world beat and spot occupancy
        self.spots: dict[str, ActivitySpot] = {}
        self.world_beat: str = "calm"
        self.beat_log: list[tuple[int, str, str]] = []
        self._occupancy: dict[str, dict[str, int]] = {}
        self._claims: dict[str, str] = {}
        # WP2.6b public reputation of the player (scene-wide, <= 3 short public facts) and game-command state
        self.public_player_reputation: list[str] = []
        self.inventories: dict[str, list[str]] = {}
        self.trades: dict[str, dict[str, Any]] = {}
        self.combat_flags: dict[str, dict[str, Any]] = {}
        self.map_marks: dict[str, list[dict[str, Any]]] = {}
        self.escorts: dict[str, dict[str, Any]] = {}
        self.favor_requests: list[dict[str, Any]] = []
        self.game_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ build
    def add_obstacle(
        self,
        obstacle_id: str,
        min_x: float,
        min_y: float,
        max_x: float,
        max_y: float,
        kind: str = "wall",
        occludes: Optional[bool] = None,
        blocks_movement: bool = True,
        **metadata: Any,
    ) -> Obstacle:
        if obstacle_id in self.obstacles:
            raise ValueError(f"duplicate obstacle id {obstacle_id}")
        if not (min_x < max_x and min_y < max_y):
            raise ValueError("obstacle must have positive extent")
        if occludes is None:
            occludes = kind in ("wall", "cover", "door")
        obs = Obstacle(obstacle_id, float(min_x), float(min_y), float(max_x), float(max_y), kind, occludes,
                       blocks_movement, dict(metadata))
        self.obstacles[obstacle_id] = obs
        self._occ_dirty = True
        return obs

    def add_stall(self, stall_id: str, min_x: float, min_y: float, max_x: float, max_y: float,
                  owner_id: str, goods: int = 3) -> Obstacle:
        return self.add_obstacle(stall_id, min_x, min_y, max_x, max_y, kind="stall", occludes=False,
                                 blocks_movement=True, owner_id=owner_id, locked=False, goods=int(goods))

    def add_door(self, door_id: str, min_x: float, min_y: float, max_x: float, max_y: float,
                 is_open: bool = False, locked: bool = False) -> Obstacle:
        """A door; ``locked`` doors only open for someone holding ``key:<door_id>`` (WP2.6b)."""
        return self.add_obstacle(door_id, min_x, min_y, max_x, max_y, kind="door", occludes=not is_open,
                                 blocks_movement=False, open=is_open, locked=bool(locked) and not is_open)

    def add_alarm(self, alarm_id: str, pos: Vec2) -> Prop:
        """A wall bell / alarm pull that any NPC standing next to it can ring (WP2.6b)."""
        prop = Prop(alarm_id, "alarm", (float(pos[0]), float(pos[1])), 0.2, {"pulled": False, "pulled_by": None})
        self.props[alarm_id] = prop
        return prop

    # ------------------------------------------------- WP2.6b reputation & inventory
    MAX_PUBLIC_REPUTATION = 3

    def add_public_reputation(self, fact: str) -> list[str]:
        """Append one short public fact about the player (scene-wide street talk, capped at 3, oldest dropped)."""
        fact = " ".join(str(fact).split())
        if not fact or len(fact) > 80:
            raise ValueError("public reputation facts must be short, non-empty phrases (<= 80 chars)")
        if fact in self.public_player_reputation:
            self.public_player_reputation.remove(fact)
        self.public_player_reputation.append(fact)
        del self.public_player_reputation[:-self.MAX_PUBLIC_REPUTATION]
        return list(self.public_player_reputation)

    def give_item(self, entity_id: str, item: str) -> None:
        """Put an item (``key:<door>``, ``weapon``, ``reward:<what>``, ``coin_purse``, ...) in a body's inventory."""
        if entity_id not in self.bodies:
            raise KeyError(entity_id)
        self.inventories.setdefault(entity_id, []).append(str(item))

    def inventory(self, entity_id: str) -> tuple[str, ...]:
        return tuple(self.inventories.get(entity_id, ()))

    def has_item(self, entity_id: str, item: str) -> bool:
        return item in self.inventories.get(entity_id, ())

    def transfer_item(self, giver: str, receiver: str, item: str) -> bool:
        inv = self.inventories.get(giver, [])
        if item not in inv or receiver not in self.bodies:
            return False
        inv.remove(item)
        self.inventories.setdefault(receiver, []).append(item)
        return True

    def remove_item(self, entity_id: str, item: str) -> bool:
        inv = self.inventories.get(entity_id, [])
        if item not in inv:
            return False
        inv.remove(item)
        return True

    def doors(self) -> list[Obstacle]:
        return [o for o in self.obstacles.values() if o.kind == "door"]

    def set_door_locked(self, door_id: str, locked: bool, actor_id: Optional[str] = None) -> bool:
        """Lock / unlock a door (an unlocked door is also swung open; locking closes it first)."""
        door = self.obstacles[door_id]
        if door.kind != "door" or bool(door.metadata.get("locked")) == locked:
            return False
        if locked:
            self.set_door(door_id, False, actor_id)
        door.metadata["locked"] = locked
        if not locked:
            self.set_door(door_id, True, actor_id)
        pos = self.bodies[actor_id].pos if actor_id in self.bodies else door.center
        self.emit_sound(actor_id, "impact", pos, {"kind_detail": "lock" if locked else "unlock"}, radius=3.0)
        return True

    def pull_alarm(self, alarm_id: str, actor_id: str) -> bool:
        prop = self.props.get(alarm_id)
        if prop is None or prop.kind != "alarm" or prop.state.get("pulled"):
            return False
        prop.state.update(pulled=True, pulled_by=actor_id, tick=self.tick)
        self.emit_sound(actor_id, "shout", prop.position, {"kind_detail": "alarm_bell", "tags": {"alarm": True}},
                        radius=SHOUT_RADIUS * 1.5)
        self.post_public_event("alarm", prop.position)
        return True

    def alarms(self) -> list[Prop]:
        return [p for p in self.props.values() if p.kind == "alarm"]

    def shove(self, attacker_id: str, target_id: str, push_m: float = 0.6) -> None:
        """Non-lethal shove / brawl: a short push, a thud, a bruise - never the windup of a real attack."""
        a = self.bodies[attacker_id]
        t = self.bodies[target_id]
        d = v_norm(v_sub(t.pos, a.pos))
        t.vx += d[0] * push_m * TICK_HZ * 0.25
        t.vy += d[1] * push_m * TICK_HZ * 0.25
        t.hp = max(0.0, t.hp - 2.0)
        self.set_action(attacker_id, "shove", 12)
        self.emit_sound(attacker_id, "impact", a.pos, {"kind_detail": "shove", "attacker": attacker_id,
                                                      "target": target_id}, radius=6.0)

    def add_body(self, entity_id: str, archetype: Archetype, pos: Vec2, facing: float = 0.0, **kwargs: Any) -> Body:
        if entity_id in self.bodies:
            raise ValueError(f"duplicate body id {entity_id}")
        body = Body(entity_id, archetype, float(pos[0]), float(pos[1]), facing=float(facing), **kwargs)
        body.cmd_facing = body.facing
        self.bodies[entity_id] = body
        return body

    def add_item(self, item_id: str, pos: Vec2, owner_id: Optional[str], stolen: bool = False) -> Prop:
        prop = Prop(item_id, "item", (float(pos[0]), float(pos[1])), 0.2,
                    {"owner": owner_id, "stolen": stolen, "held_by": None})
        self.props[item_id] = prop
        return prop

    def set_active(self, entity_id: str, active: bool, pos: Optional[Vec2] = None) -> None:
        """Remove a body from (or return it to) the scene, e.g. leaving through an exit."""
        body = self.bodies[entity_id]
        body.active = active
        if pos is not None:
            body.x, body.y = float(pos[0]), float(pos[1])
        body.vx = body.vy = body.cmd_vx = body.cmd_vy = 0.0

    # ------------------------------------------------------- activity spots
    def add_activity_spot(self, spot: ActivitySpot) -> ActivitySpot:
        if spot.spot_id in self.spots:
            raise ValueError(f"duplicate activity spot {spot.spot_id}")
        self.spots[spot.spot_id] = spot
        self._occupancy[spot.spot_id] = {}
        return spot

    def add_activity_spots(self, spots: Sequence[ActivitySpot]) -> None:
        for spot in spots:
            self.add_activity_spot(spot)

    @property
    def activity_spots(self) -> list[ActivitySpot]:
        return list(self.spots.values())

    def spots_of(self, activity_type: str) -> list[ActivitySpot]:
        return [sp for sp in self.spots.values() if sp.activity_type == activity_type]

    def spot_occupants(self, spot_id: str) -> tuple[str, ...]:
        return tuple(sorted(self._occupancy.get(spot_id, {})))

    def claimed_spot(self, entity_id: str) -> Optional[str]:
        return self._claims.get(entity_id)

    @staticmethod
    def slot_position(spot: ActivitySpot, slot: int) -> Vec2:
        """Deterministic stand point of occupant ``slot``: the spot itself, then a small ring around it."""
        if slot <= 0:
            return (float(spot.pos[0]), float(spot.pos[1]))
        ang = 2.1 * slot + 0.4
        return (spot.pos[0] + SPOT_SLOT_RADIUS * math.cos(ang), spot.pos[1] + SPOT_SLOT_RADIUS * math.sin(ang))

    def release_spot(self, entity_id: str) -> None:
        sid = self._claims.pop(entity_id, None)
        if sid is not None:
            self._occupancy.get(sid, {}).pop(entity_id, None)

    def claim_spot(self, entity_id: str, spot_id: str, near: Optional[Vec2] = None) -> tuple[str, Vec2]:
        """Reserve a stand point at ``spot_id`` (or the nearest free spot of the same activity type).

        Occupants never stack on identical coordinates: each keeps its own slot on a small ring, and a
        spot at capacity hands the claim on to the next free matching spot (nearest to ``near``).  When
        every matching spot is full the claimant squeezes onto the next ring slot of the requested one.
        Returns ``(spot_id actually claimed, stand point)``.
        """
        spot = self.spots[spot_id]
        occ = self._occupancy[spot_id]
        if self._claims.get(entity_id) == spot_id:
            return spot_id, self.slot_position(spot, occ[entity_id])
        self.release_spot(entity_id)
        chosen = spot
        if len(occ) >= spot.capacity:
            ref = near if near is not None else spot.pos
            alts = sorted((sp for sp in self.spots_of(spot.activity_type)
                           if len(self._occupancy[sp.spot_id]) < sp.capacity),
                          key=lambda sp: (v_dist(sp.pos, ref), sp.spot_id))
            if alts:
                chosen = alts[0]
        slots = self._occupancy[chosen.spot_id]
        used = set(slots.values())
        slot = next(k for k in range(len(slots) + 1) if k not in used)
        slots[entity_id] = slot
        self._claims[entity_id] = chosen.spot_id
        return chosen.spot_id, self.slot_position(chosen, slot)

    # ----------------------------------------------------------- world beat
    def set_world_beat(self, beat: str, public_note: str = "") -> Optional[PublicEvent]:
        """Shift the live world beat (rain, dusk curfew, police cordon, ...).

        Static world rules (the canon bible) are untouched: the shift is appended as a scene-wide public
        beat (read by the L1 ``SCENE_STATE_DELTA``) and logged.  Re-setting the current beat is a no-op.
        """
        if beat not in WORLD_BEATS:
            raise ValueError(f"unknown world beat {beat!r}; expected one of {WORLD_BEATS}")
        if beat == self.world_beat:
            return None
        self.world_beat = beat
        self.beat_log.append((self.tick, beat, public_note))
        self._public_seq += 1
        ev = PublicEvent(self._public_seq, f"beat_{beat}", "scene", self.tick, public_note)
        self.public_events.append(ev)
        return ev

    # --------------------------------------------------------------- queries
    def static_obstacles(self) -> list[Obstacle]:
        return [o for o in self.obstacles.values() if o.kind != "door"]

    def movement_boxes(self) -> list[Box]:
        return [o.box for o in self.obstacles.values() if o.blocks_movement]

    def region_of(self, pos: Vec2) -> str:
        ns = "north" if pos[1] >= self.height * 0.5 else "south"
        ew = "east" if pos[0] >= self.width * 0.5 else "west"
        return f"{ns}_{ew}"

    def _occluders(self) -> np.ndarray:
        if self._occ_dirty:
            boxes = [o.box for o in self.obstacles.values() if o.occludes]
            self._occ_boxes = np.array(boxes, dtype=float).reshape(-1, 4)
            self._occ_dirty = False
        return self._occ_boxes

    def segment_blocked(self, p0: Vec2, p1: Vec2) -> bool:
        for o in self.obstacles.values():
            if o.occludes and segment_hits_aabb(p0, p1, o.box):
                return True
        return False

    def line_of_sight(self, a_id: str, b_id: str) -> bool:
        return not self.segment_blocked(self.bodies[a_id].pos, self.bodies[b_id].pos)

    def in_fov(self, observer_id: str, point: Vec2) -> bool:
        ob = self.bodies[observer_id]
        d = v_dist(ob.pos, point)
        if d <= ob.peripheral_dist:
            return True
        if d > ob.view_dist:
            return False
        ang = math.atan2(point[1] - ob.y, point[0] - ob.x)
        return abs(angle_diff(ang, ob.facing)) <= math.radians(ob.fov_deg) * 0.5

    def can_see(self, observer_id: str, target_id: str) -> bool:
        ob = self.bodies[observer_id]
        tb = self.bodies[target_id]
        if not (ob.active and tb.active) or observer_id == target_id:
            return False
        return self.in_fov(observer_id, tb.pos) and not self.segment_blocked(ob.pos, tb.pos)

    def detection_meter(self, observer_id: str, target_id: str) -> float:
        return self._meters.get(observer_id, {}).get(target_id, 0.0)

    def audible(self, listener_pos: Vec2, source_pos: Vec2, radius: float) -> bool:
        eff = radius * (OCCLUDED_SOUND_FACTOR if self.segment_blocked(listener_pos, source_pos) else 1.0)
        return v_dist(listener_pos, source_pos) <= eff

    def distance(self, a_id: str, b_id: str) -> float:
        return v_dist(self.bodies[a_id].pos, self.bodies[b_id].pos)

    def stall_of(self, owner_id: str) -> Optional[Obstacle]:
        for o in self.obstacles.values():
            if o.kind == "stall" and o.metadata.get("owner_id") == owner_id:
                return o
        return None

    def item_on_ground(self, item_id: str) -> bool:
        prop = self.props.get(item_id)
        return prop is not None and prop.kind == "item" and prop.state.get("held_by") is None

    def active_hazards(self) -> list[Prop]:
        return [p for p in self.props.values() if p.kind == "hazard" and p.state.get("active", False)]

    # ------------------------------------------------------------- emitters
    def emit_sound(self, source_id: Optional[str], kind: str, position: Vec2,
                   payload: Optional[dict[str, Any]] = None, radius: Optional[float] = None) -> SoundEvent:
        if radius is None:
            radius = {"footstep": FOOTSTEP_RADIUS, "speech": SPEECH_RADIUS, "shout": SHOUT_RADIUS,
                      "attack": ATTACK_RADIUS, "impact": SHOUT_RADIUS}.get(kind, SPEECH_RADIUS)
        ev = SoundEvent(self.tick, source_id, kind, (float(position[0]), float(position[1])), float(radius),
                        dict(payload or {}))
        self._pending_sounds.append(ev)
        if kind == "shout":
            self.post_public_event("commotion", position)
        elif kind == "attack":
            self.post_public_event("violence", position)
        return ev

    def emit_anomaly(self, kind: str, position: Vec2, payload: Optional[dict[str, Any]] = None,
                     visible_radius: float = 8.0, proximity_radius: float = 2.0,
                     source_id: Optional[str] = None) -> AnomalyEvent:
        ev = AnomalyEvent(self.tick, kind, (float(position[0]), float(position[1])), dict(payload or {}),
                          visible_radius, proximity_radius, source_id)
        self._pending_anomalies.append(ev)
        return ev

    def post_public_event(self, kind: str, position: Vec2) -> PublicEvent:
        region = self.region_of(position)
        if self.public_events and self.public_events[-1].kind == kind and self.public_events[-1].region == region:
            return self.public_events[-1]
        self._public_seq += 1
        ev = PublicEvent(self._public_seq, kind, region, self.tick)
        self.public_events.append(ev)
        return ev

    # --------------------------------------------------------- world actions
    def set_action(self, entity_id: str, action: str, duration_ticks: int) -> None:
        body = self.bodies[entity_id]
        if body.action != action or self.tick > body.action_until_tick:
            body.action_tick = self.tick
        body.action = action
        body.action_until_tick = self.tick + int(duration_ticks)

    def command_velocity(self, entity_id: str, vx: float, vy: float, facing: Optional[float] = None) -> None:
        body = self.bodies[entity_id]
        body.cmd_vx, body.cmd_vy = float(vx), float(vy)
        if facing is not None:
            body.cmd_facing = float(facing)
        elif math.hypot(vx, vy) > 0.05:
            body.cmd_facing = math.atan2(vy, vx)

    def spawn_hazard(self, hazard_id: str, pos: Vec2, radius: float, contained: bool = False) -> Prop:
        """Spawn a hazard zone.  ``contained`` hazards (a brazier) are avoided but are not crises."""
        prop = Prop(hazard_id, "hazard", (float(pos[0]), float(pos[1])), float(radius),
                    {"active": True, "spawn_tick": self.tick, "contained": contained})
        self.props[hazard_id] = prop
        if not contained:
            self.emit_sound(None, "impact", pos, {"kind_detail": "ignition"}, radius=6.0)
            self.post_public_event("fire", pos)
        return prop

    def extinguish_hazard(self, hazard_id: str) -> None:
        prop = self.props[hazard_id]
        prop.state["active"] = False
        self.emit_anomaly("hazard_extinguished", prop.position, {"hazard_id": hazard_id}, visible_radius=10.0,
                          proximity_radius=HAZARD_PROXIMITY_SENSE + prop.radius)

    def begin_attack(self, attacker_id: str, target_id: str, windup_ticks: int = 6, damage: float = 25.0) -> PendingAttack:
        a = self.bodies[attacker_id]
        t = self.bodies[target_id]
        vec = v_norm(v_sub(t.pos, a.pos))
        atk = PendingAttack(attacker_id, target_id, self.tick, self.tick + int(windup_ticks), t.pos, vec, damage)
        self._pending_attack_starts.append(atk)
        self._active_attacks.append(atk)
        self.attack_log.append(atk)
        self.set_action(attacker_id, "attack", windup_ticks + 6)
        a.armed = True
        self.emit_sound(attacker_id, "attack", a.pos, {"attacker": attacker_id, "target": target_id,
                                                      "vector": vec})
        return atk

    def steal_from_stall(self, thief_id: str, stall_id: str) -> Optional[str]:
        stall = self.obstacles[stall_id]
        thief = self.bodies[thief_id]
        if stall.kind != "stall" or stall.metadata.get("locked") or stall.metadata.get("goods", 0) <= 0:
            return None
        if stall.distance_to(thief.pos) > 1.6 or thief.carrying is not None:
            return None
        stall.metadata["goods"] -= 1
        item_id = f"{stall_id}_goods_{stall.metadata['goods']}"
        prop = Prop(item_id, "item", thief.pos, 0.2, {"owner": stall.metadata.get("owner_id"), "stolen": True,
                                                       "held_by": thief_id})
        self.props[item_id] = prop
        thief.carrying = item_id
        self.set_action(thief_id, "steal", STEAL_ACTION_TICKS)
        return item_id

    def drop_item(self, entity_id: str) -> Optional[str]:
        body = self.bodies[entity_id]
        if body.carrying is None:
            return None
        item_id = body.carrying
        prop = self.props[item_id]
        offset = (math.cos(body.facing) * 0.5, math.sin(body.facing) * 0.5)
        prop.position = (body.x + offset[0], body.y + offset[1])
        prop.state["held_by"] = None
        body.carrying = None
        self.set_action(entity_id, "drop_item", 10)
        self.emit_anomaly("dropped_item", prop.position,
                          {"item_id": item_id, "stolen": bool(prop.state.get("stolen")),
                           "owner": prop.state.get("owner"), "dropped_by": entity_id},
                          visible_radius=9.0, proximity_radius=2.0, source_id=entity_id)
        self.emit_sound(entity_id, "clatter", prop.position, {"kind_detail": "item_drop"}, radius=2.5)
        return item_id

    def pick_up_item(self, entity_id: str, item_id: str) -> bool:
        body = self.bodies[entity_id]
        prop = self.props.get(item_id)
        if prop is None or prop.kind != "item" or prop.state.get("held_by") is not None:
            return False
        if v_dist(body.pos, prop.position) > 1.2 or body.carrying is not None:
            return False
        prop.state["held_by"] = entity_id
        body.carrying = item_id
        self.emit_anomaly("item_picked_up", prop.position, {"item_id": item_id, "by": entity_id},
                          visible_radius=8.0, proximity_radius=2.0, source_id=entity_id)
        return True

    def lock_stall(self, entity_id: str) -> Optional[str]:
        stall = self.stall_of(entity_id)
        body = self.bodies[entity_id]
        if stall is None or stall.metadata.get("locked"):
            return None
        if stall.distance_to(body.pos) > 2.2:
            return None
        stall.metadata["locked"] = True
        stall.metadata["locked_tick"] = self.tick
        self.emit_sound(entity_id, "impact", body.pos, {"kind_detail": "shutter"}, radius=4.0)
        return stall.obstacle_id

    def set_door(self, door_id: str, is_open: bool, actor_id: Optional[str] = None) -> None:
        door = self.obstacles[door_id]
        if door.metadata.get("open") == is_open:
            return
        if is_open and door.metadata.get("locked"):
            return                                  # WP2.6b: a locked door needs its key (set_door_locked)
        door.metadata["open"] = is_open
        door.occludes = not is_open
        self._occ_dirty = True
        self.emit_anomaly("door_opened" if is_open else "door_closed", door.center, {"door_id": door_id},
                          visible_radius=10.0, proximity_radius=2.5, source_id=actor_id)

    def apply_motor(self, entity_id: str, action: MotorAction) -> dict[str, Any]:
        """Apply a System-1 motor command; returns the physical outcome."""
        body = self.bodies[entity_id]
        result: dict[str, Any] = {"misc": action.misc_action}
        speed = math.hypot(action.vx, action.vy)
        if speed > body.max_speed:
            s = body.max_speed / speed
            body.cmd_vx, body.cmd_vy = action.vx * s, action.vy * s
        else:
            body.cmd_vx, body.cmd_vy = action.vx, action.vy
        body.cmd_facing = wrap_angle(action.facing_rad)
        misc = action.misc_action
        body.posture = misc if misc in ("dodge", "draw_weapon", "seek_cover", "investigate") else "none"
        if misc == "lock_stall":
            result["locked"] = self.lock_stall(entity_id)
        elif misc == "draw_weapon":
            if not body.armed:
                body.armed = True
                self.set_action(entity_id, "ready_weapon", 15)
        elif misc == "use_affordance":
            result["picked_up"] = None
            for prop in self.props.values():
                if prop.kind == "item" and prop.state.get("held_by") is None and \
                        v_dist(prop.position, body.pos) <= 1.0 and body.carrying is None:
                    if self.pick_up_item(entity_id, prop.prop_id):
                        result["picked_up"] = prop.prop_id
                    break
        elif misc == "dodge":
            self.set_action(entity_id, "dodge", 6)
        if misc != "draw_weapon" and body.archetype is not Archetype.HOSTILE and body.armed and \
                not body.scripted and misc in ("none", "use_affordance"):
            body.armed = False
        return result

    # ------------------------------------------------------------ perception
    def begin_perception(self) -> None:
        """Freeze this tick's emitted events and body snapshot for delivery."""
        self._delivering_sounds = self._pending_sounds
        self._delivering_anomalies = self._pending_anomalies
        self._delivering_attacks = self._pending_attack_starts
        self._pending_sounds = []
        self._pending_anomalies = []
        self._pending_attack_starts = []
        ids = sorted(eid for eid, b in self.bodies.items() if b.active)
        self._snap_ids = ids
        self._snap_index = {eid: i for i, eid in enumerate(ids)}
        self._snap_pos = np.array([self.bodies[eid].pos for eid in ids], dtype=float).reshape(-1, 2)
        self._occluders()

    def _log(self, observer: str, channel: SensoryChannel, source: Optional[str], subject: Optional[str]) -> None:
        if self.audit_enabled:
            self.audit_log.append((self.tick, observer, channel.value, source, subject))

    @staticmethod
    def _visual_threat(body: Body, meter: float) -> float:
        if meter >= 0.5 and (body.armed or body.action in ("attack", "draw_weapon", "threaten")):
            return 1.0
        if meter >= 0.35 and body.action in ("attack", "draw_weapon", "threaten"):
            return 1.0
        if meter >= 0.5 and body.carrying is not None:
            return 0.9
        if meter >= 0.35 and body.action == "steal":
            return 0.9
        if body.speed > 2.8:
            return 0.45
        return 0.2

    def _carrying_stolen(self, body: Body) -> bool:
        if body.carrying is None:
            return False
        prop = self.props.get(body.carrying)
        return bool(prop is not None and prop.state.get("stolen"))

    def perceive(self, observer_id: str, ramp_multiplier: Optional[Callable[[str], float]] = None) -> list[PerceptEvent]:
        """Compute every percept ``observer_id`` receives on this tick."""
        ob = self.bodies[observer_id]
        meters = self._meters.setdefault(observer_id, {})
        if not ob.active or observer_id not in self._snap_index:
            for tid in list(meters):
                meters[tid] -= DETECTION_DECAY_PER_S * DT
                if meters[tid] <= 0.0:
                    del meters[tid]
            return []
        t = self.tick
        out: list[PerceptEvent] = []
        idx = self._snap_index[observer_id]
        pos_arr = self._snap_pos
        origin = pos_arr[idx]
        delta = pos_arr - origin[None, :]
        dist = np.hypot(delta[:, 0], delta[:, 1])
        fx, fy = math.cos(ob.facing), math.sin(ob.facing)
        cosang = (delta[:, 0] * fx + delta[:, 1] * fy) / np.maximum(dist, 1e-9)
        cos_half = math.cos(math.radians(ob.fov_deg) * 0.5)
        cand = (dist <= ob.view_dist) & ((cosang >= cos_half) | (dist <= ob.peripheral_dist))
        cand[idx] = False
        cand_idx = np.nonzero(cand)[0]
        visible: set[str] = set()
        if cand_idx.size:
            blocked = segments_blocked(origin, pos_arr[cand_idx], self._occ_boxes)
            for j, bl in zip(cand_idx.tolist(), blocked.tolist()):
                if not bl:
                    visible.add(self._snap_ids[j])

        attacked_by: dict[str, PendingAttack] = {}
        for atk in self._delivering_attacks:
            if atk.target_id == observer_id and atk.attacker_id in self._snap_index:
                if float(dist[self._snap_index[atk.attacker_id]]) <= ATTACK_TOUCH_RANGE:
                    attacked_by[atk.attacker_id] = atk

        # --- direct visual -------------------------------------------------
        for j, tid in enumerate(self._snap_ids):
            if tid == observer_id:
                continue
            seen = tid in visible
            attacked = tid in attacked_by
            if not (seen or attacked):
                if tid in meters:
                    m = meters[tid] - DETECTION_DECAY_PER_S * DT
                    if m <= 0.0:
                        del meters[tid]
                    else:
                        meters[tid] = m
                continue
            tb = self.bodies[tid]
            d = float(dist[j])
            if attacked:
                meters[tid] = 1.0
                atk = attacked_by[tid]
                out.append(PerceptEvent(t, SensoryChannel.DIRECT_VISUAL, tid, tb.pos, 1.0, {
                    "kind": "attacked", "attacker": tid, "vector": atk.vector, "attack_tick": atk.start_tick,
                    "archetype": tb.archetype.value, "distance": d,
                }))
                self._log(observer_id, SensoryChannel.DIRECT_VISUAL, tid, tid)
                if not seen:
                    continue
            speed = tb.speed
            base = DETECTION_MIN_S + (DETECTION_MAX_S - DETECTION_MIN_S) * min(1.0, d / ob.view_dist)
            base -= 0.45 * min(speed / 3.5, 1.0) * (base - DETECTION_MIN_S)
            mult = ramp_multiplier(tid) if ramp_multiplier is not None else 1.0
            fill_s = max(DETECTION_MIN_S, base / max(mult, 1e-3))
            m = min(1.0, meters.get(tid, 0.0) + DT / fill_s)
            meters[tid] = m
            sigma = 0.5 * (1.0 - m)
            if sigma > 0.01:
                noise = self.rng.normal(0.0, sigma, 2)
                p = (tb.x + float(noise[0]), tb.y + float(noise[1]))
            else:
                p = tb.pos
            payload: dict[str, Any] = {"kind": "entity", "detection": m, "confirmed": m >= 1.0,
                                       "velocity": (tb.vx, tb.vy), "distance": d}
            if m >= 0.35:
                payload["archetype"] = tb.archetype.value
                payload["action"] = tb.action
                payload["action_tick"] = tb.action_tick
                payload["posture"] = tb.posture
                payload["facing"] = tb.facing
            else:
                payload["archetype"] = "unknown"
                payload["action"] = "unknown"
            if m >= 0.5:
                payload["armed"] = tb.armed
                payload["carrying_stolen"] = self._carrying_stolen(tb)
            salience = m * self._visual_threat(tb, m)
            out.append(PerceptEvent(t, SensoryChannel.DIRECT_VISUAL, tid, p, salience, payload))
            self._log(observer_id, SensoryChannel.DIRECT_VISUAL, tid, tid)
        for tid in list(meters):
            if tid not in self._snap_index:
                m = meters[tid] - DETECTION_DECAY_PER_S * DT
                if m <= 0.0:
                    del meters[tid]
                else:
                    meters[tid] = m

        # --- acoustic ------------------------------------------------------
        opos = ob.pos
        for snd in self._delivering_sounds:
            if snd.source_id == observer_id:
                continue
            d = v_dist(opos, snd.position)
            if d > snd.radius:
                continue
            occluded = self.segment_blocked(opos, snd.position)
            if occluded and d > snd.radius * OCCLUDED_SOUND_FACTOR:
                continue
            channel = SensoryChannel.AUDIO_LOUD if snd.kind in LOUD_KINDS else SensoryChannel.AUDIO_SUBTLE
            sigma = 0.04 * d + (0.3 if occluded else 0.0)
            noise = self.rng.normal(0.0, sigma, 2) if sigma > 0.01 else np.zeros(2)
            p = (snd.position[0] + float(noise[0]), snd.position[1] + float(noise[1]))
            voice = snd.kind in ("speech", "shout")
            src = snd.source_id if (voice or (snd.source_id in visible)) else None
            payload = {"kind": snd.kind, "occluded": occluded, "distance": d}
            for key, value in snd.payload.items():
                if key != "report":
                    payload[key] = value
            if snd.kind == "attack" and src is None:
                for hidden_key in ("attacker", "target", "vector"):
                    payload.pop(hidden_key, None)
            addressed = snd.payload.get("addressed_to") == observer_id
            salience = {"attack": 1.0, "shout": 0.8, "impact": 0.6, "speech": 0.3}.get(snd.kind, 0.15)
            if addressed:
                salience = min(1.0, salience + 0.4)
            out.append(PerceptEvent(t, channel, src, p, salience, payload))
            self._log(observer_id, channel, src, None)
            report = snd.payload.get("report")
            if report is not None:
                cred = 0.8 if not occluded else 0.65
                out.append(PerceptEvent(t, SensoryChannel.WITNESS_REPORT, snd.source_id,
                                        (float(report["lkp"][0]), float(report["lkp"][1])), 0.85, {
                                            "subject_id": report["subject_id"], "crime": report["crime"],
                                            "lkp_tick": int(report["lkp_tick"]), "credibility": cred,
                                            "reporter_role": snd.payload.get("speaker_role", "unknown"),
                                        }))
                self._log(observer_id, SensoryChannel.WITNESS_REPORT, snd.source_id, report["subject_id"])

        # --- environmental anomalies -------------------------------------
        for an in self._delivering_anomalies:
            if an.source_id == observer_id:
                continue
            d = v_dist(opos, an.position)
            sensed = d <= an.proximity_radius
            if not sensed and d <= an.visible_radius and self.in_fov(observer_id, an.position):
                sensed = not self.segment_blocked(opos, an.position)
            if not sensed:
                continue
            payload = {"kind": an.kind, **an.payload, "distance": d}
            src = an.source_id if an.source_id in visible else None
            out.append(PerceptEvent(t, SensoryChannel.ENV_ANOMALY, src, an.position, 0.6, payload))
            self._log(observer_id, SensoryChannel.ENV_ANOMALY, src, an.payload.get("item_id"))
        for hz in self.active_hazards():
            d = v_dist(opos, hz.position)
            sensed = d <= hz.radius + HAZARD_PROXIMITY_SENSE
            if not sensed and d <= HAZARD_VISUAL_SENSE and self.in_fov(observer_id, hz.position):
                sensed = not self.segment_blocked(opos, hz.position)
            if not sensed:
                continue
            sal = 0.95 if d <= hz.radius + 2.5 else 0.5
            if hz.state.get("contained"):
                sal = 0.2
            out.append(PerceptEvent(t, SensoryChannel.ENV_ANOMALY, None, hz.position, sal, {
                "kind": "hazard", "hazard_id": hz.prop_id, "radius": hz.radius, "distance": d,
                "contained": bool(hz.state.get("contained", False))}))
            self._log(observer_id, SensoryChannel.ENV_ANOMALY, None, hz.prop_id)
        return out

    # --------------------------------------------------------------- physics
    def step(self) -> None:
        """Advance physics by one fixed 1/30 s step."""
        bodies = [self.bodies[eid] for eid in sorted(self.bodies) if self.bodies[eid].active]
        max_dv = ACCEL_LIMIT * DT
        max_turn = TURN_RATE * DT
        for b in bodies:
            dvx = b.cmd_vx - b.vx
            dvy = b.cmd_vy - b.vy
            dv = math.hypot(dvx, dvy)
            if dv > max_dv:
                dvx, dvy = dvx * max_dv / dv, dvy * max_dv / dv
            b.vx += dvx
            b.vy += dvy
            sp = math.hypot(b.vx, b.vy)
            if sp > b.max_speed:
                b.vx, b.vy = b.vx * b.max_speed / sp, b.vy * b.max_speed / sp
            b.x += b.vx * DT
            b.y += b.vy * DT
            turn = clamp(angle_diff(b.cmd_facing, b.facing), -max_turn, max_turn)
            b.facing = wrap_angle(b.facing + turn)

        movers = [o for o in self.obstacles.values() if o.blocks_movement]
        for b in bodies:
            contact = False
            for o in movers:
                cx, cy = closest_point_on_box(b.pos, o.box)
                dx, dy = b.x - cx, b.y - cy
                d = math.hypot(dx, dy)
                if d >= b.radius:
                    continue
                contact = True
                if d < 1e-9:
                    pens = ((b.x - o.min_x, -1.0, 0.0), (o.max_x - b.x, 1.0, 0.0),
                            (b.y - o.min_y, 0.0, -1.0), (o.max_y - b.y, 0.0, 1.0))
                    pen, nx, ny = min(pens, key=lambda q: q[0])
                    b.x += nx * (pen + b.radius)
                    b.y += ny * (pen + b.radius)
                else:
                    nx, ny = dx / d, dy / d
                    b.x += nx * (b.radius - d)
                    b.y += ny * (b.radius - d)
                vn = b.vx * nx + b.vy * ny
                if vn < 0.0:
                    b.vx -= vn * nx
                    b.vy -= vn * ny
            if contact:
                b.contact_ticks += 1
                b.last_contact_tick = self.tick
        for i in range(len(bodies)):
            a = bodies[i]
            for j in range(i + 1, len(bodies)):
                c = bodies[j]
                dx, dy = c.x - a.x, c.y - a.y
                min_d = a.radius + c.radius
                if abs(dx) >= min_d or abs(dy) >= min_d:
                    continue
                d = math.hypot(dx, dy)
                if d >= min_d:
                    continue
                if d < 1e-9:
                    dx, dy, d = 1.0, 0.0, 1.0
                push = (min_d - d) * 0.5
                nx, ny = dx / d, dy / d
                a.x -= nx * push
                a.y -= ny * push
                c.x += nx * push
                c.y += ny * push
        for b in bodies:
            b.x = clamp(b.x, b.radius, self.width - b.radius)
            b.y = clamp(b.y, b.radius, self.height - b.radius)
            if b.carrying is not None and b.carrying in self.props:
                self.props[b.carrying].position = b.pos

        for hz in self.active_hazards():
            for b in bodies:
                if v_dist(b.pos, hz.position) < hz.radius + b.radius * 0.5:
                    b.hazard_ticks += 1
                    b.hp -= 0.5

        for b in bodies:
            sp = b.speed
            if sp >= 1.0:
                interval, radius = (9, FOOTSTEP_RADIUS) if sp >= 2.5 else (14, FOOTSTEP_RADIUS)
            elif sp >= 0.6:
                interval, radius = (18, FOOTSTEP_SOFT_RADIUS)
            else:
                continue
            if self.tick - b.last_footstep_tick >= interval:
                b.last_footstep_tick = self.tick
                self.emit_sound(b.entity_id, "footstep", b.pos, {}, radius=radius)

        for atk in self._active_attacks:
            if atk.resolved or self.tick < atk.resolve_tick:
                continue
            target = self.bodies[atk.target_id]
            moved = v_dist(target.pos, atk.strike_pos)
            evaded = moved > 0.45 or target.posture == "dodge" or target.action == "dodge"
            atk.resolved = True
            atk.hit = not evaded
            if atk.hit:
                target.hp -= atk.damage
            self.emit_sound(atk.attacker_id, "impact", target.pos,
                            {"kind_detail": "hit" if atk.hit else "miss"}, radius=8.0)
        self._active_attacks = [a for a in self._active_attacks if not a.resolved]

        for b in bodies:
            if b.action != "none" and self.tick >= b.action_until_tick:
                b.action = "none"
        self.tick += 1


# --------------------------------------------------------------------------
# Static navigation grid
# --------------------------------------------------------------------------
_NEIGHBOURS: tuple[tuple[int, int, float], ...] = (
    (1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
    (1, 1, math.sqrt(2.0)), (1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)), (-1, -1, math.sqrt(2.0)),
)


class NavGrid:
    """Immutable navigation raster over static geometry (a baked navmesh)."""

    def __init__(self, width: float, height: float, boxes: Sequence[Box], cell: float = 0.5,
                 inflate: float = 0.32, segment_inflate: float = 0.27, cache_size: int = 128) -> None:
        self.width = float(width)
        self.height = float(height)
        self.cell = float(cell)
        self.nx = int(math.ceil(width / cell))
        self.ny = int(math.ceil(height / cell))
        self._grid_boxes = tuple((b[0] - inflate, b[1] - inflate, b[2] + inflate, b[3] + inflate) for b in boxes)
        self._seg_boxes = tuple((b[0] - segment_inflate, b[1] - segment_inflate,
                                 b[2] + segment_inflate, b[3] + segment_inflate) for b in boxes)
        xs = (np.arange(self.nx) + 0.5) * cell
        ys = (np.arange(self.ny) + 0.5) * cell
        gx, gy = np.meshgrid(xs, ys, indexing="ij")
        blocked = np.zeros((self.nx, self.ny), dtype=bool)
        for b in self._grid_boxes:
            blocked |= (gx > b[0]) & (gx < b[2]) & (gy > b[1]) & (gy < b[3])
        blocked |= (gx < 0.3) | (gx > width - 0.3) | (gy < 0.3) | (gy > height - 0.3)
        blocked.setflags(write=False)
        self.blocked = blocked
        self._blocked_flat = blocked.ravel().tolist()
        self._nbrs: list[tuple[tuple[int, float], ...]] = []
        for i in range(self.nx):
            for j in range(self.ny):
                lst: list[tuple[int, float]] = []
                if not blocked[i, j]:
                    for di, dj, cost in _NEIGHBOURS:
                        vi, vj = i + di, j + dj
                        if not (0 <= vi < self.nx and 0 <= vj < self.ny) or blocked[vi, vj]:
                            continue
                        if di and dj and (blocked[i + di, j] or blocked[i, j + dj]):
                            continue
                        lst.append((vi * self.ny + vj, cost))
                self._nbrs.append(tuple(lst))
        self._fields: OrderedDict[int, np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self.field_computations = 0

    @classmethod
    def from_world(cls, world: World, cell: float = 0.5) -> "NavGrid":
        boxes = [o.box for o in world.obstacles.values() if o.blocks_movement]
        return cls(world.width, world.height, boxes, cell=cell)

    # ------------------------------------------------------------ cell math
    def cell_of(self, p: Vec2) -> tuple[int, int]:
        i = int(clamp(p[0] / self.cell, 0, self.nx - 1))
        j = int(clamp(p[1] / self.cell, 0, self.ny - 1))
        return i, j

    def _flat(self, p: Vec2) -> int:
        i, j = self.cell_of(p)
        return i * self.ny + j

    def center_of(self, flat: int) -> Vec2:
        i, j = divmod(flat, self.ny)
        return ((i + 0.5) * self.cell, (j + 0.5) * self.cell)

    def in_bounds(self, p: Vec2, margin: float = 0.3) -> bool:
        return margin <= p[0] <= self.width - margin and margin <= p[1] <= self.height - margin

    def point_clear(self, p: Vec2) -> bool:
        if not self.in_bounds(p):
            return False
        for b in self._seg_boxes:
            if b[0] < p[0] < b[2] and b[1] < p[1] < b[3]:
                return False
        return True

    def segment_clear(self, p0: Vec2, p1: Vec2) -> bool:
        for b in self._seg_boxes:
            if segment_hits_aabb(p0, p1, b):
                return False
        return True

    def ray_clearance(self, p: Vec2, direction: Vec2, max_dist: float, step: float = 0.25) -> float:
        """Free distance along ``direction`` before a blocked cell or the world edge."""
        d = step
        bf = self._blocked_flat
        while d <= max_dist:
            q = (p[0] + direction[0] * d, p[1] + direction[1] * d)
            if not self.in_bounds(q) or bf[self._flat(q)]:
                return max(0.0, d - step)
            d += step
        return max_dist

    def _nearest_free(self, flat: int) -> int:
        if not self._blocked_flat[flat]:
            return flat
        ci, cj = divmod(flat, self.ny)
        for r in range(1, max(self.nx, self.ny)):
            best = None
            best_d = math.inf
            for i in range(ci - r, ci + r + 1):
                for j in range(cj - r, cj + r + 1):
                    if 0 <= i < self.nx and 0 <= j < self.ny and not self.blocked[i, j]:
                        dd = (i - ci) ** 2 + (j - cj) ** 2
                        if dd < best_d:
                            best_d, best = dd, i * self.ny + j
            if best is not None:
                return best
        return flat

    def nearest_free_point(self, p: Vec2) -> Vec2:
        if self.point_clear(p) and not self._blocked_flat[self._flat(p)]:
            return p
        return self.center_of(self._nearest_free(self._flat(p)))

    # ------------------------------------------------------------- planning
    def distance_field(self, goal: Vec2) -> np.ndarray:
        g = self._nearest_free(self._flat(goal))
        cached = self._fields.get(g)
        if cached is not None:
            self._fields.move_to_end(g)
            return cached
        self.field_computations += 1
        n = self.nx * self.ny
        dist = [math.inf] * n
        dist[g] = 0.0
        heap: list[tuple[float, int]] = [(0.0, g)]
        nbrs = self._nbrs
        while heap:
            d, u = heapq.heappop(heap)
            if d > dist[u]:
                continue
            for v, cost in nbrs[u]:
                nd = d + cost
                if nd < dist[v]:
                    dist[v] = nd
                    heapq.heappush(heap, (nd, v))
        arr = np.array(dist, dtype=float) * self.cell
        arr.setflags(write=False)
        self._fields[g] = arr
        if len(self._fields) > self._cache_size:
            self._fields.popitem(last=False)
        return arr

    def reachable(self, start: Vec2, goal: Vec2) -> bool:
        if self.segment_clear(start, goal) and self.point_clear(goal):
            return True
        field_ = self.distance_field(goal)
        return math.isfinite(float(field_[self._nearest_free(self._flat(start))]))

    def path_length(self, start: Vec2, goal: Vec2) -> float:
        if self.segment_clear(start, goal):
            return v_dist(start, goal)
        field_ = self.distance_field(goal)
        return float(field_[self._nearest_free(self._flat(start))])

    def next_waypoint(self, pos: Vec2, goal: Vec2) -> Vec2:
        """Furthest directly-reachable point along the shortest path to ``goal``."""
        if self.segment_clear(pos, goal):
            return goal
        field_ = self.distance_field(goal)
        cur = self._nearest_free(self._flat(pos))
        if not math.isfinite(float(field_[cur])):
            return goal
        path = [cur]
        for _ in range(20):
            best, best_val = cur, float(field_[cur])
            for v, _cost in self._nbrs[cur]:
                val = float(field_[v])
                if val < best_val:
                    best, best_val = v, val
            if best == cur:
                break
            cur = best
            path.append(cur)
            if best_val <= 0.0:
                break
        for flat in reversed(path):
            c = self.center_of(flat)
            if self.segment_clear(pos, c):
                return goal if float(field_[flat]) <= 0.0 and self.segment_clear(pos, goal) else c
        return self.center_of(path[1] if len(path) > 1 else path[0])

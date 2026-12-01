"""Controller contracts: System 1 and System 2 base classes and their inputs.

Neither observation type carries a reference to the :class:`World`.  The
function :func:`contains_world_state` walks any object graph and reports
whether ground truth leaked into it; the harness can run it on every
observation in audit mode and the test-suite uses it to prove the wall.
"""
from __future__ import annotations

import dataclasses
import time
from abc import ABC, abstractmethod
from enum import Enum
from types import MappingProxyType
from typing import Any, Callable, Mapping, Optional, Sequence

from .mind_state import CALM_INTERNAL, ActivityCandidate, BeliefView, BehaviorModifiers, InternalStateView
from .types import (
    Affordance,
    Archetype,
    BroadcastSignal,
    InterruptEvent,
    IntentPacket,
    LODTier,
    MotorAction,
    NPCProfile,
    PerceptEvent,
    PromptBlocks,
    RelationshipState,
    Vec2,
)
from .world import Body, NavGrid, Obstacle, Prop, World


@dataclasses.dataclass(frozen=True)
class ObstacleView:
    """Egocentric view of a nearby static obstacle (no mutable state)."""

    obstacle_id: str
    kind: str
    min_x: float
    min_y: float
    max_x: float
    max_y: float


@dataclasses.dataclass(frozen=True)
class EgoSpatial:
    """Local static surroundings plus the baked navigation raster."""

    nearby_obstacles: tuple[ObstacleView, ...]
    nav: NavGrid


@dataclasses.dataclass(frozen=True)
class System1Observation:
    """Everything System 1 may know on one tick.  No ground truth."""

    npc_id: str
    archetype: Archetype
    profile: NPCProfile
    tick: int
    lod_tier: LODTier
    self_pos: Vec2
    self_vel: Vec2
    self_facing: float
    max_speed: float
    percepts: tuple[PerceptEvent, ...]
    beliefs: BeliefView
    activity: ActivityCandidate
    activity_switched: bool
    intent: Optional[IntentPacket]
    intent_staleness_ms: float
    broadcast: Optional[BroadcastSignal]
    modifiers: Mapping[str, BehaviorModifiers]
    affordances: tuple[Affordance, ...]
    spatial: EgoSpatial
    own_stall_locked: Optional[bool]
    report_count: int
    last_report_tick: int
    speaking: bool
    #: WP2.5b transient arousal (numbers only; never lore text).
    internal: InternalStateView = CALM_INTERNAL


@dataclasses.dataclass(frozen=True)
class System2Request:
    """Event-driven System-2 input: KV-aligned prompt plus structured state."""

    npc_id: str
    archetype: Archetype
    profile: NPCProfile
    tick: int
    lod_tier: LODTier
    force_silent: bool
    prompt: PromptBlocks
    beliefs: BeliefView
    affordances: tuple[Affordance, ...]
    relationships: Mapping[str, RelationshipState]
    activity: ActivityCandidate
    interrupts: tuple[InterruptEvent, ...]
    current_intent: Optional[IntentPacket]
    speaking: bool
    self_pos: Vec2
    bark_check: Callable[[str, str], bool]
    #: WP2.5b transient arousal and audience (both derived from private state only).
    internal: InternalStateView = CALM_INTERNAL
    within_earshot: tuple[str, ...] = ()
    #: WP2.6b: this tick's legal ``game_action.cmd`` values (``("none",)`` outside world-bound scenes).
    legal_game_actions: tuple[str, ...] = ("none",)


class BaseSystem1Policy(ABC):
    """30-60 Hz motor/reflex policy.  Supports single and batched stepping."""

    def __init__(self) -> None:
        self.batch_timings_ms: list[float] = []
        self.last_batch_ms: float = 0.0

    @abstractmethod
    def step(self, obs: System1Observation) -> MotorAction:
        """Produce one motor action for one NPC."""

    def _step_batch_impl(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        return [self.step(o) for o in observations]

    def step_batch(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        """Step every NPC for this frame, recording wall-clock time."""
        t0 = time.perf_counter()
        out = self._step_batch_impl(observations)
        elapsed = (time.perf_counter() - t0) * 1000.0
        if len(out) != len(observations):
            raise RuntimeError("step_batch must return one MotorAction per observation")
        self.last_batch_ms = elapsed
        self.batch_timings_ms.append(elapsed)
        return out

    def mean_batch_ms(self) -> float:
        return sum(self.batch_timings_ms) / len(self.batch_timings_ms) if self.batch_timings_ms else 0.0

    def reset_timing(self) -> None:
        self.batch_timings_ms.clear()
        self.last_batch_ms = 0.0


class BaseSystem2Brain(ABC):
    """0.5-1 Hz deliberative brain: prompt blocks + beliefs + affordances -> intent."""

    @abstractmethod
    def think(self, request: System2Request) -> IntentPacket:
        """Return a valid :class:`IntentPacket` bound to one legal affordance."""


# --------------------------------------------------------------------------
# Epistemic wall audit
# --------------------------------------------------------------------------
FORBIDDEN_TYPES: tuple[type, ...] = (World, Body, Prop, Obstacle)
_ATOMIC = (str, bytes, int, float, bool, complex, type(None), Enum)


def contains_world_state(obj: Any, _depth: int = 0, _seen: Optional[set[int]] = None) -> bool:
    """True if ``obj`` (recursively) references any ground-truth world object."""
    if isinstance(obj, FORBIDDEN_TYPES):
        return True
    if isinstance(obj, _ATOMIC) or isinstance(obj, NavGrid) or _depth > 8:
        return False
    if _seen is None:
        _seen = set()
    oid = id(obj)
    if oid in _seen:
        return False
    _seen.add(oid)
    if isinstance(obj, (Mapping, MappingProxyType)):
        return any(contains_world_state(k, _depth + 1, _seen) or contains_world_state(v, _depth + 1, _seen)
                   for k, v in obj.items())
    if isinstance(obj, (list, tuple, set, frozenset)):
        return any(contains_world_state(v, _depth + 1, _seen) for v in obj)
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        return any(contains_world_state(getattr(obj, f.name), _depth + 1, _seen) for f in dataclasses.fields(obj))
    if hasattr(obj, "__array__") and hasattr(obj, "dtype"):
        return False
    attrs: list[Any] = []
    if hasattr(obj, "__dict__"):
        attrs.extend(vars(obj).values())
    for cls in type(obj).__mro__:
        for slot in getattr(cls, "__slots__", ()):
            if hasattr(obj, slot):
                attrs.append(getattr(obj, slot))
    closure = getattr(obj, "__closure__", None)
    if closure:
        attrs.extend(c.cell_contents for c in closure)
    bound_self = getattr(obj, "__self__", None)
    if bound_self is not None:
        attrs.append(bound_self)
    return any(contains_world_state(v, _depth + 1, _seen) for v in attrs)

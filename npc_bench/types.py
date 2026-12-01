"""Core data contracts shared across npc-bench.

Everything in this module is plain data: enums, dataclasses and small pure
vector helpers on ``(x, y)`` tuples.  Nothing here knows about the world, so
every controller-facing structure can be built from these types without ever
touching ground truth.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Literal, Mapping, Optional

# --------------------------------------------------------------------------
# Fixed timestep
# --------------------------------------------------------------------------
TICK_HZ: int = 30
DT: float = 1.0 / TICK_HZ
MS_PER_TICK: float = 1000.0 / TICK_HZ

Vec2 = tuple[float, float]


def seconds_to_ticks(seconds: float) -> int:
    """Convert seconds to whole simulation ticks (rounded)."""
    return int(round(seconds * TICK_HZ))


def ticks_to_ms(ticks: float) -> float:
    """Convert ticks to milliseconds."""
    return float(ticks) * MS_PER_TICK


def stable_hash(text: str) -> int:
    """Process-independent 32-bit hash used to derive per-entity seeds."""
    return zlib.crc32(text.encode("utf-8")) & 0xFFFFFFFF


# --------------------------------------------------------------------------
# Vector helpers (tuples are much faster than tiny numpy arrays)
# --------------------------------------------------------------------------
def v_add(a: Vec2, b: Vec2) -> Vec2:
    return (a[0] + b[0], a[1] + b[1])


def v_sub(a: Vec2, b: Vec2) -> Vec2:
    return (a[0] - b[0], a[1] - b[1])


def v_scale(a: Vec2, s: float) -> Vec2:
    return (a[0] * s, a[1] * s)


def v_dot(a: Vec2, b: Vec2) -> float:
    return a[0] * b[0] + a[1] * b[1]


def v_len(a: Vec2) -> float:
    return math.hypot(a[0], a[1])


def v_dist(a: Vec2, b: Vec2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def v_norm(a: Vec2) -> Vec2:
    length = math.hypot(a[0], a[1])
    if length < 1e-9:
        return (0.0, 0.0)
    return (a[0] / length, a[1] / length)


def v_from_angle(theta: float) -> Vec2:
    return (math.cos(theta), math.sin(theta))


def v_angle(a: Vec2) -> float:
    return math.atan2(a[1], a[0])


def v_perp(a: Vec2) -> Vec2:
    return (-a[1], a[0])


def v_clamp_len(a: Vec2, max_len: float) -> Vec2:
    length = math.hypot(a[0], a[1])
    if length <= max_len or length < 1e-12:
        return a
    s = max_len / length
    return (a[0] * s, a[1] * s)


def v_round(a: Vec2, ndigits: int = 2) -> Vec2:
    return (round(float(a[0]), ndigits), round(float(a[1]), ndigits))


def wrap_angle(theta: float) -> float:
    """Wrap an angle to ``[-pi, pi)``."""
    return (theta + math.pi) % (2.0 * math.pi) - math.pi


def angle_diff(a: float, b: float) -> float:
    """Signed smallest difference ``a - b`` in ``[-pi, pi)``."""
    return wrap_angle(a - b)


def angle_lerp(a: float, b: float, t: float) -> float:
    """Interpolate from angle ``a`` toward ``b`` by fraction ``t``."""
    return wrap_angle(a + angle_diff(b, a) * t)


def clamp(x: float, lo: float, hi: float) -> float:
    return lo if x < lo else hi if x > hi else x


# --------------------------------------------------------------------------
# Enumerations
# --------------------------------------------------------------------------
class Archetype(str, Enum):
    GUARD = "guard"
    MERCHANT = "merchant"
    CIVILIAN = "civilian"
    HOSTILE = "hostile"
    PLAYER = "player"


class LODTier(IntEnum):
    TIER_0_FOREGROUND = 0
    TIER_1_MIDGROUND = 1
    TIER_2_BACKGROUND = 2


class EscalationStage(IntEnum):
    ROUTINE_AMBIENT = 1
    CURIOUS_SUSPICIOUS = 2
    WARNING_DEFUSABLE = 3
    ACTIVE_CRISIS = 4
    DEESCALATION_MEMORY = 5


class SalienceTier(IntEnum):
    PERSONAL_HABIT = 1
    COMMITTED_GOAL = 2
    CRISIS_SOCIAL = 3
    SURVIVAL = 4


class SensoryChannel(str, Enum):
    DIRECT_VISUAL = "direct_visual"
    AUDIO_LOUD = "audio_loud"
    AUDIO_SUBTLE = "audio_subtle"
    ENV_ANOMALY = "env_anomaly"
    WITNESS_REPORT = "witness_report"


MiscAction = Literal[
    "none",
    "dodge",
    "lock_stall",
    "report_witness",
    "draw_weapon",
    "investigate",
    "seek_cover",
    "use_affordance",
]
MISC_ACTIONS: tuple[str, ...] = (
    "none",
    "dodge",
    "lock_stall",
    "report_witness",
    "draw_weapon",
    "investigate",
    "seek_cover",
    "use_affordance",
)

STANCE_KEYS: tuple[str, ...] = ("fear", "trust", "urgency", "aggression")
#: WP1/WP2 stance keys.  ``aggression`` (WP2.5b) is optional on input and defaults to 0.0.
LEGACY_STANCE_KEYS: tuple[str, ...] = ("fear", "trust", "urgency")


def normalize_stance(stance: Mapping[str, Any]) -> dict[str, float]:
    """Return a full 4-key stance; legacy 3-key stances get ``aggression = 0.0``.

    Raises ``ValueError`` on unknown / missing keys or values outside ``[0, 1]``.
    """
    keys = set(stance.keys())
    if keys != set(STANCE_KEYS) and keys != set(LEGACY_STANCE_KEYS):
        raise ValueError(f"stance must have exactly keys {STANCE_KEYS} (aggression optional)")
    out: dict[str, float] = {}
    for key in STANCE_KEYS:
        value = float(stance.get(key, 0.0))
        if not (0.0 <= value <= 1.0) or not math.isfinite(value):
            raise ValueError(f"stance[{key}]={value} outside [0, 1]")
        out[key] = value
    return out


# --------------------------------------------------------------------------
# Percepts and belief-level records
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class PerceptEvent:
    """One sensory event delivered by the world to exactly one observer."""

    tick: int
    channel: SensoryChannel
    source_id: Optional[str]
    position: Vec2
    salience: float
    payload: dict[str, Any] = field(default_factory=dict)


@dataclass
class LKPState:
    """Last-known-position bookkeeping for one tracked entity."""

    entity_id: str
    last_known_pos: Vec2
    last_seen_tick: int
    active_search_until_tick: int
    alert_decay_until_tick: int
    confidence: float

    def phase(self, tick: int) -> str:
        if tick <= self.active_search_until_tick:
            return "active_search"
        if tick <= self.alert_decay_until_tick:
            return "elevated_alert"
        return "baseline"


@dataclass
class RelationshipState:
    """Slow-moving social memory toward one target."""

    target_id: str
    trust: float = 0.0
    fear: float = 0.0
    grudge: float = 0.0
    last_incident_tick: int = -1
    incident_history: list[str] = field(default_factory=list)
    #: WP2.6b favour ledger in ``[-1, 1]``: ``> 0`` I owe them, ``< 0`` they owe me.
    owes_favor: float = 0.0
    #: WP2.6b how well I know them in ``[0, 1]`` (grows with every remembered encounter, never decays).
    familiarity: float = 0.0

    def clamp(self) -> None:
        self.trust = clamp(self.trust, -1.0, 1.0)
        self.fear = clamp(self.fear, 0.0, 1.0)
        self.grudge = clamp(self.grudge, 0.0, 1.0)
        self.owes_favor = clamp(self.owes_favor, -1.0, 1.0)
        self.familiarity = clamp(self.familiarity, 0.0, 1.0)

    def copy(self) -> "RelationshipState":
        return RelationshipState(
            self.target_id,
            self.trust,
            self.fear,
            self.grudge,
            self.last_incident_tick,
            list(self.incident_history),
            self.owes_favor,
            self.familiarity,
        )


# --------------------------------------------------------------------------
# WP2.6b lived player memory and constrained single-pass game commands
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class EpisodicMemory:
    """One remembered encounter with someone, in short lived first-person phrasing (never a transcript)."""

    tick: int
    summary: str
    salience: float
    valence: float
    tags: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.summary, str) or not self.summary.strip():
            raise ValueError("episodic memory needs a non-empty summary")
        if "\n" in self.summary or len(self.summary) > 120:
            raise ValueError("episodic memory summary must be one short line (<= 120 chars)")
        if not (0.0 <= float(self.salience) <= 1.0) or not math.isfinite(float(self.salience)):
            raise ValueError(f"salience={self.salience} outside [0, 1]")
        if not (-1.0 <= float(self.valence) <= 1.0) or not math.isfinite(float(self.valence)):
            raise ValueError(f"valence={self.valence} outside [-1, 1]")
        object.__setattr__(self, "tags", tuple(str(t).lower() for t in self.tags))

    def to_dict(self) -> dict[str, Any]:
        return {"tick": self.tick, "summary": self.summary, "salience": round(float(self.salience), 4),
                "valence": round(float(self.valence), 4), "tags": list(self.tags)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "EpisodicMemory":
        return cls(int(data["tick"]), str(data["summary"]), float(data["salience"]), float(data["valence"]),
                   tuple(data.get("tags", ())))


#: Every ``game_action.cmd`` System 2 may emit (grouped in :data:`npc_bench.mind_state.GAME_ACTION_GROUPS`).
GAME_ACTION_CMDS: tuple[str, ...] = (
    "none",
    # escalation / combat
    "shove_or_brawl", "draw_weapon", "aim_warning", "attack_lethal", "surrender", "drop_valuables",
    # economy / services
    "open_trade", "refuse_service", "close_shop", "accept_bribe", "demand_toll",
    # access / environment
    "unlock_door", "lock_door", "pull_alarm", "hide_item",
    # social / guidance / favours
    "report_crime", "spread_rumor", "lead_player_to", "mark_map_location", "offer_favor", "give_reward",
    "call_in_favor",
)
#: ``open_trade`` price-multiplier bounds enforced by the engine.
TRADE_PRICE_BOUNDS: tuple[float, float] = (0.75, 1.50)


@dataclass(frozen=True)
class GameAction:
    """Flat single-pass game command (``cmd`` / ``target`` / ``value`` always present: XGrammar-friendly).

    Construction only checks types; *legality* is decided by the engine each tick
    (:func:`npc_bench.mind_state.validate_and_apply_game_action`), so a hostile or confused System 2 can
    never crash the engine - an unknown or unearned command is simply rejected.
    """

    cmd: str = "none"
    target: str = ""
    value: float = 0.0

    def __post_init__(self) -> None:
        if not isinstance(self.cmd, str) or not self.cmd:
            raise ValueError("game_action.cmd must be a non-empty string")
        if not isinstance(self.target, str):
            raise ValueError("game_action.target must be a string ('' when unused)")
        if isinstance(self.value, bool) or not isinstance(self.value, (int, float)) or \
                not math.isfinite(float(self.value)):
            raise ValueError("game_action.value must be a finite number")
        object.__setattr__(self, "value", float(self.value))

    @property
    def is_none(self) -> bool:
        return self.cmd == "none"

    def to_dict(self) -> dict[str, Any]:
        return {"cmd": self.cmd, "target": self.target, "value": round(float(self.value), 4)}

    @classmethod
    def from_any(cls, data: Any) -> "GameAction":
        """Accept a :class:`GameAction`, a flat mapping, or ``None`` (= ``none``)."""
        if data is None:
            return cls()
        if isinstance(data, GameAction):
            return data
        if not isinstance(data, Mapping):
            raise ValueError("game_action must be an object {cmd, target, value}")
        extra = set(data) - {"cmd", "target", "value"}
        if extra:
            raise ValueError(f"game_action has unknown keys {sorted(extra)}")
        target = data.get("target", "")
        return cls(str(data.get("cmd", "none")), "" if target is None else target, data.get("value", 0.0))


@dataclass(frozen=True)
class Affordance:
    """One physically legal action available to an NPC on the current tick."""

    action_id: str
    action_type: str
    target_id: Optional[str]
    target_pos: Optional[Vec2]
    metadata: dict[str, Any] = field(default_factory=dict)

    @property
    def speech_allowed(self) -> bool:
        return bool(self.metadata.get("speech_allowed", False))

    def to_dict(self) -> dict[str, Any]:
        return {
            "action_id": self.action_id,
            "action_type": self.action_type,
            "target_id": self.target_id,
            "target_pos": list(self.target_pos) if self.target_pos is not None else None,
            "speech_allowed": self.speech_allowed,
        }


# --------------------------------------------------------------------------
# System 2 -> bus contract (intent-first schema)
# --------------------------------------------------------------------------
INTENT_JSON_SCHEMA: dict[str, Any] = {
    "title": "IntentPacket",
    "type": "object",
    "description": (
        "Intent-first System-2 output. Field order is the decoding order: the "
        "grammar commits to mode and intent before any free text is sampled."
    ),
    "properties": {
        "mode": {"type": "string", "enum": ["speak", "silent"]},
        "intent": {"type": "string", "description": "Must equal an Affordance.action_type on this tick."},
        "escalation": {"type": "string", "enum": [s.name for s in EscalationStage]},
        "stance": {
            "type": "object",
            "properties": {k: {"type": "number", "minimum": 0.0, "maximum": 1.0} for k in STANCE_KEYS},
            "required": list(LEGACY_STANCE_KEYS),
            "description": "aggression (anger / confrontation) is decoupled from fear; defaults to 0.0",
        },
        "target_id": {"type": ["string", "null"]},
        "target_pos": {"type": ["array", "null"], "items": {"type": "number"}, "minItems": 2, "maxItems": 2},
        "say": {"type": ["string", "null"], "description": "Must be null when mode == 'silent'."},
        "issued_tick": {"type": "integer"},
    },
    "required": ["mode", "intent", "escalation", "stance", "target_id", "target_pos", "say", "issued_tick"],
    "propertyOrdering": ["mode", "intent", "escalation", "stance", "target_id", "target_pos", "say", "issued_tick"],
}


def _lived_intent_schema() -> dict[str, Any]:
    """WP2.6b world-bound schema: the flat required ``game_action`` sits right before ``say``."""
    props = dict(INTENT_JSON_SCHEMA["properties"])
    say = props.pop("say")
    issued = props.pop("issued_tick")
    props["game_action"] = {
        "type": "object",
        "properties": {"cmd": {"type": "string", "description": "one of legal_game_actions (L3); 'none' if unsure"},
                       "target": {"type": "string", "description": "entity / door / item / place id, '' if unused"},
                       "value": {"type": "number", "description": "open_trade price multiplier, else 0"}},
        "required": ["cmd", "target", "value"],
        "propertyOrdering": ["cmd", "target", "value"],
    }
    props["say"] = say
    props["issued_tick"] = issued
    order = ["mode", "intent", "escalation", "stance", "target_id", "target_pos", "game_action", "say", "issued_tick"]
    return {**INTENT_JSON_SCHEMA, "properties": props, "required": order, "propertyOrdering": order}


LIVED_INTENT_JSON_SCHEMA: dict[str, Any] = _lived_intent_schema()


@dataclass(frozen=True)
class IntentPacket:
    """System-2 decision.  Validated on construction."""

    mode: Literal["speak", "silent"]
    intent: str
    escalation: EscalationStage
    stance: dict[str, float]
    target_id: Optional[str]
    target_pos: Optional[Vec2]
    say: Optional[str]
    issued_tick: int
    #: WP2.6b single-pass game command (defaults to ``none``; every pre-WP2.6b caller is unaffected).
    game_action: GameAction = field(default_factory=GameAction)

    def __post_init__(self) -> None:
        object.__setattr__(self, "game_action", GameAction.from_any(self.game_action))
        if self.mode not in ("speak", "silent"):
            raise ValueError(f"mode must be 'speak' or 'silent', got {self.mode!r}")
        if not isinstance(self.intent, str) or not self.intent:
            raise ValueError("intent must be a non-empty string")
        if not isinstance(self.escalation, EscalationStage):
            raise ValueError("escalation must be an EscalationStage")
        if self.mode == "silent" and self.say is not None:
            raise ValueError("say MUST be None when mode == 'silent'")
        if self.mode == "speak" and (self.say is None or not self.say.strip()):
            raise ValueError("say must be a non-empty string when mode == 'speak'")
        # Accepts legacy 3-key stances; always stores the full 4-key stance (aggression defaults to 0.0).
        object.__setattr__(self, "stance", normalize_stance(self.stance))
        if self.target_pos is not None:
            if len(self.target_pos) != 2 or not all(math.isfinite(float(c)) for c in self.target_pos):
                raise ValueError("target_pos must be a finite (x, y) pair")

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "mode": self.mode,
            "intent": self.intent,
            "escalation": self.escalation.name,
            "stance": {k: round(float(self.stance[k]), 4) for k in STANCE_KEYS},
            "target_id": self.target_id,
            "target_pos": [round(float(c), 3) for c in self.target_pos] if self.target_pos is not None else None,
        }
        if not self.game_action.is_none:
            # only non-trivial commands are serialised, so WP1-WP2.6 packets stay byte-identical
            out["game_action"] = self.game_action.to_dict()
        out["say"] = self.say
        out["issued_tick"] = self.issued_tick
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IntentPacket":
        target_pos = data.get("target_pos")
        return cls(
            mode=data["mode"],
            intent=data["intent"],
            escalation=EscalationStage[data["escalation"]],
            stance=normalize_stance(data["stance"]),
            target_id=data.get("target_id"),
            target_pos=(float(target_pos[0]), float(target_pos[1])) if target_pos is not None else None,
            say=data.get("say"),
            issued_tick=int(data["issued_tick"]),
            game_action=GameAction.from_any(data.get("game_action")),
        )


@dataclass(frozen=True)
class InterruptEvent:
    """System 1 -> bus -> System 2 upward interrupt."""

    event_type: str
    source_id: Optional[str]
    tick: int
    urgency: float


@dataclass(frozen=True)
class BroadcastSignal:
    """Tier-2 crowd contagion signal."""

    emitter_id: str
    event_type: str
    origin_pos: Vec2
    urgency: float
    tick: int


@dataclass(frozen=True)
class MotorAction:
    """System-1 per-tick output."""

    vx: float
    vy: float
    facing_rad: float
    misc_action: MiscAction = "none"
    interrupt_triggered: Optional[InterruptEvent] = None

    def __post_init__(self) -> None:
        if self.misc_action not in MISC_ACTIONS:
            raise ValueError(f"unknown misc_action {self.misc_action!r}")
        for name in ("vx", "vy", "facing_rad"):
            if not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"MotorAction.{name} must be finite")


# --------------------------------------------------------------------------
# WP2.6 living world: legal intents, world beats, activity spots, routines
# --------------------------------------------------------------------------
#: Routine motor / agenda intents (WP2.6).  ``retreat_home`` and ``change_agenda`` mutate the NPC's
#: live routine; ``travel_to_spot`` / ``perform_activity`` re-affirm it.
ROUTINE_INTENTS: tuple[str, ...] = ("travel_to_spot", "perform_activity", "retreat_home", "change_agenda")
AGENDA_MUTATING_INTENTS: frozenset[str] = frozenset({"retreat_home", "change_agenda"})
#: Every affordance ``action_type`` the engine can emit (combat / crisis / social + WP2.6 routine).
LEGAL_INTENTS: tuple[str, ...] = (
    "hold_position", "observe", "look_around", "turn_to_face", "greet", "converse", "warn", "confront", "approach",
    "back_away", "stand_down", "comply_move", "flee", "seek_cover", "call_guards", "lock_stall", "tend_stall",
    "pick_up_item", "investigate_lkp",
) + ROUTINE_INTENTS
WORLD_BEATS: tuple[str, ...] = ("calm", "rain", "dusk_curfew", "police_cordon", "strike_march")
ACTIVITY_TYPES: tuple[str, ...] = (
    "home_doorway", "porch_bench", "corner_shop", "shoreline_spot", "shade_shelter", "drink_kiosk", "bus_stop",
    "stall_queue", "dock_lookout", "hearth_table", "picket_line", "checkpoint_bench",
)
#: Activity types that count as an NPC's "home" anchor for ``retreat_home``.
HOME_ACTIVITY_TYPES: tuple[str, ...] = ("home_doorway", "hearth_table", "checkpoint_bench")


@dataclass(frozen=True)
class ActivitySpot:
    """A semantic place where an everyday activity happens (static, public geography)."""

    spot_id: str
    activity_type: str
    pos: Vec2
    capacity: int = 2
    sheltered: bool = False
    social_density: float = 0.5
    allowed_roles: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.activity_type not in ACTIVITY_TYPES:
            raise ValueError(f"unknown activity_type {self.activity_type!r}")
        if self.capacity < 1:
            raise ValueError("spot capacity must be >= 1")
        if not (0.0 <= self.social_density <= 1.0):
            raise ValueError("social_density outside [0, 1]")
        if len(self.pos) != 2 or not all(math.isfinite(float(c)) for c in self.pos):
            raise ValueError("spot pos must be a finite (x, y) pair")

    def allows(self, role: str) -> bool:
        return not self.allowed_roles or role in self.allowed_roles


@dataclass(frozen=True)
class RoutineStop:
    """One stop of a self-directed everyday routine."""

    activity_type: str
    purpose: str
    dwell_s: float = 12.0
    retreat_on_beats: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.activity_type not in ACTIVITY_TYPES:
            raise ValueError(f"unknown activity_type {self.activity_type!r}")
        if not self.purpose.strip():
            raise ValueError("routine stop needs a purpose")
        if not (self.dwell_s > 0.0 and math.isfinite(self.dwell_s)):
            raise ValueError("dwell_s must be positive")
        for b in self.retreat_on_beats:
            if b not in WORLD_BEATS:
                raise ValueError(f"unknown world beat {b!r}")


# --------------------------------------------------------------------------
# Static NPC configuration
# --------------------------------------------------------------------------
TRAIT_NAMES: tuple[str, ...] = ("bravery", "irritability", "curiosity", "caution", "loyalty")


@dataclass(frozen=True)
class PersonaVector:
    """Continuous persona traits consumed by System 1 (and by Tier-2 NPCs).

    The first four fields are the WP1 persona (used verbatim in the System-2
    private tail).  WP2 adds the human-prior traits ``irritability``,
    ``curiosity``, ``caution`` and ``loyalty``; together with ``bravery`` they
    form the 5-dim conditioning vector returned by :meth:`traits`.
    """

    bravery: float = 0.5
    vigilance: float = 0.5
    sociability: float = 0.5
    talkativeness: float = 0.5
    irritability: float = 0.5
    curiosity: float = 0.5
    caution: float = 0.5
    loyalty: float = 0.5
    #: WP2.6 embodied movement: 0 slow / frail / unhurried -> 1 brisk / hurried.
    pace: float = 0.5
    #: WP2.6: 0 straight to the destination -> 1 pauses, scans the surroundings, dwells longer.
    linger: float = 0.5

    def __post_init__(self) -> None:
        for name in ("bravery", "vigilance", "sociability", "talkativeness", "irritability", "curiosity",
                     "caution", "loyalty", "pace", "linger"):
            value = getattr(self, name)
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"persona {name}={value} outside [0, 1]")

    def as_tuple(self) -> tuple[float, float, float, float]:
        return (self.bravery, self.vigilance, self.sociability, self.talkativeness)

    def traits(self) -> tuple[float, float, float, float, float]:
        """``[bravery, irritability, curiosity, caution, loyalty]`` (WP2 conditioning order)."""
        return (self.bravery, self.irritability, self.curiosity, self.caution, self.loyalty)

    def motion(self) -> tuple[float, float]:
        """``(pace, linger)`` - the WP2.6 embodied-movement traits."""
        return (self.pace, self.linger)

    def full(self) -> tuple[float, ...]:
        """Every persona value in declaration order (the 4-/5-value helpers above stay unchanged)."""
        return (self.bravery, self.vigilance, self.sociability, self.talkativeness, self.irritability,
                self.curiosity, self.caution, self.loyalty, self.pace, self.linger)


@dataclass(frozen=True)
class HabitSpec:
    """A personal habit (Tier-1 salience) with an anchor in space."""

    habit_id: str
    weight: float
    anchor_pos: Vec2
    anchor_facing: Optional[float] = None
    wander_radius: float = 0.0


@dataclass(frozen=True)
class NPCProfile:
    """Static, non-secret configuration of one NPC."""

    npc_id: str
    archetype: Archetype
    persona: PersonaVector
    home_pos: Vec2
    home_facing: float
    habits: tuple[HabitSpec, ...] = ()
    stall_id: Optional[str] = None
    stall_front: Optional[Vec2] = None
    landmarks: tuple[tuple[str, Vec2], ...] = ()

    def landmark(self, name: str) -> Optional[Vec2]:
        for key, pos in self.landmarks:
            if key == name:
                return pos
        return None


@dataclass(frozen=True)
class PromptBlocks:
    """Four cache-aligned System-2 prompt segments (strict order)."""

    L0_global: str
    L1_shared_scene: str
    L2_archetype: str
    L3_private_tail: str

    def ordered(self) -> tuple[str, str, str, str]:
        return (self.L0_global, self.L1_shared_scene, self.L2_archetype, self.L3_private_tail)

    def full_prompt(self) -> str:
        return "".join(self.ordered())

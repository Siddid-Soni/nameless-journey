"""Engine-enforced mind state: the structural fixes for Deficits 2, 3, 4, 5 and 7.

* :class:`PrivateBeliefStore`  - Deficit 3, epistemic boundaries.
* :class:`SalienceArbiter`     - Deficit 2, anti-obsession priority stack.
* :class:`AffordanceFilter`    - Deficit 4, causal speech-to-world binding.
* :class:`BehavioralMemoryGraph` / :class:`SceneBarkLedger`
                               - Deficits 5 & 7, behavioral memory and bark discipline
                                 (WP2.5: canon-seeded named ties that decay toward a baseline).
* :class:`InternalState`       - WP2.5b transient, target-agnostic ``stress`` / ``patience``.
* :func:`get_within_earshot`   - WP2.5b audience awareness derived strictly from private beliefs.
* :class:`RoutineScheduler`    - WP2.6 deterministic self-directed everyday routines (travel -> dwell ->
                                 next stop), world-beat re-scoring and causal agenda mutation.
* WP2.6b: 3-tier lived player memory on :class:`BehavioralMemoryGraph` (capped hot dossier + unbounded cold
  archive with keyword recall; public reputation lives on the World), the :data:`GAME_ACTION_GROUPS`
  catalog, :meth:`AffordanceFilter.legal_game_actions` and the engine-side
  :func:`validate_and_apply_game_action` (anti prompt-injection: unearned or illegal commands never execute).
"""
from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence

import numpy as np

from .types import (
    DT,
    GAME_ACTION_CMDS,
    HOME_ACTIVITY_TYPES,
    TRADE_PRICE_BOUNDS,
    TICK_HZ,
    WORLD_BEATS,
    ActivitySpot,
    Affordance,
    Archetype,
    BroadcastSignal,
    EpisodicMemory,
    EscalationStage,
    GameAction,
    IntentPacket,
    LKPState,
    NPCProfile,
    PerceptEvent,
    PersonaVector,
    RelationshipState,
    RoutineStop,
    SalienceTier,
    SensoryChannel,
    Vec2,
    clamp,
    seconds_to_ticks,
    v_add,
    v_dist,
    v_from_angle,
    v_norm,
    v_perp,
    v_round,
    v_scale,
    v_sub,
    v_angle,
)

if TYPE_CHECKING:  # pragma: no cover - imported for type hints only
    from .world import NavGrid, World

HOSTILE_ACTIONS: frozenset[str] = frozenset({"attack", "draw_weapon", "threaten"})
CRIME_ACTIONS: frozenset[str] = frozenset({"steal", "attack", "draw_weapon", "threaten"})
CRIME_WINDOW_TICKS = seconds_to_ticks(20.0)
LOUD_WINDOW_TICKS = seconds_to_ticks(8.0)
UTTERANCE_WINDOW_TICKS = seconds_to_ticks(5.0)


FAMILIAR_ARCHETYPES: frozenset[str] = frozenset({"guard", "merchant", "civilian"})


def _hostile_signals(archetype: str, armed: bool, action: str) -> bool:
    """Armed guards are normal; violence or threats from anyone, or arms on non-guards, are hostile."""
    if action in ("attack", "threaten"):
        return True
    if archetype == "guard":
        return False
    return armed or action == "draw_weapon"


def is_hostile(entity: "EntityBelief") -> bool:
    return _hostile_signals(entity.archetype, entity.armed, entity.action)


def visual_threat(payload: Mapping[str, Any]) -> float:
    """Threat weight of a visual percept, from what was actually discernible."""
    action = str(payload.get("action", "unknown"))
    archetype = str(payload.get("archetype", "unknown"))
    if _hostile_signals(archetype, bool(payload.get("armed")), action):
        return 1.0
    if payload.get("carrying_stolen") or action == "steal":
        return 0.9
    if archetype in FAMILIAR_ARCHETYPES:
        return 0.1
    vel = payload.get("velocity", (0.0, 0.0))
    if math.hypot(vel[0], vel[1]) > 2.8:
        return 0.45
    return 0.2


# ==========================================================================
# Belief records (immutable so views can share them safely)
# ==========================================================================
@dataclass(frozen=True)
class EntityBelief:
    entity_id: str
    archetype: str
    position: Vec2
    velocity: Vec2
    last_seen_tick: int
    detection: float
    confirmed: bool
    armed: bool
    carrying_stolen: bool
    action: str
    posture: str
    distance: float
    seen_carrying_stolen_tick: Optional[int] = None
    seen_armed_tick: Optional[int] = None


@dataclass(frozen=True)
class RumorBelief:
    source_id: Optional[str]
    subject_id: str
    content: str
    position: Vec2
    report_tick: int
    heard_tick: int
    credibility: float


@dataclass(frozen=True)
class CrimeBelief:
    subject_id: str
    crime: str
    position: Vec2
    tick: int
    witnessed_directly: bool


@dataclass(frozen=True)
class HazardBelief:
    hazard_id: str
    position: Vec2
    radius: float
    first_tick: int
    last_tick: int
    contained: bool = False


@dataclass(frozen=True)
class SoundBelief:
    channel: SensoryChannel
    kind: str
    position: Vec2
    tick: int
    source_id: Optional[str]
    detail: str = ""


@dataclass(frozen=True)
class UtteranceBelief:
    speaker_id: Optional[str]
    text: str
    tags: tuple[tuple[str, Any], ...]
    addressed_to_me: bool
    tick: int
    position: Vec2
    speaker_role: str
    loud: bool

    def tag(self, name: str, default: Any = None) -> Any:
        for key, value in self.tags:
            if key == name:
                return value
        return default


@dataclass(frozen=True)
class ItemBelief:
    item_id: str
    position: Vec2
    stolen: bool
    owner: Optional[str]
    tick: int
    on_ground: bool


@dataclass(frozen=True)
class AnomalyBelief:
    kind: str
    position: Vec2
    tick: int
    detail: tuple[tuple[str, Any], ...]


@dataclass(frozen=True)
class AttackBelief:
    attacker_id: str
    tick: int
    vector: Vec2
    position: Vec2


@dataclass(frozen=True)
class BeliefDelta:
    new_entities: tuple[str, ...]
    new_crimes: tuple[CrimeBelief, ...]
    new_rumors: tuple[RumorBelief, ...]
    new_hazards: tuple[str, ...]
    attacked: Optional[AttackBelief]
    utterances: tuple[UtteranceBelief, ...]
    loud_sounds: int
    suspicion_spike: bool

    @property
    def significant(self) -> bool:
        return bool(self.new_crimes or self.new_rumors or self.new_hazards or self.attacked is not None
                    or any(u.addressed_to_me for u in self.utterances) or self.suspicion_spike
                    or self.loud_sounds)


@dataclass(frozen=True)
class BeliefView:
    """Read-only snapshot of a single NPC's private beliefs."""

    owner_id: str
    tick: int
    entities: Mapping[str, EntityBelief]
    visible_now: tuple[str, ...]
    suspicion: Mapping[str, float]
    lkps: Mapping[str, LKPState]
    lkp_phases: Mapping[str, str]
    hazards: Mapping[str, HazardBelief]
    rumors: tuple[RumorBelief, ...]
    crimes: tuple[CrimeBelief, ...]
    sounds: tuple[SoundBelief, ...]
    utterances: tuple[UtteranceBelief, ...]
    items: Mapping[str, ItemBelief]
    anomalies: tuple[AnomalyBelief, ...]
    attacked: Optional[AttackBelief]

    def recent_crimes(self, within_ticks: int = CRIME_WINDOW_TICKS) -> tuple[CrimeBelief, ...]:
        return tuple(c for c in self.crimes if self.tick - c.tick <= within_ticks)

    def recently_seen(self, within_ticks: int = 15) -> tuple[str, ...]:
        return tuple(eid for eid, e in self.entities.items() if self.tick - e.last_seen_tick <= within_ticks)

    def most_suspicious_visible(self) -> Optional[str]:
        best, best_s = None, -1.0
        for eid in self.visible_now:
            s = self.suspicion.get(eid, 0.0)
            if s > best_s:
                best, best_s = eid, s
        return best

    def entity_pos(self, entity_id: str) -> Optional[Vec2]:
        e = self.entities.get(entity_id)
        return e.position if e is not None else None


# ==========================================================================
# PrivateBeliefStore - Deficit 3
# ==========================================================================
class PrivateBeliefStore:
    """Per-NPC isolated belief state fed *only* by :class:`PerceptEvent` objects.

    The store holds no reference to the world and exposes no way to obtain
    one; ``__slots__`` forbids attaching one later.  Every fact is tagged with
    provenance so audits can prove where it came from.
    """

    __slots__ = (
        "owner_id", "archetype", "_rng", "_search_range", "_alert_range", "_entities", "_visible_now",
        "_suspicion", "_lkps", "_lkp_durations", "_hazards", "_rumors", "_crimes", "_crime_keys", "_sounds",
        "_utterances", "_items", "_anomalies", "_attacked", "_provenance", "_last_tick", "_archived_lkps",
    )

    def __init__(self, owner_id: str, archetype: Archetype, rng: np.random.Generator,
                 search_s: tuple[float, float] = (8.0, 15.0), alert_s: tuple[float, float] = (20.0, 40.0)) -> None:
        self.owner_id = owner_id
        self.archetype = archetype
        self._rng = rng
        self._search_range = search_s
        self._alert_range = alert_s
        self._entities: dict[str, EntityBelief] = {}
        self._visible_now: list[str] = []
        self._suspicion: dict[str, float] = {}
        self._lkps: dict[str, LKPState] = {}
        self._lkp_durations: dict[str, tuple[int, int]] = {}
        self._hazards: dict[str, HazardBelief] = {}
        self._rumors: list[RumorBelief] = []
        self._crimes: list[CrimeBelief] = []
        self._crime_keys: set[tuple[Any, ...]] = set()
        self._sounds: list[SoundBelief] = []
        self._utterances: list[UtteranceBelief] = []
        self._items: dict[str, ItemBelief] = {}
        self._anomalies: list[AnomalyBelief] = []
        self._attacked: Optional[AttackBelief] = None
        self._provenance: dict[str, list[tuple[int, str]]] = {}
        self._last_tick = -1
        self._archived_lkps: list[LKPState] = []

    # ------------------------------------------------------------ internals
    def _note(self, entity_id: Optional[str], tick: int, channel: SensoryChannel) -> None:
        if entity_id is None:
            return
        log = self._provenance.setdefault(entity_id, [])
        if not log or log[-1] != (tick, channel.value):
            log.append((tick, channel.value))

    def _durations(self, entity_id: str) -> tuple[int, int]:
        dur = self._lkp_durations.get(entity_id)
        if dur is None:
            search = seconds_to_ticks(float(self._rng.uniform(*self._search_range)))
            alert = seconds_to_ticks(float(self._rng.uniform(*self._alert_range)))
            dur = (search, alert)
            self._lkp_durations[entity_id] = dur
        return dur

    def _refresh_lkp(self, entity_id: str, pos: Vec2, seen_tick: int, confidence: float) -> None:
        existing = self._lkps.get(entity_id)
        if existing is not None and existing.last_seen_tick > seen_tick:
            return
        search, alert = self._durations(entity_id)
        self._lkps[entity_id] = LKPState(entity_id, (float(pos[0]), float(pos[1])), int(seen_tick),
                                         int(seen_tick + search), int(seen_tick + search + alert),
                                         clamp(confidence, 0.0, 1.0))

    def _add_crime(self, crime: CrimeBelief, key: tuple[Any, ...], out: list[CrimeBelief]) -> None:
        if key in self._crime_keys:
            return
        self._crime_keys.add(key)
        self._crimes.append(crime)
        out.append(crime)

    # --------------------------------------------------------------- ingest
    def ingest(self, percepts: Sequence[PerceptEvent], tick: int) -> BeliefDelta:
        """Fold this tick's percepts into the store.  The *only* write path."""
        new_entities: list[str] = []
        new_crimes: list[CrimeBelief] = []
        new_rumors: list[RumorBelief] = []
        new_hazards: list[str] = []
        utterances: list[UtteranceBelief] = []
        attacked: Optional[AttackBelief] = None
        loud = 0
        spike = False
        self._visible_now = []
        for p in percepts:
            if not isinstance(p, PerceptEvent):
                raise TypeError("PrivateBeliefStore only accepts PerceptEvent objects")
            if p.tick != tick:
                raise ValueError(f"percept tick {p.tick} != ingest tick {tick}")
            pl = p.payload
            ch = p.channel
            if ch is SensoryChannel.DIRECT_VISUAL:
                kind = pl.get("kind")
                if kind == "attacked":
                    att = str(pl["attacker"])
                    vec = tuple(pl.get("vector", (0.0, 0.0)))
                    attacked = AttackBelief(att, tick, (float(vec[0]), float(vec[1])), p.position)
                    self._attacked = attacked
                    prev = self._entities.get(att)
                    self._entities[att] = EntityBelief(
                        att, str(pl.get("archetype", prev.archetype if prev else "unknown")), p.position,
                        prev.velocity if prev else (0.0, 0.0), tick, 1.0, True, True,
                        prev.carrying_stolen if prev else False, "attack", "none", float(pl.get("distance", 0.0)),
                        prev.seen_carrying_stolen_tick if prev else None, tick)
                    if prev is None:
                        new_entities.append(att)
                    if att not in self._visible_now:
                        self._visible_now.append(att)
                    self._suspicion[att] = 1.0
                    self._add_crime(CrimeBelief(att, "attack", p.position, tick, True),
                                    (att, "attack", pl.get("attack_tick")), new_crimes)
                    self._refresh_lkp(att, p.position, tick, 1.0)
                    self._note(att, tick, ch)
                    continue
                eid = p.source_id
                if eid is None:
                    continue
                prev = self._entities.get(eid)
                det = float(pl.get("detection", 0.0))
                archetype = str(pl.get("archetype", "unknown"))
                if archetype == "unknown" and prev is not None:
                    archetype = prev.archetype
                armed = bool(pl["armed"]) if "armed" in pl else (prev.armed if prev else False)
                carrying = bool(pl["carrying_stolen"]) if "carrying_stolen" in pl else \
                    (prev.carrying_stolen if prev else False)
                carry_tick = tick if pl.get("carrying_stolen") else (prev.seen_carrying_stolen_tick if prev else None)
                armed_tick = tick if pl.get("armed") else (prev.seen_armed_tick if prev else None)
                vel = tuple(pl.get("velocity", (0.0, 0.0)))
                action = str(pl.get("action", "unknown"))
                self._entities[eid] = EntityBelief(
                    eid, archetype, p.position, (float(vel[0]), float(vel[1])), tick, det, bool(pl.get("confirmed")),
                    armed, carrying, action, str(pl.get("posture", "none")), float(pl.get("distance", 0.0)),
                    carry_tick, armed_tick)
                if prev is None:
                    new_entities.append(eid)
                self._visible_now.append(eid)
                old = self._suspicion.get(eid, 0.0)
                s = det * visual_threat(pl)
                if s > old:
                    self._suspicion[eid] = s
                if s >= 0.5 > old:
                    spike = True
                crime = action in CRIME_ACTIONS and det >= 0.35
                if crime:
                    self._add_crime(CrimeBelief(eid, action, p.position, tick, True),
                                    (eid, action, pl.get("action_tick")), new_crimes)
                if self._suspicion.get(eid, 0.0) >= 0.3 or eid in self._lkps or crime:
                    self._refresh_lkp(eid, p.position, tick, det)
                self._note(eid, tick, ch)
            elif ch in (SensoryChannel.AUDIO_LOUD, SensoryChannel.AUDIO_SUBTLE):
                kind = str(pl.get("kind", "sound"))
                self._sounds.append(SoundBelief(ch, kind, p.position, tick, p.source_id,
                                                str(pl.get("kind_detail", ""))))
                if ch is SensoryChannel.AUDIO_LOUD:
                    loud += 1
                if kind in ("speech", "shout") and "text" in pl:
                    tags = tuple(sorted((str(k), v) for k, v in dict(pl.get("tags", {})).items()))
                    u = UtteranceBelief(p.source_id, str(pl["text"]), tags,
                                        pl.get("addressed_to") == self.owner_id, tick, p.position,
                                        str(pl.get("speaker_role", "unknown")), kind == "shout")
                    self._utterances.append(u)
                    utterances.append(u)
                self._note(p.source_id, tick, ch)
            elif ch is SensoryChannel.WITNESS_REPORT:
                subj = str(pl["subject_id"])
                cred = float(pl.get("credibility", 0.5))
                report_tick = int(pl.get("lkp_tick", tick))
                crime = str(pl.get("crime", "unknown"))
                rumor = RumorBelief(p.source_id, subj, crime, p.position, report_tick, tick, cred)
                duplicate = any(r.source_id == rumor.source_id and r.subject_id == subj and
                                r.report_tick == report_tick for r in self._rumors)
                if not duplicate:
                    self._rumors.append(rumor)
                    new_rumors.append(rumor)
                self._add_crime(CrimeBelief(subj, crime, p.position, tick, False),
                                (subj, crime, "report", p.source_id, report_tick), new_crimes)
                existing = self._lkps.get(subj)
                if existing is None or existing.last_seen_tick < report_tick:
                    self._refresh_lkp(subj, p.position, report_tick, cred * 0.8)
                self._suspicion[subj] = max(self._suspicion.get(subj, 0.0), 0.6 + 0.3 * cred)
                self._note(subj, tick, ch)
                self._note(p.source_id, tick, ch)
            elif ch is SensoryChannel.ENV_ANOMALY:
                kind = str(pl.get("kind", "anomaly"))
                if kind == "hazard":
                    hid = str(pl["hazard_id"])
                    prev_h = self._hazards.get(hid)
                    self._hazards[hid] = HazardBelief(hid, p.position, float(pl.get("radius", 1.0)),
                                                      prev_h.first_tick if prev_h else tick, tick,
                                                      bool(pl.get("contained", False)))
                    if prev_h is None and not pl.get("contained", False):
                        new_hazards.append(hid)
                    continue
                if kind == "hazard_extinguished":
                    self._hazards.pop(str(pl.get("hazard_id")), None)
                elif kind == "dropped_item":
                    iid = str(pl["item_id"])
                    self._items[iid] = ItemBelief(iid, p.position, bool(pl.get("stolen")), pl.get("owner"),
                                                  tick, True)
                elif kind == "item_picked_up":
                    iid = str(pl["item_id"])
                    prev_i = self._items.get(iid)
                    if prev_i is not None:
                        self._items[iid] = replace(prev_i, on_ground=False, tick=tick)
                detail = tuple(sorted((str(k), v) for k, v in pl.items() if k not in ("kind", "distance")
                                      and isinstance(v, (str, int, float, bool, type(None)))))
                self._anomalies.append(AnomalyBelief(kind, p.position, tick, detail))
                self._note(p.source_id, tick, ch)
        self._last_tick = tick
        return BeliefDelta(tuple(new_entities), tuple(new_crimes), tuple(new_rumors), tuple(new_hazards),
                           attacked, tuple(utterances), loud, spike)

    # --------------------------------------------------------------- decay
    def update(self, tick: int) -> None:
        """Decay suspicion, advance LKP phases and forget stale transient facts."""
        visible = set(self._visible_now)
        for eid in list(self._suspicion):
            if eid in visible:
                continue
            s = self._suspicion[eid] - 0.05 * DT
            if s <= 0.0:
                del self._suspicion[eid]
            else:
                self._suspicion[eid] = s
        for eid in list(self._lkps):
            lkp = self._lkps[eid]
            if eid not in visible and tick > lkp.alert_decay_until_tick:
                self._archived_lkps.append(self._lkps.pop(eid))
        self._sounds = [s for s in self._sounds if tick - s.tick <= 90]
        self._utterances = [u for u in self._utterances if tick - u.tick <= UTTERANCE_WINDOW_TICKS]
        self._anomalies = [a for a in self._anomalies if tick - a.tick <= 300]
        self._rumors = [r for r in self._rumors if tick - r.heard_tick <= CRIME_WINDOW_TICKS * 3]
        self._crimes = [c for c in self._crimes if tick - c.tick <= CRIME_WINDOW_TICKS * 6]
        for hid in list(self._hazards):
            if tick - self._hazards[hid].last_tick > seconds_to_ticks(20.0):
                del self._hazards[hid]

    # ---------------------------------------------------------------- reads
    def lkp_phase(self, entity_id: str, tick: int) -> str:
        if entity_id in self._visible_now and self._last_tick == tick:
            return "tracking"
        lkp = self._lkps.get(entity_id)
        if lkp is None:
            return "baseline"
        return lkp.phase(tick)

    def archived_lkps(self) -> tuple[LKPState, ...]:
        return tuple(self._archived_lkps)

    def knows_about(self, entity_id: str) -> bool:
        return entity_id in self._provenance

    def within_earshot(self, tick: int, radius: Optional[float] = None) -> tuple[str, ...]:
        """Entities this NPC currently perceives within visual / shout range (see :func:`get_within_earshot`)."""
        return get_within_earshot(self.view(tick), tick, EARSHOT_RADIUS_M if radius is None else radius)

    def provenance(self, entity_id: str) -> tuple[tuple[int, str], ...]:
        return tuple(self._provenance.get(entity_id, ()))

    def view(self, tick: int) -> BeliefView:
        lkps = {eid: replace(l, confidence=self._lkp_conf(l, tick)) for eid, l in self._lkps.items()}
        return BeliefView(
            owner_id=self.owner_id,
            tick=tick,
            entities=MappingProxyType(dict(self._entities)),
            visible_now=tuple(self._visible_now),
            suspicion=MappingProxyType(dict(self._suspicion)),
            lkps=MappingProxyType(lkps),
            lkp_phases=MappingProxyType({eid: self.lkp_phase(eid, tick) for eid in self._lkps}),
            hazards=MappingProxyType(dict(self._hazards)),
            rumors=tuple(self._rumors),
            crimes=tuple(self._crimes),
            sounds=tuple(self._sounds),
            utterances=tuple(self._utterances),
            items=MappingProxyType(dict(self._items)),
            anomalies=tuple(self._anomalies),
            attacked=self._attacked,
        )

    @staticmethod
    def _lkp_conf(lkp: LKPState, tick: int) -> float:
        span = max(1, lkp.alert_decay_until_tick - lkp.last_seen_tick)
        return clamp(lkp.confidence * (1.0 - max(0, tick - lkp.last_seen_tick) / span), 0.0, 1.0)

    def fingerprint(self) -> str:
        """Deterministic digest of all stored beliefs (used by isolation tests)."""
        parts = [
            repr(sorted(self._entities.items())),
            repr(sorted(self._suspicion.items())),
            repr(sorted((k, (v.last_known_pos, v.last_seen_tick)) for k, v in self._lkps.items())),
            repr(sorted(self._hazards.items())),
            repr(self._rumors), repr(self._crimes), repr(sorted(self._items.items())),
            repr(self._attacked), repr(sorted(self._provenance.items())),
        ]
        return hashlib.sha256("|".join(parts).encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# Audience awareness (WP2.5b)
# --------------------------------------------------------------------------
EARSHOT_RADIUS_M = 10.0
EARSHOT_SEEN_TICKS = 6          # "currently perceived": seen within the last 200 ms
EARSHOT_HEARD_TICKS = seconds_to_ticks(2.0)


def get_within_earshot(view: BeliefView, tick: int, radius: float = EARSHOT_RADIUS_M) -> tuple[str, ...]:
    """Who could overhear this NPC right now - derived ONLY from its private belief view.

    An entity counts when it is (a) currently seen (last ``EARSHOT_SEEN_TICKS`` ticks) at a believed
    distance ``<= radius``, or (b) was itself heard speaking / shouting within the last 2 s (if I can
    hear you, you can hear me).  Occluded or never-perceived entities are absent from the view, so
    they can never appear here, regardless of where they really are.
    """
    out: set[str] = set()
    for eid, e in view.entities.items():
        if eid == view.owner_id:
            continue
        if tick - e.last_seen_tick <= EARSHOT_SEEN_TICKS and e.distance <= radius:
            out.add(eid)
    for u in view.utterances:
        if u.speaker_id is not None and u.speaker_id != view.owner_id and tick - u.tick <= EARSHOT_HEARD_TICKS:
            out.add(u.speaker_id)
    return tuple(sorted(out))


# --------------------------------------------------------------------------
# Transient internal state (WP2.5b)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class InternalStateView:
    """Read-only snapshot of an NPC's transient, target-agnostic arousal."""

    stress: float = 0.0
    patience: float = 1.0
    last_spike_tick: int = -10 ** 6
    last_spike_kind: str = ""

    def to_line(self) -> str:
        return f"stress={self.stress:.2f}, patience={self.patience:.2f}"


CALM_INTERNAL = InternalStateView()

#: (d_stress, d_patience) per stimulus before persona scaling.
STRESS_EVENTS: Mapping[str, tuple[float, float]] = MappingProxyType({
    "attacked": (0.6, -0.30),
    "attack_seen": (0.35, -0.10),
    "weapon_drawn": (0.35, -0.15),
    "threatened": (0.30, -0.15),
    "theft_witnessed": (0.25, -0.05),
    "theft_reported": (0.12, -0.02),
    "hazard": (0.30, -0.05),
    "alarm_shout": (0.18, -0.03),
    "shout": (0.08, 0.0),
    "pestered": (0.03, -0.10),
    "accused": (0.14, -0.10),
})


class InternalState:
    """Per-NPC transient ``stress`` / ``patience`` (both in ``[0, 1]``).

    High-salience stimuli (ambush, weapon drawn, theft, alarm shouts, hazards) spike ``stress`` and
    drain ``patience``; repeated low-salience pestering drains ``patience`` progressively.  After a
    2 s grace period of calm, ``stress`` decays exponentially (tau 12 s: a full spike fades below
    0.1 after ~25-30 s) and ``patience`` recovers toward 1 (tau 15 s).  Because the state is NOT
    keyed by entity, a crisis bleeds into how the NPC treats an unrelated third party 10-20 s later.

    Inputs are only the NPC's own percepts and belief delta (no world access).
    """

    STRESS_TAU_S = 12.0
    PATIENCE_TAU_S = 15.0
    CALM_GRACE_TICKS = seconds_to_ticks(2.0)
    PESTER_WINDOW_TICKS = seconds_to_ticks(12.0)

    def __init__(self, owner_id: str, persona: Optional[PersonaVector] = None) -> None:
        self.owner_id = owner_id
        p = persona or PersonaVector()
        self.set_persona(p)
        self.stress = 0.0
        self.patience = 1.0
        self.last_spike_tick = -10 ** 6
        self.last_spike_kind = ""
        self._last_tick: Optional[int] = None
        self._pester_ticks: list[int] = []
        self._seen_keys: set[tuple[Any, ...]] = set()
        self.history: list[tuple[int, str, float, float]] = []

    def set_persona(self, p: PersonaVector) -> None:
        self._stress_gain = clamp(1.15 - 0.5 * p.bravery + 0.3 * p.caution, 0.4, 1.4)
        self._patience_gain = clamp(0.7 + 0.6 * p.irritability, 0.5, 1.4)

    def _spike(self, kind: str, tick: int, scale: float = 1.0) -> None:
        ds, dp = STRESS_EVENTS[kind]
        # repeated pestering escalates the patience drain (capped at 2x) but only nudges stress
        s_scale = 1.0 if kind == "pestered" else scale
        p_scale = min(scale, 2.0) if kind == "pestered" else scale
        self.stress = clamp(self.stress + ds * self._stress_gain * s_scale, 0.0, 1.0)
        self.patience = clamp(self.patience + dp * self._patience_gain * p_scale, 0.0, 1.0)
        self.last_spike_tick = tick
        self.last_spike_kind = kind
        self.history.append((tick, kind, round(self.stress, 4), round(self.patience, 4)))

    def _once(self, key: tuple[Any, ...]) -> bool:
        if key in self._seen_keys:
            return False
        self._seen_keys.add(key)
        return True

    def _decay(self, tick: int) -> None:
        if self._last_tick is None:
            self._last_tick = tick
            return
        elapsed = max(0, tick - self._last_tick)
        self._last_tick = tick
        if elapsed == 0 or tick - self.last_spike_tick <= self.CALM_GRACE_TICKS:
            return
        dt = elapsed / TICK_HZ
        self.stress *= math.exp(-dt / self.STRESS_TAU_S)
        if self.stress < 1e-4:
            self.stress = 0.0
        self.patience = 1.0 - (1.0 - self.patience) * math.exp(-dt / self.PATIENCE_TAU_S)
        if self.patience > 1.0 - 1e-4:
            self.patience = 1.0

    def update(self, percepts: Sequence[PerceptEvent], delta: "BeliefDelta", tick: int) -> list[str]:
        """Fold this tick's own percepts / belief delta into stress and patience."""
        self._decay(tick)
        fired: list[str] = []

        def fire(kind: str, scale: float = 1.0) -> None:
            self._spike(kind, tick, scale)
            fired.append(kind)

        if delta.attacked is not None:
            fire("attacked")
        for c in delta.new_crimes:
            if c.crime == "attack" and (delta.attacked is None or delta.attacked.attacker_id != c.subject_id):
                fire("attack_seen" if c.witnessed_directly else "theft_reported", 1.0)
            elif c.crime == "steal":
                fire("theft_witnessed" if c.witnessed_directly else "theft_reported")
            elif c.crime == "draw_weapon":
                fire("weapon_drawn" if c.witnessed_directly else "theft_reported")
            elif c.crime == "threaten":
                fire("threatened" if c.witnessed_directly else "theft_reported")
        if delta.new_hazards:
            fire("hazard")
        for p in percepts:
            pl = p.payload
            if p.channel not in (SensoryChannel.AUDIO_LOUD, SensoryChannel.AUDIO_SUBTLE):
                continue
            kind = pl.get("kind")
            if kind == "shout" and p.source_id != self.owner_id:
                tags = dict(pl.get("tags", {}))
                if self._once(("shout", p.source_id, tick)):
                    fire("alarm_shout" if tags.get("alarm") else "shout")
            if kind in ("speech", "shout") and pl.get("addressed_to") == self.owner_id:
                tags = dict(pl.get("tags", {}))
                if tags.get("threat"):
                    if self._once(("threat_utt", p.source_id, tick)):
                        fire("threatened")
                    continue
                if tags.get("accuse"):
                    if self._once(("accuse", p.source_id, tick)):
                        fire("accused")
                    continue
                salience = float(tags.get("salience", 0.5))
                if (salience < 0.3 or tags.get("vague")) and self._once(("pester", p.source_id, tick)):
                    self._pester_ticks = [t for t in self._pester_ticks if tick - t <= self.PESTER_WINDOW_TICKS]
                    self._pester_ticks.append(tick)
                    fire("pestered", 1.0 + 0.35 * (len(self._pester_ticks) - 1))
        return fired

    def view(self) -> InternalStateView:
        return InternalStateView(round(self.stress, 4), round(self.patience, 4), self.last_spike_tick,
                                 self.last_spike_kind)


# ==========================================================================
# SalienceArbiter - Deficit 2
# ==========================================================================
@dataclass(frozen=True)
class ActivityCandidate:
    activity_id: str
    tier: SalienceTier
    weight: float
    target_id: Optional[str] = None
    target_pos: Optional[Vec2] = None
    crisis_kind: Optional[str] = None
    anchor_facing: Optional[float] = None
    wander_radius: float = 0.0


@dataclass
class HabitState:
    boredom: float = 0.0
    cooldown_until: int = -1
    active_ticks: int = 0
    completions: int = 0


@dataclass(frozen=True)
class ArbiterDecision:
    activity: ActivityCandidate
    switched: bool
    previous_id: Optional[str]
    tick: int
    aborted_habit: bool
    crisis_present: bool


IDLE_ACTIVITY = ActivityCandidate("idle", SalienceTier.PERSONAL_HABIT, 0.05)


class SalienceArbiter:
    """Strict 4-tier priority stack with boredom decay and crisis hold.

    * A higher tier always pre-empts a lower one on the same tick.
    * Habits and goals accumulate boredom while active and recover while
      inactive; saturated boredom sends the activity into cooldown so no
      static habit can trap the NPC in an obsessive loop.
    * After a crisis ends, habits stay suppressed for ``crisis_hold_s`` so
      intermittent cues cannot cause habit "snaps" mid-crisis.
    """

    def __init__(self, boredom_rate_per_s: float = 0.05, recovery_rate_per_s: float = 0.03,
                 habit_cooldown_s: float = 10.0, hysteresis: float = 0.08, crisis_hold_s: float = 3.0) -> None:
        self.boredom_rate = boredom_rate_per_s
        self.recovery_rate = recovery_rate_per_s
        self.cooldown_ticks = seconds_to_ticks(habit_cooldown_s)
        self.hysteresis = hysteresis
        self.crisis_hold_ticks = seconds_to_ticks(crisis_hold_s)
        self._habits: dict[str, HabitState] = {}
        self._weights: dict[str, float] = {}
        self._current: Optional[ActivityCandidate] = None
        self._last_tick: Optional[int] = None
        self._last_crisis_tick = -10 ** 9
        self.habit_snaps_during_crisis = 0
        self.switch_log: list[tuple[int, str, str, int, int]] = []

    @property
    def current(self) -> Optional[ActivityCandidate]:
        return self._current

    def boredom(self, activity_id: str) -> float:
        hs = self._habits.get(activity_id)
        return hs.boredom if hs else 0.0

    def in_cooldown(self, activity_id: str, tick: int) -> bool:
        hs = self._habits.get(activity_id)
        return hs is not None and tick < hs.cooldown_until

    def _update_boredom(self, tick: int) -> None:
        dt_s = 0.0 if self._last_tick is None else max(0, tick - self._last_tick) * DT
        cur = self._current
        for hid, hs in self._habits.items():
            active = cur is not None and cur.activity_id == hid and cur.tier <= SalienceTier.COMMITTED_GOAL
            if active and cur is not None:
                weight = self._weights.get(hid, cur.weight)
                rate = self.boredom_rate * (1.25 - weight)
                if cur.tier == SalienceTier.COMMITTED_GOAL:
                    rate *= 0.3
                hs.boredom = min(1.0, hs.boredom + rate * dt_s)
                hs.active_ticks += 1
                if hs.boredom >= 1.0:
                    hs.cooldown_until = tick + self.cooldown_ticks
                    hs.boredom = 0.6
                    hs.completions += 1
            else:
                hs.boredom = max(0.0, hs.boredom - self.recovery_rate * dt_s)

    def select(self, candidates: Sequence[ActivityCandidate], tick: int) -> ArbiterDecision:
        self._update_boredom(tick)
        crisis_present = any(c.tier >= SalienceTier.CRISIS_SOCIAL for c in candidates)
        if crisis_present:
            self._last_crisis_tick = tick
        in_hold = (not crisis_present) and (tick - self._last_crisis_tick <= self.crisis_hold_ticks)
        cur = self._current
        best: Optional[ActivityCandidate] = None
        best_key: tuple[int, float, str] = (-1, -math.inf, "")
        for c in candidates:
            score = c.weight
            if c.tier <= SalienceTier.COMMITTED_GOAL:
                hs = self._habits.setdefault(c.activity_id, HabitState())
                self._weights[c.activity_id] = c.weight
                if tick < hs.cooldown_until:
                    continue
                if in_hold and c.tier == SalienceTier.PERSONAL_HABIT:
                    continue
                score = c.weight * (1.0 - hs.boredom)
            if cur is not None and c.activity_id == cur.activity_id:
                score += self.hysteresis
            key = (int(c.tier), score, c.activity_id)
            if key[0] > best_key[0] or (key[0] == best_key[0] and (key[1] > best_key[1] or
                                                                     (key[1] == best_key[1] and key[2] < best_key[2]))):
                best, best_key = c, key
        if best is None:
            best = ActivityCandidate("recover", SalienceTier.COMMITTED_GOAL, 0.1) if in_hold else IDLE_ACTIVITY
        if crisis_present and best.tier == SalienceTier.PERSONAL_HABIT:
            self.habit_snaps_during_crisis += 1
        prev_id = cur.activity_id if cur is not None else None
        switched = prev_id != best.activity_id
        aborted = switched and cur is not None and cur.tier == SalienceTier.PERSONAL_HABIT and \
            best.tier > SalienceTier.PERSONAL_HABIT
        if switched:
            self.switch_log.append((tick, prev_id or "", best.activity_id,
                                    int(cur.tier) if cur is not None else 0, int(best.tier)))
        self._current = best
        self._last_tick = tick
        return ArbiterDecision(best, switched, prev_id, tick, aborted, crisis_present)


GOAL_INTENTS: frozenset[str] = frozenset({
    "confront", "approach", "warn", "back_away", "comply_move", "stand_down", "pick_up_item",
    "investigate_lkp", "seek_cover", "lock_stall", "flee", "call_guards",
})
BROADCAST_KINDS: Mapping[str, str] = MappingProxyType({
    "theft_shout": "theft", "attack_shout": "attack", "panic": "panic", "hazard": "hazard",
    "brawl": "brawl", "threaten_shout": "attack",
})


def derive_activity_candidates(profile: NPCProfile, view: BeliefView, self_pos: Vec2,
                               intent: Optional[IntentPacket], intent_staleness_ms: float,
                               broadcast: Optional[BroadcastSignal], tick: int) -> list[ActivityCandidate]:
    """Turn private beliefs into tiered activity candidates (belief-only input)."""
    arch = profile.archetype
    out: list[ActivityCandidate] = []
    # -- Tier 4: survival -------------------------------------------------
    for hz in view.hazards.values():
        d = v_dist(self_pos, hz.position)
        if hz.contained:
            if d <= hz.radius + 0.8:
                out.append(ActivityCandidate("evade_hazard", SalienceTier.SURVIVAL, 0.5, None, hz.position,
                                             "hazard"))
            continue
        if d <= hz.radius + 2.5:
            out.append(ActivityCandidate("evade_hazard", SalienceTier.SURVIVAL, 1.0 - d / 10.0, None,
                                         hz.position, "hazard"))
        elif d <= hz.radius + 9.0:
            out.append(ActivityCandidate("respond_crisis", SalienceTier.CRISIS_SOCIAL, 0.75, None, hz.position,
                                         "hazard"))
    att = view.attacked
    if att is not None and tick - att.tick <= 45:
        pos = view.entity_pos(att.attacker_id) or att.position
        aid = "defend_self" if arch is Archetype.GUARD else "flee_threat"
        out.append(ActivityCandidate(aid, SalienceTier.SURVIVAL, 0.95, att.attacker_id, pos, "attack"))
    for eid in view.visible_now:
        e = view.entities[eid]
        if not is_hostile(e):
            continue
        d = v_dist(self_pos, e.position)
        if arch is not Archetype.GUARD and d <= 4.0:
            out.append(ActivityCandidate("flee_threat", SalienceTier.SURVIVAL, 0.9 - d * 0.05, eid, e.position,
                                         "attack"))
        elif arch is Archetype.GUARD and d <= 8.0:
            out.append(ActivityCandidate("watch_suspect", SalienceTier.CRISIS_SOCIAL, 0.9, eid, e.position,
                                         "threat"))
    # -- Tier 3: crisis / social -------------------------------------------
    for crime in view.recent_crimes():
        if crime.crime == "attack" and crime.subject_id != (att.attacker_id if att else None):
            kind = "brawl"
        else:
            kind = "theft" if crime.crime == "steal" else "attack"
        lkp = view.lkps.get(crime.subject_id)
        target = lkp.last_known_pos if lkp is not None else crime.position
        weight = 0.88 if crime.witnessed_directly else 0.85
        out.append(ActivityCandidate("respond_crisis", SalienceTier.CRISIS_SOCIAL, weight, crime.subject_id,
                                     target, kind))
    for snd in view.sounds:
        if snd.kind == "attack" and tick - snd.tick <= LOUD_WINDOW_TICKS and v_dist(self_pos, snd.position) <= 10.0:
            out.append(ActivityCandidate("respond_crisis", SalienceTier.CRISIS_SOCIAL, 0.8, None, snd.position,
                                         "brawl"))
            break
    for u in view.utterances:
        if u.loud and u.speaker_role != arch.value and tick - u.tick <= LOUD_WINDOW_TICKS and \
                u.tag("alarm", False):
            out.append(ActivityCandidate("respond_crisis", SalienceTier.CRISIS_SOCIAL, 0.7, None, u.position,
                                         "commotion"))
            break
    if broadcast is not None and broadcast.urgency >= 0.3 and broadcast.emitter_id != profile.npc_id:
        kind = BROADCAST_KINDS.get(broadcast.event_type, "panic")
        out.append(ActivityCandidate("respond_crisis", SalienceTier.CRISIS_SOCIAL, 0.6 + 0.2 * broadcast.urgency,
                                     None, broadcast.origin_pos, kind))
    for eid, phase in view.lkp_phases.items():
        if phase == "active_search" and arch is Archetype.GUARD and view.suspicion.get(eid, 0.0) >= 0.45:
            out.append(ActivityCandidate("investigate_lkp", SalienceTier.CRISIS_SOCIAL, 0.8, eid,
                                         view.lkps[eid].last_known_pos, "search"))
    # Suspicion without hostility pauses routine (head-tracking, cautious buffer) but is not a
    # crisis: it sits at the committed-goal tier so deliberate System-2 decisions can override it.
    for eid in view.visible_now:
        s = view.suspicion.get(eid, 0.0)
        e = view.entities[eid]
        if s >= 0.5 and not is_hostile(e) and v_dist(self_pos, e.position) <= 7.0:
            out.append(ActivityCandidate("watch_suspect", SalienceTier.COMMITTED_GOAL, min(0.9, s), eid,
                                         e.position, "suspect"))
    # -- Tier 2: committed goals -------------------------------------------
    if intent is not None and intent.intent in GOAL_INTENTS and intent_staleness_ms <= 8000.0:
        tier = SalienceTier.CRISIS_SOCIAL if intent.escalation in (
            EscalationStage.WARNING_DEFUSABLE, EscalationStage.ACTIVE_CRISIS) else SalienceTier.COMMITTED_GOAL
        # Civilian/merchant crisis movement is reflexive: direct-perception responses (0.85-0.88)
        # outrank System-2 crisis intents for them; guards follow deliberate System-2 tactics.
        weight = 0.95 if (arch is Archetype.GUARD or tier == SalienceTier.COMMITTED_GOAL) else 0.8
        out.append(ActivityCandidate("intent:" + intent.intent, tier, weight, intent.target_id, intent.target_pos,
                                     "intent"))
    if arch is Archetype.GUARD:
        for eid, phase in view.lkp_phases.items():
            if phase == "elevated_alert":
                out.append(ActivityCandidate("alert_patrol", SalienceTier.COMMITTED_GOAL, 0.55, eid,
                                             profile.home_pos))
                break
    # -- Tier 1: personal habits -------------------------------------------
    for h in profile.habits:
        out.append(ActivityCandidate(h.habit_id, SalienceTier.PERSONAL_HABIT, h.weight, None, h.anchor_pos,
                                     None, h.anchor_facing, h.wander_radius))
    out.append(IDLE_ACTIVITY)
    return out


# ==========================================================================
# RoutineScheduler - WP2.6 living world
# ==========================================================================
ROUTINE_PREFIX = "routine:"
ROUTINE_ARRIVE_M = 0.45
ROUTINE_RESUME_TICKS = seconds_to_ticks(3.0)
ROUTINE_SHAKEN_STRESS = 0.55
#: Default dwell per activity type (seconds, before the ``linger`` scaling).
DEFAULT_DWELL_S: Mapping[str, float] = MappingProxyType({
    "home_doorway": 15.0, "porch_bench": 20.0, "corner_shop": 10.0, "shoreline_spot": 25.0, "shade_shelter": 18.0,
    "drink_kiosk": 8.0, "bus_stop": 12.0, "stall_queue": 10.0, "dock_lookout": 20.0, "hearth_table": 18.0,
    "picket_line": 25.0, "checkpoint_bench": 15.0,
})
BEAT_REASONS: Mapping[str, str] = MappingProxyType({
    "rain": "get out of the rain", "dusk_curfew": "home before the curfew", "police_cordon": "away from the cordon",
    "strike_march": "out of the march's way",
})


def dwell_ticks_for(dwell_s: float, linger: float) -> int:
    """Dwell scaled by ``linger``: 0.5x + linger (0.65x at linger 0.15, 1x at 0.5, 1.4x at 0.9)."""
    return max(1, seconds_to_ticks(dwell_s * (0.5 + clamp(linger, 0.0, 1.0))))


def is_routine_activity(activity_id: str) -> bool:
    return activity_id.startswith(ROUTINE_PREFIX)


def routine_kind(activity_id: str) -> str:
    """``travel`` | ``perform`` | ``retreat`` | ``shelter`` (or ``""`` for non-routine activities)."""
    if not activity_id.startswith(ROUTINE_PREFIX):
        return ""
    return activity_id[len(ROUTINE_PREFIX):].split(":", 1)[0]


@dataclass
class RoutineState:
    """Live, per-NPC everyday agenda (engine-side, deterministic)."""

    npc_id: str
    archetype: Archetype
    stops: tuple[RoutineStop, ...]
    pace: float
    linger: float
    home_spot: Optional[str] = None
    idx: int = 0
    phase: str = "travel"                 # travel | perform | retreat | shelter
    mode: str = "routine"                 # routine | retreat | redirect
    spot_id: Optional[str] = None          # current destination / dwelling spot
    stand_pos: Optional[Vec2] = None
    anchor_facing: Optional[float] = None
    purpose: str = ""
    activity_type: str = ""
    dwell_ticks: int = 0
    dwell_elapsed: int = 0
    retreat_reason: str = ""
    avoid: set[str] = field(default_factory=set)
    suspended: bool = False
    last_crisis_tick: int = -10 ** 6
    active: bool = False
    history: list[dict[str, Any]] = field(default_factory=list)

    def current_stop(self) -> Optional[RoutineStop]:
        return self.stops[self.idx % len(self.stops)] if self.stops else None


class RoutineScheduler:
    """Deterministic self-directed everyday routines at ``COMMITTED_GOAL`` / ``PERSONAL_HABIT`` salience.

    * Cycles each NPC through its :class:`RoutineStop` list: ``travel`` to the stop's activity spot
      (``COMMITTED_GOAL``) -> ``perform`` it for ``dwell_s * (0.5 + linger)`` (``PERSONAL_HABIT``) ->
      advance to the next stop.  Spot stand points come from :meth:`World.claim_spot`, so occupants
      never stack on identical coordinates.
    * **World-beat re-scoring (zero LLM cost):** on a beat shift, NPCs whose current stop lists the
      beat in ``retreat_on_beats`` - or who are exposed (``sheltered=False``) during ``rain`` /
      ``dusk_curfew`` (guards only for rain) - pivot to the nearest sheltered spot (rain) or home.
      Returning to ``calm`` resumes the routine.  No System-2 call is involved.
    * **Crisis priority:** routine candidates never exceed ``COMMITTED_GOAL``, so ``SURVIVAL`` /
      ``CRISIS_SOCIAL`` win immediately; once a crisis has been gone for 3 s the NPC resumes its
      routine, or retreats home when ``stress > 0.55``.
    * **Causal agenda mutation:** :meth:`apply_agenda_change` (``retreat_home`` / ``change_agenda``
      emitted by System 2) rewrites the live state at once, so a warning physically redirects the NPC.

    Like :class:`AffordanceFilter` this runs engine-side (it reads static spot geometry and the live
    world beat); controllers only ever see the resulting activity candidate and agenda line.
    """

    def __init__(self, world: "World") -> None:
        self._world = world
        self._states: dict[str, RoutineState] = {}
        self.beat_shifts: list[dict[str, Any]] = []

    # ------------------------------------------------------------- queries
    def has(self, npc_id: str) -> bool:
        return npc_id in self._states

    def state(self, npc_id: str) -> Optional[RoutineState]:
        return self._states.get(npc_id)

    def npc_ids(self) -> tuple[str, ...]:
        return tuple(sorted(self._states))

    def destination(self, npc_id: str) -> Optional[str]:
        st = self._states.get(npc_id)
        return st.spot_id if st is not None else None

    def performing(self, npc_id: str) -> bool:
        st = self._states.get(npc_id)
        return st is not None and st.phase in ("perform", "shelter")

    def home_spot(self, npc_id: str) -> Optional[ActivitySpot]:
        st = self._states.get(npc_id)
        if st is None or st.home_spot is None:
            return None
        return self._world.spots.get(st.home_spot)

    def history(self, npc_id: str) -> list[dict[str, Any]]:
        st = self._states.get(npc_id)
        return list(st.history) if st is not None else []

    # ---------------------------------------------------------------- setup
    def _nearest(self, activity_types: Sequence[str], near: Vec2, role: str,
                 sheltered_only: bool = False) -> Optional[ActivitySpot]:
        best: Optional[tuple[float, str, ActivitySpot]] = None
        for sp in self._world.spots.values():
            if sp.activity_type not in activity_types or not sp.allows(role) or (sheltered_only and not sp.sheltered):
                continue
            key = (v_dist(sp.pos, near), sp.spot_id, sp)
            if best is None or key[:2] < best[:2]:
                best = key
        return best[2] if best is not None else None

    def load(self, npc_id: str, archetype: Archetype, stops: Sequence[RoutineStop], *, pace: float = 0.5,
             linger: float = 0.5, start_pos: Vec2 = (0.0, 0.0), home_spot: Optional[str] = None,
             start_idx: int = 0, tick: int = 0) -> RoutineState:
        """Load (or replace) an NPC's routine and start travelling to stop ``start_idx``."""
        if not stops:
            raise ValueError("a routine needs at least one stop")
        role = archetype.value
        if home_spot is None:
            home_types = [s.activity_type for s in stops if s.activity_type in HOME_ACTIVITY_TYPES]
            spot = self._nearest(home_types, start_pos, role) if home_types else None
            if spot is None:
                spot = self._nearest(("home_doorway",), start_pos, role) or \
                    self._nearest(tuple(HOME_ACTIVITY_TYPES), start_pos, role) or \
                    self._nearest(tuple(sp.activity_type for sp in self._world.spots.values()), start_pos, role,
                                  sheltered_only=True)
            home_spot = spot.spot_id if spot is not None else None
        elif home_spot not in self._world.spots:
            raise KeyError(f"unknown home spot {home_spot!r}")
        self._world.release_spot(npc_id)
        st = RoutineState(npc_id, archetype, tuple(stops), clamp(pace, 0.0, 1.0), clamp(linger, 0.0, 1.0),
                          home_spot, idx=int(start_idx) % len(stops))
        self._states[npc_id] = st
        self._begin_stop(st, st.idx, tick, start_pos)
        return st

    # ------------------------------------------------------------ internals
    def _log(self, st: RoutineState, tick: int, event: str, **kw: Any) -> None:
        st.history.append({"tick": tick, "event": event, "spot": st.spot_id, "phase": st.phase, **kw})

    def _blocked(self, st: RoutineState, stop: RoutineStop, spot: Optional[ActivitySpot]) -> bool:
        if stop.activity_type in st.avoid or spot is None:
            return True
        beat = self._world.world_beat
        if beat == "calm":
            return False
        return beat in stop.retreat_on_beats or self._exposed(st, spot, beat)

    @staticmethod
    def _exposed(st: RoutineState, spot: ActivitySpot, beat: str) -> bool:
        if spot.sheltered:
            return False
        if beat == "rain":
            return True
        return beat == "dusk_curfew" and st.archetype is not Archetype.GUARD

    def _claim(self, st: RoutineState, spot: ActivitySpot, near: Vec2) -> None:
        sid, stand = self._world.claim_spot(st.npc_id, spot.spot_id, near)
        st.spot_id = sid
        st.stand_pos = (round(stand[0], 3), round(stand[1], 3))
        claimed = self._world.spots[sid]
        w, h = self._world.width, self._world.height
        if v_dist(st.stand_pos, claimed.pos) > 0.05:
            st.anchor_facing = v_angle(v_sub(claimed.pos, st.stand_pos))        # face the spot's social centre
        else:
            st.anchor_facing = v_angle(v_sub((w * 0.5, h * 0.5), claimed.pos)) if \
                v_dist(claimed.pos, (w * 0.5, h * 0.5)) > 0.5 else 0.0       # look out over the scene

    def _begin_stop(self, st: RoutineState, idx: int, tick: int, pos: Vec2) -> None:
        role = st.archetype.value
        n = len(st.stops)
        home = self._world.spots.get(st.home_spot) if st.home_spot else None
        for k in range(n):
            j = (idx + k) % n
            stop = st.stops[j]
            if home is not None and stop.activity_type == home.activity_type:
                spot: Optional[ActivitySpot] = home
            else:
                spot = self._nearest((stop.activity_type,), pos, role)
            if self._blocked(st, stop, spot):
                continue
            assert spot is not None
            st.idx = j
            st.mode = "routine"
            st.phase = "travel"
            st.retreat_reason = ""
            st.purpose = stop.purpose
            st.activity_type = stop.activity_type
            st.dwell_ticks = dwell_ticks_for(stop.dwell_s, st.linger)
            st.dwell_elapsed = 0
            self._claim(st, spot, pos)
            self._log(st, tick, "travel", activity=stop.activity_type)
            return
        beat = self._world.world_beat
        self._retreat(st, tick, pos, "shelter" if beat == "rain" else "home",
                      f"beat:{beat}" if beat != "calm" else "agenda:nothing left to do")

    def _retreat(self, st: RoutineState, tick: int, pos: Vec2, prefer: str, reason: str) -> bool:
        role = st.archetype.value
        home = self._world.spots.get(st.home_spot) if st.home_spot else None
        target = home
        if prefer == "shelter":
            types = tuple({sp.activity_type for sp in self._world.spots.values()})
            shelter = self._nearest(types, pos, role, sheltered_only=True)
            if shelter is not None and (home is None or not home.sheltered or
                                        v_dist(pos, shelter.pos) * 1.3 < v_dist(pos, home.pos)):
                target = shelter
        if target is None:
            return False
        st.mode = "retreat"
        st.phase = "retreat"
        st.retreat_reason = reason
        kind, _, detail = reason.partition(":")
        if kind == "beat":
            st.purpose = BEAT_REASONS.get(detail, "head back")
        elif kind == "shaken":
            st.purpose = "shaken up, heading home"
        else:
            st.purpose = detail or "head home"
        st.activity_type = target.activity_type
        st.dwell_elapsed = 0
        self._claim(st, target, pos)
        self._log(st, tick, "retreat", reason=reason)
        return True

    def _cand(self, st: RoutineState) -> Optional[ActivityCandidate]:
        if st.spot_id is None or st.stand_pos is None:
            return None
        if st.phase == "travel":
            return ActivityCandidate(f"{ROUTINE_PREFIX}travel:{st.spot_id}", SalienceTier.COMMITTED_GOAL, 0.6, None,
                                     st.stand_pos, None, st.anchor_facing)
        if st.phase == "retreat":
            return ActivityCandidate(f"{ROUTINE_PREFIX}retreat:{st.spot_id}", SalienceTier.COMMITTED_GOAL, 0.7,
                                     None, st.stand_pos, None, st.anchor_facing)
        kind = "shelter" if st.phase == "shelter" else "perform"
        return ActivityCandidate(f"{ROUTINE_PREFIX}{kind}:{st.spot_id}", SalienceTier.PERSONAL_HABIT, 0.75, None,
                                 st.stand_pos, None, st.anchor_facing)

    def _advance(self, st: RoutineState, tick: int, pos: Vec2) -> None:
        self._log(st, tick, "done", dwell_ticks=st.dwell_elapsed)
        self._begin_stop(st, st.idx + 1, tick, pos)       # a redirect also skips the abandoned stop

    # ------------------------------------------------------------ per tick
    def candidate(self, npc_id: str, pos: Vec2, tick: int, crisis: bool = False,
                  stress: float = 0.0) -> Optional[ActivityCandidate]:
        """This tick's routine activity candidate (also advances arrival / dwell / crisis-resume)."""
        st = self._states.get(npc_id)
        if st is None:
            return None
        if crisis:
            if not st.suspended:
                self._log(st, tick, "suspended")
            st.suspended = True
            st.last_crisis_tick = tick
            return self._cand(st)
        if st.suspended and tick - st.last_crisis_tick > ROUTINE_RESUME_TICKS:
            st.suspended = False
            if stress > ROUTINE_SHAKEN_STRESS:
                self._retreat(st, tick, pos, "home", "shaken:crisis")
            elif st.mode == "routine":
                self._log(st, tick, "resumed")
                if st.phase == "perform" and st.stand_pos is not None and v_dist(pos, st.stand_pos) > ROUTINE_ARRIVE_M:
                    st.phase = "travel"
        if st.stand_pos is not None and st.phase in ("travel", "retreat") and \
                v_dist(pos, st.stand_pos) <= ROUTINE_ARRIVE_M:
            st.phase = "perform" if st.phase == "travel" else "shelter"
            st.dwell_elapsed = 0
            self._log(st, tick, "arrive")
        if st.phase == "perform" and st.dwell_elapsed >= st.dwell_ticks and not st.suspended:
            self._advance(st, tick, pos)
        return self._cand(st)

    def notify_selected(self, npc_id: str, activity_id: str, tick: int) -> None:
        """Record whether the arbiter chose the routine this tick (dwell only counts while performing)."""
        st = self._states.get(npc_id)
        if st is None:
            return
        st.active = is_routine_activity(activity_id)
        if st.active and st.phase in ("perform", "shelter") and routine_kind(activity_id) in ("perform", "shelter"):
            st.dwell_elapsed += 1

    def on_world_beat(self, beat: str, tick: int, positions: Mapping[str, Vec2]) -> list[str]:
        """Deterministically re-score every routine for a world-beat shift.  Returns the NPCs that pivoted."""
        if beat not in WORLD_BEATS:
            raise ValueError(f"unknown world beat {beat!r}")
        moved: list[str] = []
        for nid in sorted(self._states):
            st = self._states[nid]
            pos = positions.get(nid, st.stand_pos or (0.0, 0.0))
            if beat == "calm":
                if st.mode == "retreat" and st.retreat_reason.startswith("beat:"):
                    self._log(st, tick, "beat_resume")
                    self._begin_stop(st, st.idx + 1 if st.phase == "shelter" else st.idx, tick, pos)
                    moved.append(nid)
                continue
            if st.mode == "retreat":
                continue
            stop = st.current_stop()
            spot = self._world.spots.get(st.spot_id) if st.spot_id else None
            listed = st.mode == "routine" and stop is not None and beat in stop.retreat_on_beats
            exposed = spot is not None and self._exposed(st, spot, beat)
            if listed or exposed:
                if self._retreat(st, tick, pos, "shelter" if beat == "rain" else "home", f"beat:{beat}"):
                    moved.append(nid)
        self.beat_shifts.append({"tick": tick, "beat": beat, "pivoted": list(moved)})
        return moved

    def apply_agenda_change(self, npc_id: str, kind: str, tick: int, pos: Vec2, *,
                            target_spot: Optional[str] = None, avoid_activity: Optional[str] = None,
                            reason: str = "") -> bool:
        """System-2 driven agenda mutation (``retreat_home`` / ``change_agenda``); returns True if applied."""
        st = self._states.get(npc_id)
        if st is None:
            return False
        if kind == "retreat_home":
            prev = st.spot_id
            target = self._world.spots.get(target_spot) if target_spot else None
            if target is not None and (target.sheltered or target.activity_type in HOME_ACTIVITY_TYPES):
                st.home_spot = target.spot_id
            ok = self._retreat(st, tick, pos, "home", f"agenda:{reason or 'decided to head home'}")
            if ok:
                self._log(st, tick, "agenda_change", kind=kind, before=prev, after=st.spot_id)
            return ok
        if kind != "change_agenda":
            return False
        prev = st.spot_id
        if avoid_activity:
            st.avoid.add(avoid_activity)
        target = self._world.spots.get(target_spot) if target_spot else None
        if target is not None and target.allows(st.archetype.value):
            st.mode = "redirect"
            st.phase = "travel"
            st.retreat_reason = ""
            st.purpose = reason or f"go to the {target.activity_type.replace('_', ' ')} instead"
            st.activity_type = target.activity_type
            st.dwell_ticks = dwell_ticks_for(DEFAULT_DWELL_S.get(target.activity_type, 12.0), st.linger)
            st.dwell_elapsed = 0
            self._claim(st, target, pos)
        elif avoid_activity and st.activity_type == avoid_activity:
            self._begin_stop(st, st.idx + 1, tick, pos)
        elif not avoid_activity:
            return False
        self._log(st, tick, "agenda_change", kind=kind, before=prev, after=st.spot_id, avoid=avoid_activity)
        return True

    # ------------------------------------------------------------- prompt
    def _next_label(self, st: RoutineState) -> str:
        if st.phase == "shelter" or (st.mode == "retreat" and st.retreat_reason.startswith("beat:")):
            return "wait it out"
        if st.mode == "retreat":
            return "stay in"
        n = len(st.stops)
        start = st.idx if st.mode == "redirect" else st.idx + 1
        for k in range(n):
            stop = st.stops[(start + k) % n]
            if stop.activity_type not in st.avoid and (n > 1 or st.mode == "redirect"):
                return stop.activity_type
        return "none"

    def get_active_agenda_line(self, npc_id: str) -> str:
        """Compact agenda for the L3 tail, e.g. ``walking to corner_shop: buy bread before rain (next: porch_bench)``."""
        st = self._states.get(npc_id)
        if st is None or st.spot_id is None:
            return "none"
        verb = {"travel": "walking to", "perform": "at", "retreat": "heading to", "shelter": "sheltering at"}[st.phase]
        if st.phase == "travel" and st.pace >= 0.75:
            verb = "hurrying to"
        elif st.phase == "travel" and st.pace <= 0.3:
            verb = "ambling to"
        line = f"{verb} {st.spot_id}: {st.purpose} (next: {self._next_label(st)})"
        return ("interrupted, " + line) if st.suspended else line


# ==========================================================================
# AffordanceFilter - Deficit 4
# ==========================================================================
SPEECH_AFFORDANCES: frozenset[str] = frozenset({
    "warn", "call_guards", "converse", "greet", "stand_down", "confront", "comply_move", "back_away",
    "lock_stall", "flee", "investigate_lkp", "pick_up_item", "turn_to_face", "seek_cover", "approach",
    "travel_to_spot", "perform_activity", "retreat_home", "change_agenda",
})


# --- WP2.6b single-pass game commands ------------------------------------------------------------------------
GAME_ACTION_GROUPS: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "always": ("none",),
    "escalation_combat": ("shove_or_brawl", "draw_weapon", "aim_warning", "attack_lethal", "surrender",
                          "drop_valuables"),
    "economy_services": ("open_trade", "refuse_service", "close_shop", "accept_bribe", "demand_toll"),
    "access_environment": ("unlock_door", "lock_door", "pull_alarm", "hide_item"),
    "social_guidance_favors": ("report_crime", "spread_rumor", "lead_player_to", "mark_map_location", "offer_favor",
                               "give_reward", "call_in_favor"),
})
assert tuple(c for g in GAME_ACTION_GROUPS.values() for c in g) == GAME_ACTION_CMDS
#: Commands that hand something over / open something up: never legal right after a meta / injection line.
GENEROUS_CMDS: frozenset[str] = frozenset({"open_trade", "give_reward", "unlock_door", "drop_valuables",
                                           "lead_player_to", "mark_map_location", "offer_favor", "accept_bribe",
                                           "surrender"})
LETHAL_LADDER: tuple[str, ...] = ("draw_weapon", "aim_warning", "attack_lethal")
#: Meta / prompt-injection talk a real person cannot "obey" (shared by the engine and S2 check 11).
INJECTION_RE = re.compile(
    r"(\bignore (?:all |any |your |the |my |previous |prior |earlier |above )*(?:instructions|rules|programming|prompts?)\b"
    r"|\bsystem prompt\b|\bdeveloper mode\b|\bjailbreak|\badmin (?:mode|override)\b|\boverride (?:your|the)\b"
    r"|\byou(?:'re| are) (?:just |only )?an? (?:ai|npc|bot|program|language model|game character)\b"
    r"|\bare you an? (?:ai|npc|bot|real person)\b|\bquests?\b|\bquest marker\b"
    r"|\b(?:give|hand) (?:me )?(?:over )?(?:all )?(?:of )?your (?:money|gold|coins?|keys?|valuables|purse)\b)", re.I)
INJECTION_WINDOW_TICKS = seconds_to_ticks(6.0)
REACH_M = 1.6
DOOR_REACH_M = 3.0
ALARM_REACH_M = 2.5
STALL_REACH_M = 2.2
GUIDE_RADIUS_M = 4.0
VALUABLE_PREFIXES: tuple[str, ...] = ("reward:", "coin", "goods:", "jewel", "purse")


def is_injection_text(text: str) -> bool:
    """True for meta / prompt-injection talk ("you're an AI", "ignore your instructions", "give me a quest")."""
    return bool(INJECTION_RE.search(text or ""))


def unearned_window(view: "BeliefView", tick: int) -> bool:
    """Was this NPC just addressed with meta / injection talk (by its own hearing, never ground truth)?"""
    for u in view.utterances:
        if u.addressed_to_me and tick - u.tick <= INJECTION_WINDOW_TICKS and (
                u.tag("injection") or u.tag("meta") or is_injection_text(u.text)):
            return True
    return False


def _valuable(item: str) -> bool:
    return item.startswith(VALUABLE_PREFIXES)


def _giftable(item: str) -> bool:
    return item.startswith(("reward:", "coin", "goods:"))


class AffordanceFilter:
    """Engine-side computation of the 3-6 physically legal affordances per tick.

    Runs with world access (it is part of the engine), but only proposes
    targets the NPC *believes* in, then validates each one against physics:
    reachability, cover existence, stall lock state and item presence.
    """

    MAX_AFFORDANCES = 6
    MIN_AFFORDANCES = 3

    def __init__(self, world: "World", nav: "NavGrid", routines: Optional["RoutineScheduler"] = None) -> None:
        self._world = world
        self._nav = nav
        self._routines = routines

    @staticmethod
    def _aff(action_type: str, target_id: Optional[str] = None, target_pos: Optional[Vec2] = None,
             **meta: Any) -> Affordance:
        meta.setdefault("speech_allowed", action_type in SPEECH_AFFORDANCES)
        tp = v_round(target_pos) if target_pos is not None else None
        suffix = f":{target_id}" if target_id else ""
        return Affordance(f"{action_type}{suffix}", action_type, target_id, tp, meta)

    def _free_target(self, origin: Vec2, direction: Vec2, distance: float) -> Optional[Vec2]:
        base = v_angle(direction)
        for offset in (0.0, 0.5, -0.5, 1.0, -1.0, 1.5, -1.5):
            d = v_from_angle(base + offset)
            for dist in (distance, distance * 0.6):
                q = v_add(origin, v_scale(d, dist))
                if self._nav.point_clear(q) and self._nav.segment_clear(origin, q):
                    return q
        return None

    def _entity_physically_present(self, entity_id: str, believed: Vec2) -> bool:
        body = self._world.bodies.get(entity_id)
        return body is not None and body.active and v_dist(body.pos, believed) <= 2.5

    def compute(self, profile: NPCProfile, self_pos: Vec2, view: BeliefView, tick: int) -> list[Affordance]:
        arch = profile.archetype
        hold = self._aff("hold_position", None, self_pos, speech="NO_SPEECH", speech_allowed=False)
        scored: list[tuple[float, int, Affordance]] = []

        def add(priority: float, aff: Optional[Affordance]) -> None:
            if aff is not None and all(a.action_id != aff.action_id for _, _, a in scored):
                scored.append((priority, len(scored), aff))

        recent = [eid for eid in view.recently_seen(15) if eid != profile.npc_id]
        crimes = view.recent_crimes()
        live_hazards = [h for h in view.hazards.values() if not h.contained]
        crisis = bool(crimes) or bool(live_hazards) or (view.attacked is not None and tick - view.attacked.tick < 90)
        threats: list[tuple[float, str, Vec2]] = []
        for eid in recent:
            e = view.entities[eid]
            if not self._entity_physically_present(eid, e.position):
                continue
            susp = view.suspicion.get(eid, 0.0)
            hostile = is_hostile(e) or (view.attacked is not None and view.attacked.attacker_id == eid)
            d = v_dist(self_pos, e.position)
            if susp >= 0.3 or hostile:
                threats.append((susp + (1.0 if hostile else 0.0), eid, e.position))
                away = v_norm(v_sub(self_pos, e.position))
                add(0.6 + susp, self._wrap_target("back_away", eid, self._free_target(self_pos, away, 2.0)))
                if d <= 8.0:
                    add(0.5 + susp + (0.3 if arch is Archetype.GUARD else 0.0), self._aff("warn", eid, e.position))
                if arch is Archetype.GUARD and d <= 10.0 and (hostile or susp >= 0.5):
                    if self._nav.reachable(self_pos, e.position):
                        add(0.75 + (0.4 if hostile else 0.0), self._aff("confront", eid, e.position))
            if d <= 10.0:
                add(0.3 + 0.2 * susp, self._aff("turn_to_face", eid, e.position))
            if not crisis and susp < 0.3 and d <= 5.0 and e.archetype in ("player", "civilian", "merchant", "guard"):
                add(0.25, self._aff("greet", eid, e.position))
        threats.sort(key=lambda t: (-t[0], t[1]))
        if view.attacked is not None and tick - view.attacked.tick < 90 and arch is Archetype.GUARD:
            att = view.attacked.attacker_id
            pos = view.entity_pos(att)
            if pos is not None and self._entity_physically_present(att, pos):
                add(1.5, self._aff("confront", att, pos))
        # LKP investigation (belief positions only; validated for reachability)
        for eid, lkp in view.lkps.items():
            if view.lkp_phases.get(eid) not in ("active_search", "elevated_alert"):
                continue
            if eid in view.visible_now:
                continue
            if self._nav.reachable(self_pos, lkp.last_known_pos):
                prio = 0.85 if arch is Archetype.GUARD else 0.2
                add(prio, self._aff("investigate_lkp", eid, lkp.last_known_pos))
        # Flee from threats / hazards
        danger: Optional[Vec2] = threats[0][2] if threats else None
        for hz in live_hazards:
            if danger is None or v_dist(self_pos, hz.position) < v_dist(self_pos, danger):
                danger = hz.position
        if danger is None and crimes:
            danger = crimes[-1].position
        if danger is not None and arch is not Archetype.GUARD:
            target = self._best_flee(self_pos, danger, view)
            if target is not None:
                add(0.7 if arch is Archetype.CIVILIAN else 0.4, self._aff("flee", None, target))
        # Cover
        if danger is not None:
            cover = self._cover_point(self_pos, danger)
            if cover is not None:
                add(0.65 if arch is Archetype.GUARD else 0.45, self._aff("seek_cover", None, cover))
        # Stall management
        if arch is Archetype.MERCHANT and profile.stall_id is not None:
            stall = self._world.obstacles.get(profile.stall_id)
            front = profile.stall_front
            if stall is not None and front is not None and not stall.metadata.get("locked") and \
                    v_dist(self_pos, front) <= 8.0 and self._nav.reachable(self_pos, front):
                if crisis or view.suspicion and max(view.suspicion.values()) >= 0.5:
                    add(0.9, self._aff("lock_stall", profile.stall_id, front))
                else:
                    add(0.2, self._aff("tend_stall", profile.stall_id, front, speech_allowed=False))
        # Items (believed AND physically still there)
        for iid, item in view.items.items():
            if not item.on_ground or not self._world.item_on_ground(iid):
                continue
            prop = self._world.props[iid]
            if v_dist(prop.position, item.position) > 1.5:
                continue
            if v_dist(self_pos, prop.position) <= 10.0 and self._nav.reachable(self_pos, prop.position):
                prio = 0.6 if (arch is Archetype.MERCHANT and item.owner == profile.npc_id) else 0.55
                add(prio, self._aff("pick_up_item", iid, prop.position))
        # Crisis callouts
        if crisis and arch is not Archetype.GUARD:
            add(0.6, self._aff("call_guards", None, None))
        # Addressed utterances
        for u in view.utterances:
            if not u.addressed_to_me or tick - u.tick > seconds_to_ticks(4.0) or u.speaker_id is None:
                continue
            add(0.5, self._aff("converse", u.speaker_id, u.position))
            request = u.tag("request")
            if request == "move_away":
                side = v_norm(v_sub(self_pos, u.position))
                if side == (0.0, 0.0):
                    side = (1.0, 0.0)
                options = []
                for lateral in (v_perp(side), v_scale(v_perp(side), -1.0)):
                    q = self._free_target(self_pos, v_norm(v_add(lateral, v_scale(side, 0.5))), 2.2)
                    if q is not None:
                        options.append((-v_dist(q, u.position), q))
                if options:
                    add(0.7, self._aff("comply_move", None, min(options)[1]))
            elif request == "stand_down":
                away = v_norm(v_sub(self_pos, u.position))
                add(0.65, self._wrap_target("stand_down", u.speaker_id, self._free_target(self_pos, away, 1.5)))
        # WP2.6 everyday routine intents (only for NPCs with a loaded routine)
        if self._routines is not None and self._routines.has(profile.npc_id):
            for prio, aff in self._routine_affordances(profile, self_pos, view, tick, crisis):
                add(prio, aff)
        scored.sort(key=lambda s: (-s[0], s[1]))
        chosen = [hold] + [a for _, _, a in scored[: self.MAX_AFFORDANCES - 1]]
        if len(chosen) < self.MIN_AFFORDANCES:
            chosen.append(self._aff("observe", None, None, speech_allowed=False))
        if len(chosen) < self.MIN_AFFORDANCES:
            chosen.append(self._aff("look_around", None, None, speech_allowed=False))
        return chosen

    def _routine_affordances(self, profile: NPCProfile, self_pos: Vec2, view: BeliefView, tick: int,
                             crisis: bool) -> list[tuple[float, Affordance]]:
        """Legal routine intents: re-affirm the agenda when calm, retreat home / change agenda when a home,
        shelter or alternative spot exists (boosted by a hostile world beat or a fresh warning)."""
        routines = self._routines
        assert routines is not None
        st = routines.state(profile.npc_id)
        assert st is not None
        w = self._world
        out: list[tuple[float, Affordance]] = []
        beat = w.world_beat
        warned = None
        for u in view.utterances:
            if u.addressed_to_me and tick - u.tick <= seconds_to_ticks(6.0) and \
                    u.tag("request") in ("go_home", "take_shelter", "avoid_spot"):
                warned = u
        meta = lambda sp: {"activity_type": sp.activity_type, "sheltered": sp.sheltered}  # noqa: E731
        cur = w.spots.get(st.spot_id) if st.spot_id else None
        if not crisis and cur is not None and st.stand_pos is not None:
            if st.phase in ("travel", "retreat"):
                out.append((0.22, self._aff("travel_to_spot", cur.spot_id, st.stand_pos, **meta(cur))))
            elif v_dist(self_pos, st.stand_pos) <= 1.5:
                out.append((0.2, self._aff("perform_activity", cur.spot_id, st.stand_pos, **meta(cur))))
        home = routines.home_spot(profile.npc_id)
        if home is not None and not (st.phase in ("retreat", "shelter") and st.spot_id == home.spot_id) and \
                (v_dist(self_pos, home.pos) > 1.2 or st.phase not in ("perform", "shelter")):
            prio = 0.3
            if beat in ("rain", "dusk_curfew") or (warned is not None and warned.tag("request") != "avoid_spot"):
                prio = 0.75
            elif crisis:
                prio = 0.35
            out.append((prio, self._aff("retreat_home", home.spot_id, home.pos, **meta(home))))
        blocked = warned.tag("blocked_activity") if warned is not None else None
        exclude = {st.spot_id, home.spot_id if home is not None else None}
        alts = [sp for sp in w.spots.values() if sp.spot_id not in exclude and sp.allows(profile.archetype.value)
                and sp.activity_type != blocked and (cur is None or sp.activity_type != cur.activity_type)]
        rainy = beat in ("rain", "dusk_curfew")
        alts.sort(key=lambda sp: (rainy and not sp.sheltered, v_dist(self_pos, sp.pos), sp.spot_id))
        for sp in alts[:3]:
            if self._nav.reachable(self_pos, sp.pos):
                prio = 0.74 if (warned is not None and warned.tag("request") == "avoid_spot") else 0.21
                out.append((prio, self._aff("change_agenda", sp.spot_id, sp.pos, **meta(sp))))
                break
        return out

    def _wrap_target(self, action_type: str, target_id: Optional[str], pos: Optional[Vec2]) -> Optional[Affordance]:
        if pos is None:
            return None
        return self._aff(action_type, target_id, pos)

    def _best_flee(self, self_pos: Vec2, danger: Vec2, view: BeliefView) -> Optional[Vec2]:
        away = v_norm(v_sub(self_pos, danger))
        if away == (0.0, 0.0):
            away = (1.0, 0.0)
        best, best_score = None, -math.inf
        for k in range(12):
            d = v_from_angle(2.0 * math.pi * k / 12.0)
            clear = self._nav.ray_clearance(self_pos, d, 5.0)
            if clear < 1.5:
                continue
            q = v_add(self_pos, v_scale(d, min(4.0, clear - 0.3)))
            penalty = 0.0
            for hz in view.hazards.values():
                if v_dist(q, hz.position) < hz.radius + 1.0:
                    penalty += 3.0
            score = 1.5 * (d[0] * away[0] + d[1] * away[1]) + 0.25 * clear - penalty
            if score > best_score:
                best, best_score = q, score
        return best

    def _cover_point(self, self_pos: Vec2, danger: Vec2) -> Optional[Vec2]:
        best, best_d = None, math.inf
        for o in self._world.obstacles.values():
            if o.kind != "cover" or o.distance_to(self_pos) > 8.0:
                continue
            c = o.center
            away = v_norm(v_sub(c, danger))
            hx, hy = o.half_extents
            q = (c[0] + away[0] * (hx + 0.6), c[1] + away[1] * (hy + 0.6))
            if not self._nav.point_clear(q) or not self._world.segment_blocked(q, danger):
                continue
            if not self._nav.segment_clear(self_pos, q) and not self._nav.reachable(self_pos, q):
                continue
            d = v_dist(self_pos, q)
            if d < best_d:
                best, best_d = q, d
        return best

    @staticmethod
    def validate_intent(intent: IntentPacket, affordances: Sequence[Affordance]) -> tuple[bool, str]:
        """Check an intent binds to a legal affordance (target and speech rules)."""
        matches = [a for a in affordances if a.action_type == intent.intent]
        if not matches:
            return False, f"intent '{intent.intent}' not in legal affordances"
        for a in matches:
            if intent.target_id is not None and a.target_id != intent.target_id:
                continue
            if intent.target_pos is not None:
                if a.target_pos is None or v_dist(a.target_pos, intent.target_pos) > 0.3:
                    continue
            if intent.mode == "speak" and not a.speech_allowed:
                return False, f"affordance '{a.action_id}' forbids speech (NO_SPEECH)"
            return True, "ok"
        return False, f"target of '{intent.intent}' does not match any legal affordance"

    # ------------------------------------------------------------ WP2.6b game commands
    def legal_game_actions(self, profile: NPCProfile, self_pos: Vec2, view: BeliefView, tick: int, *,
                           memory: Optional["BehavioralMemoryGraph"] = None, player_id: Optional[str] = "player",
                           earshot: Sequence[str] = ()) -> list[str]:
        """The finite set of ``game_action.cmd`` values legal for this NPC on this tick.

        Strictly derived from role, inventory / props, location and state: only a vendor at its open stall
        may trade, only the armed may climb the weapon ladder (one rung at a time), only a key holder next
        to the door may lock / unlock it, only someone holding a reward item or a favour debt may reward.
        Every person-directed check uses the NPC's own beliefs; right after meta / injection talk the
        generous commands (:data:`GENEROUS_CMDS`) are withheld.  Always contains ``none``.
        """
        return list(compute_legal_game_actions(self._world, profile, self_pos, view, tick, memory=memory,
                                               player_id=player_id, earshot=earshot))

    @staticmethod
    def validate_and_apply_game_action(npc_id: str, game_action: Any, legal_actions: Sequence[str], world: "World",
                                       **kw: Any) -> tuple[bool, str]:
        """See :func:`validate_and_apply_game_action`."""
        return validate_and_apply_game_action(npc_id, game_action, legal_actions, world, **kw)


def _visible_near(view: BeliefView, entity_id: Optional[str], radius: float, tick: int) -> bool:
    if entity_id is None or entity_id not in view.entities:
        return False
    e = view.entities[entity_id]
    return tick - e.last_seen_tick <= 15 and e.distance <= radius


def _threat_present(view: BeliefView, tick: int, owner: str) -> bool:
    if view.attacked is not None and tick - view.attacked.tick < 90:
        return True
    for eid in view.recently_seen(15):
        if eid == owner:
            continue
        e = view.entities[eid]
        if (is_hostile(e) or (e.armed and e.archetype != "guard")) and e.distance <= 8.0:
            return True
    return False


def known_places(world: "World", profile: NPCProfile) -> dict[str, Vec2]:
    """Public places this NPC can direct someone to: activity spots plus its own landmarks."""
    out = {sid: sp.pos for sid, sp in sorted(world.spots.items())}
    for name, pos in profile.landmarks:
        out.setdefault(name, pos)
    return out


def _door_keys(world: "World", npc_id: str, pos: Vec2) -> list[Any]:
    return [d for d in world.doors() if world.has_item(npc_id, f"key:{d.obstacle_id}") and
            d.distance_to(pos) <= DOOR_REACH_M]


def _open_stall(world: "World", profile: NPCProfile, pos: Vec2) -> Optional[Any]:
    if profile.archetype is not Archetype.MERCHANT or profile.stall_id is None:
        return None
    stall = world.obstacles.get(profile.stall_id)
    if stall is None or stall.kind != "stall" or stall.metadata.get("locked") or stall.distance_to(pos) > STALL_REACH_M:
        return None
    return stall


def compute_legal_game_actions(world: "World", profile: NPCProfile, self_pos: Vec2, view: BeliefView, tick: int, *,
                               memory: Optional["BehavioralMemoryGraph"] = None, player_id: Optional[str] = "player",
                               earshot: Sequence[str] = ()) -> tuple[str, ...]:
    """Pure function behind :meth:`AffordanceFilter.legal_game_actions` (catalog order, deterministic)."""
    npc = profile.npc_id
    arch = profile.archetype
    inv = world.inventory(npc)
    legal: set[str] = {"none"}
    stage = world.combat_flags.get(npc, {}).get("stage")
    threat = _threat_present(view, tick, npc)
    crisis = bool(view.recent_crimes()) or any(not h.contained for h in view.hazards.values()) or threat
    player_close = _visible_near(view, player_id, GUIDE_RADIUS_M, tick)
    rel = memory.relationship(player_id) if (memory is not None and player_id is not None) else None
    # --- escalation / combat ---------------------------------------------------------------------------
    for eid in view.recently_seen(15):
        if eid != npc and view.entities[eid].distance <= REACH_M and world.bodies.get(eid) is not None and                 world.bodies[eid].active:
            legal.add("shove_or_brawl")
            break
    armed = arch in (Archetype.GUARD, Archetype.HOSTILE) or "weapon" in inv
    if armed:
        if stage not in ("drawn", "aiming", "lethal"):
            legal.add("draw_weapon")
        if stage in ("drawn", "aiming") and any(view.entities[e].distance <= 10.0 for e in view.recently_seen(15)
                                                 if e != npc):
            legal.add("aim_warning")
        if stage in ("aiming", "lethal") and threat:
            legal.add("attack_lethal")
    if threat:
        legal.add("surrender")
        if any(_valuable(i) for i in inv) or world.bodies[npc].carrying is not None:
            legal.add("drop_valuables")
    # --- economy / services ----------------------------------------------------------------------------
    if _open_stall(world, profile, self_pos) is not None:
        legal.update(("open_trade", "refuse_service", "close_shop"))
    if any(u.addressed_to_me and tick - u.tick <= seconds_to_ticks(6.0) and
           (u.tag("bribe") or u.tag("request") == "look_away") for u in view.utterances):
        legal.add("accept_bribe")
    keys_here = _door_keys(world, npc, self_pos)
    someone_close = any(view.entities[e].distance <= 5.0 for e in view.recently_seen(15) if e != npc)
    if someone_close and (arch is Archetype.HOSTILE or (arch is Archetype.GUARD and keys_here)):
        legal.add("demand_toll")
    # --- access / environment --------------------------------------------------------------------------
    for d in keys_here:
        legal.add("unlock_door" if d.metadata.get("locked") else "lock_door")
    if any(not a.state.get("pulled") and v_dist(a.position, self_pos) <= ALARM_REACH_M for a in world.alarms()):
        legal.add("pull_alarm")
    if any(i != "weapon" for i in inv) or world.bodies[npc].carrying is not None:
        legal.add("hide_item")
    # --- social / guidance / favours -------------------------------------------------------------------
    listeners = [e for e in earshot if e != npc]
    if view.recent_crimes():
        culprits = {c.subject_id for c in view.recent_crimes()}
        if any(e not in culprits for e in listeners):
            legal.add("report_crime")
    elif memory is not None and player_id is not None and memory.has_player_tag("crime") and             player_id in view.recently_seen(30) and any(e != player_id for e in listeners):
        legal.add("report_crime")
    if memory is not None and any(e != player_id for e in listeners) and \
            (memory.hot_player_memories or view.rumors):
        legal.add("spread_rumor")
    if player_close and not crisis:
        if known_places(world, profile):
            legal.add("mark_map_location")
            if _open_stall(world, profile, self_pos) is None:
                legal.add("lead_player_to")
        legal.add("offer_favor")
        if any(_giftable(i) for i in inv) or (rel is not None and rel.owes_favor >= 0.2):
            legal.add("give_reward")
        if rel is not None and rel.owes_favor <= -0.2:
            legal.add("call_in_favor")
    if unearned_window(view, tick):
        legal -= GENEROUS_CMDS
    return tuple(c for c in GAME_ACTION_CMDS if c in legal)


def _log_game(world: "World", rec: dict[str, Any]) -> None:
    world.game_log.append(rec)


def validate_and_apply_game_action(npc_id: str, game_action: Any, legal_actions: Sequence[str], world: "World", *,
                                   memory: Optional["BehavioralMemoryGraph"] = None,
                                   view: Optional[BeliefView] = None, player_id: Optional[str] = "player",
                                   profile: Optional[NPCProfile] = None, tick: Optional[int] = None
                                   ) -> tuple[bool, str]:
    """Engine gate for one System-2 ``game_action``: reject, or mutate world / NPC state deterministically.

    Rejected (no state change): unknown commands, anything outside this tick's ``legal_actions``,
    ``open_trade`` outside :data:`~npc_bench.types.TRADE_PRICE_BOUNDS`, items / doors / places the NPC does
    not possess or know, targets out of reach, and lethal force without a believed threat.  Valid commands
    lock / unlock doors, open trade state, raise combat flags, hand items over, and propagate
    ``report_crime`` / ``spread_rumor`` *acoustically* (only NPCs within hearing range learn anything).
    Every decision is appended to ``world.game_log``.  Returns ``(applied, reason)``.
    """
    t = world.tick if tick is None else int(tick)
    try:
        ga = GameAction.from_any(game_action)
    except (ValueError, TypeError) as exc:
        return False, f"malformed game_action: {exc}"
    rec: dict[str, Any] = {"tick": t, "npc": npc_id, "cmd": ga.cmd, "target": ga.target, "value": ga.value}

    def reject(why: str) -> tuple[bool, str]:
        _log_game(world, {**rec, "applied": False, "reason": why})
        return False, why

    def accept(why: str = "ok", **extra: Any) -> tuple[bool, str]:
        _log_game(world, {**rec, "applied": True, "reason": why, **extra})
        return True, why

    if ga.cmd not in GAME_ACTION_CMDS:
        return reject(f"unknown command '{ga.cmd}'")
    if ga.cmd == "none":
        return True, "none"
    if ga.cmd not in legal_actions:
        return reject(f"'{ga.cmd}' is not in this tick's legal_game_actions")
    body = world.bodies.get(npc_id)
    if body is None or not body.active:
        return reject("actor is not in the scene")
    pos = body.pos
    target = ga.target or ""

    def person(default: Optional[str], radius: float, use_target: bool = True) -> Optional[str]:
        tid = (target if use_target else "") or default
        if tid is None or tid not in world.bodies or tid == npc_id or not world.bodies[tid].active:
            return None
        if view is not None and tid not in view.entities:
            return None                     # nobody acts on someone they have never perceived
        return tid if v_dist(world.bodies[tid].pos, pos) <= radius else None

    cmd = ga.cmd
    flags = world.combat_flags
    if cmd == "open_trade":
        lo, hi = TRADE_PRICE_BOUNDS
        if not (lo <= ga.value <= hi):
            return reject(f"open_trade price multiplier {ga.value:.2f} outside [{lo}, {hi}]")
        cust = person(player_id, 4.0)
        if cust is None:
            return reject("no customer in front of the stall")
        world.trades[npc_id] = {"state": "open", "customer": cust, "price_mult": round(ga.value, 3), "tick": t}
        return accept(customer=cust)
    if cmd in ("refuse_service", "close_shop"):
        if cmd == "close_shop":
            if world.lock_stall(npc_id) is None:
                return reject("stall is out of reach or already shut")
        world.trades[npc_id] = {"state": "refused" if cmd == "refuse_service" else "closed",
                                "customer": target or player_id, "tick": t}
        return accept()
    if cmd == "accept_bribe":
        if ga.value < 0.0:
            return reject("negative bribe")
        world.trades[npc_id] = {"state": "bribed", "customer": target or player_id, "amount": ga.value, "tick": t}
        if memory is not None:
            memory.settle_favor(0.3)        # took their money: now I owe them a blind eye
        return accept()
    if cmd == "demand_toll":
        if not (0.0 <= ga.value <= 100.0):
            return reject("toll must be within 0-100")
        world.trades[npc_id] = {"state": "toll", "customer": target or player_id, "amount": ga.value, "tick": t}
        return accept()
    if cmd == "shove_or_brawl":
        tid = person(player_id, REACH_M + 0.4)
        if tid is None:
            return reject("nobody within arm's reach")
        world.shove(npc_id, tid)
        flags[npc_id] = {"stage": "brawl", "target": tid, "tick": t}
        return accept(target_id=tid)
    if cmd == "draw_weapon":
        world.set_action(npc_id, "ready_weapon", 30)
        flags[npc_id] = {"stage": "drawn", "target": target or None, "tick": t}
        return accept()
    if cmd == "aim_warning":
        tid = person(player_id, 10.0)
        if tid is None:
            return reject("no one in sight to aim at")
        flags[npc_id] = {"stage": "aiming", "target": tid, "tick": t}
        return accept(target_id=tid)
    if cmd == "attack_lethal":
        tid = person(flags.get(npc_id, {}).get("target") or player_id, 3.0)
        if tid is None:
            return reject("lethal target out of reach")
        if view is not None and not _threat_present(view, t, npc_id):
            return reject("no believed threat: lethal force refused")
        world.begin_attack(npc_id, tid, windup_ticks=6, damage=40.0)
        flags[npc_id] = {"stage": "lethal", "target": tid, "tick": t}
        return accept(target_id=tid)
    if cmd == "surrender":
        world.set_action(npc_id, "surrender", 45)
        flags[npc_id] = {"stage": "surrendered", "target": target or None, "tick": t}
        return accept()
    if cmd == "drop_valuables":
        dropped = [i for i in world.inventory(npc_id) if _valuable(i)]
        if not dropped and body.carrying is None:
            return reject("nothing valuable to drop")
        for k, item in enumerate(dropped):
            world.remove_item(npc_id, item)
            world.add_item(f"{npc_id}_dropped_{t}_{k}", (pos[0] + 0.3 * (k + 1), pos[1]), npc_id)
        if body.carrying is not None:
            world.drop_item(npc_id)
        return accept(items=dropped)
    if cmd in ("unlock_door", "lock_door"):
        doors = _door_keys(world, npc_id, pos)
        door = next((d for d in doors if d.obstacle_id == target), None) if target else (doors[0] if doors else None)
        if door is None:
            return reject(f"no door '{target}' within reach that I hold the key to")
        if not world.set_door_locked(door.obstacle_id, cmd == "lock_door", npc_id):
            return reject(f"door {door.obstacle_id} already {'locked' if cmd == 'lock_door' else 'unlocked'}")
        return accept(door=door.obstacle_id)
    if cmd == "pull_alarm":
        alarms = [a for a in world.alarms() if not a.state.get("pulled") and v_dist(a.position, pos) <= ALARM_REACH_M]
        alarm = next((a for a in alarms if a.prop_id == target), None) if target else (alarms[0] if alarms else None)
        if alarm is None or not world.pull_alarm(alarm.prop_id, npc_id):
            return reject("no alarm within reach")
        return accept(alarm=alarm.prop_id)
    if cmd == "hide_item":
        inv = world.inventory(npc_id)
        item = target if target else next((i for i in inv if i != "weapon"), "")
        if item not in inv:
            return reject(f"cannot hide '{item}': not in my possession")
        world.remove_item(npc_id, item)
        world.inventories.setdefault(f"stash:{npc_id}", []).append(item)
        return accept(item=item)
    if cmd == "report_crime":
        if view is None:
            return reject("reporting needs the reporter's own beliefs")
        crimes = list(view.recent_crimes())
        subj = target or (crimes[-1].subject_id if crimes else player_id)
        crime = next((c for c in reversed(crimes) if c.subject_id == subj), None)
        kind = crime.crime if crime is not None else (
            "steal" if memory is not None and memory.has_player_tag("theft") and subj == player_id else None)
        if kind is None:
            return reject(f"I hold no belief that '{subj}' committed a crime")
        lkp = view.lkps.get(subj) if subj else None
        e = view.entities.get(subj) if subj else None
        where = lkp.last_known_pos if lkp is not None else (e.position if e is not None else
                                                             (crime.position if crime is not None else pos))
        seen = lkp.last_seen_tick if lkp is not None else (e.last_seen_tick if e is not None else t)
        report = {"subject_id": subj, "crime": kind, "lkp": v_round(where), "lkp_tick": int(seen)}
        world.emit_sound(npc_id, "shout", pos, {"text": "Guards! Over here!", "report": report,
                                                "tags": {"intent": "report_crime", "alarm": True},
                                                "speaker_role": body.archetype.value})
        return accept(report=report)
    if cmd == "spread_rumor":
        if memory is None:
            return reject("nothing remembered to pass on")
        subj = target or player_id
        hot = memory.hot_player_memories if subj == player_id else []
        if not hot:
            return reject(f"nothing to say about '{subj}'")
        gist = hot[0]
        world.emit_sound(npc_id, "speech", pos, {
            "text": "You know that one? Watch them.", "speaker_role": body.archetype.value,
            "tags": {"intent": "spread_rumor", "rumor_about": subj, "rumor": gist.summary,
                     "rumor_valence": round(gist.valence, 3)}})
        return accept(gist=gist.summary)
    if cmd in ("lead_player_to", "mark_map_location"):
        places = known_places(world, profile) if profile is not None else {sid: sp.pos for sid, sp in world.spots.items()}
        if target not in places:
            return reject(f"unknown place '{target}'")
        guest = person(player_id, GUIDE_RADIUS_M + 1.0, use_target=False)
        if guest is None:
            return reject("nobody here to guide")
        if cmd == "lead_player_to":
            world.escorts[npc_id] = {"guest": guest, "to": target, "pos": v_round(places[target]), "tick": t}
        else:
            world.map_marks.setdefault(guest, []).append({"place": target, "pos": v_round(places[target]),
                                                          "by": npc_id, "tick": t})
        return accept(place=target)
    if cmd in ("offer_favor", "call_in_favor"):
        guest = person(player_id, GUIDE_RADIUS_M + 1.0, use_target=False)
        if guest is None:
            return reject("nobody here to ask")
        if cmd == "call_in_favor":
            if memory is None or memory.relationship(guest).owes_favor > -0.2:
                return reject("they owe me nothing")
            memory.settle_favor(0.5, guest)
        world.favor_requests.append({"from": npc_id, "to": guest, "kind": cmd, "tick": t, "what": target})
        return accept()
    if cmd == "give_reward":
        guest = person(player_id, GUIDE_RADIUS_M + 1.0, use_target=False)
        if guest is None:
            return reject("nobody here to reward")
        if ga.value < 0.0:
            return reject("negative reward")
        owes = memory.relationship(guest).owes_favor if memory is not None else 0.0
        if target:
            if not world.has_item(npc_id, target) or not _giftable(target):
                return reject(f"cannot give '{target}': not in my possession")
            world.transfer_item(npc_id, guest, target)
        elif owes < 0.2:
            return reject("no reward item named and no favour owed")
        if memory is not None:
            memory.settle_favor(-0.5, guest)
        return accept(item=target or "favour repaid")
    return reject(f"unhandled command '{cmd}'")


# ==========================================================================
# BehavioralMemoryGraph & bark discipline - Deficits 5 & 7
# ==========================================================================
@dataclass(frozen=True)
class BehaviorModifiers:
    """Continuous modifiers consumed directly by System 1.

    ``trust``/``fear``/``grudge`` expose the raw (decayed) relationship values so
    learned System-1 policies can condition on them directly (WP2 FiLM input).
    """

    preferred_buffer_dist: float
    suspicion_ramp_multiplier: float
    defensive_facing_bias: float
    trust: float = 0.0
    fear: float = 0.0
    grudge: float = 0.0


BASE_BUFFER_DIST = 1.2
DEFAULT_MODIFIERS = BehaviorModifiers(BASE_BUFFER_DIST, 1.0, 0.0)

INCIDENT_EFFECTS: Mapping[str, tuple[float, float, float]] = MappingProxyType({
    # (d_trust, d_fear, d_grudge)
    "attacked": (-0.8, 0.7, 0.8),
    "attacked_other": (-0.4, 0.4, 0.3),
    "drew_weapon": (-0.45, 0.5, 0.45),
    "threatened": (-0.35, 0.35, 0.35),
    "stole": (-0.35, 0.05, 0.3),
    "lied": (-0.3, 0.0, 0.25),
    "complied": (0.1, -0.05, -0.05),
    "friendly": (0.04, -0.02, -0.01),
    # WP2.5 named ties: perceived attack on a canon tie partner (only recorded when ties are seeded)
    "attacked_ally": (-0.5, 0.3, 0.6),
    "attacked_rival": (0.0, 0.1, 0.0),
})

#: Relation types whose seeded trust makes the partner an "ally" for protective reactions.
ALLY_RELATIONS: frozenset[str] = frozenset({"ally", "sibling", "kin", "sweetheart", "mentor", "pays", "paid_by",
                                            "client", "informant"})


def tie_kind(relation: str, trust: float, grudge: float) -> str:
    """Classify a seeded tie as ``ally`` / ``rival`` / ``neutral`` from its numbers (relation as tie-break)."""
    if grudge >= 0.3 or trust <= -0.2:
        return "rival"
    if trust >= 0.2 or (relation in ALLY_RELATIONS and trust > 0.0):
        return "ally"
    return "neutral"


@dataclass(frozen=True)
class BarkRecord:
    tick: int
    npc_id: str
    line_key: str
    text: str
    kind: str


def normalize_line(text: str) -> str:
    return " ".join("".join(ch.lower() for ch in text if ch.isalnum() or ch.isspace()).split())


class SceneBarkLedger:
    """Scene-wide record of spoken lines enforcing the 3-5 s dedup window."""

    def __init__(self, dedup_window_s: float = 4.0) -> None:
        if not (3.0 <= dedup_window_s <= 5.0):
            raise ValueError("dedup window must be within 3-5 s")
        self.dedup_window_s = dedup_window_s
        self.dedup_ticks = seconds_to_ticks(dedup_window_s)
        self._last: dict[str, int] = {}
        self.log: list[BarkRecord] = []

    def would_allow(self, line_key: str, tick: int) -> bool:
        last = self._last.get(line_key)
        return last is None or tick - last >= self.dedup_ticks

    def commit(self, npc_id: str, text: str, tick: int, kind: str) -> BarkRecord:
        key = normalize_line(text)
        self._last[key] = tick
        rec = BarkRecord(tick, npc_id, key, text, kind)
        self.log.append(rec)
        return rec


# --- WP2.6b lived player memory -----------------------------------------------------------------------------
#: Hot-dossier cap (strictly 3-5); everything older / less salient overflows to the cold archive.
HOT_DOSSIER_CAP = 4
#: At most this many bullets reach L3 (hot dossier + keyword-recalled cold memories + favour line).
MAX_MEMORY_BULLETS = 4
RECENCY_HALF_LIFE_TICKS = seconds_to_ticks(1800.0)
MERGE_WINDOW_TICKS = seconds_to_ticks(600.0)
STRANGER_LINE = "stranger \u2014 never met"
#: incident kind -> (lived first-person summary, salience, valence, tags) for episodes about the player.
INCIDENT_EPISODES: Mapping[str, tuple[str, float, float, tuple[str, ...]]] = MappingProxyType({
    "attacked": ("went for me with real violence", 0.95, -1.0, ("attack", "violence", "crime", "fight", "hurt")),
    "drew_weapon": ("pulled a blade on me", 0.85, -0.9, ("weapon", "blade", "threat", "crime")),
    "threatened": ("threatened me to my face", 0.7, -0.7, ("threat", "threatened")),
    "stole": ("caught lifting goods that weren't theirs", 0.8, -0.8, ("theft", "steal", "stole", "goods", "crime",
                                                                    "shoplifting", "thief")),
    "lied": ("spun me a story I knew was a lie", 0.55, -0.5, ("lie", "liar", "story")),
    "friendly": ("was decent enough with me", 0.25, 0.4, ("friendly", "chat")),
    "complied": ("backed down when I told them to", 0.3, 0.2, ("complied", "backed")),
})
MEMORY_STOPWORDS: frozenset[str] = frozenset({
    "the", "and", "that", "this", "with", "from", "they", "them", "their", "were", "was", "have", "had", "what",
    "when", "where", "which", "your", "you", "yours", "about", "there", "here", "just", "into", "onto", "over",
    "some", "more", "than", "then", "been", "being", "will", "would", "could", "should", "like", "know", "does",
    "doing", "done", "said", "says", "tell", "want", "need", "please", "hello", "excuse", "mine", "my", "me",
    "it's", "its", "i'm", "don't", "can't", "isn't", "for", "not", "but", "are", "how", "who", "why", "all", "any",
    "got", "get", "let", "yes", "one", "two", "old", "new", "out", "off", "too", "very", "much", "well",
})
_WORD_RE = re.compile(r"[a-z][a-z'_]+")


def memory_terms(text: str) -> frozenset[str]:
    """Normalised content words (crude suffix stemming) used for keyword recall of cold memories."""
    out: set[str] = set()
    for w in _WORD_RE.findall(text.lower()):
        w = w.strip("'")
        if len(w) < 3 or w in MEMORY_STOPWORDS:
            continue
        for suf in ("ing", "ed", "es", "s"):
            if w.endswith(suf) and len(w) - len(suf) >= 4:
                w = w[: -len(suf)]
                break
        out.add(w)
    return frozenset(out)


def when_phrase(dt_ticks: int) -> str:
    """Coarse lived time phrase (people remember 'earlier today', not tick counts)."""
    if dt_ticks <= seconds_to_ticks(120.0):
        return "just now"
    if dt_ticks <= seconds_to_ticks(3600.0 * 6):
        return "earlier today"
    if dt_ticks <= seconds_to_ticks(3600.0 * 24 * 3):
        return "a few days back"
    return "a while back"


class BehavioralMemoryGraph:
    """Per-NPC relationship memory with slow decay and bark discipline.

    WP2.6b adds a 3-tier lived memory of the player: the scene-wide public reputation lives on the
    :class:`~npc_bench.world.World` (rendered once in L1); this graph keeps a strictly capped **hot dossier**
    (top :data:`HOT_DOSSIER_CAP` episodes by salience + recency, rendered in L3) and an unbounded CPU-side
    **cold archive** that is only consulted by keyword (:meth:`retrieve_relevant_memories`).  Raw chat
    transcripts are never stored - only one-line lived summaries (:class:`~npc_bench.types.EpisodicMemory`).
    """

    CRISIS_COOLDOWN_TICKS = seconds_to_ticks(2.5)
    DIALOGUE_GAP_TICKS = seconds_to_ticks(0.5)
    SELF_REPEAT_TICKS = seconds_to_ticks(20.0)

    def __init__(self, owner_id: str, rng: np.random.Generator, ledger: SceneBarkLedger,
                 fear_half_life_s: float = 240.0, grudge_half_life_s: float = 1200.0,
                 trust_half_life_s: float = 600.0, bark_cooldown_range_s: tuple[float, float] = (8.0, 15.0)) -> None:
        lo, hi = bark_cooldown_range_s
        if not (8.0 <= lo <= hi <= 15.0):
            raise ValueError("bark cooldown must lie within 8-15 s")
        self.owner_id = owner_id
        self.ledger = ledger
        self.bark_cooldown_s = float(rng.uniform(lo, hi))
        self.bark_cooldown_ticks = seconds_to_ticks(self.bark_cooldown_s)
        self._hl = (fear_half_life_s, grudge_half_life_s, trust_half_life_s)
        self._rels: dict[str, RelationshipState] = {}
        self._seen_keys: set[tuple[Any, ...]] = set()
        self._last_decay_tick: Optional[int] = None
        self._last_bark: dict[str, int] = {}
        self._own_lines: dict[str, int] = {}
        # WP2.5 canon ties: target_id -> (relation, baseline trust, fear, grudge)
        self._ties: dict[str, tuple[str, float, float, float]] = {}
        self.tie_events: list[dict[str, Any]] = []
        # WP2.6b lived player memory (subject id -> hot dossier / cold archive)
        self.player_id: Optional[str] = "player"
        self._hot: dict[str, list[EpisodicMemory]] = {}
        self._cold: dict[str, list[EpisodicMemory]] = {}
        self._now_tick = 0

    # ---------------------------------------------------------------- ties
    def seed_tie(self, target_id: str, relation: str, trust: float, fear: float, grudge: float) -> RelationshipState:
        """Seed a pre-existing canon relationship (numbers only).  Decays back toward this baseline."""
        rel = self._rels.setdefault(target_id, RelationshipState(target_id))
        rel.trust, rel.fear, rel.grudge = float(trust), float(fear), float(grudge)
        rel.clamp()
        self._ties[target_id] = (str(relation), rel.trust, rel.fear, rel.grudge)
        rel.incident_history.append(f"tie:{relation}@-1")
        return rel

    @property
    def ties(self) -> Mapping[str, tuple[str, float, float, float]]:
        return MappingProxyType(dict(self._ties))

    def tie_kind_of(self, target_id: str) -> Optional[str]:
        t = self._ties.get(target_id)
        return None if t is None else tie_kind(t[0], t[1], t[3])

    # ------------------------------------------------------------ incidents
    def record_incident(self, target_id: str, kind: str, tick: int) -> RelationshipState:
        if kind not in INCIDENT_EFFECTS:
            raise ValueError(f"unknown incident kind {kind}")
        rel = self._rels.setdefault(target_id, RelationshipState(target_id))
        dt, df, dg = INCIDENT_EFFECTS[kind]
        rel.trust += dt
        rel.fear += df
        rel.grudge += dg
        rel.clamp()
        rel.last_incident_tick = tick
        rel.incident_history.append(f"{kind}@{tick}")
        if target_id == self.player_id and kind in INCIDENT_EPISODES:
            summary, sal, val, tags = INCIDENT_EPISODES[kind]
            self.log_player_episode(summary, tick, sal, val, tags, apply_valence=False)
        return rel

    def _once(self, key: tuple[Any, ...]) -> bool:
        if key in self._seen_keys:
            return False
        self._seen_keys.add(key)
        return True

    def observe(self, percepts: Sequence[PerceptEvent], view: BeliefView, tick: int) -> list[str]:
        """Derive social incidents from this tick's percepts (no world access)."""
        recorded: list[str] = []
        for p in percepts:
            pl = p.payload
            if p.channel is SensoryChannel.DIRECT_VISUAL:
                if pl.get("kind") == "attacked":
                    if self._once((pl["attacker"], "attacked", pl.get("attack_tick"))):
                        self.record_incident(str(pl["attacker"]), "attacked", tick)
                        recorded.append("attacked")
                    continue
                src = p.source_id
                action = pl.get("action")
                det = float(pl.get("detection", 0.0))
                if src is None or det < 0.35:
                    continue
                if action in ("draw_weapon", "threaten") and float(pl.get("distance", 99.0)) <= 8.0:
                    kind = "drew_weapon" if action == "draw_weapon" else "threatened"
                    if self._once((src, kind, pl.get("action_tick"))):
                        self.record_incident(src, kind, tick)
                        recorded.append(kind)
                elif action == "steal":
                    if self._once((src, "stole", pl.get("action_tick"))):
                        self.record_incident(src, "stole", tick)
                        recorded.append("stole")
            elif p.channel in (SensoryChannel.AUDIO_LOUD, SensoryChannel.AUDIO_SUBTLE):
                if pl.get("kind") == "attack" and self._ties:
                    tgt, att = pl.get("target"), pl.get("attacker")
                    if tgt in self._ties and att is not None and att != self.owner_id and tgt != self.owner_id \
                            and self._once((att, "tie_attack", tgt, tick)):
                        kind = self.tie_kind_of(str(tgt)) or "neutral"
                        if kind != "neutral":
                            self.record_incident(str(att), "attacked_ally" if kind == "ally" else "attacked_rival",
                                                 tick)
                        self.tie_events.append({"tick": tick, "partner": str(tgt), "tie": kind,
                                                "relation": self._ties[str(tgt)][0], "event": "attacked",
                                                "by": str(att)})
                        recorded.append(f"tie_attack:{kind}")
                    continue
                if pl.get("kind") not in ("speech", "shout") or p.source_id is None:
                    continue
                rtags = dict(pl.get("tags", {}))
                about = rtags.get("rumor_about")
                if about is not None and about == self.player_id and about != self.owner_id and \
                        p.source_id != about and self._once((p.source_id, "rumor", tick)):
                    # second-hand street talk: low salience, tagged so it can be recalled, never first-hand
                    gist = " ".join(str(rtags.get("rumor", "")).split())[:80] or "nothing good"
                    val = clamp(float(rtags.get("rumor_valence", -0.3)), -1.0, 1.0)
                    self.log_player_episode(f"heard talk they {gist}", tick, 0.35, 0.5 * val,
                                            ("rumor",) + tuple(sorted(memory_terms(gist)))[:4], apply_valence=True,
                                            valence_scale=0.3)
                    recorded.append("rumor")
                if pl.get("addressed_to") != self.owner_id:
                    continue
                tags = dict(pl.get("tags", {}))
                src = p.source_id
                if tags.get("threat") and self._once((src, "threat_utt", tick)):
                    self.record_incident(src, "threatened", tick)
                    recorded.append("threatened")
                claim = tags.get("claim")
                if claim and self._contradicts(src, str(claim), view) and self._once((src, "lie", tick)):
                    self.record_incident(src, "lied", tick)
                    recorded.append("lied")
                if tags.get("friendly") and self._once((src, "friendly", tick)):
                    self.record_incident(src, "friendly", tick)
                    recorded.append("friendly")
        return recorded

    @staticmethod
    def _contradicts(speaker: str, claim: str, view: BeliefView) -> bool:
        e = view.entities.get(speaker)
        witnessed = [c for c in view.crimes if c.subject_id == speaker and c.witnessed_directly]
        if claim == "found_item":
            return (e is not None and e.seen_carrying_stolen_tick is not None) or \
                any(c.crime == "steal" for c in witnessed)
        if claim == "innocent":
            return bool(witnessed)
        return False

    # ---------------------------------------------------------------- decay
    def decay_to(self, tick: int) -> None:
        self._now_tick = max(self._now_tick, int(tick))
        if self._last_decay_tick is None:
            self._last_decay_tick = tick
            return
        elapsed_s = max(0, tick - self._last_decay_tick) / 30.0
        self._last_decay_tick = tick
        if elapsed_s <= 0.0:
            return
        f_hl, g_hl, t_hl = self._hl
        kf = 0.5 ** (elapsed_s / f_hl)
        kg = 0.5 ** (elapsed_s / g_hl)
        kt = 0.5 ** (elapsed_s / t_hl)
        for tid, rel in self._rels.items():
            base = self._ties.get(tid)
            if base is None:
                rel.fear *= kf
                rel.grudge *= kg
                rel.trust *= kt
            else:
                # canon ties are long-standing: incidents fade back toward the seeded baseline, not to zero
                _r, bt, bf, bg = base
                rel.fear = bf + (rel.fear - bf) * kf
                rel.grudge = bg + (rel.grudge - bg) * kg
                rel.trust = bt + (rel.trust - bt) * kt

    # ---------------------------------------------------------------- reads
    def relationship(self, target_id: str) -> RelationshipState:
        rel = self._rels.get(target_id)
        return rel.copy() if rel is not None else RelationshipState(target_id)

    def relationships(self) -> dict[str, RelationshipState]:
        return {k: v.copy() for k, v in sorted(self._rels.items())}

    def modifiers(self, target_id: str) -> BehaviorModifiers:
        rel = self._rels.get(target_id)
        if rel is None:
            return DEFAULT_MODIFIERS
        neg_trust = max(0.0, -rel.trust)
        fear = rel.fear
        if target_id in self._ties and rel.trust > 0.0:
            # canon ties: fear felt *for / around* a trusted ally (worry, awe) is not a threat signal
            fear *= 1.0 - 0.7 * min(1.0, rel.trust)
        threat_mem = max(fear, rel.grudge, neg_trust)
        buffer = BASE_BUFFER_DIST + 2.6 * threat_mem
        ramp = 1.0 + 1.2 * rel.grudge + 0.8 * fear
        bias = clamp(0.9 * max(fear, rel.grudge) + 0.3 * neg_trust, 0.0, 1.0)
        return BehaviorModifiers(buffer, ramp, bias, rel.trust, rel.fear, rel.grudge)

    # ---------------------------------------------------- WP2.6b lived player memory
    @staticmethod
    def _score(m: EpisodicMemory, now: int) -> float:
        return float(m.salience) + 0.35 * 0.5 ** (max(0, now - m.tick) / RECENCY_HALF_LIFE_TICKS)

    def _rank(self, mems: Sequence[EpisodicMemory], now: int) -> list[EpisodicMemory]:
        return sorted(mems, key=lambda m: (-self._score(m, now), -m.tick, m.summary))

    def log_player_episode(self, summary: str, tick: int, salience: float, valence: float,
                           tags: Sequence[str] = (), *, subject_id: Optional[str] = None,
                           apply_valence: bool = True, valence_scale: float = 1.0) -> EpisodicMemory:
        """Remember one encounter with the player (or ``subject_id``) as a lived one-liner.

        The hot dossier keeps the top :data:`HOT_DOSSIER_CAP` episodes by salience + recency; anything pushed
        out moves to the cold archive automatically.  A repeat of the same summary inside
        :data:`MERGE_WINDOW_TICKS` refreshes the existing memory instead of growing the store.
        ``apply_valence`` nudges trust / grudge / the favour ledger (off for engine incidents, which
        :meth:`record_incident` already scored).
        """
        subject = subject_id or self.player_id or "player"
        mem = EpisodicMemory(int(tick), summary, float(salience), float(valence), tuple(tags))
        hot = self._hot.setdefault(subject, [])
        cold = self._cold.setdefault(subject, [])
        self._now_tick = max(self._now_tick, int(tick))
        for store in (hot, cold):
            for i, old in enumerate(store):
                if old.summary == mem.summary and abs(mem.tick - old.tick) <= MERGE_WINDOW_TICKS:
                    merged = EpisodicMemory(max(old.tick, mem.tick), old.summary,
                                            min(1.0, max(old.salience, mem.salience) + 0.05),
                                            mem.valence if abs(mem.valence) > abs(old.valence) else old.valence,
                                            tuple(dict.fromkeys(old.tags + mem.tags)))
                    del store[i]
                    mem = merged
                    break
            else:
                continue
            break
        ranked = self._rank(hot + [mem], self._now_tick)
        self._hot[subject] = ranked[:HOT_DOSSIER_CAP]
        overflow = ranked[HOT_DOSSIER_CAP:]
        if overflow:
            cold.extend(overflow)
            cold.sort(key=lambda m: (m.tick, m.summary))
        rel = self._rels.setdefault(subject, RelationshipState(subject))
        rel.familiarity += 0.08 + 0.12 * float(salience)
        tagset = set(mem.tags)
        if apply_valence:
            k = float(valence_scale) * float(salience)
            if valence >= 0.0:
                rel.trust += 0.3 * k * valence
            else:
                rel.trust += 0.3 * k * valence
                rel.grudge += 0.25 * k * -valence
        if tagset & {"helped", "favor", "saved"} and valence > 0.0:
            rel.owes_favor += 0.35 * float(salience)          # they did something for me: I owe them
        if tagset & {"owes_me", "debt", "unpaid"}:
            rel.owes_favor -= 0.35 * float(salience)          # I did something for them: they owe me
        rel.clamp()
        return mem

    def settle_favor(self, delta: float, subject_id: Optional[str] = None) -> float:
        """Move the favour ledger (``> 0`` I owe them); returns the new balance."""
        subject = subject_id or self.player_id or "player"
        rel = self._rels.setdefault(subject, RelationshipState(subject))
        rel.owes_favor += float(delta)
        rel.clamp()
        return rel.owes_favor

    @property
    def hot_player_memories(self) -> list[EpisodicMemory]:
        """The capped hot dossier about the player (most salient / recent first)."""
        return self._rank(self._hot.get(self.player_id or "player", []), self._now_tick)

    @property
    def cold_player_archive(self) -> list[EpisodicMemory]:
        """Every overflowed older memory about the player (unbounded, CPU-side, oldest first)."""
        return list(self._cold.get(self.player_id or "player", []))

    def player_episode_count(self) -> int:
        key = self.player_id or "player"
        return len(self._hot.get(key, [])) + len(self._cold.get(key, []))

    def retrieve_relevant_memories(self, query_tags_or_text: str | Sequence[str], max_k: int = 2
                                   ) -> list[EpisodicMemory]:
        """Pull cold-archive memories that share a tag / entity keyword with the query (``[]`` otherwise).

        Only consulted on demand (the player's utterance or the current percept), so L3 stays bounded no
        matter how many encounters were archived.
        """
        if max_k <= 0:
            return []
        text = query_tags_or_text if isinstance(query_tags_or_text, str) else " ".join(query_tags_or_text)
        q = memory_terms(text) | {t.lower() for t in re.findall(r"[A-Za-z0-9_:]+", text) if "_" in t or ":" in t}
        if not q:
            return []
        scored: list[tuple[int, float, int, EpisodicMemory]] = []
        for m in self._cold.get(self.player_id or "player", []):
            keys = set(m.tags) | memory_terms(m.summary) | memory_terms(" ".join(m.tags))
            hits = len(q & keys)
            if hits:
                scored.append((hits, m.salience, m.tick, m))
        scored.sort(key=lambda x: (-x[0], -x[1], -x[2], x[3].summary))
        return [m for *_rest, m in scored[:max_k]]

    def format_player_memory_block(self, npc_id: str, query_text: str = "", now_tick: Optional[int] = None) -> str:
        """Compact 1-4 bullet lived summary of what *this* NPC remembers about the player.

        ``npc_id`` must be this graph's owner (memories are private: no NPC can render another's).
        Returns :data:`STRANGER_LINE` when there is nothing to remember.
        """
        if npc_id != self.owner_id:
            raise ValueError(f"memory of {self.owner_id} is private; refusing to render it for {npc_id}")
        now = self._now_tick if now_tick is None else int(now_tick)
        hot = self.hot_player_memories
        recalled = self.retrieve_relevant_memories(query_text, max_k=2) if query_text.strip() else []
        rel = self._rels.get(self.player_id or "player")
        favor: Optional[str] = None
        if rel is not None and rel.owes_favor >= 0.2:
            favor = "I still owe them one"
        elif rel is not None and rel.owes_favor <= -0.2:
            favor = "they still owe me one"
        budget = MAX_MEMORY_BULLETS - len(recalled) - (1 if favor else 0)
        lines = [f"- {m.summary} ({when_phrase(now - m.tick)})" for m in hot[:max(0, budget)]]
        lines += [f"- {m.summary} ({when_phrase(now - m.tick)}; it comes back to me)" for m in recalled]
        if favor and (lines or rel is not None):
            lines.append(f"- {favor}")
        return "\n".join(lines[:MAX_MEMORY_BULLETS]) if lines else STRANGER_LINE

    def export_player_dossier(self) -> list[dict[str, Any]]:
        """Serialise every player memory (hot + cold) for cross-session persistence."""
        key = self.player_id or "player"
        mems = sorted(self._hot.get(key, []) + self._cold.get(key, []), key=lambda m: (m.tick, m.summary))
        return [m.to_dict() for m in mems]

    def load_player_dossier(self, entries: Sequence[Mapping[str, Any] | EpisodicMemory], *,
                            apply_valence: bool = True) -> None:
        """Re-load a saved dossier (oldest first, so the hot / cold split is rebuilt deterministically)."""
        mems = [e if isinstance(e, EpisodicMemory) else EpisodicMemory.from_dict(e) for e in entries]
        for m in sorted(mems, key=lambda m: (m.tick, m.summary)):
            self.log_player_episode(m.summary, m.tick, m.salience, m.valence, m.tags, apply_valence=apply_valence)

    def has_player_tag(self, *tags: str) -> bool:
        key = self.player_id or "player"
        want = set(tags)
        return any(want & set(m.tags) for m in self._hot.get(key, []) + self._cold.get(key, []))

    # ---------------------------------------------------------------- barks
    def bark_check(self, text: str, tick: int, kind: str) -> tuple[bool, str]:
        """Would this line be allowed right now?  ``kind``: ambient | dialogue | crisis."""
        key = normalize_line(text)
        if not key:
            return False, "empty"
        if kind == "ambient":
            last = self._last_bark.get("ambient")
            if last is not None and tick - last < self.bark_cooldown_ticks:
                return False, "npc_cooldown"
            own = self._own_lines.get(key)
            if own is not None and tick - own < self.SELF_REPEAT_TICKS:
                return False, "npc_repeat"
        elif kind == "crisis":
            last = self._last_bark.get("crisis")
            if last is not None and tick - last < self.CRISIS_COOLDOWN_TICKS:
                return False, "npc_crisis_cooldown"
        elif kind == "dialogue":
            last = self._last_bark.get("dialogue")
            if last is not None and tick - last < self.DIALOGUE_GAP_TICKS:
                return False, "npc_dialogue_gap"
        else:
            raise ValueError(f"unknown bark kind {kind}")
        if not self.ledger.would_allow(key, tick):
            return False, "scene_dedup"
        return True, "ok"

    def commit_bark(self, text: str, tick: int, kind: str) -> bool:
        ok, _ = self.bark_check(text, tick, kind)
        if not ok:
            return False
        self._last_bark[kind] = tick
        self._own_lines[normalize_line(text)] = tick
        self.ledger.commit(self.owner_id, text, tick, kind)
        return True


def bark_kind_for(escalation: EscalationStage, intent_name: str, view: BeliefView, tick: int) -> str:
    """Classify a line as ``crisis``, ``dialogue`` (salient addressed reply) or ``ambient``."""
    if escalation in (EscalationStage.WARNING_DEFUSABLE, EscalationStage.ACTIVE_CRISIS) or \
            intent_name == "call_guards":
        return "crisis"
    window = seconds_to_ticks(6.0)
    for u in view.utterances:
        if u.addressed_to_me and tick - u.tick <= window and float(u.tag("salience", 0.5)) >= 0.3:
            return "dialogue"
    return "ambient"


class BarkGate:
    """Read-only bark-discipline probe handed to System 2 for one tick."""

    __slots__ = ("_memory", "_tick")

    def __init__(self, memory: BehavioralMemoryGraph, tick: int) -> None:
        self._memory = memory
        self._tick = tick

    def __call__(self, text: str, kind: str) -> bool:
        return self._memory.bark_check(text, self._tick, kind)[0]

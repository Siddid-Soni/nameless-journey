"""Per-NPC SharedIntentBus and the scene-wide BroadcastBoard.

The bus is the only coupling between System 2 (slow, deliberative) and
System 1 (fast, reflexive):

* downward: the active :class:`IntentPacket` with live staleness;
* upward:   queued :class:`InterruptEvent` objects;
* sideways: speech streaming state, which an urgent interrupt truncates on
  the very tick it is pushed;
* crowd:    the closest active :class:`BroadcastSignal` for Tier-2 contagion.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional

from .types import (
    TICK_HZ,
    BroadcastSignal,
    InterruptEvent,
    IntentPacket,
    Vec2,
    seconds_to_ticks,
    v_dist,
)

SPEECH_WORDS_PER_SECOND: float = 2.8
INTERRUPT_TRUNCATE_URGENCY: float = 0.6


@dataclass
class SpeechState:
    """A line being streamed word-by-word."""

    text: str
    words: tuple[str, ...]
    started_tick: int
    intent_tick: int
    words_per_tick: float
    progress_words: float = 0.0
    finished: bool = False
    interrupted: bool = False
    interrupted_tick: Optional[int] = None
    end_reason: str = ""

    @property
    def words_spoken(self) -> int:
        return min(len(self.words), int(math.floor(self.progress_words + 1e-9)))

    @property
    def spoken_text(self) -> str:
        return " ".join(self.words[: self.words_spoken])

    @property
    def active(self) -> bool:
        return not (self.finished or self.interrupted)


class BroadcastBoard:
    """Scene-wide broadcast signals with a time-to-live."""

    def __init__(self, ttl_s: float = 10.0) -> None:
        self.ttl_ticks = seconds_to_ticks(ttl_s)
        self._signals: list[BroadcastSignal] = []
        self.log: list[BroadcastSignal] = []

    def post(self, signal: BroadcastSignal) -> None:
        self._signals.append(signal)
        self.log.append(signal)

    def active(self, tick: int) -> list[BroadcastSignal]:
        self._signals = [s for s in self._signals if tick - s.tick <= self.ttl_ticks]
        return list(self._signals)

    def closest(self, pos: Vec2, tick: int, hearing_range: float,
                exclude_emitter: Optional[str] = None) -> Optional[BroadcastSignal]:
        best: Optional[BroadcastSignal] = None
        best_key = (math.inf, 0.0)
        for s in self.active(tick):
            if s.emitter_id == exclude_emitter or s.tick > tick:
                continue
            d = v_dist(pos, s.origin_pos)
            if d > hearing_range:
                continue
            key = (d, -s.urgency)
            if key < best_key:
                best, best_key = s, key
        return best


class SharedIntentBus:
    """One NPC's System-2 <-> System-1 bus."""

    def __init__(self, npc_id: str, board: BroadcastBoard, latency_ticks: int = 0,
                 hearing_range: float = 16.0, speech_wps: float = SPEECH_WORDS_PER_SECOND) -> None:
        if latency_ticks < 0:
            raise ValueError("latency must be non-negative")
        self.npc_id = npc_id
        self.board = board
        self.latency_ticks = int(latency_ticks)
        self.hearing_range = hearing_range
        self.words_per_tick = speech_wps / TICK_HZ
        self._active: Optional[IntentPacket] = None
        self._pending: list[tuple[int, IntentPacket]] = []
        self._interrupts: list[InterruptEvent] = []
        self.speech: Optional[SpeechState] = None
        self.speech_interrupted = False
        self.speech_log: list[dict[str, Any]] = []
        self.interrupt_log: list[InterruptEvent] = []
        self.intent_history: list[tuple[int, IntentPacket]] = []

    # ------------------------------------------------------------- intents
    def set_latency(self, ticks: int) -> None:
        """Artificial System-2 latency injection (for testing)."""
        if ticks < 0:
            raise ValueError("latency must be non-negative")
        self.latency_ticks = int(ticks)

    def publish_intent(self, packet: IntentPacket, tick: int) -> int:
        release = tick + self.latency_ticks
        self._pending.append((release, packet))
        return release

    def retract(self, packet: IntentPacket) -> bool:
        """Withdraw a still-pending (not yet released) intent; used to swap in a teacher's decision."""
        before = len(self._pending)
        self._pending = [(r, p) for r, p in self._pending if p is not packet]
        return len(self._pending) < before

    def release(self, tick: int) -> Optional[IntentPacket]:
        """Promote any pending intent whose latency elapsed; returns the newest released."""
        newly: Optional[IntentPacket] = None
        keep: list[tuple[int, IntentPacket]] = []
        for release_tick, pkt in self._pending:
            if release_tick <= tick:
                if self._active is None or pkt.issued_tick >= self._active.issued_tick:
                    self._active = pkt
                    newly = pkt
                    self.intent_history.append((tick, pkt))
            else:
                keep.append((release_tick, pkt))
        self._pending = keep
        return newly

    @property
    def active_intent(self) -> Optional[IntentPacket]:
        return self._active

    def staleness_ms(self, tick: int) -> float:
        if self._active is None:
            return math.inf
        return (tick - self._active.issued_tick) * (1000.0 / 30.0)

    # ----------------------------------------------------------- interrupts
    def push_interrupt(self, event: InterruptEvent) -> bool:
        """Queue an upward interrupt; urgent ones truncate speech immediately."""
        self._interrupts.append(event)
        self.interrupt_log.append(event)
        if event.urgency >= INTERRUPT_TRUNCATE_URGENCY:
            return self.interrupt_speech(event.tick, f"interrupt:{event.event_type}")
        return False

    def pending_interrupts(self) -> tuple[InterruptEvent, ...]:
        return tuple(self._interrupts)

    def drain_interrupts(self) -> list[InterruptEvent]:
        out, self._interrupts = self._interrupts, []
        return out

    # --------------------------------------------------------------- speech
    def start_speech(self, text: str, tick: int, intent_tick: int) -> SpeechState:
        if self.speech is not None and self.speech.active:
            self._end_speech(tick, "superseded", interrupted=True)
        self.speech = SpeechState(text, tuple(text.split()), tick, intent_tick, self.words_per_tick)
        self.speech_log.append({"event": "start", "tick": tick, "text": text, "intent_tick": intent_tick})
        return self.speech

    def _end_speech(self, tick: int, reason: str, interrupted: bool) -> None:
        sp = self.speech
        if sp is None or not sp.active:
            return
        if interrupted:
            sp.interrupted = True
            sp.interrupted_tick = tick
        else:
            sp.finished = True
        sp.end_reason = reason
        self.speech_log.append({"event": "interrupted" if interrupted else "finished", "tick": tick,
                                "text": sp.text, "spoken": sp.spoken_text, "words_spoken": sp.words_spoken,
                                "words_total": len(sp.words), "reason": reason})

    def interrupt_speech(self, tick: int, reason: str) -> bool:
        if self.speech is None or not self.speech.active:
            return False
        self._end_speech(tick, reason, interrupted=True)
        self.speech_interrupted = True
        return True

    def advance_speech(self, tick: int) -> Optional[SpeechState]:
        sp = self.speech
        if sp is None or not sp.active:
            return None
        sp.progress_words += sp.words_per_tick
        if sp.progress_words >= len(sp.words):
            sp.progress_words = float(len(sp.words))
            self._end_speech(tick, "complete", interrupted=False)
        return sp

    @property
    def is_speaking(self) -> bool:
        return self.speech is not None and self.speech.active

    # ------------------------------------------------------------ broadcast
    def closest_broadcast(self, pos: Vec2, tick: int) -> Optional[BroadcastSignal]:
        return self.board.closest(pos, tick, self.hearing_range, exclude_emitter=self.npc_id)

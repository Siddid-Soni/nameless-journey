"""Purposeful harbor lives for SALTMERE: CURFEW BELL.

Two pieces live here:

* :class:`HarborClock` - an organic in-game clock that flows with sim ticks (17:40 -> ~20:00 over ~9-10 real
  minutes at the default 120 ticks per game minute) and asks the engine to shift the world beat at natural
  thresholds (18:15 squall, 19:00 curfew bell, 19:35 dockers' march).  A manual / story beat shift syncs the
  clock to that beat's hour, and auto shifts only ever move *forward* from the current beat.
* :class:`LivingWorldDirector` - authored, role-driven shift schedules for all 16 named NPCs.  It never
  moves a body itself: it replaces the npc_bench routine *activity candidate* (``routine:travel`` /
  ``routine:perform``) so the real System 1 (NavAssisted -> Timed -> ONNX bridge / HumanPrior) still walks
  every step, and crisis / combat / System-2 goal candidates still outrank it in the salience arbiter.
  Other game systems (social director, world events, law) borrow NPCs through prioritized *overrides*.

Everything is deterministic (crc32 jitter, no RNG) and perception-gated: schedule conditions such as
"only when the Sergeant isn't watching" use ``world.can_see`` / ``world.audible`` - never hidden state.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Callable, Mapping, Optional, Sequence

from npc_bench.mind_state import ActivityCandidate
from npc_bench.types import SalienceTier

from .world_builder import CAST_ORDER

if TYPE_CHECKING:  # pragma: no cover
    from .engine import SaltmereGameEngine

Vec2 = tuple[float, float]

# ======================================================================================================
# Harbor clock
# ======================================================================================================
TICKS_PER_GAME_MINUTE = 120                     # ~4 real seconds per in-game minute at 30 Hz
CLOCK_START_MIN = 17 * 60 + 40
BEAT_ORDER: tuple[str, ...] = ("calm", "rain", "dusk_curfew", "strike_march")
BEAT_START_MIN: dict[str, int] = {
    "calm": 17 * 60 + 40,
    "rain": 18 * 60 + 15,
    "dusk_curfew": 19 * 60,
    "strike_march": 19 * 60 + 35,
}
BEAT_PHASE_LABEL: dict[str, str] = {
    "calm": "Low Tide Dusk",
    "rain": "Harbor Squall",
    "dusk_curfew": "Curfew Bell",
    "strike_march": "Dockers' March",
    "police_cordon": "Watch Cordon",
}


class HarborClock:
    """Flowing dusk clock; ``advance`` returns a beat that is now due (or ``None``)."""

    def __init__(self, ticks_per_minute: int = TICKS_PER_GAME_MINUTE, *, auto_beats: bool = True) -> None:
        self.ticks_per_minute = max(1, int(ticks_per_minute))
        self.auto_beats = auto_beats
        self.reset(0)

    def reset(self, tick: int = 0) -> None:
        self._anchor_tick = int(tick)
        self._anchor_min = float(CLOCK_START_MIN)
        self.minutes = float(CLOCK_START_MIN)

    def minutes_at(self, tick: int) -> float:
        return self._anchor_min + max(0, int(tick) - self._anchor_tick) / self.ticks_per_minute

    def advance(self, tick: int, current_beat: str) -> Optional[str]:
        self.minutes = self.minutes_at(tick)
        if not self.auto_beats or current_beat not in BEAT_ORDER:
            return None                                  # an off-cycle story beat (cordon) holds the clock's hand
        idx = BEAT_ORDER.index(current_beat)
        due: Optional[str] = None
        for b in BEAT_ORDER[idx + 1:]:
            if self.minutes >= BEAT_START_MIN[b]:
                due = b
        return due

    def sync_to_beat(self, beat: str, tick: int) -> None:
        """A manual (Tab) or story beat shift sets the clock to that beat's hour."""
        if beat in BEAT_START_MIN:
            self._anchor_min = float(BEAT_START_MIN[beat])
            self._anchor_tick = int(tick)
            self.minutes = self._anchor_min

    def hhmm(self) -> str:
        m = int(self.minutes) % (24 * 60)
        return f"{m // 60:02d}:{m % 60:02d}"

    def label(self, beat: str) -> str:
        return f"{self.hhmm()} · {BEAT_PHASE_LABEL.get(beat, 'Low Tide Dusk')}"

    def to_wire(self, beat: str) -> dict[str, Any]:
        return {"hhmm": self.hhmm(), "minutes": round(self.minutes, 2), "label": self.label(beat)}


# ======================================================================================================
# Stations & authored role shifts
# ======================================================================================================
N, S, E, W = math.pi / 2, -math.pi / 2, 0.0, math.pi
NE, NW, SE, SW = math.pi / 4, 3 * math.pi / 4, -math.pi / 4, -3 * math.pi / 4

LANTERNS: dict[str, Vec2] = {
    "lantern_pier": (15.6, 3.4),
    "lantern_watch": (15.0, 10.6),
    "lantern_plaza": (8.6, 8.2),
    "lantern_west": (3.6, 6.4),
    "lantern_tavern": (7.8, 15.2),
    "lantern_north": (11.4, 16.6),
}
LANTERN_ROUND: tuple[str, ...] = ("lantern_pier", "lantern_watch", "lantern_plaza", "lantern_west",
                                  "lantern_tavern", "lantern_north")

#: station id -> (x, y, facing radians or None, human place name)
STATIONS: dict[str, tuple[float, float, Optional[float], str]] = {
    # Hesk's bakery
    "hesk_front": (9.9, 11.05, S, "the bakery stall"),
    "hesk_oven": (9.45, 11.15, N, "the bakery oven"),
    "hesk_flour": (11.15, 12.15, W, "the flour crates"),
    "hesk_line": (10.6, 11.0, SW, "the ration line"),
    # Wenna's fish stall
    "wenna_front": (7.4, 8.45, S, "the fish stall"),
    "wenna_side": (8.6, 9.45, W, "the fish stall"),
    "wenna_shore": (7.5, 3.45, S, "the shoreline"),
    # Bram's chandlery
    "bram_front": (12.5, 14.35, S, "the chandlery"),
    "bram_tar": (11.25, 15.35, E, "the tar barrels"),
    "bram_alley": (9.1, 14.9, N, "the alley crates"),
    # Osric's counter & the shed
    "osric_front": (14.2, 12.2, S, "the grain counter"),
    "osric_side": (13.3, 12.25, E, "the grain counter"),
    "shed_gate_front": (15.55, 12.85, N, "the shed gate"),
    "shed_gate_guard": (16.35, 12.95, S, "the shed gate"),
    "shed_gate_lean": (16.95, 12.7, W, "the gate post"),
    # Liesel's audit circuit
    "liesel_osric": (12.55, 12.4, E, "the grain counter"),
    "liesel_bram": (11.3, 14.15, E, "the chandlery"),
    "liesel_board": (11.05, 9.95, N, "the ration board"),
    # Watch posts & patrol points
    "watch_post": (16.4, 10.6, W, "the watch post"),
    "checkpoint_bench": (15.55, 11.45, S, "the checkpoint bench"),
    "bell_post": (14.55, 10.35, E, "the curfew bell"),
    "plaza_center": (10.7, 8.3, None, "the ration plaza"),
    "pier_entrance": (16.9, 3.7, S, "the eastern pier"),
    "tavern_front": (6.7, 14.5, N, "the tavern front"),
    "quay_beat_a": (13.4, 8.8, E, "the central quay"),
    "quay_crates": (12.3, 5.9, S, "the quay crates"),
    "quay_board": (10.6, 9.75, N, "the ration board"),
    "harl_line": (11.3, 10.2, W, "the ration line"),
    # Dockers & townsfolk
    "brannoc_rally": (8.85, 10.35, E, "the ration line"),
    "brannoc_shedwatch": (14.0, 10.9, NE, "the shed approach"),
    "brannoc_glare": (12.9, 11.35, E, "Osric's counter"),
    "nessa_queue": (10.25, 10.6, N, "the ration line"),
    "nessa_board": (10.15, 9.75, N, "the ration board"),
    "nessa_wenna": (7.95, 8.1, NW, "Wenna's stall"),
    "aldo_bench": (11.0, 7.0, S, "the porch bench"),
    "aldo_tavern": (6.9, 14.45, W, "the tavern door"),
    "aldo_tide": (10.4, 3.2, S, "the tide line"),
    "sorcha_porch": (5.4, 14.9, E, "the tavern porch"),
    "sorcha_hour": (7.25, 14.3, S, "the tavern steps"),
    "magda_shore": (8.75, 3.7, S, "the eel barrels"),
    "magda_lookout": (17.0, 4.0, S, "the pier lookout"),
    "una_nets": (4.3, 7.65, E, "the net shelter"),
    "una_tide": (5.3, 3.0, S, "the tide line"),
    "una_warn": (8.3, 7.3, E, "the plaza edge"),
    # Shelter / home / march
    "shelter_west": (4.6, 8.1, E, "the net shelter"),
    "hearth": (6.1, 14.6, S, "the tavern hearth"),
    "home_w": (4.6, 14.55, S, "home"),
    "home_e": (18.65, 12.35, W, "home"),
    "march_front": (14.9, 11.55, NE, "the shed line"),
    "march_back": (14.05, 11.0, NE, "the dockers' march"),
    "march_side": (13.35, 10.55, NE, "the dockers' march"),
    "shed_line_a": (15.55, 12.7, S, "the shed line"),
    "shed_line_b": (16.7, 11.95, SW, "the shed line"),
    "shed_line_c": (17.3, 11.55, SW, "the shed line"),
    "plaza_cheer": (11.3, 9.75, NE, "the plaza"),
    "alley_watch": (10.0, 14.6, E, "the alley"),
}
for _lid, (_lx, _ly) in LANTERNS.items():
    _off = {"lantern_pier": (-0.45, 0.15), "lantern_watch": (-0.45, -0.2), "lantern_plaza": (0.35, -0.4),
            "lantern_west": (0.45, 0.2), "lantern_tavern": (0.05, -0.45), "lantern_north": (0.0, -0.45)}[_lid]
    _sx, _sy = _lx + _off[0], _ly + _off[1]
    STATIONS[_lid] = (_sx, _sy, math.atan2(_ly - _sy, _lx - _sx), "the harbor lantern")


@dataclass(frozen=True)
class TaskStep:
    station: str                      # STATIONS key, "near:<npc_id>" (dynamic) or a lantern id
    label: str                        # concise human-readable task ("Hawking smoked herring")
    state: str = "working"            # activity_state while performing
    mood: str = "calm"
    dwell_s: float = 12.0
    cond: str = ""                    # "", "no_ysolde", "no_watch", "no_osric"
    lantern: str = ""                 # lantern id lit when this step completes


def _st(station: str, label: str, state: str = "working", mood: str = "calm", dwell: float = 12.0,
        cond: str = "", lantern: str = "") -> TaskStep:
    return TaskStep(station, label, state, mood, dwell, cond, lantern)


def _lantern_round(label: str = "Trimming harbor lantern") -> list[TaskStep]:
    return [_st(lid, label, "lighting", "busy", 6.0, lantern=lid) for lid in LANTERN_ROUND]


#: npc_id -> beat -> ordered shift steps (looping).  "default" is used when a beat has no entry.
SCHEDULES: dict[str, dict[str, list[TaskStep]]] = {
    "sw_m_hesk": {
        "default": [
            _st("hesk_oven", "Tending bakery oven", "working", "busy", 14),
            _st("hesk_front", "Calling out warm loaves", "hawking", "busy", 12),
            _st("hesk_flour", "Checking flour crates", "working", "calm", 8),
            _st("hesk_line", "Watching the ration line", "working", "wary", 9),
        ],
        "rain": [
            _st("hesk_oven", "Pulling canvas over the loaves", "working", "busy", 12),
            _st("hesk_front", "Bailing rain off the tarp", "working", "busy", 10),
        ],
        "dusk_curfew": [
            _st("hesk_front", "Shuttering the bakery for curfew", "working", "busy", 10),
            _st("home_w", "Staying out of the Watch's way", "idle", "wary", 30),
        ],
        "strike_march": [
            _st("hesk_oven", "Hiding the last loaves from the march", "working", "nervous", 20),
        ],
    },
    "sw_m_wenna": {
        "default": [
            _st("wenna_front", "Hawking smoked herring", "hawking", "busy", 14),
            _st("wenna_side", "Gutting the last of the catch", "working", "busy", 10),
            _st("wenna_shore", "Rinsing fish baskets", "working", "calm", 9),
            _st("near:sw_c_nessa", "Checking on Nessa", "chatting", "warm", 8),
        ],
        "rain": [
            _st("wenna_front", "Covering the herring baskets", "working", "busy", 12),
            _st("wenna_side", "Sheltering under the stall awning", "idle", "calm", 14),
        ],
        "dusk_curfew": [
            _st("wenna_front", "Shuttering the fish stall", "working", "busy", 10),
            _st("home_w", "Staying out of the Watch's way", "idle", "wary", 30),
        ],
        "strike_march": [
            _st("plaza_cheer", "Cheering the dockers on", "hawking", "angry", 20),
        ],
    },
    "sw_m_bram": {
        "default": [
            _st("bram_front", "Coiling tarred rope", "working", "calm", 14),
            _st("bram_tar", "Checking his tar barrels", "working", "nervous", 9),
            _st("bram_alley", "Counting crates in the alley", "working", "nervous", 8),
        ],
        "rain": [
            _st("bram_tar", "Lashing tarps over the tar barrels", "working", "busy", 12),
            _st("bram_front", "Sheltering behind the counter", "idle", "calm", 12),
        ],
        "dusk_curfew": [
            _st("bram_front", "Shuttering the chandlery", "working", "busy", 9),
            _st("bram_tar", "Waiting behind the tar barrels", "spying", "scheming", 24),
        ],
        "strike_march": [
            _st("bram_front", "Shuttering the chandlery", "working", "nervous", 20),
        ],
    },
    "sw_m_osric": {
        "default": [
            _st("osric_front", "Tallying bonded grain", "working", "busy", 16),
            _st("shed_gate_front", "Inspecting the shed gate lock", "working", "wary", 7),
            _st("osric_side", "Quoting barley prices", "hawking", "scheming", 10),
        ],
        "rain": [
            _st("osric_front", "Covering the grain counter", "working", "busy", 14),
            _st("shed_gate_front", "Checking the shed for damp", "working", "wary", 8),
        ],
        "dusk_curfew": [
            _st("osric_front", "Locking up the grain counter", "working", "busy", 10),
            _st("osric_side", "Counting silver behind the counter", "working", "scheming", 22),
        ],
        "strike_march": [
            _st("osric_front", "Barricading the grain counter", "working", "fearful", 20),
        ],
    },
    "sw_m_liesel": {
        "default": [
            _st("liesel_osric", "Auditing Guild tallies", "working", "nervous", 12),
            _st("liesel_bram", "Auditing Guild tallies", "working", "busy", 10),
            _st("liesel_board", "Checking the posted ration sums", "working", "busy", 9),
            _st("near:sw_g_ysolde", "Debating a word with the Sergeant", "idle", "nervous", 7, cond="no_osric"),
        ],
        "rain": [
            _st("liesel_bram", "Shielding the ledgers from rain", "working", "busy", 14),
            _st("liesel_osric", "Auditing Guild tallies", "working", "nervous", 10),
        ],
        "dusk_curfew": [
            _st("liesel_osric", "Locking the tally-books away", "working", "nervous", 10),
            _st("home_e", "Hiding from the Factor's temper", "idle", "nervous", 30),
        ],
        "strike_march": [
            _st("alley_watch", "Watching the march from the alley", "spying", "fearful", 20),
        ],
    },
    "sw_g_ysolde": {
        "default": [
            _st("shed_gate_front", "Inspecting the shed gate lock", "guarding", "wary", 7),
            _st("bell_post", "Checking the curfew bell", "patrolling", "calm", 5),
            _st("plaza_center", "Walking the ration plaza", "patrolling", "wary", 6),
            _st("pier_entrance", "Eyeing the eastern pier", "patrolling", "wary", 7),
            _st("tavern_front", "Checking the tavern front", "patrolling", "calm", 5),
            _st("near:sw_g_pell", "Checking on the rookie", "patrolling", "calm", 5),
        ],
        "rain": [
            _st("shed_gate_front", "Inspecting the shed gate lock", "guarding", "wary", 7),
            _st("plaza_center", "Patrolling in the squall", "patrolling", "wary", 6),
            _st("pier_entrance", "Eyeing the eastern pier", "patrolling", "wary", 6),
            _st("bell_post", "Checking the curfew bell", "patrolling", "calm", 5),
        ],
        "dusk_curfew": [
            _st("bell_post", "Leading the curfew sweep", "patrolling", "tense", 4),
            _st("plaza_center", "Leading the curfew sweep", "patrolling", "tense", 5),
            _st("tavern_front", "Leading the curfew sweep", "patrolling", "tense", 5),
            _st("pier_entrance", "Leading the curfew sweep", "patrolling", "tense", 5),
        ],
        "strike_march": [
            _st("shed_line_a", "Holding the shed line", "guarding", "tense", 25),
        ],
    },
    "sw_g_corwen": {
        "default": [
            _st("shed_gate_guard", "Guarding Bonded Shed", "guarding", "calm", 16),
            _st("shed_gate_lean", "Leaning on the gate post", "guarding", "wary", 10),
        ],
        "dusk_curfew": [
            _st("shed_gate_guard", "Guarding Bonded Shed", "guarding", "wary", 14),
            _st("shed_gate_lean", "Eyeing passersby after the bell", "guarding", "scheming", 10),
        ],
        "strike_march": [
            _st("shed_gate_guard", "Barring the shed gate", "guarding", "tense", 25),
        ],
    },
    "sw_g_harl": {
        "default": [
            _st("watch_post", "Nursing bad knees", "idle", "calm", 14),
            _st("checkpoint_bench", "Resting on the checkpoint bench", "idle", "calm", 10),
            _st("harl_line", "Leaning on the ration line", "guarding", "scheming", 9, cond="no_ysolde"),
        ],
        "rain": [
            _st("checkpoint_bench", "Sheltering his knees from the squall", "idle", "calm", 18),
        ],
        "dusk_curfew": [
            _st("watch_post", "Lazily walking the curfew beat", "patrolling", "calm", 8),
            _st("checkpoint_bench", "Resting on the checkpoint bench", "idle", "calm", 10),
        ],
        "strike_march": [
            _st("shed_line_c", "Hanging back from the line", "guarding", "nervous", 25),
        ],
    },
    "sw_g_pell": {
        "default": [
            _st("quay_beat_a", "Walking rookie beat", "patrolling", "busy", 5),
            _st("quay_crates", "Checking the quay crates", "patrolling", "busy", 6),
            _st("quay_board", "Reading the notice board", "patrolling", "calm", 5),
            _st("near:sw_g_ysolde", "Reporting to the Sergeant", "patrolling", "nervous", 5),
        ],
        "rain": [
            _st("quay_beat_a", "Walking rookie beat in the rain", "patrolling", "busy", 5),
            _st("quay_crates", "Checking the quay crates", "patrolling", "busy", 6),
        ],
        "dusk_curfew": [
            _st("near:sw_g_ysolde", "Curfew sweep with the Sergeant", "patrolling", "tense", 6),
            _st("quay_board", "Reciting curfew law to the empty quay", "patrolling", "nervous", 5),
        ],
        "strike_march": [
            _st("shed_line_b", "Holding the line, voice cracking", "guarding", "fearful", 25),
        ],
    },
    "sw_c_brannoc": {
        "default": [
            _st("brannoc_rally", "Rallying hook-gang", "hawking", "angry", 12),
            _st("brannoc_shedwatch", "Scouting the shed gate", "spying", "scheming", 9),
            _st("brannoc_glare", "Glaring at Osric's counter", "confronting", "angry", 8),
        ],
        "rain": [
            _st("brannoc_rally", "Huddling the dockers out of the rain", "chatting", "tense", 14),
        ],
        "dusk_curfew": [
            _st("bram_alley", "Gathering dockers in the shadows", "whispering", "scheming", 14),
            _st("brannoc_shedwatch", "Scouting the shed gate", "spying", "scheming", 9),
        ],
        "strike_march": [
            _st("march_front", "Leading the dockers' march", "arguing", "angry", 25),
        ],
    },
    "sw_c_nessa": {
        "default": [
            _st("nessa_queue", "Waiting in ration line", "idle", "nervous", 16),
            _st("nessa_board", "Reading the ration notice", "idle", "nervous", 7),
            _st("nessa_wenna", "Visiting Wenna's stall", "chatting", "warm", 9),
        ],
        "rain": [
            _st("shelter_west", "Sheltering from the squall", "idle", "nervous", 20),
        ],
        "dusk_curfew": [
            _st("home_w", "Hurrying home before the bell", "idle", "fearful", 30),
        ],
        "strike_march": [
            _st("march_side", "Marching with the dockers", "arguing", "tense", 25),
        ],
    },
    "sw_c_aldo": {
        "default": [
            _st("aldo_bench", "Swapping storm yarns", "chatting", "calm", 18),
            _st("aldo_tavern", "Nursing an ale outside the tavern", "idle", "calm", 12),
            _st("aldo_tide", "Watching the tide come in", "idle", "calm", 8),
        ],
        "rain": [
            _st("hearth", "Grumbling at the squall by the hearth", "idle", "calm", 20),
        ],
        "dusk_curfew": [
            _st("aldo_tavern", "Last ale at the tavern door", "idle", "wary", 24),
        ],
        "strike_march": [
            _st("march_back", "Backing Brannoc's march", "arguing", "angry", 25),
        ],
    },
    "sw_c_sorcha": {
        "default": [
            _st("sorcha_porch", "Sweeping the tavern porch", "working", "busy", 10),
            _st("near:sw_c_aldo", "Serving outside tavern", "working", "warm", 8),
            _st("sorcha_hour", "Calling out the hour", "hawking", "busy", 7),
        ],
        "rain": [
            _st("hearth", "Hurrying regulars inside", "working", "busy", 12),
            _st("sorcha_porch", "Mopping rain off the porch", "working", "busy", 10),
        ],
        "dusk_curfew": [
            _st("sorcha_hour", "Calling the hour from the porch", "hawking", "tense", 8),
            _st("sorcha_porch", "Shutting the tavern shutters", "working", "busy", 12),
        ],
        "strike_march": [
            _st("sorcha_hour", "Calling the hour over the chanting", "hawking", "tense", 20),
        ],
    },
    "sw_c_eamon": {
        "default": _lantern_round("Trimming harbor lantern")
        + [_st("near:sw_c_brannoc", "Polishing lantern glass near Brannoc", "spying", "scheming", 10)],
        "rain": _lantern_round("Shielding lantern wicks from the squall"),
        "strike_march": [
            _st("near:sw_c_brannoc", "Slinking along the march's edge", "spying", "scheming", 12),
            _st("lantern_watch", "Trimming harbor lantern", "lighting", "nervous", 6, lantern="lantern_watch"),
        ],
    },
    "sw_c_magda": {
        "default": [
            _st("magda_shore", "Tending eel barrels", "working", "calm", 14),
            _st("magda_lookout", "Watching pier for skiffs", "spying", "scheming", 12),
        ],
        "dusk_curfew": [
            _st("magda_lookout", "Watching pier for skiffs", "spying", "scheming", 20),
            _st("magda_shore", "Tending eel barrels", "working", "wary", 8),
        ],
        "strike_march": [
            _st("magda_lookout", "Watching pier for skiffs", "spying", "scheming", 25),
        ],
    },
    "sw_c_una": {
        "default": [
            _st("una_nets", "Mending herring nets", "working", "calm", 18),
            _st("una_tide", "Checking the tide line", "working", "calm", 8),
            _st("una_warn", "Warning folk of the squall", "hawking", "wary", 7),
        ],
        "rain": [
            _st("una_nets", "Mending nets under the shelter", "working", "calm", 20),
        ],
        "dusk_curfew": [
            _st("una_warn", "Warning folk off the quay", "hawking", "wary", 8),
            _st("home_w", "Waiting on her grandson at the door", "idle", "nervous", 24),
        ],
        "strike_march": [
            _st("una_warn", "Shouting proverbs at the marchers", "hawking", "tense", 20),
        ],
    },
}

#: story branch -> npc -> (label, mood) re-flavouring the NPC's working steps.
BRANCH_FLAVOR: dict[str, dict[str, tuple[str, str]]] = {
    "watch_reckoning": {
        "sw_g_ysolde": ("Guarding the seized ledger", "tense"),
        "sw_m_osric": ("Sweating behind the counter", "fearful"),
        "sw_g_harl": ("Avoiding the Sergeant's eye", "nervous"),
        "sw_m_liesel": ("Waiting to testify", "nervous"),
    },
    "dockers_reckoning": {
        "sw_c_brannoc": ("Sharing out bonded barley", "warm"),
        "sw_c_nessa": ("Carrying a barley sack home", "warm"),
        "sw_m_osric": ("Counting what's left of the hoard", "angry"),
    },
    "guild_enforcer": {
        "sw_m_osric": ("Counting the Guild's victory", "scheming"),
        "sw_c_brannoc": ("Nursing a grudge by the crates", "angry"),
        "sw_m_liesel": ("Hiding from the Factor's temper", "fearful"),
    },
    "smugglers_cove": {
        "sw_c_magda": ("Signalling the skiffs openly", "scheming"),
        "sw_g_corwen": ("Stamping writs under the lantern", "scheming"),
        "sw_m_bram": ("Unpacking pier crates", "busy"),
    },
    "martial_curfew": {
        "sw_m_hesk": ("Hiding behind the shutters", "fearful"),
        "sw_m_wenna": ("Hiding behind the shutters", "fearful"),
        "sw_c_nessa": ("Hiding from the Watch", "fearful"),
    },
}

ACTIVITY_STATES: frozenset[str] = frozenset({
    "idle", "walking", "working", "patrolling", "hawking", "chatting", "whispering", "arguing", "spying",
    "lighting", "guarding", "witness_running", "searching", "confronting", "fleeing", "fighting", "downed",
    "surrendered",
})
MOODS: frozenset[str] = frozenset({"calm", "busy", "wary", "nervous", "tense", "angry", "fearful", "warm",
                                   "scheming"})

ARRIVE_M = 0.6
STATION_CLEARANCE_M = 0.7          # station centre to nearest solid box (body radius + margin)
OPENING_DWELL_TICKS = (30, 150)     # the wharf is already in motion a few seconds after you arrive
WORK_WANDER_M = 0.6                 # nav-assist only routes toward a station farther than this
STUCK_TIMEOUT_TICKS = 30 * 28
ENGAGED_HOLD_TICKS = 30 * 25
ENGAGED_MAX_DIST_M = 6.5
LIESEL_FLINCH_M = 1.6

# Override priorities (higher wins)
PRIO_LOITER = 10
PRIO_SOCIAL = 20
PRIO_EVENT = 30
PRIO_LAW = 40


def _crc(*parts: Any) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


@dataclass
class Override:
    owner: str
    prio: int
    pos: Vec2
    label: str
    state: str
    mood: str
    face: Optional[float] = None
    face_target: Optional[str] = None          # body id to keep facing (partner / Kael)
    partner_id: Optional[str] = None
    kind: str = "travel"                       # travel (precise stance) | perform (natural gaze sweep)
    until_tick: int = 10**12
    follow_id: Optional[str] = None            # dynamic station: keep ``follow_dist`` from this body
    follow_dist: float = 1.4


@dataclass
class _Shift:
    plan_key: str = ""
    steps: tuple[TaskStep, ...] = ()
    idx: int = 0
    phase: str = "walking"                     # walking | working
    target: Vec2 = (0.0, 0.0)
    face: Optional[float] = None
    step_tick: int = 0
    arrive_tick: int = -1
    dwell_ticks: int = 300
    cycle: int = 0
    flinch: Optional[Vec2] = None              # Liesel's "step clear of Osric" relocation


@dataclass
class NpcLiveMeta:
    task_label: str = ""
    activity_state: str = "idle"
    mood: str = "calm"
    partner_id: Optional[str] = None


class LivingWorldDirector:
    """Role-driven daily life for the 16 named NPCs via routine-candidate injection + prioritized overrides."""

    def __init__(self, host: "SaltmereGameEngine") -> None:
        self.host = host
        self.clock = HarborClock()
        self.enabled = True
        self.reset()

    # ------------------------------------------------------------------ lifecycle
    def reset(self) -> None:
        t = self.host.built.world.tick if hasattr(self.host, "built") else 0
        self.clock.reset(t)
        self.shifts: dict[str, _Shift] = {nid: _Shift() for nid in CAST_ORDER}
        self.overrides: dict[str, dict[str, Override]] = {nid: {} for nid in CAST_ORDER}
        self.meta: dict[str, NpcLiveMeta] = {nid: NpcLiveMeta() for nid in CAST_ORDER}
        self.lit_lanterns: list[str] = []
        self.engaged_until: dict[str, int] = {}
        self.engaged_anchor: dict[str, Vec2] = {}
        self._snap_cache: dict[tuple[float, float], Vec2] = {}
        self._orig_candidate: Optional[Callable[..., Any]] = None
        self.lantern_log: list[dict[str, Any]] = []
        self.install()
        for nid in CAST_ORDER:
            self._replan(nid, t, force=True)
            sh = self.shifts[nid]
            b = self.world.bodies[nid]
            if math.hypot(b.x - sh.target[0], b.y - sh.target[1]) <= ARRIVE_M:
                sh.phase, sh.arrive_tick = "working", t
            lo, hi = OPENING_DWELL_TICKS
            sh.dwell_ticks = min(sh.dwell_ticks, lo + _crc(nid, "opening") % (hi - lo))
        self._refresh_meta(t)

    def install(self) -> None:
        """Wrap ``harness.routines.candidate`` (per harness instance; re-run after a world reset)."""
        routines = self.host.built.harness.routines
        if getattr(routines, "_saltmere_living", None) is self:
            return
        orig = routines.candidate

        def candidate(npc_id: str, pos: Vec2, tick: int, crisis: bool = False, stress: float = 0.0) -> Any:
            base = orig(npc_id, pos, tick, crisis, stress)
            if crisis or not self.enabled:
                return base
            try:
                lw = self.routine_candidate(npc_id, pos, tick)
            except Exception:
                lw = None
            return lw if lw is not None else base

        routines.candidate = candidate                    # type: ignore[method-assign]
        routines._saltmere_living = self                  # type: ignore[attr-defined]
        self._orig_candidate = orig

    # ------------------------------------------------------------------ helpers
    @property
    def world(self) -> Any:
        return self.host.built.world

    def _snap(self, p: Vec2) -> Vec2:
        key = (round(p[0], 2), round(p[1], 2))
        hit = self._snap_cache.get(key)
        if hit is None:
            nav = self.host.nav_grid
            q = p if nav.walkable(p) else nav.nearest_walkable(p)
            if nav.clearance_at(q) < STATION_CLEARANCE_M:
                best: Optional[tuple[float, Vec2]] = None
                for ri in range(1, 9):
                    r = 0.1 * ri
                    for k in range(16):
                        a = k * math.pi / 8
                        c = (q[0] + r * math.cos(a), q[1] + r * math.sin(a))
                        if nav.walkable(c) and nav.clearance_at(c) >= STATION_CLEARANCE_M:
                            dd = math.hypot(c[0] - p[0], c[1] - p[1])
                            if best is None or dd < best[0]:
                                best = (dd, c)
                    if best is not None:
                        break
                if best is not None:
                    q = best[1]
            hit = (round(float(q[0]), 3), round(float(q[1]), 3))
            if len(self._snap_cache) > 4096:
                self._snap_cache.clear()
            self._snap_cache[key] = hit
        return hit

    def snap(self, p: Vec2) -> Vec2:
        x = min(max(float(p[0]), 0.6), 19.4)
        y = min(max(float(p[1]), 2.5), 19.4)
        return self._snap((x, y))

    def combat_busy(self, nid: str) -> bool:
        st = self.host.combat.npcs.get(nid)
        if st is None:
            return False
        return st.downed or st.surrendered or nid in self.host.combat.hostile_npcs or st.flee_ticks > 0 or \
            st.state in ("windup", "recover", "staggered")

    def is_engaged(self, nid: str, t: Optional[int] = None) -> bool:
        t = self.world.tick if t is None else t
        return t < self.engaged_until.get(nid, -1)

    def note_player_engaged(self, nid: str, t: Optional[int] = None, hold_ticks: int = ENGAGED_HOLD_TICKS) -> None:
        if nid not in self.shifts:
            return
        t = self.world.tick if t is None else t
        self.engaged_until[nid] = max(self.engaged_until.get(nid, -1), t + hold_ticks)
        self.engaged_anchor[nid] = self.world.bodies[nid].pos
        # Drop casual chit-chat / loiter step-away immediately when Kael engages them directly.
        self.clear_override(nid, "loiter")
        self.clear_override(nid, "social")

    def keep_engaged(self, nid: str, t: Optional[int] = None, min_remaining_ticks: int = 30 * 8) -> None:
        """Refresh an engaged NPC's hold window while Kael is actively reading or typing a reply."""
        if nid not in self.shifts:
            return
        t = self.world.tick if t is None else t
        if self.engaged_until.get(nid, -1) < t + min_remaining_ticks:
            self.engaged_until[nid] = t + min_remaining_ticks
        if nid not in self.engaged_anchor:
            self.engaged_anchor[nid] = self.world.bodies[nid].pos

    def release_engaged(self, nid: str) -> None:
        self.engaged_until.pop(nid, None)
        self.engaged_anchor.pop(nid, None)

    # ------------------------------------------------------------------ overrides
    def set_override(self, nid: str, owner: str, prio: int, pos: Vec2, label: str, state: str, mood: str, *,
                     face: Optional[float] = None, face_target: Optional[str] = None,
                     partner_id: Optional[str] = None, kind: str = "travel", until_tick: Optional[int] = None,
                     follow_id: Optional[str] = None, follow_dist: float = 1.4, snap: bool = True) -> None:
        if nid not in self.overrides:
            return
        p = self.snap(pos) if snap else (float(pos[0]), float(pos[1]))
        self.overrides[nid][owner] = Override(owner, prio, p, label, state, mood, face, face_target, partner_id,
                                              kind, until_tick if until_tick is not None else 10**12,
                                              follow_id, follow_dist)

    def clear_override(self, nid: str, owner: str) -> None:
        if nid in self.overrides:
            self.overrides[nid].pop(owner, None)

    def clear_owner(self, owner_prefix: str) -> None:
        for ovs in self.overrides.values():
            for k in [k for k in ovs if k.startswith(owner_prefix)]:
                ovs.pop(k, None)

    def active_override(self, nid: str, t: Optional[int] = None) -> Optional[Override]:
        ovs = self.overrides.get(nid)
        if not ovs:
            return None
        t = self.world.tick if t is None else t
        best: Optional[Override] = None
        for k in [k for k, o in ovs.items() if o.until_tick <= t]:
            ovs.pop(k, None)
        for o in ovs.values():
            if best is None or o.prio > best.prio:
                best = o
        return best

    def has_override(self, nid: str, min_prio: int = 0, exclude_owner: str = "") -> bool:
        for o in self.overrides.get(nid, {}).values():
            if o.prio >= min_prio and o.owner != exclude_owner:
                return True
        return False

    # ------------------------------------------------------------------ availability
    def available(self, nid: str, t: Optional[int] = None, *, allow_owner: str = "") -> bool:
        """Free for ambient social / event casting: not fighting, fleeing, talking to Kael or borrowed."""
        t = self.world.tick if t is None else t
        if self.combat_busy(nid) or self.is_engaged(nid, t):
            return False
        for o in self.overrides.get(nid, {}).values():
            if o.owner != allow_owner and not o.owner.startswith("loiter") and o.until_tick > t:
                return False
        law = getattr(self.host, "law", None)
        if law is not None and law.npc_busy(nid):
            return False
        return True

    # ------------------------------------------------------------------ schedules
    def plan_for(self, nid: str, beat: str) -> tuple[str, tuple[TaskStep, ...]]:
        sched = SCHEDULES[nid]
        key = beat if beat in sched else ("dusk_curfew" if beat == "police_cordon" and "dusk_curfew" in sched
                                          else "default")
        return key, tuple(sched[key])

    def _replan(self, nid: str, t: int, *, force: bool = False) -> None:
        sh = self.shifts[nid]
        key, steps = self.plan_for(nid, self.world.world_beat)
        if not force and key == sh.plan_key:
            return
        sh.plan_key = key
        sh.steps = steps
        start = 0
        if nid == "sw_c_eamon" and key in ("default", "rain"):
            unlit = [i for i, s in enumerate(steps) if s.lantern and s.lantern not in self.lit_lanterns]
            start = unlit[0] if unlit else 0
        self._begin_step(nid, start, t)

    def _cond_ok(self, nid: str, cond: str) -> bool:
        if not cond:
            return True
        w = self.world
        b = w.bodies[nid]
        if cond == "no_osric":
            ob = w.bodies.get("sw_m_osric")
            return ob is None or self.combat_busy("sw_m_osric") or math.hypot(ob.x - b.x, ob.y - b.y) >= 6.0
        watchers = ("sw_g_ysolde",) if cond == "no_ysolde" else ("sw_g_ysolde", "sw_g_pell", "sw_g_harl",
                                                                  "sw_g_corwen")
        for g in watchers:
            if g == nid or g not in w.bodies or self.host.combat.is_npc_down(g):
                continue
            gb = w.bodies[g]
            if w.can_see(g, nid) or math.hypot(gb.x - b.x, gb.y - b.y) < 8.0:
                return False
        return True

    def _step_target(self, nid: str, step: TaskStep) -> tuple[Vec2, Optional[float]]:
        w = self.world
        if step.station.startswith("near:"):
            other = step.station[5:]
            ob = w.bodies.get(other)
            b = w.bodies[nid]
            if ob is None:
                return b.pos, None
            dx, dy = b.x - ob.x, b.y - ob.y
            d = math.hypot(dx, dy) or 1.0
            p = self.snap((ob.x + dx / d * 1.5, ob.y + dy / d * 1.5))
            return p, math.atan2(ob.y - p[1], ob.x - p[0])
        x, y, face, _name = STATIONS[step.station]
        # Fan out NPCs who share a station so nobody stands on anyone else's toes.
        sharers = [o for o in CAST_ORDER if o != nid and any(s.station == step.station
                                                               for s in self.shifts[o].steps)]
        if sharers:
            ang = (_crc(nid, step.station) % 6) * (math.pi / 3)
            x, y = x + 0.55 * math.cos(ang), y + 0.55 * math.sin(ang)
        return self.snap((x, y)), face

    def _begin_step(self, nid: str, idx: int, t: int) -> None:
        sh = self.shifts[nid]
        n = len(sh.steps)
        if n == 0:
            return
        for k in range(n):
            j = (idx + k) % n
            step = sh.steps[j]
            if not self._cond_ok(nid, step.cond):
                continue
            if step.station.startswith("near:"):
                other = step.station[5:]
                if other not in self.world.bodies or self.host.combat.is_npc_down(other):
                    continue
            if j < idx or (k > 0 and j == 0):
                sh.cycle += 1
            sh.idx = j
            break
        else:
            sh.idx = idx % n
        step = sh.steps[sh.idx]
        sh.target, sh.face = self._step_target(nid, step)
        sh.phase = "walking"
        sh.step_tick = t
        sh.arrive_tick = -1
        sh.flinch = None
        jitter = 0.75 + (_crc(nid, sh.idx, sh.cycle) % 1000) / 2000.0          # 0.75 .. 1.25
        sh.dwell_ticks = max(60, int(step.dwell_s * 30 * jitter))

    def _complete_step(self, nid: str, t: int) -> None:
        sh = self.shifts[nid]
        step = sh.steps[sh.idx]
        if step.lantern and step.lantern not in self.lit_lanterns:
            self.lit_lanterns.append(step.lantern)
            rec = {"lantern_id": step.lantern, "by": nid, "tick": t}
            self.lantern_log.append(rec)
            self.host._broadcast({"type": "lantern_lit", **rec})
        nxt = sh.idx + 1
        if nid == "sw_c_eamon" and sh.plan_key in ("default", "rain"):
            unlit = [i for i, s in enumerate(sh.steps) if s.lantern and s.lantern not in self.lit_lanterns]
            if unlit:
                after = [i for i in unlit if i > sh.idx]
                nxt = after[0] if after else unlit[0]
        self._begin_step(nid, nxt, t)

    # ------------------------------------------------------------------ per tick
    def on_beat_changed(self, beat: str, t: int) -> None:
        for nid in CAST_ORDER:
            self._replan(nid, t)

    def update(self, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        law = getattr(self.host, "law", None)
        for nid in CAST_ORDER:
            sh = self.shifts[nid]
            if not sh.steps:
                self._replan(nid, t, force=True)
                continue
            if self.is_engaged(nid, t):
                nb = w.bodies[nid]
                # Release engagement cleanly if Kael walked far away, combat broke out, or the NPC must flee/report.
                if self.combat_busy(nid) or (law is not None and law.npc_busy(nid)) or \
                        math.hypot(pb.x - nb.x, pb.y - nb.y) > ENGAGED_MAX_DIST_M:
                    self.release_engaged(nid)
            if self.combat_busy(nid) or self.active_override(nid, t) is not None or self.is_engaged(nid, t):
                sh.step_tick += 1                          # the shift pauses (dwell / stuck clocks too)
                if sh.arrive_tick >= 0:
                    sh.arrive_tick += 1
                continue
            b = w.bodies[nid]
            step = sh.steps[sh.idx]
            if step.station.startswith("near:") and (t + _crc(nid)) % 15 == 0:
                sh.target, sh.face = self._step_target(nid, step)
            d = math.hypot(b.x - sh.target[0], b.y - sh.target[1])
            if sh.phase == "walking":
                if d <= ARRIVE_M or (step.station.startswith("near:") and d <= 1.0):
                    sh.phase = "working"
                    sh.arrive_tick = t
                elif t - sh.step_tick > STUCK_TIMEOUT_TICKS:
                    self._complete_step(nid, t)             # unreachable / blocked: move on, never freeze
                continue
            # working
            if nid == "sw_m_liesel" and sh.flinch is None and (t + 7) % 10 == 0:
                ob = w.bodies.get("sw_m_osric")
                if ob is not None and not self.combat_busy("sw_m_osric") and \
                        math.hypot(ob.x - b.x, ob.y - b.y) < LIESEL_FLINCH_M:
                    dx, dy = b.x - ob.x, b.y - ob.y
                    dd = math.hypot(dx, dy) or 1.0
                    sh.flinch = self.snap((ob.x + dx / dd * 2.6, ob.y + dy / dd * 2.6))
            if t - sh.arrive_tick >= sh.dwell_ticks:
                self._complete_step(nid, t)
        self._refresh_meta(t)

    # ------------------------------------------------------------------ routine candidate injection
    def routine_candidate(self, nid: str, pos: Vec2, t: int) -> Optional[ActivityCandidate]:
        sh = self.shifts.get(nid)
        if sh is None or not sh.steps or self.combat_busy(nid):
            return None
        w = self.world
        law = getattr(self.host, "law", None)
        if self.is_engaged(nid, t) and not (law is not None and law.npc_busy(nid)):
            pb = w.bodies["player"]
            anchor = self.engaged_anchor.get(nid, pos)
            if math.hypot(pb.x - pos[0], pb.y - pos[1]) <= ENGAGED_MAX_DIST_M:
                face = math.atan2(pb.y - pos[1], pb.x - pos[0])
                # Use routine:perform (not routine:travel) so S1 observes performing_activity=1.0
                # and stands planted facing Kael instead of drifting along a travel vector.
                return ActivityCandidate(f"routine:perform:lw_talk_{nid}", SalienceTier.COMMITTED_GOAL, 0.98, None,
                                         anchor, None, face, 0.0)
        ov = self.active_override(nid, t)
        if ov is not None:
            target = ov.pos
            if ov.follow_id and ov.follow_id in w.bodies:
                fb = w.bodies[ov.follow_id]
                dx, dy = pos[0] - fb.x, pos[1] - fb.y
                d = math.hypot(dx, dy) or 1.0
                if d > ov.follow_dist + 0.6 or d < ov.follow_dist - 0.5:
                    target = self.snap((fb.x + dx / d * ov.follow_dist, fb.y + dy / d * ov.follow_dist))
                    ov.pos = target
            face = ov.face
            if ov.face_target and ov.face_target in w.bodies:
                fb = w.bodies[ov.face_target]
                face = math.atan2(fb.y - target[1], fb.x - target[0])
            kind = ov.kind if ov.kind in ("travel", "perform") else "travel"
            tier = SalienceTier.COMMITTED_GOAL if kind == "travel" else SalienceTier.PERSONAL_HABIT
            return ActivityCandidate(f"routine:{kind}:lw_{ov.owner}", tier, 0.72, None, target, None, face)
        step = sh.steps[sh.idx]
        target = sh.flinch or sh.target
        face = sh.face
        if sh.flinch is not None:
            ob = w.bodies.get("sw_m_osric")
            face = math.atan2(ob.y - target[1], ob.x - target[0]) + math.pi * 0.6 if ob is not None else face
        if step.station.startswith("near:"):
            ob = w.bodies.get(step.station[5:])
            if ob is not None:
                face = math.atan2(ob.y - target[1], ob.x - target[0])
        if sh.phase == "walking":
            return ActivityCandidate(f"routine:travel:lw_{nid}_{sh.idx}", SalienceTier.COMMITTED_GOAL, 0.6, None,
                                     target, None, face)
        return ActivityCandidate(f"routine:perform:lw_{nid}_{sh.idx}", SalienceTier.PERSONAL_HABIT, 0.9, None,
                                 target, None, face, WORK_WANDER_M)

    # ------------------------------------------------------------------ metadata
    def current_step(self, nid: str) -> Optional[TaskStep]:
        sh = self.shifts.get(nid)
        if sh is None or not sh.steps:
            return None
        return sh.steps[sh.idx]

    def station_name(self, step: TaskStep) -> str:
        if step.station.startswith("near:"):
            other = step.station[5:]
            card = self.host.built.cards_by_npc.get(other)
            return card.first_name if card is not None and getattr(card, "first_name", "") else other
        return STATIONS.get(step.station, (0, 0, None, step.station))[3]

    def _refresh_meta(self, t: int) -> None:
        law = getattr(self.host, "law", None)
        combat = self.host.combat
        branch = getattr(self.host.story, "branch", None) or ""
        flavor = BRANCH_FLAVOR.get(branch, {})
        for nid in CAST_ORDER:
            m = self.meta[nid]
            st = combat.npcs.get(nid)
            m.partner_id = None
            if st is not None and st.downed:
                m.task_label, m.activity_state, m.mood = "Out cold on the cobbles", "downed", "fearful"
                continue
            if st is not None and st.surrendered:
                m.task_label, m.activity_state, m.mood = "Begging for mercy", "surrendered", "fearful"
                continue
            if nid in combat.hostile_npcs:
                m.task_label, m.activity_state, m.mood = "Fighting Kael", "fighting", "angry"
                continue
            if st is not None and st.flee_ticks > 0:
                m.task_label, m.activity_state, m.mood = "Fleeing the fight", "fleeing", "fearful"
                continue
            if law is not None:
                lm = law.npc_meta_override(nid)
                if lm is not None:
                    m.task_label, m.activity_state, m.mood = lm
                    continue
            ov = self.active_override(nid, t)
            if ov is not None:
                m.task_label, m.activity_state, m.mood = ov.label, ov.state, ov.mood
                m.partner_id = ov.partner_id
                continue
            if self.is_engaged(nid, t):
                m.task_label, m.activity_state, m.mood = "Talking with Kael", "chatting", m.mood or "calm"
                m.partner_id = "player"
                continue
            step = self.current_step(nid)
            if step is None:
                m.task_label, m.activity_state, m.mood = "Idling on the quay", "idle", "calm"
                continue
            sh = self.shifts[nid]
            label, mood = step.label, step.mood
            if nid in flavor and sh.phase == "working":
                label, mood = flavor[nid]
            if sh.phase == "walking":
                guard = self.host.built.cards_by_npc[nid].archetype.value == "guard"
                if nid == "sw_c_eamon" and step.lantern:
                    label = "Walking his lantern round"
                elif guard:
                    label = f"Patrolling to {self.station_name(step)}"
                else:
                    label = f"Heading to {self.station_name(step)}"
                m.task_label, m.activity_state, m.mood = label, "patrolling" if guard else "walking", mood
            else:
                if sh.flinch is not None:
                    label, mood = "Keeping clear of Osric", "nervous"
                m.task_label, m.activity_state, m.mood = label, step.state, mood
                if step.station.startswith("near:"):
                    m.partner_id = step.station[5:]

    def npc_wire(self, nid: str) -> dict[str, Any]:
        m = self.meta[nid]
        return {"task_label": m.task_label, "activity_state": m.activity_state, "mood": m.mood,
                "partner_id": m.partner_id}

    def l3_line(self, nid: str) -> str:
        m = self.meta.get(nid)
        if m is None:
            return ""
        return f"Now: {self.clock.label(self.world.world_beat)}. Your task: {m.task_label}."

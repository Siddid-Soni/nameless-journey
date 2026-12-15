"""Player reactivity, RDR2-style social verbs and the zero-telepathy Witness -> Heat -> Search loop.

* **Embodied reactivity** - crowd bumps (Kael > 2.4 m/s within 0.78 m), loitering / stalking (< 1.7 m for
  > 4 s), the 3-stage drawn-blade standoff with every Watchman who can *see* the steel, the curfew writ
  challenge after the bell, and rate-limited passing greetings / mutters from NPCs who remember Kael.
* **Social verbs** (``{"type": "social", "verb": greet|antagonize|defuse|inquire|pay, ...}``) - each has
  mechanical consequences (memory, rungs, standoffs, witnesses, events); the spoken reply comes from the
  canon line bank in fast-mock and from a Priority-0 System-2 turn in live mode.
* **LawSystem** - a crime is only known by NPCs who actually ``can_see`` Kael or hear it (``audible``).
  Civilian witnesses sprint toward the Watchman *they believe* is nearest (their own BeliefView) or the
  curfew bell; Kael can intercept them.  Guards only learn by direct sight, by hearing a witness, or by the
  bell, then converge on the last known position they were told.  Breaking every pursuer's line of sight
  starts an ~18 s search; ``surrender`` pays the fine.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Optional

from npc_bench.types import Archetype, EscalationStage, GameAction, IntentPacket

from .living_world import PRIO_LAW, PRIO_LOITER, STATIONS
from .world_builder import CAST_ORDER

if TYPE_CHECKING:  # pragma: no cover
    from .engine import SaltmereGameEngine

Vec2 = tuple[float, float]

GUARDS: tuple[str, ...] = ("sw_g_ysolde", "sw_g_harl", "sw_g_pell", "sw_g_corwen")
CORRUPT_GUARDS: frozenset[str] = frozenset({"sw_g_harl", "sw_g_corwen"})
NON_REPORTERS: frozenset[str] = frozenset({"sw_c_brannoc", "sw_c_magda", "sw_m_bram"})   # won't run to the Watch
BELL_POS: Vec2 = (15.0, 10.6)

CRIME_LEVEL: dict[str, int] = {"curfew": 1, "shove": 1, "brandish": 1, "brawl": 1, "threats": 1,
                               "standoff": 2, "assault": 2, "theft": 2, "knockout": 3, "guard_assault": 3}
CRIME_LABEL: dict[str, str] = {
    "curfew": "Curfew defiance", "shove": "Shoving locals", "brandish": "Brandishing steel",
    "brawl": "Brawling", "threats": "Threatening locals", "standoff": "Refusing the Watch",
    "assault": "Assault", "theft": "Theft from the Guild hoard", "knockout": "Grievous assault",
    "guard_assault": "Assaulting the Watch",
}
BOUNTY: dict[int, int] = {0: 0, 1: 5, 2: 12, 3: 25}
HEAT_TITLES: dict[int, str] = {1: "Questioning", 2: "Wanted for Arrest", 3: "Harbor Lockdown"}

BUMP_DIST_M = 0.68
BUMP_SPEED = 3.25
BUMP_COOLDOWN_TICKS = 105
LOITER_DIST_M = 1.42
LOITER_RESET_M = 2.0
LOITER_TICKS = 156
STANDOFF_STAGE2_TICKS = 105            # 3.5 s
STANDOFF_STAGE3_TICKS = 210            # 7.0 s
STANDOFF_SIGHT_M = 10.0
CURFEW_WINDOW_TICKS = 300
CURFEW_FINE = 4
SEARCH_TICKS = 540                     # ~18 s search before the Watch stands down
LOST_SIGHT_TICKS = 60
WITNESS_TIMEOUT_TICKS = 30 * 30
SURRENDER_RADIUS_M = 3.5
SOCIAL_RANGE_M = 4.5


def _crc(*parts: Any) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def _dist(a: Vec2, b: Vec2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ======================================================================================================
# Line banks
# ======================================================================================================
#: npc -> verb bank.  Keys: greet (warm, list), cold, antag1, antag2, defuse, rumor (list), bump, loiter
NPC_LINES: dict[str, dict[str, Any]] = {
    "sw_g_ysolde": {"greet": ["Courier. Writ on you?", "Evening, courier. Keep it short."],
                    "cold": "Courier. You're on my list.",
                    "antag1": "Careful, courier.", "antag2": "Last warning. Then irons.",
                    "defuse": "Fine. Walk on. Understood?",
                    "rumor": ["Somebody pays Harl. I'll learn who.", "Eastern pier after dark. Watch it."],
                    "bump": "Watch your feet, courier.", "loiter": "Business or move. Now."},
    "sw_g_harl": {"greet": ["Eh? Evening. Got a stool on you?", "Courier, eh? Mind my knees."],
                  "cold": "Eh? You again? My knees remember you.",
                  "antag1": "Eh? You looking at my knees?", "antag2": "Want to try that with the cells, eh?",
                  "defuse": "Eh? Fine. Who's got the energy?",
                  "rumor": ["Eh? Who says the Guild pays anybody?", "Ask Corwen about writs. Not me, eh?"],
                  "bump": "Eh?! Mind the knees!", "loiter": "Eh? Hovering costs a fee, you know."},
    "sw_g_pell": {"greet": ["Evening! Lovely evening! You've a writ, I hope? By the law—sorry.",
                            "Oh! Hello! Quiet shift. Very quiet. Too quiet, honestly."],
                  "cold": "I— I'm watching you. By the law. Sorry.",
                  "antag1": "Th-that's no way to talk to the Watch!", "antag2": "I'll— I'll call the Sergeant!",
                  "defuse": "Right. Yes. Good. Nobody needs paperwork. Sorry.",
                  "rumor": ["Magda swings the pier lantern most nights. Is that in the law? I can't find it.",
                            "Corwen leaves the gate sometimes. I'm not supposed to say. Sorry."],
                  "bump": "Oof! Sorry—no, YOU sorry! By the law!", "loiter": "Um. Can I help you? Officially?"},
    "sw_g_corwen": {"greet": ["Writs are four. Evening.", "The fee for evening is nothing. Tonight."],
                    "cold": "Your fee just went up.",
                    "antag1": "That remark carries a fee.", "antag2": "Fee for that is a night in the cells.",
                    "defuse": "No fee for calm. This once.",
                    "rumor": ["Writs cost four before the bell. After, ask quietly.",
                              "The shed gate fee is not a public matter."],
                    "bump": "Bumping the Watch carries a fee.", "loiter": "Standing there costs. Move."},
    "sw_m_osric": {"greet": ["Good evening. Do you carry a grain chit?", "A courier! Business is business—what do you need?"],
                   "cold": "Our accounts are closed, courier.",
                   "antag1": "Mind your tongue near the Guild's counter.",
                   "antag2": "The Watch is paid well to remove people like you.",
                   "defuse": "Quite. Civility is cheaper. Usually.",
                   "rumor": ["Barley is twelve the sack. The market decides, not the docks.",
                             "Brannoc calls me a thief. Thieves don't keep ledgers."],
                   "bump": "My coat costs more than your cargo!", "loiter": "Are you buying or merely breathing?"},
    "sw_m_wenna": {"greet": ["Evening, love! Herring's three, smile's free!", "Look who it is! Hungry, love?"],
                   "cold": "Not selling to you tonight, love. Not after that.",
                   "antag1": "Oi! Watch your mouth at my stall, love!",
                   "antag2": "Say that again and you'll wear my gutting knife, love!",
                   "defuse": "Alright, love. Water under the pier.",
                   "rumor": ["Osric's sitting on barley while kids go hungry, love. Mark my words.",
                             "Nessa's two are thin as eels. Somebody ought to care, love."],
                   "bump": "Oi! Mind the baskets, love!", "loiter": "Buying, love, or just smelling the herring?"},
    "sw_m_bram": {"greet": ["Evening. Mm. Wind's backing west.", "Rope? Oil? *shrug*"],
                  "cold": "Shop's... closed for you. *shrug*",
                  "antag1": "Mm. Rude. *shrug*", "antag2": "Plenty of water off the pier for loud mouths.",
                  "defuse": "Mm. Fine. Weather's calmer anyway.",
                  "rumor": ["Squall's coming in. Mm. That's all I know.", "Barrels? Tar. Just tar. *shrug*"],
                  "bump": "Mm! Watch it. *shrug*", "loiter": "You buying rope or counting my barrels?"},
    "sw_m_hesk": {"greet": ["Evening. Loaves. Four.", "You. Hungry? Oven's still warm."],
                  "cold": "No bread for you.",
                  "antag1": "Don't. Tired.", "antag2": "Out. Before I use the peel.",
                  "defuse": "Fine. Too tired to fight.",
                  "rumor": ["Barley's short. Oven's hungry too.", "Rain's coming. Loaves go soft. Buy now."],
                  "bump": "Oi. The loaves.", "loiter": "Buying? No? Then shift."},
    "sw_m_liesel": {"greet": ["Evening. That's... one greeting, recorded.", "Oh. Hello. Do you need a sum checked?"],
                    "cold": "Please— keep three paces. That's not negotiable.",
                    "antag1": "That's— that's not a reasonable figure to say to me.",
                    "antag2": "I'll— I'll report you. In writing. Itemized.",
                    "defuse": "Alright. Alright. Balanced again.",
                    "rumor": ["Forty-two sacks in, nineteen out. You do the sum.",
                              "Somebody carried a one wrong in the Guild books. Somebody important."],
                    "bump": "Oh! My tallies! Forty— where was I?",
                    "loiter": "N-numbers don't add up with you hovering—could you not?"},
    "sw_c_brannoc": {"greet": ["Courier. We're watching who you run for.", "Evening. Ours or theirs, runner?"],
                     "cold": "We know what you did. Walk on. *spits*",
                     "antag1": "Careful. We bite back.", "antag2": "One more word and we settle it here. *spits*",
                     "defuse": "...Fine. We've bigger fish. *spits*",
                     "rumor": ["Guild's hoarding barley behind that iron gate. We all know it.",
                               "Ask Osric where the barges' cargo went. We did."],
                     "bump": "Watch where you're going, runner!", "loiter": "We see you lurking. Say your piece."},
    "sw_c_nessa": {"greet": ["Oh—evening—sorry, I'm in the line.", "Hello. Sorry. Are you with the Guild?"],
                   "cold": "Please— just leave me alone. My children—",
                   "antag1": "Sorry—what did I do?", "antag2": "Please! I've children! I'll call the Watch!",
                   "defuse": "Alright. Sorry. Alright.",
                   "rumor": ["The Watch took barley from the docks. Sorry—I shouldn't say.",
                             "Wenna feeds my two when nobody's looking. Don't tell."],
                   "bump": "Oh! Sorry—sorry—watch where you're going!", "loiter": "Sorry—do you want something?"},
    "sw_c_aldo": {"greet": ["Ahoy, landlubber! Sit, I'll tell you of Kestrel Point.", "Evening, lad. Fair wind?"],
                  "cold": "Bilge rat. Steer clear of my bench.",
                  "antag1": "Mind your rigging, lad.", "antag2": "I've keel-hauled bigger mouths than yours.",
                  "defuse": "Aye. Calm seas. Calm seas.",
                  "rumor": ["In my day a barge sinking meant a hard week, not a riot.",
                            "Brannoc's lot are rigging for something tonight. Smell it in the wind."],
                  "bump": "Avast! Watch your bow, lad!", "loiter": "You hoverin' like a gull, lad. Sit or sail."},
    "sw_c_sorcha": {"greet": ["Quarter to seven, courier! Ale's poured if you're quick!",
                              "Evening! Hot stout inside, hurry now!"],
                    "cold": "No ale for you tonight. Out.",
                    "antag1": "Hey! Not on my porch!", "antag2": "Out before I fetch the Watch—or worse, Aldo!",
                    "defuse": "Fine. Ten to seven and I've no time for grudges.",
                    "rumor": ["Corwen shook me down for a writ last week. A writ! For a tavern!",
                              "Aldo's told that storm story nine times tonight. Nine."],
                    "bump": "Oi! I've trays, courier!", "loiter": "In or out, courier? It's nearly the bell!"},
    "sw_c_eamon": {"greet": ["*whistles* Good evening, most correct of you to stop.",
                             "A fine evening for lanterns, wouldn't you say? *whistles*"],
                   "cold": "Ah. You. *the whistle stops*",
                   "antag1": "Most uncivil. *whistles nervously*", "antag2": "The Watch hears things, you know. Things!",
                   "defuse": "Quite right, quite right. *whistles*",
                   "rumor": ["One hears so much, trimming wicks. So very much. *whistles*",
                             "The dockers talk loud when they think lanterns can't hear."],
                   "bump": "Mind the wick! Most incorrect!", "loiter": "Is there something you need, friend? *whistle*"},
    "sw_c_magda": {"greet": ["Eels? Ask Bram why his barrels clank.", "Croak. A courier. Una's grandson ran messages too."],
                   "cold": "Gossip says you're trouble. Gossip's usually right.",
                   "antag1": "Croak. Brave words for a stranger.", "antag2": "The harbor's deep, courier. Ask anyone.",
                   "defuse": "Maybe. Maybe not. Fine.",
                   "rumor": ["Ask Corwen what a writ costs after dark. Croak.",
                             "Gossip says the Sergeant's brother owes the pier crews."],
                   "bump": "Croak! Mind the barrels!", "loiter": "Watching me? Watch Corwen instead."},
    "sw_c_una": {"greet": ["Evening, child. The tide's turning.", "Ah. A stranger's knot. Sit, if your mother taught you."],
                 "cold": "A crooked net catches its weaver.",
                 "antag1": "Sharp tongues cut their own lines, child.",
                 "antag2": "The sea takes the loud ones first.",
                 "defuse": "Calm water mends torn nets.",
                 "rumor": ["Red sky, early bell. And Orrin's girl swings lanterns at boats.",
                           "My grandson Fiach runs with Brannoc. A tide with no moon."],
                 "bump": "Mind an old woman, child!", "loiter": "Staring won't untangle the net, child."},
}

KAEL_LINES: dict[str, str] = {
    "greet": "Evening.", "antagonize": "Got a problem?", "defuse": "Easy. Nobody needs trouble tonight.",
    "inquire": "What's going on around here?", "pay": "Here. Three silver. Leave them be.",
}
STANDOFF_LINES: dict[str, tuple[str, str, str]] = {
    "sw_g_ysolde": ("Sheathe that steel, courier. Last warning.", "Drop it now or answer to the Watch!",
                    "Sensible. Keep it that way. Understood?"),
    "sw_g_harl": ("Eh? Put that away before my knees get involved.", "Drop it! Drop it now, eh!",
                  "Eh? Good. Nobody wants paperwork."),
    "sw_g_pell": ("S-sheathe that steel! By the law! Please!", "Drop it now or answer to the Watch! Sorry!",
                  "Thank you. Really. Thank you."),
    "sw_g_corwen": ("Steel on the quay is a fee you can't afford.", "Drop it now or answer to the Watch!",
                    "Wise. No fee this time."),
}
CIVILIAN_UNEASE: tuple[str, ...] = ("Steel out... easy, now.", "Somebody fetch the Watch, he's got a blade!",
                                    "Back away, back away...", "Not near my stall with that!")
WITNESS_SHOUTS: dict[str, str] = {
    "assault": "Watch! Watch! The courier's cutting folk on the quay!",
    "knockout": "Murder! Watch! He's put someone down!",
    "guard_assault": "He's struck the Watch! Ring the bell!",
    "shove": "Watch! The courier's shoving folk about!",
    "theft": "Thief! He's into the Guild's barley!",
    "threats": "Watch! This courier's threatening me!",
    "brawl": "Fight! Fight on the quay! Watch!",
}
CURFEW_HAILS: dict[str, str] = {
    "sw_g_ysolde": "Halt. Curfew's rung—writ, or four silver. Now.",
    "sw_g_harl": "Eh? Halt! Curfew's rung—show a watch-writ or pay the 4s fine.",
    "sw_g_pell": "H-halt! Curfew's rung—show a watch-writ or pay the 4s fine! By the law!",
    "sw_g_corwen": "Halt. Curfew's rung. Writ or four silver. Or a quieter fee.",
}
ARREST_HAILS: dict[str, str] = {
    "sw_g_ysolde": "You. {crime}. {bounty} silver or the cells. Choose.",
    "sw_g_harl": "Eh? You're the one. {bounty} silver, or I drag you—knees and all.",
    "sw_g_pell": "You're under arrest! {crime}! Pay {bounty} silver or— or come quietly! Please!",
    "sw_g_corwen": "{crime}. The fee is {bounty} silver. Pay it.",
}
SETTLE_LINES: dict[str, str] = {
    "sw_g_ysolde": "Fine's paid. Walk on. Understood?",
    "sw_g_harl": "Eh? Paid up. Off you go, then.",
    "sw_g_pell": "Paid in full! By the law you're free! Sorry—free to go!",
    "sw_g_corwen": "Fee received. You were never here.",
}
EVENT_INQUIRY: dict[str, str] = {
    "ration_flareup": "Ration row at Osric's counter again. Barley's twelve a sack, and Brannoc's had enough.",
    "silver_handoff": "Osric and Harl? Behind the shed? Thick as thieves, that pair.",
    "informer_trail": "The lamplighter's sniffing round Brannoc again. Whistling means he's listening.",
    "smuggler_signal": "Lantern swinging on the pier? That's no lighthouse. That's Magda.",
    "wenna_charity": "Wenna's feeding Nessa's two again. Don't tell the Guild.",
    "watch_inspection": "The Sergeant's drilling the rookie. Poor lad recites the law in his sleep.",
    "harl_shakedown": "Harl's inventing fees again. 'Curfew fee' my foot.",
    "curfew_sweep": "Bell's rung. The Watch is sweeping the quays. Got a writ?",
}
CURFEW_INQUIRY: dict[str, str] = {
    "guard": "Curfew law: quays clear, writs on demand, four silver fine.",
    "merchant": "Bell's rung. Shutters down. Get a writ or get home.",
    "civilian": "After the bell the Watch fines anyone without a writ. Four silver.",
}


def npc_line(nid: str, key: str, k: int = 0, default: str = "") -> str:
    bank = NPC_LINES.get(nid, {})
    v = bank.get(key)
    if isinstance(v, list):
        return v[k % len(v)] if v else default
    return v or default


def mock_social_line(nid: str, verb: str, *, trust: float, grudge: float, rung: int = 1, k: int = 0) -> str:
    """Canon reply for a social verb (shared with ``SaltmereMockBrain``)."""
    if verb == "greet":
        return npc_line(nid, "cold") if grudge >= 0.35 and grudge > trust else npc_line(nid, "greet", k)
    if verb == "antagonize":
        return npc_line(nid, "antag2" if rung >= 2 else "antag1")
    if verb == "defuse":
        return npc_line(nid, "defuse")
    if verb == "inquire":
        return npc_line(nid, "rumor", k)
    return npc_line(nid, "greet", k)


# ======================================================================================================
# Law system
# ======================================================================================================
@dataclass
class Witness:
    nid: str
    crime: str
    level: int
    start_tick: int
    lkp: Vec2
    state: str = "reporting"          # reporting | intimidated | reported | silenced
    target_guard: Optional[str] = None
    target_pos: Vec2 = BELL_POS


@dataclass
class Standoff:
    guard: str
    start_tick: int
    stage: int = 1
    last_seen_tick: int = 0


class LawSystem:
    """Heat / witnesses / search / standoffs / curfew writs / bumps / loitering / social verbs."""

    def __init__(self, host: "SaltmereGameEngine") -> None:
        self.host = host
        self.reset()

    def reset(self) -> None:
        self.heat_level = 0
        self.heat_state = "clear"
        self.bounty = 0
        self.crime_label = ""
        self.crime_kind = ""
        self.search_progress = 0.0
        self.lkp: Optional[Vec2] = None
        self.witnesses: dict[str, Witness] = {}
        self.aware_guards: set[str] = set()
        self.bounty_knowers: set[str] = set()
        self.knowers: set[str] = set()
        self.last_seen_tick = -10**9
        self.search_start_tick = -1
        self.last_crime_tick = -10**9
        self._last_raise_tick = -10**9
        self.standoffs: dict[str, Standoff] = {}
        self.standoff_tolerant: dict[str, int] = {}
        self.curfew_hail: Optional[dict[str, Any]] = None
        self.curfew_cool_until = -1
        self.bumps: dict[str, list[int]] = {}
        self.bump_cool: dict[str, int] = {}
        self.loiter: dict[str, int] = {}
        self.loiter_cool: dict[str, int] = {}
        self._kael_trail: list[tuple[int, float, float]] = []
        self.rungs: dict[str, tuple[int, int]] = {}
        self.provoked: set[str] = set()
        self.passing_cool: dict[str, int] = {}
        self.next_passing_tick = 0
        self.next_unease_tick = 0
        self.unease_cool: dict[str, int] = {}
        self.arrest_hail_tick: dict[str, int] = {}
        self.pending_social: dict[str, tuple[str, int, int]] = {}
        self.rot: dict[str, int] = {}
        self.hush_paid: set[str] = set()
        self.log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    @property
    def world(self) -> Any:
        return self.host.built.world

    def _k(self, key: str) -> int:
        v = self.rot.get(key, 0)
        self.rot[key] = v + 1
        return v

    def card(self, nid: str) -> Any:
        return self.host.built.cards_by_npc[nid]

    def first(self, nid: str) -> str:
        return self.card(nid).name.split()[0]

    def is_guard(self, nid: str) -> bool:
        return nid in GUARDS

    def bravery(self, nid: str) -> float:
        st = self.host.combat.npcs.get(nid)
        return float(st.bravery) if st is not None else 0.5

    def down(self, nid: str) -> bool:
        return self.host.combat.is_npc_down(nid)

    def bark(self, nid: str, text: str, *, tone: str = "bark", partner: Optional[str] = "player",
             loud: bool = False) -> bool:
        if self.down(nid):
            return False
        return self.host.emit_ambient_speech(nid, text, tone=tone, partner_id=partner, loud=loud)

    def remember(self, nid: str, text: str, valence: float, salience: float = 0.5,
                 tags: tuple[str, ...] = ()) -> None:
        a = self.host.built.harness.agents.get(nid)
        if a is None:
            return
        a.memory.log_player_episode(text, self.world.tick, salience=salience, valence=valence, tags=tags)
        self.host._slow_meta_dirty.add(nid)

    def publish(self, nid: str, intent: str, target_pos: Vec2, *, target_id: Optional[str] = "player",
                esc: EscalationStage = EscalationStage.WARNING_DEFUSABLE, aggression: float = 0.5,
                fear: float = 0.2) -> None:
        a = self.host.built.harness.agents.get(nid)
        if a is None:
            return
        t = self.world.tick
        x = min(max(float(target_pos[0]), 0.5), 19.5)
        y = min(max(float(target_pos[1]), 2.4), 19.5)
        a.bus.publish_intent(IntentPacket(
            mode="silent", intent=intent, escalation=esc,
            stance={"fear": fear, "trust": 0.2, "urgency": 0.9, "aggression": aggression},
            target_id=target_id, target_pos=(x, y), say=None, issued_tick=t, game_action=GameAction()), t)

    def calm_intent(self, nid: str) -> None:
        a = self.host.built.harness.agents.get(nid)
        if a is None:
            return
        t = self.world.tick
        b = self.world.bodies[nid]
        a.bus.publish_intent(IntentPacket(
            mode="silent", intent="hold_position", escalation=EscalationStage.ROUTINE_AMBIENT,
            stance={"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0},
            target_id=None, target_pos=(b.x, b.y), say=None, issued_tick=t, game_action=GameAction()), t)

    def heat_event(self, kind: str, **kw: Any) -> None:
        msg = {"type": "heat_event", "kind": kind, "tick": self.world.tick, **self.wire(), **kw}
        self.log.append(msg)
        if len(self.log) > 100:
            del self.log[:-100]
        self.host._broadcast(msg)

    # ------------------------------------------------------------------ queries (other systems)
    def npc_busy(self, nid: str) -> bool:
        w = self.witnesses.get(nid)
        if w is not None and w.state == "reporting":
            return True
        if nid in self.standoffs:
            return True
        if self.curfew_hail is not None and self.curfew_hail.get("guard") == nid:
            return True
        if nid in self.aware_guards and self.heat_level > 0 and self.heat_state in ("wanted", "searching"):
            return True
        return False

    def npc_knows_wanted(self, nid: str) -> bool:
        return (self.heat_level > 0 or self.bounty > 0) and (nid in self.knowers or nid in self.aware_guards
                                                              or nid in self.bounty_knowers)

    def share_knowledge(self, src: str, dst: str) -> None:
        if self.npc_knows_wanted(src):
            self.knowers.add(dst)
            if self.is_guard(dst) and self.heat_level > 0:
                self.aware_guards.add(dst)
                self.bounty_knowers.add(dst)

    def npc_meta_override(self, nid: str) -> Optional[tuple[str, str, str]]:
        w = self.witnesses.get(nid)
        if w is not None:
            if w.state == "reporting":
                return ("Running to fetch the Watch!", "witness_running", "fearful")
            if w.state == "intimidated":
                return ("Keeping quiet after a warning", "idle", "fearful")
        so = self.standoffs.get(nid)
        if so is not None:
            return ("Facing down a drawn blade", "confronting", "tense") if so.stage == 1 else \
                ("Truncheon out, closing in", "confronting", "angry")
        if self.curfew_hail is not None and self.curfew_hail.get("guard") == nid:
            return ("Challenging the courier's writ", "confronting", "tense")
        if nid in self.aware_guards and self.heat_level > 0:
            if self.heat_state == "searching":
                return ("Searching for the courier", "searching", "tense")
            if self.heat_state == "wanted":
                return ("Hunting the courier", "searching", "angry")
        return None

    def alert_level(self, nid: str) -> float:
        lvl = 0.0
        try:
            lvl = 0.5 * float(self.world.detection_meter(nid, "player"))
        except Exception:
            lvl = 0.0
        w = self.witnesses.get(nid)
        if w is not None and w.state == "reporting":
            lvl = max(lvl, 0.8)
        so = self.standoffs.get(nid)
        if so is not None:
            lvl = max(lvl, 0.45 if so.stage == 1 else 0.75)
        if self.curfew_hail is not None and self.curfew_hail.get("guard") == nid:
            lvl = max(lvl, 0.5)
        if nid in self.aware_guards and self.heat_level > 0:
            if self.heat_state == "wanted":
                lvl = max(lvl, 0.7 + 0.1 * self.heat_level)
            elif self.heat_state == "searching":
                lvl = max(lvl, 0.2 + 0.6 * self.search_progress)
        return round(min(1.0, lvl), 2)

    def npc_wire(self, nid: str) -> dict[str, Any]:
        w = self.witnesses.get(nid)
        ws = w.state if w is not None and w.state in ("reporting", "intimidated") else ""
        return {"witness_state": ws, "alert_level": self.alert_level(nid)}

    def wire(self) -> dict[str, Any]:
        return {
            "level": int(self.heat_level),
            "state": self.heat_state,
            "bounty": int(self.bounty),
            "crime": self.crime_label,
            "search_progress": round(float(self.search_progress), 3),
            "witness_count": sum(1 for w in self.witnesses.values() if w.state == "reporting"),
            "lkp": [round(self.lkp[0], 2), round(self.lkp[1], 2)] if self.lkp is not None else None,
        }

    def l3_lines(self, nid: str) -> list[str]:
        t = self.world.tick
        out: list[str] = []
        ps = self.pending_social.get(nid)
        if ps is not None and t - ps[1] <= 30 * 10:
            verb, _tick, rung = ps
            desc = {"greet": "greeted you", "antagonize": f"provoked you (rung {rung} of 3)",
                    "defuse": "is trying to calm things down", "inquire": "asked you what's going on",
                    "pay": "offered silver"}.get(verb, verb)
            out.append(f"[SOCIAL] verb={verb} Kael just {desc}.")
        w = self.witnesses.get(nid)
        if w is not None and w.state == "reporting":
            out.append(f"You saw the courier commit {CRIME_LABEL.get(w.crime, w.crime).lower()}; "
                       "you're running to the Watch.")
        elif self.npc_knows_wanted(nid):
            lk = f" Last known near ({self.lkp[0]:.0f}, {self.lkp[1]:.0f})." if self.lkp is not None and \
                self.is_guard(nid) else ""
            out.append(f"Watch: the courier Kael is {HEAT_TITLES.get(self.heat_level, 'owing a fine').lower()} "
                       f"for {self.crime_label.lower() or 'a crime'} ({self.bounty}s).{lk}")
        if nid in self.standoffs:
            out.append("Kael has a blade drawn in front of you; you've ordered him to sheathe it.")
        if self.curfew_hail is not None and self.curfew_hail.get("guard") == nid:
            out.append("You've hailed Kael for walking after the curfew bell without a writ.")
        return out

    # ------------------------------------------------------------------ crime & heat
    def report_crime(self, kind: str, victim: Optional[str], origin: Vec2, t: Optional[int] = None) -> list[str]:
        """Zero-telepathy crime intake: only NPCs who see Kael / hear the act learn of it."""
        w = self.world
        t = w.tick if t is None else t
        if victim in GUARDS and kind in ("assault", "shove", "brawl"):
            kind = "guard_assault" if kind == "assault" else kind
        level = CRIME_LEVEL.get(kind, 1)
        self.last_crime_tick = t
        pb = w.bodies["player"]
        events = getattr(self.host, "world_events", None)
        distracted = events.distracted if events is not None else set()
        guards_saw: list[str] = []
        new_witnesses: list[str] = []
        for nid in CAST_ORDER:
            if self.down(nid):
                continue
            nb = w.bodies[nid]
            sees = _dist(nb.pos, pb.pos) <= 12.0 and w.can_see(nid, "player")
            hears = w.audible(nb.pos, origin, 8.5)
            if not (sees or hears):
                continue
            if nid in distracted and nid != victim and not sees:
                continue
            self.knowers.add(nid)
            if self.is_guard(nid):
                if nid in self.host.combat.hostile_npcs and nid == victim:
                    guards_saw.append(nid)
                    continue
                guards_saw.append(nid)
                continue
            if nid == victim or nid in NON_REPORTERS or nid in self.host.combat.hostile_npcs:
                continue
            if nid in self.witnesses and self.witnesses[nid].state == "reporting":
                continue
            if len([x for x in self.witnesses.values() if x.state == "reporting"]) >= 3:
                continue
            lkp = (pb.x, pb.y) if sees else origin
            self._add_witness(nid, kind, level, lkp, t)
            new_witnesses.append(nid)
        if guards_saw:
            self.raise_heat(level, kind, (pb.x, pb.y), guards_saw, t, source="guard")
        if new_witnesses or guards_saw:
            self.heat_event("crime", crime_kind=kind, witnesses=new_witnesses, guards=guards_saw)
        return new_witnesses

    def _add_witness(self, nid: str, kind: str, level: int, lkp: Vec2, t: int) -> Witness:
        wt = Witness(nid, kind, level, t, lkp)
        self._retarget(wt)
        self.witnesses[nid] = wt
        self.knowers.add(nid)
        if self.heat_level == 0:
            self.heat_state = "witness"
            self.crime_label = CRIME_LABEL.get(kind, kind)
            self.crime_kind = kind
        self.host.social.on_player_engaged(nid)
        self.bark(nid, WITNESS_SHOUTS.get(kind, "Watch! Watch!"), tone="shout", partner=None, loud=True)
        self.publish(nid, "flee", wt.target_pos, target_id=None, fear=0.85, aggression=0.0)
        return wt

    def _retarget(self, wt: Witness) -> None:
        """Run toward the Watchman THIS witness believes is nearest (own BeliefView), else the curfew bell."""
        w = self.world
        a = self.host.built.harness.agents.get(wt.nid)
        me = w.bodies[wt.nid].pos
        best: Optional[tuple[float, str, Vec2]] = None
        if a is not None and a.view is not None:
            for g in GUARDS:
                if self.down(g) or g in self.host.combat.hostile_npcs:
                    continue
                ent = a.view.entities.get(g)
                if ent is None:
                    continue
                pos = (float(ent.position[0]), float(ent.position[1]))
                d = _dist(me, pos)
                if best is None or d < best[0]:
                    best = (d, g, pos)
        if best is not None and best[0] < _dist(me, BELL_POS) + 3.0:
            wt.target_guard, wt.target_pos = best[1], best[2]
        else:
            wt.target_guard, wt.target_pos = None, BELL_POS

    def raise_heat(self, level: int, kind: str, lkp: Vec2, guards: list[str], t: int, *, source: str) -> None:
        prev = self.heat_level
        new = max(level, self.heat_level)
        if self.heat_level > 0 and level >= 2 and source not in ("standoff", "bell", "witness") and \
                t - self._last_raise_tick > 300:
            new = min(3, max(new, self.heat_level + 1))
        self._last_raise_tick = t
        self.heat_level = new
        self.bounty = max(self.bounty, BOUNTY[new])
        self.crime_label = CRIME_LABEL.get(kind, kind)
        self.crime_kind = kind
        self.heat_state = "wanted"
        self.search_progress = 1.0
        self.search_start_tick = -1
        self.lkp = (round(lkp[0], 2), round(lkp[1], 2))
        self.last_seen_tick = t
        for g in guards:
            if not self.down(g):
                self.aware_guards.add(g)
                self.bounty_knowers.add(g)
                self.knowers.add(g)
        if new > prev:
            self.host._add_journal("heat", f"Heat {new}: {HEAT_TITLES[new]}",
                                   f"The Watch wants you for {self.crime_label.lower()}. Fine: {self.bounty} silver. "
                                   "Break their line of sight, or settle up (surrender) with a Watchman.")
            self.heat_event("heat_up", source=source, guards=list(guards))
        if new >= 3:
            for g in self.aware_guards:
                if not self.down(g) and self.world.can_see(g, "player"):
                    self.host.combat.make_hostile(g, "lockdown", t)

    def _report(self, wt: Witness, t: int, *, bell: bool) -> None:
        w = self.world
        wt.state = "reported"
        me = w.bodies[wt.nid].pos
        informed: list[str] = []
        if bell:
            w.emit_sound(wt.nid, "shout", BELL_POS, {"kind_detail": "alarm_bell", "tags": {"alarm": True}},
                         radius=16.0)
            self.host._broadcast({"type": "acoustic_ring", "tick": t, "x": BELL_POS[0], "y": BELL_POS[1],
                                  "radius": 16.0, "kind": "bell", "source_id": wt.nid,
                                  "label": f"{self.first(wt.nid)} rings the bell!"})
            for g in GUARDS:
                if not self.down(g) and w.audible(w.bodies[g].pos, BELL_POS, 16.0):
                    informed.append(g)
        else:
            self.bark(wt.nid, f"Watchman! The courier—{CRIME_LABEL.get(wt.crime, wt.crime).lower()}! "
                              "By the stalls!", tone="heated", partner=wt.target_guard)
            for g in GUARDS:
                if not self.down(g) and w.audible(w.bodies[g].pos, me, 9.0):
                    informed.append(g)
        self.calm_intent(wt.nid)
        if informed:
            self.raise_heat(wt.level, wt.crime, wt.lkp, informed, t, source="bell" if bell else "witness")
            self.heat_event("reported", witness=wt.nid, guards=informed, bell=bell)

    def surrender(self) -> bool:
        w = self.world
        t = w.tick
        pb = w.bodies["player"]
        hail = self.curfew_hail
        owed = self.bounty if self.bounty > 0 else (BOUNTY[self.heat_level] if self.heat_level > 0 else 0)
        if owed <= 0 and hail is not None:
            owed = CURFEW_FINE
        if owed <= 0:
            self.host._broadcast({"type": "toast", "kind": "info", "text": "You owe the Watch nothing."})
            return False
        guard: Optional[str] = None
        best = SURRENDER_RADIUS_M
        for g in GUARDS:
            if self.down(g):
                continue
            d = _dist(w.bodies[g].pos, pb.pos)
            if d <= best:
                best, guard = d, g
        if guard is None:
            self.host._broadcast({"type": "toast", "kind": "warn",
                                  "text": "No Watchman close enough to settle with."})
            return False
        if self.heat_level >= 3 and guard in self.host.combat.hostile_npcs:
            self.host._broadcast({"type": "toast", "kind": "danger",
                                  "text": "Harbor lockdown: the Watch won't parley. Break their line of sight."})
            return False
        paid = min(owed, self.host.player_silver)
        self.host.player_silver -= paid
        for g in GUARDS:
            if g in self.host.combat.hostile_npcs:
                self.host.combat.calm(g)
            self.living_clear(g)
            if g in self.aware_guards:
                self.calm_intent(g)
        self.bark(guard, SETTLE_LINES.get(guard, "Fine's paid."), tone="casual")
        self.host._add_journal("law", "Settled with the Watch",
                               f"Paid {paid} silver to {self.card(guard).name}"
                               + (f" ({owed - paid}s short—they took what you had)" if paid < owed else "")
                               + ". Your record on the quay is clean again.")
        self.host._broadcast({"type": "toast", "kind": "coin", "text": f"Paid the Watch {paid}s."})
        self._clear_heat(keep_bounty=False)
        self.curfew_hail = None
        self.curfew_cool_until = t + 30 * 120
        self.heat_event("surrender", paid=paid, guard=guard)
        return True

    def living_clear(self, nid: str) -> None:
        self.host.living.clear_override(nid, "law")
        self.host.living.clear_override(nid, "law:hunt")

    def _clear_heat(self, *, keep_bounty: bool) -> None:
        for wt in self.witnesses.values():
            if wt.state == "reporting":
                self.calm_intent(wt.nid)
        self.witnesses.clear()
        for g in list(self.aware_guards):
            self.living_clear(g)
        self.aware_guards.clear()
        self.standoffs.clear()
        self.heat_level = 0
        self.heat_state = "clear"
        self.search_progress = 0.0
        self.search_start_tick = -1
        if not keep_bounty:
            self.bounty = 0
            self.bounty_knowers.clear()
            self.knowers.clear()
            self.crime_label = ""
            self.crime_kind = ""
            self.lkp = None

    # ------------------------------------------------------------------ per tick
    def update(self, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        downed = self.host.combat.downed
        self._tick_witnesses(t)
        if (t % 3) == 0:
            self._tick_pursuit(t)
        if downed:
            if self.standoffs:
                for g in list(self.standoffs):
                    self._end_standoff(g, t, sheathed=False, silent=True)
            return
        if (t % 3) == 1:
            self._tick_standoffs(t)
        if (t % 6) == 2:
            self._tick_curfew(t)
        if (t % 6) == 3:
            self.tick_unease(t)
        self._tick_bumps(t, pb)
        if (t % 6) == 4:
            self._tick_loiter(t, pb)
        if (t % 10) == 5:
            self._tick_passing(t, pb)

    # witnesses --------------------------------------------------------------------------------
    def _tick_witnesses(self, t: int) -> None:
        if not self.witnesses:
            return
        w = self.world
        for nid, wt in list(self.witnesses.items()):
            if wt.state != "reporting":
                if wt.state == "intimidated" and t - wt.start_tick > 30 * 60:
                    self.witnesses.pop(nid, None)
                continue
            if self.down(nid) or nid in self.host.combat.hostile_npcs:
                self.witnesses.pop(nid, None)
                continue
            me = w.bodies[nid].pos
            if t - wt.start_tick > WITNESS_TIMEOUT_TICKS:
                wt.state = "silenced"
                self.calm_intent(nid)
                continue
            # Physical arrival: any (conscious, non-hostile) Watchman within arm's reach hears the report.
            for g in GUARDS:
                if self.down(g) or g in self.host.combat.hostile_npcs:
                    continue
                if _dist(me, w.bodies[g].pos) <= 1.9:
                    wt.target_guard = g
                    self._report(wt, t, bell=False)
                    break
            if wt.state != "reporting":
                continue
            if wt.target_guard is None and _dist(me, BELL_POS) <= 1.4:
                self._report(wt, t, bell=True)
                continue
            if (t - wt.start_tick) % 10 == 0:
                if (t - wt.start_tick) % 60 == 0:
                    self._retarget(wt)
                self.publish(nid, "flee", wt.target_pos, target_id=None, fear=0.85, aggression=0.0)
        if self.heat_level == 0 and self.heat_state == "witness" and \
                not any(x.state == "reporting" for x in self.witnesses.values()):
            self.heat_state = "clear"
            self.heat_event("witnesses_gone")

    # pursuit / search -----------------------------------------------------------------------------
    def _tick_pursuit(self, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        if self.heat_level <= 0:
            if self.bounty > 0 and not self.host.combat.downed and (t % 15) == 0:
                for g in self.bounty_knowers:
                    if self.down(g) or g in self.host.combat.hostile_npcs:
                        continue
                    gb = w.bodies[g]
                    if _dist(gb.pos, pb.pos) <= 8.0 and w.can_see(g, "player"):
                        self.raise_heat(1, self.crime_kind or "curfew", pb.pos, [g], t, source="recognized")
                        self.bark(g, "You! There's a fine on your head, courier!", tone="heated")
                        break
            return
        if not self.aware_guards:
            return
        seers = [g for g in self.aware_guards if not self.down(g) and
                 _dist(w.bodies[g].pos, pb.pos) <= 14.0 and w.can_see(g, "player")]
        if seers and not self.host.combat.downed:
            self.last_seen_tick = t
            self.lkp = (round(pb.x, 2), round(pb.y, 2))
            if self.heat_state != "wanted":
                self.heat_state = "wanted"
                self.search_progress = 1.0
                self.search_start_tick = -1
                self.heat_event("spotted", guards=seers)
            if self.heat_level >= 3:
                for g in seers:
                    self.host.combat.make_hostile(g, "lockdown", t)
        elif t - self.last_seen_tick >= LOST_SIGHT_TICKS:
            if self.heat_state != "searching":
                self.heat_state = "searching"
                self.search_start_tick = t
                self.heat_event("searching")
            self.search_progress = max(0.0, 1.0 - (t - self.search_start_tick) / SEARCH_TICKS)
            if self.search_progress <= 0.0:
                lvl = self.heat_level
                self.heat_event("stand_down", previous_level=lvl)
                for g in list(self.aware_guards):
                    self.calm_intent(g)
                    if g in self.host.combat.hostile_npcs:
                        self.host.combat.calm(g)
                keep = lvl >= 2
                self._clear_heat(keep_bounty=keep)
                self.host._add_journal("law", "The Watch Lost Your Trail",
                                       "The search swept past and the Watch stood down."
                                       + (f" The {self.bounty}s fine still stands." if keep and self.bounty else ""))
                return
        if (t % 30) == 0 and self.lkp is not None:
            k = 0
            for g in sorted(self.aware_guards):
                if self.down(g) or g in self.host.combat.hostile_npcs:
                    continue
                gb = w.bodies[g]
                if g in seers:
                    self.publish(g, "approach", pb.pos, aggression=0.6)
                    if _dist(gb.pos, pb.pos) <= 2.6 and self.heat_level <= 2 and \
                            t - self.arrest_hail_tick.get(g, -10**9) > 30 * 30:
                        self.arrest_hail_tick[g] = t
                        self.bark(g, ARREST_HAILS[g].format(crime=self.crime_label, bounty=self.bounty),
                                  tone="heated")
                else:
                    ang = ((t // 90) + k * 2) * (math.pi / 3)
                    r = 1.5 + 1.5 * (1.0 - self.search_progress)
                    sp = (self.lkp[0] + r * math.cos(ang), self.lkp[1] + r * math.sin(ang))
                    self.publish(g, "investigate_lkp", sp, aggression=0.4)
                k += 1

    # standoffs --------------------------------------------------------------------------------
    def _tick_standoffs(self, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        if not pb.armed:
            for g in list(self.standoffs):
                self._end_standoff(g, t, sheathed=True)
            return
        if self.heat_level >= 3 or t - self.last_crime_tick < 300 or self.host.combat.hostile_npcs:
            return
        for g in GUARDS:
            if self.down(g) or g in self.host.combat.hostile_npcs or t < self.standoff_tolerant.get(g, -1):
                continue
            gb = w.bodies[g]
            d = _dist(gb.pos, pb.pos)
            sees = d <= STANDOFF_SIGHT_M and w.can_see(g, "player")
            so = self.standoffs.get(g)
            if so is None:
                if sees and not self.host.living.is_engaged(g, t):
                    self.standoffs[g] = Standoff(g, t, 1, t)
                    self.host.social.on_player_engaged(g)
                    self.host.living.set_override(g, "law", PRIO_LAW, gb.pos, "Facing down a drawn blade",
                                                  "confronting", "tense", face_target="player", kind="travel")
                    self.bark(g, STANDOFF_LINES[g][0], tone="heated")
                    self.heat_event("standoff", guard=g, stage=1)
                continue
            if sees:
                so.last_seen_tick = t
            elif t - so.last_seen_tick > 90:
                self._end_standoff(g, t, sheathed=False, silent=True)
                continue
            el = t - so.start_tick
            if so.stage == 1 and el >= STANDOFF_STAGE2_TICKS:
                so.stage = 2
                self.host.weapon_drawn_until[g] = t + 300
                gb.armed = True
                self.bark(g, STANDOFF_LINES[g][1], tone="shout", loud=True)
                self.raise_heat(1, "brandish", pb.pos, [g], t, source="standoff")
                self.heat_event("standoff", guard=g, stage=2)
            if so.stage == 2:
                if (t - so.start_tick) % 15 == 1 and d > 1.9:
                    ux, uy = (gb.x - pb.x) / (d or 1.0), (gb.y - pb.y) / (d or 1.0)
                    self.host.living.set_override(g, "law", PRIO_LAW, (pb.x + ux * 1.8, pb.y + uy * 1.8),
                                                  "Truncheon out, closing in", "confronting", "angry",
                                                  face_target="player", kind="travel")
                closing = (pb.vx * (gb.x - pb.x) + pb.vy * (gb.y - pb.y)) / (d or 1.0)
                if el >= STANDOFF_STAGE3_TICKS or (d < 1.6 and closing > 1.2):
                    self._end_standoff(g, t, sheathed=False, silent=True)
                    self.host.combat.make_hostile(g, "standoff", t)
                    self.raise_heat(2, "standoff", pb.pos, [g], t, source="standoff")
                    self.heat_event("standoff", guard=g, stage=3)

    def _end_standoff(self, g: str, t: int, *, sheathed: bool, silent: bool = False) -> None:
        so = self.standoffs.pop(g, None)
        self.host.living.clear_override(g, "law")
        if so is None:
            return
        self.standoff_tolerant[g] = t + 30 * 20
        if sheathed and not silent:
            self.bark(g, STANDOFF_LINES[g][2], tone="casual")
            self.host.weapon_drawn_until.pop(g, None)
            self.world.bodies[g].armed = False
            if self.crime_kind == "brandish" and self.heat_level == 1 and not any(
                    x.state == "reporting" for x in self.witnesses.values()):
                self._clear_heat(keep_bounty=False)
            self.heat_event("standoff", guard=g, stage=0)

    def defuse_standoff(self, g: str, t: int) -> bool:
        so = self.standoffs.get(g)
        if so is None or so.stage >= 3:
            return False
        pb = self.world.bodies["player"]
        pb.armed = False
        self.host._broadcast({"type": "toast", "kind": "info", "text": "You lower your blade and raise an open palm."})
        for other in list(self.standoffs):
            self._end_standoff(other, t, sheathed=True, silent=(other != g))
        return True

    # curfew --------------------------------------------------------------------------------------
    def _tick_curfew(self, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        hail = self.curfew_hail
        if w.world_beat not in ("dusk_curfew", "police_cordon"):
            if hail is not None:
                self._end_hail(t, None)
            return
        if hail is None:
            if t < self.curfew_cool_until or self.heat_level > 0 or self.host.inventory.has("guild_wharf_pass"):
                return
            for g in GUARDS:
                if self.down(g) or g in self.host.combat.hostile_npcs or g in self.standoffs:
                    continue
                gb = w.bodies[g]
                if _dist(gb.pos, pb.pos) <= 7.0 and w.can_see(g, "player"):
                    self.curfew_hail = {"guard": g, "start": t, "deadline": t + CURFEW_WINDOW_TICKS, "seen": t}
                    self.host.social.on_player_engaged(g)
                    self.host.living.set_override(g, "law", PRIO_LAW, gb.pos, "Challenging the courier's writ",
                                                  "confronting", "tense", face_target="player", kind="travel")
                    self.bark(g, CURFEW_HAILS[g], tone="heated")
                    self.host._broadcast({"type": "toast", "kind": "warn",
                                          "text": "Curfew hail! Show a writ, pay 4s (surrender), bribe, defuse—or run."})
                    self.heat_event("curfew_hail", guard=g, deadline=t + CURFEW_WINDOW_TICKS)
                    return
            return
        g = hail["guard"]
        if self.down(g) or g in self.host.combat.hostile_npcs:
            self._end_hail(t, None)
            return
        if self.host.inventory.has("guild_wharf_pass"):
            self.bark(g, "Writ's in order. Move along.", tone="casual")
            self._end_hail(t, "pass")
            return
        gb = w.bodies[g]
        if w.can_see(g, "player"):
            hail["seen"] = t
        fled = _dist(gb.pos, pb.pos) > 10.0 or t - hail["seen"] > 75
        if fled or t >= hail["deadline"]:
            self.bark(g, "Stop! Curfew-breaker!" if fled else "Time's up. You're coming to the post.",
                      tone="shout", loud=True)
            self._end_hail(t, "defied")
            self.raise_heat(1, "curfew", (pb.x, pb.y) if not fled else w.bodies["player"].pos, [g], t,
                            source="curfew")

    def _end_hail(self, t: int, how: Optional[str]) -> None:
        hail = self.curfew_hail
        self.curfew_hail = None
        self.curfew_cool_until = t + 30 * (90 if how in ("pass", "paid", "bribed", "defused") else 30)
        if hail is not None:
            self.host.living.clear_override(hail["guard"], "law")
            if how is not None:
                self.heat_event("curfew_resolved", how=how, guard=hail["guard"])

    # bumps / loitering / passing greetings ----------------------------------------------------------
    def _tick_bumps(self, t: int, pb: Any) -> None:
        speed = math.hypot(pb.vx, pb.vy)
        if speed <= BUMP_SPEED:
            return
        hx, hy = pb.vx / speed, pb.vy / speed
        w = self.world
        living = self.host.living
        for nid in CAST_ORDER:
            nb = w.bodies[nid]
            dx, dy = nb.x - pb.x, nb.y - pb.y
            if abs(dx) > BUMP_DIST_M or abs(dy) > BUMP_DIST_M:
                continue
            d = math.hypot(dx, dy)
            if d >= BUMP_DIST_M or t < self.bump_cool.get(nid, -1):
                continue
            # Only trigger a bump if Kael is actually sprinting INTO the NPC (not brushing past sideways/away).
            if d > 1e-4 and (hx * (dx / d) + hy * (dy / d)) < 0.45:
                continue
            if living.combat_busy(nid) or living.is_engaged(nid, t):
                continue
            self.bump_cool[nid] = t + BUMP_COOLDOWN_TICKS
            hist = [x for x in self.bumps.get(nid, []) if t - x <= 30 * 60] + [t]
            self.bumps[nid] = hist
            self.host.recoil_until[nid] = t + 20
            self.host.head_yaw[nid] = math.atan2(pb.y - nb.y, pb.x - nb.x)
            w.set_action(nid, "stumble", 12)
            self.remember(nid, "barged into me on the quay", -0.15, salience=0.3, tags=("bumped",))
            self.host._broadcast({"type": "npc_reaction", "kind": "bump", "npc_id": nid, "tick": t,
                                  "count": len(hist), "pos": [round(nb.x, 2), round(nb.y, 2)]})
            if len(hist) >= 3:
                line = "Do that again and you'll be swimming!" if not self.is_guard(nid) else \
                    "One more shove and it's the cells, courier."
                self.bark(nid, line, tone="heated")
                self.host._broadcast({"type": "camera_shake", "intensity": 4.0, "duration_ms": 140})
                self.remember(nid, "kept shoving into me on purpose", -0.35, salience=0.55, tags=("pestered",))
            else:
                self.bark(nid, npc_line(nid, "bump", default="Watch where you're going!"), tone="bark")

    def _kael_approached(self, t: int, pb: Any) -> bool:
        """Kael walked in / followed recently (an idle courier standing at the spawn isn't stalking anyone)."""
        trail = self._kael_trail
        trail.append((t, pb.x, pb.y))
        while trail and t - trail[0][0] > 30 * 7:
            trail.pop(0)
        path = sum(math.hypot(b[1] - a[1], b[2] - a[2]) for a, b in zip(trail, trail[1:]))
        return path >= 1.2

    def _tick_loiter(self, t: int, pb: Any) -> None:
        w = self.world
        living = self.host.living
        # Never punish Kael for reading or typing a chat reply on the quay.
        if getattr(self.host, "player_typing", False) or (t - getattr(self.host, "last_player_chat_tick", -10**9)) < 30 * 12:
            self.loiter.clear()
            return
        approached = self._kael_approached(t, pb) or pb.armed
        for nid in CAST_ORDER:
            nb = w.bodies[nid]
            d = _dist(nb.pos, pb.pos)
            if d > LOITER_RESET_M:
                self.loiter.pop(nid, None)
                continue
            if d > LOITER_DIST_M or living.is_engaged(nid, t) or living.combat_busy(nid) or \
                    self.npc_busy(nid) or self.host.combat.hostile_npcs:
                continue
            facing = abs(math.remainder(math.atan2(nb.y - pb.y, nb.x - pb.x) - pb.facing, math.tau)) <= 0.8
            if not (approached and facing):
                continue
            acc = self.loiter.get(nid, 0) + 6
            self.loiter[nid] = acc
            if acc < LOITER_TICKS or t < self.loiter_cool.get(nid, -1) or nid in self.host.active_speech:
                continue
            self.loiter[nid] = 0
            self.loiter_cool[nid] = t + 30 * 15
            self.bark(nid, npc_line(nid, "loiter", default="Can I help you?"), tone="bark")
            self.remember(nid, "hovered over me and stared", -0.1, salience=0.25, tags=("pestered",))
            a = self.host.built.harness.agents[nid]
            if a.internal is not None:
                try:
                    a.internal._spike("pestered", t, 1.0)
                except Exception:
                    pass
            if nid in ("sw_m_liesel", "sw_c_nessa", "sw_c_eamon") or self.bravery(nid) < 0.3:
                ux, uy = (nb.x - pb.x) / (d or 1.0), (nb.y - pb.y) / (d or 1.0)
                living.set_override(nid, "loiter", PRIO_LOITER, (nb.x + ux * 1.6, nb.y + uy * 1.6),
                                    "Edging away from the courier", "walking", "nervous", face_target="player",
                                    until_tick=t + 30 * 5)

    def _tick_passing(self, t: int, pb: Any) -> None:
        if t < self.next_passing_tick or math.hypot(pb.vx, pb.vy) < 0.8:
            return
        w = self.world
        living = self.host.living
        for nid in CAST_ORDER:
            nb = w.bodies[nid]
            if abs(nb.x - pb.x) > 3.0 or abs(nb.y - pb.y) > 3.0 or _dist(nb.pos, pb.pos) > 3.0:
                continue
            if t < self.passing_cool.get(nid, -1) or nid in self.host.active_speech or \
                    not living.available(nid, t) or self.host.social.in_convo(nid):
                continue
            if not w.can_see(nid, "player"):
                continue
            line = self._passing_line(nid)
            if line is None:
                continue
            self.passing_cool[nid] = t + 30 * 45
            self.next_passing_tick = t + 30 * 4
            self.bark(nid, line, tone="bark")
            return

    def _passing_line(self, nid: str) -> Optional[str]:
        a = self.host.built.harness.agents[nid]
        rel = a.memory.relationship("player")
        tags: set[str] = set()
        for m in list(getattr(a.memory, "hot_player_memories", ()))[:4]:
            tags.update(getattr(m, "tags", ()))
        first = "love" if nid == "sw_m_wenna" else "courier"
        if "assault" in tags or "knockout" in tags or rel.grudge >= 0.45:
            return {"guard": "I remember your face, courier.", "merchant": "Keep walking. Nothing for you here."}\
                .get(self.card(nid).archetype.value, "That's the one. Keep away from me.")
        if "gift" in tags or "helped" in tags or rel.trust >= 0.3:
            if nid == "sw_c_nessa":
                return "Bless you again, courier. My two ate tonight."
            if nid == "sw_c_sorcha":
                return "There's my favorite courier! First ale's on the house!"
            return f"Evening, {first}. Good to see a friendly face."
        if "warm_trade" in tags or "purchase" in tags:
            return f"Back for more, {first}?" if self.card(nid).archetype is Archetype.MERCHANT else \
                f"Evening, {first}."
        if "bumped" in tags or "pestered" in tags:
            return "Mind yourself this time."
        return None

    # ------------------------------------------------------------------ external hooks
    def on_bribe(self, target: str) -> bool:
        """Kael's 5s bribe action: silence a witness, or settle a corrupt guard's curfew hail."""
        t = self.world.tick
        wt = self.witnesses.get(target)
        if wt is not None and wt.state == "reporting":
            if self.host.player_silver < 5:
                self.host._broadcast({"type": "toast", "kind": "warn", "text": "Not enough silver (need 5s)."})
                return True
            self.host.player_silver -= 5
            wt.state = "silenced"
            self.calm_intent(target)
            self.bark(target, "...I didn't see a thing. Not a thing.", tone="whisper")
            self.remember(target, "paid me to keep quiet about what I saw", 0.1, salience=0.6,
                          tags=("bribe_paid",))
            self.heat_event("witness_bribed", witness=target)
            return True
        hail = self.curfew_hail
        if hail is not None and hail["guard"] == target and target in CORRUPT_GUARDS:
            if self.host.player_silver < 5:
                return False
            self.host.player_silver -= 5
            self.bark(target, "Eh? Writ's... in order. Off you go." if target == "sw_g_harl" else
                      "Fee received. You were never here.", tone="whisper")
            self._end_hail(t, "bribed")
            return True
        return False

    def on_item_shown(self, target: str, item_id: str) -> bool:
        hail = self.curfew_hail
        if hail is not None and item_id == "guild_wharf_pass" and hail["guard"] == target:
            self.bark(target, "Writ's in order. Move along.", tone="casual")
            self._end_hail(self.world.tick, "pass")
            return True
        return False

    # ------------------------------------------------------------------ social verbs
    def handle_social(self, verb: str, target_hint: Optional[str]) -> Optional[str]:
        """RDR2-style verb aimed at the NPC Kael faces.  Returns the reply line (None if nothing happened)."""
        h = self.host
        verb = (verb or "").strip().lower()
        if verb not in ("greet", "antagonize", "defuse", "inquire", "pay"):
            h._broadcast({"type": "toast", "kind": "warn", "text": f"Unknown social verb '{verb}'."})
            return None
        if h.combat.downed:
            return None
        target = h._resolve_target(target_hint, max_dist=SOCIAL_RANGE_M)
        if target is None:
            h._broadcast({"type": "toast", "kind": "info", "text": "Nobody close enough for that."})
            return None
        t = self.world.tick
        h.focused_npc_id = target
        live = h.s2_worker.active_backend == "live"
        rung = 0
        if verb == "antagonize":
            prev, last = self.rungs.get(target, (0, -10**9))
            if t - last > 30 * 45:
                prev = 0
            rung = min(3, prev + 1)
            self.rungs[target] = (rung, t)
        self.pending_social[target] = (verb, t, rung)
        # Kael's own words are physically spoken (everyone in earshot perceives them).
        h.built.harness.say("player", KAEL_LINES[verb], {"salience": 0.6, "social": verb},
                            addressed_to=target if live else None)
        h._broadcast({"type": "social_verb", "verb": verb, "target_npc_id": target, "tick": t, "rung": rung})

        line = self._law_social(verb, target, t, rung)
        if line is None:
            line = h.world_events.on_social(verb, target, t)
            if line is not None:
                self._after_social(target, t, engage=True)
                return line
        if line is not None:
            self._after_social(target, t, engage=verb != "antagonize" or rung < 3)
            return line
        if verb == "pay":
            h._broadcast({"type": "toast", "kind": "info", "text": "Nobody's asking you for money right now."})
            return None
        line = self._generic_social(verb, target, t, rung, live)
        self._after_social(target, t, engage=not (verb == "antagonize" and rung >= 3))
        return line

    def _after_social(self, target: str, t: int, *, engage: bool) -> None:
        h = self.host
        h.social.on_player_engaged(target)
        if engage:
            h.living.note_player_engaged(target, t)
        h._slow_meta_dirty.add(target)

    def _law_social(self, verb: str, target: str, t: int, rung: int) -> Optional[str]:
        wt = self.witnesses.get(target)
        if wt is not None and wt.state == "reporting":
            a = self.host.built.harness.agents[target]
            trust = float(a.memory.relationship("player").trust)
            if verb == "defuse":
                if wt.level <= 1 or trust >= 0.2:
                    wt.state = "silenced"
                    self.calm_intent(target)
                    line = "...Alright. Alright. I saw nothing. Just— keep it off the quay."
                    self.bark(target, line, tone="casual")
                    self.remember(target, "talked me out of going to the Watch", 0.15, salience=0.5)
                    self.heat_event("witness_defused", witness=target)
                    return line
                line = "Stay back! I'm telling the Watch!"
                self.bark(target, line, tone="heated")
                return line
            if verb == "antagonize":
                if self.bravery(target) < 0.5:
                    wt.state = "intimidated"
                    wt.start_tick = t
                    self.calm_intent(target)
                    line = "I— I didn't see anything! Please!"
                    self.bark(target, line, tone="casual")
                    self.remember(target, "threatened me into silence", -0.7, salience=0.85, tags=("threat", "hostile"))
                    self.heat_event("witness_intimidated", witness=target)
                    return line
                line = "You don't scare me! Watch! WATCH!"
                self.bark(target, line, tone="shout", loud=True)
                return line
            if verb == "pay":
                return "(bribed)" if self.on_bribe(target) else None
        if verb == "defuse" and target in self.standoffs:
            if self.defuse_standoff(target, t):
                return STANDOFF_LINES[target][2]
        hail = self.curfew_hail
        if hail is not None and hail["guard"] == target:
            if verb == "pay":
                return "(paid)" if self.surrender() else None
            if verb == "defuse":
                trust = float(self.host.built.harness.agents[target].memory.relationship("player").trust)
                if target == "sw_g_pell" or trust >= 0.1:
                    line = "Go on then, quickly—by the law I shouldn't. Sorry." if target == "sw_g_pell" else \
                        "This once. Get off the quay."
                    self.bark(target, line, tone="casual")
                    self._end_hail(t, "defused")
                    return line
                line = "Talk is free. The fine is four."
                self.bark(target, line, tone="heated")
                return line
        if verb in ("inquire", "antagonize") and target in ("sw_m_osric", "sw_g_harl") and \
                "osric_bribe" in self.host.world_events.leverage and target not in self.hush_paid:
            self.hush_paid.add(target)
            amt = 6 if target == "sw_m_osric" else 3
            self.host.player_silver += amt
            line = ("Discretion has a price, and I pay my debts. Six silver—and you saw nothing behind the shed."
                    if target == "sw_m_osric" else
                    "Eh? You saw... Here. Three silver. My knees thank you for your silence.")
            self.bark(target, line, tone="whisper")
            self.remember(target, "knows about the silver behind the shed", -0.4, salience=0.8, tags=("threat",))
            self.host._add_journal("lead", "Hush Money", f"{self.card(target).name} paid you {amt} silver to forget "
                                                         "the hand-off behind the grain shed.")
            self.host._broadcast({"type": "toast", "kind": "coin", "text": f"+{amt} silver hush money"})
            return line
        return None

    def _generic_social(self, verb: str, target: str, t: int, rung: int, live: bool) -> Optional[str]:
        h = self.host
        a = h.built.harness.agents[target]
        rel = a.memory.relationship("player")
        trust, grudge = float(rel.trust), float(rel.grudge)
        line: Optional[str] = None
        tone = "casual"
        if verb == "greet":
            if t - self.rot.get(f"greet_t:{target}", -10**9) < 30 * 30:
                line = "We've said our hellos." if target != "sw_g_pell" else "Hello again! Still hello! Sorry."
            else:
                self.rot[f"greet_t:{target}"] = t
                line = mock_social_line(target, "greet", trust=trust, grudge=grudge, k=self._k(f"greet:{target}"))
                if not (grudge >= 0.35 and grudge > trust):
                    self.remember(target, "greeted me civilly on the quay", 0.3, salience=0.3, tags=("greet",))
        elif verb == "antagonize":
            tone = "heated"
            if rung <= 1:
                line = npc_line(target, "antag1")
                self.remember(target, "needled me on the quay for no reason", -0.4, salience=0.45, tags=("pestered",))
            elif rung == 2:
                line = npc_line(target, "antag2")
                self.remember(target, "threatened me to my face", -0.6, salience=0.6, tags=("threat",))
                if a.internal is not None:
                    try:
                        a.internal._spike("threatened", t, 1.0)
                    except Exception:
                        pass
            else:
                line = self._antagonize_rung3(target, t)
                return line
        elif verb == "defuse":
            prev, _ = self.rungs.get(target, (0, 0))
            calmed = False
            if prev > 0:
                self.rungs.pop(target, None)
                calmed = True
            if target in self.provoked and target in h.combat.hostile_npcs:
                h.combat.calm(target)
                self.provoked.discard(target)
                calmed = True
            if len(self.bumps.get(target, ())) >= 2:
                self.bumps.pop(target, None)
                calmed = True
            line = npc_line(target, "defuse")
            if calmed:
                self.remember(target, "calmed things down after a tense moment", 0.25, salience=0.4)
        elif verb == "inquire":
            ev = h.world_events.nearby_event(self.world.bodies["player"].pos, 10.0)
            if ev is not None and (target in ev.aware or target in ev.participants):
                line = EVENT_INQUIRY.get(ev.event_id, ev.summary)
                h.world_events.lead(f"inquire_{ev.event_id}", f"Asked About: {ev.title}",
                                    f"{self.card(target).name}: \"{line}\"")
            elif self.world.world_beat in ("dusk_curfew", "police_cordon"):
                line = CURFEW_INQUIRY.get(self.card(target).archetype.value, CURFEW_INQUIRY["civilian"])
            else:
                k = self._k(f"rumor:{target}")
                line = npc_line(target, "rumor", k)
                h.world_events.lead(f"rumor_{target}_{k % 2}", f"Word from {self.first(target)}",
                                    f"{self.card(target).name}: \"{line}\"")
        if line is None:
            return None
        if live and verb in ("greet", "inquire", "defuse") and not (verb == "antagonize" and rung >= 3):
            try:
                with h.s2_proxy.suppress(target):
                    h.built.harness.step()
                req = h._build_s2_request(a, force_tier0=True)
                h.s2_worker.enqueue(req, priority=0, forced_direct=True, player_text_hint=KAEL_LINES[verb])
                return line
            except Exception:
                pass
        self.bark(target, self._tic(target, line, self._k(f"tic:{target}")), tone=tone)
        return line

    def _tic(self, nid: str, text: str, k: int) -> str:
        tic = (self.card(nid).tic or "")
        if tic and k % 3 == 0 and tic.lower() not in text.lower():
            text = text.rstrip()
            if not text.endswith(("?", "!", ".")):
                text += "."
            return f"{text} {tic[:1].upper()}{tic[1:]}"
        return text

    def _antagonize_rung3(self, target: str, t: int) -> str:
        h = self.host
        w = self.world
        pb = w.bodies["player"]
        self.rungs[target] = (3, t)
        if self.is_guard(target):
            line = "That's it—you're coming with me!"
            self.bark(target, line, tone="shout", loud=True)
            h.combat.make_hostile(target, "provoked", t)
            self.provoked.add(target)
            self.raise_heat(1, "brawl", pb.pos, [target], t, source="provoked")
        elif self.bravery(target) >= 0.55 or target in ("sw_c_brannoc", "sw_c_aldo"):
            line = "Right. You asked for it."
            self.bark(target, line, tone="shout", loud=True)
            h.combat.make_hostile(target, "provoked", t)
            self.provoked.add(target)
            self.report_crime("brawl", target, w.bodies[target].pos, t)
        else:
            line = "Help! Watch! He's threatening me!"
            st = h.combat.npcs.get(target)
            if target not in self.witnesses or self.witnesses[target].state != "reporting":
                self._add_witness(target, "threats", 1, pb.pos, t)
            else:
                self.bark(target, line, tone="shout", loud=True)
            if st is not None:
                st.flee_ticks = 0
            self.report_crime("threats", target, w.bodies[target].pos, t)
        self.remember(target, "pushed me past breaking point on the quay", -0.8, salience=0.85,
                      tags=("hostile", "threat"))
        return line

    # ------------------------------------------------------------------ civilians react to drawn steel
    def tick_unease(self, t: int) -> None:
        w = self.world
        pb = w.bodies["player"]
        if not pb.armed or self.host.combat.downed or t < self.next_unease_tick:
            return
        living = self.host.living
        for nid in CAST_ORDER:
            if self.is_guard(nid) or t < self.unease_cool.get(nid, -1):
                continue
            nb = w.bodies[nid]
            d = _dist(nb.pos, pb.pos)
            if d > 6.0 or living.combat_busy(nid) or living.is_engaged(nid, t) or self.npc_busy(nid):
                continue
            if not w.can_see(nid, "player"):
                continue
            self.unease_cool[nid] = t + 30 * 20
            self.next_unease_tick = t + 30 * 4
            ux, uy = (nb.x - pb.x) / (d or 1.0), (nb.y - pb.y) / (d or 1.0)
            living.set_override(nid, "law:unease", PRIO_LAW - 5, (nb.x + ux * 2.2, nb.y + uy * 2.2),
                                "Backing away from the blade", "walking", "fearful", face_target="player",
                                until_tick=t + 30 * 4)
            self.host.social.on_player_engaged(nid)
            self.bark(nid, CIVILIAN_UNEASE[_crc(nid, t) % len(CIVILIAN_UNEASE)], tone="bark")
            return

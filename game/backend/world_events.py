"""Rockstar-style NPC-to-NPC life and dynamic harbor vignettes for SALTMERE: CURFEW BELL.

* :class:`NpcSocialDirector` - tied NPCs walk up to each other (~1.4 m), turn to face, and play out a
  2-4 turn audible conversation (``speech`` wire events tagged ``ambient`` / ``tone`` / ``partner_id``),
  plus rare ambient market / guard / townsfolk barks.  Globally paced (a turn every ~3.2 s, a bark every
  ~7-10 s) and only *shown* when Kael is within hearing range of the tone.  Secret pairs (Osric+Harl,
  Corwen+Magda, Bram+Magda, ...) abort the instant a named observer can actually see or hear them.
* :class:`WorldEventDirector` - eight replayable vignettes (ration flare-up, silver hand-off, informer
  trail, smuggler signal, Wenna's charity, watch inspection, Harl's shakedown, curfew sweep) that borrow
  NPCs through :class:`LivingWorldDirector` overrides, broadcast ``world_event`` messages, feed Journal
  leads, and react to Kael's social verbs.

Zero telepathy throughout: who "knows" about a line or a scene is decided by ``world.audible`` /
``world.can_see`` at the moment it happens, and that knowledge only ever reaches System 2 through the
NPC's own ``L3_private_tail``.
"""
from __future__ import annotations

import math
import zlib
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Optional, Sequence

from .living_world import PRIO_EVENT, PRIO_SOCIAL, STATIONS
from .world_builder import CAST_ORDER

if TYPE_CHECKING:  # pragma: no cover
    from .engine import SaltmereGameEngine

Vec2 = tuple[float, float]

#: hearing radius (m) at which an ambient line is *shown* to Kael, per tone
TONE_RADIUS: dict[str, float] = {"casual": 9.0, "whisper": 4.5, "heated": 13.0, "bark": 10.0, "shout": 16.0}
#: physical radius at which other NPCs overhear a line (zero telepathy)
OVERHEAR_RADIUS: dict[str, float] = {"casual": 6.0, "whisper": 3.2, "heated": 10.0, "bark": 8.0, "shout": 14.0}
TONE_STATE = {"casual": "chatting", "whisper": "whispering", "heated": "arguing", "bark": "chatting"}
TONE_MOOD = {"casual": "warm", "whisper": "scheming", "heated": "angry", "bark": "calm"}

LINE_GAP_TICKS = 96                 # ~3.2 s between conversation turns
BARK_GAP_MIN_TICKS = 210            # 7 s
BARK_GAP_SPREAD = 90                # .. 10 s
CONVO_START_GAP_TICKS = 300
FIRST_CONVO_TICK = 75
MAX_CONVOS = 2
PAIR_COOLDOWN_TICKS = 30 * 75
NPC_CONVO_COOLDOWN_TICKS = 30 * 22
APPROACH_TIMEOUT_TICKS = 30 * 9
KAEL_ATTEND_M = 2.4                 # NPCs this close to Kael attend Kael, not each other
KAEL_BREAK_M = 1.4                  # walking right into a conversation breaks it off


def _crc(*parts: Any) -> int:
    return zlib.crc32("|".join(str(p) for p in parts).encode("utf-8"))


def _dist(a: Vec2, b: Vec2) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


# ======================================================================================================
# Dialogue banks (canon voices: voice_rules / tic / speech_style of each card)
# ======================================================================================================
Script = list[tuple[str, str]]       # ("a" | "b", line)


@dataclass(frozen=True)
class PairTalk:
    a: str
    b: str
    tone: str
    scripts: dict[str, list[Script]]
    secret_from: tuple[str, ...] = ()
    cover: str = ""                 # what ``a`` says when a secret talk is spotted

    @property
    def key(self) -> str:
        return f"{self.a}+{self.b}"


PAIR_TALKS: tuple[PairTalk, ...] = (
    PairTalk("sw_m_hesk", "sw_m_wenna", "casual", {
        "default": [
            [("a", "Oven's sulking again. Three loaves for a herring?"),
             ("b", "Three soft ones, love, and don't tell the Guild I'm trading on credit."),
             ("a", "Never on credit. ...Fine. Credit."),
             ("b", "Ha! That's my Hesk.")],
            [("b", "Your oven still coughing, Hesk?"),
             ("a", "Like an old docker. Last batch before the rain."),
             ("b", "Save one for Nessa's two, love. I'll swap you the dawn catch.")],
        ],
        "rain": [[("a", "Tarp's soaked. Loaves going soft."),
                  ("b", "Mine are swimming home, love. Bring yours under my awning.")]],
    }),
    PairTalk("sw_m_wenna", "sw_c_nessa", "casual", {
        "default": [
            [("a", "How're the little ones, love?"),
             ("b", "Hungry—sorry—they're always hungry. Pip asked if fish grow on the shed roof."),
             ("a", "Tell Pip the Guild's sitting on it. Here, wrap this in your shawl.")],
            [("b", "Sorry to bother you, Wenna—is the herring still three?"),
             ("a", "For you it's free, love, and I never said that out loud."),
             ("b", "You're too good. My two will sing for you, I swear it.")],
        ],
    }),
    PairTalk("sw_c_nessa", "sw_c_brannoc", "whisper", {
        "default": [
            [("a", "Brannoc—sorry—the Watch counted sacks again this morning."),
             ("b", "Let them count. We know what's ours."),
             ("a", "My children can't eat 'ours', Brannoc."),
             ("b", "Then we'll feed them. All of us. *spits*")],
        ],
    }, secret_from=("sw_g_ysolde", "sw_g_pell"), cover="Nothing, Watchman. Talking about the weather."),
    PairTalk("sw_c_aldo", "sw_c_sorcha", "casual", {
        "default": [
            [("b", "Quarter past the hour, Aldo! Same ale?"),
             ("a", "Same ale, same storm, same fools on the yardarm."),
             ("b", "Tell it quick—I've a porch to sweep before the bell.")],
            [("a", "In my day the Watch rang that bell for fire, not for barley."),
             ("b", "In your day ale was a copper. Drink up, old salt."),
             ("a", "Heave to, then. Heave to.")],
        ],
        "dusk_curfew": [[("b", "Bell's rung, Aldo! Last ale and then home!"),
                         ("a", "Home's a hammock and a draught. I'll finish my storm first.")]],
    }),
    PairTalk("sw_c_aldo", "sw_m_hesk", "casual", {
        "default": [
            [("a", "Any burnt ends for an old hand, Hesk?"),
             ("b", "Oven owes you two. Here."),
             ("a", "Bless you. Black as a ship's hull, just how I like 'em.")],
        ],
    }),
    PairTalk("sw_g_pell", "sw_g_ysolde", "casual", {
        "default": [
            [("a", "Quiet on the quay, Sergeant. By the law—sorry—quiet as the law allows."),
             ("b", "Quiet's when you look harder. Understood?"),
             ("a", "Yes, Sergeant. Harder. Looking harder now.")],
            [("b", "Rookie. Report."),
             ("a", "Crates counted, notice posted, no assemblies over three—sorry, Sergeant."),
             ("b", "Good. Eyes on the pier.")],
        ],
    }),
    PairTalk("sw_g_corwen", "sw_c_magda", "whisper", {
        "default": [
            [("b", "Gossip says Una's grandson runs the late tide now."),
             ("a", "Three writs, nine silver. The fee is the fee."),
             ("b", "Croak, croak. You'll have it by the second bell.")],
            [("a", "Your runners were loud last night."),
             ("b", "Loud? Ask Bram about loud—his barrels clank like chains."),
             ("a", "Quiet costs extra.")],
        ],
    }, secret_from=("sw_g_ysolde", "sw_g_pell"), cover="Move along, eel-wife. Fees are posted."),
    PairTalk("sw_m_bram", "sw_c_magda", "whisper", {
        "default": [
            [("b", "Two crates by the barrels tonight. Corwen's paid."),
             ("a", "Mm. Water's choppy, though. *shrug*"),
             ("b", "Choppy water keeps the Watch indoors, dearie.")],
        ],
    }, secret_from=("sw_g_ysolde", "sw_g_pell", "sw_g_harl"), cover="*shrug* Weather's turning, that's all we said."),
    PairTalk("sw_m_osric", "sw_g_harl", "whisper", {
        "default": [
            [("a", "Seventh day, Watchman. The usual weight."),
             ("b", "Eh? Same weight with barley at twelve a sack?"),
             ("a", "Everything has a price. Yours hasn't changed.")],
        ],
    }, secret_from=("sw_g_ysolde",), cover="Just checking the damp on these crates, Sergeant!"),
    PairTalk("sw_c_eamon", "sw_g_corwen", "whisper", {
        "default": [
            [("a", "*whistles* Evening, Watchman. A morsel of news, for a morsel of soup?"),
             ("b", "Fee first. Then soup."),
             ("a", "Most correct. Tull's crew keeps staring at your gate. *whistles*")],
        ],
    }, secret_from=("sw_c_brannoc", "sw_c_aldo"), cover="*whistles* Lovely evening for lanterns, Watchman."),
    PairTalk("sw_c_una", "sw_c_magda", "heated", {
        "default": [
            [("a", "Those are my nets on your barrels, Orrin's girl."),
             ("b", "Your nets? Ask Wenna whose nets those were in her mother's day."),
             ("a", "A thief's tongue tangles its own line."),
             ("b", "Croak all you like, old woman.")],
        ],
    }),
    PairTalk("sw_g_corwen", "sw_g_pell", "heated", {
        "default": [
            [("b", "You left the gate again, Corwen. By the law the post is—sorry—"),
             ("a", "The post fee is mine to mind, rookie."),
             ("b", "Post fee? That's not in the law at all!")],
        ],
    }),
    PairTalk("sw_g_harl", "sw_g_ysolde", "heated", {
        "default": [
            [("b", "Watchman. On your feet."),
             ("a", "Eh? With these knees, Sergeant?"),
             ("b", "Knees or not. Patrol. Understood?")],
        ],
    }),
    PairTalk("sw_c_sorcha", "sw_g_corwen", "heated", {
        "default": [
            [("a", "Half past six, Corwen, and no writ needed till the bell!"),
             ("b", "Writs are cheaper before the bell. Fees, not favors."),
             ("a", "Your fees fed half my cellar last week!")],
        ],
    }),
    PairTalk("sw_c_brannoc", "sw_c_aldo", "casual", {
        "default": [
            [("a", "We'll need your arm tonight, Aldo."),
             ("b", "My arm's rope and rust, boy. But it's yours."),
             ("a", "That's us, then. *spits*")],
        ],
        "strike_march": [[("a", "Hold the line with us, Aldo."),
                          ("b", "Held worse in a gale off Kestrel Point. Heave!")]],
    }),
    PairTalk("sw_c_una", "sw_m_wenna", "casual", {
        "default": [
            [("a", "Red sky, Thorne's girl. Squall before the bell."),
             ("b", "Then I'd best sell faster, Una love!"),
             ("a", "A quick fish fetches no price in a gale.")],
        ],
    }),
    PairTalk("sw_m_liesel", "sw_g_ysolde", "whisper", {
        "default": [
            [("a", "Sergeant—forty-two sacks in, nineteen out. That leaves twenty-three, not twelve."),
             ("b", "Meaning?"),
             ("a", "Meaning nothing. Yet. I— the sums, Sergeant. Only sums.")],
        ],
    }, secret_from=("sw_m_osric",), cover="I— the sums, Sergeant. Ration sums. Nothing else."),
)

#: per-NPC ambient barks by beat ("default" fallback)
BARKS: dict[str, dict[str, list[str]]] = {
    "sw_m_hesk": {"default": ["Warm loaves! Last of the barley.", "Bread. Four silver. Oven's tired.",
                              "Barley loaf, still warm. Mind the ration chit."],
                  "rain": ["Oven's drowning. Loaves half price.", "Squall's in. Buy now or eat paste."],
                  "dusk_curfew": ["Shutters down. Oven's sleeping."],
                  "strike_march": ["Keep away from my oven, all of you."]},
    "sw_m_wenna": {"default": ["Smoked herring! Dawn tide, love, three silver!",
                               "Pickled eels! Pepper and brine, love!",
                               "Last of the catch before it turns, loves!"],
                   "rain": ["Herring's swimming home in this rain, love!"],
                   "dusk_curfew": ["That's the bell, loves. Wenna's shut."],
                   "strike_march": ["Go on, Brannoc! Show the Guild some teeth!"]},
    "sw_m_bram": {"default": ["Tarred rope... five silver. *shrug*", "Wind's backing west. Mm.",
                              "Lantern oil. For curfew nights. *shrug*"],
                  "rain": ["Told you. Weather on the water. *shrug*"]},
    "sw_m_osric": {"default": ["Bonded barley, sealed and stamped—twelve silver the sack.",
                               "Writs at ten, chits at four. Prices are posted, friends.",
                               "The Guild provides. At a fair market rate."],
                   "strike_march": ["Stand back from the counter! The Guild has lawyers!"]},
    "sw_m_liesel": {"default": ["Forty-two, minus nineteen... that's twenty-three. Not twelve.",
                                "Somebody's carried a one wrong. Somebody always does."]},
    "sw_g_ysolde": {"default": ["Writs out. Keep moving.", "Clear the gate.", "No loitering by the shed."],
                    "dusk_curfew": ["Bell's rung. Home.", "Quays clear. Now."],
                    "strike_march": ["Hold the line. No one passes."]},
    "sw_g_harl": {"default": ["Eh? Anyone seen my stool?", "These knees, eh? Who patrols on knees like these?",
                              "Quiet tonight, eh? Quiet's good for knees."],
                  "rain": ["Eh? Rain and knees. Who planned this?"]},
    "sw_g_pell": {"default": ["Quays clear at the bell! By the law! ...Sorry.",
                              "No assembly over three persons—sorry, that's the law.",
                              "Evening! Lovely evening! Curfew's at seven, by the law!"],
                  "dusk_curfew": ["Curfew's in force! By the law! Please go home!"]},
    "sw_g_corwen": {"default": ["Writ fee is four. Gate fee is... negotiable.", "Fees are posted."],
                    "dusk_curfew": ["After the bell, writs cost double."]},
    "sw_c_brannoc": {"default": ["Hook-gang! To me. We eat tonight or nobody does.",
                                 "Twelve a sack. Twelve. We see you, Fenn. *spits*"],
                     "strike_march": ["Open the shed! Open it!", "We march for the ration line!"]},
    "sw_c_nessa": {"default": ["Sorry—is this the line for chits? My two are waiting.",
                               "Just one loaf. Sorry. Just one."],
                   "dusk_curfew": ["Sorry—sorry—I'm going, I'm going home!"]},
    "sw_c_aldo": {"default": ["In my day the barley came by the boatload!", "Storm off Kestrel Point, I tell you—",
                              "Heave to and listen, youngsters!"],
                  "strike_march": ["Heave, lads! Heave!"]},
    "sw_c_sorcha": {"default": ["Half past six on the harbor! Ale's on!", "Quarter to seven! Shutters soon!",
                                "Hot stout at the Tarred Lantern! Hurry now!"],
                    "dusk_curfew": ["Seven bells and curfew! Inside or home!"]},
    "sw_c_eamon": {"default": ["*whistles* Lanterns lit, good folk. All very correct.",
                               "Mind the wick, mind the wick. *whistles*"]},
    "sw_c_magda": {"default": ["Eels! Ask Bram why his barrels clank.", "Fresh eels—croak—fresh-ish."]},
    "sw_c_una": {"default": ["Red sky at dusk, the bell rings early.",
                             "A torn net catches nothing but the tide, Thorne's girl."],
                 "rain": ["Told you all. The sea keeps its word."],
                 "dusk_curfew": ["Home, all of you. The bell does not repeat itself."]},
}

_HOUR_WORDS = ("twelve", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")


def hour_call(minutes: float, beat: str, k: int = 0) -> str:
    """Sorcha's bell-like call of the live harbor hour (quarter-hour precision)."""
    m = int(round(minutes / 15.0)) * 15
    h, q = (m // 60) % 12, m % 60
    nxt = _HOUR_WORDS[(h + 1) % 12]
    cur = _HOUR_WORDS[h]
    when = {0: f"{cur.capitalize()} o'clock", 15: f"Quarter past {cur}", 30: f"Half past {cur}",
            45: f"Quarter to {nxt}"}[q]
    if beat in ("dusk_curfew", "police_cordon"):
        tail = ("Curfew's rung! Inside or home!", "Bell's gone, loves! Home!")[k % 2]
    elif beat == "rain":
        tail = ("Hot stout by the fire!", "Out of the squall, all of you!")[k % 2]
    elif beat == "strike_march":
        tail = ("Shutters soon! Mind the march!", "And the dockers are marching!")[k % 2]
    else:
        tail = ("Ale's on!", "Hot stout at the Tarred Lantern!", "Shutters before the bell!")[k % 3]
    return f"{when} on the harbor! {tail}"


#: name -> canon "mother's name" form Una uses (voice rule: calls folk by their mothers' names)
UNA_NAMES = {"sw_m_wenna": "Thorne's girl", "sw_c_magda": "Orrin's girl", "sw_c_nessa": "Quill's girl"}


# ======================================================================================================
# Social director
# ======================================================================================================
@dataclass
class _Convo:
    pair: PairTalk
    script: Script
    a: str
    b: str
    start_tick: int
    phase: str = "approach"         # approach | talk | closing
    idx: int = 0
    next_tick: int = 0
    end_tick: int = 0
    points: tuple[Vec2, Vec2] = ((0.0, 0.0), (0.0, 0.0))

    @property
    def owner(self) -> str:
        return f"social:{self.pair.key}"


class NpcSocialDirector:
    """Ambient NPC<->NPC conversations, barks and overhearing."""

    def __init__(self, host: "SaltmereGameEngine") -> None:
        self.host = host
        self.reset()

    def reset(self) -> None:
        t = self.host.built.world.tick
        self.convos: list[_Convo] = []
        self.pair_cool: dict[str, int] = {}
        self.npc_cool: dict[str, int] = {}
        self.pair_uses: dict[str, int] = {}
        self.next_convo_tick = t + FIRST_CONVO_TICK
        self.next_bark_tick = t + 120
        self.bark_cool: dict[str, int] = {}
        self.bark_rot: dict[str, int] = {}
        self.overheard: dict[str, list[tuple[int, str, str]]] = {nid: [] for nid in CAST_ORDER}
        self.log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ helpers
    @property
    def world(self) -> Any:
        return self.host.built.world

    @property
    def living(self) -> Any:
        return self.host.living

    def name(self, nid: str) -> str:
        card = self.host.built.cards_by_npc.get(nid)
        return card.name.split()[0] if card is not None else ("Kael" if nid == "player" else nid)

    def kael_dist(self, nid: str) -> float:
        w = self.world
        return _dist(w.bodies[nid].pos, w.bodies["player"].pos)

    def in_convo(self, nid: str) -> bool:
        return any(nid in (c.a, c.b) for c in self.convos)

    def say(self, nid: str, text: str, *, tone: str = "casual", partner_id: Optional[str] = None,
            event_id: Optional[str] = None, loud: bool = False) -> bool:
        """Deliver one ambient line: overhearing (physical earshot) + Kael-range-gated speech event."""
        w = self.world
        if nid not in w.bodies:
            return False
        sb = w.bodies[nid]
        t = w.tick
        r = OVERHEAR_RADIUS.get(tone, 6.0)
        heard_by: list[str] = []
        for other in CAST_ORDER:
            if other == nid or other == partner_id or self.host.combat.is_npc_down(other):
                continue
            ob = w.bodies[other]
            if abs(ob.x - sb.x) > r or abs(ob.y - sb.y) > r:
                continue
            if w.audible(ob.pos, sb.pos, r):
                heard_by.append(other)
                buf = self.overheard[other]
                buf.append((t, nid, text))
                del buf[:-3]
        self.log.append({"tick": t, "npc_id": nid, "text": text, "tone": tone, "partner_id": partner_id,
                         "event_id": event_id, "heard_by": heard_by})
        if len(self.log) > 200:
            del self.log[:-200]
        return self.host.emit_ambient_speech(nid, text, tone=tone, partner_id=partner_id, event_id=event_id,
                                             loud=loud)

    def heard_recently(self, nid: str, speaker: str, within_ticks: int = 30 * 20) -> Optional[str]:
        t = self.world.tick
        for tk, sp, txt in reversed(self.overheard.get(nid, ())):
            if sp == speaker and t - tk <= within_ticks:
                return txt
        return None

    def observed(self, observer: str, nid: str, radius: float = 5.0) -> bool:
        w = self.world
        if observer not in w.bodies or observer == nid or self.host.combat.is_npc_down(observer):
            return False
        ob, nb = w.bodies[observer], w.bodies[nid]
        if _dist(ob.pos, nb.pos) > 13.0:
            return False
        return w.can_see(observer, nid) or w.audible(ob.pos, nb.pos, radius)

    def _voice(self, nid: str, text: str, k: int) -> str:
        card = self.host.built.cards_by_npc.get(nid)
        tic = (card.tic or "") if card is not None else ""
        if tic and k % 3 == 0 and tic.lower() not in text.lower():
            text = text.rstrip()
            if not text.endswith(("?", "!", ".")):
                text += "."
            text = f"{text} {tic[:1].upper()}{tic[1:]}"
        return text

    # ------------------------------------------------------------------ player interplay
    def on_player_engaged(self, nid: str) -> None:
        for c in list(self.convos):
            if nid in (c.a, c.b):
                self._end(c, self.world.tick, aborted=True)

    # ------------------------------------------------------------------ per tick
    def update(self, t: int) -> None:
        for c in list(self.convos):
            self._tick_convo(c, t)
        if t >= self.next_convo_tick and len(self.convos) < MAX_CONVOS and t % 15 == 0:
            if self._try_start(t):
                self.next_convo_tick = t + CONVO_START_GAP_TICKS
            else:
                self.next_convo_tick = t + 45
        if t >= self.next_bark_tick:
            if self._try_bark(t):
                self.next_bark_tick = t + BARK_GAP_MIN_TICKS + _crc("bark", t) % BARK_GAP_SPREAD
            else:
                self.next_bark_tick = t + 60

    def _free(self, nid: str, t: int) -> bool:
        if nid not in self.world.bodies or self.in_convo(nid) or nid in self.host.active_speech:
            return False
        events = getattr(self.host, "world_events", None)
        if events is not None and events.participating(nid):
            return False
        if not self.living.available(nid, t):
            return False
        try:
            if self.host.s2_worker.is_thinking(nid):
                return False
        except Exception:
            pass
        return True

    def _private(self, pair: PairTalk, a: str, b: str) -> bool:
        return not any(self.observed(o, x, 5.5) for o in pair.secret_from for x in (a, b))

    def _try_start(self, t: int) -> bool:
        w = self.world
        n = len(PAIR_TALKS)
        off = (t // 15) % n
        for k in range(n):
            pair = PAIR_TALKS[(off + k) % n]
            a, b = pair.a, pair.b
            if t < self.pair_cool.get(pair.key, -1) or t < self.npc_cool.get(a, -1) or t < self.npc_cool.get(b, -1):
                continue
            if not (self._free(a, t) and self._free(b, t)):
                continue
            pa, pb = w.bodies[a].pos, w.bodies[b].pos
            if _dist(pa, pb) > 7.0:
                continue
            if self.kael_dist(a) < KAEL_ATTEND_M or self.kael_dist(b) < KAEL_ATTEND_M:
                continue
            if pair.secret_from and not self._private(pair, a, b):
                continue
            beat = w.world_beat
            pool = pair.scripts.get(beat) or pair.scripts.get("dusk_curfew" if beat == "police_cordon" else "") \
                or pair.scripts["default"]
            use = self.pair_uses.get(pair.key, 0)
            self.pair_uses[pair.key] = use + 1
            script = pool[use % len(pool)]
            self._start(pair, script, t)
            return True
        return False

    def _start(self, pair: PairTalk, script: Script, t: int) -> _Convo:
        w = self.world
        a, b = pair.a, pair.b
        pa, pb = w.bodies[a].pos, w.bodies[b].pos
        d = _dist(pa, pb)
        if d <= 1.9:
            qa, qb = pa, pb
        else:
            mx, my = (pa[0] + pb[0]) / 2, (pa[1] + pb[1]) / 2
            ux, uy = (pa[0] - pb[0]) / d, (pa[1] - pb[1]) / d
            qa = self.living.snap((mx + ux * 0.7, my + uy * 0.7))
            qb = self.living.snap((mx - ux * 0.7, my - uy * 0.7))
        c = _Convo(pair, script, a, b, t, points=(qa, qb), next_tick=t)
        self.convos.append(c)
        state = TONE_STATE.get(pair.tone, "chatting")
        mood = TONE_MOOD.get(pair.tone, "calm")
        verb = {"chatting": "Chatting with", "whispering": "Whispering with", "arguing": "Arguing with"}[state]
        for me, other, q in ((a, b, qa), (b, a, qb)):
            self.living.set_override(me, c.owner, PRIO_SOCIAL, q, f"{verb} {self.name(other)}", state, mood,
                                     face_target=other, partner_id=other, kind="travel", snap=False)
        return c

    def _end(self, c: _Convo, t: int, *, aborted: bool = False) -> None:
        if c in self.convos:
            self.convos.remove(c)
        for nid in (c.a, c.b):
            self.living.clear_override(nid, c.owner)
            self.npc_cool[nid] = t + NPC_CONVO_COOLDOWN_TICKS
        self.pair_cool[c.pair.key] = t + PAIR_COOLDOWN_TICKS // (2 if aborted else 1)

    def _tick_convo(self, c: _Convo, t: int) -> None:
        w = self.world
        for nid in (c.a, c.b):
            ov = self.living.active_override(nid, t)
            if self.living.combat_busy(nid) or self.living.is_engaged(nid, t) or \
                    (ov is not None and ov.owner != c.owner) or self.host.law.npc_busy(nid):
                self._end(c, t, aborted=True)
                return
        if min(self.kael_dist(c.a), self.kael_dist(c.b)) < KAEL_BREAK_M:
            self._end(c, t, aborted=True)
            return
        if c.pair.secret_from and (t + _crc(c.pair.key)) % 6 == 0 and not self._private(c.pair, c.a, c.b):
            if c.phase == "talk" and c.pair.cover:
                self.say(c.a, c.pair.cover, tone="bark", partner_id=None)
            self._end(c, t, aborted=True)
            return
        if c.phase == "approach":
            pa, pb = w.bodies[c.a].pos, w.bodies[c.b].pos
            if _dist(pa, pb) <= 1.9 or (_dist(pa, c.points[0]) <= 0.55 and _dist(pb, c.points[1]) <= 0.55):
                c.phase = "talk"
                c.next_tick = t + 10
            elif t - c.start_tick > APPROACH_TIMEOUT_TICKS:
                if _dist(pa, pb) <= 3.0:
                    c.phase = "talk"
                    c.next_tick = t
                else:
                    self._end(c, t, aborted=True)
            return
        if c.phase == "talk":
            if t < c.next_tick:
                return
            who, line = c.script[c.idx]
            spk, lst = (c.a, c.b) if who == "a" else (c.b, c.a)
            if spk in self.host.active_speech:
                c.next_tick = t + 15
                return
            self.say(spk, self._voice(spk, line, c.idx + _crc(c.pair.key)), tone=c.pair.tone, partner_id=lst)
            c.idx += 1
            c.next_tick = t + LINE_GAP_TICKS
            if c.idx >= len(c.script):
                c.phase = "closing"
                c.end_tick = t + 70
            return
        if c.phase == "closing" and t >= c.end_tick:
            self._end(c, t)

    def _try_bark(self, t: int) -> bool:
        w = self.world
        pb = w.bodies["player"]
        beat = w.world_beat
        cands: list[tuple[int, str]] = []
        for nid in CAST_ORDER:
            if t < self.bark_cool.get(nid, -1) or not self._free(nid, t):
                continue
            d = _dist(w.bodies[nid].pos, pb.pos)
            if d < KAEL_ATTEND_M or d > 11.0:
                continue
            cands.append((_crc(nid, t // 30) % 1000, nid))
        if not cands:
            return False
        cands.sort()
        nid = cands[0][1]
        bank = BARKS.get(nid, {})
        pool = bank.get(beat) or bank.get("default") or []
        if not pool:
            return False
        k = self.bark_rot.get(nid, 0)
        self.bark_rot[nid] = k + 1
        line = pool[k % len(pool)]
        if nid == "sw_c_sorcha":                       # canon: "calls out the hour like a bell"
            line = hour_call(self.host.clock.minutes, beat, k)
        self.bark_cool[nid] = t + 30 * 28
        self.say(nid, line, tone="bark")
        return True

    def l3_lines(self, nid: str) -> list[str]:
        t = self.world.tick
        out: list[str] = []
        for c in self.convos:
            if nid in (c.a, c.b):
                other = c.b if nid == c.a else c.a
                out.append(f"You're {TONE_STATE.get(c.pair.tone, 'chatting')} with {self.name(other)}.")
        recent = [(tk, sp, txt) for tk, sp, txt in self.overheard.get(nid, ()) if t - tk <= 30 * 45]
        if recent:
            tk, sp, txt = recent[-1]
            out.append(f'You overheard {self.name(sp)}: "{txt[:70]}"')
        return out


# ======================================================================================================
# Dynamic harbor events
# ======================================================================================================
@dataclass
class HarborEvent:
    event_id: str
    title: str
    cooldown_ticks: int = 30 * 150
    pos: Vec2 = (10.0, 9.0)
    participants: list[str] = field(default_factory=list)
    phase: str = "idle"              # idle | started | updated | resolved | interrupted
    stage: str = ""
    summary: str = ""
    start_tick: int = -1
    stage_tick: int = -1
    next_line_tick: int = 0
    line_idx: int = 0
    seq: int = 0
    ended_tick: int = -10**9
    next_ready_tick: int = 0
    aware: set[str] = field(default_factory=set)
    data: dict[str, Any] = field(default_factory=dict)

    @property
    def active(self) -> bool:
        return self.phase in ("started", "updated")

    def to_wire(self) -> dict[str, Any]:
        return {"id": self.event_id, "title": self.title, "phase": self.phase,
                "pos": [round(self.pos[0], 2), round(self.pos[1], 2)], "participants": list(self.participants),
                "summary": self.summary}

    # subclass hooks ------------------------------------------------------------------------------
    def can_start(self, d: "WorldEventDirector", t: int) -> bool:
        return False

    def start(self, d: "WorldEventDirector", t: int) -> None:
        pass

    def tick(self, d: "WorldEventDirector", t: int) -> None:
        pass

    def on_social(self, d: "WorldEventDirector", verb: str, nid: str, t: int) -> Optional[str]:
        return None

    def on_player_engaged(self, d: "WorldEventDirector", nid: str, t: int) -> None:
        if nid in self.participants and self.active:
            d.end(self, t, "interrupted", f"Kael stepped in and the scene broke up.")


class WorldEventDirector:
    """Schedules, ticks and broadcasts the eight harbor vignettes."""

    FIRST_EVENT_TICK = 200          # ~6.7 s after entering the wharf something is already happening
    EVENT_GAP_TICKS = 30 * 22
    CHECK_EVERY = 15
    MAX_ACTIVE = 2
    RECENT_TICKS = 90

    def __init__(self, host: "SaltmereGameEngine") -> None:
        self.host = host
        self.reset()

    def reset(self) -> None:
        t = self.host.built.world.tick
        self.events: list[HarborEvent] = [
            RationFlareup(), SilverHandoff(), InformerTrail(), WennaCharity(), WatchInspection(),
            SmugglerSignal(), HarlShakedown(), CurfewSweep(),
        ]
        for ev in self.events:
            ev.next_ready_tick = t
        self.next_start_tick = t + self.FIRST_EVENT_TICK
        self.notes: dict[str, list[str]] = {nid: [] for nid in CAST_ORDER}
        self.leverage: set[str] = set()
        self.leads: set[str] = set()
        self.distracted: set[str] = set()
        self.history: list[dict[str, Any]] = []
        self._seq = 0

    # ------------------------------------------------------------------ helpers
    @property
    def world(self) -> Any:
        return self.host.built.world

    @property
    def living(self) -> Any:
        return self.host.living

    @property
    def social(self) -> NpcSocialDirector:
        return self.host.social

    def by_id(self, event_id: str) -> Optional[HarborEvent]:
        return next((e for e in self.events if e.event_id == event_id), None)

    def active_events(self) -> list[HarborEvent]:
        return [e for e in self.events if e.active]

    def participating(self, nid: str) -> bool:
        return any(e.active and nid in e.participants and not isinstance(e, CurfewSweep) for e in self.events)

    def name(self, nid: str) -> str:
        return self.social.name(nid)

    def add_note(self, nid: str, text: str) -> None:
        if nid not in self.notes:
            return
        buf = self.notes[nid]
        if text in buf:
            buf.remove(text)
        buf.append(text)
        del buf[:-4]

    def free(self, nid: str, t: int, *, owner: str = "") -> bool:
        if nid not in self.world.bodies or self.participating(nid):
            return False
        if self.social.in_convo(nid) or nid in self.host.active_speech:
            return False
        return self.living.available(nid, t, allow_owner=owner)

    def kael_near_any(self, ids: Sequence[str], m: float = 1.5) -> bool:
        w = self.world
        pb = w.bodies["player"]
        return any(_dist(w.bodies[n].pos, pb.pos) < m for n in ids if n in w.bodies)

    def kael_watching(self, nid: str, lo: float = 1.6, hi: float = 6.5) -> bool:
        w = self.world
        pb, nb = w.bodies["player"], w.bodies[nid]
        d = _dist(pb.pos, nb.pos)
        return lo <= d <= hi and not w.segment_blocked(pb.pos, nb.pos)

    def perceives(self, observer: str, nid: str, radius: float = 6.0) -> bool:
        return self.social.observed(observer, nid, radius)

    def say(self, ev: HarborEvent, nid: str, text: str, *, tone: str = "casual",
            partner_id: Optional[str] = None, loud: bool = False) -> bool:
        if nid not in self.world.bodies or self.host.combat.is_npc_down(nid):
            return False
        shown = self.social.say(nid, text, tone=tone, partner_id=partner_id, event_id=ev.event_id, loud=loud)
        last = self.social.log[-1] if self.social.log else {}
        ev.aware.add(nid)
        ev.aware.update(last.get("heard_by", ()))
        return shown

    def borrow(self, ev: HarborEvent, nid: str, pos: Vec2, label: str, state: str, mood: str, *,
               face_target: Optional[str] = None, face: Optional[float] = None, follow_id: Optional[str] = None,
               follow_dist: float = 1.3, partner_id: Optional[str] = None, kind: str = "travel") -> None:
        self.living.set_override(nid, f"event:{ev.event_id}", PRIO_EVENT, pos, label, state, mood,
                                 face_target=face_target, face=face, partner_id=partner_id, kind=kind,
                                 follow_id=follow_id, follow_dist=follow_dist)
        if nid not in ev.participants:
            ev.participants.append(nid)

    def release(self, ev: HarborEvent, nid: Optional[str] = None) -> None:
        ids = [nid] if nid else list(ev.participants)
        for x in ids:
            self.living.clear_override(x, f"event:{ev.event_id}")

    def broadcast(self, ev: HarborEvent, phase: Optional[str] = None) -> None:
        if phase is not None:
            ev.phase = phase
        msg = {"type": "world_event", "tick": self.world.tick, "event_id": ev.event_id, "seq": ev.seq,
               **{k: v for k, v in ev.to_wire().items() if k != "id"}}
        self.history.append(msg)
        if len(self.history) > 120:
            del self.history[:-120]
        self.host._broadcast(msg)

    def update_summary(self, ev: HarborEvent, summary: str) -> None:
        ev.summary = summary
        self.broadcast(ev, "updated")

    def lead(self, key: str, title: str, text: str) -> bool:
        if key in self.leads:
            return False
        self.leads.add(key)
        self.host._add_journal("lead", title, text)
        self.host._broadcast({"type": "toast", "kind": "story", "text": f"Journal lead: {title}"})
        return True

    def end(self, ev: HarborEvent, t: int, phase: str, summary: str) -> None:
        if not ev.active:
            return
        ev.summary = summary
        self.release(ev)
        for x in ev.participants:
            self.distracted.discard(x)
        ev.ended_tick = t
        ev.next_ready_tick = t + ev.cooldown_ticks
        self.broadcast(ev, phase)

    def begin(self, ev: HarborEvent, t: int, summary: str) -> None:
        self._seq += 1
        ev.seq = self._seq
        ev.participants = []
        ev.aware = set()
        pick = ev.data.get("victim_pick")
        ev.data = {"victim_pick": pick} if pick else {}
        ev.line_idx = 0
        ev.stage = "gather"
        ev.start_tick = ev.stage_tick = t
        ev.next_line_tick = t
        ev.summary = summary
        ev.phase = "started"
        ev.start(self, t)
        for nid in ev.participants:
            self.social.on_player_engaged(nid)            # (ends any chit-chat they were in)
        w = self.world
        for other in CAST_ORDER:                           # who physically notices the scene starting
            if other in ev.participants or self.host.combat.is_npc_down(other):
                continue
            ob = w.bodies[other]
            if _dist(ob.pos, ev.pos) <= 9.0 and w.audible(ob.pos, ev.pos, 9.0):
                ev.aware.add(other)
        ev.aware.update(ev.participants)
        self.broadcast(ev, "started")

    # ------------------------------------------------------------------ per tick
    def update(self, t: int) -> None:
        for ev in self.events:
            if ev.active:
                ev.tick(self, t)
        if t % self.CHECK_EVERY == 0:
            self._try_start(t)

    def _try_start(self, t: int) -> None:
        active = self.active_events()
        for ev in self.events:                 # the curfew sweep ignores pacing: it IS the curfew
            if isinstance(ev, CurfewSweep) and not ev.active and t >= ev.next_ready_tick and ev.can_start(self, t):
                self.begin(ev, t, "The Watch sweeps the quays after the bell.")
        if t < self.next_start_tick or len([e for e in active if not isinstance(e, CurfewSweep)]) >= self.MAX_ACTIVE:
            return
        for ev in self.events:
            if ev.active or isinstance(ev, CurfewSweep) or t < ev.next_ready_tick:
                continue
            if ev.can_start(self, t):
                self.begin(ev, t, ev.summary or ev.title)
                self.next_start_tick = t + self.EVENT_GAP_TICKS
                return

    # ------------------------------------------------------------------ player interplay
    def on_player_engaged(self, nid: str, t: int) -> None:
        for ev in self.events:
            if ev.active:
                ev.on_player_engaged(self, nid, t)

    def on_social(self, verb: str, nid: str, t: int) -> Optional[str]:
        """Give active events first refusal on a social verb aimed at ``nid``; returns the handled line."""
        for ev in self.events:
            if ev.active and nid in ev.participants:
                out = ev.on_social(self, verb, nid, t)
                if out is not None:
                    return out
        return None

    def event_for(self, nid: str) -> Optional[HarborEvent]:
        for ev in self.events:
            if ev.active and nid in ev.participants:
                return ev
        return None

    def nearby_event(self, pos: Vec2, radius: float = 10.0) -> Optional[HarborEvent]:
        best: Optional[tuple[float, HarborEvent]] = None
        for ev in self.events:
            if ev.active:
                d = _dist(pos, ev.pos)
                if d <= radius and (best is None or d < best[0]):
                    best = (d, ev)
        return best[1] if best else None

    def wire(self) -> list[dict[str, Any]]:
        t = self.world.tick
        return [ev.to_wire() for ev in self.events
                if ev.active or (ev.phase in ("resolved", "interrupted") and t - ev.ended_tick <= self.RECENT_TICKS)]

    def l3_lines(self, nid: str) -> list[str]:
        t = self.world.tick
        out: list[str] = []
        for ev in self.events:
            if nid not in ev.aware:
                continue
            if ev.active:
                role = "you're in it" if nid in ev.participants else "you're watching"
                out.append(f"Scene: {ev.title} ({role}) - {ev.summary[:90]}")
            elif t - ev.ended_tick <= 30 * 60 and ev.phase in ("resolved", "interrupted"):
                out.append(f"Just happened: {ev.title} - {ev.summary[:80]}")
        notes = self.notes.get(nid) or []
        if notes:
            out.append(f"You noticed: {notes[-1][:90]}")
        return out[:3]

    # ------------------------------------------------------------------ memory helper
    def remember(self, nid: str, text: str, valence: float, *, salience: float = 0.6,
                 tags: tuple[str, ...] = ()) -> None:
        a = self.host.built.harness.agents.get(nid)
        if a is None:
            return
        a.memory.log_player_episode(text, self.world.tick, salience=salience, valence=valence, tags=tags)
        self.host._slow_meta_dirty.add(nid)


# -------------------------------------------------------------------------------------- vignettes
def _scripted_lines(d: WorldEventDirector, ev: HarborEvent, t: int, lines: Sequence[tuple[str, str, str]],
                    gap: int = LINE_GAP_TICKS) -> bool:
    """Deliver ``(speaker, text, tone)`` lines on a cadence; returns True once all are spoken."""
    if ev.line_idx >= len(lines):
        return True
    if t < ev.next_line_tick:
        return False
    spk, text, tone = lines[ev.line_idx]
    if spk in d.host.active_speech:
        ev.next_line_tick = t + 12
        return False
    partner = next((p for p in ev.participants if p != spk), None)
    d.say(ev, spk, text, tone=tone, partner_id=partner)
    ev.line_idx += 1
    ev.next_line_tick = t + gap
    ev.data["last_line_tick"] = t
    return False


def _gathered(d: WorldEventDirector, ev: HarborEvent, ids: Sequence[str], t: int, timeout: int = 240,
              m: float = 0.9) -> bool:
    w = d.world
    done = True
    for nid in ids:
        ov = d.living.active_override(nid, t)
        if ov is None:
            continue
        if _dist(w.bodies[nid].pos, ov.pos) > (m if ov.follow_id is None else ov.follow_dist + 0.7):
            done = False
    return done or t - ev.stage_tick > timeout


def _broken(d: WorldEventDirector, ev: HarborEvent, ids: Sequence[str], t: int) -> bool:
    for nid in ids:
        if d.living.combat_busy(nid) or d.host.law.npc_busy(nid):
            return True
    return False


class RationFlareup(HarborEvent):
    SITE = (13.4, 11.6)

    def __init__(self) -> None:
        super().__init__("ration_flareup", "Ration-Line Flare-Up", cooldown_ticks=30 * 160, pos=self.SITE,
                         summary="Brannoc and Nessa confront Osric over hoarded barley.")

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        if d.world.world_beat not in ("calm", "rain"):
            return False
        ids = ("sw_c_brannoc", "sw_c_nessa", "sw_m_osric")
        w = d.world
        if not all(d.free(n, t) for n in ids):
            return False
        if any(_dist(w.bodies[n].pos, self.SITE) > 10.0 for n in ids):
            return False
        return not d.kael_near_any(ids, 1.0)

    def start(self, d: WorldEventDirector, t: int) -> None:
        d.borrow(self, "sw_c_brannoc", (12.95, 11.45), "Confronting Osric over barley", "arguing", "angry",
                 face_target="sw_m_osric", partner_id="sw_m_osric")
        d.borrow(self, "sw_c_nessa", (13.35, 10.95), "Pleading for a fair loaf", "arguing", "nervous",
                 face_target="sw_m_osric", partner_id="sw_m_osric")
        d.borrow(self, "sw_m_osric", (14.2, 12.15), "Defending the Guild's prices", "arguing", "tense",
                 face_target="sw_c_brannoc", partner_id="sw_c_brannoc")
        harl = "sw_g_harl"
        if d.free(harl, t) and _dist(d.world.bodies[harl].pos, self.SITE) <= 12.0:
            d.borrow(self, harl, (14.95, 11.15), "Hovering by the ration line", "guarding", "wary",
                     face_target="sw_c_brannoc")
        d.distracted |= {"sw_m_osric", harl} & set(self.participants)

    LINES = (
        ("sw_c_brannoc", "Sealed barley in that shed while our kids eat chalk. We see you, Fenn.", "heated"),
        ("sw_m_osric", "Rations are allotted by ledger and seal, Master Tull. The price is posted.", "heated"),
        ("sw_c_nessa", "Sorry—sorry—but my two haven't had bread since Tuesday. One loaf at the old price?",
         "heated"),
        ("sw_m_osric", "The old price drowned with the barges. Twelve silver a sack.", "heated"),
        ("sw_c_brannoc", "Then we'll weigh it ourselves one night. *spits*", "heated"),
    )

    def tick(self, d: WorldEventDirector, t: int) -> None:
        core = ("sw_c_brannoc", "sw_c_nessa", "sw_m_osric")
        if _broken(d, self, core, t):
            d.end(self, t, "interrupted", "Violence on the quay scattered the ration-line row.")
            return
        if self.stage == "gather":
            if _gathered(d, self, core, t):
                self.stage, self.stage_tick = "row", t
                d.update_summary(self, "Brannoc and Nessa are shouting at Osric's grain counter.")
            return
        lines = list(self.LINES)
        if "sw_g_harl" in self.participants:
            lines.append(("sw_g_harl", "Eh? Break it up, or do I fetch the Sergeant?", "heated"))
        if _scripted_lines(d, self, t, lines):
            if t - self.data.get("last_line_tick", t) >= 60:
                d.end(self, t, "resolved", "The row fizzled out; Brannoc spat and stalked off.")

    def on_social(self, d: WorldEventDirector, verb: str, nid: str, t: int) -> Optional[str]:
        if verb == "defuse":
            d.say(self, "sw_c_brannoc", "...For Nessa's sake. Not for the Guild. *spits*", tone="casual")
            for x, v in (("sw_c_brannoc", 0.45), ("sw_c_nessa", 0.6), ("sw_m_osric", 0.35)):
                d.remember(x, "talked down the ration-line row before it turned ugly", v, tags=("helped",))
            d.lead("flareup_defused", "Calmed the Ration Line",
                   "You stepped between Brannoc and Osric's counter and talked the row down. Nessa won't forget it.")
            d.end(self, t, "resolved", "Kael talked the ration-line row down.")
            return "...For Nessa's sake. Not for the Guild."
        if verb == "antagonize" and nid == "sw_m_osric":
            d.say(self, "sw_m_osric", "This is— the Guild will hear of this, courier!", tone="heated")
            d.say(self, "sw_c_brannoc", "Hear that? Even the courier sees it. That's us, then.", tone="heated")
            d.remember("sw_c_brannoc", "backed the dockers against Osric at the grain counter", 0.6,
                       tags=("helped",))
            d.remember("sw_c_nessa", "stood up to Osric for the ration line", 0.55, tags=("helped",))
            d.remember("sw_m_osric", "humiliated me in front of the ration line", -0.6, salience=0.75,
                       tags=("hostile",))
            d.lead("flareup_dockers", "Sided with the Dockers",
                   "You threw your voice behind Brannoc's hook-gang against Osric Fenn. The Guild will remember.")
            d.end(self, t, "resolved", "Kael sided with the dockers; Osric retreated behind his counter.")
            return "This is— the Guild will hear of this, courier!"
        if verb == "inquire":
            d.say(self, "sw_c_nessa", "Barley's twelve a sack now—it was three. Sorry. My two can't eat ledgers.",
                  tone="casual")
            d.lead("ration_price", "The Price of Barley",
                   "Bonded barley sells at twelve silver a sack, four times the old price, while Osric's shed is full.")
            return "Barley's twelve a sack now—it was three."
        return None


class SilverHandoff(HarborEvent):
    OSRIC_AT = (18.55, 12.9)
    HARL_AT = (18.55, 11.8)

    def __init__(self) -> None:
        super().__init__("silver_handoff", "Silver Behind the Shed", cooldown_ticks=30 * 170, pos=(18.55, 12.35),
                         summary="Osric slips Watchman Harl his weekly silver behind the grain shed.")

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        w = d.world
        if w.world_beat not in ("calm", "rain", "dusk_curfew"):
            return False
        ids = ("sw_m_osric", "sw_g_harl")
        if not all(d.free(n, t) for n in ids):
            return False
        if _dist(w.bodies["sw_m_osric"].pos, self.pos) > 10.0 or _dist(w.bodies["sw_g_harl"].pos, self.pos) > 14.0:
            return False
        ys = w.bodies["sw_g_ysolde"]
        if not d.host.combat.is_npc_down("sw_g_ysolde") and (_dist(ys.pos, self.pos) < 9.0 or
                                                             any(d.perceives("sw_g_ysolde", n) for n in ids)):
            return False
        return not d.kael_near_any(ids)

    def start(self, d: WorldEventDirector, t: int) -> None:
        d.borrow(self, "sw_m_osric", self.OSRIC_AT, "Slipping away behind the shed", "whispering", "scheming",
                 face_target="sw_g_harl", partner_id="sw_g_harl")
        d.borrow(self, "sw_g_harl", self.HARL_AT, "Sneaking off for his silver", "whispering", "scheming",
                 face_target="sw_m_osric", partner_id="sw_m_osric")

    LINES = (
        ("sw_m_osric", "Seventh day, Watchman. Mind the ledger says nothing of this.", "whisper"),
        ("sw_g_harl", "Eh? Ledger says what you tell it to. Same weight as last week?", "whisper"),
        ("sw_m_osric", "Eight silver. And the shed stays dull and quiet tonight. Is that clear?", "whisper"),
        ("sw_g_harl", "My knees can't see a thing after the bell. *pockets the coin*", "whisper"),
    )

    def _caught(self, d: WorldEventDirector, how: str) -> None:
        if d.lead("osric_bribe", "Caught Osric bribing Harl",
                  f"You {how} Osric Fenn press Guild silver into Watchman Harl's palm behind the grain shed. "
                  "That's leverage over both of them."):
            d.leverage.add("osric_bribe")
            d.host.inventory.add_token("Leverage: Osric's silver to Harl")
            d.host.story.flags.add("kael_saw_bribe")

    def tick(self, d: WorldEventDirector, t: int) -> None:
        ids = ("sw_m_osric", "sw_g_harl")
        if _broken(d, self, ids, t):
            d.end(self, t, "interrupted", "The hand-off scattered.")
            return
        if (t + 3) % 6 == 0 and not d.host.combat.is_npc_down("sw_g_ysolde") and \
                any(d.perceives("sw_g_ysolde", n, 6.0) for n in ids):
            d.say(self, "sw_m_osric", "Just checking the damp on these crates, Sergeant!", tone="bark")
            d.add_note("sw_g_ysolde", "Osric and Harl huddled behind the grain shed, too friendly")
            d.end(self, t, "interrupted", "Ysolde came into sight; Osric suddenly cared a great deal about damp.")
            return
        if self.stage == "gather":
            if _gathered(d, self, ids, t, timeout=360):
                self.stage, self.stage_tick = "handoff", t
                d.update_summary(self, "Osric and Harl whisper behind the shed; a purse changes hands.")
            return
        if min(_dist(d.world.bodies[n].pos, d.world.bodies["player"].pos) for n in ids) < 1.6:
            if self.line_idx >= 1:
                self._caught(d, "barged in on")
            d.say(self, "sw_g_harl", "Eh? Nothing to see here, courier. Move along.", tone="bark")
            d.end(self, t, "interrupted", "Kael walked right up on the hand-off.")
            return
        before = self.line_idx
        done = _scripted_lines(d, self, t, self.LINES)
        if self.line_idx != before and self.line_idx >= 3 and any(d.kael_watching(n) for n in ids):
            self._caught(d, "watched")
        if done and t - self.data.get("last_line_tick", t) >= 45:
            d.end(self, t, "resolved", "Harl pocketed Osric's silver; the bonded shed will go unwatched.")

    def on_player_engaged(self, d: WorldEventDirector, nid: str, t: int) -> None:
        if nid in self.participants and self.active:
            if self.line_idx >= 1:
                self._caught(d, "interrupted")
            d.end(self, t, "interrupted", "Kael interrupted the hand-off.")

    def on_social(self, d: WorldEventDirector, verb: str, nid: str, t: int) -> Optional[str]:
        if self.line_idx >= 1:
            self._caught(d, "interrupted")
        line = "Eh? Nothing to see here, courier. Move along." if nid == "sw_g_harl" else \
            "A private matter of Guild accounts. Good evening."
        d.say(self, nid, line, tone="bark")
        d.end(self, t, "interrupted", "Kael interrupted the hand-off.")
        return line


class InformerTrail(HarborEvent):
    MUTTER = "Tonight, after the bell. North wall of the shed is rotten—we're through before Corwen finishes his soup."

    def __init__(self) -> None:
        super().__init__("informer_trail", "The Lamplighter's Errand", cooldown_ticks=30 * 180,
                         summary="Eamon trims a lantern suspiciously close to Brannoc.")

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        w = d.world
        if w.world_beat == "strike_march":
            return False
        ids = ("sw_c_eamon", "sw_c_brannoc")
        if not all(d.free(n, t) for n in ids):
            return False
        if _dist(w.bodies[ids[0]].pos, w.bodies[ids[1]].pos) > 12.0:
            return False
        if all(d.host.combat.is_npc_down(g) for g in ("sw_g_corwen", "sw_g_ysolde")):
            return False
        return not d.kael_near_any(ids)

    def start(self, d: WorldEventDirector, t: int) -> None:
        bb = d.world.bodies["sw_c_brannoc"]
        self.pos = bb.pos
        d.borrow(self, "sw_c_eamon", bb.pos, "Trimming a lantern near Brannoc", "spying", "scheming",
                 follow_id="sw_c_brannoc", follow_dist=2.0, face_target="sw_c_brannoc", kind="perform")
        self.participants.append("sw_c_brannoc")       # Brannoc keeps his own task: he's not borrowed

    def _recipient(self, d: WorldEventDirector) -> str:
        a = d.host.built.harness.agents["sw_c_eamon"]
        eb = d.world.bodies["sw_c_eamon"]
        best: Optional[tuple[float, str]] = None
        for g in ("sw_g_corwen", "sw_g_ysolde"):
            if d.host.combat.is_npc_down(g):
                continue
            ent = a.view.entities.get(g) if a.view is not None else None
            pos = ent.position if ent is not None else STATIONS["shed_gate_guard"][:2]
            dd = _dist(eb.pos, pos)
            if best is None or dd < best[0]:
                best = (dd, g)
        return best[1] if best else "sw_g_corwen"

    def tick(self, d: WorldEventDirector, t: int) -> None:
        w = d.world
        if _broken(d, self, ("sw_c_eamon",), t):
            d.end(self, t, "interrupted", "Eamon's errand was cut short.")
            return
        if self.stage == "gather":
            if _dist(w.bodies["sw_c_eamon"].pos, w.bodies["sw_c_brannoc"].pos) <= 2.8:
                self.stage, self.stage_tick = "lurk", t
            elif t - self.stage_tick > 30 * 14:
                d.end(self, t, "resolved", "Eamon never got close enough to Brannoc to hear anything.")
            return
        if self.stage == "lurk":
            if t - self.stage_tick == 60 and not d.living.combat_busy("sw_c_brannoc"):
                d.say(self, "sw_c_brannoc", self.MUTTER, tone="whisper")
            if t - self.stage_tick >= 75:
                heard = d.social.heard_recently("sw_c_eamon", "sw_c_brannoc", 30 * 6)
                if heard is None:
                    d.end(self, t, "resolved", "Brannoc kept his voice down; Eamon heard nothing worth soup.")
                    return
                d.add_note("sw_c_eamon", "Brannoc's crew hits the shed's north wall after the bell")
                g = self._recipient(d)
                self.data["recipient"] = g
                self.stage, self.stage_tick = "run", t
                self.participants = [p for p in self.participants if p != "sw_c_brannoc"] + [g]
                d.borrow(self, "sw_c_eamon", w.bodies[g].pos, f"Hurrying to {d.name(g)} with news", "walking",
                         "nervous", follow_id=g, follow_dist=1.3, face_target=g, partner_id=g)
                self.pos = w.bodies["sw_c_eamon"].pos
                d.update_summary(self, f"Eamon overheard Brannoc and is hurrying across the plaza to {d.name(g)}.")
            return
        g = self.data.get("recipient", "sw_g_corwen")
        if self.stage == "run":
            self.pos = w.bodies["sw_c_eamon"].pos
            if _dist(w.bodies["sw_c_eamon"].pos, w.bodies[g].pos) <= 2.0:
                self.stage, self.stage_tick = "whisper", t
                self.line_idx = 0
                self.next_line_tick = t
            elif t - self.stage_tick > 30 * 25:
                d.end(self, t, "resolved", "Eamon lost his nerve halfway across the plaza.")
            return
        lines = (
            ("sw_c_eamon", "*whistles* A word, Watchman. Tull's crew means the shed tonight—north wall, after the bell.",
             "whisper"),
            (g, "Soup's at the post. Walk on, lamplighter." if g == "sw_g_corwen" else "Noted. Go. Understood?",
             "whisper"),
        )
        if _scripted_lines(d, self, t, lines):
            d.add_note(g, "Eamon says the dockers hit the shed's north wall tonight")
            d.host.story.flags.add("watch_tipped_raid")
            if t - self.data.get("last_line_tick", t) >= 45:
                d.end(self, t, "resolved", f"Eamon sold Brannoc's plan to {d.name(g)} for a bowl of soup.")

    def on_player_engaged(self, d: WorldEventDirector, nid: str, t: int) -> None:
        if nid == "sw_c_eamon" and self.active and self.stage in ("run", "whisper"):
            d.end(self, t, "interrupted", "Kael stopped Eamon mid-errand.")

    def on_social(self, d: WorldEventDirector, verb: str, nid: str, t: int) -> Optional[str]:
        if nid != "sw_c_eamon" or self.stage not in ("lurk", "run"):
            return None
        a = d.host.built.harness.agents["sw_c_eamon"]
        trust = float(a.memory.relationship("player").trust)
        if verb == "antagonize" or (verb in ("inquire", "defuse") and trust >= 0.12) or \
                (verb == "inquire" and self.stage == "run"):
            line = "*whistle dies* Alright! Tull's lot—the shed, north wall, after the bell. I only sell it for soup!"
            d.say(self, "sw_c_eamon", line, tone="casual")
            d.lead("eamon_informer", "Eamon Sells Gossip to the Watch",
                   "Cornered mid-errand, the lamplighter Eamon Brisk admitted he sells the dockers' plans to the "
                   "Watch for a bowl of soup. Brannoc's crew means to breach the shed's north wall after the bell.")
            d.remember("sw_c_eamon", "cornered me and made me spill the dockers' plan", -0.35, tags=("pestered",))
            d.end(self, t, "interrupted", "Kael cornered Eamon; the lamplighter spilled and never reached the Watch.")
            return line
        line = "Just off to trim the watch lantern, friend. Most correct. *whistles*"
        d.say(self, "sw_c_eamon", line, tone="casual")
        self.data["lied"] = True
        return line


class SmugglerSignal(HarborEvent):
    SIGNAL_AT = (15.9, 3.75)
    CORWEN_AT = (16.5, 4.35)
    BRAM_MEET = (11.2, 14.55)

    def __init__(self) -> None:
        super().__init__("smuggler_signal", "Lantern on the Eastern Pier", cooldown_ticks=30 * 190,
                         pos=(15.9, 3.75), summary="Magda swings the pier lantern toward a bobbing skiff.")

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        w = d.world
        if w.world_beat not in ("calm", "rain", "dusk_curfew"):
            return False
        ids = ("sw_c_magda", "sw_g_corwen")
        if not all(d.free(n, t) for n in ids):
            return False
        if _dist(w.bodies["sw_c_magda"].pos, self.SIGNAL_AT) > 14.0:
            return False
        ys = w.bodies["sw_g_ysolde"]
        if not d.host.combat.is_npc_down("sw_g_ysolde") and (_dist(ys.pos, self.SIGNAL_AT) < 10.0 or
                                                             d.perceives("sw_g_ysolde", "sw_g_corwen")):
            return False
        return not d.kael_near_any(ids)

    def start(self, d: WorldEventDirector, t: int) -> None:
        self.pos = self.SIGNAL_AT
        d.borrow(self, "sw_c_magda", self.SIGNAL_AT, "Signalling the skiff", "spying", "scheming",
                 face=-math.pi / 2)

    def _private(self, d: WorldEventDirector, ids: Sequence[str], watchers: Sequence[str]) -> bool:
        return not any(d.perceives(o, n, 6.0) for o in watchers for n in ids)

    def tick(self, d: WorldEventDirector, t: int) -> None:
        w = d.world
        if _broken(d, self, ("sw_c_magda",), t):
            d.end(self, t, "interrupted", "Magda abandoned the pier.")
            return
        if self.stage == "gather":
            if _gathered(d, self, ("sw_c_magda",), t, timeout=30 * 14):
                self.stage, self.stage_tick = "signal", t
                d.say(self, "sw_c_magda", "*Two swings of the lantern* Come on, you slow-oared eels.", tone="whisper")
                for g in ("sw_g_pell", "sw_g_ysolde", "sw_g_harl"):
                    if d.perceives(g, "sw_c_magda", 4.0) and w.can_see(g, "sw_c_magda"):
                        d.add_note(g, "Magda swinging the pier lantern at a skiff")
                if d.free("sw_g_corwen", t, owner="event:smuggler_signal"):
                    d.borrow(self, "sw_g_corwen", self.CORWEN_AT, "Selling writs on the pier", "whispering",
                             "scheming", face_target="sw_c_magda", partner_id="sw_c_magda")
                    d.living.set_override("sw_c_magda", f"event:{self.event_id}", PRIO_EVENT, self.SIGNAL_AT,
                                          "Buying watch-writs", "whispering", "scheming",
                                          face_target="sw_g_corwen", partner_id="sw_g_corwen")
                    d.update_summary(self, "Corwen leaves the shed gate to meet Magda on the pier.")
            return
        if self.stage == "signal":
            if "sw_g_corwen" not in self.participants:
                self.stage, self.stage_tick = "parcel", t
                return
            if not self._private(d, ("sw_g_corwen", "sw_c_magda"), ("sw_g_ysolde", "sw_g_pell")):
                d.say(self, "sw_g_corwen", "Move along, eel-wife. Fees are posted.", tone="bark")
                d.end(self, t, "interrupted", "Watch eyes on the pier; Corwen pretended to fine Magda.")
                return
            if _gathered(d, self, ("sw_g_corwen",), t, timeout=30 * 14):
                lines = (
                    ("sw_c_magda", "Runner says the cordon's thin tonight. Writs for three?", "whisper"),
                    ("sw_g_corwen", "Three writs, nine silver. Fees, not favors.", "whisper"),
                    ("sw_c_magda", "Gossip says your rookie counts boats. Keep him counting gulls.", "whisper"),
                )
                before = self.line_idx
                done = _scripted_lines(d, self, t, lines)
                if self.line_idx != before and self.line_idx >= 2 and \
                        any(d.kael_watching(n, 1.6, 7.0) for n in ("sw_g_corwen", "sw_c_magda")):
                    d.lead("corwen_writs", "Corwen Sells Watch-Writs",
                           "On the eastern pier, Gate-Watchman Corwen Hale sold Magda three forged watch-writs "
                           "for nine silver.")
                if done:
                    d.release(self, "sw_g_corwen")
                    self.stage, self.stage_tick = "parcel", t
                    self.line_idx = 0
            return
        if self.stage == "parcel":
            if "parcel_started" not in self.data:
                self.data["parcel_started"] = True
                if not d.free("sw_m_bram", t):
                    d.end(self, t, "resolved", "Magda pocketed the writs; the skiff slipped away.")
                    return
                self.pos = self.BRAM_MEET
                d.borrow(self, "sw_c_magda", self.BRAM_MEET, "Carrying a parcel to Bram", "walking", "scheming",
                         face_target="sw_m_bram", partner_id="sw_m_bram")
                d.borrow(self, "sw_m_bram", (11.25, 15.3), "Taking delivery behind the barrels", "whispering",
                         "nervous", face_target="sw_c_magda", partner_id="sw_c_magda")
                d.update_summary(self, "Magda carries a tarred parcel up to Bram's barrels.")
                return
            if not self._private(d, ("sw_m_bram", "sw_c_magda"), ("sw_g_ysolde", "sw_g_pell", "sw_g_harl")):
                d.say(self, "sw_m_bram", "*shrug* Weather's turning, that's all we said.", tone="bark")
                d.end(self, t, "interrupted", "A Watchman wandered close; the parcel stayed under Magda's shawl.")
                return
            if _gathered(d, self, ("sw_c_magda", "sw_m_bram"), t, timeout=30 * 20, m=1.2):
                lines = (
                    ("sw_c_magda", "Parcel from the skiff. Don't ask what's in it—Una would.", "whisper"),
                    ("sw_m_bram", "Mm. Weather's turning on the water anyway. *shrug*", "whisper"),
                )
                before = self.line_idx
                done = _scripted_lines(d, self, t, lines)
                if self.line_idx != before and any(d.kael_watching(n, 1.6, 7.0) for n in ("sw_m_bram", "sw_c_magda")):
                    d.lead("bram_parcel", "Smuggled Parcel at Bram's Barrels",
                           "Magda Orrin carried a tarred parcel straight from the pier skiff to Bram Kettle's tar barrels.")
                if done and t - self.data.get("last_line_tick", t) >= 45:
                    d.end(self, t, "resolved", "The skiff's parcel vanished behind Bram's tar barrels.")


class WennaCharity(HarborEvent):
    def __init__(self) -> None:
        super().__init__("wenna_charity", "Herring for Nessa's Children", cooldown_ticks=30 * 150,
                         summary="Wenna slips Nessa smoked herring for her children.")

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        w = d.world
        if w.world_beat not in ("calm", "rain"):
            return False
        ids = ("sw_m_wenna", "sw_c_nessa")
        if not all(d.free(n, t) for n in ids):
            return False
        return _dist(w.bodies[ids[0]].pos, w.bodies[ids[1]].pos) <= 9.0 and not d.kael_near_any(ids)

    def start(self, d: WorldEventDirector, t: int) -> None:
        nb = d.world.bodies["sw_c_nessa"]
        self.pos = nb.pos
        d.borrow(self, "sw_m_wenna", nb.pos, "Slipping Nessa smoked herring", "chatting", "warm",
                 follow_id="sw_c_nessa", follow_dist=1.3, face_target="sw_c_nessa", partner_id="sw_c_nessa")
        d.borrow(self, "sw_c_nessa", nb.pos, "Accepting Wenna's charity", "chatting", "warm",
                 face_target="sw_m_wenna", partner_id="sw_m_wenna")

    LINES = (
        ("sw_m_wenna", "Here, love—two herring, wrapped. For the little ones, not for the Guild's ledgers.", "casual"),
        ("sw_c_nessa", "Wenna, I can't—sorry—I'll pay Thursday, I swear it on their heads.", "casual"),
        ("sw_m_wenna", "You'll pay nothing. Bread at four silver—Osric should be strung off his own counter.",
         "casual"),
        ("sw_c_nessa", "Bless you. Sorry. Bless you.", "casual"),
    )

    def tick(self, d: WorldEventDirector, t: int) -> None:
        ids = ("sw_m_wenna", "sw_c_nessa")
        if _broken(d, self, ids, t):
            d.end(self, t, "interrupted", "Trouble broke out; Nessa hurried off.")
            return
        if self.stage == "gather":
            if _gathered(d, self, ids, t, timeout=30 * 10):
                self.stage, self.stage_tick = "gift", t
            return
        if _scripted_lines(d, self, t, self.LINES) and t - self.data.get("last_line_tick", t) >= 45:
            d.end(self, t, "resolved", "Nessa tucked two herring into her shawl for her children.")

    def on_social(self, d: WorldEventDirector, verb: str, nid: str, t: int) -> Optional[str]:
        if verb == "inquire":
            line = "Don't you breathe a word to the Guild, love. Those kids are eating tonight."
            d.say(self, "sw_m_wenna", line, tone="casual")
            return line
        return None


class WatchInspection(HarborEvent):
    def __init__(self) -> None:
        super().__init__("watch_inspection", "The Sergeant Drills the Rookie", cooldown_ticks=30 * 160,
                         summary="Sergeant Ysolde marches up to Pell to test him on curfew law.")

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        w = d.world
        if w.world_beat == "strike_march":
            return False
        ids = ("sw_g_ysolde", "sw_g_pell")
        if not all(d.free(n, t) for n in ids):
            return False
        return _dist(w.bodies[ids[0]].pos, w.bodies[ids[1]].pos) <= 14.0 and not d.kael_near_any(ids)

    def start(self, d: WorldEventDirector, t: int) -> None:
        pb = d.world.bodies["sw_g_pell"]
        self.pos = pb.pos
        d.borrow(self, "sw_g_ysolde", pb.pos, "Drilling the rookie", "confronting", "tense",
                 follow_id="sw_g_pell", follow_dist=1.3, face_target="sw_g_pell", partner_id="sw_g_pell")
        d.borrow(self, "sw_g_pell", pb.pos, "Reciting curfew law", "chatting", "nervous",
                 face_target="sw_g_ysolde", partner_id="sw_g_ysolde")

    def _report(self, d: WorldEventDirector) -> str:
        law = d.host.law
        if law.npc_knows_wanted("sw_g_pell"):
            return "The courier, Sergeant! The one the Watch wants—I saw him! By the law—sorry—I mean it!"
        notes = d.notes.get("sw_g_pell") or []
        if notes:
            return f"Sergeant, I saw {notes[-1]}. By the law I had to tell you. Sorry."
        return "Quiet, Sergeant. Gulls, and Brannoc's lot staring at the shed. Sorry, that's all."

    def tick(self, d: WorldEventDirector, t: int) -> None:
        ids = ("sw_g_ysolde", "sw_g_pell")
        if _broken(d, self, ids, t):
            d.end(self, t, "interrupted", "The drill broke off.")
            return
        if self.stage == "gather":
            if _gathered(d, self, ids, t, timeout=30 * 12):
                self.stage, self.stage_tick = "drill", t
                self.data["report"] = self._report(d)
            return
        lines = (
            ("sw_g_ysolde", "Rookie. Curfew law. Recite.", "casual"),
            ("sw_g_pell", "Quays clear at the bell, no assembly over three, writs on demand—by the law. Sorry, Sergeant.",
             "casual"),
            ("sw_g_ysolde", "What have you seen. Pier. Shed. Understood?", "casual"),
            ("sw_g_pell", self.data.get("report", "Quiet, Sergeant."), "casual"),
            ("sw_g_ysolde", "Good. Eyes open.", "casual"),
        )
        before = self.line_idx
        done = _scripted_lines(d, self, t, lines)
        if before == 3 and self.line_idx == 4:
            for note in (d.notes.get("sw_g_pell") or [])[-2:]:
                d.add_note("sw_g_ysolde", f"Pell reported {note}")
            if d.host.law.npc_knows_wanted("sw_g_pell"):
                d.host.law.share_knowledge("sw_g_pell", "sw_g_ysolde")
        if done and t - self.data.get("last_line_tick", t) >= 45:
            d.end(self, t, "resolved", "Pell recited the law and reported what he'd seen.")


class HarlShakedown(HarborEvent):
    def __init__(self) -> None:
        super().__init__("harl_shakedown", "Harl's 'Curfew Fee'", cooldown_ticks=30 * 170,
                         summary="Watchman Harl tries to squeeze a curfew fee out of a local.")

    def _victim(self, d: WorldEventDirector, t: int) -> Optional[str]:
        w = d.world
        hb = w.bodies["sw_g_harl"]
        for v in ("sw_c_sorcha", "sw_c_nessa"):
            if d.free(v, t) and _dist(w.bodies[v].pos, hb.pos) <= 13.0:
                return v
        return None

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        w = d.world
        if w.world_beat not in ("calm", "rain", "dusk_curfew") or not d.free("sw_g_harl", t):
            return False
        v = self._victim(d, t)
        if v is None or d.kael_near_any(("sw_g_harl", v)):
            return False
        ys = w.bodies["sw_g_ysolde"]
        if not d.host.combat.is_npc_down("sw_g_ysolde") and (_dist(ys.pos, w.bodies[v].pos) < 9.0 or
                                                             d.perceives("sw_g_ysolde", "sw_g_harl")):
            return False
        self.data["victim_pick"] = v
        return True

    def start(self, d: WorldEventDirector, t: int) -> None:
        v = self.data.get("victim_pick") or "sw_c_nessa"
        self.data["victim"] = v
        vb = d.world.bodies[v]
        self.pos = vb.pos
        self.summary = f"Harl leans on {d.name(v)} for a 'curfew fee'."
        d.borrow(self, "sw_g_harl", vb.pos, f"Shaking down {d.name(v)}", "confronting", "scheming",
                 follow_id=v, follow_dist=1.25, face_target=v, partner_id=v)
        d.borrow(self, v, vb.pos, "Being shaken down by Harl", "arguing", "angry",
                 face_target="sw_g_harl", partner_id="sw_g_harl")

    def lines(self) -> tuple[tuple[str, str, str], ...]:
        v = self.data.get("victim", "sw_c_nessa")
        if v == "sw_c_sorcha":
            return (
                ("sw_g_harl", "Eh? Curfew fee, love. Three silver, or the tavern gets inspected—and my knees hate inspections.",
                 "heated"),
                ("sw_c_sorcha", "Three silver? It's not even the bell! Ten to seven by the tavern clock, Watchman!", "heated"),
                ("sw_g_harl", "Then you've got time to pay, haven't you?", "heated"),
                ("sw_c_sorcha", "Take it and choke on it.", "heated"),
            )
        return (
            ("sw_g_harl", "Eh? Ration-line fee, widow. Three silver, or your chit goes missing.", "heated"),
            ("sw_c_nessa", "Three—sorry—I haven't three! My children—", "heated"),
            ("sw_g_harl", "Children cost money, eh? So does standing in my line.", "heated"),
            ("sw_c_nessa", "Here. Here. Just leave us be.", "heated"),
        )

    def tick(self, d: WorldEventDirector, t: int) -> None:
        v = self.data.get("victim", "sw_c_nessa")
        ids = ("sw_g_harl", v)
        if _broken(d, self, ids, t):
            d.end(self, t, "interrupted", "The shakedown broke up.")
            return
        if (t + 1) % 6 == 0 and not d.host.combat.is_npc_down("sw_g_ysolde") and \
                d.perceives("sw_g_ysolde", "sw_g_harl", 6.0):
            d.say(self, "sw_g_harl", "Just reminding the lady of curfew, Sergeant!", tone="bark")
            d.add_note("sw_g_ysolde", f"Harl squeezing {d.name(v)} for coin")
            d.end(self, t, "interrupted", "Ysolde came into sight; Harl remembered his manners.")
            return
        if self.stage == "gather":
            if _gathered(d, self, ids, t, timeout=30 * 14):
                self.stage, self.stage_tick = "squeeze", t
                d.update_summary(self, f"Harl is squeezing {d.name(v)} for three silver. Step in?")
            return
        if _scripted_lines(d, self, t, self.lines(), gap=110) and t - self.data.get("last_line_tick", t) >= 45:
            if any(d.kael_watching(n, 0.0, 7.0) for n in ids):
                d.remember(v, "stood by while Harl took my silver", -0.1, salience=0.3)
            d.end(self, t, "resolved", f"Harl pocketed {d.name(v)}'s three silver.")

    def _resolve_by_kael(self, d: WorldEventDirector, t: int, how: str, trust: float) -> None:
        v = self.data.get("victim", "sw_c_nessa")
        d.remember(v, f"{how} when Harl tried to shake me down", trust, salience=0.85, tags=("helped", "warm_trade"))
        w = d.world
        for other in CAST_ORDER:
            if other in (v, "sw_g_harl") or d.host.combat.is_npc_down(other):
                continue
            if _dist(w.bodies[other].pos, w.bodies["player"].pos) <= 9.0 and w.can_see(other, "player"):
                d.remember(other, f"stood up for {d.name(v)} against Harl's shakedown", 0.3, salience=0.45)
        d.remember("sw_g_harl", "spoiled my curfew fee", -0.4, salience=0.6, tags=("hostile",))

    def on_social(self, d: WorldEventDirector, verb: str, nid: str, t: int) -> Optional[str]:
        if self.stage != "squeeze" and verb != "pay":
            return None
        v = self.data.get("victim", "sw_c_nessa")
        if verb == "defuse":
            line = "Eh? Fine, fine—nobody pays tonight. My knees want the walk anyway."
            d.say(self, "sw_g_harl", line, tone="casual")
            self._resolve_by_kael(d, t, "talked Harl down", 0.55)
            d.end(self, t, "resolved", f"Kael talked Harl out of fleecing {d.name(v)}.")
            return line
        if verb == "antagonize" and nid == "sw_g_harl":
            line = "Eh? You want to pay her fee in teeth, courier? ...Not worth my knees."
            d.say(self, "sw_g_harl", line, tone="heated")
            self._resolve_by_kael(d, t, "faced Harl down", 0.5)
            d.end(self, t, "resolved", f"Kael faced Harl down; {d.name(v)} kept her silver.")
            return line
        if verb == "pay":
            if d.host.player_silver < 3:
                d.host._broadcast({"type": "toast", "kind": "warn", "text": "You need 3 silver to pay the 'fee'."})
                return "(not enough silver)"
            d.host.player_silver -= 3
            line = "Eh? Generous courier. Fee's paid, love. Off you go."
            d.say(self, "sw_g_harl", line, tone="casual")
            thanks = "Sorcha won't forget this, courier. Ale's on me." if v == "sw_c_sorcha" else \
                "You—sorry—you paid it? Bless you. My two will hear of you."
            d.say(self, v, thanks, tone="casual")
            self._resolve_by_kael(d, t, "paid my curfew fee", 0.95)
            try:
                d.world.add_public_reputation(f"paid {d.name(v)}'s curfew fee to Harl")
            except ValueError:
                pass
            d.host._broadcast({"type": "toast", "kind": "coin", "text": f"Paid 3s for {d.name(v)}. The quay noticed."})
            d.lead(f"paid_fee_{v}", f"Paid {d.name(v)}'s 'Curfew Fee'",
                   f"You paid Watchman Harl's made-up three-silver fee for {d.name(v)}. Word travels on the quay.")
            d.end(self, t, "resolved", f"Kael paid {d.name(v)}'s fee; the quay noticed.")
            return line
        if verb == "inquire":
            line = "Eh? Watch business, courier. Unless you're paying her fee?"
            d.say(self, "sw_g_harl", line, tone="casual")
            return line
        return None


class CurfewSweep(HarborEvent):
    BREAKERS = ("sw_c_nessa", "sw_c_aldo", "sw_c_una", "sw_c_brannoc", "sw_m_liesel", "sw_m_wenna", "sw_m_hesk")
    HAILS = {
        "sw_g_ysolde": "Bell's rung. Home. Now.",
        "sw_g_pell": "Off the quay, please! By the law! Sorry!",
        "sw_g_harl": "Eh? Bell's gone. Shift yourself.",
        "sw_g_corwen": "After the bell the fee doubles. Or go home.",
    }
    REPLIES = {
        "sw_c_brannoc": ("Make us. *spits*", "heated"),
        "sw_c_aldo": ("Aye, aye. Heaving to.", "casual"),
        "sw_c_nessa": ("Sorry! Going, going!", "casual"),
        "sw_c_una": ("The bell and I are old friends, child.", "casual"),
    }

    def __init__(self) -> None:
        super().__init__("curfew_sweep", "Curfew Sweep", cooldown_ticks=30 * 30,
                         summary="The Watch sweeps the quays after the bell.")

    def can_start(self, d: WorldEventDirector, t: int) -> bool:
        return d.world.world_beat in ("dusk_curfew", "police_cordon")

    def start(self, d: WorldEventDirector, t: int) -> None:
        self.pos = STATIONS["bell_post"][:2]
        self.participants = [g for g in ("sw_g_ysolde", "sw_g_pell", "sw_g_harl", "sw_g_corwen")
                             if not d.host.combat.is_npc_down(g)]
        self.data["hailed"] = {}

    def on_player_engaged(self, d: WorldEventDirector, nid: str, t: int) -> None:
        return                                     # talking to a Watchman never cancels the curfew

    def tick(self, d: WorldEventDirector, t: int) -> None:
        w = d.world
        if w.world_beat not in ("dusk_curfew", "police_cordon"):
            d.end(self, t, "resolved", "The curfew sweep ended.")
            return
        if (t - self.start_tick) % 45 != 0:
            return
        hailed: dict[str, int] = self.data.setdefault("hailed", {})
        for g in ("sw_g_ysolde", "sw_g_pell", "sw_g_harl", "sw_g_corwen"):
            if d.host.combat.is_npc_down(g) or d.living.combat_busy(g) or g in d.host.active_speech or \
                    d.host.law.npc_busy(g):
                continue
            gb = w.bodies[g]
            for c in self.BREAKERS:
                if t - hailed.get(c, -10**9) < 30 * 40 or d.living.combat_busy(c) or c in d.host.active_speech:
                    continue
                step = d.living.current_step(c)
                if step is not None and step.station in ("home_w", "home_e", "hearth") and \
                        d.living.shifts[c].phase == "working":
                    continue
                cb = w.bodies[c]
                if _dist(gb.pos, cb.pos) > 7.0 or not w.can_see(g, c):
                    continue
                hailed[c] = t
                self.pos = gb.pos
                d.say(self, g, self.HAILS[g], tone="bark", partner_id=c)
                rep = self.REPLIES.get(c)
                if rep is not None:
                    d.say(self, c, rep[0], tone=rep[1], partner_id=g)
                if c != "sw_c_brannoc" and d.free(c, t):
                    home = "home_e" if c == "sw_m_liesel" else "home_w"
                    d.living.set_override(c, "event:curfew_home", PRIO_EVENT - 1, STATIONS[home][:2],
                                          "Hurrying home past the Watch", "walking", "fearful",
                                          until_tick=t + 30 * 20, kind="travel")
                d.update_summary(self, f"{d.name(g)} hailed {d.name(c)} off the quay.")
                return

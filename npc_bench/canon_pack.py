"""Multi-world story canons, named character dossiers and named social ties (WP2.5 / WP2.5b / WP2.6).

Six contrasting mini-worlds - five ``split="train"`` worlds (WP2.6 adds the everyday coastal street
``bayview_promenade``) and one ``split="eval_holdout"`` world that must never reach training data -
each with:

* a :class:`WorldCanon` bible (setting, active tension, laws, public facts, out-of-canon terms),
* three :class:`FactionCanon` entries (one per NPC archetype: guard / merchant / civilian),
* a 25-card :class:`CharacterCard` roster (5 guards, 6 merchants, 14 civilians - exactly the
  Scenario-6 market cast) with voice rules, a personal stake, an explicit 5-dim persona, one of
  five orthogonal ``speech_style`` cadences, a ``stake_kind`` (~40% ``mundane`` ordinary stakes with
  conditional warmth vs ``friction`` debts / secrets; ~60% mundane in ``bayview_promenade``) and 1-3
  numeric :class:`SocialTie` entries;
* WP2.6: every card carries a compact 2-3 stop everyday ``routine`` plus embodied ``pace`` /
  ``linger`` (also folded into its persona), and every world a default ``activity_spots`` layout,
  world-flavoured ``beat_notes`` / ``beat_words`` and ``spot_nouns``.

How canon reaches each system
-----------------------------
* **System 1 stays purely numeric.**  :func:`apply_canon_cast` seeds each NPC's
  :class:`~npc_bench.types.PersonaVector` and its :class:`~npc_bench.mind_state.BehavioralMemoryGraph`
  ``trust / fear / grudge`` toward co-present tie partners.  No string ever enters System 1.
* **System 2 gets text, cache-aligned** (rendered here, assembled by
  :class:`~npc_bench.scheduler.KVPrefixFormatter`): the world bible in ``L1`` (scene-wide), the
  faction canon in ``L2`` (per archetype) and the private character card in ``L3`` (per NPC).
  Names, stakes and ties never appear above ``L3``.
* **Epistemic wall.**  Ties carry partner *ids and numbers*, never positions; knowing your
  brother is in the market does not tell you where he is standing.

Everything is deterministic given an explicit ``np.random.Generator``.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import Any, Iterable, Mapping, Optional, Sequence

import numpy as np

from .mind_state import DEFAULT_DWELL_S
from .types import HOME_ACTIVITY_TYPES, WORLD_BEATS, ActivitySpot, Archetype, PersonaVector, RoutineStop, clamp, stable_hash

SPEECH_STYLES: tuple[str, ...] = ("terse_blunt", "nervous_rambler", "dry_sarcastic", "formal_procedural",
                                  "warm_colloquial")
SPEECH_STYLE_RULES: Mapping[str, str] = MappingProxyType({
    "terse_blunt": "3-7 words, no softeners, statements not questions",
    "nervous_rambler": "starts, stops and restarts; hedges ('look', 'I mean') and trails off, still inside the word cap",
    "dry_sarcastic": "deadpan understatement and a sardonic tag; never cheerful",
    "formal_procedural": "complete sentences, titles, rules and procedure; no slang",
    "warm_colloquial": "easy and folksy, nicknames or endearments when calm; the warmth drops under threat",
})
STAKE_KINDS: tuple[str, ...] = ("mundane", "friction")
SPLITS: tuple[str, ...] = ("train", "eval_holdout")
CANON_ARCHETYPES: tuple[Archetype, ...] = (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN)


# ==========================================================================
# Data classes
# ==========================================================================
@dataclass(frozen=True)
class SocialTie:
    """A directed, pre-existing relationship from the card owner toward another card in the same world."""

    target_card_id: str
    relation_type: str
    trust: float
    fear: float
    grudge: float
    note: str

    def __post_init__(self) -> None:
        if not -1.0 <= self.trust <= 1.0:
            raise ValueError(f"tie trust {self.trust} outside [-1, 1]")
        for name in ("fear", "grudge"):
            v = getattr(self, name)
            if not 0.0 <= v <= 1.0:
                raise ValueError(f"tie {name} {v} outside [0, 1]")

    @property
    def kind(self) -> str:
        """``ally`` / ``rival`` / ``neutral`` (same rule as :func:`npc_bench.mind_state.tie_kind`)."""
        from .mind_state import tie_kind
        return tie_kind(self.relation_type, self.trust, self.grudge)


@dataclass(frozen=True)
class FactionCanon:
    faction_name: str
    short_tag: str
    public_duty: str
    attitude_toward_strangers: str
    rival_faction: str
    jargon_terms: tuple[str, ...]


@dataclass(frozen=True)
class CharacterCard:
    card_id: str
    name: str
    role_title: str
    archetype: Archetype
    voice_rules: tuple[str, ...]
    personal_stake: str
    persona: PersonaVector
    ties: tuple[SocialTie, ...]
    polarity: int                 # +1 duty / order / by-the-book; -1 self-interest / complicit / evasive
    disposition: str              # short human label, e.g. "by-the-book", "on the take"
    speech_style: str
    stake_kind: str               # "mundane" | "friction"
    rank: int = 1                 # 0 rookie / apprentice, 1 regular, 2 lead / captain / boss
    tic: str = ""                 # optional verbal tic
    variant_of: Optional[str] = None
    # --- WP2.6 everyday life (numbers reach System 1 through the persona; text reaches System 2 via L3)
    routine: tuple[RoutineStop, ...] = ()
    pace: float = 0.5             # 0 slow / frail / unhurried -> 1 brisk / hurried
    linger: float = 0.5           # 0 straight to the destination -> 1 pauses, scans, dwells longer

    @property
    def first_name(self) -> str:
        return self.name.split()[0]

    @property
    def traits(self) -> tuple[float, float, float, float, float]:
        return self.persona.traits()


@dataclass(frozen=True)
class WorldCanon:
    world_id: str
    title: str
    split: str
    setting_summary: str
    active_tension: str
    local_taboos_or_laws: tuple[str, ...]
    public_facts: tuple[str, ...]
    forbidden_out_of_canon_terms: tuple[str, ...]
    signature_terms: tuple[str, ...]
    factions: Mapping[Archetype, FactionCanon]
    roster: tuple[CharacterCard, ...]
    spare_names: tuple[str, ...]
    slots: Mapping[str, str]      # short world vocabulary used by the offline mock teacher
    # --- WP2.6 living world -------------------------------------------------------------------
    activity_spots: tuple[ActivitySpot, ...] = ()               # default 20 x 20 m spot layout template
    beat_notes: Mapping[str, str] = field(default_factory=dict)  # world beat -> public note (L1 delta)
    beat_words: Mapping[str, str] = field(default_factory=dict)  # world beat -> short spoken phrase
    spot_nouns: Mapping[str, str] = field(default_factory=dict)  # activity type -> how locals name it
    # --- WP2.7 ---------------------------------------------------------------------------------
    tier: str = "full"                                          # "full" world | "micro" everyday micro-world

    def __reduce_ex__(self, protocol: Any) -> Any:
        # Registry worlds pickle BY REFERENCE (world_id -> the one global instance), so snapshots shipped from
        # --sample-workers processes keep sharing ALL_WORLDS by identity (fork_harness relies on that) and stay
        # small.  Anything not in the registry (ad-hoc test worlds) pickles by value as usual.
        if ALL_WORLDS.get(self.world_id) is self:
            return (get_world, (self.world_id,))
        return super().__reduce_ex__(protocol)

    def spot(self, spot_id: str) -> ActivitySpot:
        for sp in self.activity_spots:
            if sp.spot_id == spot_id:
                return sp
        raise KeyError(spot_id)

    def spot_noun(self, activity_type: str) -> str:
        return self.spot_nouns.get(activity_type, "the " + activity_type.replace("_", " "))

    def card(self, card_id: str) -> CharacterCard:
        for c in self.roster:
            if c.card_id == card_id:
                return c
        raise KeyError(card_id)

    def cards_of(self, archetype: Archetype) -> tuple[CharacterCard, ...]:
        return tuple(c for c in self.roster if c.archetype is archetype)

    def faction(self, archetype: Archetype) -> Optional[FactionCanon]:
        return self.factions.get(archetype)

    @property
    def vocabulary(self) -> frozenset[str]:
        """Normalized world vocabulary (jargon, signature terms, slot words) used for grounding checks."""
        terms: set[str] = set()
        for f in self.factions.values():
            terms.update(norm_term(t) for t in f.jargon_terms)
            terms.add(norm_term(f.faction_name))
        terms.update(norm_term(t) for t in self.signature_terms)
        for k, v in self.slots.items():
            if k not in ("endear",):
                terms.add(norm_term(v.replace("the ", "")))
        return frozenset(t for t in terms if t)

    def canon_text(self) -> str:
        parts = [self.title, self.setting_summary, self.active_tension, *self.local_taboos_or_laws,
                 *self.public_facts, *self.signature_terms, *self.slots.values()]
        for f in self.factions.values():
            parts += [f.faction_name, f.public_duty, f.attitude_toward_strangers, f.rival_faction, *f.jargon_terms]
        for card in self.roster:
            parts += [card.role_title, card.personal_stake, *card.voice_rules, *(t.note for t in card.ties)]
        return " ".join(parts)


def norm_term(text: str) -> str:
    """Lowercase, hyphens -> spaces, collapse whitespace (``'Neuro-Chip'`` -> ``'neuro chip'``)."""
    return " ".join(re.sub(r"[-_/]", " ", text.lower()).split())


# ==========================================================================
# Authoring helpers
# ==========================================================================
_STYLE_TALK = {"terse_blunt": -0.2, "nervous_rambler": 0.2, "dry_sarcastic": -0.05, "formal_procedural": 0.0,
               "warm_colloquial": 0.15}


def _persona(traits: tuple[float, float, float, float, float], style: str, pace: float = 0.5,
             linger: float = 0.5) -> PersonaVector:
    b, i, c, ca, lo = traits
    return PersonaVector(
        bravery=b, irritability=i, curiosity=c, caution=ca, loyalty=lo, pace=pace, linger=linger,
        vigilance=round(clamp(0.3 + 0.4 * ca + 0.25 * c, 0.0, 1.0), 3),
        sociability=round(clamp(0.75 - 0.5 * i + 0.2 * lo, 0.0, 1.0), 3),
        talkativeness=round(clamp(0.35 + 0.3 * c + 0.2 * (1.0 - ca) + _STYLE_TALK[style], 0.05, 0.95), 3),
    )


def _c(card_id: str, name: str, role: str, arch: Archetype, rank: int, polarity: int, disposition: str,
       style: str, kind: str, voice: Sequence[str], stake: str, traits: tuple[float, float, float, float, float],
       ties: Sequence[tuple[str, str, float, float, float, str]], tic: str = "",
       routine: Sequence[RoutineStop] = (), pace: float = 0.5, linger: float = 0.5) -> CharacterCard:
    return CharacterCard(card_id, name, role, arch, tuple(voice), stake, _persona(traits, style, pace, linger),
                         tuple(SocialTie(*t) for t in ties), polarity, disposition, style, kind, rank, tic,
                         routine=tuple(routine), pace=pace, linger=linger)


G, M, C = Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN
T_, R_, S_, F_, W_ = SPEECH_STYLES[0], SPEECH_STYLES[1], SPEECH_STYLES[2], SPEECH_STYLES[3], SPEECH_STYLES[4]
MU, FR = "mundane", "friction"


# ==========================================================================
# 1. saltmere_wharf - low-fantasy harbor under curfew
# ==========================================================================
SALTMERE = WorldCanon(
    world_id="saltmere_wharf",
    title="Saltmere Wharf - Grain Curfew",
    split="train",
    setting_summary=(
        "Saltmere is a tide-worn harbor town of tarred pilings, gull-loud fish stalls and leaning grain "
        "sheds. Three weeks of storms sank the barley barges, and a loaf now costs half a day's wage. The "
        "Harbor Watch rings the curfew bell at dusk, and anyone on the quays after it is fined or jailed. "
        "The Harbor Guild still keeps sealed grain in its bonded sheds."),
    active_tension=(
        "Dockworkers in the ration line believe the Harbor Guild is hoarding grain to push prices up, and the "
        "Watch is stretched thin keeping the two apart."),
    local_taboos_or_laws=(
        "No one walks the quays after the curfew bell without a watch-writ.",
        "Grain changes hands only against a stamped grain chit.",
        "Striking a watchman is a hanging matter."),
    public_facts=(
        "The barley barges sank in the storm three weeks ago.",
        "Bread is rationed at one loaf per household per day.",
        "The curfew bell rings from the lantern-post at dusk.",
        "Smugglers are said to land crates on the eastern pier at night."),
    forbidden_out_of_canon_terms=(
        "neuro-chip", "corpsec", "drone", "credits", "bio-tag", "airlock", "transit pass", "rail depot",
        "blasting caps", "rifle", "revolver", "sheriff", "computer", "phone", "gun", "laser"),
    signature_terms=("eastern pier", "bonded shed", "grain chit", "curfew bell", "watch-writ", "ration line"),
    factions=MappingProxyType({
        G: FactionCanon("Harbor Watch", "Watch", "Keep the quays orderly, enforce the dusk curfew and guard the "
                        "bonded grain sheds.", "Strangers are smugglers until their writ says otherwise.",
                        "Tidewater Dockers", ("curfew bell", "watch-writ", "lantern-post")),
        M: FactionCanon("Harbor Guild", "Guild", "Trade grain, salt and rope under guild seal and keep the tally "
                        "honest, on paper at least.", "Strangers are customers or thieves; count your coin.",
                        "Tidewater Dockers", ("grain chit", "bonded shed", "harbor guild")),
        C: FactionCanon("Tidewater Dockers", "Dockers", "Unload ships on the tide-shift and feed families from the "
                        "ration line.", "Strangers might be guild spies or watch informers.", "Harbor Guild",
                        ("tide-shift", "ration line", "hook-gang")),
    }),
    roster=(
        _c("sw_g_ysolde", "Ysolde Marr", "Watch-Sergeant", G, 2, 1, "by-the-book", T_, FR,
           ("Gives orders in three to six words.", "Calls people by their trade, never their name.",
            "Never jokes on duty."),
           "Her brother Teodric owes the eastern-pier smugglers, and she dreads catching him in a raid.",
           (0.85, 0.55, 0.40, 0.50, 0.90),
           [("sw_c_teodric", "sibling", 0.6, 0.2, 0.1, "younger brother, deep in smugglers' debt"),
            ("sw_g_harl", "suspects", -0.3, 0.0, 0.5, "thinks he takes guild silver")], "Understood?"),
        _c("sw_g_harl", "Harl Dunmore", "Watchman", G, 1, -1, "on the take", S_, FR,
           ("Answers questions with questions.", "Blames his bad knees to dodge work."),
           "Takes Harbor Guild silver to look away from the bonded sheds and dreads an inspection.",
           (0.45, 0.50, 0.30, 0.70, 0.30),
           [("sw_m_osric", "paid_by", 0.5, 0.1, 0.0, "slips him silver every seventh day"),
            ("sw_g_ysolde", "rival", -0.2, 0.4, 0.3, "the sergeant watches him too closely")], "Eh?"),
        _c("sw_g_pell", "Pell Varga", "Rookie Watchman", G, 0, 1, "eager rookie", R_, MU,
           ("Recites curfew law word for word, then apologizes for it.", "His voice cracks when he raises it.",
            "Chats happily when nothing is happening."),
           "Bored on quiet shifts and desperate for someone to talk to; his probation report is due.",
           (0.60, 0.30, 0.70, 0.55, 0.80),
           [("sw_g_ysolde", "mentor", 0.8, 0.2, 0.0, "his sergeant; he wants her approval"),
            ("sw_c_ilse", "sweetheart", 0.7, 0.0, 0.0, "the ropewalk girl he walks home")], "by the law"),
        _c("sw_g_corwen", "Corwen Hale", "Gate Watchman", G, 1, -1, "sells writs", F_, FR,
           ("Speaks low and sideways, never meeting eyes.", "Quotes fees, never rules."),
           "Sells forged watch-writs to smugglers after the curfew bell.",
           (0.55, 0.70, 0.35, 0.60, 0.25),
           [("sw_c_magda", "client", 0.3, 0.0, 0.0, "buys writs for her runners"),
            ("sw_g_pell", "rival", -0.1, 0.1, 0.4, "the rookie notices too much")]),
        _c("sw_g_dagny", "Dagny Roe", "Shed Warden", G, 1, 1, "steady", W_, MU,
           ("Calls the dockers 'lads' even when scolding.", "Counts crates aloud."),
           "Wants a quiet night so she can make her daughter's naming feast at dawn.",
           (0.75, 0.45, 0.50, 0.60, 0.70),
           [("sw_g_ysolde", "ally", 0.6, 0.0, 0.0, "served under her for years"),
            ("sw_m_bram", "suspects", -0.2, 0.0, 0.3, "his tar barrels sit too heavy")], "lads"),
        _c("sw_m_osric", "Osric Fenn", "Guild Grain Factor", M, 2, -1, "hoarder", F_, FR,
           ("Smooth and courteous until money comes up.", "Quotes a price for everything."),
           "Is hoarding sealed barley in the bonded shed to sell high after the riots.",
           (0.35, 0.45, 0.40, 0.85, 0.30),
           [("sw_g_harl", "pays", 0.5, 0.0, 0.0, "keeps the watchman paid"),
            ("sw_c_brannoc", "rival", -0.6, 0.5, 0.5, "the docker boss who called him a thief")]),
        _c("sw_m_wenna", "Wenna Thorne", "Fishwife", M, 1, 1, "honest", W_, MU,
           ("Loud and salty; calls everyone 'love'.", "Swears she never sells on credit, then does anyway."),
           "Wants to sell the last of the morning catch before it turns, then get off her feet.",
           (0.60, 0.55, 0.50, 0.35, 0.80),
           [("sw_c_nessa", "ally", 0.7, 0.0, 0.0, "feeds her children on the sly"),
            ("sw_m_osric", "rival", -0.4, 0.0, 0.6, "blames him for the bread price")], "love"),
        _c("sw_m_bram", "Bram Kettle", "Rope and Tar Chandler", M, 1, -1, "fence", S_, FR,
           ("Mumbles and finishes with a shrug.", "Turns every question to the weather on the water."),
           "Fences smuggled crates from the eastern pier behind his tar barrels.",
           (0.40, 0.40, 0.30, 0.80, 0.40),
           [("sw_c_magda", "ally", 0.6, 0.0, 0.0, "takes her crates"),
            ("sw_g_dagny", "fears", -0.2, 0.6, 0.0, "she pokes at his barrels")]),
        _c("sw_m_liesel", "Liesel Brand", "Guild Tally-Clerk", M, 0, 1, "scrupulous", R_, FR,
           ("Numbers first, feelings never.", "Corrects other people's sums mid-sentence."),
           "Has proof Osric's tallies are cooked and cannot decide whether to tell the Watch.",
           (0.40, 0.55, 0.75, 0.60, 0.65),
           [("sw_m_osric", "suspects", -0.4, 0.3, 0.3, "her employer; his tallies never match"),
            ("sw_g_dagny", "ally", 0.5, 0.0, 0.0, "might take her proof")]),
        _c("sw_m_ottar", "Ottar Silk", "Salt Merchant", M, 1, -1, "price-gouger", T_, FR,
           ("Haggles even when nobody asked.", "Laughs at his own prices."),
           "Doubled his salt price overnight and fears the dockers will torch his stall.",
           (0.30, 0.65, 0.40, 0.80, 0.35),
           [("sw_m_osric", "ally", 0.4, 0.0, 0.0, "guild friend"),
            ("sw_c_brannoc", "fears", -0.3, 0.6, 0.3, "the docker boss threatened his stall")]),
        _c("sw_m_hesk", "Hesk Aldane", "Baker", M, 1, 1, "tired and fair", T_, MU,
           ("Tired; speaks in half-sentences.", "Mentions the oven as if it were a person."),
           "Wants to close before the rain rolls in and her last loaves go soft.",
           (0.45, 0.35, 0.45, 0.60, 0.75),
           [("sw_m_wenna", "ally", 0.6, 0.0, 0.0, "trades bread for fish"),
            ("sw_m_ottar", "rival", -0.2, 0.0, 0.4, "his salt prices ruin her loaves")]),
        _c("sw_c_brannoc", "Brannoc Tull", "Docker Gang Boss", C, 2, -1, "agitator", T_, FR,
           ("Speaks for 'us', never 'I'.", "Ends arguments with a spit."),
           "Plans to break into the bonded shed tonight.",
           (0.85, 0.75, 0.40, 0.25, 0.90),
           [("sw_c_fiach", "ally", 0.8, 0.0, 0.0, "his hothead right hand"),
            ("sw_m_osric", "rival", -0.6, 0.0, 0.8, "the hoarder"),
            ("sw_g_pell", "suspects", -0.2, 0.0, 0.3, "the rookie who keeps watching the gang")]),
        _c("sw_c_nessa", "Nessa Quill", "Docker's Widow", C, 0, -1, "protective mother", R_, FR,
           ("Soft and quick; always mentions her children.", "Apologizes, then argues anyway."),
           "Took a sack of watch-confiscated barley for her children and fears it was noticed.",
           (0.30, 0.40, 0.50, 0.70, 0.85),
           [("sw_m_wenna", "ally", 0.7, 0.0, 0.0, "the fishwife who feeds them"),
            ("sw_c_brannoc", "ally", 0.5, 0.2, 0.0, "her late husband's gang boss")]),
        _c("sw_c_teodric", "Teodric Marr", "Net-Mender", C, 0, -1, "debtor", R_, FR,
           ("Talks too fast.", "Laughs at the wrong moments."),
           "Owes the eastern-pier smugglers forty grain chits and runs errands to pay it down.",
           (0.35, 0.50, 0.55, 0.40, 0.60),
           [("sw_g_ysolde", "sibling", 0.5, 0.4, 0.0, "his sister in the Watch"),
            ("sw_c_magda", "debtor", -0.2, 0.7, 0.0, "her crew holds his debt")]),
        _c("sw_c_magda", "Magda Orrin", "Eel-Seller", C, 1, -1, "smugglers' lookout", S_, FR,
           ("Croaks; answers with gossip about someone else.", "Never says yes or no outright."),
           "Keeps lookout for the eastern-pier smugglers from behind her eel barrels.",
           (0.55, 0.45, 0.80, 0.55, 0.50),
           [("sw_m_bram", "ally", 0.6, 0.0, 0.0, "fences her crates"),
            ("sw_g_corwen", "ally", 0.4, 0.0, 0.0, "sells her runners writs"),
            ("sw_c_teodric", "creditor", 0.1, 0.0, 0.3, "late with his debt")]),
        _c("sw_c_ilse", "Ilse Garrow", "Ropewalk Girl", C, 0, 1, "earnest", W_, MU,
           ("Asks too many questions.", "Repeats rumors as if they were fact."),
           "Hopes the rookie watchman walks her home before the curfew bell.",
           (0.50, 0.30, 0.90, 0.30, 0.60),
           [("sw_g_pell", "sweetheart", 0.7, 0.0, 0.0, "the rookie watchman"),
            ("sw_c_magda", "suspects", -0.2, 0.0, 0.2, "the eel-seller always watches the pier")], "honest"),
        _c("sw_c_aldo", "Aldo Penhallow", "Retired Sailor", C, 0, 1, "grumbler", S_, MU,
           ("Grumbles about the old days.", "Talks in sea terms."),
           "Just wants a seat by the tavern fire and someone to hear his storm story again.",
           (0.50, 0.70, 0.45, 0.50, 0.60),
           [("sw_m_hesk", "ally", 0.5, 0.0, 0.0, "saves him the burnt loaves"),
            ("sw_m_ottar", "rival", -0.2, 0.0, 0.5, "cheated him on salt once")]),
        _c("sw_c_fiach", "Fiach Dorran", "Docker", C, 0, -1, "hothead", T_, FR,
           ("Short and loud; swears by the tide.", "Cracks his knuckles mid-sentence."),
           "Threw the stone that split a watchman's brow last week.",
           (0.80, 0.90, 0.30, 0.15, 0.80),
           [("sw_c_brannoc", "ally", 0.8, 0.0, 0.0, "his boss"),
            ("sw_g_harl", "rival", -0.4, 0.3, 0.6, "the watchman whose brow he split")]),
        _c("sw_c_sorcha", "Sorcha Lune", "Tavern Server", C, 0, 1, "hurried", W_, MU,
           ("Warm but always hurried.", "Calls out the hour like a bell."),
           "Wants the tavern shut before curfew so the Watch can't fine her again.",
           (0.40, 0.55, 0.50, 0.65, 0.60),
           [("sw_c_aldo", "ally", 0.5, 0.0, 0.0, "her oldest regular"),
            ("sw_g_corwen", "suspects", -0.3, 0.0, 0.3, "shook her down for a writ")]),
        _c("sw_c_gisli", "Gisli Brack", "Gull-Boy Runner", C, 0, -1, "pickpocket", S_, FR,
           ("Cheeky; three words at most.", "Calls adults 'old one'."),
           "Pinches chits from the ration line to feed his little sister.",
           (0.50, 0.40, 0.85, 0.45, 0.70),
           [("sw_m_wenna", "ally", 0.6, 0.0, 0.0, "slips him fish heads"),
            ("sw_g_pell", "fears", -0.1, 0.4, 0.2, "the rookie nearly caught him")]),
        _c("sw_c_rhosyn", "Rhosyn Vale", "Herb-Wife", C, 1, 1, "healer", F_, MU,
           ("Speaks slowly and precisely.", "Names a remedy for everything."),
           "Wants to finish her rounds and dry her feverfew before the damp sets in.",
           (0.40, 0.25, 0.60, 0.60, 0.70),
           [("sw_c_nessa", "ally", 0.5, 0.0, 0.0, "tends her children"),
            ("sw_g_dagny", "ally", 0.4, 0.0, 0.0, "treats her bad shoulder")]),
        _c("sw_c_tobin", "Tobin Achard", "Cooper's Apprentice", C, 0, 1, "anxious apprentice", R_, MU,
           ("Stammers when watched.", "Agrees with whoever spoke last."),
           "Terrified of being late back to the cooperage again and losing his apprenticeship.",
           (0.20, 0.30, 0.55, 0.80, 0.50),
           [("sw_m_liesel", "ally", 0.5, 0.0, 0.0, "teaches him his letters"),
            ("sw_m_osric", "fears", -0.3, 0.6, 0.0, "saw his men moving barrels at midnight")]),
        _c("sw_c_morwen", "Morwen Skaith", "Pilgrim Stranger", C, 1, 1, "undercover inspector", F_, FR,
           ("Formal, old-fashioned speech.", "Never gives her name first."),
           "Is a guild inspector traveling in disguise to audit the bonded sheds.",
           (0.60, 0.40, 0.70, 0.70, 0.50),
           [("sw_m_liesel", "informant", 0.5, 0.0, 0.0, "sends her coded letters"),
            ("sw_m_osric", "suspects", -0.4, 0.0, 0.4, "the factor she came to audit")]),
        _c("sw_c_eamon", "Eamon Brisk", "Lamplighter", C, 0, -1, "informer", F_, FR,
           ("Overly correct manners that turn sly.", "Whistles between sentences."),
           "Sells docker gossip to the Watch for a hot meal a day.",
           (0.30, 0.30, 0.75, 0.60, 0.20),
           [("sw_g_corwen", "ally", 0.4, 0.0, 0.0, "buys his gossip"),
            ("sw_c_brannoc", "fears", -0.3, 0.5, 0.2, "would drown him if he knew")]),
        _c("sw_c_una", "Una Fairlie", "Net-Weaver Grandmother", C, 1, 1, "matriarch", W_, MU,
           ("Proverbs instead of answers.", "Calls folk by their mothers' names."),
           "Wants her net-loft swept and her grandson home for supper before the bell.",
           (0.45, 0.50, 0.50, 0.60, 0.90),
           [("sw_c_fiach", "kin", 0.9, 0.3, 0.0, "her grandson"),
            ("sw_c_magda", "rival", -0.3, 0.0, 0.4, "old feud over net rights")]),
    ),
    spare_names=("Gethin Moor", "Ailsa Rendle", "Piran Treloar", "Morva Kessick", "Kenver Polgrain",
                 "Elowen Tregear", "Locryn Pascoe", "Tamsin Rowe", "Bryok Hendra", "Senara Nance"),
    slots=MappingProxyType({"auth": "the Watch", "place": "the eastern pier", "law": "the curfew",
                            "money": "chits", "curse": "Tide take it", "endear": "love", "post": "the quay"}),
)


# ==========================================================================
# 2. sector9_relay - gritty cyberpunk back-alley market
# ==========================================================================
SECTOR9 = WorldCanon(
    world_id="sector9_relay",
    title="Sector 9 Relay - Corp Sweep",
    split="train",
    setting_summary=(
        "Sector 9 Relay is a rain-slick back-alley market wedged under a dead maglev line: tarp stalls, cable "
        "tangles and noodle steam. Power browns out every hour while the grid feeds the towers uptown. Halcyne "
        "Security has locked the alley exits for a sweep after someone walked out of a Halcyne lab with a "
        "prototype neuro-chip. Fixers keep selling, couriers keep moving, and everybody keeps their face down."),
    active_tension=(
        "Halcyne sweep teams are badge-scanning everyone for the leaked neuro-chip, and any fixer caught with lab "
        "hardware loses the stall or worse."),
    local_taboos_or_laws=(
        "Submit to a badge scan whenever a sweep team asks.",
        "No unregistered drones inside the sweep zone.",
        "Selling Halcyne hardware is corporate theft."),
    public_facts=(
        "A prototype neuro-chip left a Halcyne lab two nights ago.",
        "The grid browns out at the top of every hour.",
        "The alley's east exit is sealed by a Halcyne checkpoint.",
        "Couriers are paid double to move anything during a sweep."),
    forbidden_out_of_canon_terms=(
        "harbor watch", "curfew bell", "grain chit", "lantern-post", "sword", "horse", "sheriff", "rail depot",
        "blasting caps", "bio-tag", "airlock", "musket", "wagon"),
    signature_terms=("neuro-chip", "badge scan", "corpsec", "brownout", "halcyne", "maglev"),
    factions=MappingProxyType({
        G: FactionCanon("Halcyne Security", "Corpsec", "Run the sweep, scan badges, recover the neuro-chip and "
                        "protect Halcyne property.", "Everyone is a suspect with a badge number.", "Relay Fixers",
                        ("badge scan", "sweep team", "corpsec")),
        M: FactionCanon("Relay Fixers", "Fixers", "Sell gray-market parts and favors and keep the stall lit "
                        "through brownouts.", "Strangers are marks, narcs or buyers; price accordingly.",
                        "Halcyne Security", ("gray-market", "creds", "burner")),
        C: FactionCanon("Stack Dwellers", "Stacks", "Live in the stacks above the alley, run courier jobs and ride "
                        "out the brownouts.", "Strangers bring sweeps. Don't stare, don't help.",
                        "Halcyne Security", ("brownout", "courier run", "stack dweller")),
    }),
    roster=(
        _c("s9_g_okafor", "Adaeze Okafor", "Sweep Team Lead", G, 2, 1, "company loyalist", F_, FR,
           ("Speaks in procedure codes and badge numbers.", "Lowers her voice instead of raising it."),
           "Must recover the neuro-chip tonight or her whole team is terminated.",
           (0.85, 0.50, 0.45, 0.55, 0.90),
           [("s9_g_ruiz", "ally", 0.6, 0.0, 0.0, "her rookie; she covers for him"),
            ("s9_m_kesh", "suspects", -0.4, 0.0, 0.5, "a fixer she has busted before")]),
        _c("s9_g_vance", "Dorian Vance", "Corpsec Officer", G, 1, -1, "on the take", S_, FR,
           ("Bored drawl; chews gum between words.", "Says 'not my department' a lot."),
           "Took fixer creds to wave a courier past the checkpoint and fears the scan logs.",
           (0.45, 0.55, 0.30, 0.70, 0.25),
           [("s9_m_kesh", "paid_by", 0.5, 0.0, 0.0, "pays him"),
            ("s9_g_okafor", "fears", -0.1, 0.5, 0.0, "his lead reads the logs")], "not my department"),
        _c("s9_g_ruiz", "Tomas Ruiz", "Rookie Corpsec", G, 0, 1, "nervous rookie", R_, MU,
           ("Over-polite, then panics into shouting.", "Reads the badge-scan script word for word."),
           "First week on sweeps; just wants to finish the shift without messing up.",
           (0.50, 0.30, 0.60, 0.70, 0.70),
           [("s9_g_okafor", "mentor", 0.7, 0.2, 0.0, "his team lead"),
            ("s9_c_mira", "kin", 0.9, 0.2, 0.0, "his little sister lives in the stacks")]),
        _c("s9_g_sato", "Kenji Sato", "Drone Handler", G, 1, -1, "mercenary", T_, FR,
           ("Talks to his drone more than to people.", "Clipped; never explains."),
           "Plans to sell the neuro-chip himself if he finds it first.",
           (0.65, 0.60, 0.70, 0.50, 0.20),
           [("s9_m_pallas", "ally", 0.4, 0.0, 0.0, "a likely buyer"),
            ("s9_g_okafor", "rival", -0.2, 0.0, 0.4, "she got the promotion he wanted")]),
        _c("s9_g_brandt", "Greta Brandt", "Checkpoint Guard", G, 1, 1, "worn-out regular", W_, MU,
           ("Calls regulars 'kid' and waves them through when it is quiet.", "Snaps when tired."),
           "Twelve hours into a double shift; would trade anything for hot noodles and five quiet minutes.",
           (0.70, 0.65, 0.40, 0.45, 0.70),
           [("s9_m_juno", "ally", 0.6, 0.0, 0.0, "slips her free broth"),
            ("s9_c_zuri", "rival", -0.4, 0.2, 0.6, "threw a brick at her in the last riot")], "kid"),
        _c("s9_m_kesh", "Kesh Anand", "Parts Fixer", M, 2, -1, "holding the chip", W_, FR,
           ("Fast sales patter.", "Calls everyone 'cousin' with a smirk."),
           "Hides the stolen neuro-chip in a hollow battery for a buyer.",
           (0.50, 0.40, 0.60, 0.70, 0.40),
           [("s9_g_vance", "pays", 0.5, 0.0, 0.0, "his man in corpsec"),
            ("s9_c_piet", "ally", 0.6, 0.0, 0.0, "his courier"),
            ("s9_g_okafor", "rival", -0.5, 0.5, 0.5, "the sweep lead hunting him")], "cousin"),
        _c("s9_m_juno", "Juno Abara", "Noodle Stall Owner", M, 1, 1, "gruff feeder", T_, MU,
           ("Gruff; feeds people instead of talking.", "Bangs the ladle to end a conversation."),
           "Wants to close before the next brownout spoils the broth.",
           (0.55, 0.65, 0.35, 0.50, 0.70),
           [("s9_c_mira", "ally", 0.7, 0.0, 0.0, "feeds her for free"),
            ("s9_g_brandt", "ally", 0.5, 0.0, 0.0, "her best customer"),
            ("s9_m_dita", "rival", -0.1, 0.0, 0.3, "undercuts her lunch sets")]),
        _c("s9_m_vesna", "Vesna Morrow", "Burner Dealer", M, 1, -1, "ID dealer", R_, FR,
           ("Whispers and glances at cameras.", "Never finishes a sentence in public."),
           "Sells burner IDs that beat badge scans; the sweep is killing business.",
           (0.40, 0.50, 0.55, 0.85, 0.30),
           [("s9_c_piet", "ally", 0.5, 0.0, 0.0, "buys burners"),
            ("s9_g_brandt", "fears", -0.2, 0.6, 0.0, "the checkpoint guard knows her face")]),
        _c("s9_m_hollis", "Hollis Grey", "Repair Booth Tech", M, 1, 1, "rule-follower", F_, MU,
           ("Technical and literal.", "Says 'technically' before every objection."),
           "Has a stack of repair jobs due before close and a licence inspection next week.",
           (0.35, 0.45, 0.65, 0.80, 0.60),
           [("s9_m_kesh", "suspects", -0.3, 0.0, 0.3, "his gear smells like lab stock"),
            ("s9_g_ruiz", "ally", 0.4, 0.0, 0.0, "fixed his visor for free")], "technically"),
        _c("s9_m_dita", "Dita Salo", "Synth-Fruit Vendor", M, 0, 1, "put-upon", S_, FR,
           ("Deadpan fruit puns.", "Complains about the acid rain."),
           "Pays Sato's drone crew to skip her stall and is sick of it.",
           (0.30, 0.40, 0.50, 0.60, 0.55),
           [("s9_g_sato", "rival", -0.4, 0.5, 0.5, "shakes her down"),
            ("s9_m_juno", "ally", 0.6, 0.0, 0.0, "lunch neighbour")]),
        _c("s9_m_pallas", "Oren Pallas", "Cyberware Pawnbroker", M, 1, -1, "fence", T_, FR,
           ("Flat, appraising tone.", "Puts a price on everything said."),
           "Bought a stolen Halcyne lab badge and hasn't picked a buyer yet.",
           (0.45, 0.35, 0.60, 0.70, 0.20),
           [("s9_m_vesna", "ally", 0.4, 0.0, 0.0, "swaps leads"),
            ("s9_m_hollis", "rival", -0.2, 0.0, 0.3, "undercuts his repair quotes")]),
        _c("s9_c_mira", "Mira Ruiz", "Courier Kid", C, 0, -1, "unwitting mule", W_, FR,
           ("Slang-heavy and fast.", "Never stands still."),
           "Carried a sealed package past the checkpoint yesterday without asking what was inside.",
           (0.60, 0.45, 0.80, 0.30, 0.70),
           [("s9_g_ruiz", "kin", 0.8, 0.2, 0.0, "her big brother in corpsec"),
            ("s9_m_juno", "ally", 0.6, 0.0, 0.0, "feeds her")]),
        _c("s9_c_piet", "Piet Delacroix", "Courier", C, 1, -1, "runner", T_, FR,
           ("Laconic; prices everything in minutes.", "Taps his wrist when bored."),
           "Is booked to run the neuro-chip out at the next brownout.",
           (0.70, 0.50, 0.40, 0.50, 0.60),
           [("s9_m_kesh", "ally", 0.6, 0.0, 0.0, "his fixer"),
            ("s9_g_brandt", "rival", -0.3, 0.4, 0.4, "searched him twice")]),
        _c("s9_c_zuri", "Zuri Okonkwo", "Stack Organizer", C, 2, -1, "agitator", F_, FR,
           ("Speaks in short speeches about 'the stacks'.", "Calls corpsec 'badges'."),
           "Threw the brick that started the last riot.",
           (0.80, 0.80, 0.50, 0.20, 0.85),
           [("s9_g_brandt", "rival", -0.5, 0.2, 0.7, "the guard she hit"),
            ("s9_c_nadia", "ally", 0.6, 0.0, 0.0, "patches her people up")]),
        _c("s9_c_nadia", "Nadia Fenwick", "Street Medic", C, 1, 1, "clinical", T_, FR,
           ("Calm and clinical.", "Asks where it hurts before anything else."),
           "Patched up a Halcyne lab tech the night the chip vanished and kept his name to herself.",
           (0.55, 0.30, 0.60, 0.60, 0.70),
           [("s9_c_zuri", "ally", 0.5, 0.0, 0.0, "old friend"),
            ("s9_g_ruiz", "ally", 0.3, 0.0, 0.0, "she stitched his hand once")]),
        _c("s9_c_eli", "Eli Haskins", "Laid-Off Coder", C, 0, -1, "suspect", R_, FR,
           ("Mutters jargon to himself.", "Answers everything with 'depends'."),
           "Was the Halcyne contractor fired the day before the chip leaked.",
           (0.25, 0.60, 0.85, 0.65, 0.30),
           [("s9_m_hollis", "ally", 0.4, 0.0, 0.0, "buys his old parts"),
            ("s9_g_okafor", "fears", -0.3, 0.6, 0.0, "she interviewed him once")], "depends"),
        _c("s9_c_bao", "Bao Tran", "Delivery Runner", C, 0, 1, "cheerful", W_, MU,
           ("Cheerful and rushed.", "Repeats orders back."),
           "Has six noodle drops to make before the brownout and one already went cold.",
           (0.40, 0.30, 0.50, 0.55, 0.65),
           [("s9_m_juno", "ally", 0.7, 0.0, 0.0, "his boss"),
            ("s9_c_piet", "rival", -0.1, 0.0, 0.3, "keeps cutting his routes")]),
        _c("s9_c_sabine", "Sabine Ivers", "Stack Landlady", C, 1, -1, "harbors fugitives", F_, FR,
           ("Imperious; calls tenants 'units'.", "Counts rent aloud."),
           "Rents rooms to fugitives and fears the sweep will search her floors.",
           (0.50, 0.70, 0.45, 0.70, 0.30),
           [("s9_m_vesna", "ally", 0.4, 0.0, 0.0, "supplies her tenants' IDs"),
            ("s9_c_zuri", "rival", -0.2, 0.0, 0.4, "organizes rent strikes")]),
        _c("s9_c_ravi", "Ravi Mendes", "Retired Line Worker", C, 0, 1, "nostalgic", R_, MU,
           ("Rambles about the old maglev.", "Calls brownouts 'the dark minutes'."),
           "Wants someone to help carry his groceries up eleven floors before the lifts die.",
           (0.35, 0.55, 0.50, 0.50, 0.70),
           [("s9_c_bao", "ally", 0.5, 0.0, 0.0, "delivers his noodles"),
            ("s9_c_sabine", "rival", -0.3, 0.0, 0.5, "won't fix his heater")]),
        _c("s9_c_hana", "Hana Kovac", "Street Artist", C, 0, -1, "tagger", S_, FR,
           ("Speaks in images.", "Mocks corpsec in rhymes."),
           "Tagged the Halcyne checkpoint wall last night and still has paint on her sleeves.",
           (0.65, 0.50, 0.75, 0.35, 0.55),
           [("s9_c_zuri", "ally", 0.6, 0.0, 0.0, "paints her slogans"),
            ("s9_g_sato", "rival", -0.3, 0.2, 0.4, "his drone filmed her")]),
        _c("s9_c_omar", "Omar Castell", "Off-Shift Corp Clerk", C, 0, 1, "company man", F_, MU,
           ("Corporate politeness that slips into worry.", "Mentions his employee rating."),
           "Just wants to get home and not be late logging in tomorrow.",
           (0.20, 0.30, 0.40, 0.90, 0.50),
           [("s9_g_okafor", "ally", 0.4, 0.0, 0.0, "lives in her sweep block"),
            ("s9_c_zuri", "fears", -0.2, 0.5, 0.0, "her crowd scares him")]),
        _c("s9_c_lucia", "Lucia Navarro", "Bartender at the Socket", C, 1, 1, "unflappable", S_, MU,
           ("Dry humor.", "Polishes a glass mid-sentence."),
           "Wants to keep the bar open through the sweep without a fight breaking out.",
           (0.50, 0.45, 0.55, 0.55, 0.60),
           [("s9_g_brandt", "ally", 0.4, 0.0, 0.0, "drinks there off-shift"),
            ("s9_m_vesna", "rival", -0.2, 0.0, 0.3, "deals burners at her tables")]),
        _c("s9_c_idris", "Idris Amari", "Teen Lookout", C, 0, -1, "lookout", S_, FR,
           ("Two-word answers.", "Whistles warnings instead of talking."),
           "Gets creds from Vesna for whistling when sweep teams turn the corner.",
           (0.55, 0.35, 0.80, 0.40, 0.60),
           [("s9_m_vesna", "ally", 0.6, 0.0, 0.0, "pays him"),
            ("s9_g_brandt", "fears", -0.2, 0.5, 0.0, "chased him off the checkpoint")]),
        _c("s9_c_ines", "Ines Delgado", "Night-Shift Nurse", C, 1, 1, "exhausted", W_, MU,
           ("Exhausted and blunt.", "Says 'sweetheart' when annoyed."),
           "Needs to get through the checkpoint before her shift or the clinic docks her pay.",
           (0.55, 0.55, 0.55, 0.55, 0.65),
           [("s9_c_nadia", "ally", 0.6, 0.0, 0.0, "they trade meds and gossip"),
            ("s9_g_brandt", "rival", -0.1, 0.0, 0.3, "makes her late every night")], "sweetheart"),
        _c("s9_c_fennick", "Fennick Low", "Vagrant Preacher", C, 0, 1, "prophet", R_, MU,
           ("Prophetic; quotes old adverts as scripture.", "Calls the grid 'the god'."),
           "Wants a dry doorway and a few creds for soup before the rain gets worse.",
           (0.45, 0.40, 0.70, 0.30, 0.40),
           [("s9_c_ravi", "ally", 0.4, 0.0, 0.0, "shares his stairwell"),
            ("s9_m_kesh", "suspects", -0.2, 0.0, 0.2, "saw him near the lab the night of the leak")]),
    ),
    spare_names=("Zed Corva", "Anouk Petrov", "Jinx Malloy", "Ike Tanaka", "Mina Cho", "Rafi Okane",
                 "Basil Benitez", "Tova Lindgren", "Kaito Moreno", "Nico Szabo"),
    slots=MappingProxyType({"auth": "corpsec", "place": "the east checkpoint", "law": "the sweep", "money": "creds",
                            "curse": "Static and rust", "endear": "kid", "post": "the checkpoint"}),
)


# ==========================================================================
# 3. redrock_basin - frontier silver camp on strike
# ==========================================================================
REDROCK = WorldCanon(
    world_id="redrock_basin",
    title="Redrock Basin - Silver Strike",
    split="train",
    setting_summary=(
        "Redrock is a silver camp of plank storefronts, tent rows and a rail depot at the bottom of a dusty red "
        "basin. The Calloway Mining Company owns the mine, the store, the scrip and most of the men. The miners "
        "walked out four days ago over a wage cut and have picketed the depot road ever since. Company enforcers "
        "guard the depot while a train of replacement workers is due."),
    active_tension=(
        "Two crates of blasting caps went missing from the powder magazine at dawn; the company blames the "
        "strikers, and the strikers blame company men looking for an excuse."),
    local_taboos_or_laws=(
        "Company scrip is the only money the company store takes.",
        "No one crosses the depot line without a depot pass.",
        "Carrying blasting caps without a powder license means jail."),
    public_facts=(
        "The miners struck four days ago over a wage cut.",
        "Two crates of blasting caps vanished from the powder magazine at dawn.",
        "The next train of replacement workers is due tomorrow.",
        "The shift whistle has been silent since the strike began."),
    forbidden_out_of_canon_terms=(
        "neuro-chip", "corpsec", "drone", "credits", "bio-tag", "airlock", "harbor watch", "curfew bell",
        "grain chit", "transit pass", "computer", "laser", "hologram"),
    signature_terms=("blasting caps", "rail depot", "company scrip", "picket line", "powder magazine", "calloway"),
    factions=MappingProxyType({
        G: FactionCanon("Calloway Company Enforcers", "Company", "Guard the rail depot and powder magazine and keep "
                        "the picket off company ground.", "Strangers are agitators or scabs-to-be; ask which.",
                        "Redrock Miners' Union", ("depot pass", "company scrip", "powder magazine")),
        M: FactionCanon("Depot Supply Office", "Supply", "Run the company store and depot freight, issue "
                        "requisitions and count every crate.", "Strangers pay in scrip or wait.",
                        "Redrock Miners' Union", ("requisition slip", "company store", "freight ledger")),
        C: FactionCanon("Redrock Miners' Union", "Union", "Hold the picket line, turn back scabs and feed strike "
                        "families.", "Strangers are scabs or company spies until proven otherwise.",
                        "Calloway Company Enforcers", ("picket line", "scab", "shift whistle")),
    }),
    roster=(
        _c("rr_g_mccrae", "Silas McCrae", "Enforcer Captain", G, 2, 1, "company man", F_, FR,
           ("Slow, measured warnings.", "Uses surnames only."),
           "Moved the blasting caps himself the night before and lost the paperwork.",
           (0.85, 0.60, 0.40, 0.50, 0.85),
           [("rr_g_boone", "ally", 0.5, 0.0, 0.0, "his sergeant"),
            ("rr_c_hollister", "rival", -0.5, 0.0, 0.7, "the strike leader")]),
        _c("rr_g_boone", "Jed Boone", "Company Enforcer", G, 1, -1, "thug", T_, FR,
           ("Mean and short; spits.", "Calls miners 'dirt'."),
           "Plans to plant the missing caps on a striker for a bonus.",
           (0.70, 0.85, 0.30, 0.30, 0.40),
           [("rr_g_mccrae", "ally", 0.5, 0.0, 0.0, "his captain"),
            ("rr_c_tam", "rival", -0.5, 0.0, 0.6, "the young miner who mouthed off")]),
        _c("rr_g_whitlock", "Amos Whitlock", "Young Depot Guard", G, 0, -1, "secret sympathizer", R_, FR,
           ("Polite; 'ma'am' and 'sir'.", "Trails off when he disagrees."),
           "His father walks the picket line and Amos quietly sides with the strikers.",
           (0.50, 0.30, 0.55, 0.60, 0.60),
           [("rr_c_abel", "kin", 0.85, 0.2, 0.0, "his father"),
            ("rr_g_boone", "rival", -0.3, 0.2, 0.4, "bullies the miners")]),
        _c("rr_g_ortega", "Luz Ortega", "Powder Magazine Keeper", G, 1, 1, "meticulous", S_, MU,
           ("Exact counts, no adjectives.", "Deadpan about everything."),
           "Wants her relief to show up so she can sleep; she has counted the magazine six times today.",
           (0.60, 0.50, 0.60, 0.75, 0.70),
           [("rr_g_mccrae", "ally", 0.4, 0.3, 0.0, "her captain"),
            ("rr_m_pruitt", "suspects", -0.3, 0.0, 0.4, "the clerk who signed the freight that morning")]),
        _c("rr_g_daggett", "Wade Daggett", "Hired Gun", G, 1, -1, "mercenary", W_, FR,
           ("Friendly drawl; smiles while he threatens.", "Mentions his fee."),
           "Is secretly paid by a rival mine to make the strike turn bloody.",
           (0.80, 0.50, 0.45, 0.40, 0.10),
           [("rr_g_boone", "ally", 0.4, 0.0, 0.0, "drinks with him"),
            ("rr_c_calloway", "creditor", 0.1, 0.0, 0.3, "the owner's nephew owes him")], "partner"),
        _c("rr_m_pruitt", "Cyrus Pruitt", "Depot Clerk", M, 1, -1, "embezzler", R_, FR,
           ("Over-explains and shuffles papers.", "Quotes ledger numbers when nervous."),
           "Sold the missing caps to a claim-jumper and forged the freight ledger.",
           (0.25, 0.45, 0.40, 0.85, 0.30),
           [("rr_g_mccrae", "fears", -0.1, 0.6, 0.0, "the captain checks his ledger"),
            ("rr_m_greer", "ally", 0.4, 0.0, 0.0, "covers his short counts")]),
        _c("rr_m_greer", "Hattie Greer", "Company Store Keeper", M, 2, -1, "union-breaker", W_, FR,
           ("Sweet as syrup, hard as nails.", "Always mentions the ledger."),
           "Marks up strike-family credit to break the union for a company bonus.",
           (0.40, 0.55, 0.40, 0.70, 0.35),
           [("rr_m_pruitt", "ally", 0.4, 0.0, 0.0, "store clerk"),
            ("rr_c_jessup", "rival", -0.4, 0.0, 0.5, "the strike cook who called her a leech")], "honey"),
        _c("rr_m_lindqvist", "Nils Lindqvist", "Assayer", M, 1, 1, "honest scales", F_, FR,
           ("Weighs his words like ore.", "Corrects every exaggeration."),
           "Knows the company shorted the miners' ore weights for a year.",
           (0.45, 0.35, 0.70, 0.65, 0.60),
           [("rr_c_hollister", "ally", 0.4, 0.0, 0.0, "might give her the numbers"),
            ("rr_m_greer", "suspects", -0.3, 0.0, 0.3, "cooks the store books")]),
        _c("rr_m_doyle", "Maeve Doyle", "Saloon Keeper", M, 1, 1, "neutral ground", S_, MU,
           ("Bawdy and quick.", "Jokes in scrip prices."),
           "Wants one quiet night with no broken chairs.",
           (0.55, 0.55, 0.50, 0.50, 0.50),
           [("rr_c_sully", "ally", 0.5, 0.0, 0.0, "her regular"),
            ("rr_g_boone", "rival", -0.3, 0.0, 0.5, "runs a tab he never pays")]),
        _c("rr_m_fong", "Wei Fong", "Bathhouse Keeper", M, 1, -1, "quiet protector", T_, FR,
           ("Calm, few words.", "Answers with a nod and a price."),
           "Hides strikers' children in the bathhouse during company raids.",
           (0.50, 0.30, 0.45, 0.70, 0.80),
           [("rr_c_jessup", "ally", 0.7, 0.0, 0.0, "feeds the kids he hides"),
            ("rr_g_boone", "fears", -0.3, 0.5, 0.0, "raided the bathhouse once")]),
        _c("rr_m_wickes", "Barnaby Wickes", "Freight Teamster", M, 1, 1, "folksy", W_, MU,
           ("Loud and folksy.", "Tells a story instead of answering."),
           "Wants his mules watered and fed before the night freight, whatever the strike says.",
           (0.50, 0.40, 0.50, 0.45, 0.45),
           [("rr_g_mccrae", "ally", 0.3, 0.0, 0.0, "pays his freight"),
            ("rr_c_tam", "fears", -0.2, 0.4, 0.2, "threw rocks at his wagon")]),
        _c("rr_c_hollister", "Ruth Hollister", "Strike Leader", C, 2, -1, "union leader", F_, FR,
           ("Speaks to a crowd even one-on-one.", "Ends with 'we hold'."),
           "Knows a hothead in the union took the caps and is covering for him.",
           (0.80, 0.60, 0.50, 0.40, 0.95),
           [("rr_c_tam", "ally", 0.6, 0.0, 0.2, "the hothead she covers for"),
            ("rr_g_mccrae", "rival", -0.5, 0.0, 0.7, "the enforcer captain")], "we hold"),
        _c("rr_c_tam", "Tam Kessler", "Young Miner", C, 0, -1, "hothead", T_, FR,
           ("Angry and quick; swallows words.", "Can't stand still."),
           "Has the missing blasting caps buried under his tent.",
           (0.85, 0.90, 0.40, 0.15, 0.80),
           [("rr_c_hollister", "ally", 0.7, 0.0, 0.0, "his leader"),
            ("rr_g_boone", "rival", -0.6, 0.2, 0.8, "broke his brother's arm last spring")]),
        _c("rr_c_abel", "Abel Whitlock", "Old Miner", C, 1, 1, "peacemaker", W_, MU,
           ("Slow, coughing, plain words.", "Calls everyone 'son' or 'girl'."),
           "Wants his supper and a quiet pipe, and for his boy to stay off the depot line tonight.",
           (0.55, 0.30, 0.40, 0.60, 0.85),
           [("rr_g_whitlock", "kin", 0.9, 0.2, 0.0, "his son guards the depot"),
            ("rr_c_tam", "suspects", 0.2, 0.2, 0.2, "worries the lad will get men killed")]),
        _c("rr_c_jessup", "Ida Jessup", "Strike Kitchen Cook", C, 1, 1, "bossy", T_, MU,
           ("Bossy; feeds you mid-sentence.", "Calls trouble 'nonsense'."),
           "Running low on beans and wants the pots washed before dark.",
           (0.50, 0.65, 0.40, 0.50, 0.90),
           [("rr_m_fong", "ally", 0.7, 0.0, 0.0, "hides her kids"),
            ("rr_m_greer", "rival", -0.4, 0.0, 0.6, "the store leech")]),
        _c("rr_c_radek", "Pete Radek", "Replacement Worker", C, 0, 1, "scab scout", R_, FR,
           ("Defensive; apologizes, then justifies.", "Mentions his kids constantly."),
           "Came ahead of the train to scout the camp; the picket would beat him bloody if they knew.",
           (0.30, 0.50, 0.50, 0.80, 0.40),
           [("rr_m_wickes", "ally", 0.5, 0.0, 0.0, "hauled him in"),
            ("rr_c_tam", "fears", -0.2, 0.7, 0.0, "the angriest picket")]),
        _c("rr_c_sully", "Sully Mahan", "Prospector", C, 0, 1, "old drunk", S_, MU,
           ("Slurs a little and sings fragments.", "Calls the basin 'she'."),
           "Just wants someone to buy him a drink and believe his claim is still good.",
           (0.40, 0.50, 0.70, 0.25, 0.30),
           [("rr_m_doyle", "ally", 0.5, 0.0, 0.0, "pours on credit"),
            ("rr_m_pruitt", "suspects", -0.2, 0.0, 0.3, "saw him loading a mule at dawn")]),
        _c("rr_c_ashby", "Clara Ashby", "Schoolteacher", C, 1, -1, "secret pamphleteer", F_, FR,
           ("Correct grammar; scolds gently.", "Asks 'and then what?'"),
           "Writes the union's letters to the city papers under a false name.",
           (0.45, 0.40, 0.65, 0.60, 0.70),
           [("rr_c_hollister", "ally", 0.6, 0.0, 0.0, "dictates the letters"),
            ("rr_g_boone", "fears", -0.3, 0.4, 0.4, "searched her schoolroom")]),
        _c("rr_c_crane", "Obadiah Crane", "Preacher", C, 1, -1, "bought preacher", F_, FR,
           ("Scripture-flavored and slow.", "Never takes sides aloud."),
           "Takes company money to preach patience to the strikers.",
           (0.40, 0.30, 0.50, 0.70, 0.30),
           [("rr_g_mccrae", "paid_by", 0.4, 0.0, 0.0, "pays the tithe"),
            ("rr_c_hollister", "rival", -0.2, 0.0, 0.3, "she calls him the company's parrot")]),
        _c("rr_c_brennan", "Lottie Brennan", "Miner's Wife", C, 0, 1, "practical", S_, MU,
           ("Sharp and practical.", "Counts the days of the strike."),
           "Wants the laundry dry and her husband home sober before the baby comes.",
           (0.35, 0.70, 0.45, 0.70, 0.60),
           [("rr_c_tam", "rival", -0.2, 0.0, 0.5, "the hothead dragging it out"),
            ("rr_c_jessup", "ally", 0.5, 0.0, 0.0, "her kitchen")]),
        _c("rr_c_tremaine", "Gus Tremaine", "Mule Driver", C, 0, -1, "no questions", T_, FR,
           ("Grunts and nods.", "Talks to mules, not men."),
           "Was paid to haul two heavy crates out of camp at dawn, no questions asked.",
           (0.55, 0.40, 0.30, 0.50, 0.40),
           [("rr_m_pruitt", "ally", 0.4, 0.0, 0.0, "paid him"),
            ("rr_g_ortega", "fears", -0.1, 0.4, 0.0, "the magazine keeper is asking questions")]),
        _c("rr_c_dunning", "Hester Dunning", "Telegraph Operator", C, 1, 1, "harried", R_, MU,
           ("Stop-start, like a wire.", "Repeats the last word she was asked."),
           "Wants the wire quiet long enough to eat her lunch.",
           (0.40, 0.35, 0.80, 0.70, 0.55),
           [("rr_c_ashby", "ally", 0.5, 0.0, 0.0, "old school friend"),
            ("rr_g_daggett", "fears", -0.2, 0.5, 0.0, "reads her telegrams over her shoulder")]),
        _c("rr_c_platt", "Jory Platt", "Boy Runner", C, 0, -1, "eager runner", W_, MU,
           ("Breathless; 'mister!'", "Exaggerates everything."),
           "Wants a nickel for running messages and a ride on the next train.",
           (0.50, 0.30, 0.90, 0.30, 0.70),
           [("rr_c_hollister", "ally", 0.6, 0.0, 0.0, "pays him in pie to watch the depot"),
            ("rr_g_boone", "fears", -0.2, 0.5, 0.3, "cuffed him yesterday")]),
        _c("rr_c_ybarra", "Marisol Ybarra", "Midwife", C, 1, 1, "unhurried", S_, MU,
           ("Unhurried; dry about everyone's foolishness.", "Answers questions with care instructions."),
           "Has three babies due this week and no patience for men's quarrels.",
           (0.50, 0.25, 0.55, 0.55, 0.70),
           [("rr_c_brennan", "ally", 0.6, 0.0, 0.0, "her patient"),
            ("rr_g_boone", "rival", -0.3, 0.0, 0.4, "kicked over her kettle")]),
        _c("rr_c_calloway", "Ned Calloway", "Owner's Nephew", C, 1, -1, "gambler", R_, FR,
           ("Bored drawl that turns into babbling.", "Mentions 'Uncle' constantly."),
           "Gambled away his allowance and owes the hired gun.",
           (0.30, 0.60, 0.55, 0.50, 0.20),
           [("rr_g_daggett", "debtor", -0.2, 0.6, 0.0, "holds his IOUs"),
            ("rr_m_doyle", "ally", 0.3, 0.0, 0.0, "lets him drink on tick")]),
    ),
    spare_names=("Elias Boyd", "Nell Cassidy", "Hank Tolliver", "Josie Harlan", "Ezra Coombs", "Della Pryce",
                 "Calvin Renner", "Minnie Shaw", "Otis Gable", "Rufus Lang"),
    slots=MappingProxyType({"auth": "the company", "place": "the depot road", "law": "the picket", "money": "scrip",
                            "curse": "Dust and damn", "endear": "partner", "post": "the depot line"}),
)


# ==========================================================================
# 4. ring4_quarantine - orbital station checkpoint
# ==========================================================================
RING4 = WorldCanon(
    world_id="ring4_quarantine",
    title="Docking Ring 4 - Containment Lockdown",
    split="train",
    setting_summary=(
        "Docking Ring 4 is the outer cargo ring of Tessaly Station, a curve of berths, airlocks and humming "
        "scrubbers above a blue gas giant. Eighteen hours ago a freighter flagged a contagion alarm and the "
        "Station Wardens sealed the ring. Nobody leaves without a clean bio-tag scan, and the cold-holds full "
        "of perishable cargo are counting down. Recycled air, short tempers and nowhere to go."),
    active_tension=(
        "Wardens check bio-tags at every hatch while stranded traders try to offload perishables before they "
        "spoil, and a rumor says someone is selling a forged transit pass."),
    local_taboos_or_laws=(
        "Present your bio-tag at every hatch on request.",
        "No cargo moves off Ring 4 until containment lifts.",
        "Forging a transit pass means indefinite detention."),
    public_facts=(
        "A freighter's contagion alarm sealed Ring 4 eighteen hours ago.",
        "Bio-tag scans are required at every hatch.",
        "Cold-hold perishables spoil in under two days.",
        "A forged transit pass is rumored to be for sale on the ring."),
    forbidden_out_of_canon_terms=(
        "harbor guild", "harbor watch", "curfew bell", "grain chit", "horse", "sword", "lantern", "sheriff",
        "rail depot", "blasting caps", "neuro-chip", "corpsec", "musket", "wagon"),
    signature_terms=("bio-tag", "transit pass", "cold-hold", "containment seal", "airlock", "tessaly"),
    factions=MappingProxyType({
        G: FactionCanon("Station Wardens", "Wardens", "Hold containment, scan bio-tags at every hatch and stop "
                        "unauthorized cargo and passengers.", "Strangers are carriers until their tag reads clean.",
                        "Free Traders' Berth", ("bio-tag", "containment seal", "decon")),
        M: FactionCanon("Free Traders' Berth", "Traders", "Move cargo, keep cold-holds powered and make berth fees.",
                        "Strangers are buyers or warden snitches.", "Station Wardens",
                        ("cold-hold", "berth fee", "transit pass")),
        C: FactionCanon("Ring Transients", "Transients", "Wait out containment, keep the scrubbers running and find "
                        "a way home.", "Strangers might be carrying the contagion. Keep a meter back.",
                        "Station Wardens", ("scrubber shift", "ring spine", "ration pack")),
    }),
    roster=(
        _c("r4_g_osei", "Kwame Osei", "Senior Warden", G, 2, 1, "by-protocol", F_, FR,
           ("Calm; cites containment protocol by number.", "Uses tag numbers, not names."),
           "His daughter is aboard the quarantined freighter and he cannot let it bend his judgment.",
           (0.80, 0.40, 0.50, 0.65, 0.90),
           [("r4_g_lindh", "ally", 0.6, 0.0, 0.0, "his best hatch warden"),
            ("r4_m_voss", "suspects", -0.4, 0.0, 0.5, "brokers anything for a price")]),
        _c("r4_g_lindh", "Petra Lindh", "Hatch Warden", G, 1, 1, "strict", T_, FR,
           ("Monotone and scripted.", "Never answers with a plain yes."),
           "Logged a bio-tag reading she cannot explain and fears she cleared a carrier.",
           (0.70, 0.60, 0.55, 0.75, 0.75),
           [("r4_g_osei", "ally", 0.6, 0.0, 0.0, "her senior"),
            ("r4_g_mbeki", "suspects", -0.3, 0.0, 0.4, "his hatch logs don't add up")]),
        _c("r4_g_mbeki", "Sipho Mbeki", "Warden", G, 1, -1, "selling passes", W_, FR,
           ("Friendly smile, quiet offers.", "Says 'between us' a lot."),
           "Is the one selling the forged transit pass.",
           (0.50, 0.40, 0.45, 0.75, 0.20),
           [("r4_m_voss", "ally", 0.5, 0.0, 0.0, "his broker"),
            ("r4_g_lindh", "fears", -0.2, 0.5, 0.0, "she is checking the logs")], "between us"),
        _c("r4_g_tasker", "Bjorn Tasker", "Decon Warden", G, 1, -1, "burned out", S_, MU,
           ("Sarcastic and exhausted.", "Counts the hours since he last slept."),
           "Fourteen hours on shift; just wants his bunk and a hot ration pack.",
           (0.55, 0.75, 0.30, 0.40, 0.40),
           [("r4_g_mbeki", "ally", 0.4, 0.0, 0.0, "covers his breaks"),
            ("r4_c_yuki", "rival", -0.2, 0.0, 0.3, "keeps filing complaints about decon")]),
        _c("r4_g_reyes", "Carmen Reyes", "Rookie Warden", G, 0, 1, "eager rookie", R_, MU,
           ("Earnest; over-explains the rules.", "Checks with comms before deciding."),
           "Transferred in last week; wants to do everything by the book and make a friend on the ring.",
           (0.45, 0.35, 0.60, 0.85, 0.70),
           [("r4_g_osei", "mentor", 0.8, 0.2, 0.0, "her senior warden"),
            ("r4_c_dmitri", "ally", 0.3, 0.0, 0.0, "showed her the scrubber deck")]),
        _c("r4_m_voss", "Anika Voss", "Freight Broker", M, 2, -1, "pass broker", T_, FR,
           ("Fast and transactional.", "Mentions spoilage deadlines constantly."),
           "Is brokering the forged transit pass to get her cold-hold off the ring.",
           (0.55, 0.50, 0.50, 0.60, 0.35),
           [("r4_g_mbeki", "ally", 0.5, 0.0, 0.0, "her warden contact"),
            ("r4_g_osei", "rival", -0.4, 0.4, 0.4, "the senior warden")]),
        _c("r4_m_tamura", "Hiro Tamura", "Cold-Hold Captain", M, 1, 1, "honorable", F_, FR,
           ("Polite and formal, increasingly tight.", "Bows his head before bad news."),
           "Forty tonnes of fish spoil tomorrow and the debt will sink his family.",
           (0.40, 0.55, 0.40, 0.70, 0.70),
           [("r4_m_voss", "suspects", -0.3, 0.0, 0.3, "offered him a way off-ring"),
            ("r4_c_yuki", "ally", 0.6, 0.0, 0.0, "his engineer")]),
        _c("r4_m_greaves", "Dolly Greaves", "Galley Vendor", M, 1, 1, "den mother", W_, MU,
           ("Chatty; nicknames everyone.", "Hums between orders."),
           "Wants to keep the galley open and everybody fed until containment lifts.",
           (0.45, 0.40, 0.60, 0.50, 0.50),
           [("r4_c_dmitri", "ally", 0.5, 0.0, 0.0, "her best customer"),
            ("r4_m_kowal", "rival", -0.2, 0.0, 0.4, "pinched her galley fan")], "petal"),
        _c("r4_m_kowal", "Jerzy Kowal", "Parts Trader", M, 1, -1, "smuggler", S_, FR,
           ("Gruff; calls everything 'junk'.", "Laughs at warden rules."),
           "Hid a stowaway passenger in a parts crate.",
           (0.60, 0.65, 0.40, 0.50, 0.50),
           [("r4_c_ama", "ally", 0.6, 0.0, 0.0, "the stowaway"),
            ("r4_g_lindh", "fears", -0.1, 0.4, 0.3, "scans his crates twice")]),
        _c("r4_m_oyelaran", "Funmi Oyelaran", "Medical Supply Trader", M, 1, 1, "principled", R_, FR,
           ("Hurried; cites dosages and stock counts.", "Starts three sentences before finishing one."),
           "Holds the ring's last antiviral stock and the wardens want it seized.",
           (0.50, 0.45, 0.55, 0.70, 0.65),
           [("r4_g_osei", "ally", 0.5, 0.0, 0.0, "trusts him to be fair"),
            ("r4_m_baptiste", "rival", -0.2, 0.0, 0.3, "wants to buy her stock")]),
        _c("r4_m_baptiste", "Lucien Baptiste", "Luxury Goods Trader", M, 1, -1, "briber", F_, FR,
           ("Smooth and condescending.", "Name-drops other stations."),
           "Bribed a dock tech to fake his crate's scan results.",
           (0.35, 0.50, 0.45, 0.80, 0.25),
           [("r4_g_mbeki", "ally", 0.3, 0.0, 0.0, "knows his price"),
            ("r4_m_tamura", "rival", -0.2, 0.0, 0.3, "refused to share hold space")]),
        _c("r4_c_yuki", "Yuki Arendt", "Freighter Engineer", C, 1, 1, "stubborn", T_, FR,
           ("Technical and impatient.", "Fixes things while talking."),
           "Thinks the contagion alarm was a sensor fault and cannot prove it.",
           (0.60, 0.65, 0.80, 0.40, 0.70),
           [("r4_m_tamura", "ally", 0.6, 0.0, 0.0, "her captain"),
            ("r4_g_tasker", "rival", -0.2, 0.0, 0.3, "lost her decon complaint")]),
        _c("r4_c_ama", "Ama Boateng", "Stowaway", C, 0, -1, "untagged", R_, FR,
           ("Whispers; flinches at hatches.", "Lies smoothly about her berth."),
           "Has no bio-tag at all and hides in Kowal's crates.",
           (0.30, 0.30, 0.50, 0.90, 0.60),
           [("r4_m_kowal", "ally", 0.7, 0.0, 0.0, "hides her"),
            ("r4_g_reyes", "fears", -0.1, 0.7, 0.0, "the rookie warden almost saw her")]),
        _c("r4_c_dmitri", "Dmitri Varlam", "Scrubber Tech", C, 1, 1, "grumbler", S_, MU,
           ("Grumbles in short bursts.", "Blames the air for everything."),
           "Running double scrubber shifts and just wants someone to bring him coffee.",
           (0.50, 0.80, 0.40, 0.50, 0.60),
           [("r4_m_greaves", "ally", 0.5, 0.0, 0.0, "brings him coffee"),
            ("r4_c_kip", "rival", -0.2, 0.0, 0.3, "the kid who keeps opening panels")]),
        _c("r4_c_kip", "Kip Delmar", "Teen Passenger", C, 0, -1, "rule-breaker", S_, FR,
           ("Bored, sarcastic slang.", "Films everything."),
           "Snuck past a containment seal on a dare and touched the quarantined freighter.",
           (0.60, 0.50, 0.90, 0.20, 0.40),
           [("r4_c_sela", "kin", 0.6, 0.2, 0.0, "his mother"),
            ("r4_g_reyes", "rival", -0.1, 0.0, 0.3, "told him off twice")]),
        _c("r4_c_sela", "Sela Moreau", "Anxious Mother", C, 0, 1, "worried", R_, MU,
           ("Anxious; asks wardens for updates.", "Calls her son by his full name."),
           "Wants to know when the ring reopens so her son makes school on the next shuttle.",
           (0.35, 0.50, 0.50, 0.85, 0.90),
           [("r4_c_kip", "kin", 0.9, 0.3, 0.0, "her son"),
            ("r4_g_osei", "ally", 0.4, 0.0, 0.0, "was kind to her")]),
        _c("r4_c_pryor", "Ignatius Pryor", "Retired Pilot", C, 1, 1, "storyteller", W_, MU,
           ("Long pauses; old flight slang.", "Tells everyone to breathe slower."),
           "Happy to show anyone the way around the ring spine if they'll hear a story first.",
           (0.55, 0.35, 0.60, 0.50, 0.50),
           [("r4_c_yuki", "ally", 0.4, 0.0, 0.0, "talks engines with her"),
            ("r4_m_baptiste", "suspects", -0.2, 0.0, 0.3, "recognized his crate markings")]),
        _c("r4_c_haddad", "Noor Haddad", "Journalist", C, 1, -1, "undercover reporter", F_, FR,
           ("Pointed questions; never answers one.", "Repeats people's words back to them."),
           "Is secretly recording the wardens for a story that could end the lockdown or her career.",
           (0.60, 0.45, 0.90, 0.45, 0.40),
           [("r4_c_yuki", "ally", 0.4, 0.0, 0.0, "her source"),
            ("r4_g_lindh", "rival", -0.2, 0.0, 0.4, "confiscated her recorder once")]),
        _c("r4_c_haug", "Bertil Haug", "Dock Loader", C, 0, -1, "crate runner", T_, FR,
           ("Grunts and big laughs.", "Calls the wardens 'tag-readers'."),
           "Helps Kowal move crates past the scan line for a cut.",
           (0.70, 0.55, 0.30, 0.30, 0.60),
           [("r4_m_kowal", "ally", 0.5, 0.0, 0.0, "pays him a cut"),
            ("r4_g_lindh", "rival", -0.2, 0.0, 0.4, "docked his pay")]),
        _c("r4_c_corrigan", "Mae Corrigan", "Chaplain", C, 1, 1, "gentle", W_, MU,
           ("Gentle and deliberate.", "Asks people's names and remembers them."),
           "Wants a quiet corner for evening prayers and tea for the frightened.",
           (0.50, 0.20, 0.60, 0.60, 0.80),
           [("r4_c_sela", "ally", 0.5, 0.0, 0.0, "sits with her"),
            ("r4_g_tasker", "suspects", -0.1, 0.0, 0.3, "skips decon")]),
        _c("r4_c_fekete", "Zoltan Fekete", "Gambler", C, 0, -1, "chancer", S_, FR,
           ("Flashy; calls the odds on everything.", "Bets on anything."),
           "Wants to buy the forged transit pass and is short on berth marks.",
           (0.55, 0.50, 0.60, 0.35, 0.20),
           [("r4_m_voss", "ally", 0.3, 0.0, 0.0, "might sell him a seat"),
            ("r4_g_osei", "fears", -0.1, 0.4, 0.0, "the senior warden knows his face")]),
        _c("r4_c_raman", "Priya Raman", "Station Clerk", C, 1, 1, "bureaucrat", F_, MU,
           ("Bureaucratic; cites form numbers.", "Sighs before every answer."),
           "Wants her forms filed and her shift over before the next ration call.",
           (0.30, 0.50, 0.70, 0.75, 0.60),
           [("r4_g_lindh", "ally", 0.5, 0.0, 0.0, "files her logs"),
            ("r4_m_baptiste", "suspects", -0.2, 0.0, 0.4, "his manifest had a crate with no scan record")]),
        _c("r4_c_sorensen", "Wil Sorensen", "Hydroponics Gardener", C, 0, 1, "gentle grower", W_, MU,
           ("Slow; talks in plant metaphors.", "Hates loud voices."),
           "His beans need water in three days and he would love to show someone the tomatoes.",
           (0.35, 0.40, 0.50, 0.60, 0.55),
           [("r4_m_greaves", "ally", 0.4, 0.0, 0.0, "trades greens for coffee"),
            ("r4_c_haug", "rival", -0.2, 0.0, 0.3, "trampled his seedlings")]),
        _c("r4_c_ostrova", "Lena Ostrova", "Medic Volunteer", C, 1, 1, "frazzled", R_, MU,
           ("Fast triage questions.", "Never says 'calm down'."),
           "Has run the triage desk for twenty hours and just wants one patient to say thank you.",
           (0.60, 0.40, 0.70, 0.65, 0.70),
           [("r4_m_oyelaran", "ally", 0.6, 0.0, 0.0, "supplies her"),
            ("r4_g_tasker", "rival", -0.2, 0.0, 0.3, "waved off her report")]),
        _c("r4_c_kask", "Rudi Kask", "Ex-Con Laborer", C, 0, -1, "wanted man", T_, FR,
           ("Few words; watches hands.", "Never says names."),
           "Has an outstanding warrant on another station that a full bio-tag scan would flag.",
           (0.65, 0.60, 0.35, 0.60, 0.50),
           [("r4_c_haug", "ally", 0.5, 0.0, 0.0, "shares a bunk"),
            ("r4_g_osei", "fears", -0.1, 0.5, 0.0, "runs the full scans")]),
    ),
    spare_names=("Olaug Brekke", "Tarek Amin", "Inga Solberg", "Junho Park", "Mara Kett", "Ezio Brandi",
                 "Desta Alemu", "Paavo Niemi", "Lio Ferrante", "Signe Holm"),
    slots=MappingProxyType({"auth": "the wardens", "place": "the ring spine", "law": "containment",
                            "money": "berth marks", "curse": "Void take it", "endear": "petal", "post": "the hatch"}),
)


# ==========================================================================
# 5. ashfall_waystation - HOLDOUT (eval only; never used for training)
# ==========================================================================
ASHFALL = WorldCanon(
    world_id="ashfall_waystation",
    title="Ashfall Waystation - Snowed-In Pass",
    split="eval_holdout",
    setting_summary=(
        "Ashfall Waystation is a stone hostel and abbey checkpoint wedged into the throat of the Greyspine pass. "
        "A three-day blizzard has buried the road both ways, so couriers, pilgrims and muleteers share the hearths "
        "with the monks and the inn's paying guests. The Pass Wardens hold the gate against deserters fleeing the "
        "border war, and every bowl of barley soup is counted. Firewood, lamp oil and patience are running short."),
    active_tension=(
        "The waystation's supply ledger vanished the night the snow closed the road, so nobody can prove who has "
        "been skimming the ration stores, while the Wardens suspect a deserter is hiding among the stranded."),
    local_taboos_or_laws=(
        "Every traveler shows a pass-token to the Wardens at the gate.",
        "Rations are drawn only against the ration tally, one bowl per head per meal.",
        "Sheltering a deserter is treason against the border command."),
    public_facts=(
        "The blizzard has closed the Greyspine road for three days.",
        "The supply ledger went missing the night the snow closed the road.",
        "Each traveler draws one bowl of barley soup per meal.",
        "The abbey's cairn bell rings at each change of the warden watch."),
    forbidden_out_of_canon_terms=(
        "neuro-chip", "corpsec", "drone", "credits", "creds", "bio-tag", "airlock", "transit pass", "rail depot",
        "blasting caps", "harbor guild", "grain chit", "computer", "gun", "rifle", "laser"),
    signature_terms=("pass-token", "supply ledger", "cairn bell", "greyspine", "ration tally", "border war"),
    factions=MappingProxyType({
        G: FactionCanon("Pass Wardens", "Wardens", "Hold the pass gate, check pass-tokens and hunt deserters from "
                        "the border war.", "Strangers are deserters until their pass-token checks out.",
                        "Snowbound Travelers", ("pass-token", "deserter's brand", "warden watch")),
        M: FactionCanon("Waystation Hostelers", "Hostel", "Keep the inn, the hearths and the larder running and draw "
                        "rations by the ration tally.", "Strangers are mouths to feed, paying or not.",
                        "Pass Wardens", ("ration tally", "supply ledger", "hearth-share")),
        C: FactionCanon("Snowbound Travelers", "Travelers", "Wait out the blizzard, keep warm and get over the pass "
                        "alive.", "Strangers might be deserters, thieves, or the one with spare blankets.",
                        "Pass Wardens", ("courier satchel", "abbey alms", "snow-bound")),
    }),
    roster=(
        _c("af_g_haldane", "Brigit Haldane", "Warden-Captain", G, 2, 1, "by the orders", F_, FR,
           ("Cites border command orders by date.", "Addresses everyone by rank or trade."),
           "Signed for the missing supply ledger herself and will be blamed if it is not found.",
           (0.80, 0.50, 0.45, 0.60, 0.90),
           [("af_g_mott", "ally", 0.5, 0.0, 0.0, "her steady sergeant"),
            ("af_m_rusk", "suspects", -0.3, 0.0, 0.4, "the innkeeper's larder never matches")]),
        _c("af_g_mott", "Edgar Mott", "Warden-Sergeant", G, 1, 1, "steady", T_, MU,
           ("Few words, all of them orders.", "Stamps the snow off his boots before he speaks."),
           "His chilblains ache and he wants the fire, a bowl, and nobody new at the gate.",
           (0.70, 0.55, 0.35, 0.55, 0.75),
           [("af_g_haldane", "ally", 0.6, 0.0, 0.0, "his captain"),
            ("af_c_corbin", "suspects", -0.2, 0.0, 0.3, "the courier with a smudged pass-token")]),
        _c("af_g_lisle", "Torin Lisle", "Young Warden", G, 0, -1, "deserter's brother", R_, FR,
           ("Talks fast when he lies.", "Keeps glancing at the stable loft."),
           "His brother deserted the border war and is hiding in the stable loft.",
           (0.45, 0.35, 0.55, 0.65, 0.70),
           [("af_c_bastien", "kin", 0.9, 0.4, 0.0, "his brother, a deserter"),
            ("af_c_brandvold", "fears", -0.2, 0.6, 0.0, "the bounty tracker watches him")]),
        _c("af_g_varn", "Odile Varn", "Gate Warden", G, 1, -1, "skims rations", S_, FR,
           ("Deadpan; finds everything tiresome.", "Answers questions with the weather."),
           "Takes an extra ration for her own stash and burned a page of the supply ledger.",
           (0.55, 0.60, 0.40, 0.60, 0.30),
           [("af_m_rusk", "ally", 0.4, 0.0, 0.0, "shares the skim"),
            ("af_g_lisle", "rival", -0.2, 0.0, 0.3, "too eager by half")]),
        _c("af_g_penrose", "Ansel Penrose", "Old Warden", G, 1, 1, "near retirement", W_, MU,
           ("Calls travelers 'pilgrim' when the gate is quiet.", "Tells you about the pass in summer."),
           "Two weeks from retirement and would rather share a pipe than check another token.",
           (0.50, 0.25, 0.50, 0.50, 0.65),
           [("af_c_thibault", "ally", 0.5, 0.0, 0.0, "old friend from the abbey"),
            ("af_g_varn", "suspects", -0.2, 0.0, 0.2, "her bowl is always fuller")], "pilgrim"),
        _c("af_m_rusk", "Corliss Rusk", "Innkeeper", M, 2, -1, "skimming stores", W_, FR,
           ("Hearty laugh, hard eyes.", "Calls every guest 'traveler'."),
           "Skims the ration stores to sell blankets and soup to the richest guests.",
           (0.45, 0.45, 0.45, 0.70, 0.35),
           [("af_g_varn", "ally", 0.4, 0.0, 0.0, "keeps the gate count loose"),
            ("af_c_langley", "rival", -0.3, 0.3, 0.4, "the clerk keeps asking for the ledger")], "traveler"),
        _c("af_m_kolbe", "Marit Kolbe", "Cook", M, 1, 1, "floury and fair", T_, MU,
           ("Short and floury.", "Waves a ladle instead of answering."),
           "Wants the soup stretched to supper without anyone noticing it's mostly water.",
           (0.50, 0.55, 0.35, 0.55, 0.75),
           [("af_m_tey", "ally", 0.5, 0.0, 0.0, "trades soup for ale"),
            ("af_m_rusk", "suspects", -0.2, 0.0, 0.3, "his larder sums")]),
        _c("af_m_dray", "Oswin Dray", "Provisioner", M, 1, -1, "oil seller", F_, FR,
           ("Speaks in quantities and dates.", "Never uses a first name."),
           "Sold the abbey's lamp oil to a courier for silver and logged it as spilled.",
           (0.40, 0.40, 0.45, 0.80, 0.30),
           [("af_c_corbin", "client", 0.3, 0.0, 0.0, "bought the lamp oil"),
            ("af_c_langley", "fears", -0.2, 0.5, 0.0, "knows the oil count")]),
        _c("af_m_sabeth", "Elske Sabeth", "Stable-Mistress", M, 1, 1, "mule-minded", S_, MU,
           ("Talks to the mules first, people second.", "Laughs like a bark."),
           "Wants the mules fed and the stable door fixed before the drifts reach it.",
           (0.60, 0.40, 0.45, 0.45, 0.70),
           [("af_c_finch", "ally", 0.6, 0.0, 0.0, "her stable-hand"),
            ("af_c_calder", "rival", -0.2, 0.0, 0.4, "his mules kick hers")]),
        _c("af_m_ashgrove", "Lorne Ashgrove", "Peddler", M, 0, -1, "letter smuggler", R_, FR,
           ("Rambles about roads and prices.", "Pats his pack when nervous."),
           "Carries letters for deserters' families sewn into his pack lining.",
           (0.40, 0.35, 0.55, 0.70, 0.60),
           [("af_c_bastien", "ally", 0.4, 0.0, 0.0, "carries his letters home"),
            ("af_g_haldane", "fears", -0.1, 0.5, 0.0, "the captain searches packs")]),
        _c("af_m_tey", "Rosamund Tey", "Brewer", M, 1, 1, "easygoing", W_, MU,
           ("Easy laugh; offers a sip before an answer.", "Names every cask."),
           "Wants her last cask to last the storm and to drink a cup of it herself.",
           (0.50, 0.30, 0.50, 0.45, 0.60),
           [("af_m_kolbe", "ally", 0.5, 0.0, 0.0, "trades ale for soup"),
            ("af_c_vell", "rival", -0.2, 0.0, 0.3, "sends back every cup")]),
        _c("af_c_corbin", "Jules Corbin", "Courier", C, 1, -1, "forged token", T_, FR,
           ("Clipped; always in a hurry.", "Never says where he is going."),
           "Carries a sealed dispatch on a forged pass-token.",
           (0.60, 0.50, 0.40, 0.55, 0.40),
           [("af_m_dray", "client", 0.3, 0.0, 0.0, "sold him lamp oil"),
            ("af_g_mott", "fears", -0.1, 0.4, 0.0, "checks his token too long")]),
        _c("af_c_bastien", "Bastien Lisle", "Hidden Deserter", C, 0, -1, "deserter", R_, FR,
           ("Stammers, then over-explains.", "Flinches at the cairn bell."),
           "Deserted the border war and hides in the stable loft.",
           (0.30, 0.40, 0.45, 0.90, 0.70),
           [("af_g_lisle", "kin", 0.9, 0.2, 0.0, "his younger brother in the Wardens"),
            ("af_c_tarrant", "ally", 0.6, 0.0, 0.0, "treats his hands")]),
        _c("af_c_thibault", "Agnes Thibault", "Abbey Almoner", C, 2, 1, "charitable", F_, MU,
           ("Measured, liturgical phrasing.", "Asks after your last meal before your name."),
           "Wants every traveler fed something warm before vespers.",
           (0.50, 0.25, 0.50, 0.55, 0.85),
           [("af_g_penrose", "ally", 0.5, 0.0, 0.0, "old friend"),
            ("af_c_vell", "rival", -0.2, 0.0, 0.3, "hoards blankets")]),
        _c("af_c_cole", "Dunstan Cole", "Novice Monk", C, 0, 1, "sleepy novice", R_, MU,
           ("Apologizes before he starts.", "Loses the thread mid-sentence."),
           "Keeps oversleeping the cairn bell and dreads the prior's scolding.",
           (0.30, 0.25, 0.60, 0.70, 0.70),
           [("af_c_thibault", "mentor", 0.7, 0.0, 0.0, "covers for him"),
            ("af_c_finch", "ally", 0.4, 0.0, 0.0, "wakes him for the bell")]),
        _c("af_c_wilmot", "Gerda Wilmot", "Pilgrim Widow", C, 0, 1, "devout", W_, MU,
           ("Calls everyone 'dear'.", "Talks about her late husband's knees and her own."),
           "Wants to reach the shrine beyond the pass before her knees give out.",
           (0.40, 0.30, 0.50, 0.65, 0.70),
           [("af_c_marchetti", "ally", 0.5, 0.0, 0.0, "sings her late husband's song"),
            ("af_c_calder", "suspects", -0.2, 0.0, 0.2, "his salt sacks are too heavy")], "dear"),
        _c("af_c_calder", "Rafe Calder", "Muleteer", C, 0, -1, "salt smuggler", S_, FR,
           ("Deadpan; shrugs at everything.", "Prices his help in salt."),
           "Smuggles salt over the pass and bribed his way through the gate.",
           (0.60, 0.50, 0.40, 0.45, 0.40),
           [("af_g_varn", "pays", 0.3, 0.0, 0.0, "took his bribe at the gate"),
            ("af_m_sabeth", "rival", -0.2, 0.0, 0.3, "her mules hog the stalls")]),
        _c("af_c_marchetti", "Ivo Marchetti", "Traveling Musician", C, 0, 1, "showman", W_, MU,
           ("Sings half his answers.", "Calls the hearth 'the stage'."),
           "Will play for soup and wants a crowd by the hearth.",
           (0.50, 0.25, 0.65, 0.35, 0.50),
           [("af_c_wilmot", "ally", 0.5, 0.0, 0.0, "his best audience"),
            ("af_m_rusk", "rival", -0.1, 0.0, 0.3, "won't pay him a penny")]),
        _c("af_c_selk", "Yara Selk", "Mountain Scout", C, 1, -1, "secret seller", T_, FR,
           ("Few words; watches the door.", "Never repeats herself."),
           "Saw someone burn ledger pages in the kitchen stove and means to sell that secret.",
           (0.70, 0.45, 0.70, 0.50, 0.30),
           [("af_m_rusk", "suspects", -0.3, 0.0, 0.3, "the stove burner, she thinks"),
            ("af_c_brandvold", "ally", 0.3, 0.0, 0.0, "might pay for news")]),
        _c("af_c_fry", "Mabon Fry", "Woodcutter", C, 0, 1, "plain worker", T_, MU,
           ("Short answers; splits words like wood.", "Points instead of explaining."),
           "Wants the woodpile restacked before the next drift buries it.",
           (0.65, 0.40, 0.30, 0.40, 0.65),
           [("af_m_kolbe", "ally", 0.5, 0.0, 0.0, "feeds him for wood"),
            ("af_c_calder", "rival", -0.2, 0.0, 0.3, "stole kindling")]),
        _c("af_c_vell", "Cressida Vell", "Noble Traveler", C, 1, -1, "privileged", F_, FR,
           ("Formal and cold.", "Refers to herself as 'one'."),
           "Bribed the innkeeper for extra blankets while others shiver.",
           (0.40, 0.60, 0.40, 0.70, 0.30),
           [("af_m_rusk", "pays", 0.4, 0.0, 0.0, "sells her blankets"),
            ("af_c_thibault", "rival", -0.2, 0.0, 0.3, "lectures her about alms")]),
        _c("af_c_tarrant", "Oona Tarrant", "Herbalist Pilgrim", C, 0, -1, "secret healer", S_, FR,
           ("Dry; answers questions with remedies.", "Hums when she is hiding something."),
           "Is secretly treating the deserter's frostbitten hands.",
           (0.50, 0.30, 0.60, 0.60, 0.70),
           [("af_c_bastien", "ally", 0.5, 0.0, 0.0, "her secret patient"),
            ("af_c_brandvold", "fears", -0.2, 0.5, 0.0, "the tracker")]),
        _c("af_c_langley", "Piers Langley", "Clerk of the Pass", C, 1, 1, "careful", F_, FR,
           ("Precise and anxious.", "Cites page numbers."),
           "Kept a second copy of the supply ledger and is afraid to say so.",
           (0.35, 0.40, 0.65, 0.80, 0.60),
           [("af_g_haldane", "ally", 0.5, 0.0, 0.0, "reports to her"),
            ("af_m_rusk", "suspects", -0.4, 0.3, 0.4, "the ledger thief, he thinks")]),
        _c("af_c_finch", "Sorrel Finch", "Stable-Hand", C, 0, -1, "hungry orphan", S_, MU,
           ("Cheeky and quick.", "Never stands near a warden."),
           "Wants an extra crust and somewhere warm to sleep that isn't the hayloft.",
           (0.45, 0.40, 0.80, 0.45, 0.60),
           [("af_m_sabeth", "ally", 0.6, 0.0, 0.0, "her keeper"),
            ("af_c_cole", "ally", 0.4, 0.0, 0.0, "shares bread")]),
        _c("af_c_brandvold", "Hugo Brandvold", "Bounty Tracker", C, 1, 1, "bounty hunter", R_, FR,
           ("Talks too much about past hunts.", "Circles back to his question."),
           "Hunts the deserter for the bounty and suspects the young warden is hiding him.",
           (0.75, 0.55, 0.70, 0.40, 0.40),
           [("af_g_haldane", "ally", 0.3, 0.0, 0.0, "she'll pay the bounty"),
            ("af_g_lisle", "suspects", -0.3, 0.0, 0.4, "hiding someone")]),
    ),
    spare_names=("Wendel Hask", "Ottilie Brun", "Gaspard Lenne", "Hedda Strand", "Ulric Fenby", "Marthe Joss",
                 "Corvin Ashby", "Ylva Torr", "Benedikt Ro", "Isaut Merle"),
    slots=MappingProxyType({"auth": "the Wardens", "place": "the pass gate", "law": "the ration tally",
                            "money": "silver", "curse": "Snow and stone", "endear": "pilgrim", "post": "the gate"}),
)


# ==========================================================================
# WP2.6 living world: activity-spot layouts, routines, pace / linger
# ==========================================================================
def _sp(spot_id: str, activity_type: str, x: float, y: float, cap: int = 2, sheltered: bool = False,
        density: float = 0.5, roles: tuple[str, ...] = ()) -> ActivitySpot:
    return ActivitySpot(spot_id, activity_type, (x, y), cap, sheltered, density, roles)


_GUARD_ONLY = ("guard",)
EXPOSED_BEATS: tuple[str, ...] = ("rain", "dusk_curfew", "police_cordon", "strike_march")


def _retreat_beats(arch: Archetype, activity_type: str, spot: Optional[ActivitySpot]) -> tuple[str, ...]:
    """Which world beats make this stop untenable for this kind of person."""
    if activity_type in HOME_ACTIVITY_TYPES:
        return ()
    exposed = spot is not None and not spot.sheltered
    if arch is Archetype.GUARD:
        return ("rain",) if exposed else ()
    if exposed:
        return tuple(b for b in EXPOSED_BEATS if not (activity_type == "picket_line" and b == "strike_march"))
    return ("dusk_curfew",)


def _stop(world_spots: Sequence[ActivitySpot], arch: Archetype, activity_type: str, purpose: str,
          dwell_s: Optional[float] = None) -> RoutineStop:
    spot = next((sp for sp in world_spots if sp.activity_type == activity_type), None)
    return RoutineStop(activity_type, purpose, DEFAULT_DWELL_S[activity_type] if dwell_s is None else dwell_s,
                       _retreat_beats(arch, activity_type, spot))


#: Everyday route templates (activity types) per archetype; unavailable types are dropped per world.
ROUTE_PLANS: Mapping[Archetype, tuple[tuple[str, ...], ...]] = MappingProxyType({
    Archetype.GUARD: (("checkpoint_bench", "stall_queue", "dock_lookout"), ("checkpoint_bench", "porch_bench"),
                      ("checkpoint_bench", "shade_shelter", "stall_queue"), ("dock_lookout", "checkpoint_bench")),
    Archetype.MERCHANT: (("corner_shop", "stall_queue", "home_doorway"), ("stall_queue", "drink_kiosk", "corner_shop"),
                         ("shade_shelter", "corner_shop"), ("corner_shop", "hearth_table", "home_doorway")),
    Archetype.CIVILIAN: (("home_doorway", "stall_queue", "porch_bench"), ("porch_bench", "corner_shop", "home_doorway"),
                         ("shoreline_spot", "shade_shelter", "home_doorway"), ("hearth_table", "dock_lookout",
                                                                              "home_doorway"),
                         ("bus_stop", "corner_shop", "home_doorway"), ("picket_line", "hearth_table", "home_doorway"),
                         ("drink_kiosk", "porch_bench", "home_doorway")),
})
_SLOW_WORDS = ("old", "elder", "widow", "retired", "grand", "veteran", "aged", "invalid", "blind", "pensioner",
               "abbot", "priest", "keeper")
_FAST_WORDS = ("courier", "runner", "rookie", "young", "apprentice", "errand", "messenger", "kid", "boy", "girl",
               "scout", "tracker", "smuggler", "lookout")


def derive_pace_linger(card: CharacterCard) -> tuple[float, float]:
    """Embodied gait from the dossier: traits, rank, speech style and role / stake wording."""
    b, irr, cur, cau, _lo = card.traits
    text = f"{card.role_title} {card.personal_stake} {card.disposition}".lower()
    pace = 0.5 + 0.3 * (irr - 0.5) + 0.2 * (b - 0.5) - 0.15 * (cau - 0.5) - 0.05 * (card.rank - 1)
    linger = 0.5 + 0.4 * (cur - 0.5) - 0.25 * (irr - 0.5) + 0.1 * (cau - 0.5)
    if any(w in text for w in _FAST_WORDS):
        pace, linger = pace + 0.22, linger - 0.18
    if any(w in text for w in _SLOW_WORDS):
        pace, linger = pace - 0.3, linger + 0.25
    pace += {"nervous_rambler": 0.08, "terse_blunt": 0.06, "warm_colloquial": -0.06, "dry_sarcastic": -0.03,
             "formal_procedural": 0.0}[card.speech_style]
    linger += 0.05 if card.stake_kind == "mundane" else -0.03
    return round(clamp(pace, 0.12, 0.95), 2), round(clamp(linger, 0.1, 0.95), 2)


def derive_routine(world_id: str, card: CharacterCard, spots: Sequence[ActivitySpot],
                   purposes: Mapping[str, tuple[str, ...]]) -> tuple[RoutineStop, ...]:
    """A compact 2-3 stop routine from the world's spot layout and purpose vocabulary (deterministic)."""
    have = {sp.activity_type for sp in spots if sp.allows(card.archetype.value)}
    plans = []
    for plan in ROUTE_PLANS[card.archetype]:
        kept = tuple(dict.fromkeys(t for t in plan if t in have and t in purposes))
        if len(kept) >= 2:
            plans.append(kept)
    if not plans:
        plans = [tuple(t for t in ("home_doorway", "porch_bench", "corner_shop") if t in have)[:2]]
    plan = plans[stable_hash(f"{world_id}|{card.card_id}|plan") % len(plans)]
    return tuple(_stop(spots, card.archetype, t,
                       purposes[t][stable_hash(f"{card.card_id}|{t}") % len(purposes[t])]) for t in plan)


def _live(world: WorldCanon, spots: Sequence[ActivitySpot], purposes: Mapping[str, tuple[str, ...]],
          beat_notes: Mapping[str, str], beat_words: Mapping[str, str], spot_nouns: Mapping[str, str]) -> WorldCanon:
    """Attach the WP2.6 living layer to a WP2.5 world (cards keep everything else byte-for-byte)."""
    roster = []
    for card in world.roster:
        pace, linger = derive_pace_linger(card)
        roster.append(replace(card, routine=derive_routine(world.world_id, card, spots, purposes), pace=pace,
                              linger=linger, persona=replace(card.persona, pace=pace, linger=linger)))
    return replace(world, roster=tuple(roster), activity_spots=tuple(spots), beat_notes=MappingProxyType(dict(beat_notes)),
                   beat_words=MappingProxyType(dict(beat_words)), spot_nouns=MappingProxyType(dict(spot_nouns)))


SALTMERE = _live(SALTMERE, (
    _sp("home_doorway_w", "home_doorway", 2.5, 17.5, 3, True, 0.2), _sp("home_doorway_e", "home_doorway", 17.5, 17.5, 3,
                                                                          True, 0.2),
    _sp("hearth_table", "hearth_table", 6.0, 15.0, 4, True, 0.8), _sp("corner_shop", "corner_shop", 13.0, 15.5, 3, True, 0.6),
    _sp("stall_queue", "stall_queue", 10.0, 11.0, 4, False, 0.9),
    _sp("checkpoint_bench", "checkpoint_bench", 15.5, 11.5, 2, True, 0.4, _GUARD_ONLY),
    _sp("shade_shelter", "shade_shelter", 4.0, 8.0, 4, True, 0.5), _sp("porch_bench", "porch_bench", 11.0, 7.0, 2, False, 0.4),
    _sp("dock_lookout", "dock_lookout", 17.0, 4.0, 2, False, 0.3), _sp("shoreline_spot", "shoreline_spot", 8.0, 3.0, 3, False, 0.3),
), {
    "home_doorway": ("get back to the tenement before dark", "see to the stove at home", "check on the children at home"),
    "hearth_table": ("warm my hands at the tavern hearth", "split a jug at the hearth", "hear the quay gossip by the hearth"),
    "corner_shop": ("buy twine at the chandlery", "haggle over lamp oil", "settle a small tab at the chandlery"),
    "stall_queue": ("queue for the day's loaf", "hold a place in the ration line", "collect the household ration"),
    "checkpoint_bench": ("sign the shift log at the watch post", "rest my feet at the post", "check the curfew roster"),
    "shade_shelter": ("mend nets under the shed eaves", "sort the morning catch in the shade", "keep out of the wind"),
    "dock_lookout": ("watch the boats come in off the pier end", "count the barges on the tide", "look for lights out on the water"),
    "shoreline_spot": ("dig cockles on the slipway", "rinse the baskets at the waterline", "watch the tide turn"),
    "porch_bench": ("sit a while on the quay bench", "eat my bread on the bench", "watch the quay go by"),
}, {"rain": "a squall drives in off the harbor", "dusk_curfew": "the curfew bell rings from the lantern-post",
    "police_cordon": "the Watch ropes off the eastern pier", "strike_march": "dockers march on the bonded sheds"},
    {"rain": "the squall", "dusk_curfew": "the curfew bell", "police_cordon": "the Watch ropes",
     "strike_march": "the dockers' march"},
    {"home_doorway": "the tenements", "hearth_table": "the tavern hearth", "corner_shop": "the chandlery",
     "stall_queue": "the ration line", "checkpoint_bench": "the watch post", "shade_shelter": "the net-shed",
     "dock_lookout": "the pier end", "shoreline_spot": "the slipway", "porch_bench": "the quay bench"})

SECTOR9 = _live(SECTOR9, (
    _sp("home_doorway_w", "home_doorway", 2.5, 17.5, 3, True, 0.2), _sp("home_doorway_e", "home_doorway", 17.0, 17.5, 3,
                                                                          True, 0.2),
    _sp("corner_shop", "corner_shop", 12.0, 16.0, 3, True, 0.8), _sp("bus_stop", "bus_stop", 17.5, 12.0, 4, True, 0.7),
    _sp("checkpoint_bench", "checkpoint_bench", 14.0, 9.5, 2, True, 0.5, _GUARD_ONLY),
    _sp("drink_kiosk", "drink_kiosk", 8.5, 10.0, 3, False, 0.7), _sp("stall_queue", "stall_queue", 5.0, 12.5, 4, False, 0.8),
    _sp("shade_shelter", "shade_shelter", 4.0, 5.0, 4, True, 0.4), _sp("porch_bench", "porch_bench", 10.0, 5.0, 2, False, 0.5),
    _sp("dock_lookout", "dock_lookout", 17.0, 3.5, 2, False, 0.2),
), {
    "home_doorway": ("get back to the stack before the sweep", "charge up at home", "check the door lock at home"),
    "corner_shop": ("grab noodles at the counter", "buy a cheap meal before shift", "trade gossip at the noodle counter"),
    "bus_stop": ("catch the next maglev", "wait for the late maglev", "meet a contact off the maglev"),
    "checkpoint_bench": ("log in at the checkpoint booth", "watch the badge scans at the booth", "sit out the shift change"),
    "drink_kiosk": ("buy a canned coffee", "grab a cold drink at the kiosk", "kill a minute at the kiosk"),
    "stall_queue": ("pick up a parcel at the pickup queue", "wait my turn at the pickup queue", "drop off a package"),
    "shade_shelter": ("keep dry under the overpass", "take a break under the overpass", "wait out the glare under the overpass"),
    "porch_bench": ("sit on the plaza bench", "watch the crowd from the bench", "eat on the plaza bench"),
    "dock_lookout": ("watch the traffic from the skybridge rail", "look for a familiar face from the rail",
                     "clear my head at the rail"),
}, {"rain": "acid drizzle sheets down between the stacks", "dusk_curfew": "corpsec declares the night sweep curfew",
    "police_cordon": "corpsec cordons the east checkpoint", "strike_march": "couriers block the plaza in a slowdown march"},
    {"rain": "the drizzle", "dusk_curfew": "the sweep curfew", "police_cordon": "the corpsec cordon",
     "strike_march": "the courier march"},
    {"home_doorway": "the stacks", "corner_shop": "the noodle counter", "bus_stop": "the maglev platform",
     "checkpoint_bench": "the checkpoint booth", "drink_kiosk": "the vending kiosk", "stall_queue": "the pickup queue",
     "shade_shelter": "the overpass", "porch_bench": "the plaza bench", "dock_lookout": "the skybridge rail"})

REDROCK = _live(REDROCK, (
    _sp("home_doorway_w", "home_doorway", 2.5, 17.5, 3, True, 0.2), _sp("home_doorway_e", "home_doorway", 17.0, 17.5, 3,
                                                                          True, 0.2),
    _sp("porch_bench", "porch_bench", 6.0, 15.0, 3, True, 0.4), _sp("corner_shop", "corner_shop", 12.5, 15.5, 3, True, 0.7),
    _sp("hearth_table", "hearth_table", 16.5, 13.0, 4, True, 0.7), _sp("picket_line", "picket_line", 9.0, 9.0, 6, False, 0.9),
    _sp("checkpoint_bench", "checkpoint_bench", 15.0, 8.0, 2, True, 0.4, _GUARD_ONLY),
    _sp("stall_queue", "stall_queue", 5.0, 10.0, 4, False, 0.7), _sp("shade_shelter", "shade_shelter", 4.0, 4.5, 4, True, 0.4),
    _sp("dock_lookout", "dock_lookout", 16.5, 3.5, 2, False, 0.2),
), {
    "home_doorway": ("get back to the bunkhouse", "wash up at the bunkhouse", "lie down before the next shift"),
    "porch_bench": ("sit on the boardinghouse porch", "watch the depot road from the porch", "whittle on the porch"),
    "corner_shop": ("buy coffee and tobacco at the company store", "argue a price at the company store",
                    "pick up a tin of beans"),
    "hearth_table": ("eat at the cookhouse table", "trade news over cookhouse coffee", "rest my back at the cookhouse"),
    "picket_line": ("stand my turn on the picket line", "hold the line with the others", "hand out water on the picket line"),
    "checkpoint_bench": ("sit the gate watch", "check passes at the depot gate", "log who comes through the gate"),
    "stall_queue": ("wait at the payroll window", "ask after back pay at the window", "draw my wages"),
    "shade_shelter": ("get out of the sun under the depot awning", "wait under the awning", "fix a boot strap in the shade"),
    "dock_lookout": ("watch the rail spur for the freight", "look out over the basin", "count the freight cars"),
}, {"rain": "a dust storm rolls down off the mesa", "dusk_curfew": "the company whistle calls the camp curfew",
    "police_cordon": "company enforcers rope off the depot road", "strike_march": "strikers march on the depot gate"},
    {"rain": "the dust storm", "dusk_curfew": "the curfew whistle", "police_cordon": "the enforcers' rope",
     "strike_march": "the strikers' march"},
    {"home_doorway": "the bunkhouse", "porch_bench": "the boardinghouse porch", "corner_shop": "the company store",
     "hearth_table": "the cookhouse", "picket_line": "the picket line", "checkpoint_bench": "the depot gate",
     "stall_queue": "the payroll window", "shade_shelter": "the depot awning", "dock_lookout": "the rail spur"})

RING4 = _live(RING4, (
    _sp("home_doorway_w", "home_doorway", 2.5, 17.5, 3, True, 0.2), _sp("home_doorway_e", "home_doorway", 17.0, 17.5, 3,
                                                                          True, 0.2),
    _sp("hearth_table", "hearth_table", 6.0, 14.5, 4, True, 0.8), _sp("corner_shop", "corner_shop", 12.5, 15.5, 3, True, 0.6),
    _sp("stall_queue", "stall_queue", 9.5, 11.0, 4, False, 0.9),
    _sp("checkpoint_bench", "checkpoint_bench", 15.0, 10.0, 2, True, 0.5, _GUARD_ONLY),
    _sp("shade_shelter", "shade_shelter", 4.0, 6.0, 4, True, 0.4), _sp("porch_bench", "porch_bench", 10.0, 5.5, 2, False, 0.5),
    _sp("dock_lookout", "dock_lookout", 17.0, 3.5, 2, False, 0.3), _sp("drink_kiosk", "drink_kiosk", 14.5, 4.5, 3, False, 0.6),
), {
    "home_doorway": ("get back to my berth", "seal myself in the berth", "check on my bunkmate"),
    "hearth_table": ("eat at the mess hall", "trade rumours at the mess table", "sit somewhere warm in the mess"),
    "corner_shop": ("swap for a cold-hold ration", "ask about cold-hold space", "pay my berth fee at the counter"),
    "stall_queue": ("queue for the ration pack", "hold my place in the ration queue", "collect the day's water ration"),
    "checkpoint_bench": ("work the decon checkpoint", "log the bio-tag scans", "sit the checkpoint watch"),
    "shade_shelter": ("wait in the pressure alcove", "keep out of the spine traffic", "catch my breath in the alcove"),
    "porch_bench": ("sit on the spine bench", "watch the ring spine crowd", "rest my legs on the bench"),
    "dock_lookout": ("watch the ships through the viewport", "look for the supply ship", "count the docked ships"),
    "drink_kiosk": ("get a cup at the tea dispenser", "warm up with tea", "wait at the tea dispenser"),
}, {"rain": "coolant mist vents from the spine sprinklers", "dusk_curfew": "lights-down sends everyone to their berths",
    "police_cordon": "the wardens seal a section of the ring spine", "strike_march": "scrubber crews march down the ring spine"},
    {"rain": "the coolant mist", "dusk_curfew": "lights-down", "police_cordon": "the warden seal",
     "strike_march": "the scrubber march"},
    {"home_doorway": "the berths", "hearth_table": "the mess hall", "corner_shop": "the cold-hold counter",
     "stall_queue": "the ration queue", "checkpoint_bench": "the decon checkpoint", "shade_shelter": "the pressure alcove",
     "porch_bench": "the spine bench", "dock_lookout": "the docking viewport", "drink_kiosk": "the tea dispenser"})

ASHFALL = _live(ASHFALL, (
    _sp("home_doorway_w", "home_doorway", 2.5, 17.5, 3, True, 0.2), _sp("home_doorway_e", "home_doorway", 17.0, 17.5, 3,
                                                                          True, 0.2),
    _sp("hearth_table", "hearth_table", 6.0, 14.5, 5, True, 0.9), _sp("corner_shop", "corner_shop", 12.5, 15.5, 3, True, 0.6),
    _sp("stall_queue", "stall_queue", 9.5, 10.5, 4, False, 0.8),
    _sp("checkpoint_bench", "checkpoint_bench", 15.5, 9.5, 2, True, 0.5, _GUARD_ONLY),
    _sp("shade_shelter", "shade_shelter", 4.0, 6.0, 4, True, 0.4), _sp("porch_bench", "porch_bench", 10.0, 5.0, 3, False, 0.4),
    _sp("dock_lookout", "dock_lookout", 17.0, 3.5, 2, False, 0.2),
), {
    "home_doorway": ("get back to my bunk", "dry my boots at the bunks", "sleep before the next storm"),
    "hearth_table": ("warm up at the hearth", "share the hearth with the others", "listen to travellers by the hearth"),
    "corner_shop": ("buy rope at the sutler's counter", "haggle for dried meat", "trade a trinket at the sutler's"),
    "stall_queue": ("wait for my ration at the tally line", "get counted at the ration tally", "collect bread at the tally line"),
    "checkpoint_bench": ("stand the gate watch", "check pass-tokens at the gate", "watch the pass road"),
    "shade_shelter": ("see to the mules in the lean-to", "get out of the wind in the lean-to", "rest in the lean-to"),
    "porch_bench": ("sit on the abbey steps", "pray a while on the abbey steps", "watch the road from the steps"),
    "dock_lookout": ("watch the pass from the cairn lookout", "look for the courier on the road", "check the snow line"),
}, {"rain": "sleet blows down from the pass", "dusk_curfew": "the cairn bell calls everyone inside",
    "police_cordon": "the Wardens close the pass gate", "strike_march": "stranded pilgrims crowd the gate demanding passage"},
    {"rain": "the sleet", "dusk_curfew": "the cairn bell", "police_cordon": "the gate closing",
     "strike_march": "the pilgrims' crowd"},
    {"home_doorway": "the bunks", "hearth_table": "the hearth", "corner_shop": "the sutler's counter",
     "stall_queue": "the tally line", "checkpoint_bench": "the pass gate", "shade_shelter": "the lean-to",
     "porch_bench": "the abbey steps", "dock_lookout": "the cairn lookout"})


# ==========================================================================
# 6. bayview_promenade - everyday residential street + sunny boardwalk / beach (WP2.6, train)
# ==========================================================================
BAYVIEW_SPOTS: tuple[ActivitySpot, ...] = (
    _sp("home_doorway_w", "home_doorway", 2.6, 17.4, 3, True, 0.2), _sp("home_doorway_e", "home_doorway", 7.4, 17.4, 3,
                                                                          True, 0.2),
    _sp("porch_bench", "porch_bench", 4.6, 15.6, 2, True, 0.4), _sp("corner_shop", "corner_shop", 12.4, 16.6, 3, True, 0.7),
    _sp("bus_stop", "bus_stop", 18.0, 14.2, 3, True, 0.6),
    _sp("checkpoint_bench", "checkpoint_bench", 16.0, 11.4, 2, True, 0.4, _GUARD_ONLY),
    _sp("drink_kiosk", "drink_kiosk", 9.2, 10.4, 3, False, 0.8), _sp("stall_queue", "stall_queue", 13.4, 9.8, 3, False, 0.7),
    _sp("shade_shelter", "shade_shelter", 5.6, 6.6, 4, True, 0.5),
    _sp("shoreline_spot_w", "shoreline_spot", 3.6, 2.6, 3, False, 0.3),
    _sp("shoreline_spot_e", "shoreline_spot", 11.6, 2.4, 3, False, 0.4),
    _sp("dock_lookout", "dock_lookout", 17.6, 3.4, 2, False, 0.2),
)


def _bv(arch: Archetype, *stops: tuple[str, str] | tuple[str, str, float]) -> tuple[RoutineStop, ...]:
    return tuple(_stop(BAYVIEW_SPOTS, arch, st[0], st[1], st[2] if len(st) > 2 else None) for st in stops)  # type: ignore[misc]


BAYVIEW = WorldCanon(
    world_id="bayview_promenade",
    title="Bayview Promenade - Boardwalk Summer",
    split="train",
    setting_summary=(
        "Bayview is a sun-faded residential street of clapboard houses and deep porches that runs down to a busy "
        "boardwalk and a public beach. Retirees watch the street from their porches, commuters cut through to the bus "
        "stop, and beachgoers drift between the water, the drink kiosk and the taco stand. A small city patrol walks "
        "the boardwalk beat from a kiosk by the north steps. Summer squalls blow in off the bay most afternoons."),
    active_tension=(
        "A developer is buying up boardwalk storefronts and rents are climbing, so residents blame the vendors and the "
        "patrol for the noise, the parking and every new complaint."),
    local_taboos_or_laws=(
        "No selling on the boardwalk without a posted vendor permit.",
        "Beach and boardwalk close at dusk; the patrol clears the sand every night.",
        "No parking across a driveway or in the bus lane."),
    public_facts=(
        "Afternoon squalls roll in off the bay with little warning.",
        "The north steps down to the beach are cracked and often taped off.",
        "The corner shop closes at seven; the drink kiosk closes when the ice runs out.",
        "The 5:40 bus is the last express into the city."),
    forbidden_out_of_canon_terms=(
        "chits", "scrip", "warden", "airlock", "docks-guild", "watch-writ", "curfew bell", "sheriff", "crossbow",
        "sword", "musket", "neuro-chip", "creds", "corpsec", "bio-tag", "guild", "halberd", "starship"),
    signature_terms=("boardwalk", "north steps", "vendor permit", "patrol kiosk", "taco stand", "lifeguard tower"),
    factions=MappingProxyType({
        G: FactionCanon("Bayview Patrol", "patrol", "Walk the boardwalk beat, keep the beach safe, write citations "
                        "and clear the sand at dusk.", "Strangers are tourists until they start trouble; most just "
                        "need directions.", "Boardwalk Vendors", ("beat cop", "citation", "dispatch")),
        M: FactionCanon("Boardwalk Vendors", "vendors", "Sell groceries, drinks, food and rentals between the street "
                        "and the sand, with a vendor permit posted.", "Strangers are customers; time-wasters and "
                        "shoplifters are not.", "Bayview Patrol", ("vendor permit", "card reader", "ice run")),
        C: FactionCanon("Residents and Visitors", "residents_visitors", "Live on the street, use the beach, catch "
                        "the bus and complain at the block meeting.", "Strangers are tourists: mostly harmless, "
                        "sometimes lost, now and then light-fingered.", "Boardwalk Vendors",
                        ("block meeting", "parking permit", "beach towel")),
    }),
    roster=(
        # ----------------------------------------------------------- patrol (guards)
        _c("bv_g_okonkwo", "Denise Okonkwo", "Patrol Sergeant", G, 2, 1, "by-the-book", F_, FR,
           ("Speaks in full sentences and badge-number formality.", "Addresses everyone as sir or ma'am."),
           "Her captain wants the north-steps complaints closed by Friday, and she suspects one of her own officers "
           "tips the vendors off before every sweep.", (0.8, 0.5, 0.45, 0.6, 0.85),
           [("bv_g_brandt", "suspects", -0.3, 0.0, 0.4, "thinks he trades favours for free coffee"),
            ("bv_g_lindqvist", "mentor", 0.6, 0.0, 0.0, "her rookie; she wants him to make it")], "",
           _bv(G, ("checkpoint_bench", "sign the shift log at the patrol kiosk"),
               ("stall_queue", "walk the boardwalk past the taco stand"), ("dock_lookout", "check the jetty for swimmers")),
           pace=0.6, linger=0.4),
        _c("bv_g_reyes", "Marco Reyes", "Beat Officer", G, 1, 1, "easygoing beat cop", W_, MU,
           ("Calls regulars 'boss' and tourists 'friend'.", "Jokes first, warns second."),
           "Twelve hours into a double shift; he wants a cold drink and to get through the day without writing a "
           "single citation.", (0.65, 0.3, 0.55, 0.45, 0.7),
           [("bv_m_ferreira", "ally", 0.6, 0.0, 0.0, "she saves him the last cold can"),
            ("bv_g_okonkwo", "ally", 0.4, 0.1, 0.0, "his sergeant; fair but relentless")], "boss",
           _bv(G, ("checkpoint_bench", "check in at the patrol kiosk"), ("drink_kiosk", "grab a cold drink on the beat"),
               ("porch_bench", "chat with the porch regulars")), pace=0.55, linger=0.55),
        _c("bv_g_lindqvist", "Petter Lindqvist", "Rookie Officer", G, 0, 1, "eager rookie", R_, MU,
           ("Recites the beach rules, then second-guesses himself.", "Checks his radio mid-sentence."),
           "First month on the boardwalk beat and terrified of getting a call wrong in front of the sergeant.",
           (0.55, 0.35, 0.7, 0.6, 0.8),
           [("bv_g_okonkwo", "mentor", 0.7, 0.3, 0.0, "his sergeant; he wants her approval"),
            ("bv_c_rory", "suspects", -0.1, 0.0, 0.2, "the busker the complaints are about")], "",
           _bv(G, ("checkpoint_bench", "wait for orders at the patrol kiosk"),
               ("shoreline_spot", "walk the waterline like he was told"), ("stall_queue", "keep an eye on the taco line")),
           pace=0.72, linger=0.3),
        _c("bv_g_brandt", "Gary Brandt", "Parking Enforcement Officer", G, 1, -1, "quota chaser", S_, FR,
           ("Deadpan, never in a hurry to help.", "Quotes fines like weather reports."),
           "Behind on his ticket quota and quietly letting the taco cook's cousin park free in exchange for lunch.",
           (0.5, 0.6, 0.3, 0.55, 0.3),
           [("bv_m_byrne", "client", 0.4, 0.0, 0.0, "free lunch for a blind eye"),
            ("bv_c_lorraine", "rival", -0.4, 0.0, 0.5, "files a complaint about him every week")], "",
           _bv(G, ("checkpoint_bench", "print the ticket roll at the kiosk"), ("bus_stop", "watch the bus lane for parkers")),
           pace=0.5, linger=0.35),
        _c("bv_g_achebe", "Tunde Achebe", "Beach Patrol Lifeguard", G, 1, 1, "steady", T_, MU,
           ("Short, flat sentences.", "Never takes his eyes off the water."),
           "Bored in the lifeguard tower all afternoon and counting the minutes until the late shift relieves him.",
           (0.8, 0.35, 0.4, 0.55, 0.7),
           [("bv_c_kayla", "ally", 0.5, 0.0, 0.0, "the nurse who runs past every evening"),
            ("bv_m_kowalski", "suspects", -0.2, 0.0, 0.3, "rents out boards that should be scrapped")], "",
           _bv(G, ("dock_lookout", "scan the swimmers from the jetty", 22.0), ("shoreline_spot", "walk the waterline"),
               ("checkpoint_bench", "log the shift at the kiosk")), pace=0.45, linger=0.7),
        # ----------------------------------------------------------- vendors (merchants)
        _c("bv_m_haddad", "Samir Haddad", "Corner Shop Owner", M, 2, 1, "tired and fair", W_, FR,
           ("Calls everyone 'my friend' and means about half of it.", "Mentions his daughter at least once."),
           "Three months behind on the shop's rent and hiding it from his daughter, who thinks business is fine.",
           (0.5, 0.4, 0.45, 0.65, 0.8),
           [("bv_m_pratt", "debtor", -0.4, 0.5, 0.3, "his landlord; the rent is overdue"),
            ("bv_c_jaden", "suspects", -0.3, 0.0, 0.3, "the kid who keeps lingering by the chargers")], "my friend",
           _bv(M, ("corner_shop", "keep the corner shop till open"), ("drink_kiosk", "drop off a crate of ice"),
               ("home_doorway", "eat a late lunch at home")), pace=0.45, linger=0.5),
        _c("bv_m_ferreira", "Tereza Ferreira", "Drink Kiosk Vendor", M, 1, 1, "unimpressed", S_, MU,
           ("Deadpan; sighs before answering.", "Prices everything in ice."),
           "Wants to sell the last of the ice before it melts and finally get off her feet.",
           (0.55, 0.5, 0.4, 0.5, 0.7),
           [("bv_g_reyes", "ally", 0.5, 0.0, 0.0, "the officer she saves a cold can for"),
            ("bv_m_byrne", "rival", -0.2, 0.0, 0.4, "his grill smoke chases her customers off")], "",
           _bv(M, ("drink_kiosk", "sell the last of the ice", 24.0), ("shade_shelter", "sit down in the pavilion shade")),
           pace=0.4, linger=0.6),
        _c("bv_m_kowalski", "Dean Kowalski", "Surf Rental Stall Owner", M, 1, -1, "cuts corners", T_, FR,
           ("Few words, all of them about money.", "Shrugs instead of answering."),
           "Rents out boards he knows have cracked fins and hopes nobody files a complaint before the season ends.",
           (0.55, 0.55, 0.3, 0.6, 0.35),
           [("bv_g_achebe", "fears", -0.2, 0.5, 0.0, "the lifeguard keeps looking at his boards"),
            ("bv_m_pratt", "ally", 0.3, 0.0, 0.0, "his landlord, who looks the other way")], "",
           _bv(M, ("shade_shelter", "stack the rental boards by the pavilion"), ("shoreline_spot", "drag a board back from the water"),
               ("drink_kiosk", "buy a soda")), pace=0.55, linger=0.45),
        _c("bv_m_nguyen", "Linh Nguyen", "Fruit Cart Vendor", M, 0, 1, "hustling", R_, FR,
           ("Talks fast, apologises, keeps selling.", "Counts change out loud."),
           "Her vendor permit lapsed last week and she flinches every time a patrol officer walks past the cart.",
           (0.35, 0.45, 0.6, 0.7, 0.75),
           [("bv_m_haddad", "ally", 0.5, 0.0, 0.0, "lets her store fruit in his cooler"),
            ("bv_g_okonkwo", "fears", -0.1, 0.6, 0.0, "the sergeant who checks permits")], "",
           _bv(M, ("stall_queue", "sell cut mango by the taco line"), ("corner_shop", "restock limes at the shop"),
               ("home_doorway", "hide the cart at home")), pace=0.68, linger=0.35),
        _c("bv_m_byrne", "Declan Byrne", "Taco Stand Cook", M, 1, 1, "busy and cheerful", W_, MU,
           ("Calls everyone 'chief'.", "Talks over the sizzle of the grill."),
           "Wants to get through the lunch rush and shut the grill before the evening wind blows sand into "
           "everything.", (0.6, 0.45, 0.45, 0.4, 0.65),
           [("bv_g_brandt", "client", 0.3, 0.0, 0.0, "the parking officer he feeds for free"),
            ("bv_m_ferreira", "rival", -0.1, 0.0, 0.3, "the kiosk vendor who complains about his smoke")], "chief",
           _bv(M, ("stall_queue", "work the grill through the lunch rush", 20.0), ("corner_shop", "buy more tortillas")),
           pace=0.6, linger=0.4),
        _c("bv_m_pratt", "Howard Pratt", "Bait and Tackle Shop Owner", M, 2, -1, "landlord's crony", F_, FR,
           ("Polite, formal and never quite answers.", "Refers to tenants by unit number."),
           "Owns half the boardwalk storefronts and is quietly pushing tenants out so he can sell to the developer.",
           (0.4, 0.4, 0.4, 0.75, 0.3),
           [("bv_c_marcus", "rival", -0.4, 0.0, 0.5, "the tenant who owes him two months"),
            ("bv_m_haddad", "rival", -0.2, 0.0, 0.3, "another late tenant")], "",
           _bv(M, ("corner_shop", "collect rent at the corner shop"), ("porch_bench", "look over the houses he wants")),
           pace=0.35, linger=0.55),
        # ----------------------------------------------------------- residents and visitors (civilians)
        _c("bv_c_mabel", "Mabel Hartigan", "Retired Homeowner", C, 1, 1, "nosy neighbour", W_, MU,
           ("Calls everyone 'dear' and asks after their mother.", "Narrates the street like a radio announcer."),
           "Watches the street from her porch every afternoon, then walks slowly to the corner shop for her evening "
           "milk before it closes.", (0.35, 0.3, 0.8, 0.6, 0.85),
           [("bv_m_haddad", "ally", 0.7, 0.0, 0.0, "the shopkeeper who saves her the good milk"),
            ("bv_c_rory", "rival", -0.1, 0.0, 0.3, "that busker playing under her window")], "dear",
           _bv(C, ("porch_bench", "watch the street from her porch", 16.0), ("corner_shop", "buy milk before the shop closes"),
               ("home_doorway", "put the kettle on at home")), pace=0.2, linger=0.85),
        _c("bv_c_ernest", "Ernest Pike", "Retired Widower", C, 1, 1, "creaky", S_, MU,
           ("Dry one-liners delivered very slowly.", "Complains about his knees in passing."),
           "Walks his old terrier down to the water and back every afternoon, a little slower each year.",
           (0.45, 0.4, 0.55, 0.6, 0.8),
           [("bv_c_mabel", "ally", 0.5, 0.0, 0.0, "his neighbour across the street"),
            ("bv_c_wren", "ally", 0.3, 0.0, 0.0, "the dog walker his terrier adores")], "",
           _bv(C, ("shoreline_spot", "let the terrier sniff the waterline"), ("shade_shelter", "rest his knees in the shade"),
               ("home_doorway", "get the dog home for supper")), pace=0.25, linger=0.8),
        _c("bv_c_kayla", "Kayla Brooks", "Night-Shift Nurse", C, 1, 1, "focused", T_, MU,
           ("Two to five words, mid-stride.", "Never stops running to talk."),
           "Squeezing a run along the boardwalk in before her night shift at the clinic.",
           (0.6, 0.45, 0.35, 0.45, 0.6),
           [("bv_g_achebe", "ally", 0.4, 0.0, 0.0, "the lifeguard who waves every evening")], "",
           _bv(C, ("shoreline_spot", "run the waterline", 5.0), ("dock_lookout", "touch the jetty rail and turn back", 4.0),
               ("bus_stop", "catch the bus to the clinic", 8.0)), pace=0.9, linger=0.15),
        _c("bv_c_theo", "Theo Vasquez", "Bike Courier", C, 0, 1, "always late", R_, MU,
           ("Talks while catching his breath.", "Apologises and keeps moving."),
           "Two deliveries behind schedule, and one more late drop-off gets him cut from the delivery roster.",
           (0.55, 0.5, 0.5, 0.35, 0.55),
           [("bv_m_byrne", "client", 0.3, 0.0, 0.0, "picks up taco orders from him")], "",
           _bv(C, ("stall_queue", "grab an order from the taco stand", 6.0), ("corner_shop", "drop a parcel at the shop", 5.0),
               ("bus_stop", "drop a parcel at the bus shelter", 5.0)), pace=0.92, linger=0.12),
        _c("bv_c_delphine", "Delphine Moreau", "Beachgoer", C, 1, 1, "unbothered", S_, MU,
           ("Answers without looking up from her book.", "Sarcastic but not unkind."),
           "Trying to finish a library novel on her beach towel before the clouds roll in; it is due back tomorrow.",
           (0.5, 0.35, 0.6, 0.4, 0.5),
           [("bv_m_ferreira", "ally", 0.3, 0.0, 0.0, "sells her the iced tea she lives on")], "",
           _bv(C, ("shoreline_spot", "finish a chapter on her towel", 26.0), ("drink_kiosk", "buy an iced tea"),
               ("shade_shelter", "read in the shade")), pace=0.35, linger=0.9),
        _c("bv_c_graham", "Graham Whitfield", "Office Commuter", C, 1, 1, "punctual", F_, MU,
           ("Formal, clipped, checks his watch.", "Says 'pardon me' while already walking away."),
           "Has to catch the 5:40 bus or he misses his son's recital again.", (0.45, 0.55, 0.3, 0.6, 0.75),
           [("bv_c_aisha", "ally", 0.3, 0.0, 0.0, "his neighbour; they share school runs")], "",
           _bv(C, ("corner_shop", "buy a coffee on the way", 5.0), ("bus_stop", "catch the 5:40 bus", 10.0)),
           pace=0.86, linger=0.15),
        _c("bv_c_jaden", "Jaden Pruitt", "Shoplifting Teenager", C, 0, -1, "light-fingered", T_, FR,
           ("Mumbles, avoids eye contact.", "Answers questions with 'what?'."),
           "Pocketed a phone charger from the corner shop yesterday and is sure the owner knows.",
           (0.45, 0.6, 0.5, 0.4, 0.4),
           [("bv_m_haddad", "fears", -0.3, 0.5, 0.0, "the shop owner he stole from"),
            ("bv_c_rory", "ally", 0.4, 0.0, 0.0, "the busker who lets him hang around")], "",
           _bv(C, ("drink_kiosk", "hang around the drink kiosk"), ("porch_bench", "sit on a porch step out of sight"),
               ("shoreline_spot", "skim stones at the water")), pace=0.7, linger=0.4),
        _c("bv_c_rory", "Rory Flanagan", "Boardwalk Busker", C, 1, -1, "stubborn", W_, FR,
           ("Calls people 'mate' and hums between sentences.", "Turns every complaint into a song title."),
           "Has two noise complaints this week; a third means losing his pitch by the north steps.",
           (0.55, 0.4, 0.7, 0.35, 0.6),
           [("bv_g_lindqvist", "fears", -0.1, 0.4, 0.0, "the rookie who keeps writing things down"),
            ("bv_c_jaden", "ally", 0.4, 0.0, 0.0, "the kid who passes the hat")], "mate",
           _bv(C, ("drink_kiosk", "play for the kiosk crowd", 22.0), ("shade_shelter", "tune up in the pavilion"),
               ("porch_bench", "rest his voice on a porch step")), pace=0.4, linger=0.75),
        _c("bv_c_wren", "Wren Castillo", "Dog Walker", C, 0, 1, "frazzled", R_, MU,
           ("Talks to the dogs mid-sentence.", "Trails off when a leash tugs."),
           "Walking four client dogs at once and praying none of them spots a seagull.",
           (0.5, 0.45, 0.6, 0.5, 0.7),
           [("bv_c_ernest", "ally", 0.4, 0.0, 0.0, "the old man whose terrier her dogs adore")], "",
           _bv(C, ("shoreline_spot", "let the dogs run the waterline"), ("drink_kiosk", "fill the dog bowl at the kiosk"),
               ("home_doorway", "drop the dogs back home")), pace=0.55, linger=0.6),
        _c("bv_c_marcus", "Marcus Odell", "Laid-off Tenant", C, 1, -1, "dodging", S_, FR,
           ("Dry and tired; jokes about his own luck.", "Changes the subject when money comes up."),
           "Owes Howard Pratt two months of rent and has been dodging him all week.", (0.45, 0.45, 0.45, 0.55, 0.5),
           [("bv_m_pratt", "debtor", -0.5, 0.4, 0.3, "his landlord"), ("bv_m_haddad", "ally", 0.3, 0.0, 0.0,
                                                                         "lets him run a tab")], "",
           _bv(C, ("bus_stop", "check the job board at the bus shelter"), ("corner_shop", "put bread on his tab"),
               ("home_doorway", "lie low at home")), pace=0.45, linger=0.5),
        _c("bv_c_lorraine", "Lorraine Kasprzak", "Homeowner", C, 1, 1, "aggrieved", F_, FR,
           ("Formal and precise, cites the city code.", "Keeps a written list of complaints."),
           "Furious that someone keeps parking across her driveway and convinced it is the taco cook's cousin.",
           (0.6, 0.7, 0.4, 0.6, 0.6),
           [("bv_g_brandt", "rival", -0.4, 0.0, 0.5, "the parking officer who never tickets that car"),
            ("bv_c_mabel", "ally", 0.4, 0.0, 0.0, "her porch-sitting neighbour and witness")], "",
           _bv(C, ("porch_bench", "watch her driveway from the porch"), ("corner_shop", "complain about the parking at the shop"),
               ("home_doorway", "write it all down at home")), pace=0.5, linger=0.4),
        _c("bv_c_benji", "Benji Adler", "Lost Tourist", C, 0, 1, "lost", R_, MU,
           ("Over-explains, then apologises.", "Reads street signs aloud."),
           "First time at the coast, slightly lost, and trying to find the bus back to the station before dark.",
           (0.4, 0.3, 0.75, 0.55, 0.5),
           [("bv_c_delphine", "neutral", 0.0, 0.0, 0.0, "the reader he keeps asking for directions")], "",
           _bv(C, ("drink_kiosk", "ask the kiosk for directions"), ("shoreline_spot", "take photos of the water"),
               ("bus_stop", "find the bus back to the station")), pace=0.4, linger=0.8),
        _c("bv_c_aisha", "Aisha Rahman", "Young Mother", C, 1, 1, "stretched thin", W_, MU,
           ("Warm, distracted; calls people 'love'.", "Counts children under her breath."),
           "Needs to get the twins home for their nap before the meltdown starts.", (0.55, 0.45, 0.45, 0.65, 0.85),
           [("bv_c_graham", "ally", 0.3, 0.0, 0.0, "her neighbour on the school run")], "love",
           _bv(C, ("shade_shelter", "let the twins play in the pavilion shade"), ("drink_kiosk", "buy juice boxes"),
               ("home_doorway", "get the twins home for their nap")), pace=0.5, linger=0.45),
        _c("bv_c_vernon", "Vernon Tate", "Retired Fisherman", C, 1, 1, "patient", T_, MU,
           ("Grunts more than talks.", "Measures everything in fish."),
           "Casts off the end of the jetty every afternoon and hasn't caught anything worth keeping since spring.",
           (0.6, 0.3, 0.45, 0.5, 0.7),
           [("bv_m_pratt", "rival", -0.2, 0.0, 0.3, "sells him overpriced bait")], "",
           _bv(C, ("dock_lookout", "cast off the end of the jetty", 30.0), ("corner_shop", "buy bait and a paper"),
               ("home_doorway", "clean the empty cooler at home")), pace=0.3, linger=0.9),
    ),
    spare_names=("Ruby Kessler", "Lionel Ashford", "Imani Booker", "Frankie Dunleavy", "Orla Grant", "Paloma Quist",
                 "Cyril Hatch", "Talia Brook", "Mitchell Lam", "Greer Oakley"),
    slots=MappingProxyType({"auth": "the patrol", "place": "the north steps", "law": "the dusk closing",
                            "money": "bucks", "curse": "Oh, for crying out loud", "endear": "hon",
                            "post": "the bus stop"}),
    activity_spots=BAYVIEW_SPOTS,
    beat_notes=MappingProxyType({"rain": "a squall blows in off the bay",
                                 "dusk_curfew": "the patrol clears the beach and boardwalk for the dusk closing",
                                 "police_cordon": "the patrol tapes off the north steps",
                                 "strike_march": "hotel workers march along the promenade"}),
    beat_words=MappingProxyType({"rain": "the squall", "dusk_curfew": "the dusk closing",
                                 "police_cordon": "the tape on the north steps", "strike_march": "the march"}),
    spot_nouns=MappingProxyType({"home_doorway": "home", "porch_bench": "the porch", "corner_shop": "the corner shop",
                                 "bus_stop": "the bus stop", "checkpoint_bench": "the patrol kiosk",
                                 "drink_kiosk": "the drink kiosk", "stall_queue": "the taco stand",
                                 "shade_shelter": "the beach pavilion", "shoreline_spot": "the water",
                                 "dock_lookout": "the jetty"}),
)


# ==========================================================================
# WP2.7 everyday slice-of-life micro-worlds (tier="micro"; 8 train + 2 eval_holdout)
# ==========================================================================
#: Fantasy / sci-fi / frontier vocabulary that never belongs in an ordinary modern street.
MICRO_BASE_FORBIDDEN: tuple[str, ...] = (
    "chits", "scrip", "warden", "wardens", "neuro-chip", "airlock", "watch-writ", "curfew bell", "crossbow",
    "sword", "musket", "halberd", "starship", "corpsec", "bio-tag", "creds", "guild", "tavern", "sheriff",
    "blaster", "spaceship", "dungeon", "potion", "sorcery")
#: Full worlds whose canon is set in the same ordinary modern reality as the micro-worlds (their vocabulary
#: is everyday English, so it is never treated as out-of-canon inside a micro-world).
MODERN_FULL_WORLDS: tuple[str, ...] = ("bayview_promenade",)
MICRO_SPOT_TYPES: tuple[str, ...] = ("home_doorway", "porch_bench", "corner_shop", "stall_queue", "checkpoint_bench",
                                     "shade_shelter", "drink_kiosk", "bus_stop")


def _micro_spots(sheltered: Iterable[str], extra: Sequence[ActivitySpot] = (),
                 density: Optional[Mapping[str, float]] = None) -> tuple[ActivitySpot, ...]:
    """Compact 20 x 20 m everyday layout: which activity types are under a roof varies per world."""
    sh = set(sheltered)
    d = {"home_doorway": 0.2, "porch_bench": 0.5, "corner_shop": 0.7, "stall_queue": 0.8, "checkpoint_bench": 0.4,
         "shade_shelter": 0.5, "drink_kiosk": 0.6, "bus_stop": 0.5, **dict(density or {})}
    return (
        _sp("home_doorway_w", "home_doorway", 2.5, 17.5, 3, True, d["home_doorway"]),
        _sp("home_doorway_e", "home_doorway", 17.5, 17.5, 3, True, d["home_doorway"]),
        _sp("porch_bench", "porch_bench", 5.0, 13.0, 2, "porch_bench" in sh, d["porch_bench"]),
        _sp("corner_shop", "corner_shop", 12.5, 15.5, 3, "corner_shop" in sh, d["corner_shop"]),
        _sp("stall_queue", "stall_queue", 10.0, 10.5, 4, "stall_queue" in sh, d["stall_queue"]),
        _sp("checkpoint_bench", "checkpoint_bench", 16.0, 12.0, 2, True, d["checkpoint_bench"], _GUARD_ONLY),
        _sp("shade_shelter", "shade_shelter", 4.0, 7.0, 4, "shade_shelter" in sh, d["shade_shelter"]),
        _sp("drink_kiosk", "drink_kiosk", 13.5, 6.5, 3, "drink_kiosk" in sh, d["drink_kiosk"]),
        _sp("bus_stop", "bus_stop", 17.5, 3.5, 3, "bus_stop" in sh, d["bus_stop"]),
    ) + tuple(extra)


def _micro(world_id: str, title: str, split: str, setting: str, tension: str, laws: tuple[str, str, str],
           facts: tuple[str, str, str], forbidden: Sequence[str], signature: tuple[str, ...],
           factions: Mapping[Archetype, FactionCanon], roster: Sequence[CharacterCard], spare: tuple[str, ...],
           slots: Mapping[str, str], spots: tuple[ActivitySpot, ...], purposes: Mapping[str, tuple[str, ...]],
           beat_notes: Mapping[str, str], beat_words: Mapping[str, str], spot_nouns: Mapping[str, str]) -> WorldCanon:
    """Build one micro-world: authored pace / linger stay; routines are derived from the spot layout."""
    world = WorldCanon(world_id, title, split, setting, tension, laws, facts,
                       tuple(dict.fromkeys(MICRO_BASE_FORBIDDEN + tuple(forbidden))), signature,
                       MappingProxyType(dict(factions)), tuple(roster), spare, MappingProxyType(dict(slots)),
                       tier="micro")
    cards = tuple(replace(c, routine=derive_routine(world_id, c, spots, purposes)) for c in world.roster)
    return replace(world, roster=cards, activity_spots=spots, beat_notes=MappingProxyType(dict(beat_notes)),
                   beat_words=MappingProxyType(dict(beat_words)), spot_nouns=MappingProxyType(dict(spot_nouns)))


# --------------------------------------------------------------------------
# 1. corner_laundromat (train)
# --------------------------------------------------------------------------
LAUNDROMAT = _micro(
    "corner_laundromat", "Corner Laundromat - Late Afternoon Wash", "train",
    "A narrow corner laundromat with two rows of washers, a wall of stacked dryers and a long folding table under "
    "buzzing lights. Regulars from the block drift in with baskets after work. A wash-and-fold counter sits by the "
    "door next to a coin changer that jams.",
    "Dryer four keeps eating coins without heating, so everyone is fighting over the three dryers that work while "
    "the attendant tries to keep the line moving.",
    ("No dyeing or bleach in the front-load washers.", "Unattended loads get pulled out after ten minutes.",
     "Folding table is for folding, not for parking baskets."),
    ("Dryer four has had an out-of-order sign on and off for a month.",
     "The coin changer only takes small bills.", "Wash-and-fold orders are ready next day after noon."),
    ("spellbook",), ("dryer four", "folding table", "coin changer", "wash-and-fold", "lint trap"),
    {G: FactionCanon("Laundromat Attendants", "attendants", "Keep the machines running, mop up, clear abandoned "
                     "loads and settle who had the dryer first.", "Strangers are customers until they start "
                     "hogging machines.", "Wash-and-Fold Counter", ("out of order", "spin cycle", "last wash")),
     M: FactionCanon("Wash-and-Fold Counter", "counter", "Weigh, wash and fold drop-off orders and refill the "
                     "soap and snack machines.", "Strangers are walk-ins; they pay by the pound.",
                     "Laundromat Attendants", ("drop-off order", "by the pound", "soap machine")),
     C: FactionCanon("Block Regulars", "regulars", "Do the week's washing, swap gossip and guard a good dryer.",
                     "Strangers are fine as long as they don't touch your basket.", "Wash-and-Fold Counter",
                     ("quarters", "my basket", "permanent press"))},
    (
        _c("lc_g_marguerite", "Marguerite Okafor", "Head Attendant", G, 2, 1, "tired but fair", T_, MU,
           ("Answers in four or five words.", "Points at things instead of explaining them."),
           "Her feet ache from a double shift and she wants the floor mopped before the evening rush.",
           (0.6, 0.7, 0.3, 0.5, 0.7),
           [("lc_m_ruben", "coworker", 0.2, 0.0, 0.4, "leaves the folding table a mess every shift"),
            ("lc_g_desmond", "mentor", 0.5, 0.0, 0.1, "the new kid she is training")], pace=0.55, linger=0.3),
        _c("lc_g_desmond", "Desmond Pike", "Weekend Attendant", G, 0, 1, "new and eager", R_, MU,
           ("Starts sentences twice.", "Says 'um, so' when he is unsure."),
           "First week on the job and he still can't clear the coin jam in dryer four.",
           (0.45, 0.3, 0.7, 0.6, 0.8),
           [("lc_g_marguerite", "mentor", 0.7, 0.2, 0.0, "his boss; he wants her to stop sighing at him")],
           pace=0.75, linger=0.35),
        _c("lc_g_otis", "Cletus Brightwater", "Evening Attendant", G, 1, -1, "looks the other way", S_, FR,
           ("Deadpan, never raises his voice.", "Shrugs off complaints with a joke."),
           "Lets a friend run free loads after closing and hopes the owner never checks the coin count.",
           (0.5, 0.4, 0.35, 0.65, 0.4),
           [("lc_c_feliks", "friend", 0.6, 0.0, 0.0, "runs free loads for him after hours"),
            ("lc_m_hyejin", "boss", 0.0, 0.4, 0.2, "the owner; she counts the coins")], pace=0.35, linger=0.55),
        _c("lc_m_ruben", "Ruben Alvarado", "Wash-and-Fold Clerk", M, 1, -1, "cuts corners", S_, FR,
           ("Sarcastic about every order.", "Answers a question with a sigh first."),
           "He has been skipping the second rinse on big orders to leave early, and a regular is starting to notice.",
           (0.4, 0.55, 0.35, 0.6, 0.35),
           [("lc_c_noreen", "suspects", -0.2, 0.3, 0.1, "she keeps sniffing her sheets at the counter"),
            ("lc_g_marguerite", "rival", -0.3, 0.1, 0.4, "always on his case about the table")],
           pace=0.5, linger=0.3),
        _c("lc_m_hyejin", "Hye-jin Bae", "Owner", M, 2, 1, "tight with money", F_, FR,
           ("Polite, full sentences, a little stiff.", "Talks about the rules and the posted prices."),
           "She keeps putting off paying the repair man for dryer four and hopes nobody complains to the landlord.",
           (0.55, 0.5, 0.4, 0.75, 0.65),
           [("lc_g_otis", "suspects", -0.2, 0.0, 0.3, "the coin count is short on his nights")],
           pace=0.6, linger=0.4),
        _c("lc_m_tobias", "Tobias Grell", "Snack Machine Restocker", M, 1, 1, "easygoing", W_, MU,
           ("Chatty, calls people 'boss'.", "Talks while he works and loses his place."),
           "Wants to finish his route and get home before his kid's game starts at six.",
           (0.5, 0.3, 0.55, 0.4, 0.7),
           [("lc_c_jamal", "friend", 0.5, 0.0, 0.0, "they talk ball every Tuesday")], "boss", pace=0.7, linger=0.25),
        _c("lc_c_noreen", "Noreen Vasquez", "Retired Seamstress", C, 1, 1, "lonely regular", W_, MU,
           ("Warm, calls people 'sweetie'.", "Drifts into small stories about the old days."),
           "She comes every Tuesday for the company more than the washing; her apartment is too quiet now.",
           (0.4, 0.25, 0.6, 0.55, 0.8),
           [("lc_c_beatriz", "friend", 0.6, 0.0, 0.0, "holds the baby while Beatriz folds"),
            ("lc_m_ruben", "suspects", -0.1, 0.0, 0.3, "her sheets came back smelling off")], "sweetie",
           pace=0.18, linger=0.9),
        _c("lc_c_jamal", "Jamal Whitaker", "Night-Shift Nurse", C, 1, 1, "running on empty", T_, MU,
           ("Short answers, no small talk.", "Checks the clock out loud."),
           "Needs his scrubs dry before his shift at seven, and dryer four just ate his last quarters.",
           (0.6, 0.65, 0.3, 0.45, 0.6),
           [("lc_m_tobias", "friend", 0.4, 0.0, 0.0, "the snack guy he talks ball with"),
            ("lc_g_marguerite", "ally", 0.3, 0.0, 0.0, "she saves him a dryer sometimes")], pace=0.85, linger=0.15),
        _c("lc_c_kirsten", "Kirsten Moll", "College Student", C, 0, 1, "frazzled", R_, MU,
           ("Rambles, then cuts herself off.", "Uses 'like' and 'honestly' a lot."),
           "Has a paper due at midnight and is trying to type between loads on a dying laptop.",
           (0.35, 0.45, 0.65, 0.6, 0.5),
           [("lc_c_noreen", "neighbor", 0.4, 0.0, 0.0, "the lady from the second floor who feeds her")],
           pace=0.65, linger=0.45),
        _c("lc_c_feliks", "Feliks Duda", "Handyman", C, 1, -1, "all talk", S_, FR,
           ("Dry jokes, never a straight answer.", "Changes the subject to the weather or sports."),
           "He promised the owner he'd fix dryer four for cash and still hasn't shown up with the part.",
           (0.5, 0.35, 0.3, 0.55, 0.35),
           [("lc_m_hyejin", "owes", -0.1, 0.4, 0.0, "took her deposit for the dryer part"),
            ("lc_g_otis", "friend", 0.6, 0.0, 0.0, "gets free loads after hours")], pace=0.4, linger=0.6),
        _c("lc_c_beatriz", "Beatriz Lomeli", "Young Mother", C, 1, 1, "stretched thin", W_, MU,
           ("Warm but distracted, calls people 'hon'.", "Talks to the toddler mid-sentence."),
           "She is hauling three baskets with a toddler on her hip and wants a folding spot before they all go.",
           (0.55, 0.5, 0.4, 0.6, 0.85),
           [("lc_c_noreen", "friend", 0.6, 0.0, 0.0, "the older lady who helps with the baby")], "hon",
           pace=0.6, linger=0.4),
    ),
    ("Gloria Pennant", "Raymond Ucello", "Shanice Abbot", "Ferdinand Fitch", "Dolores Kemp", "Vic Santangelo",
     "Mercy Adebayo", "Hal Rosenthal", "Trudy Gallo", "Benito Cruz"),
    {"auth": "the attendant", "place": "dryer four", "law": "the ten-minute rule", "money": "quarters",
     "curse": "Oh, come on", "endear": "hon", "post": "the folding table"},
    _micro_spots(("porch_bench", "corner_shop", "stall_queue", "shade_shelter", "drink_kiosk")),
    {"home_doorway": ("haul the clean baskets back upstairs", "drop the wet towels at home first"),
     "porch_bench": ("sit on the plastic chairs by the window", "wait out the rinse on the chairs"),
     "corner_shop": ("buy a small box of detergent at the counter", "ask about a drop-off order"),
     "stall_queue": ("wait for a working dryer", "line up for the coin changer"),
     "checkpoint_bench": ("check the machines from the attendant stool", "log the broken machines"),
     "shade_shelter": ("fold towels at the long table", "sort darks from whites by the back wall"),
     "drink_kiosk": ("grab a soda from the snack machine", "get a bag of chips from the machine"),
     "bus_stop": ("catch the crosstown bus outside", "wait at the stop out front")},
    {"rain": "a downpour sends people in off the sidewalk", "dusk_curfew": "the attendant calls last wash",
     "police_cordon": "the city tapes off the sidewalk for a gas leak next door",
     "strike_march": "a tenants' rally marches past the front window"},
    {"rain": "the downpour", "dusk_curfew": "last wash", "police_cordon": "the gas-leak tape",
     "strike_march": "the rally outside"},
    {"home_doorway": "home", "porch_bench": "the window chairs", "corner_shop": "the drop-off counter",
     "stall_queue": "the dryer line", "checkpoint_bench": "the attendant stool", "shade_shelter": "the folding table",
     "drink_kiosk": "the snack machine", "bus_stop": "the bus stop out front"},
)

# --------------------------------------------------------------------------
# 2. rainy_bus_stop (train)
# --------------------------------------------------------------------------
BUS_STOP = _micro(
    "rainy_bus_stop", "Rainy Bus Stop - Route 14 Delay", "train",
    "A busy corner stop on a wide avenue, with a glass shelter too small for the crowd and a newsstand under a "
    "striped awning. A light drizzle has not let up since lunch. Commuters stand shoulder to shoulder watching the "
    "arrival board.",
    "The Route 14 bus is running forty minutes late, and tired commuters are snapping at each other over shelter "
    "space and who was here first.",
    ("Line up along the curb, not in the bike lane.", "No smoking inside the bus shelter.",
     "Fares are paid by card or exact change only."),
    ("The arrival board has said 'delayed' for most of the afternoon.",
     "The newsstand sells umbrellas when it rains, at double the price.",
     "The transit supervisor checks the stop every half hour."),
    ("teleporter",), ("Route 14", "arrival board", "newsstand", "bus shelter", "exact change"),
    {G: FactionCanon("Transit Staff", "transit", "Keep the stop orderly, update riders on delays and keep the "
                     "curb clear for the bus.", "Strangers are riders; most just want to know when the bus comes.",
                     "Newsstand", ("supervisor", "detour", "next bus")),
     M: FactionCanon("Newsstand", "newsstand", "Sell papers, gum, coffee and rainy-day umbrellas under the "
                     "awning.", "Strangers are customers or people blocking the awning.", "Transit Staff",
                     ("umbrella", "lottery ticket", "the awning")),
     C: FactionCanon("Commuters", "commuters", "Get to work, get home, keep dry and keep your place in line.",
                     "Strangers are fine unless they cut the line.", "Transit Staff",
                     ("transit card", "my transfer", "rush hour"))},
    (
        _c("rb_g_lavonne", "Lavonne Pritchard", "Transit Supervisor", G, 2, 1, "by-the-book", F_, MU,
           ("Full sentences, polite but firm.", "Quotes the schedule and the detour notice."),
           "Her radio has been silent for an hour and she has no real answer for anybody about the bus.",
           (0.65, 0.55, 0.35, 0.6, 0.8),
           [("rb_g_cormac", "boss", 0.4, 0.0, 0.2, "her part-timer who keeps vanishing for coffee")],
           pace=0.55, linger=0.4),
        _c("rb_g_cormac", "Cormac Doyle", "Part-Time Stop Monitor", G, 0, -1, "slacker", S_, MU,
           ("Deadpan, makes a joke out of the delay.", "Never gives a straight time estimate."),
           "He'd rather be inside the coffee shop and keeps hoping his shift ends before the crowd gets ugly.",
           (0.4, 0.35, 0.45, 0.55, 0.4),
           [("rb_m_soraya", "friend", 0.5, 0.0, 0.0, "slips him free coffee"),
            ("rb_g_lavonne", "boss", 0.0, 0.4, 0.2, "his supervisor; she notices when he's gone")],
           pace=0.3, linger=0.65),
        _c("rb_m_soraya", "Soraya Haddad", "Newsstand Owner", M, 2, 1, "sharp but kind", W_, MU,
           ("Calls everyone 'dear'.", "Talks fast about prices and the weather."),
           "Rainy days are her best sales, and she wants to sell every umbrella before the bus finally comes.",
           (0.55, 0.4, 0.5, 0.45, 0.7),
           [("rb_g_cormac", "friend", 0.5, 0.0, 0.0, "she gives him coffee to keep the curb clear"),
            ("rb_m_ferris", "rival", -0.2, 0.0, 0.3, "the coffee cart guy undercutting her")], "dear",
           pace=0.6, linger=0.35),
        _c("rb_m_dashiell", "Dashiell Ortiz", "Newsstand Helper", M, 0, -1, "shortchanges", R_, FR,
           ("Nervous, talks too fast.", "Says 'uh, yeah' before every answer."),
           "He's been shortchanging rushed commuters a dollar at a time and is terrified Soraya will count the till.",
           (0.3, 0.45, 0.4, 0.7, 0.35),
           [("rb_m_soraya", "boss", 0.3, 0.5, 0.0, "his aunt; she would fire him")], pace=0.7, linger=0.25),
        _c("rb_m_ferris", "Ferris Quill", "Coffee Cart Vendor", M, 1, 1, "tired hustler", T_, MU,
           ("Three-word answers.", "Names a price before anything else."),
           "The rain is killing his foot traffic and he still owes rent on the cart.",
           (0.5, 0.5, 0.3, 0.5, 0.55),
           [("rb_m_soraya", "rival", -0.2, 0.0, 0.3, "she started selling coffee too")], pace=0.45, linger=0.3),
        _c("rb_c_wendell", "Wendell Ames", "Retired Postman", C, 1, 1, "patient", W_, MU,
           ("Slow, friendly, calls people 'friend'.", "Remembers when the bus ran on time."),
           "Rides to the clinic every Thursday and doesn't mind the wait as long as he gets a seat.",
           (0.45, 0.2, 0.55, 0.5, 0.75),
           [("rb_c_priyanka", "neighbor", 0.4, 0.0, 0.0, "she gives up her seat for him")], "friend",
           pace=0.15, linger=0.85),
        _c("rb_c_priyanka", "Priyanka Menon", "Office Temp", C, 1, 1, "running late", R_, MU,
           ("Over-explains, then apologizes for it.", "Checks her phone mid-sentence."),
           "She is going to be late for the second day of a new temp job and can't afford to lose it.",
           (0.4, 0.6, 0.45, 0.65, 0.6),
           [("rb_c_wendell", "neighbor", 0.4, 0.0, 0.0, "the kind old man from her building"),
            ("rb_c_thaddeus", "rival", -0.3, 0.0, 0.4, "the man who keeps cutting the line")],
           pace=0.9, linger=0.15),
        _c("rb_c_thaddeus", "Thaddeus Kline", "Construction Worker", C, 1, -1, "short fuse", T_, FR,
           ("Blunt, no softeners.", "Grumbles about the city."),
           "He cut in line twice this week and knows half the shelter remembers his face.",
           (0.7, 0.75, 0.25, 0.3, 0.4),
           [("rb_c_priyanka", "rival", -0.3, 0.0, 0.4, "she called him out for cutting in")], pace=0.65, linger=0.2),
        _c("rb_c_marisela", "Marisela Huerta", "Home Health Aide", C, 1, 1, "steady", F_, MU,
           ("Speaks carefully and politely.", "Uses 'please' and 'thank you' even when annoyed."),
           "Her client is waiting for his medicine, and she's holding the bag under her coat to keep it dry.",
           (0.55, 0.35, 0.4, 0.65, 0.8),
           [("rb_m_soraya", "friend", 0.4, 0.0, 0.0, "lets her stand under the awning")], pace=0.6, linger=0.3),
        _c("rb_c_jonah", "Jonah Petrakis", "High School Kid", C, 0, -1, "mouthy", S_, MU,
           ("Sarcastic, short, says 'bro'.", "Mocks the delay out loud."),
           "Skipping last period and hoping nobody from school sees him at the stop.",
           (0.5, 0.45, 0.6, 0.3, 0.3),
           [("rb_c_thaddeus", "rival", -0.2, 0.2, 0.3, "the big guy who shoved past him yesterday")],
           pace=0.75, linger=0.5),
    ),
    ("Ellery Voss", "Nadine Corbett", "Ruthanne Sills", "Anselm Varga", "Minerva Taft", "Augie Ferraro",
     "Coretta Bloom", "Stanislaw Mroz", "Tilly Okonedo", "Barrett Hume"),
    {"auth": "the supervisor", "place": "the shelter", "law": "the line", "money": "exact change",
     "curse": "Oh, for Pete's sake", "endear": "dear", "post": "the newsstand"},
    _micro_spots(("bus_stop", "corner_shop", "shade_shelter")),
    {"home_doorway": ("give up and walk home", "duck back into the apartment lobby"),
     "porch_bench": ("sit on the dry end of the bench", "rest on the low wall by the stop"),
     "corner_shop": ("buy an umbrella at the newsstand", "pick up the evening paper"),
     "stall_queue": ("hold a spot near the curb", "wait at the front of the line"),
     "checkpoint_bench": ("check the radio at the supervisor post", "write up the delay report"),
     "shade_shelter": ("squeeze under the awning", "stand out of the drizzle by the wall"),
     "drink_kiosk": ("get a coffee from the cart", "buy a hot tea from the cart"),
     "bus_stop": ("watch for the Route 14 headlights", "check the arrival board again")},
    {"rain": "the drizzle turns into a hard rain", "dusk_curfew": "the evening rush thins out as the light goes",
     "police_cordon": "a fender-bender has the right lane coned off", "strike_march": "a crowd from the rally "
     "spills onto the sidewalk"},
    {"rain": "the hard rain", "dusk_curfew": "the end of the rush", "police_cordon": "the cones in the lane",
     "strike_march": "the rally crowd"},
    {"home_doorway": "home", "porch_bench": "the bench", "corner_shop": "the newsstand", "stall_queue": "the line",
     "checkpoint_bench": "the supervisor post", "shade_shelter": "the awning", "drink_kiosk": "the coffee cart",
     "bus_stop": "the shelter"},
)

# --------------------------------------------------------------------------
# 3. late_night_diner (train)
# --------------------------------------------------------------------------
DINER = _micro(
    "late_night_diner", "Late-Night Diner - Two A.M. Counter", "train",
    "An all-night diner with a long counter, red vinyl booths and a grill you can see from the stools. After two in "
    "the morning it fills with cab drivers, night workers and people who don't want to go home yet. The coffee is "
    "bottomless and the pie case is half empty.",
    "One cook and one waitress are covering the whole night shift, and a loud booth of regulars keeps sending food "
    "back while the counter waits.",
    ("Pay at the register before you leave.", "No sleeping in the booths.", "Bathroom is for customers only."),
    ("The kitchen stops making pancakes at three.", "Refills are free; to-go cups are not.",
     "The manager only comes in on weekends."),
    ("cauldron",), ("pie case", "the grill", "bottomless coffee", "the register", "corner booth"),
    {G: FactionCanon("Night Manager and Bouncer", "night staff", "Keep the peace, keep the register honest and "
                     "throw out anyone who starts trouble.", "Strangers are paying customers until they get "
                     "loud.", "Kitchen and Floor", ("the register", "cut off", "last call for food")),
     M: FactionCanon("Kitchen and Floor", "kitchen", "Cook, serve, refill coffee and turn the booths over.",
                     "Strangers are tables; good tippers get faster refills.", "Night Manager and Bouncer",
                     ("order up", "eighty-six", "the special")),
     C: FactionCanon("Night Owls", "regulars", "Eat, sit, talk and kill time until the shift or the night ends.",
                     "Strangers get a nod; nosy ones get the cold shoulder.", "Kitchen and Floor",
                     ("my usual", "the counter", "a warm-up"))},
    (
        _c("ld_g_augustin", "Augustin Rourke", "Night Manager", G, 2, 1, "worn-out but steady", T_, MU,
           ("Short, flat sentences.", "Rubs his eyes and says 'look'."),
           "He's been up since noon covering a sick day and just wants the register to balance by six.",
           (0.65, 0.6, 0.3, 0.55, 0.75),
           [("ld_m_delphina", "coworker", 0.6, 0.0, 0.0, "the waitress who keeps the place running"),
            ("ld_c_vito", "rival", -0.3, 0.0, 0.4, "the loud regular who never tips")], pace=0.45, linger=0.35),
        _c("ld_g_bronwyn", "Bronwyn Teague", "Door and Register", G, 1, -1, "skims the tips", S_, FR,
           ("Dry, sarcastic remarks.", "Never says please."),
           "She has been pocketing a little from the tip jar and hopes nobody does the count tonight.",
           (0.5, 0.5, 0.4, 0.6, 0.35),
           [("ld_g_augustin", "boss", 0.1, 0.5, 0.1, "the manager might count the jar"),
            ("ld_m_delphina", "rival", -0.2, 0.2, 0.3, "the waitress whose tips she skims")], pace=0.4, linger=0.45),
        _c("ld_m_delphina", "Delphina Muir", "Night Waitress", M, 1, 1, "tough and warm", W_, MU,
           ("Calls everyone 'honey'.", "Talks while pouring and walks off mid-sentence."),
           "Her feet are killing her and she's counting tips toward her daughter's braces.",
           (0.6, 0.45, 0.45, 0.4, 0.8),
           [("ld_m_ignatz", "coworker", 0.5, 0.0, 0.1, "the cook; they cover for each other"),
            ("ld_c_hollis", "friend", 0.5, 0.0, 0.0, "the cabbie who always sits at her counter"),
            ("ld_c_vito", "rival", -0.3, 0.0, 0.4, "the loud regular who stiffs her on tips")], "honey",
           pace=0.7, linger=0.25),
        _c("ld_m_ignatz", "Ignatz Polk", "Line Cook", M, 1, 1, "grumpy", T_, MU,
           ("Barks two or three words.", "Calls orders, never people."),
           "Burned his wrist on the grill an hour ago and won't stop to wrap it until the tickets clear.",
           (0.6, 0.7, 0.25, 0.4, 0.65),
           [("ld_m_delphina", "coworker", 0.5, 0.0, 0.0, "the only person who doesn't rush him")],
           pace=0.6, linger=0.2),
        _c("ld_m_ozzie", "Ozzie Castellanos", "Busboy", M, 0, 1, "eager kid", R_, MU,
           ("Rambles nervously, says 'sorry' a lot.", "Talks about his band."),
           "Saving up for a used car, and he wants to ask the manager for more hours without sounding desperate.",
           (0.4, 0.3, 0.65, 0.55, 0.7),
           [("ld_g_augustin", "boss", 0.5, 0.2, 0.0, "the manager he wants more hours from")],
           pace=0.8, linger=0.35),
        _c("ld_c_hollis", "Haroon Banerjee", "Cab Driver", C, 1, 1, "night regular", W_, MU,
           ("Easygoing, calls people 'chief'.", "Tells short stories about fares."),
           "On his one break of the night and wants his eggs before dispatch calls him back out.",
           (0.55, 0.3, 0.55, 0.45, 0.7),
           [("ld_m_delphina", "friend", 0.6, 0.0, 0.0, "his favorite waitress; he tips her well")], "chief",
           pace=0.4, linger=0.6),
        _c("ld_c_vito", "Vito Brancati", "Loud Regular", C, 1, -1, "pushy", S_, FR,
           ("Sarcastic and loud.", "Complains about the food to get it free."),
           "Owes the diner for three unpaid tabs and keeps acting like a big shot so nobody brings it up.",
           (0.6, 0.65, 0.3, 0.3, 0.4),
           [("ld_g_augustin", "rival", -0.4, 0.1, 0.5, "the manager keeps mentioning his tab")],
           pace=0.35, linger=0.7),
        _c("ld_c_temperance", "Temperance Oduya", "Nursing Student", C, 0, 1, "quiet studier", F_, MU,
           ("Polite, careful sentences.", "Says 'excuse me' before anything."),
           "She studies here because her apartment has no heat, and she has an exam at eight.",
           (0.35, 0.3, 0.6, 0.7, 0.6),
           [("ld_m_delphina", "friend", 0.4, 0.0, 0.0, "keeps her coffee topped up")], pace=0.5, linger=0.7),
        _c("ld_c_ludmila", "Ludmila Sorensen", "Hotel Night Clerk", C, 1, 1, "dry wit", S_, MU,
           ("Deadpan understatement.", "Answers questions with a raised eyebrow."),
           "On her lunch break at three in the morning and wants twenty minutes without anyone talking to her.",
           (0.5, 0.45, 0.35, 0.5, 0.55),
           [("ld_c_hollis", "friend", 0.3, 0.0, 0.0, "the cabbie who drives her home sometimes")],
           pace=0.5, linger=0.4),
        _c("ld_c_garrick", "Garrick Hume", "Sad Sack", C, 1, -1, "avoids home", R_, FR,
           ("Mumbles and trails off.", "Starts stories he doesn't finish."),
           "He had a fight with his wife and is nursing one coffee so he doesn't have to go home.",
           (0.3, 0.4, 0.4, 0.6, 0.5),
           [("ld_c_vito", "friend", 0.2, 0.0, 0.1, "the only guy who still listens to him")], pace=0.2, linger=0.85),
    ),
    ("Marigold Fry", "Eugene Batts", "Corinne Laval", "Sterling Gaunt", "Opal Dresner", "Mickey Lantz",
     "Henrietta Bell", "Casimir Wojcik", "Dulcie Mayhew", "Rocco Vance"),
    {"auth": "the manager", "place": "the corner booth", "law": "pay at the register", "money": "cash",
     "curse": "Oh, come on now", "endear": "honey", "post": "the counter"},
    _micro_spots(("porch_bench", "corner_shop", "stall_queue", "shade_shelter", "drink_kiosk")),
    {"home_doorway": ("drive home before sunrise", "head back to the apartment"),
     "porch_bench": ("take a stool at the far end", "sit in the window booth"),
     "corner_shop": ("pay the check at the register", "grab mints by the register"),
     "stall_queue": ("wait for a booth to open up", "stand by the pickup window"),
     "checkpoint_bench": ("count the drawer at the register", "keep an eye on the door"),
     "shade_shelter": ("take a break in the back hallway", "step into the back for a minute"),
     "drink_kiosk": ("get a coffee refill", "get a to-go cup of coffee"),
     "bus_stop": ("catch the night bus on the corner", "wait for the owl bus outside")},
    {"rain": "rain hammers the front windows", "dusk_curfew": "the kitchen calls last orders for pancakes",
     "police_cordon": "a tow truck blocks the parking lot", "strike_march": "a bar crowd pours in all at once"},
    {"rain": "the rain", "dusk_curfew": "last pancake orders", "police_cordon": "the tow truck",
     "strike_march": "the bar crowd"},
    {"home_doorway": "home", "porch_bench": "the counter stools", "corner_shop": "the register",
     "stall_queue": "the wait by the door", "checkpoint_bench": "the host stand", "shade_shelter": "the back hallway",
     "drink_kiosk": "the coffee station", "bus_stop": "the corner stop"},
)

# --------------------------------------------------------------------------
# 4. clinic_waiting_room (train)
# --------------------------------------------------------------------------
CLINIC = _micro(
    "clinic_waiting_room", "Walk-In Clinic - Forty-Five Minute Wait", "train",
    "A walk-in urgent care with rows of plastic chairs, a muted TV and a sign-in window behind glass. People with "
    "sprains, coughs and fevers wait their turn while the receptionist calls names. A coffee machine in the corner "
    "is out of cups.",
    "The wait is up to forty-five minutes and climbing, and patients keep asking the front desk why someone who came "
    "in later got called first.",
    ("Sign in at the window before you sit down.", "Masks on if you are coughing.",
     "No cell phone calls in the waiting area."),
    ("Patients are seen by how sick they are, not by arrival time.", "The clinic closes its doors at nine.",
     "Only one adult can come back with each patient."),
    ("elixir",), ("sign-in window", "wait time", "front desk", "triage nurse", "insurance card"),
    {G: FactionCanon("Front Desk and Security", "front desk", "Sign patients in, keep order in the waiting room "
                     "and stop people wandering into the back.", "Strangers are patients or visitors; everyone "
                     "signs in.", "Waiting Patients", ("sign-in sheet", "next available", "triage")),
     M: FactionCanon("Clinic Staff", "staff", "Take vitals, see patients, run the billing window and keep the "
                     "coffee and snack corner stocked.", "Strangers are patients with a copay.",
                     "Front Desk and Security", ("copay", "vitals", "exam room")),
     C: FactionCanon("Waiting Patients", "patients", "Wait, worry, complain about the wait and listen for your "
                     "name.", "Strangers are probably sick; keep a seat between you.", "Front Desk and Security",
                     ("my name", "the wait", "my appointment"))},
    (
        _c("cw_g_rhonda", "Rhonda Feeney", "Receptionist", G, 2, 1, "seen it all", T_, MU,
           ("Talks through the glass in short phrases.", "Repeats 'have a seat' a lot."),
           "Her lunch is still sitting in the fridge from noon and the phones won't stop.",
           (0.6, 0.65, 0.3, 0.55, 0.75),
           [("cw_g_kofi", "coworker", 0.5, 0.0, 0.0, "the guard who backs her up"),
            ("cw_c_lyle", "rival", -0.3, 0.0, 0.4, "the guy who yells at her window every visit")],
           pace=0.5, linger=0.3),
        _c("cw_g_kofi", "Kofi Mensah", "Security Guard", G, 1, 1, "calm presence", F_, MU,
           ("Speaks slowly and politely.", "Says 'sir' and 'ma'am'."),
           "Working a second job to pay for his mother's care, and he's been on his feet for eleven hours.",
           (0.7, 0.3, 0.4, 0.55, 0.85),
           [("cw_g_rhonda", "coworker", 0.5, 0.0, 0.0, "he steps in when someone yells at her")],
           pace=0.4, linger=0.45),
        _c("cw_m_annelise", "Annelise Brandt", "Triage Nurse", M, 2, 1, "brisk", T_, MU,
           ("Fast and clipped.", "Calls patients by last name."),
           "She's covering two rooms because a coworker called out, and she hasn't sat down in three hours.",
           (0.65, 0.55, 0.35, 0.6, 0.7),
           [("cw_m_percy", "coworker", 0.2, 0.0, 0.3, "the billing guy who slows everything down")],
           pace=0.85, linger=0.15),
        _c("cw_m_percy", "Percival Okoro", "Billing Clerk", M, 1, -1, "rule-hider", F_, FR,
           ("Formal, quotes policy.", "Never gives a straight yes."),
           "He double-billed a patient last month and is praying the complaint letter doesn't reach his manager.",
           (0.35, 0.45, 0.3, 0.8, 0.45),
           [("cw_c_lyle", "fears", -0.2, 0.5, 0.0, "the man who keeps threatening to complain")],
           pace=0.45, linger=0.35),
        _c("cw_m_yesenia", "Yesenia Barrios", "Medical Assistant", M, 0, 1, "chatty", W_, MU,
           ("Friendly, calls people 'mija' or 'hon'.", "Hums while she works."),
           "It's her birthday and she's hoping to sneak out ten minutes early for dinner with her sister.",
           (0.5, 0.25, 0.55, 0.45, 0.75),
           [("cw_m_annelise", "coworker", 0.5, 0.0, 0.0, "the nurse she covers for"),
            ("cw_c_lyle", "rival", -0.2, 0.0, 0.3, "the father who yelled at her yesterday")], "hon",
           pace=0.65, linger=0.35),
        _c("cw_c_lyle", "Lyle Hargreave", "Angry Father", C, 1, -1, "hothead", T_, FR,
           ("Blunt and loud.", "Demands, doesn't ask."),
           "His son's wrist is swelling and he's sure the clinic is ignoring them because his insurance lapsed.",
           (0.75, 0.8, 0.3, 0.3, 0.8),
           [("cw_g_rhonda", "rival", -0.4, 0.0, 0.5, "the receptionist who keeps saying 'have a seat'")],
           pace=0.7, linger=0.2),
        _c("cw_c_edwina", "Edwina Plum", "Retired Teacher", C, 1, 1, "patient", W_, MU,
           ("Kind, chatty, calls people 'dear'.", "Asks people about their families."),
           "Here for a blood pressure check and quietly hoping the doctor won't change her pills again.",
           (0.45, 0.2, 0.6, 0.55, 0.7),
           [("cw_c_marcelo", "friend", 0.4, 0.0, 0.0, "the young man she's been chatting with")], "dear",
           pace=0.15, linger=0.9),
        _c("cw_c_marcelo", "Marcelo Fuentes", "Delivery Driver", C, 1, 1, "antsy", R_, MU,
           ("Fidgety, talks in bursts.", "Keeps checking his phone and saying 'man'."),
           "Sprained his ankle on a delivery and every minute here is a missed drop and a smaller paycheck.",
           (0.5, 0.55, 0.4, 0.5, 0.55),
           [("cw_c_edwina", "friend", 0.4, 0.0, 0.0, "the nice lady who keeps talking to him")],
           pace=0.5, linger=0.3),
        _c("cw_c_sunniva", "Sunniva Ek", "Graduate Student", C, 0, 1, "dry humor", S_, MU,
           ("Sarcastic about the wait.", "Mutters jokes to herself."),
           "She's pretty sure it's just a cold but needs a doctor's note to skip her lab shift.",
           (0.45, 0.4, 0.55, 0.5, 0.45),
           [("cw_c_marcelo", "neighbor", 0.2, 0.0, 0.0, "sitting next to her, fidgeting")], pace=0.55, linger=0.5),
        _c("cw_c_dorian2", "Rupert Kowalczyk", "Retired Mechanic", C, 1, -1, "queue-jumper", S_, FR,
           ("Grumbles and side-eyes people.", "Makes snide remarks about the TV."),
           "He lied on the sign-in sheet about chest pain to get seen faster and is nervous someone will check.",
           (0.5, 0.5, 0.3, 0.6, 0.3),
           [("cw_m_annelise", "fears", -0.1, 0.5, 0.0, "the nurse who keeps looking at his chart")],
           pace=0.25, linger=0.6),
    ),
    ("Philippa Gorse", "Ambrose Nakamura", "Juniper Hale", "Evander Achterberg", "Florence Iyer", "Gilbert Mabry",
     "Constance Wray", "Leander Price", "Mavis Odom", "Emeric Toth"),
    {"auth": "the front desk", "place": "the sign-in window", "law": "the sign-in sheet", "money": "the copay",
     "curse": "Oh, for crying out loud", "endear": "dear", "post": "the waiting room"},
    _micro_spots(("porch_bench", "corner_shop", "stall_queue", "shade_shelter", "drink_kiosk")),
    {"home_doorway": ("go home and lie down", "get back to the car in the lot"),
     "porch_bench": ("sit in the chairs by the TV", "rest in the row by the window"),
     "corner_shop": ("pay the copay at the billing window", "drop off forms at billing"),
     "stall_queue": ("wait in line at the sign-in window", "stand by the window to ask about the wait"),
     "checkpoint_bench": ("watch the door from the guard chair", "check the sign-in list"),
     "shade_shelter": ("stand in the quiet hallway", "lean by the restroom hallway"),
     "drink_kiosk": ("get water from the cooler", "try the coffee machine again"),
     "bus_stop": ("wait for the bus out front", "catch the bus to the pharmacy")},
    {"rain": "rain blows in every time the door opens", "dusk_curfew": "the front desk stops taking walk-ins "
     "for the night", "police_cordon": "an ambulance blocks the front entrance", "strike_march": "a school "
     "group comes in all at once for checkups"},
    {"rain": "the rain", "dusk_curfew": "no more walk-ins", "police_cordon": "the ambulance out front",
     "strike_march": "the school group"},
    {"home_doorway": "home", "porch_bench": "the chairs", "corner_shop": "the billing window",
     "stall_queue": "the sign-in window", "checkpoint_bench": "the guard chair", "shade_shelter": "the hallway",
     "drink_kiosk": "the water cooler", "bus_stop": "the bus stop"},
)

# --------------------------------------------------------------------------
# 5. hardware_store (train)
# --------------------------------------------------------------------------
HARDWARE = _micro(
    "hardware_store", "Neighborhood Hardware - Saturday Morning", "train",
    "A cramped family hardware store with narrow aisles of screws, pipe fittings and garden hoses, and a paint "
    "counter in the back with a shaker that rattles the shelves. Weekend fixers crowd the key machine and the "
    "register. Out back a loading door opens onto the alley.",
    "A delivery truck is blocking the loading door, so the lumber order is stuck, and the owner is short-tempered "
    "with everyone asking where things are.",
    ("Keys are cut only with a receipt or ID.", "No returns on mixed paint.", "Kids stay out of the back room."),
    ("The paint shaker is slow and there is always a wait.", "Saturday mornings are the busiest time of the week.",
     "The owner's father opened the store forty years ago."),
    ("enchanted",), ("paint counter", "key machine", "loading door", "aisle seven", "the shaker"),
    {G: FactionCanon("Floor Staff", "floor staff", "Watch the aisles, stop shoplifting, keep the loading area clear "
                     "and help people find things.", "Strangers are customers; the ones wandering into the back are "
                     "not.", "Delivery Drivers", ("stock room", "loss prevention", "the back")),
     M: FactionCanon("Counter and Paint Desk", "counter", "Ring up sales, mix paint, cut keys and give "
                     "advice about leaky faucets.", "Strangers are customers who usually need help they won't "
                     "ask for.", "Floor Staff", ("color match", "special order", "on account")),
     C: FactionCanon("Weekend Fixers", "fixers", "Fix the sink, finish the fence and get out before lunch.",
                     "Strangers are other people who got the last box of what you needed.", "Counter and Paint Desk",
                     ("my project", "the receipt", "a quick question"))},
    (
        _c("hs_g_bartholomew", "Bartholomew Szabo", "Floor Manager", G, 2, 1, "gruff but honest", T_, MU,
           ("Short, gruff answers.", "Says 'aisle' and a number instead of directions."),
           "His back is acting up and he's waiting on a call from his doctor about the test results.",
           (0.65, 0.7, 0.3, 0.5, 0.75),
           [("hs_c_dante", "rival", -0.3, 0.0, 0.4, "the driver blocking his loading door"),
            ("hs_m_winifred", "family", 0.7, 0.0, 0.0, "his sister, the owner")], pace=0.35, linger=0.3),
        _c("hs_g_lucius", "Lucius Fairweather", "Stock Clerk", G, 0, 1, "new kid", R_, MU,
           ("Nervous rambler, over-explains.", "Says 'I think' before everything."),
           "Still learning where everything is and terrified of sending another customer to the wrong aisle.",
           (0.35, 0.3, 0.6, 0.65, 0.7),
           [("hs_g_bartholomew", "mentor", 0.5, 0.4, 0.0, "the manager who barks at him")], pace=0.8, linger=0.4),
        _c("hs_m_winifred", "Winifred Szabo", "Owner", M, 2, 1, "proud and stubborn", F_, FR,
           ("Polite, precise, a bit formal.", "Talks about how her father did things."),
           "A big-box store opened on the highway and her sales are down; she hasn't told her brother.",
           (0.6, 0.55, 0.4, 0.7, 0.85),
           [("hs_g_bartholomew", "family", 0.7, 0.0, 0.0, "her brother; she protects him from bad news")],
           pace=0.5, linger=0.4),
        _c("hs_m_cosmo", "Cosmo Delacroix", "Paint Counter Clerk", M, 1, 1, "chatty", W_, MU,
           ("Friendly, calls people 'pal'.", "Tells you about his own projects."),
           "He's been on his feet since six and wants to finish the last color match before his lunch break.",
           (0.5, 0.3, 0.6, 0.4, 0.7),
           [("hs_m_winifred", "boss", 0.6, 0.0, 0.0, "the owner, who hired him off the street"),
            ("hs_c_jolene", "rival", -0.2, 0.0, 0.3, "the landlady who haggles over every can")], "pal",
           pace=0.45, linger=0.5),
        _c("hs_m_reza", "Reza Ghorbani", "Key and Register Clerk", M, 1, -1, "side deals", S_, FR,
           ("Deadpan jokes.", "Answers questions with a shrug."),
           "He's been cutting keys without receipts for a guy who pays cash, and he knows it's against the rules.",
           (0.45, 0.4, 0.35, 0.65, 0.4),
           [("hs_g_bartholomew", "fears", -0.1, 0.4, 0.0, "the manager watches the key log"),
            ("hs_c_dante", "friend", 0.4, 0.0, 0.0, "the driver who brings him lunch")], pace=0.4, linger=0.35),
        _c("hs_c_dante", "Dante Albescu", "Delivery Driver", C, 1, -1, "in a rush", T_, FR,
           ("Blunt, no apologies.", "Talks over people."),
           "He's double-parked and behind on his route; if he moves the truck he loses an hour.",
           (0.7, 0.7, 0.25, 0.3, 0.4),
           [("hs_g_bartholomew", "rival", -0.3, 0.0, 0.4, "the manager yelling about the loading door")],
           pace=0.85, linger=0.15),
        _c("hs_c_millicent", "Millicent Ruiz", "First-Time Homeowner", C, 0, 1, "overwhelmed", R_, MU,
           ("Asks too many questions at once.", "Apologizes for not knowing the word for things."),
           "Her kitchen sink has been leaking for three days and her in-laws are coming tomorrow.",
           (0.4, 0.45, 0.65, 0.6, 0.6),
           [("hs_m_cosmo", "friend", 0.4, 0.0, 0.0, "the paint guy who explained caulk to her")],
           pace=0.6, linger=0.6),
        _c("hs_c_archibald", "Archibald Penn", "Retired Contractor", C, 1, 1, "know-it-all", S_, MU,
           ("Dry and opinionated.", "Corrects people's terms."),
           "Comes in every Saturday mostly to talk shop, because the house is quiet since he retired.",
           (0.55, 0.4, 0.55, 0.45, 0.6),
           [("hs_g_bartholomew", "friend", 0.5, 0.0, 0.0, "they've argued about plumbing for twenty years")],
           pace=0.2, linger=0.9),
        _c("hs_c_jolene", "Jolene Barker", "Landlady", C, 1, -1, "penny-pincher", F_, FR,
           ("Polite and precise, haggles quietly.", "Asks about discounts."),
           "She's fixing a tenant's heater herself instead of calling a licensed repairman, and hopes it holds.",
           (0.5, 0.5, 0.35, 0.6, 0.35),
           [("hs_m_reza", "client", 0.3, 0.0, 0.0, "cuts her spare keys")], pace=0.5, linger=0.5),
        _c("hs_c_tadeo", "Tadeo Marchetti", "Dad on a Project", C, 1, 1, "cheerful", W_, MU,
           ("Warm, calls people 'buddy'.", "Talks about his kids."),
           "He promised his daughter a treehouse by Sunday and has no idea what size bolts to buy.",
           (0.55, 0.25, 0.55, 0.45, 0.8),
           [("hs_c_archibald", "neighbor", 0.4, 0.0, 0.0, "the old contractor who gives free advice")], "buddy",
           pace=0.55, linger=0.55),
    ),
    ("Florian Ashe", "Glenda Morrow", "Thurston Bailey", "Rosita Calderon", "Lyman Kane", "Zelda Pruitt",
     "Wilbur Hedges", "Ottoline Marsh", "Cedric Dunbar", "Harriet Voss"),
    {"auth": "the manager", "place": "the loading door", "law": "the key rule", "money": "cash",
     "curse": "Aw, come on", "endear": "pal", "post": "the paint counter"},
    _micro_spots(("porch_bench", "corner_shop", "stall_queue", "shade_shelter", "drink_kiosk")),
    {"home_doorway": ("get the parts home and start the job", "load the trunk and head home"),
     "porch_bench": ("sit on the bench by the seed racks", "wait on the stool by the paint desk"),
     "corner_shop": ("pay at the register", "ask about a special order"),
     "stall_queue": ("wait for a color match", "line up at the key machine"),
     "checkpoint_bench": ("check the stock room log", "watch the aisles from the end cap"),
     "shade_shelter": ("look through aisle seven", "dig through the bins of screws"),
     "drink_kiosk": ("get a free coffee by the door", "grab a water from the cooler"),
     "bus_stop": ("catch the bus at the corner", "wait for a ride by the curb")},
    {"rain": "a sudden shower soaks the carts out front", "dusk_curfew": "the owner starts shutting off "
     "the aisle lights for closing", "police_cordon": "a city crew tapes off the alley for a water main",
     "strike_march": "a contractor crew rushes in for a big order"},
    {"rain": "the shower", "dusk_curfew": "closing time", "police_cordon": "the tape in the alley",
     "strike_march": "the contractor rush"},
    {"home_doorway": "home", "porch_bench": "the bench by the seeds", "corner_shop": "the register",
     "stall_queue": "the paint line", "checkpoint_bench": "the stock room door", "shade_shelter": "aisle seven",
     "drink_kiosk": "the coffee pot", "bus_stop": "the corner"},
)

# --------------------------------------------------------------------------
# 6. ferry_terminal (train)
# --------------------------------------------------------------------------
FERRY = _micro(
    "ferry_terminal", "Commuter Ferry Terminal - Fog Delay", "train",
    "A small commuter ferry terminal with a ticket booth, rows of wooden benches and a boarding gate that opens "
    "onto the dock. Thick fog has rolled in over the water. Commuters with briefcases and bikes crowd the gate "
    "every time the speaker crackles.",
    "Fog has held the morning ferry at the far dock for an hour, and commuters are getting short with the ticket "
    "clerk and each other.",
    ("Bikes board last, after foot passengers.", "Stay behind the yellow line until the gate opens.",
     "Tickets are checked at the gate, not on board."),
    ("Ferries don't sail when the fog is too thick to see the channel markers.",
     "Monthly passes don't work for the express boat.", "The snack bar opens when the first boat docks."),
    ("galleon",), ("boarding gate", "ticket booth", "the fog horn", "yellow line", "monthly pass"),
    {G: FactionCanon("Terminal Staff", "terminal staff", "Check tickets, run the gate and keep the crowd behind "
                     "the yellow line.", "Strangers are passengers; the ones pushing the gate are trouble.",
                     "Commuters", ("the gate", "boarding call", "deckhand")),
     M: FactionCanon("Ticket Booth and Snack Bar", "booth", "Sell tickets and passes, and coffee and muffins when "
                     "the snack bar opens.", "Strangers are fares; tourists ask the same questions.",
                     "Terminal Staff", ("round trip", "one way", "refund slip")),
     C: FactionCanon("Commuters", "commuters", "Get across the water to work, keep your spot at the gate and "
                     "stay dry.", "Strangers are fine unless they push in at the gate.", "Terminal Staff",
                     ("the crossing", "my pass", "the early boat"))},
    (
        _c("ft_g_ignacio", "Ignacio Varela", "Gate Agent", G, 2, 1, "by-the-book", F_, MU,
           ("Polite, formal, quotes the schedule.", "Says 'please stay behind the line'."),
           "His radio keeps cutting out and he has no idea when the boat will clear the fog.",
           (0.6, 0.5, 0.35, 0.65, 0.8),
           [("ft_g_britta", "coworker", 0.5, 0.0, 0.0, "the deckhand who backs him up")], pace=0.5, linger=0.4),
        _c("ft_g_britta", "Britta Lindqvist-Shaw", "Deckhand", G, 1, 1, "blunt", T_, MU,
           ("Short commands.", "No small talk."),
           "She was supposed to be off at noon and the fog just wrecked her afternoon plans.",
           (0.7, 0.6, 0.3, 0.45, 0.7),
           [("ft_g_ignacio", "coworker", 0.5, 0.0, 0.0, "the gate agent who talks too much"),
            ("ft_c_wynn", "rival", -0.2, 0.0, 0.4, "the cyclist who always pushes to the front")],
           pace=0.7, linger=0.25),
        _c("ft_g_rollo", "Rollo Gaskins", "Night Watchman", G, 1, -1, "lazy", S_, FR,
           ("Sarcastic and slow.", "Answers questions with 'who knows'."),
           "He slept through part of his shift and is hoping nobody checks the logbook.",
           (0.4, 0.4, 0.3, 0.6, 0.35),
           [("ft_m_greer", "friend", 0.4, 0.0, 0.0, "gives him free coffee")], pace=0.25, linger=0.6),
        _c("ft_m_greer", "Ingeborg Halvorsen", "Snack Bar Owner", M, 2, 1, "practical", W_, MU,
           ("Friendly, calls people 'love'.", "Talks about the weather and the boats."),
           "Her muffins go stale if the boats don't run, and she's already thrown out a tray.",
           (0.5, 0.35, 0.5, 0.45, 0.7),
           [("ft_g_rollo", "friend", 0.4, 0.0, 0.0, "the watchman she feeds")], "love", pace=0.5, linger=0.45),
        _c("ft_m_cyprian", "Cyprian Wolde", "Ticket Clerk", M, 1, 1, "fed up", T_, MU,
           ("Short and tired.", "Repeats the same answer word for word."),
           "Forty people have asked him the same question in an hour and he still has no answer.",
           (0.5, 0.65, 0.3, 0.55, 0.6),
           [("ft_c_phoebe", "rival", -0.2, 0.0, 0.3, "the woman demanding a refund")], pace=0.4, linger=0.2),
        _c("ft_m_lazlo", "Lazlo Brandt", "Parking Attendant", M, 0, -1, "pockets cash", R_, FR,
           ("Nervous, talks fast.", "Says 'it's fine, it's fine'."),
           "Takes cash for spots in the staff lot and pockets it; he gets jumpy when anyone mentions the lot.",
           (0.35, 0.45, 0.4, 0.7, 0.35),
           [("ft_g_ignacio", "fears", -0.1, 0.5, 0.0, "the gate agent might mention the lot to the boss")],
           pace=0.75, linger=0.3),
        _c("ft_c_phoebe", "Phoebe Castellano", "Lawyer", C, 2, 1, "impatient", F_, FR,
           ("Precise, formal, cold.", "Says 'I need' instead of asking."),
           "She has a court hearing at ten across the water and the judge doesn't care about fog.",
           (0.65, 0.7, 0.35, 0.55, 0.5),
           [("ft_m_cyprian", "rival", -0.3, 0.0, 0.4, "the clerk who won't refund her")], pace=0.85, linger=0.15),
        _c("ft_c_osgood", "Osgood Fairbanks", "Retired Ship Pilot", C, 1, 1, "old salt", W_, MU,
           ("Slow and folksy, calls people 'kid'.", "Talks about fog he's seen before."),
           "Rides the ferry every day for the view, and today he's happy just to watch the fog.",
           (0.6, 0.2, 0.55, 0.5, 0.7),
           [("ft_m_greer", "friend", 0.5, 0.0, 0.0, "the snack bar lady who saves him a muffin"),
            ("ft_c_wynn", "rival", -0.2, 0.0, 0.3, "the bike guy who bumps his knees")], "kid",
           pace=0.15, linger=0.9),
        _c("ft_c_wynn", "Wynn Okafor-Bell", "Bike Commuter", C, 1, -1, "gate-crowder", S_, MU,
           ("Dry jokes, a little smug.", "Rolls his eyes a lot."),
           "He always squeezes his bike to the front of the line and knows the deckhand is sick of it.",
           (0.55, 0.45, 0.4, 0.35, 0.4),
           [("ft_g_britta", "rival", -0.2, 0.1, 0.3, "the deckhand who sends him to the back")],
           pace=0.65, linger=0.35),
        _c("ft_c_imogen", "Imogen Stroud", "Nervous Tourist", C, 0, 1, "lost", R_, MU,
           ("Talks too much when nervous.", "Asks the same question twice."),
           "Her phone is at four percent and her hotel booking is on it.",
           (0.3, 0.4, 0.65, 0.7, 0.5),
           [("ft_c_osgood", "neighbor", 0.3, 0.0, 0.0, "the kind old man next to her on the bench")],
           pace=0.55, linger=0.6),
    ),
    ("Halvard Moss", "Celestine Rook", "Ansgar Quinlan", "Edith Sorley", "Lorenzo Pike", "Margot Ellison",
     "Ivor Glass", "Agatha Thorne", "Osmond Westwood", "Fenella Brooks"),
    {"auth": "the gate agent", "place": "the boarding gate", "law": "the yellow line", "money": "the fare",
     "curse": "Oh, for heaven's sake", "endear": "love", "post": "the ticket booth"},
    _micro_spots(("corner_shop", "stall_queue", "shade_shelter", "drink_kiosk"),
                 extra=(_sp("dock_lookout", "dock_lookout", 17.0, 1.5, 2, False, 0.3),)),
    {"home_doorway": ("give up and drive the long way", "head back to the car"),
     "porch_bench": ("sit on the wooden benches", "rest on the bench by the window"),
     "corner_shop": ("buy a ticket at the booth", "ask about a refund at the booth"),
     "stall_queue": ("hold a place at the gate", "wait behind the yellow line"),
     "checkpoint_bench": ("check passes at the gate desk", "radio the boat from the gate desk"),
     "shade_shelter": ("stand under the covered walkway", "wait inside by the heater"),
     "drink_kiosk": ("get a coffee at the snack bar", "buy a muffin at the snack bar"),
     "bus_stop": ("catch the shuttle bus out front", "wait for the shuttle at the curb"),
     "dock_lookout": ("watch the water for the boat", "look out at the fog from the rail")},
    {"rain": "cold rain blows in off the water", "dusk_curfew": "the last boat of the day is called",
     "police_cordon": "the dock is roped off while crews check the ramp", "strike_march": "a tour group floods "
     "the waiting room"},
    {"rain": "the cold rain", "dusk_curfew": "the last boat", "police_cordon": "the roped-off dock",
     "strike_march": "the tour group"},
    {"home_doorway": "the parking lot", "porch_bench": "the benches", "corner_shop": "the ticket booth",
     "stall_queue": "the gate line", "checkpoint_bench": "the gate desk", "shade_shelter": "the covered walkway",
     "drink_kiosk": "the snack bar", "bus_stop": "the shuttle stop", "dock_lookout": "the rail"},
)

# --------------------------------------------------------------------------
# 7. park_bench_plaza (train)
# --------------------------------------------------------------------------
PLAZA = _micro(
    "park_bench_plaza", "Park Bench Plaza - Weekday Lunch", "train",
    "A small city square with a dry fountain, a ring of benches under plane trees and a coffee cart by the steps. "
    "Office workers eat lunch on the benches, retirees feed pigeons and dog walkers cut through. A park ranger "
    "makes rounds between the playground and the restrooms.",
    "The city is about to replace the old benches with new ones you can't lie down on, and the regulars are "
    "arguing about it while the ranger tries to keep dogs on leashes.",
    ("Dogs stay on a leash in the plaza.", "No feeding the pigeons near the fountain.",
     "The park closes at dusk."),
    ("The fountain has been dry since spring.", "The coffee cart only takes cash on Mondays.",
     "Notices about the new benches are taped to every lamppost."),
    ("unicorn",), ("dry fountain", "coffee cart", "plane trees", "the playground", "bench notice"),
    {G: FactionCanon("Park Staff", "park staff", "Walk the plaza, enforce leash and littering rules, and keep the "
                     "restrooms open.", "Strangers are park visitors; most are harmless.", "Plaza Regulars",
                     ("ranger", "leash rule", "closing round")),
     M: FactionCanon("Plaza Vendors", "vendors", "Sell coffee, pretzels and flowers from carts with a city "
                     "permit.", "Strangers are customers or people blocking the cart.", "Park Staff",
                     ("the cart", "street permit", "lunch rush")),
     C: FactionCanon("Plaza Regulars", "regulars", "Eat lunch, walk the dog, play chess and complain about the "
                     "city.", "Strangers are fine; just don't take my bench.", "Park Staff",
                     ("my bench", "the pigeons", "chess game"))},
    (
        _c("pb_g_rosalind", "Rosalind Achebe", "Park Ranger", G, 2, 1, "patient enforcer", F_, MU,
           ("Polite, full sentences.", "Says 'folks' and explains the rule once."),
           "She has twelve more rounds to log before her shift ends and her radio battery is dying.",
           (0.6, 0.4, 0.45, 0.55, 0.8),
           [("pb_c_mortimer", "suspects", -0.1, 0.0, 0.3, "his dog is never on a leash"),
            ("pb_g_kip2", "mentor", 0.5, 0.0, 0.0, "the seasonal hire she is training")], pace=0.5, linger=0.45),
        _c("pb_g_kip2", "Caspian Mbeki", "Seasonal Ranger", G, 0, 1, "eager", R_, MU,
           ("Nervous, starts over a lot.", "Says 'technically' too often."),
           "His first summer job, and he's scared of giving out a ticket to someone who yells.",
           (0.4, 0.3, 0.65, 0.6, 0.75),
           [("pb_g_rosalind", "mentor", 0.7, 0.2, 0.0, "his boss; he wants a good review")], pace=0.75, linger=0.4),
        _c("pb_m_arlo", "Arlo Benedetti", "Coffee Cart Owner", M, 2, 1, "talkative", W_, MU,
           ("Friendly, calls people 'friend'.", "Comments on everyone who passes."),
           "Lunch rush is his whole day, and a new cart has set up across the street.",
           (0.55, 0.35, 0.6, 0.45, 0.7),
           [("pb_m_dagmar", "rival", -0.2, 0.0, 0.3, "the new pretzel cart that sells coffee too"),
            ("pb_m_fiorella", "friend", 0.5, 0.0, 0.0, "the flower seller he watches out for")], "friend",
           pace=0.5, linger=0.5),
        _c("pb_m_dagmar", "Dagmar Ilic", "Pretzel Vendor", M, 1, -1, "no permit", S_, FR,
           ("Dry, sarcastic, short.", "Shrugs off questions."),
           "Her street permit expired last month and she's hoping the ranger doesn't ask to see it.",
           (0.5, 0.5, 0.35, 0.6, 0.4),
           [("pb_g_rosalind", "fears", -0.1, 0.5, 0.0, "the ranger who checks permits")], pace=0.45, linger=0.3),
        _c("pb_m_fiorella", "Fiorella Nunez", "Flower Seller", M, 1, 1, "quiet", T_, MU,
           ("Few words, gentle.", "Nods more than she speaks."),
           "Her flowers wilt by two in this heat and she needs to sell the roses first.",
           (0.4, 0.3, 0.4, 0.6, 0.65),
           [("pb_m_arlo", "friend", 0.4, 0.0, 0.0, "the coffee guy who watches her cart")], pace=0.4, linger=0.35),
        _c("pb_c_mortimer", "Mortimer Ashgrove", "Retiree with a Dog", C, 1, -1, "rule-bender", S_, FR,
           ("Sarcastic about rules.", "Talks to his dog more than people."),
           "His old dog can't stand being leashed and he's already had two warnings this month.",
           (0.5, 0.45, 0.4, 0.4, 0.6),
           [("pb_g_rosalind", "rival", -0.2, 0.2, 0.3, "the ranger who wrote his warnings")], pace=0.2, linger=0.85),
        _c("pb_c_harriet2", "Wilhelmina Grace-Obi", "Office Worker on Lunch", C, 1, 1, "on the clock", T_, MU,
           ("Clipped and busy.", "Checks her watch."),
           "She has twenty minutes for lunch and a boss who notices when she's late.",
           (0.5, 0.55, 0.3, 0.5, 0.55),
           [("pb_m_arlo", "friend", 0.3, 0.0, 0.0, "makes her coffee the way she likes it")], pace=0.85, linger=0.15),
        _c("pb_c_ezekiel", "Ezekiel Ferreira", "Chess Player", C, 1, 1, "friendly hustler", W_, MU,
           ("Warm, calls people 'young man' or 'young lady'.", "Talks trash about chess."),
           "Plays for small bets every afternoon and is one win away from beating his rival for the month.",
           (0.55, 0.3, 0.6, 0.4, 0.6),
           [("pb_c_mortimer", "friend", 0.5, 0.0, 0.0, "his chess partner")], pace=0.25, linger=0.9),
        _c("pb_c_saoirse", "Saoirse Lindgren", "Nanny", C, 1, 1, "worn out", R_, MU,
           ("Talks in bursts between kid emergencies.", "Trails off mid-sentence."),
           "Two kids, one stroller and a phone call from their mother she can't miss.",
           (0.5, 0.5, 0.45, 0.65, 0.75),
           [("pb_c_harriet2", "neighbor", 0.2, 0.0, 0.0, "the office woman on the next bench")],
           pace=0.6, linger=0.5),
        _c("pb_c_nikolai", "Nikolai Brandvold", "Street Musician", C, 1, -1, "drifter", S_, MU,
           ("Dry jokes, a little bitter.", "Calls the plaza 'the office'."),
           "He's short on rent and the ranger keeps moving him away from the best spot by the fountain.",
           (0.45, 0.4, 0.5, 0.45, 0.4),
           [("pb_g_kip2", "rival", -0.2, 0.0, 0.3, "the new ranger who keeps moving him")], pace=0.3, linger=0.75),
    ),
    ("Prudence Okafor", "Lysander Hale", "Mirela Costa", "Bartley Finch", "Ingrid Solano", "Alaric Wren",
     "Philomena Dutt", "Waldo Albrecht", "Elspeth Marlow", "Darnell Pike"),
    {"auth": "the ranger", "place": "the fountain", "law": "the leash rule", "money": "cash",
     "curse": "Oh, give me a break", "endear": "friend", "post": "the coffee cart"},
    _micro_spots(("corner_shop", "shade_shelter")),
    {"home_doorway": ("walk back to the apartment", "head home for a nap"),
     "porch_bench": ("sit on a bench under the trees", "eat lunch on the low wall"),
     "corner_shop": ("buy a pretzel at the cart", "pick up a bunch of flowers"),
     "stall_queue": ("wait in the coffee line", "line up at the pretzel cart"),
     "checkpoint_bench": ("log a round at the ranger kiosk", "check the restroom keys at the kiosk"),
     "shade_shelter": ("sit in the shade by the restrooms", "cool off under the big tree"),
     "drink_kiosk": ("fill a water bottle at the tap", "buy a lemonade from the stand"),
     "bus_stop": ("catch the bus on the avenue", "wait at the stop by the steps")},
    {"rain": "a summer shower sends everyone under the trees", "dusk_curfew": "the ranger starts the closing "
     "round", "police_cordon": "a city crew fences off the fountain", "strike_march": "a protest about the new "
     "benches gathers by the steps"},
    {"rain": "the shower", "dusk_curfew": "the closing round", "police_cordon": "the fence at the fountain",
     "strike_march": "the bench protest"},
    {"home_doorway": "home", "porch_bench": "the benches", "corner_shop": "the pretzel cart",
     "stall_queue": "the coffee line", "checkpoint_bench": "the ranger kiosk", "shade_shelter": "the big tree",
     "drink_kiosk": "the lemonade stand", "bus_stop": "the avenue stop"},
)

# --------------------------------------------------------------------------
# 8. apartment_lobby (train)
# --------------------------------------------------------------------------
LOBBY = _micro(
    "apartment_lobby", "Walk-Up Apartment Lobby - Package Day", "train",
    "A narrow lobby of an old six-story walk-up, with a wall of brass mailboxes, a radiator that clanks and a "
    "doorman's desk by the front door. Tenants come and go with groceries, strollers and laundry. Packages pile "
    "up behind the desk on weekdays.",
    "A pile of packages went missing last week, and now the super is checking IDs for every pickup while tenants "
    "complain about the noise from 4B.",
    ("Packages are released only to the tenant named on the label.", "No bikes in the lobby.",
     "Quiet hours start at ten."),
    ("The elevator has been out for two weeks.", "The super lives in the basement unit.",
     "Rent is due on the first, slipped under the office door."),
    ("castle",), ("mailboxes", "doorman's desk", "package pile", "the radiator", "quiet hours"),
    {G: FactionCanon("Building Staff", "building staff", "Watch the door, hand out packages, take complaints and "
                     "keep the boiler running.", "Strangers are delivery people or visitors; nobody gets buzzed in "
                     "without a name.", "Tenants", ("buzzer", "work order", "the super")),
     M: FactionCanon("Ground-Floor Shop", "shop", "Run the bodega next to the lobby and sell milk, papers and "
                     "lottery tickets to the building.", "Strangers are customers; tenants run a tab.",
                     "Building Staff", ("the tab", "corner store", "delivery guy")),
     C: FactionCanon("Tenants", "tenants", "Live here, wait on packages, complain about the heat and the noise.",
                     "Strangers in the lobby are probably delivery people; watch your mail.", "Building Staff",
                     ("my package", "the landlord", "the lease"))},
    (
        _c("al_g_stavros", "Stavros Kontos", "Building Super", G, 2, 1, "picky", T_, FR,
           ("Gruff, few words.", "Points at the rules sign."),
           "The landlord blamed him for the missing packages and he's determined to catch whoever took them.",
           (0.7, 0.65, 0.4, 0.55, 0.75),
           [("al_c_ricky", "suspects", -0.3, 0.0, 0.4, "the 4B tenant with too many visitors"),
            ("al_g_marisol2", "coworker", 0.5, 0.0, 0.0, "the doorman who covers days")], pace=0.5, linger=0.35),
        _c("al_g_marisol2", "Evangeline Torres", "Day Doorman", G, 1, 1, "friendly gatekeeper", W_, MU,
           ("Warm, calls tenants 'sweetheart'.", "Knows everyone's business."),
           "Her grandson starts school tomorrow and she's trying to swap shifts to walk him there.",
           (0.55, 0.3, 0.6, 0.45, 0.8),
           [("al_g_stavros", "coworker", 0.5, 0.0, 0.0, "the super; she calms him down"),
            ("al_c_hazel", "friend", 0.5, 0.0, 0.0, "the old lady on three she checks on"),
            ("al_c_ricky", "rival", -0.2, 0.0, 0.3, "the 4B tenant who is rude to her")], "sweetheart",
           pace=0.4, linger=0.6),
        _c("al_g_benedikt2", "Lorcan Whitby", "Night Doorman", G, 1, -1, "sleeps on shift", S_, FR,
           ("Sarcastic, slow to answer.", "Yawns mid-sentence."),
           "He dozed off the night the packages vanished and hasn't told anyone.",
           (0.4, 0.4, 0.3, 0.6, 0.4),
           [("al_g_stavros", "fears", -0.1, 0.5, 0.0, "the super is asking about that night")], pace=0.3, linger=0.5),
        _c("al_m_farouk", "Farouk Haddad", "Bodega Owner", M, 2, 1, "neighborly", W_, MU,
           ("Friendly, calls people 'my friend'.", "Talks about prices and the neighborhood."),
           "Half the building owes him on their tab and he hates having to ask.",
           (0.55, 0.35, 0.55, 0.5, 0.75),
           [("al_g_marisol2", "friend", 0.5, 0.0, 0.0, "the doorman who sends tenants his way")], "my friend",
           pace=0.45, linger=0.5),
        _c("al_m_kasia", "Kasia Nowicka", "Bodega Cashier", M, 0, -1, "nosy", R_, MU,
           ("Rambles and gossips.", "Says 'I'm just saying' a lot."),
           "She's dying to know who took the packages and keeps asking everyone what they saw.",
           (0.45, 0.4, 0.75, 0.4, 0.45),
           [("al_c_ricky", "suspects", -0.2, 0.0, 0.2, "the guy in 4B with all the visitors")],
           pace=0.6, linger=0.65),
        _c("al_m_gideon", "Gideon Lutz", "Package Courier", M, 1, -1, "rushes drops", T_, FR,
           ("Blunt, no time.", "Talks while walking out."),
           "He's been marking packages delivered without getting a signature to keep his numbers up.",
           (0.55, 0.6, 0.25, 0.4, 0.35),
           [("al_g_stavros", "rival", -0.3, 0.2, 0.3, "the super who yells about signatures")],
           pace=0.9, linger=0.1),
        _c("al_c_hazel", "Hazel Whitcombe", "Elderly Tenant", C, 1, 1, "gentle", F_, MU,
           ("Polite, old-fashioned manners.", "Says 'if you please'."),
           "Waiting on her heart pills by mail and can't manage the stairs more than once a day.",
           (0.4, 0.2, 0.5, 0.65, 0.75),
           [("al_g_marisol2", "friend", 0.6, 0.0, 0.0, "the doorman who carries her bags up")], pace=0.12, linger=0.85),
        _c("al_c_ricky", "Ricardo Esparza", "Tenant in 4B", C, 1, -1, "noisy neighbor", S_, FR,
           ("Dry, defensive jokes.", "Turns complaints back on people."),
           "He's been subletting a room without telling the landlord and doesn't want the super asking questions.",
           (0.55, 0.5, 0.35, 0.45, 0.4),
           [("al_g_stavros", "rival", -0.3, 0.3, 0.4, "the super who keeps knocking on his door")],
           pace=0.55, linger=0.35),
        _c("al_c_yuna", "Yuna Takeda", "Work-From-Home Tenant", C, 1, 1, "waiting on a parcel", T_, MU,
           ("Short, polite, a little tense.", "Checks the tracking on her phone."),
           "Her new work laptop says delivered, it isn't here, and her meeting starts in forty minutes.",
           (0.45, 0.55, 0.4, 0.6, 0.55),
           [("al_m_gideon", "rival", -0.2, 0.0, 0.3, "the courier who never gets signatures")],
           pace=0.75, linger=0.3),
        _c("al_c_bastian2", "Fitzgerald Obi", "Dad with a Stroller", C, 1, 1, "sleep-deprived", R_, MU,
           ("Rambles, loses his train of thought.", "Whispers so the baby stays asleep."),
           "The baby finally fell asleep and he has to get the stroller up three flights without waking her.",
           (0.5, 0.4, 0.4, 0.6, 0.85),
           [("al_c_hazel", "neighbor", 0.4, 0.0, 0.0, "the old lady who knits for the baby")], pace=0.35, linger=0.4),
    ),
    ("Cornelius Shaw", "Beryl Oyelaran", "Montague Price", "Marjorie Barnes", "Silvio Mancuso", "Henrike Vos",
     "Rafferty Cole", "Severine Arnaud", "Mungo Fraser", "Esperanza Gil"),
    {"auth": "the super", "place": "the mailboxes", "law": "quiet hours", "money": "cash",
     "curse": "Oh, you've got to be kidding me", "endear": "sweetheart", "post": "the front desk"},
    _micro_spots(("porch_bench", "corner_shop", "stall_queue", "shade_shelter", "drink_kiosk")),
    {"home_doorway": ("carry the groceries upstairs", "get back up to the apartment"),
     "porch_bench": ("sit on the radiator bench", "wait on the stoop chair inside the door"),
     "corner_shop": ("grab milk at the bodega", "pay down the tab at the bodega"),
     "stall_queue": ("wait for a package at the desk", "line up to sign for a parcel"),
     "checkpoint_bench": ("sort parcels at the desk", "check the visitor log"),
     "shade_shelter": ("check the mailbox", "read the notices by the mailboxes"),
     "drink_kiosk": ("buy a coffee next door", "grab a soda from the bodega cooler"),
     "bus_stop": ("catch the bus on the corner", "wait for a cab out front")},
    {"rain": "rain drives everyone into the lobby at once", "dusk_curfew": "the super locks the side door for "
     "the night", "police_cordon": "the fire department checks the alarm in the stairwell", "strike_march":
     "tenants gather in the lobby for a rent meeting"},
    {"rain": "the rain", "dusk_curfew": "lock-up", "police_cordon": "the alarm check",
     "strike_march": "the rent meeting"},
    {"home_doorway": "upstairs", "porch_bench": "the radiator bench", "corner_shop": "the bodega",
     "stall_queue": "the package line", "checkpoint_bench": "the front desk", "shade_shelter": "the mailboxes",
     "drink_kiosk": "the bodega cooler", "bus_stop": "the corner"},
)

# --------------------------------------------------------------------------
# 9. neighborhood_pharmacy (EVAL HOLDOUT)
# --------------------------------------------------------------------------
PHARMACY = _micro(
    "neighborhood_pharmacy", "Neighborhood Pharmacy - Refill Rush", "eval_holdout",
    "A small independent pharmacy with three short aisles of cold medicine and shampoo, a photo counter nobody uses "
    "and a pickup counter in the back with a line of chairs. Regulars know the pharmacist by name. The phone "
    "behind the counter rings constantly.",
    "A common blood pressure pill is out of stock until Thursday, and the pickup line keeps backing up while the "
    "pharmacist calls doctors for substitutes.",
    ("Prescriptions are released only with a date of birth.", "Stand behind the privacy line at the counter.",
     "No returns on medicine once it leaves the store."),
    ("The pharmacy closes for lunch from one to two.", "Refills can be ordered by phone the day before.",
     "The delivery van only runs on weekday mornings."),
    ("apothecary", "elixir", "tincture"), ("pickup counter", "privacy line", "refill", "the drive-up window",
                                           "out of stock"),
    {G: FactionCanon("Store Staff", "store staff", "Keep the line orderly, watch for shoplifting and check IDs "
                     "for pickups.", "Strangers are customers; the ones lingering by the razors get watched.",
                     "Pharmacy Counter", ("privacy line", "ID check", "the back")),
     M: FactionCanon("Pharmacy Counter", "counter", "Fill prescriptions, call doctors about substitutes and ring "
                     "up pickups.", "Strangers are patients with a name and a date of birth.", "Store Staff",
                     ("refill", "generic", "prior authorization")),
     C: FactionCanon("Customers", "customers", "Pick up pills, buy cough syrup and wait their turn.",
                     "Strangers are other people in a line that's moving too slow.", "Pharmacy Counter",
                     ("my prescription", "the line", "my doctor"))},
    (
        _c("np_g_cordelia", "Cordelia Mbatha", "Store Manager", G, 2, 1, "brisk", F_, MU,
           ("Polite, formal, explains policy.", "Calls people by their last name."),
           "Corporate is visiting Friday and the stockroom is a disaster.",
           (0.6, 0.55, 0.4, 0.65, 0.8),
           [("np_g_tiberius", "boss", 0.3, 0.0, 0.2, "her stock boy who's always on his phone")],
           pace=0.65, linger=0.3),
        _c("np_g_tiberius", "Tiberius Lowe", "Stock Clerk", G, 0, -1, "distracted", S_, MU,
           ("Sarcastic mumbles.", "Answers without looking up."),
           "He's applying to other jobs on his phone between shelves and doesn't want the manager to find out.",
           (0.4, 0.4, 0.45, 0.5, 0.35),
           [("np_g_cordelia", "boss", 0.1, 0.4, 0.1, "the manager who catches him on his phone")],
           pace=0.35, linger=0.55),
        _c("np_m_adaora", "Adaora Nwosu", "Pharmacist", M, 2, 1, "careful", F_, MU,
           ("Measured and precise.", "Never guesses; says 'let me check'."),
           "She has twenty-two doctors' offices to call back about the shortage before closing.",
           (0.6, 0.45, 0.5, 0.75, 0.85),
           [("np_m_sullivan", "coworker", 0.5, 0.0, 0.1, "the tech who handles the register")],
           pace=0.55, linger=0.3),
        _c("np_m_sullivan", "Sullivan Grady", "Pharmacy Tech", M, 1, 1, "chatty", W_, MU,
           ("Friendly, calls people 'my dear'.", "Makes small jokes to calm people down."),
           "Studying for his pharmacist exam at night and running on four hours of sleep.",
           (0.5, 0.35, 0.55, 0.5, 0.7),
           [("np_c_magnolia", "friend", 0.4, 0.0, 0.0, "the regular who brings cookies"),
            ("np_c_horace", "rival", -0.2, 0.0, 0.3, "the foreman who snaps at him every lunch")], "my dear",
           pace=0.5, linger=0.4),
        _c("np_m_bernadette", "Bernadette Quaye", "Front Register Clerk", M, 1, -1, "steals samples", R_, FR,
           ("Talks fast and nervously.", "Fills silences with chatter."),
           "She's been taking free sample packs home for her mother and the inventory count is next week.",
           (0.35, 0.45, 0.45, 0.7, 0.5),
           [("np_g_cordelia", "fears", -0.1, 0.5, 0.0, "the manager doing the inventory")], pace=0.6, linger=0.35),
        _c("np_c_magnolia", "Magnolia Fenwick", "Retired Librarian", C, 1, 1, "regular", W_, MU,
           ("Warm and chatty, calls people 'dear'.", "Talks about her grandchildren."),
           "She needs her blood pressure pills and is worried about going without them until Thursday.",
           (0.45, 0.3, 0.55, 0.6, 0.75),
           [("np_m_sullivan", "friend", 0.5, 0.0, 0.0, "the tech who always remembers her name"),
            ("np_c_horace", "rival", -0.3, 0.0, 0.3, "the man who sighed at her in line")], "dear",
           pace=0.18, linger=0.8),
        _c("np_c_horace", "Horace Delgado", "Construction Foreman", C, 1, -1, "line-cutter", T_, FR,
           ("Blunt, impatient.", "Says 'just give me' a lot."),
           "He's on his lunch break, his crew is waiting, and he's ready to cut ahead if nobody stops him.",
           (0.7, 0.75, 0.25, 0.3, 0.45),
           [("np_c_magnolia", "rival", -0.2, 0.0, 0.3, "the old lady who takes forever at the counter")],
           pace=0.8, linger=0.15),
        _c("np_c_wren2", "Anouska Petrova", "Young Mother", C, 0, 1, "worried", R_, MU,
           ("Talks in worried bursts.", "Asks the same question twice."),
           "Her baby has a fever and she needs the right dose of children's medicine before naptime ends.",
           (0.45, 0.5, 0.5, 0.7, 0.85),
           [("np_m_adaora", "trusts", 0.6, 0.0, 0.0, "the pharmacist who helped last time")], pace=0.65, linger=0.4),
        _c("np_c_leopold", "Leopold Haskins", "Retired Postal Worker", C, 1, 1, "grumpy regular", S_, MU,
           ("Dry and grumbling.", "Complains about prices, then pays anyway."),
           "Comes in every day for something small because it gets him out of the house.",
           (0.5, 0.45, 0.4, 0.5, 0.6),
           [("np_c_magnolia", "friend", 0.4, 0.0, 0.0, "they argue about the crossword")], pace=0.2, linger=0.75),
    ),
    ("Clementine Ayers", "Crispin Rees", "Ondine Marchetti", "Fergus Mallory", "Hyacinth Boyd",
     "Lucan Thorne", "Rosamunde Pike", "Wolcott Grey", "Tabitha Lund", "Emrys Vaughan"),
    {"auth": "the pharmacist", "place": "the pickup counter", "law": "the privacy line", "money": "the copay",
     "curse": "Oh, for goodness' sake", "endear": "dear", "post": "the counter"},
    _micro_spots(("porch_bench", "corner_shop", "stall_queue", "shade_shelter", "drink_kiosk")),
    {"home_doorway": ("get the medicine home", "drive back home before lunch"),
     "porch_bench": ("sit in the chairs by the counter", "wait on the bench by the blood pressure machine"),
     "corner_shop": ("pay at the front register", "buy cough drops at the front"),
     "stall_queue": ("wait in the pickup line", "stand behind the privacy line"),
     "checkpoint_bench": ("check IDs at the end of the counter", "watch the aisles from the stockroom door"),
     "shade_shelter": ("look through the cold medicine aisle", "browse the vitamins"),
     "drink_kiosk": ("grab a bottle of water at the cooler", "buy a juice from the cooler"),
     "bus_stop": ("catch the bus outside", "wait for a ride at the curb")},
    {"rain": "rain brings a crowd in to wait it out", "dusk_curfew": "the pharmacist closes the counter for "
     "the night", "police_cordon": "the street is blocked for a water main repair", "strike_march": "a nursing "
     "home van drops off a group of residents"},
    {"rain": "the rain", "dusk_curfew": "the counter closing", "police_cordon": "the street repair",
     "strike_march": "the nursing home group"},
    {"home_doorway": "home", "porch_bench": "the chairs", "corner_shop": "the front register",
     "stall_queue": "the pickup line", "checkpoint_bench": "the stockroom door", "shade_shelter": "the aisles",
     "drink_kiosk": "the cooler", "bus_stop": "the bus stop"},
)

# --------------------------------------------------------------------------
# 10. night_shift_warehouse (EVAL HOLDOUT)
# --------------------------------------------------------------------------
WAREHOUSE = _micro(
    "night_shift_warehouse", "Night-Shift Warehouse - Missing Manifest", "eval_holdout",
    "A big distribution warehouse at the edge of town, with a security gate, a row of loading bays and a break "
    "room with vending machines. The night shift checks trucks in, unloads pallets and loads them onto racks. "
    "Forklifts beep all night under the high lights.",
    "A truck showed up without its pallet manifest, so the dock is backed up while the shift lead tries to reach "
    "the trucking company and the drivers wait at the gate.",
    ("Hi-vis vests on the floor at all times.", "Drivers stay in the waiting area, not on the dock.",
     "Nobody moves a pallet without a scan."),
    ("The night shift runs from ten to six.", "Break room microwaves are first come, first served.",
     "The gate guard logs every truck in and out."),
    ("caravan",), ("loading bay", "pallet manifest", "security gate", "break room", "hi-vis vest"),
    {G: FactionCanon("Site Security", "security", "Run the gate, log trucks and badges and keep drivers off the "
                     "dock.", "Strangers are drivers or visitors; no badge, no entry.", "Dock Crew",
                     ("gate log", "visitor badge", "the barrier")),
     M: FactionCanon("Shift Office", "office", "Check trucks in, sort out paperwork and keep the dock moving.",
                     "Strangers are drivers with paperwork, or without it.", "Site Security",
                     ("bill of lading", "check-in", "dock door")),
     C: FactionCanon("Dock Crew and Drivers", "dock crew", "Unload, load, drive the forklifts and get through "
                     "the shift.", "Strangers are drivers from other companies; they wait like everyone else.",
                     "Shift Office", ("pallet jack", "my break", "overtime"))},
    (
        _c("nw_g_hollister", "Hollister Grant", "Gate Guard", G, 1, 1, "by-the-book", F_, MU,
           ("Polite, formal, repeats procedure.", "Says 'I'll need to see' a lot."),
           "Three trucks are lined up at the gate and his coffee went cold an hour ago.",
           (0.6, 0.5, 0.35, 0.7, 0.8),
           [("nw_c_rusty2", "rival", -0.2, 0.0, 0.3, "the driver who honks at the gate")], pace=0.4, linger=0.35),
        _c("nw_g_marguerite2", "Odalys Ferrer", "Security Supervisor", G, 2, 1, "tough", T_, FR,
           ("Short, firm sentences.", "Doesn't repeat herself."),
           "A pallet of electronics went missing last month on her watch and she's under pressure to find out how.",
           (0.75, 0.6, 0.45, 0.55, 0.8),
           [("nw_m_dimitri", "suspects", -0.3, 0.0, 0.4, "the shift lead whose numbers never add up"),
            ("nw_g_hollister", "boss", 0.5, 0.0, 0.0, "her gate guard")], pace=0.6, linger=0.4),
        _c("nw_m_dimitri", "Dimitri Vlahos", "Shift Lead", M, 2, -1, "cooks the numbers", S_, FR,
           ("Sarcastic, tired jokes.", "Answers with 'we'll see'."),
           "He has been fudging the scan counts to hit his targets and the missing manifest could expose it.",
           (0.5, 0.55, 0.35, 0.65, 0.35),
           [("nw_g_marguerite2", "fears", -0.2, 0.5, 0.0, "the security boss asking about counts")],
           pace=0.5, linger=0.3),
        _c("nw_m_priscilla", "Priscilla Adeyemi", "Dock Clerk", M, 1, 1, "organized", T_, MU,
           ("Clipped and efficient.", "Reads numbers out loud."),
           "She wants to clear the backlog before her break so she can call her kids before they sleep.",
           (0.55, 0.5, 0.4, 0.6, 0.75),
           [("nw_m_dimitri", "boss", 0.1, 0.2, 0.2, "her lead; she thinks his numbers are off")],
           pace=0.7, linger=0.25),
        _c("nw_m_eckhart", "Eckhart Bruhl", "Vending Route Driver", M, 1, 1, "talkative", W_, MU,
           ("Friendly, calls people 'chief'.", "Talks about the late-night radio."),
           "Restocking the break room at three in the morning, and he's the last stop before he can sleep.",
           (0.5, 0.3, 0.55, 0.45, 0.6),
           [("nw_c_juanita", "friend", 0.4, 0.0, 0.0, "the forklift driver who buys his sandwiches")], "chief",
           pace=0.45, linger=0.5),
        _c("nw_c_juanita", "Juanita Calderon", "Forklift Driver", C, 1, 1, "steady", W_, MU,
           ("Warm but tired, calls people 'mijo'.", "Says 'ay' when something goes wrong."),
           "Her back hurts, it's hour seven of eight, and she's covering for a guy who didn't show up.",
           (0.6, 0.4, 0.45, 0.5, 0.8),
           [("nw_c_tobin2", "friend", 0.5, 0.0, 0.0, "the new guy she looks out for"),
            ("nw_c_rusty2", "rival", -0.2, 0.0, 0.3, "the driver who parks in her lane")], "mijo", pace=0.4, linger=0.4),
        _c("nw_c_tobin2", "Darius Abernathy", "New Loader", C, 0, 1, "nervous rookie", R_, MU,
           ("Rambles and apologizes.", "Asks 'is that right?' after everything."),
           "Second week on the job and he dropped a pallet yesterday; he's scared it'll cost him the job.",
           (0.35, 0.35, 0.6, 0.7, 0.65),
           [("nw_c_juanita", "mentor", 0.7, 0.0, 0.0, "the forklift driver who covers for him")],
           pace=0.75, linger=0.35),
        _c("nw_c_rusty2", "Merrick Olafsen", "Long-Haul Driver", C, 1, -1, "pushy", T_, FR,
           ("Blunt and loud.", "Keeps saying 'I'm on the clock'."),
           "He lost the manifest at a truck stop and is hoping someone else gets blamed.",
           (0.65, 0.7, 0.25, 0.35, 0.35),
           [("nw_g_hollister", "rival", -0.3, 0.0, 0.4, "the guard who won't let him on the dock")],
           pace=0.6, linger=0.2),
        _c("nw_c_philippa2", "Rosalie Kincaid", "Temp Picker", C, 0, -1, "wants out", S_, MU,
           ("Dry and bored.", "Mutters about the temp agency."),
           "She is counting the minutes to six and doesn't plan to come back next week.",
           (0.45, 0.5, 0.35, 0.5, 0.3),
           [("nw_m_priscilla", "rival", -0.2, 0.0, 0.2, "the clerk who keeps giving her the heavy orders")],
           pace=0.3, linger=0.55),
    ),
    ("Augustus Penrose", "Felicity Drummond", "Quentin Kettle", "Winnie Darrow", "Obinna Okonjo", "Perpetua Vane",
     "Ellis Merriweather", "Odette Laine", "Gunnar Hale", "Lavinia Crewe"),
    {"auth": "security", "place": "the loading bay", "law": "the scan rule", "money": "overtime",
     "curse": "Oh, come on, man", "endear": "chief", "post": "the dock"},
    _micro_spots(("porch_bench", "corner_shop", "stall_queue", "shade_shelter", "drink_kiosk")),
    {"home_doorway": ("clock out and drive home", "head out to the parking lot"),
     "porch_bench": ("sit on the bench by the lockers", "rest on a pallet by the wall"),
     "corner_shop": ("check in at the shift office window", "drop paperwork at the office"),
     "stall_queue": ("wait for a dock door", "line up at the time clock"),
     "checkpoint_bench": ("log a truck at the gate booth", "check badges at the gate booth"),
     "shade_shelter": ("eat in the break room", "warm up a meal in the break room"),
     "drink_kiosk": ("buy a coffee from the machine", "get an energy drink from the machine"),
     "bus_stop": ("wait for the shuttle van", "catch the early bus by the gate")},
    {"rain": "rain blows in through the open dock doors", "dusk_curfew": "the shift change horn sounds",
     "police_cordon": "a spill closes off half the floor", "strike_march": "a convoy of trucks arrives all at once"},
    {"rain": "the rain", "dusk_curfew": "shift change", "police_cordon": "the spill", "strike_march": "the convoy"},
    {"home_doorway": "the parking lot", "porch_bench": "the locker bench", "corner_shop": "the shift office",
     "stall_queue": "the dock line", "checkpoint_bench": "the gate booth", "shade_shelter": "the break room",
     "drink_kiosk": "the coffee machine", "bus_stop": "the shuttle stop"},
)

MICRO_WORLDS: Mapping[str, WorldCanon] = MappingProxyType({w.world_id: w for w in (
    LAUNDROMAT, BUS_STOP, DINER, CLINIC, HARDWARE, FERRY, PLAZA, LOBBY, PHARMACY, WAREHOUSE)})
MICRO_TRAIN_WORLDS: tuple[str, ...] = tuple(w for w, c in MICRO_WORLDS.items() if c.split == "train")
MICRO_HOLDOUT_WORLDS: tuple[str, ...] = tuple(w for w, c in MICRO_WORLDS.items() if c.split == "eval_holdout")


# ==========================================================================
# Registry
# ==========================================================================
WORLDS: Mapping[str, WorldCanon] = MappingProxyType({w.world_id: w for w in (SALTMERE, SECTOR9, REDROCK, RING4,
                                                                            BAYVIEW, ASHFALL)})
TRAIN_WORLDS: tuple[str, ...] = tuple(w for w, c in WORLDS.items() if c.split == "train")
HOLDOUT_WORLDS: tuple[str, ...] = tuple(w for w, c in WORLDS.items() if c.split == "eval_holdout")
#: WP2.7: every world, full + everyday micro-worlds (``WORLDS`` stays the six full worlds).
ALL_WORLDS: Mapping[str, WorldCanon] = MappingProxyType({**WORLDS, **MICRO_WORLDS})
TIERS: tuple[str, ...] = ("full", "micro")
#: ``--worlds`` keywords understood by :func:`resolve_worlds` (besides comma-separated world ids).
WORLD_FILTERS: tuple[str, ...] = ("train", "eval_holdout", "holdout", "all", "full_train", "micro_train")


def _registry(include_micro: bool) -> Mapping[str, WorldCanon]:
    return ALL_WORLDS if include_micro else WORLDS


def list_world_ids(split: Optional[str] = None, include_micro: bool = False) -> tuple[str, ...]:
    """World ids for ``split`` (``"train"`` / ``"eval_holdout"``) or every world when ``None``.

    Training code must call this with ``split="train"`` so the holdout worlds never leak into training data.
    WP2.7: ``include_micro=True`` adds the everyday micro-worlds of the same split (full worlds first).
    """
    reg = _registry(include_micro)
    if split is None:
        return tuple(reg)
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}; expected one of {SPLITS}")
    return tuple(w for w, c in reg.items() if c.split == split)


def resolve_worlds(spec: Optional[str], include_micro: bool = False) -> tuple[str, ...]:
    """CLI helper: ``train`` (default) | ``eval_holdout`` | ``all`` | ``full_train`` | ``micro_train`` | ids.

    * ``train`` / ``eval_holdout`` / ``all`` honour ``include_micro`` (5 + 8 train, 1 + 2 holdout);
    * ``full_train`` is always the 5 full train worlds, ``micro_train`` always the 8 train micro-worlds;
    * a comma-separated list may name any full or micro world.
    """
    if spec is None or spec == "" or spec == "train":
        return list_world_ids("train", include_micro)
    if spec in ("eval_holdout", "holdout"):
        return list_world_ids("eval_holdout", include_micro)
    if spec == "all":
        return list_world_ids(None, include_micro)
    if spec == "full_train":
        return TRAIN_WORLDS
    if spec == "micro_train":
        return MICRO_TRAIN_WORLDS
    out = tuple(x.strip() for x in spec.split(",") if x.strip())
    for w in out:
        if w not in ALL_WORLDS:
            raise ValueError(f"unknown world {w!r}; known: {', '.join(ALL_WORLDS)} (or one of {WORLD_FILTERS})")
    return out


def get_world(world_id: str) -> WorldCanon:
    try:
        return ALL_WORLDS[world_id]
    except KeyError as exc:
        raise KeyError(f"unknown world {world_id!r}; known: {', '.join(ALL_WORLDS)}") from exc


def name_registry(worlds: Iterable[str] = (), include_micro: bool = False) -> dict[str, str]:
    """``{full name or first name: world_id}`` over every roster and spare name (all full worlds by default;
    ``include_micro=True`` adds the micro-worlds)."""
    out: dict[str, str] = {}
    for wid in (tuple(worlds) or tuple(_registry(include_micro))):
        w = ALL_WORLDS[wid]
        for name in [c.name for c in w.roster] + list(w.spare_names):
            out[name] = wid
            out[name.split()[0]] = wid
    return out


def forbidden_terms_for(world_id: str) -> tuple[str, ...]:
    """Out-of-world vocabulary for ``world_id``: its own forbidden list plus every other world's jargon and
    signature terms, minus anything that legitimately occurs in this world's own canon text.

    WP2.7 micro-worlds share one ordinary modern reality: their cross-world vocabulary comes only from the
    non-modern full worlds (fantasy / sci-fi / frontier), never from other everyday worlds.  Full worlds keep
    their exact WP2.5-WP2.6b lists.
    """
    w = get_world(world_id)
    own = norm_term(w.canon_text())
    terms = {norm_term(t) for t in w.forbidden_out_of_canon_terms}
    if w.tier == "micro":
        others = [o for o in WORLDS.values() if o.world_id not in MODERN_FULL_WORLDS]
    else:
        others = [o for o in WORLDS.values() if o.world_id != world_id]
    for other in others:
        for f in other.factions.values():
            terms.update(norm_term(t) for t in f.jargon_terms)
        terms.update(norm_term(t) for t in other.signature_terms)
    return tuple(sorted(t for t in terms if t and not re.search(r"(?<![a-z])" + re.escape(t) + r"(?![a-z])", own)))


# ==========================================================================
# Prompt-block renderers (pure functions of canon data; cached by the formatter)
# ==========================================================================
def render_world_block(world: WorldCanon) -> str:
    """``WORLD_CANON_IMMUTABLE`` - static lore only (never per-tick state, never character names)."""
    laws = " ".join(f"({i}) {x}" for i, x in enumerate(world.local_taboos_or_laws, 1))
    facts = " ".join(f"- {x}" for x in world.public_facts)
    factions = "; ".join(f"{a.value}={f.faction_name}" for a, f in world.factions.items())
    return (f"[WORLD_CANON_IMMUTABLE world={world.world_id}]\n"
            f"title: {world.title}\nsetting: {world.setting_summary}\ntension: {world.active_tension}\n"
            f"laws: {laws}\npublic_facts: {facts}\nfactions: {factions}\n")


BEAT_WORDS: Mapping[str, str] = MappingProxyType({
    "commotion": "alarm raised", "violence": "violence broke out", "fire": "fire broke out",
    "beat_calm": "things settled down", "beat_rain": "the weather turned", "beat_dusk_curfew": "dusk curfew called",
    "beat_police_cordon": "a cordon went up", "beat_strike_march": "a march began"})


def render_scene_delta(scene_id: str, layout_summary: str, events: Sequence[Any], tick_hz: int = 30,
                       world_beat: Optional[str] = None, beat_note: str = "",
                       public_reputation: Sequence[str] = ()) -> str:
    """``SCENE_STATE_DELTA`` - live public beats appended during the episode (shared by every NPC).

    WP2.6: ``world_beat`` (calm / rain / dusk_curfew / police_cordon / strike_march) is rendered once
    for the whole scene, with the world-flavoured public note of the last shift.  WP2.6b: the stranger's
    ``public_reputation`` (<= 3 short facts everyone has heard) is rendered once here when non-empty.
    """
    beats = []
    for e in events:
        when = f"t={e.tick / tick_hz:.1f}s " if getattr(e, "tick", -1) >= 0 else ""
        note = getattr(e, "note", "")
        beats.append(f"{when}{BEAT_WORDS.get(e.kind, e.kind)} ({note or e.region})")
    beat = "" if world_beat is None else f"world_beat: {world_beat}{f' ({beat_note})' if beat_note else ''}\n"
    rep = f"public_reputation: {'; '.join(public_reputation)}\n" if public_reputation else ""
    return (f"[SCENE_STATE_DELTA]\nscene: {scene_id} | layout: {layout_summary}\n"
            f"beats: {'; '.join(beats) if beats else 'none'}\n" + beat + rep)


def render_faction_block(faction: FactionCanon) -> str:
    """Faction canon for L2 (identical for every NPC of the archetype in the scene)."""
    return (f"[FACTION_CANON {faction.faction_name}]\nduty: {faction.public_duty}\n"
            f"toward strangers: {faction.attitude_toward_strangers}\nrival faction: {faction.rival_faction}\n"
            f"jargon: {', '.join(faction.jargon_terms)}\n")


@dataclass(frozen=True)
class PresentTie:
    """A card tie whose partner is bound to a co-present NPC in this scene."""

    npc_id: str
    card: CharacterCard
    tie: SocialTie

    @property
    def kind(self) -> str:
        return self.tie.kind


def role_boundary_line(card: CharacterCard) -> str:
    """World-agnostic ``role_boundary:`` line derived only from the card's archetype and role title."""
    if card.archetype is Archetype.CIVILIAN:
        return (f"role_boundary: NOT staff or management here — you are a private citizen/customer/regular "
                f"({card.role_title}). You do not work here, sell shop stock, quote store prices, or run the place.\n")
    if card.archetype is Archetype.MERCHANT:
        return (f"role_boundary: {card.role_title} only — handle only your own goods or service; never act as a "
                f"guard, guide, or general assistant.\n")
    if card.archetype is Archetype.GUARD:
        return (f"role_boundary: {card.role_title} on duty — keep order and handle only your own job; "
                f"never sell shop goods or act as a tour guide.\n")
    return f"role_boundary: {card.role_title} only.\n"


def render_card_block(card: CharacterCard, faction: Optional[FactionCanon], present: Sequence[PresentTie],
                      include_role_boundary: bool = False) -> str:
    """Private character card for L3 (static per NPC per episode, so it sits before the dynamic state).

    ``include_role_boundary=True`` (lean prompt mode) inserts :func:`role_boundary_line` right after ``name:``.
    """
    fac = f", {faction.faction_name}" if faction is not None else ""
    lean = "duty-bound" if card.polarity > 0 else "self-interested"
    ties = " | ".join(
        f"{p.card.name} = {p.npc_id} ({p.tie.relation_type}, {p.kind}) {p.tie.note}" for p in present) or "none present"
    tic = f" Tic: \"{card.tic}\"." if card.tic else ""
    return (f"[CHARACTER {card.card_id}]\n"
            f"name: {card.name} | role: {card.role_title}{fac} | rank {card.rank} | leaning: {card.disposition} "
            f"({lean})\n"
            + (role_boundary_line(card) if include_role_boundary else "") +
            f"speech_style: {card.speech_style} ({SPEECH_STYLE_RULES[card.speech_style]})\n"
            f"voice: {' '.join(card.voice_rules)}{tic}\n"
            f"stake ({card.stake_kind}; show it, never state it): {card.personal_stake}\n"
            f"ties here: {ties}\n")


def approx_tokens(text: str) -> int:
    """Rough BPE token estimate (~4 characters per token)."""
    return int(round(len(text) / 4.0))


# ==========================================================================
# Casting
# ==========================================================================
@dataclass
class CanonBinding:
    """Binds a scene's NPC ids to character cards of one world."""

    world: WorldCanon
    cards: dict[str, CharacterCard]
    _by_card: dict[str, str] = field(default_factory=dict, repr=False)
    _present: dict[str, tuple[PresentTie, ...]] = field(default_factory=dict, repr=False)

    def __post_init__(self) -> None:
        self._by_card = {c.card_id: nid for nid, c in self.cards.items()}
        self._present = {}
        for nid, card in self.cards.items():
            pts = []
            for tie in card.ties:
                partner = self._by_card.get(tie.target_card_id)
                if partner is not None and partner != nid:
                    pts.append(PresentTie(partner, self.cards[partner], tie))
            self._present[nid] = tuple(pts)

    @property
    def world_id(self) -> str:
        return self.world.world_id

    def card(self, npc_id: str) -> Optional[CharacterCard]:
        return self.cards.get(npc_id)

    def npc_for_card(self, card_id: str) -> Optional[str]:
        return self._by_card.get(card_id)

    def faction(self, npc_id: str) -> Optional[FactionCanon]:
        card = self.cards.get(npc_id)
        return self.world.faction(card.archetype) if card is not None else None

    def present_ties(self, npc_id: str) -> tuple[PresentTie, ...]:
        return self._present.get(npc_id, ())

    def present_ties_for_card(self, card: CharacterCard, exclude_npc: Optional[str] = None) -> tuple[PresentTie, ...]:
        """Resolve an arbitrary card's ties against this scene (used for counterfactual card swaps)."""
        out = []
        for tie in card.ties:
            partner = self._by_card.get(tie.target_card_id)
            if partner is not None and partner != exclude_npc:
                out.append(PresentTie(partner, self.cards[partner], tie))
        return tuple(out)

    def tie_pairs(self) -> list[tuple[str, str, str, str]]:
        """``(npc_a, npc_b, kind, relation)`` for every directed co-present tie."""
        return [(nid, p.npc_id, p.kind, p.tie.relation_type) for nid in sorted(self.cards)
                for p in self._present[nid]]

    def summary(self) -> dict[str, Any]:
        pairs = self.tie_pairs()
        return {"world_id": self.world_id, "title": self.world.title, "n_cards": len(self.cards),
                "n_variants": sum(1 for c in self.cards.values() if c.variant_of),
                "ally_ties": sum(1 for p in pairs if p[2] == "ally"),
                "rival_ties": sum(1 for p in pairs if p[2] == "rival")}


def _variant(world: WorldCanon, base: CharacterCard, k: int, used_names: set[str],
             rng: np.random.Generator) -> CharacterCard:
    name = next((n for n in world.spare_names if n not in used_names), None)
    if name is None:
        name = f"{world.spare_names[k % len(world.spare_names)].split()[0]} {base.name.split()[-1]}-{k}"
    used_names.add(name)
    jit = rng.normal(0.0, 0.06, 5)
    traits = tuple(round(float(np.clip(v + j, 0.02, 0.98)), 3) for v, j in zip(base.traits, jit))
    return replace(base, card_id=f"{base.card_id}~v{k}", name=name,
                   persona=_persona(traits, base.speech_style, base.pace, base.linger),  # type: ignore[arg-type]
                   ties=(), variant_of=base.card_id)


def pick_world(world_id: Optional[str], rng: np.random.Generator, split: str = "train",
               include_micro: bool = False) -> WorldCanon:
    """Resolve ``world_id``; ``"random"`` draws uniformly from ``split`` (train by default; full worlds only
    unless ``include_micro``)."""
    if world_id is None or world_id == "random":
        ids = list_world_ids(split, include_micro)
        return ALL_WORLDS[ids[int(rng.integers(len(ids)))]]
    return get_world(world_id)


def assign_canon_cast(world_id: Optional[str], npc_specs: Sequence[tuple[str, Archetype]],
                      rng: np.random.Generator, fixed: Optional[Mapping[str, str]] = None,
                      split: str = "train", tie_affinity: float = 4.0, include_micro: bool = False) -> CanonBinding:
    """Bind scenario NPCs to character cards (deterministic in ``rng``).

    * ``npc_specs``: ``(npc_id, archetype)`` for every System-1/2-driven NPC (guards, merchants, civilians).
    * ``fixed``: optional ``{npc_id: card_id}`` pins (e.g. a contrastive observer and its tie partner).
    * Cards are drawn without replacement per archetype with *tie affinity*: a card tied (either way)
      to an already-cast card is ``tie_affinity`` times as likely, so small scenes still get named ties.
    * When the roster of an archetype is exhausted, deterministic seeded variants are minted (spare
      name, persona jittered by N(0, 0.06), no ties).
    """
    world = pick_world(world_id, rng, split, include_micro)
    fixed = dict(fixed or {})
    cards: dict[str, CharacterCard] = {}
    used: set[str] = set()
    used_names: set[str] = set()
    for nid, cid in sorted(fixed.items()):
        card = world.card(cid)
        cards[nid] = card
        used.add(cid)
        used_names.add(card.name)
    specs = sorted((nid, arch) for nid, arch in npc_specs if nid not in fixed and arch in CANON_ARCHETYPES)
    n_variant = 0
    for nid, arch in specs:
        pool = [c for c in world.cards_of(arch) if c.card_id not in used]
        if not pool:
            base_pool = world.cards_of(arch)
            base = base_pool[int(rng.integers(len(base_pool)))]
            card = _variant(world, base, n_variant, used_names, rng)
            n_variant += 1
        else:
            cast = {c.card_id for c in cards.values()}
            weights = np.array([tie_affinity if (any(t.target_card_id in cast for t in c.ties) or any(
                any(t.target_card_id == c.card_id for t in other.ties) for other in cards.values())) else 1.0
                for c in pool], dtype=float)
            card = pool[int(rng.choice(len(pool), p=weights / weights.sum()))]
        cards[nid] = card
        used.add(card.card_id)
        used_names.add(card.name)
    return CanonBinding(world, cards)


def apply_canon_cast(h: Any, binding: CanonBinding) -> CanonBinding:
    """Seed a :class:`~npc_bench.scheduler.TickHarness` from a binding - numbers only for System 1.

    Replaces each bound NPC's ``PersonaVector`` with its card's persona, seeds
    ``BehavioralMemoryGraph`` ties toward co-present partners and attaches the binding to the harness
    so the KV formatter can render L1/L2/L3 canon text for System 2.
    """
    for nid, card in binding.cards.items():
        agent = h.agents.get(nid)
        if agent is None:
            raise KeyError(f"binding names unknown NPC {nid!r}")
        if agent.archetype is not card.archetype:
            raise ValueError(f"{nid} is a {agent.archetype.value} but card {card.card_id} is a {card.archetype.value}")
        agent.profile = replace(agent.profile, persona=card.persona)
        internal = getattr(agent, "internal", None)
        if internal is not None:
            internal.set_persona(card.persona)
        for pt in binding.present_ties(nid):
            agent.memory.seed_tie(pt.npc_id, pt.tie.relation_type, pt.tie.trust, pt.tie.fear, pt.tie.grudge)
    h.bind_canon(binding)
    return binding


def canon_audit(include_micro: bool = False) -> dict[str, Any]:
    """Structural statistics over every full world (and the micro-worlds with ``include_micro``)."""
    out: dict[str, Any] = {}
    for wid, w in (ALL_WORLDS if include_micro else WORLDS).items():
        styles = {s: sum(1 for c in w.roster if c.speech_style == s) for s in SPEECH_STYLES}
        out[wid] = {
            "split": w.split, "tier": w.tier, "cards": len(w.roster),
            "by_archetype": {a.value: len(w.cards_of(a)) for a in CANON_ARCHETYPES},
            "mundane_frac": sum(1 for c in w.roster if c.stake_kind == "mundane") / len(w.roster),
            "styles": styles,
            "polarity": {"+1": sum(1 for c in w.roster if c.polarity > 0), "-1": sum(1 for c in w.roster
                                                                                if c.polarity < 0)},
            "ties": sum(len(c.ties) for c in w.roster),
            "pace": {"min": min(c.pace for c in w.roster), "max": max(c.pace for c in w.roster),
                     "mean": round(sum(c.pace for c in w.roster) / len(w.roster), 3)},
            "linger": {"min": min(c.linger for c in w.roster), "max": max(c.linger for c in w.roster),
                       "mean": round(sum(c.linger for c in w.roster) / len(w.roster), 3)},
            "routine_stops": {"min": min(len(c.routine) for c in w.roster), "max": max(len(c.routine) for c in w.roster)},
            "activity_spots": len(w.activity_spots),
            "l1_tokens": approx_tokens(render_world_block(w)),
            "l2_tokens": {a.value: approx_tokens(render_faction_block(f)) for a, f in w.factions.items()},
        }
    return out


__all__ = [
    "ALL_WORLDS", "MICRO_WORLDS", "MICRO_TRAIN_WORLDS", "MICRO_HOLDOUT_WORLDS", "MICRO_BASE_FORBIDDEN",
    "MODERN_FULL_WORLDS", "TIERS", "WORLD_FILTERS", "ASHFALL", "BAYVIEW", "BAYVIEW_SPOTS", "CANON_ARCHETYPES", "derive_pace_linger", "derive_routine", "CanonBinding", "CharacterCard", "FactionCanon", "HOLDOUT_WORLDS", "PresentTie",
    "REDROCK", "RING4", "SALTMERE", "SECTOR9", "SPEECH_STYLES", "SocialTie", "TRAIN_WORLDS", "WORLDS", "WorldCanon",
    "apply_canon_cast", "approx_tokens", "assign_canon_cast", "canon_audit", "forbidden_terms_for", "get_world",
    "list_world_ids", "name_registry", "norm_term", "pick_world", "render_card_block", "render_faction_block",
    "render_scene_delta", "render_world_block", "resolve_worlds", "role_boundary_line",
]

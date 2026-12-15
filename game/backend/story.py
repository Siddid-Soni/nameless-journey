"""CURFEW CONSPIRACY: canon story, per-NPC goals & secrets, and NPC-discretion branching for SALTMERE.

Design rules
------------
* **Zero telepathy.**  An NPC's L3 story block only ever carries (a) its *own* canon secret (its card's
  ``personal_stake``), (b) items Kael showed / handed to *it*, and (c) facts it witnessed or overheard
  (``StoryDirector.npc_learned``).  No other NPC's secret is ever formatted into its prompt.
* **NPC discretion decides branches.**  ``evaluate_npc_decision`` reads what the NPC's System 2 actually
  committed - its ``game_action``, ``stance``, spoken line - plus its private relationship to Kael and who it
  believes is within earshot.  The engine merely applies the returned effects.
* **KV-prefix safe.**  Story context is formatted for ``L3_private_tail`` only (see ``format_npc_story_l3``).
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping, Optional, Sequence

from npc_bench.canon_pack import get_world

from .items import ITEM_CATALOG
from .world_builder import CAST_ORDER, SPRITE_ARCHETYPE_BY_CARD

# ==============================================================================================
# Portraits
# ==============================================================================================
PORTRAIT_KEY_BY_CARD: dict[str, str] = {
    "sw_g_ysolde": "ysolde",
    "sw_m_osric": "osric",
    "sw_c_brannoc": "brannoc",
    "sw_m_liesel": "liesel",
    "sw_g_corwen": "corwen",
    "sw_c_magda": "magda",
}


def portrait_key(npc_id: str) -> str:
    return PORTRAIT_KEY_BY_CARD.get(npc_id) or SPRITE_ARCHETYPE_BY_CARD.get(npc_id, "townsfolk")


# ==============================================================================================
# Branches, acts, endings
# ==============================================================================================
BRANCH_IDS: tuple[str, ...] = (
    "watch_reckoning", "dockers_reckoning", "guild_enforcer", "smugglers_cove", "martial_curfew",
)
BRANCH_TITLES: dict[str, str] = {
    "watch_reckoning": "Watch Reckoning",
    "dockers_reckoning": "Bread for the Quays",
    "guild_enforcer": "Guild's Iron Tally",
    "smugglers_cove": "Tidewater Shadows",
    "martial_curfew": "Blood on the Cobbles",
}
ENDING_TITLES: dict[str, str] = {
    "watch_reckoning": "Watch Reckoning: The Sealed Tallies",
    "dockers_reckoning": "Bread for the Quays: The Dockers' March",
    "guild_enforcer": "Guild's Iron Tally: Gold Over Grain",
    "smugglers_cove": "Tidewater Shadows: The Quiet Pier",
    "martial_curfew": "Blood on the Cobbles: Curfew by Blade",
}
BRANCH_SUMMARIES: dict[str, str] = {
    "": "Barley barges sank three weeks ago. Talk to locals, uncover Osric's tallies, or pick a side before the curfew bell.",
    "watch_reckoning": "Sergeant Ysolde has hard proof of Osric's hoard and moves to bring the Harbor Guild to account.",
    "dockers_reckoning": "Brannoc Tull rallies the ration line toward the Bonded Grain Shed to feed Saltmere Wharf.",
    "guild_enforcer": "Osric Fenn has bought your loyalty; Guild silver and Harl's truncheon hold the quays in iron order.",
    "smugglers_cove": "Eastern-pier runners, forged writs, and Teodric Marr's debt weave a quiet pact beneath the lantern-light.",
    "martial_curfew": "Blood spilled on Saltmere cobbles. The curfew bell tolls and Watch blades hunt your last known position.",
}
ENDING_EPILOGUES: dict[str, str] = {
    "watch_reckoning": "With Liesel's cooked tallies sealed into Watch evidence, Ysolde Marr unbarred the Bonded Grain Shed under lantern light. Osric Fenn was led away in irons, Harl's purse fell quiet, and the ration line broke bread by dawn.",
    "dockers_reckoning": "Hook-gangs poured onto the plaza behind Brannoc Tull as the iron shed gate swung wide. Sacks of Guild-hoarded barley passed hand to hand down the slipway while the Watch held back from a harbor it could no longer cow.",
    "guild_enforcer": "Liesel's ledger vanished into Osric's hearth, and thirty silver weighed heavy in your coat. By curfew bell the ration line stood empty under Harl's truncheon—order kept, at the Guild's price.",
    "smugglers_cove": "No bell rang over the eastern pier tonight. Between Corwen's stamped writs, Magda's runners, and Ysolde's silence over her brother Teodric, Saltmere's real trade moved unseen on the slack tide.",
    "martial_curfew": "The curfew bell echoed across shuttered stalls and slick red cobbles. Whether feared or hunted, your blade broke the fragile truce holding Saltmere Wharf together.",
}
ENDING_DECIDERS: dict[str, list[str]] = {
    "watch_reckoning": ["Ysolde Marr", "Liesel Brand"],
    "dockers_reckoning": ["Brannoc Tull", "Nessa Quill"],
    "guild_enforcer": ["Osric Fenn", "Harl Dunmore"],
    "smugglers_cove": ["Magda Orrin", "Corwen Hale", "Ysolde Marr"],
    "martial_curfew": ["Ysolde Marr", "Harbor Watch"],
}
ACT_TITLES: dict[int, str] = {1: "Before the Bell", 2: "The Turning Tide", 3: "Curfew's End"}

GUARD_IDS: tuple[str, ...] = ("sw_g_ysolde", "sw_g_harl", "sw_g_pell", "sw_g_corwen")
WATCHMEN_OTHER_THAN_YSOLDE: frozenset[str] = frozenset({"sw_g_harl", "sw_g_pell", "sw_g_corwen"})
DOCKER_FIGHTERS: tuple[str, ...] = ("sw_c_brannoc", "sw_c_aldo")
MERCHANT_IDS: tuple[str, ...] = ("sw_m_osric", "sw_m_wenna", "sw_m_bram", "sw_m_hesk", "sw_m_liesel")
CRACKDOWN_SURVIVE_TICKS = 90 * 30
PRESENTATION_WINDOW_TICKS = 20 * 30
L3_STORY_MAX_CHARS = 470               # ~117 tokens

# ==============================================================================================
# Per-NPC canon story profiles (all 16)
# ==============================================================================================
@dataclass(frozen=True)
class NpcStoryProfile:
    npc_id: str
    allegiance: str              # watch | guild | dockers | smugglers | neutral
    initial_goal: str
    secret: str
    goal_by_branch: Mapping[str, str]
    discretion_stance: str

    def goal_for(self, branch: Optional[str]) -> str:
        if branch and branch in self.goal_by_branch:
            return self.goal_by_branch[branch]
        return self.initial_goal


_STORY_SPECS: dict[str, dict[str, Any]] = {
    "sw_g_ysolde": dict(
        allegiance="watch",
        initial_goal="Hold the curfew line and keep the bonded shed sealed until proof of wrongdoing surfaces.",
        goal_by_branch={
            "watch_reckoning": "Arrest Osric Fenn on Liesel's ledger and strip Harl of his badge.",
            "dockers_reckoning": "Keep the dockers' march from turning into a riot at the shed.",
            "guild_enforcer": "Sense the Guild's silver in her own Watch and find who sold the dockers out.",
            "smugglers_cove": "Keep Teodric's name off any raid sheet without breaking her oath in public.",
            "martial_curfew": "Hunt down the courier who bloodied her Watchmen and restore order by force.",
        },
        discretion_stance="By-the-book; acts on hard proof only if she trusts Kael. Speaks of Teodric only when no Watchman can overhear.",
    ),
    "sw_g_harl": dict(
        allegiance="guild",
        initial_goal="Pocket Osric's silver and keep every eye off the bonded sheds.",
        goal_by_branch={
            "watch_reckoning": "Save his own skin before the sergeant pins Osric's bribes on him.",
            "dockers_reckoning": "Hide behind the lantern-post while the dockers march.",
            "guild_enforcer": "Enforce the Guild's curfew and earn a fatter purse from Osric.",
            "martial_curfew": "Join the crackdown loudly enough that nobody asks about his purse.",
        },
        discretion_stance="Venal and cowardly; sells information for silver but only when Ysolde cannot overhear.",
    ),
    "sw_g_pell": dict(
        allegiance="watch",
        initial_goal="Pass his probation report and win Sergeant Ysolde's approval.",
        goal_by_branch={
            "watch_reckoning": "Help his sergeant seize the hoarded barley by the book.",
            "dockers_reckoning": "Keep the march peaceful and nobody hurt on his watch.",
            "guild_enforcer": "Obey the curfew orders even though the hoarding smells wrong.",
            "smugglers_cove": "Report anything odd on the eastern pier to Ysolde.",
            "martial_curfew": "Stand with the Watch and survive the crackdown.",
        },
        discretion_stance="Earnest and talkative; shares what he saw freely but defers every real decision to Ysolde.",
    ),
    "sw_g_corwen": dict(
        allegiance="smugglers",
        initial_goal="Keep selling forged writs after the bell without the sergeant noticing.",
        goal_by_branch={
            "watch_reckoning": "Bury his writ-selling before Ysolde's audit reaches the gate.",
            "smugglers_cove": "Keep the eastern-pier runners moving and the coin flowing.",
            "guild_enforcer": "Sell writs to whoever wins the night.",
            "martial_curfew": "Play the loyal Watchman during the crackdown.",
        },
        discretion_stance="Sells anything for silver, but only away from Ysolde's ears; never admits the writs aloud.",
    ),
    "sw_m_osric": dict(
        allegiance="guild",
        initial_goal="Keep the barley sealed and the tallies clean on paper until prices peak.",
        goal_by_branch={
            "watch_reckoning": "Burn whatever proof remains and buy a way out of the Watch-house.",
            "dockers_reckoning": "Bar the shed against Brannoc's march and call for Harl.",
            "guild_enforcer": "Seal the curfew with Harl and crush the dockers' raid.",
            "smugglers_cove": "Keep the smugglers' trouble far from his bonded shed.",
            "martial_curfew": "Hide behind the Watch's blades and protect the hoard.",
        },
        discretion_stance="Transactional and paranoid; pays well for loyalty or proof, never confesses with witnesses near.",
    ),
    "sw_m_wenna": dict(
        allegiance="neutral",
        initial_goal="Sell the last of the morning catch and slip Nessa's children a herring.",
        goal_by_branch={
            "dockers_reckoning": "Feed the marchers from her stall and cheer them on.",
            "guild_enforcer": "Keep her head down while the Guild tightens its grip.",
            "martial_curfew": "Shutter her stall and keep out of the bloodshed.",
        },
        discretion_stance="Honest and warm-hearted; gossips freely about bread prices but never informs on the poor.",
    ),
    "sw_m_bram": dict(
        allegiance="smugglers",
        initial_goal="Move Magda's smuggled crates behind his tar barrels before the Watch looks.",
        goal_by_branch={
            "watch_reckoning": "Hide his tar barrels before the Watch's audit spreads.",
            "smugglers_cove": "Fence the new runs and keep Kael sweet.",
            "martial_curfew": "Bolt his stall and pray the Watch is too busy for barrels.",
        },
        discretion_stance="Shifty fence; trades quietly with trusted buyers and denies everything when the Watch is near.",
    ),
    "sw_m_hesk": dict(
        allegiance="neutral",
        initial_goal="Close before the rain and sell her last loaves before they go soft.",
        goal_by_branch={
            "dockers_reckoning": "Bake for the march if the barley comes back to the quay.",
            "martial_curfew": "Close up and stay alive.",
        },
        discretion_stance="Tired but fair; sells to anyone polite and stays out of Guild politics.",
    ),
    "sw_m_liesel": dict(
        allegiance="guild",
        initial_goal="Decide whether to trust anyone with her proof of Osric's cooked tallies.",
        goal_by_branch={
            "watch_reckoning": "See Osric answer to the Watch for the hoard she documented.",
            "guild_enforcer": "Hide from Osric now that her ledger has been betrayed to him.",
            "dockers_reckoning": "Quietly confirm the hoard numbers for the dockers.",
            "martial_curfew": "Keep the ledger safe while blades are out.",
        },
        discretion_stance="Scrupulous but frightened; hands over proof only to someone she trusts and never within Osric's earshot.",
    ),
    "sw_c_brannoc": dict(
        allegiance="dockers",
        initial_goal="Break into the bonded shed tonight and feed the ration line.",
        goal_by_branch={
            "dockers_reckoning": "Lead the dockers' march and make Osric open the hoard.",
            "watch_reckoning": "Make sure the seized barley reaches the ration line, not Watch bellies.",
            "guild_enforcer": "Find the rat who sold out his raid and make them pay.",
            "martial_curfew": "Keep his crew off the Watch's blades.",
        },
        discretion_stance="Blunt agitator; trusts deeds over words, rallies the crew for anyone who feeds the quay.",
    ),
    "sw_c_nessa": dict(
        allegiance="dockers",
        initial_goal="Keep her children fed and hide the confiscated barley she took.",
        goal_by_branch={
            "dockers_reckoning": "Tell the ration line who brought the grain back.",
            "guild_enforcer": "Keep her children hidden from the Guild's curfew patrols.",
            "martial_curfew": "Get her children indoors before the blades come out.",
        },
        discretion_stance="Fearful mother; grateful to anyone who feeds her family, silent toward the Watch.",
    ),
    "sw_c_aldo": dict(
        allegiance="dockers",
        initial_goal="Find a seat by the tavern fire and someone to hear his storm story.",
        goal_by_branch={
            "dockers_reckoning": "March with the dockers one last time.",
            "guild_enforcer": "Stand with Brannoc's crew against the Guild's curfew.",
            "martial_curfew": "Get out of the way of the crackdown.",
        },
        discretion_stance="Grumbling old salt; talks freely about storms and wrecks, distrusts the Guild.",
    ),
    "sw_c_sorcha": dict(
        allegiance="neutral",
        initial_goal="Shut the tavern before curfew so the Watch can't fine her again.",
        goal_by_branch={
            "martial_curfew": "Bar the tavern door and shelter whoever she can.",
            "dockers_reckoning": "Pour ale for the marchers and keep the peace.",
        },
        discretion_stance="Hurried and wary of the Watch; serves anyone with coin and repeats little.",
    ),
    "sw_c_eamon": dict(
        allegiance="watch",
        initial_goal="Sell docker gossip to the Watch for a hot meal.",
        goal_by_branch={
            "dockers_reckoning": "Hide from Brannoc now that his informing is known.",
            "guild_enforcer": "Sell the dockers' plans to the Guild for a better meal.",
            "martial_curfew": "Point the Watch toward whoever started the bloodshed.",
        },
        discretion_stance="Nervous informer; trades whispers for food and lies if Brannoc might overhear.",
    ),
    "sw_c_magda": dict(
        allegiance="smugglers",
        initial_goal="Keep lookout for the eastern-pier runners from behind her eel barrels.",
        goal_by_branch={
            "smugglers_cove": "Recruit Kael as a courier and keep the pier quiet.",
            "watch_reckoning": "Lie low until the Watch's audit blows over.",
            "martial_curfew": "Pull the runners off the pier until the blades are sheathed.",
        },
        discretion_stance="Sharp-eyed lookout; deals only in private, punishes loose tongues, values returned favours.",
    ),
    "sw_c_una": dict(
        allegiance="neutral",
        initial_goal="Sweep her net-loft and get her grandson home before the bell.",
        goal_by_branch={
            "martial_curfew": "Keep her grandson out of the fighting.",
            "dockers_reckoning": "Bless the marchers and mend their nets.",
        },
        discretion_stance="Proud matriarch; speaks plainly, protects family, keeps old feuds private.",
    ),
}


def _build_profiles() -> dict[str, NpcStoryProfile]:
    canon = get_world("saltmere_wharf")
    out: dict[str, NpcStoryProfile] = {}
    for nid in CAST_ORDER:
        spec = _STORY_SPECS[nid]
        card = canon.card(nid)
        out[nid] = NpcStoryProfile(
            npc_id=nid,
            allegiance=spec["allegiance"],
            initial_goal=spec["initial_goal"],
            secret=card.personal_stake,             # the canon secret: this card's own personal stake
            goal_by_branch=dict(spec["goal_by_branch"]),
            discretion_stance=spec["discretion_stance"],
        )
    return out


NPC_STORY_PROFILES: dict[str, NpcStoryProfile] = _build_profiles()

# ==============================================================================================
# Decision context & effects
# ==============================================================================================
HOSTILE_CMDS: frozenset[str] = frozenset({"attack_lethal", "shove_or_brawl", "draw_weapon", "aim_warning"})
REJECT_CMDS: frozenset[str] = frozenset({"refuse_service", "close_shop", "report_crime", "pull_alarm"})
GENEROUS_CMDS: frozenset[str] = frozenset({"give_reward", "offer_favor", "unlock_door", "mark_map_location"})
REFUSAL_RE = re.compile(r"\b(not here|no deal|get out|clear off|keep your paper|keep it away|put that away)\b", re.I)

LEDGER_TOPIC_RE = re.compile(r"\b(ledger|tall(?:y|ies)|osric|proof|hoard\w*|books|cooked)\b", re.I)
RAID_TOPIC_RE = re.compile(r"\b(raid|break(?:ing)? in|break into|storm|plan\w*|tonight|shed)\b", re.I)
EAMON_EXPOSE_RE = re.compile(r"\b(inform\w*|snitch\w*|rat|sells? (?:docker )?gossip|watch'?s ear|spy|spies|tells? the watch)\b", re.I)
PACT_TOPIC_RE = re.compile(r"\b(pact|courier|runs?|runner|crates?|work for|join|deal|partner|cut|smuggl\w*)\b", re.I)
BRIBE_TOPIC_RE = re.compile(r"\b(silver|coin|bribe|look (?:the other )?way|blind eye|pay)\b", re.I)
GRAIN_TOPIC_RE = re.compile(r"\b(nessa|grain|barley|sack|fed|feed|bread)\b", re.I)


@dataclass
class DecisionContext:
    npc_id: str
    tick: int
    cmd: str = "none"
    cmd_target: str = ""
    cmd_value: float = 0.0
    stance: Mapping[str, float] = field(default_factory=dict)
    trust: float = 0.0                      # private relationship toward Kael
    grudge: float = 0.0
    fear: float = 0.0
    within_earshot: Sequence[str] = ()      # who THIS NPC believes can overhear it
    say: str = ""
    player_prompt: str = ""
    hostile: bool = False                   # currently in combat aggro against Kael
    downed: bool = False
    surrendered: bool = False
    player_items: frozenset[str] = frozenset()

    @property
    def stance_trust(self) -> float:
        return float(self.stance.get("trust", 0.45))

    @property
    def aggression(self) -> float:
        return float(self.stance.get("aggression", 0.0))

    @property
    def topic(self) -> str:
        return f"{self.player_prompt} {self.say}"


Effect = dict[str, Any]


def _fx(kind: str, **kw: Any) -> Effect:
    return {"kind": kind, **kw}


# ==============================================================================================
# Story director
# ==============================================================================================
class StoryDirector:
    """Tracks the Curfew Conspiracy and turns NPC discretion into story branches & endings."""

    def __init__(self, names_by_npc: Optional[Mapping[str, str]] = None) -> None:
        self.names = dict(names_by_npc or {})
        self.reset()

    def reset(self) -> None:
        self.act = 1
        self.branch: Optional[str] = None
        self.branches_entered: list[str] = []
        self.flags: set[str] = {"ledger_with_liesel"}
        self.endings: list[dict[str, Any]] = []
        self.presented: dict[str, tuple[str, str, int]] = {}         # nid -> (item_id, mode, tick)
        self.npc_items: dict[str, set[str]] = {}                       # key items handed to an NPC
        self.npc_learned: dict[str, list[str]] = {}                    # witnessed / overheard facts
        self.guards_downed: set[str] = set()
        self.locals_downed: set[str] = set()
        self.crackdown_start_tick: Optional[int] = None
        self.log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ queries
    def name(self, nid: str) -> str:
        return self.names.get(nid, nid)

    def profile(self, nid: str) -> NpcStoryProfile:
        return NPC_STORY_PROFILES[nid]

    def goal_for(self, nid: str) -> str:
        return NPC_STORY_PROFILES[nid].goal_for(self.branch) if nid in NPC_STORY_PROFILES else ""

    def has_ending(self, branch: str) -> bool:
        return any(e["id"] == branch for e in self.endings)

    def recent_presentation(self, nid: str, t: int) -> Optional[tuple[str, str]]:
        rec = self.presented.get(nid)
        if rec is None or t - rec[2] > PRESENTATION_WINDOW_TICKS:
            return None
        return rec[0], rec[1]

    def learn(self, nid: str, fact: str) -> None:
        facts = self.npc_learned.setdefault(nid, [])
        if fact not in facts:
            facts.append(fact)
            del facts[:-3]

    # ------------------------------------------------------------------ L3 formatting
    def format_npc_story_l3(self, nid: str, *, t: int, within_earshot: Iterable[str] = ()) -> str:
        """Compact (< 120 token) private story block for ``L3_private_tail`` - this NPC's knowledge only.

        Essentials (header, earshot privacy, presented item id) are never dropped; descriptive text is
        progressively shortened until the block fits ``L3_STORY_MAX_CHARS`` (~4 chars / token).
        """
        prof = NPC_STORY_PROFILES.get(nid)
        if prof is None:
            return ""
        branch = BRANCH_TITLES.get(self.branch or "", "none yet")
        header = f"[STORY] Act {self.act}: {ACT_TITLES[self.act]} | branch: {branch}"
        ears = [self.name(e) for e in within_earshot if e != nid and e != "player" and e in NPC_STORY_PROFILES]
        privacy = f"Overhearing you now: {', '.join(ears[:3])}." if ears else "No one else can overhear you."
        pres = self.recent_presentation(nid, t)
        item = ITEM_CATALOG.get(pres[0]) if pres is not None else None
        verb = ("handed you" if pres is not None and pres[1] == "give" else "showed you")
        learned = self.npc_learned.get(nid)

        def build(goal_w: int, secret_w: int, disc_w: int, desc_w: int, learn_w: int) -> str:
            lines = [header, f"Your goal: {_clip(self.goal_for(nid), goal_w)}",
                     f"Your private secret: {_clip(prof.secret, secret_w)}"]
            if item is not None:
                desc = f" - {_clip(item.desc, desc_w)}" if desc_w > 0 else ""
                lines.append(f"Kael just {verb}: {item.name} [{item.item_id}]{desc}")
            if learned and learn_w > 0:
                lines.append(f"You learned: {_clip(learned[-1], learn_w)}")
            disc = f"{_clip(prof.discretion_stance, disc_w)} " if disc_w > 0 else ""
            lines.append(f"Discretion: {disc}{privacy}")
            return "\n".join(lines)

        for widths in ((18, 18, 16, 12, 12), (14, 14, 12, 8, 10), (11, 12, 9, 0, 8), (9, 10, 6, 0, 6), (7, 8, 0, 0, 0)):
            block = build(*widths)
            if len(block) <= L3_STORY_MAX_CHARS:
                return block
        return block

    # ------------------------------------------------------------------ presentation bookkeeping
    def note_presented(self, nid: str, item_id: str, mode: str, t: int) -> None:
        self.presented[nid] = (item_id, mode, t)
        if mode == "give":
            self.npc_items.setdefault(nid, set()).add(item_id)

    # ------------------------------------------------------------------ helpers
    def _enter_branch(self, branch: str, t: int, why: str) -> list[Effect]:
        fx: list[Effect] = []
        if self.branch != branch:
            self.branch = branch
            if branch not in self.branches_entered:
                self.branches_entered.append(branch)
            self.act = max(self.act, 2)
            self.log.append({"tick": t, "branch": branch, "why": why})
            fx.append(_fx("branch", branch=branch, title=BRANCH_TITLES[branch], act=self.act, why=why))
        return fx

    def _unlock_ending(self, branch: str, t: int, why: str) -> list[Effect]:
        fx = self._enter_branch(branch, t, why)
        if not self.has_ending(branch):
            self.act = 3
            ending = {"id": branch, "title": ENDING_TITLES[branch], "tick": t, "why": why}
            self.endings.append(ending)
            fx.append(_fx("ending", ending_id=branch, title=ENDING_TITLES[branch], why=why, act=self.act))
        return fx

    @staticmethod
    def _trusting(ctx: DecisionContext) -> bool:
        if ctx.hostile or ctx.downed or ctx.cmd in HOSTILE_CMDS or ctx.cmd in REJECT_CMDS:
            return False
        if ctx.grudge >= 0.4 or REFUSAL_RE.search(ctx.say or ""):
            return False
        if ctx.cmd in GENEROUS_CMDS:
            return True
        return ctx.stance_trust >= 0.6 or (ctx.trust >= 0.2 and ctx.stance_trust >= 0.45)

    @staticmethod
    def _not_hostile(ctx: DecisionContext) -> bool:
        return not (ctx.hostile or ctx.downed or ctx.cmd in HOSTILE_CMDS or ctx.aggression >= 0.7)

    # ------------------------------------------------------------------ main evaluator
    def evaluate_npc_decision(self, ctx: DecisionContext) -> list[Effect]:
        """Turn one committed NPC decision (S2 output or reaction to a presented item) into story effects."""
        nid = ctx.npc_id
        if nid not in NPC_STORY_PROFILES or ctx.downed:
            return []
        pres = self.recent_presentation(nid, ctx.tick)
        item = pres[0] if pres else None
        mode = pres[1] if pres else ""
        handler = getattr(self, f"_decide_{nid.split('_', 2)[-1]}", None)
        fx: list[Effect] = handler(ctx, item, mode) if handler else []
        if item is not None and (fx or ctx.say):
            self.presented.pop(nid, None)                  # the NPC has answered the presentation
        return fx

    # ---- Watch -----------------------------------------------------------------------------
    def _decide_ysolde(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        t = ctx.tick
        if item == "cooked_ledger":
            if self._not_hostile(ctx) and ctx.trust > -0.15 and ctx.grudge < 0.4 and not REFUSAL_RE.search(ctx.say):
                self.flags |= {"ysolde_has_ledger", "osric_exposed", "harl_disgraced"}
                self.flags.discard("ledger_with_kael")
                fx = [
                    _fx("take_player_item", item_id="cooked_ledger", to=ctx.npc_id),
                    _fx("unlock_gate", by=ctx.npc_id),
                    _fx("give_player_item", item_id="watch_truncheon", by=ctx.npc_id),
                    _fx("give_player_item", item_id="guild_wharf_pass", by=ctx.npc_id),
                    _fx("npc_memory", npc_id="sw_m_osric", text="the Watch-Sergeant moved against my tallies", valence=-0.6),
                    _fx("journal", title="The Sealed Tallies",
                        text="Ysolde read Liesel's ledger line by line, unbarred the Bonded Shed and sent Pell for "
                             "irons: Osric Fenn and Harl Dunmore will answer to the Watch."),
                ]
                fx += self._unlock_ending("watch_reckoning", t, "Ysolde acted on Liesel's ledger")
                return fx
            return [_fx("journal", title="Ysolde Withholds Judgement",
                        text="Ysolde studied the ledger, then handed it back. She does not trust you enough yet.")]
        if item == "smuggler_manifest":
            watchers = [e for e in ctx.within_earshot if e in WATCHMEN_OTHER_THAN_YSOLDE]
            if watchers:
                self.flags.add("manifest_public")
                names = ", ".join(self.name(w) for w in watchers)
                return [_fx("journal", title="Too Many Ears",
                            text=f"With {names} listening, Ysolde cannot bury Teodric's name. She orders a "
                                 f"by-the-book watch on the eastern pier.")]
            if self._not_hostile(ctx) and ctx.grudge < 0.45:
                self.flags |= {"ysolde_compromised", "teodric_protected"}
                fx = [
                    _fx("take_player_item", item_id="smuggler_manifest", to=ctx.npc_id),
                    _fx("give_player_item", item_id="guild_wharf_pass", by=ctx.npc_id),
                    _fx("silver", amount=10, by=ctx.npc_id),
                    _fx("journal", title="The Quiet Pier",
                        text="Alone with you, Ysolde burned the manifest in the lantern flame. Teodric's debt "
                             "stays buried, and so does the eastern pier."),
                ]
                fx += self._unlock_ending("smugglers_cove", t, "Ysolde quietly compromised for Teodric")
                return fx
        return []

    def _decide_harl(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        t = ctx.tick
        if item == "cooked_ledger":
            return self._guild_takes_ledger(ctx, via_harl=True)
        if ctx.player_prompt and "brannoc" in ctx.player_prompt.lower() and RAID_TOPIC_RE.search(ctx.player_prompt) \
                and self._not_hostile(ctx) and "harl_told_raid" not in self.flags:
            self.flags.add("harl_told_raid")
            fx = [_fx("silver", amount=8, by=ctx.npc_id)]
            if "sw_m_osric" in ctx.within_earshot:
                self.learn("sw_m_osric", "Brannoc's dockers plan to break into the bonded shed tonight.")
                fx += self._guild_seals_curfew(ctx.npc_id, t, "Harl passed Brannoc's raid plan to Osric")
            else:
                fx += self._enter_branch("guild_enforcer", t, "Kael sold Brannoc's raid plan to Harl")
                fx.append(_fx("journal", title="A Watchman's Purse",
                              text="Harl pocketed the tip and slipped you 8 silver. Osric will want to hear it "
                                   "from your own mouth."))
            return fx
        return []

    def _decide_pell(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    def _decide_corwen(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        bribed = ctx.cmd == "accept_bribe" or (ctx.cmd == "unlock_door" and BRIBE_TOPIC_RE.search(ctx.player_prompt or ""))
        if bribed and "sw_g_ysolde" not in ctx.within_earshot and "corwen_bought" not in self.flags:
            self.flags.add("corwen_bought")
            fx = []
            if self.branch is None:
                fx += self._enter_branch("smugglers_cove", ctx.tick, "Corwen took Kael's silver behind Ysolde's back")
            fx.append(_fx("journal", title="A Gate Watchman Bought",
                          text="Corwen pocketed your silver well out of Ysolde's hearing. Magda's runners "
                               "trust whoever Corwen trusts."))
            return fx
        return []

    # ---- Guild ----------------------------------------------------------------------------
    def _guild_seals_curfew(self, by: str, t: int, why: str) -> list[Effect]:
        self.flags |= {"guild_pact", "dockers_betrayed"}
        fx = [
            _fx("silver", amount=30, by="sw_m_osric"),
            _fx("give_player_item", item_id="guild_wharf_pass", by="sw_m_osric"),
            _fx("set_beat", beat="dusk_curfew"),
            _fx("hostile", npc_ids=list(DOCKER_FIGHTERS), reason="guild_enforcer"),
            _fx("npc_memory", npc_id="sw_c_brannoc", text="the courier sold my crew to the Guild", valence=-0.9),
            _fx("journal", title="Gold Over Grain",
                text="Osric counted thirty silver into your palm and sent Harl to ring the bell early. "
                     "The dockers know who sold them."),
        ]
        return fx + self._unlock_ending("guild_enforcer", t, why)

    def _guild_takes_ledger(self, ctx: DecisionContext, *, via_harl: bool = False) -> list[Effect]:
        if not self._not_hostile(ctx):
            return []
        self.flags |= {"liesel_betrayed"}
        self.flags.discard("ledger_with_kael")
        fx = [
            _fx("take_player_item", item_id="cooked_ledger", to=ctx.npc_id),
            _fx("npc_memory", npc_id="sw_m_liesel", text="the courier handed my ledger to Osric", valence=-0.95,
                witnessed_only=True),
        ]
        return fx + self._guild_seals_curfew(ctx.npc_id, ctx.tick, "Kael handed Liesel's ledger to the Guild")

    def _decide_osric(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        if item == "cooked_ledger":
            return self._guild_takes_ledger(ctx)
        if ctx.player_prompt and "brannoc" in ctx.player_prompt.lower() and RAID_TOPIC_RE.search(ctx.player_prompt) \
                and self._not_hostile(ctx) and not self.has_ending("guild_enforcer"):
            return self._guild_seals_curfew(ctx.npc_id, ctx.tick, "Kael snitched Brannoc's raid plan to Osric")
        return []

    def _decide_liesel(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        if "ledger_with_liesel" not in self.flags or "cooked_ledger" in ctx.player_items:
            return []
        on_topic = bool(LEDGER_TOPIC_RE.search(ctx.topic)) or ctx.cmd in ("give_reward", "offer_favor")
        if not on_topic:
            return []
        if "sw_m_osric" in ctx.within_earshot:
            if "liesel_silenced" not in self.flags:
                self.flags.add("liesel_silenced")
                return [_fx("journal", title="Eyes on Osric",
                            text="Liesel's gaze flicked to Osric Fenn and she clammed up. She will not speak "
                                 "of tallies where he can hear.")]
            return []
        if not self._trusting(ctx):
            return []
        self.flags.discard("ledger_with_liesel")
        self.flags |= {"liesel_gave_ledger", "ledger_with_kael"}
        fx = [
            _fx("give_player_item", item_id="cooked_ledger", by=ctx.npc_id),
            _fx("journal", title="Liesel's Ledger",
                text="Out of Osric's hearing, Liesel pressed her cooked-tally ledger into your hands. Sergeant "
                     "Ysolde is the one person who might act on it - or Osric would pay to bury it."),
        ]
        return fx + self._enter_branch("watch_reckoning", ctx.tick, "Liesel trusted Kael with her ledger")

    def _decide_wenna(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    def _decide_bram(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    def _decide_hesk(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    # ---- Dockers --------------------------------------------------------------------------
    def _dockers_march(self, ctx: DecisionContext, why: str) -> list[Effect]:
        self.flags |= {"dockers_marching"}
        fx = [
            _fx("set_beat", beat="strike_march"),
            _fx("give_player_item", item_id="belaying_pin", by="sw_c_brannoc"),
            _fx("npc_intent", npc_id="sw_c_brannoc", intent="approach", target_id="sw_m_osric"),
            _fx("npc_memory", npc_id="sw_m_osric", text="the dockers are marching on my shed", valence=-0.7,
                witnessed_only=True),
            _fx("journal", title="The Dockers' March",
                text="Brannoc hefted the barley onto his shoulder, pressed his belaying pin into your hand and "
                     "roared for the hook-gangs. The march turns toward Osric's shed."),
        ]
        return fx + self._unlock_ending("dockers_reckoning", ctx.tick, why)

    def _decide_brannoc(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        if self.has_ending("dockers_reckoning") or not self._not_hostile(ctx) or ctx.grudge >= 0.45:
            return []
        if REFUSAL_RE.search(ctx.say or ""):
            return []
        if item == "bonded_grain_sack":
            fx: list[Effect] = []
            if mode == "give":
                fx.append(_fx("take_player_item", item_id="bonded_grain_sack", to=ctx.npc_id))
            return fx + self._dockers_march(ctx, "Kael brought the hoarded barley to Brannoc")
        prompt = ctx.player_prompt or ""
        low = prompt.lower()
        if "eamon" in low and EAMON_EXPOSE_RE.search(prompt):
            self.flags.add("eamon_exposed")
            self.learn("sw_c_brannoc", "Eamon the lamplighter sells docker gossip to the Watch.")
            return self._dockers_march(ctx, "Kael exposed Eamon the informer to Brannoc")
        knows_fed = "brannoc_heard_grain" in self.flags
        if "nessa_fed" in self.flags and (knows_fed or GRAIN_TOPIC_RE.search(prompt)):
            self.learn("sw_c_brannoc", "Kael fed Nessa's children with Guild barley.")
            return self._dockers_march(ctx, "Brannoc learned Kael fed Nessa's family")
        return []

    def _decide_nessa(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        if item != "bonded_grain_sack" or mode != "give" or "nessa_fed" in self.flags:
            return []
        if ctx.hostile or ctx.downed:
            return []
        self.flags.add("nessa_fed")
        fx: list[Effect] = [
            _fx("take_player_item", item_id="bonded_grain_sack", to=ctx.npc_id),
            _fx("journal", title="Bread for Nessa",
                text="Nessa wept over the barley sack. Her children will eat tonight - and the ration line will "
                     "hear who brought it."),
        ]
        fx += self._enter_branch("dockers_reckoning", ctx.tick, "Kael fed Nessa's family")
        if "sw_c_brannoc" in ctx.within_earshot:
            # Brannoc overheard it himself (zero telepathy: only because he was within Nessa's earshot)
            self.flags.add("brannoc_heard_grain")
            self.learn("sw_c_brannoc", "Kael fed Nessa's children with Guild barley.")
            fx += self._dockers_march(ctx, "Brannoc overheard Nessa thank Kael for the barley")
        return fx

    def _decide_aldo(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    def _decide_sorcha(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    def _decide_eamon(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    # ---- Smugglers ------------------------------------------------------------------------
    def _decide_magda(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        if self.has_ending("smugglers_cove") or not self._not_hostile(ctx) or ctx.grudge >= 0.45:
            return []
        t = ctx.tick
        if item == "smuggler_manifest":
            self.flags |= {"smuggler_pact"}
            fx = [
                _fx("take_player_item", item_id="smuggler_manifest", to=ctx.npc_id),
                _fx("silver", amount=12, by=ctx.npc_id),
                _fx("give_player_item", item_id="guild_wharf_pass", by=ctx.npc_id),
                _fx("journal", title="Crowned a Courier",
                    text="Magda tucked the manifest back into her eel barrel and counted out twelve silver. "
                         "\"Corwen's writs and my runners - you carry for us now.\""),
            ]
            return fx + self._unlock_ending("smugglers_cove", t, "Kael returned the manifest and joined Magda's runners")
        if ctx.player_prompt and PACT_TOPIC_RE.search(ctx.player_prompt) and self._trusting(ctx) and \
                ({"corwen_bought", "found_smuggler_manifest"} & self.flags):
            self.flags |= {"smuggler_pact"}
            fx = [
                _fx("silver", amount=12, by=ctx.npc_id),
                _fx("journal", title="A Shadow Pact",
                    text="Magda weighed you up behind her eel barrels and agreed: you run the pier for her now."),
            ]
            return fx + self._unlock_ending("smugglers_cove", t, "Magda struck a shadow pact with Kael")
        return []

    def _decide_una(self, ctx: DecisionContext, item: Optional[str], mode: str) -> list[Effect]:
        return []

    # ------------------------------------------------------------------ world events
    def on_world_flag(self, flag: str, t: int) -> list[Effect]:
        """Interactables & pickups (``found_smuggler_manifest``, ``inspected_grain_hoard`` ...)."""
        if flag in self.flags:
            return []
        self.flags.add(flag)
        fx: list[Effect] = []
        if flag == "found_smuggler_manifest" and self.branch is None:
            fx += self._enter_branch("smugglers_cove", t, "Kael found the eastern-pier manifest")
        return fx

    def on_npc_downed(self, nid: str, t: int, *, is_guard: bool) -> list[Effect]:
        (self.guards_downed if is_guard else self.locals_downed).add(nid)
        fx: list[Effect] = []
        if "martial_curfew" not in self.flags and (len(self.guards_downed) >= 2 or len(self.locals_downed) >= 3):
            self.flags.add("martial_curfew")
            self.crackdown_start_tick = t
            fx += self._enter_branch("martial_curfew", t, "Kael left Watchmen / locals bleeding on the cobbles")
            fx += [
                _fx("set_beat", beat="dusk_curfew"),
                _fx("curfew_bell"),
                _fx("hostile", npc_ids=list(GUARD_IDS), reason="martial_curfew"),
                _fx("shutter_stalls", npc_ids=list(MERCHANT_IDS)),
                _fx("journal", title="The Bell Tolls for Blood",
                    text="The curfew bell hammers from the lantern-post. The Watch draws steel and hunts your last "
                         "known position; every stall on the plaza slams shut."),
            ]
        if "martial_curfew" in self.flags and nid == "sw_g_ysolde" and not self.has_ending("martial_curfew"):
            fx += self._unlock_ending("martial_curfew", t, "Ysolde fell on the cobbles")
        return fx

    def tick(self, t: int, *, player_downed: bool) -> list[Effect]:
        if self.crackdown_start_tick is None or self.has_ending("martial_curfew"):
            return []
        if player_downed:
            self.crackdown_start_tick = t                  # the hunt restarts when Kael wakes
            return []
        if t - self.crackdown_start_tick >= CRACKDOWN_SURVIVE_TICKS:
            return self._unlock_ending("martial_curfew", t, "Kael survived the Watch's crackdown")
        return []

    # ------------------------------------------------------------------ objectives / wire
    def objectives(self, player_items: Iterable[str] = ()) -> list[str]:
        have = set(player_items)
        out: list[str] = []
        if "ledger_with_liesel" in self.flags:
            out.append("Earn Liesel Brand's trust - away from Osric's ears - and learn what she knows.")
        if "cooked_ledger" in have:
            out.append("Decide who gets Liesel's ledger: Sergeant Ysolde... or Osric Fenn.")
        if "bonded_grain_sack" in have:
            out.append("Bring the hoarded barley to Nessa Quill or Brannoc Tull.")
        elif "inspected_grain_hoard" not in self.flags:
            out.append("Find a way into the Bonded Grain Shed (a keyholder, a bribe - or a key).")
        if "smuggler_manifest" in have:
            out.append("Show the manifest to Ysolde in private - or return it to Magda.")
        elif "found_smuggler_manifest" not in self.flags:
            out.append("Search the eastern pier after dusk.")
        if self.crackdown_start_tick is not None and not self.has_ending("martial_curfew"):
            out.append("Survive the Watch's crackdown.")
        return out[:4]

    def latest_ending_wire(self) -> Optional[dict[str, Any]]:
        if not self.endings:
            return None
        e = self.endings[-1]
        bid = str(e.get("id") or "")
        return {
            "id": bid,
            "title": str(e.get("title") or ENDING_TITLES.get(bid, bid)),
            "epilogue": ENDING_EPILOGUES.get(bid, str(e.get("why") or "")),
            "branch": bid,
            "decided_by": list(ENDING_DECIDERS.get(bid, [])),
        }

    def to_wire(self, player_items: Iterable[str] = (), *, factions: Optional[Mapping[str, int]] = None) -> dict[str, Any]:
        branch_key = self.branch or ""
        return {
            "act": self.act,
            "act_title": ACT_TITLES[self.act],
            "branch": self.branch,
            "branch_title": BRANCH_TITLES.get(branch_key, "Shadows Before the Bell"),
            "summary": BRANCH_SUMMARIES.get(branch_key, BRANCH_SUMMARIES[""]),
            "factions": dict(factions) if factions is not None else {"watch": 0, "guild": 0, "dockers": 0, "smugglers": 0},
            "branches_entered": list(self.branches_entered),
            "endings": [dict(e) for e in self.endings],
            "ending": self.latest_ending_wire(),
            "flags": sorted(self.flags),
            "objectives": self.objectives(player_items),
            "guards_downed": len(self.guards_downed),
            "locals_downed": len(self.locals_downed),
        }


def _clip(text: str, max_words: int) -> str:
    words = (text or "").split()
    if len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(",;:.") + "..."

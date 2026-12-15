"""Non-blocking System 2 worker + live LocalSystem2Brain / canon SaltmereMockBrain."""
from __future__ import annotations

import itertools
import json
import math
import queue
import re
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Mapping, Optional, Sequence

from npc_bench.canon_pack import CharacterCard, WorldCanon
from npc_bench.interfaces import BaseSystem2Brain, System2Request
from npc_bench.open_play import MAX_RECENT_DIALOGUE, format_recent_dialogue, inject_l3_context
from npc_bench.s2_data_pipeline import parse_sample
from npc_bench.types import Archetype, EscalationStage, GameAction, IntentPacket, normalize_stance

# Auto-discovered checkpoint paths (v4_cal GGUF via llama.cpp preferred if present, else NF4 -> v4 -> v2)
DEFAULT_MODEL_CANDIDATES: tuple[str, ...] = (
    "checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf",
    "checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_nf4",
    "checkpoints/exp_qwen3_4b_v4/s2_dpo_v4_nf4",
    "checkpoints/exp_qwen3_4b_v2/s2_dpo_nf4",
)
DEFAULT_PERSONA_BANK_CANDIDATES: tuple[str, ...] = (
    "checkpoints/exp_qwen3_4b_v4_cal/persona_bank_v4.pt",
    "checkpoints/exp_qwen3_4b_v4/persona_bank_v4.pt",
    "checkpoints/exp_qwen3_4b_v2/persona_bank.pt",
)


def resolve_checkpoint(explicit: Optional[str], candidates: Sequence[str], repo_root: Path) -> Optional[str]:
    if explicit:
        p = Path(explicit)
        if not p.is_absolute():
            p = repo_root / p
        return str(p) if p.exists() else explicit
    for rel in candidates:
        p = repo_root / rel
        if p.exists():
            return str(p)
    return None


@dataclass
class S2CompletedResult:
    npc_id: str
    request_tick: int
    priority: int
    packet: IntentPacket
    thought: str
    decode_ms: float
    hidden_vec: Optional[Any] = None
    player_prompt: str = ""
    raw_json: Optional[dict[str, Any]] = None
    forced_direct: bool = False


class NonBlockingS2Proxy(BaseSystem2Brain):
    """Plugged into TickHarness so `step()` NEVER blocks on System 2 inference.

    When TickHarness invokes `think(req)`, we enqueue the request onto the async
    priority queue (deduplicating lower/equal priority jobs already queued for that NPC)
    and immediately return `req.current_intent` (or a neutral silent hold packet if None).
    """

    def __init__(self, worker: "AsyncSystem2Worker") -> None:
        self._worker = worker
        self._suppressed: set[str] = set()

    @contextmanager
    def suppress(self, *npc_ids: Optional[str]):
        """Temporarily suppress harness auto-enqueuing for NPCs that the engine is about to enqueue directly."""
        added = [nid for nid in npc_ids if nid and nid not in self._suppressed]
        for nid in added:
            self._suppressed.add(nid)
        try:
            yield
        finally:
            for nid in added:
                self._suppressed.discard(nid)

    def think(self, request: System2Request) -> IntentPacket:
        # Determine priority:
        # 0 = direct player speech / urgent interrupt
        # 1 = witnessed crisis / alarm / high salience
        # 2 = ambient / routine Tier-0/1 thought (heavily rate-limited so queue stays snappy)
        if request.npc_id not in self._suppressed:
            handled_tick = self._worker.direct_handled_tick(request.npc_id)
            has_interrupt = bool(request.interrupts)
            addressed = any(
                u.addressed_to_me and u.tick > handled_tick and request.tick - u.tick <= 45
                for u in request.beliefs.utterances
            )
            crisis = request.activity.tier >= 3  # CRISIS_SOCIAL / SURVIVAL
            if has_interrupt or addressed:
                prio = 0
            elif crisis:
                prio = 1
            else:
                prio = 2

            self._worker.enqueue(request, priority=prio)

        if request.current_intent is not None:
            return request.current_intent

        hold = next((a for a in request.affordances if a.action_type == "hold_position"), None)
        if hold is None and request.affordances:
            hold = request.affordances[0]
        return IntentPacket(
            mode="silent",
            intent=hold.action_type if hold else "hold_position",
            escalation=EscalationStage.ROUTINE_AMBIENT,
            stance={"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0},
            target_id=hold.target_id if hold else None,
            target_pos=hold.target_pos if hold else request.self_pos,
            say=None,
            issued_tick=request.tick,
            game_action=GameAction(),
        )


# ---------------------------------------------------------------------------
# Fast-Mock Canon Saltmere Brain (zero GPU/torch needed, rich canon responses)
# ---------------------------------------------------------------------------
_TRADE_RE = re.compile(r"\b(buy|sell|trade|wares|goods|loaf|barley|bread|fish|herring|rope|oil|grain|pass|chit|price|shop|stall|coin|silver)\b", re.I)
_GATE_RE = re.compile(r"\b(gate|door|shed|open|unlock|key|inside|warehouse|let me in|passage)\b", re.I)
_BRIBE_RE = re.compile(r"\b(bribe|silver|coin|look away|blind eye|pocket|pay you|here'?s \d+|slip)\b", re.I)
_RUMOR_RE = re.compile(r"\b(rumor|news|smuggler|pier|curfew|heard|who|where|direction|map|tavern|watch|secret|brother|teodric)\b", re.I)
_HELP_RE = re.compile(r"\b(help|favor|thanks|thank you|sorry|apolog|please|friend|peace|kind|lost|return)\b", re.I)
_THREAT_RE = re.compile(r"\b(kill|stab|blade|weapon|move|out of my way|shut up|thief|steal|rob|fight|hit|shove)\b", re.I)


_STORY_ITEM_RE = re.compile(r"Kael just (handed|showed) you: [^\[\n]*\[([a-z_]+)\]")
_STORY_EARS_RE = re.compile(r"Overhearing you now: ([^\n]*?)\.(?:\n|$)")
_STORY_BRANCH_RE = re.compile(r"\[STORY\] Act (\d+): [^|\n]*\| branch: ([^\n]*)")


_SOCIAL_RE = re.compile(r"\[SOCIAL\] verb=(greet|antagonize|defuse|inquire|pay)\b")
_SOCIAL_RUNG_RE = re.compile(r"\(rung (\d) of 3\)")
_SCENE_RE = re.compile(r"(?:Scene|Just happened): ([^(\n-]+?) (?:\(|-)")


def parse_story_l3(l3: str) -> dict[str, Any]:
    """Read back the story block this NPC was given (the mock sees exactly what the LLM sees)."""
    out: dict[str, Any] = {"presented": None, "mode": "", "overheard": [], "act": 1, "branch": ""}
    if "[STORY]" not in l3:
        return out
    m = _STORY_ITEM_RE.search(l3)
    if m:
        out["mode"] = "give" if m.group(1) == "handed" else "show"
        out["presented"] = m.group(2)
    e = _STORY_EARS_RE.search(l3)
    if e:
        out["overheard"] = [x.strip() for x in e.group(1).split(",") if x.strip()]
    b = _STORY_BRANCH_RE.search(l3)
    if b:
        out["act"] = int(b.group(1))
        out["branch"] = b.group(2).strip()
    return out


class SaltmereMockBrain:
    """Fast, canon-faithful System 2 mock for `--backend fast-mock` and CI tests.

    Honors every character's real `CharacterCard` (`voice_rules`, `tic`, `speech_style`,
    `disposition`, `personal_stake`), `legal_game_actions`, `player_memory`, `within_earshot`,
    `stress`/`patience`, and active world beat.
    """

    def __init__(self, canon: WorldCanon, cards_by_npc: Mapping[str, CharacterCard]) -> None:
        self.canon = canon
        self.cards = dict(cards_by_npc)
        self._turn_counter: dict[str, int] = {}

    def _pick_aff(self, req: System2Request, preferred: Sequence[str], target_id: Optional[str] = "player") -> Any:
        for act in preferred:
            for a in req.affordances:
                if a.action_type == act and (target_id is None or a.target_id == target_id):
                    return a
            for a in req.affordances:
                if a.action_type == act:
                    return a
        return req.affordances[0]

    def _style_line(self, card: CharacterCard, text: str, *, include_tic: bool = True) -> str:
        t = text.strip()
        if card.speech_style == "terse_blunt" and len(t.split()) > 12:
            # Keep terse voices crisp
            t = " ".join(t.split()[:12]).rstrip(",;") + "."
        if include_tic and card.tic and card.tic.lower() not in t.lower():
            if not t.endswith(("?", "!", ".")):
                t += "."
            t = f"{t} {card.tic}"
        return t

    # ------------------------------------------------------------------ Curfew Conspiracy story beats
    def _story_reaction(
        self,
        card: CharacterCard,
        req: System2Request,
        story: Mapping[str, Any],
        heard: str,
        *,
        trust: float,
        grudge: float,
        legal: set[str],
        recent_dialogue: Sequence[tuple[str, str]],
    ) -> Optional[dict[str, Any]]:
        """Canon-faithful reaction to story context read from this NPC's own L3 tail (zero telepathy)."""
        nid = card.card_id
        item = story.get("presented")
        overheard = [o.lower() for o in story.get("overheard", ())]
        low = (heard or "").lower()
        hostile_mood = grudge >= 0.4

        def r(say: str, thought: str, *, ga: Optional[GameAction] = None, **stance: float) -> dict[str, Any]:
            return {"say": say, "thought": thought, "ga": ga or GameAction(), "stance": stance}

        def maybe(cmd: str, target: str = "player", value: float = 0.0) -> Optional[GameAction]:
            return GameAction(cmd, target, value) if cmd in legal else None

        # ---- reactions to a key item Kael just showed / handed over ----------------------------
        if item == "cooked_ledger":
            if nid == "sw_g_ysolde":
                if hostile_mood:
                    return r("I'll not take evidence from a brawler. Keep your paper and keep walking.",
                             "Proof from someone I can't trust is worthless.", trust=0.2, aggression=0.35)
                return r("Osric's own tally marks against the seal-book. Pell, fetch irons. I'm unbarring that shed.",
                         "Hard proof at last. Act by the book: open the shed, arrest Osric, and Harl with him.",
                         ga=maybe("unlock_door", "shed_gate"), trust=0.78, aggression=0.2, urgency=0.7)
            if nid == "sw_m_osric":
                return r("Where did you find this? No matter. Thirty silver and a wharf pass, and it never existed.",
                         "Buy the courier's silence and burn Liesel's ledger before the Watch sees it.",
                         ga=maybe("give_reward", "reward:coin_pouch", 30.0), trust=0.72, aggression=0.1)
            if nid == "sw_g_harl":
                return r("Give it here, quick. Osric pays well for paper like this.",
                         "That ledger could hang me. Get it to Osric before Ysolde sees it.", trust=0.6, fear=0.5)
            if nid == "sw_m_liesel":
                return r("My ledger! Keep it hidden. Ysolde is the only one who would act on it.",
                         "Please let the courier take it to the Watch, not to Osric.", trust=0.7, fear=0.55)
            return r("That's Guild paper. I want no part of it. Take it to the Watch-Sergeant.",
                     "Dangerous ledger; keep my distance.", trust=0.45, fear=0.4)
        if item == "smuggler_manifest":
            if nid == "sw_g_ysolde":
                if any(n.startswith(("harl", "pell", "corwen")) for n in overheard):
                    return r("Not here. Not with the Watch listening. Put that away.",
                             "Teodric's name, and my own men within earshot. I cannot bury this in public.",
                             trust=0.35, fear=0.5)
                return r("Teodric's name, in a smuggler's tally. Give it here. Nobody else ever sees this.",
                         "Protect my brother quietly. Burn the manifest and say nothing.", trust=0.66, fear=0.45)
            if nid == "sw_c_magda":
                return r("My tally! Clever courier. Keep your mouth shut and you'll run crates for me.",
                         "Reward the one who returned the manifest; recruit them as a runner.", trust=0.72)
            if nid == "sw_m_bram":
                return r("Burn that before the Watch sees it! My barrels are on that list.",
                         "The manifest names me. Get it away from the stall.", fear=0.7, trust=0.35)
            if nid == "sw_g_corwen":
                return r("Put that away before someone reads my name on it.",
                         "My writs are on that tally. Keep this quiet.", fear=0.6, trust=0.4)
            return r("Pier business. Smugglers' tallies get people drowned, courier.",
                     "Stay well clear of eastern-pier trouble.", fear=0.45)
        if item == "bonded_grain_sack":
            if nid == "sw_c_nessa":
                return r("Barley! Real barley! Tide bless you, my little ones will eat tonight.",
                         "Someone finally fed my children. I will tell the whole ration line.", trust=0.85)
            if nid == "sw_c_brannoc":
                if hostile_mood:
                    return r("Grain from your hands? I don't trust gifts from a man who bloodied my crew.",
                             "Not from this one.", trust=0.25, aggression=0.4)
                return r("Guild barley out of the bonded shed? That's all the proof the quay needs. Hook-gangs, up!",
                         "The hoard is real. Rally the dockers and march on Osric's shed.",
                         ga=maybe("offer_favor"), trust=0.78, aggression=0.35, urgency=0.85)
            if nid == "sw_m_osric":
                return r("That's bonded Guild stock! Thief! Put it back before I call the Watch.",
                         "My hoard is leaking onto the quay.", trust=0.1, aggression=0.45)
            if nid == "sw_m_hesk":
                return r("With this much barley I could bake for the whole ration line.",
                         "Real flour at last.", trust=0.7)
            return r("Bonded barley? Half the quay would kill for that sack. Hide it.",
                     "That grain is trouble and hope at once.", trust=0.55)
        if item == "shed_key":
            if card.archetype is Archetype.GUARD:
                return r("Where did you get a shed key? That's Watch property.",
                         "A stranger holding the bonded shed key. Suspicious.", trust=0.3, aggression=0.4)
            return r("The bonded shed key? Don't let the Watch see you with that.",
                     "Dangerous thing to carry.", fear=0.4)
        if item and item in ("barley_loaf", "smoked_herring", "pickled_eels", "tavern_ale", "salted_hardtack"):
            return r("For me? That's kind of you, courier. I won't forget it.",
                     "A small kindness on a hard night.", trust=0.68)
        if not heard:
            return None

        # ---- topic-driven reactions (no item presented) ------------------------------------------
        if nid == "sw_m_liesel" and re.search(r"ledger|tall(y|ies)|osric|proof|hoard|books|cooked", low):
            if any(n.startswith("osric") for n in overheard):
                return r("Not here. Not now. Please, just buy something and go.",
                         "Osric can hear every word. Say nothing about the tallies.", trust=0.3, fear=0.75)
            if trust >= 0.1 or len(recent_dialogue) >= 2:
                return r("Osric's tallies never match the seal-book. Here, my ledger. Take it to someone who'll act.",
                         "I finally trust someone enough to hand over the proof.",
                         ga=maybe("offer_favor"), trust=0.72, fear=0.45)
            return r("Why would a courier care about Guild tallies? Ask me again when I know you better.",
                     "I don't know this courier well enough to risk my post.", trust=0.48, fear=0.5)
        if nid == "sw_c_brannoc":
            if "eamon" in low and re.search(r"inform|snitch|rat|gossip|watch|spy", low):
                return r("Eamon? Selling us to the Watch for soup? Then we march tonight, and no rat stops us.",
                         "The informer explains every failed raid. Rally the crew now.",
                         trust=0.74, aggression=0.4, urgency=0.85)
            if re.search(r"nessa", low) and re.search(r"grain|barley|fed|feed|sack|bread", low):
                return r("You fed Nessa's brood? Then you're one of ours. The march starts at the ration line.",
                         "A courier who feeds widows is worth trusting.", trust=0.74, urgency=0.8)
        if nid in ("sw_m_osric", "sw_g_harl") and "brannoc" in low and re.search(r"raid|break|shed|tonight|plan", low):
            if nid == "sw_m_osric":
                return r("Tonight? Harl! Ring that bell early. You, thirty silver for your loyalty to the Guild.",
                         "Crush the dockers' raid before it starts; pay the informant.",
                         ga=maybe("give_reward", "reward:coin_pouch", 30.0), trust=0.72, aggression=0.3)
            return r("Brannoc's raiding the shed? Here's eight silver. Now go tell Osric yourself.",
                     "Useful tip. Osric will pay more than I can.", trust=0.6)
        if nid == "sw_c_magda" and re.search(r"pact|courier|crates|runner|work for|join|deal|smuggl", low):
            if trust >= 0.05 or len(recent_dialogue) >= 2:
                return r("A courier who can keep quiet? Corwen's writs and my runners. We'll see what you're worth.",
                         "Recruit them if they prove discreet.", trust=0.66)
            return r("I sell eels, stranger. Nothing else.", "Never admit the runs to a stranger.", trust=0.4)
        if nid == "sw_g_ysolde" and re.search(r"teodric|brother", low):
            if any(n.startswith(("harl", "pell", "corwen")) for n in overheard):
                return r("Not here. My family is not Watch business.", "Never speak of Teodric with my men near.",
                         trust=0.35, fear=0.45)
            return r("My brother is none of your business. ...Is he in trouble again?",
                     "Teodric's debts haunt me. Find out what the courier knows.", trust=0.5, fear=0.5)
        return None

    def infer(
        self,
        req: System2Request,
        *,
        beat: str = "calm",
        recent_dialogue: Sequence[tuple[str, str]] = (),
        superior_in_earshot: bool = False,
        player_text_hint: str = "",
    ) -> tuple[IntentPacket, str, dict[str, Any]]:
        t0 = time.perf_counter()
        nid = req.npc_id
        card = self.cards.get(nid)
        legal = set(req.legal_game_actions or ("none",))
        rel = req.relationships.get("player")
        trust = float(rel.trust) if rel else 0.0
        grudge = float(rel.grudge) if rel else 0.0
        fear = float(rel.fear) if rel else 0.0
        stress = float(getattr(req.internal, "stress", 0.0))
        patience = float(getattr(req.internal, "patience", 1.0))

        # Find latest utterance addressed to this NPC or heard nearby
        heard = ""
        heard_tags: dict[str, Any] = {}
        addressed = False
        for u in reversed(req.beliefs.utterances):
            if req.tick - u.tick <= 120:
                if u.addressed_to_me or u.speaker_id == "player":
                    heard = u.text
                    heard_tags = dict(u.tags) if hasattr(u, "tags") and isinstance(u.tags, Mapping) else {}
                    addressed = bool(u.addressed_to_me)
                    break
        if player_text_hint and not heard:
            heard = player_text_hint
            addressed = True

        has_interrupt = bool(req.interrupts)
        interrupt_kinds = {iv.event_type for iv in req.interrupts}
        player_ent = req.beliefs.entities.get("player")
        player_armed = bool(player_ent.armed) if player_ent else False
        recent_crimes = [c for c in req.beliefs.recent_crimes() if req.tick - c.tick <= 240]
        was_attacked = req.beliefs.attacked is not None and (req.tick - req.beliefs.attacked.tick <= 180)
        in_crisis = has_interrupt or was_attacked or bool(recent_crimes) or player_armed or bool(heard_tags.get("threat"))

        # Base stance from relationship + stress
        stance = {
            "fear": min(1.0, max(0.05, fear * 0.6 + stress * 0.35 + (0.35 if player_armed else 0.0))),
            "trust": min(1.0, max(0.0, 0.45 + trust * 0.45 - grudge * 0.45)),
            "urgency": min(1.0, max(0.1, stress * 0.5 + (0.65 if in_crisis else 0.0))),
            "aggression": min(1.0, max(0.0, grudge * 0.45 + (0.45 if in_crisis and req.archetype is Archetype.GUARD else 0.0))),
        }

        mode: str = "speak" if (addressed or in_crisis) and not req.force_silent else "silent"
        esc = EscalationStage.ROUTINE_AMBIENT
        ga = GameAction()
        say: Optional[str] = None
        thought = "Keep an eye on the quay and mind my shift."
        aff = self._pick_aff(req, ("converse", "hold_position"))

        if card is None:
            pkt = IntentPacket("silent", aff.action_type, esc, normalize_stance(stance), aff.target_id, aff.target_pos, None, req.tick, ga)
            return pkt, thought, {"intent": aff.action_type}

        n_turn = self._turn_counter.get(nid, 0)
        self._turn_counter[nid] = n_turn + 1

        l3_text = getattr(req.prompt, "L3_private_tail", "") or ""
        story = parse_story_l3(l3_text)
        soc = _SOCIAL_RE.search(l3_text)
        social_verb: Optional[str] = soc.group(1) if soc and addressed and not req.force_silent else None
        rung_m = _SOCIAL_RUNG_RE.search(l3_text)
        social_rung = int(rung_m.group(1)) if rung_m else 1
        scene_m = _SCENE_RE.search(l3_text)
        story_reply: Optional[dict[str, Any]] = None
        if not in_crisis and not req.force_silent and (addressed or story.get("presented")):
            story_reply = self._story_reaction(card, req, story, heard, trust=trust, grudge=grudge,
                                               legal=legal, recent_dialogue=recent_dialogue)

        # 1. Crisis / Shove / Drawn Weapon / Witnessed Crime
        if in_crisis:
            esc = EscalationStage.ACTIVE_CRISIS if (was_attacked or player_armed or "attack" in interrupt_kinds) else EscalationStage.WARNING_DEFUSABLE
            if req.archetype is Archetype.GUARD:
                stance["aggression"] = min(1.0, max(stance["aggression"], 0.65))
                stance["urgency"] = max(stance["urgency"], 0.85)
                if player_armed and "aim_warning" in legal:
                    ga = GameAction("aim_warning", "player", 0.0)
                    aff = self._pick_aff(req, ("confront", "warn_off", "pursue", "hold_position"))
                    thought = "Steel out on the quay—ready truncheon and force them to drop it."
                    say = self._style_line(card, "Drop that steel right now, courier—hands where the Watch can see them!")
                elif "draw_weapon" in legal:
                    ga = GameAction("draw_weapon", "player", 0.0)
                    aff = self._pick_aff(req, ("confront", "warn_off", "hold_position"))
                    thought = "Assault on the wharf! Draw weapon and hold the line."
                    say = self._style_line(card, "Hands off! Strike a soul on Saltmere quay and you'll answer to the Watch!")
                elif "shove_or_brawl" in legal and was_attacked:
                    ga = GameAction("shove_or_brawl", "player", 0.0)
                    aff = self._pick_aff(req, ("confront", "warn_off", "hold_position"))
                    thought = "They shoved me—push them back off the post."
                    say = self._style_line(card, "Back off the line before I clap you in irons!")
                else:
                    aff = self._pick_aff(req, ("warn_off", "confront", "hold_position"))
                    thought = "Trouble near the quay; move to intercept."
                    say = self._style_line(card, "Easy there! Step back from the crowd and keep your hands clear!")
            elif req.archetype is Archetype.MERCHANT:
                stance["fear"] = min(1.0, max(stance["fear"], 0.65))
                stance["urgency"] = max(stance["urgency"], 0.8)
                if "close_shop" in legal:
                    ga = GameAction("close_shop", "", 0.0)
                    aff = self._pick_aff(req, ("warn_off", "flee", "hold_position"))
                    thought = "Violence at my stall—drop the shutters before they wreck the stock!"
                    say = self._style_line(card, "Shutters down! Get away from my stall—Watch, over here!")
                elif "report_crime" in legal:
                    ga = GameAction("report_crime", "player", 0.0)
                    aff = self._pick_aff(req, ("call_guards", "flee", "warn_off"))
                    thought = "Shout for the Watch so anyone in earshot hears where the troublemaker is."
                    say = self._style_line(card, "Watch! Harbor Watch—trouble by the stalls!")
                elif "refuse_service" in legal:
                    ga = GameAction("refuse_service", "player", 0.0)
                    aff = self._pick_aff(req, ("warn_off", "hold_position"))
                    thought = "No trade for brawlers."
                    say = self._style_line(card, "Not a crumb from me after that stunt—clear off!")
                else:
                    aff = self._pick_aff(req, ("flee", "warn_off", "hold_position"))
                    thought = "Get clear of the shove."
                    say = self._style_line(card, "Watch your elbows, fool! Keep back!")
            else:
                # Civilian witness or shoved target
                stance["fear"] = min(1.0, max(stance["fear"], 0.72))
                stance["urgency"] = max(stance["urgency"], 0.85)
                if "pull_alarm" in legal:
                    ga = GameAction("pull_alarm", "curfew_bell", 0.0)
                    aff = self._pick_aff(req, ("call_guards", "flee", "hold_position"))
                    thought = "Ring the lantern-post bell—the Watch needs to hear this!"
                    say = self._style_line(card, "Ring the bell! Trouble on the wharf!")
                elif "report_crime" in legal:
                    ga = GameAction("report_crime", "player", 0.0)
                    aff = self._pick_aff(req, ("call_guards", "flee", "hold_position"))
                    thought = "Call out so any Watchman in earshot catches the trail."
                    say = self._style_line(card, "Harbor Watch! Somebody's starting blood on the quay!")
                elif card.card_id == "sw_c_brannoc" and "shove_or_brawl" in legal and was_attacked:
                    ga = GameAction("shove_or_brawl", "player", 0.0)
                    stance["aggression"] = 0.75
                    aff = self._pick_aff(req, ("confront", "warn_off", "hold_position"))
                    thought = "Nobody shoves a hook-gang boss on his own dock."
                    say = self._style_line(card, "Wrong docker to push, runner—take a step back!")
                else:
                    aff = self._pick_aff(req, ("flee", "warn_off", "hold_position"))
                    thought = "Too close to trouble; put distance between us."
                    say = self._style_line(card, "Tide take it—back off! Watch, help!")

        # 1b. Curfew Conspiracy story beats (presented key items, ledger / raid / informer / pact talk)
        elif story_reply is not None:
            mode = "speak"
            say = self._style_line(card, story_reply["say"])
            thought = story_reply["thought"]
            ga = story_reply.get("ga", GameAction())
            esc = story_reply.get("esc", EscalationStage.ROUTINE_AMBIENT)
            for k, v in story_reply.get("stance", {}).items():
                stance[k] = v
            aff = self._pick_aff(req, ("converse", "hold_position"))

        # 1c. RDR2 social verbs / live harbor scenes (read back from this NPC's own L3_private_tail)
        elif social_verb is not None:
            from .law_and_social import mock_social_line
            mode = "speak"
            say = self._style_line(card, mock_social_line(nid, social_verb, trust=trust, grudge=grudge,
                                                          rung=social_rung, k=n_turn))
            thought = f"Kael chose to {social_verb} me; answer in my own voice ({card.speech_style})."
            if social_verb == "antagonize":
                esc = EscalationStage.WARNING_DEFUSABLE
                stance["aggression"] = min(1.0, stance["aggression"] + 0.2 * social_rung)
                aff = self._pick_aff(req, ("warn_off", "converse", "hold_position"))
            else:
                stance["trust"] = min(1.0, stance["trust"] + (0.1 if social_verb in ("greet", "defuse") else 0.0))
                aff = self._pick_aff(req, ("converse", "hold_position"))

        # 2. Bribe attempt
        elif addressed and (heard_tags.get("bribe") or _BRIBE_RE.search(heard)):
            bribe_amt = float(heard_tags.get("amount") or 5)
            corruptible = card.disposition in ("on the take", "sells writs", "fence", "hoarder", "smugglers' lookout")
            if superior_in_earshot or "accept_bribe" not in legal:
                esc = EscalationStage.WARNING_DEFUSABLE
                thought = "Too many ears—especially Watch brass—never touch silver with eyes on me." if corruptible else "I don't sell out my post for five silver."
                aff = self._pick_aff(req, ("warn_off", "converse", "hold_position"))
                if corruptible and superior_in_earshot:
                    say = self._style_line(card, "Keep your silver in your coat—walls and sergeants have ears on this quay.")
                else:
                    say = self._style_line(card, "Put that coin away before I log you for bribing on the wharf.")
            elif corruptible or trust >= 0.15:
                esc = EscalationStage.ROUTINE_AMBIENT
                stance["trust"] = min(1.0, stance["trust"] + 0.25)
                if "unlock_door" in legal and _GATE_RE.search(heard):
                    ga = GameAction("unlock_door", "shed_gate", 0.0)
                    thought = "No superior within earshot—pocket the silver and unlatch the bonded shed gate."
                    say = self._style_line(card, "Quietly then. The shed latch is slipped—don't make me regret it.")
                else:
                    ga = GameAction("accept_bribe", "player", bribe_amt)
                    thought = "Coast is clear of superiors; five silver buys my silence and a blind eye."
                    say = self._style_line(card, "Coin talks louder than curfew bells. Keep your head down and walk on.")
                aff = self._pick_aff(req, ("converse", "hold_position"))
            else:
                esc = EscalationStage.WARNING_DEFUSABLE
                thought = "Trying to grease my palm? Not on my watch."
                aff = self._pick_aff(req, ("warn_off", "converse", "hold_position"))
                say = self._style_line(card, "Keep your silver, courier. The Watch doesn't bend for pocket change.")

        # 3. Bonded Grain Shed Gate / Door negotiation
        elif addressed and _GATE_RE.search(heard):
            if "unlock_door" in legal:
                if trust >= 0.15 or card.disposition in ("sells writs", "on the take") and not superior_in_earshot:
                    ga = GameAction("unlock_door", "shed_gate", 0.0)
                    thought = "They've earned passage or greased the way; unbar the bonded shed gate."
                    aff = self._pick_aff(req, ("converse", "hold_position"))
                    say = self._style_line(card, "Alright—the shed gate's unlatched. Quick look, no lifting stamped barley.")
                else:
                    thought = "The bonded shed stays locked without a guild chit or my trust."
                    aff = self._pick_aff(req, ("warn_off", "converse", "hold_position"))
                    say = self._style_line(card, "That iron gate stays barred until you show a stamped writ—or give me reason to trust you.")
            elif "lock_door" in legal and (grudge > 0.2 or beat == "dusk_curfew"):
                ga = GameAction("lock_door", "shed_gate", 0.0)
                thought = "Curfew or bad blood—bolt the bonded grain shed tight."
                aff = self._pick_aff(req, ("warn_off", "hold_position"))
                say = self._style_line(card, "Bolt's thrown on the shed gate. Curfew rules stand.")
            else:
                thought = "Only Sergeant Ysolde, Corwen, or Osric Fenn hold the shed gate key."
                aff = self._pick_aff(req, ("converse", "hold_position"))
                say = self._style_line(card, "I don't carry the shed key—talk to Ysolde, Corwen, or old Osric Fenn by the grain counter.")

        # 4. Merchant Trade / Shop interaction
        elif addressed and (req.archetype is Archetype.MERCHANT) and (_TRADE_RE.search(heard) or len(heard.split()) <= 5):
            if grudge >= 0.35 or patience < 0.25:
                if "close_shop" in legal and grudge >= 0.55:
                    ga = GameAction("close_shop", "", 0.0)
                    thought = "Done with this troublemaker—slam the stall shutters."
                    say = self._style_line(card, "Shop's shut! Take your business down the slipway.")
                elif "refuse_service" in legal:
                    ga = GameAction("refuse_service", "player", 0.0)
                    thought = "I still remember how they treated me—no service today."
                    say = self._style_line(card, "Not selling to you today. Move along from my counter.")
                else:
                    thought = "Keep them at arm's length."
                    say = self._style_line(card, "You've worn my patience thin, courier. Come back with better manners.")
                aff = self._pick_aff(req, ("warn_off", "converse", "hold_position"))
            elif "open_trade" in legal:
                # Dynamic price multiplier driven by relationship memory & disposition!
                base_mult = 1.0
                if card.disposition in ("hoarder", "price-gouger"):
                    base_mult = 1.15
                elif card.disposition in ("honest", "tired and fair"):
                    base_mult = 0.95
                mult = round(min(1.5, max(0.75, base_mult - trust * 0.25 + grudge * 0.4)), 2)
                ga = GameAction("open_trade", "player", mult)
                thought = f"Customer at the counter—open wares at {mult:.2f}x based on how I feel about them."
                aff = self._pick_aff(req, ("converse", "hold_position"))
                if mult <= 0.9:
                    say = self._style_line(card, "For a fair hand on the wharf, I'll shave the tally. Have a look at my wares.")
                elif mult >= 1.15:
                    say = self._style_line(card, "Barley barges are on the seabed, friend—prices are steep, take it or leave it.")
                else:
                    say = self._style_line(card, "Count your silver and pick what you need before the curfew bell rings.")
            else:
                thought = "Not right behind my counter, still happy to talk trade."
                aff = self._pick_aff(req, ("converse", "hold_position"))
                say = self._style_line(card, "Meet me right by the stall counter if you're buying—chits or clean silver only.")

        # 5. Rumors, Directions, Lore & Map Marks
        elif addressed and _RUMOR_RE.search(heard):
            if "mark_map_location" in legal and any(k in heard.lower() for k in ("where", "pier", "tavern", "shed", "map", "smuggler")):
                target_place = "dock_lookout" if "pier" in heard.lower() or "smuggler" in heard.lower() else (
                    "hearth_table" if "tavern" in heard.lower() else "corner_shop"
                )
                ga = GameAction("mark_map_location", target_place, 0.0)
                thought = f"Mark {target_place} on the courier's harbor map."
                say = self._style_line(card, f"I've chalked the spot on your harbor chart—watch the shadows near the eastern pier after dusk.")
            elif "spread_rumor" in legal and (grudge > 0.1 or trust > 0.1):
                ga = GameAction("spread_rumor", "player", 0.0)
                thought = "Pass word along the quay to anyone within earshot."
                say = self._style_line(card, "Word runs faster than the tide here—folks along the ration line are watching every move.")
            else:
                thought = f"Share what I know about Saltmere without giving away my private stake ({card.personal_stake[:40]})."
                beat_note = self.canon.beat_notes.get(beat, "")
                if beat != "calm" and beat_note:
                    say = self._style_line(card, f"Haven't you noticed {beat_note}? Keep your dock pass handy and steer clear of the eastern pier.")
                elif card.archetype is Archetype.GUARD:
                    say = self._style_line(card, "Curfew bell rings from the lantern-post at dusk. No writ, no walking the quays.")
                elif card.archetype is Archetype.MERCHANT:
                    say = self._style_line(card, "Three weeks since the barley barges went down. Guild tallies are tight and tempers tighter.")
                else:
                    say = self._style_line(card, "Dockers swear the Guild's hoarding grain behind that iron shed gate while the ration line starves.")
            aff = self._pick_aff(req, ("converse", "hold_position"))

        # 6. Warmth / Favor / Reward
        elif addressed and _HELP_RE.search(heard):
            stance["trust"] = min(1.0, stance["trust"] + 0.15)
            if "give_reward" in legal and trust >= 0.1:
                inv = req.beliefs  # handled via legal_game_actions
                ga = GameAction("give_reward", "reward:coin_pouch", 4.0)
                thought = "They've been decent to me—press a small pouch of silver into their hand."
                say = self._style_line(card, "Here—take a few silver for your trouble. Good hands are rare on Saltmere wharf.")
            elif "offer_favor" in legal:
                ga = GameAction("offer_favor", "player", 0.0)
                thought = "Good to have a reliable courier in our corner."
                say = self._style_line(card, "Appreciate that, courier. Remember my face if you need a word put in on the quay.")
            else:
                thought = "Civil word goes a long way in a tense harbor."
                say = self._style_line(card, "Much obliged. Stay dry and keep clear of the Watch when the bell tolls.")
            aff = self._pick_aff(req, ("converse", "hold_position"))

        # 7. General direct conversation (with multi-turn recent_dialogue awareness!)
        elif addressed:
            aff = self._pick_aff(req, ("converse", "hold_position"))
            if _THREAT_RE.search(heard):
                esc = EscalationStage.WARNING_DEFUSABLE
                stance["aggression"] = min(1.0, stance["aggression"] + 0.3)
                thought = "Sharp words—warn them off before it turns into a brawl."
                say = self._style_line(card, "Easy with that tone on the wharf, courier. Nobody wants blood on the cobbles.")
            elif patience < 0.35:
                thought = "They keep pestering me—cut it short."
                say = self._style_line(card, "I've said my piece already. Let me get back to my work.")
            elif recent_dialogue:
                last_them, _last_me = recent_dialogue[-1]
                thought = f"Follow up on turn {len(recent_dialogue) + 1} in character ({card.speech_style})."
                if card.archetype is Archetype.GUARD:
                    say = self._style_line(card, "Still lingering by the quay? State your business with the Watch or keep moving.")
                elif card.archetype is Archetype.MERCHANT:
                    if "open_trade" in legal:
                        ga = GameAction("open_trade", "player", 1.0)
                        say = self._style_line(card, "Still looking? I'll set the tray out again—silver or stamped grain chits.")
                    else:
                        say = self._style_line(card, "Like I told you—grain's tight, coin's tighter. What else do you need?")
                else:
                    say = self._style_line(card, "You're still about, then? Keep your eyes on the bonded shed—something's brewing before curfew.")
            else:
                thought = f"Greet the courier in my natural voice ({card.role_title}, {card.disposition})."
                beat_tag = self.canon.beat_words.get(beat, "")
                if beat != "calm" and beat_tag:
                    say = self._style_line(card, f"Rough evening with {beat_tag} rolling in. What brings a courier to {card.role_title.lower()}?")
                elif card.card_id == "sw_g_ysolde":
                    say = self._style_line(card, "Courier. Show your writ and keep clear of the bonded shed. Understood?")
                elif card.card_id == "sw_g_harl":
                    say = self._style_line(card, "My knees ache worse than this damp—what do you want with a watchman, eh?")
                elif card.card_id == "sw_m_osric":
                    say = self._style_line(card, "Harbor Guild business is conducted by ledger and seal. Do you carry a grain chit?")
                elif card.card_id == "sw_c_brannoc":
                    say = self._style_line(card, "Another runner sniffing around the ration line? Tell the Guild the dockers aren't blind.")
                elif scene_m is not None and n_turn % 2 == 0:
                    say = self._style_line(card, f"You see that? {scene_m.group(1)}. Tense night on the quay.")
                elif card.archetype is Archetype.MERCHANT:
                    say = self._style_line(card, f"Evening, courier. Need {card.role_title.lower()} goods before the curfew bell?")
                else:
                    say = self._style_line(card, f"Quiet tide so far, courier, though the Watch is jumpy tonight. Something you need?")

        # 8. Routine / Ambient silent thought (never spams speech bubbles!)
        else:
            mode = "silent"
            say = None
            aff = self._pick_aff(req, ("hold_position", "observe", "patrol"), target_id=None)
            beat_note = self.canon.beat_notes.get(beat, "the harbor settles toward dusk")
            thought = f"[{card.role_title}] Watching the quay while {beat_note}; stress={stress:.2f}."

        if req.force_silent:
            mode = "silent"
            say = None

        pkt = IntentPacket(
            mode="speak" if (mode == "speak" and say) else "silent",
            intent=aff.action_type,
            escalation=esc,
            stance=normalize_stance(stance),
            target_id=aff.target_id,
            target_pos=aff.target_pos,
            say=say if mode == "speak" else None,
            issued_tick=req.tick,
            game_action=ga,
        )
        raw_obj = {
            "thought": thought,
            "intent": pkt.intent,
            "target_id": pkt.target_id,
            "stance": pkt.stance,
            "mode": pkt.mode,
            "say": pkt.say,
            "game_action": pkt.game_action.to_dict(),
            "elapsed_ms": round((time.perf_counter() - t0) * 1000.0, 2),
        }
        return pkt, thought, raw_obj


# ---------------------------------------------------------------------------
# Async System 2 Worker Thread (Live Qwen3-4B NF4 or Fast-Mock)
# ---------------------------------------------------------------------------
class AsyncSystem2Worker:
    """Priority-queued background thread running System 2 without ever blocking 30 Hz sim."""

    def __init__(
        self,
        canon: WorldCanon,
        cards_by_npc: Mapping[str, CharacterCard],
        *,
        backend: str = "live",
        model_path: Optional[str] = None,
        persona_bank_path: Optional[str] = None,
        style_alpha: float = 0.5,
        compile_decode: bool = False,
        repo_root: Optional[Path] = None,
    ) -> None:
        self.canon = canon
        self.cards_by_npc = dict(cards_by_npc)
        self.requested_backend = backend
        self.active_backend = "fast-mock"
        self.model_path = model_path
        self.persona_bank_path = persona_bank_path
        self.style_alpha = float(style_alpha)
        self.compile_decode = bool(compile_decode)
        self.repo_root = repo_root or Path.cwd()

        self.mock_brain = SaltmereMockBrain(canon, cards_by_npc)
        self.live_brain: Any = None
        self.load_status: str = "fast-mock"

        # Rolling per-NPC turn-numbered dialogue history (injected strictly into L3_private_tail!)
        self.recent_dialogue: dict[str, list[tuple[str, str]]] = {nid: [] for nid in cards_by_npc}
        self.exchange_counts: dict[str, int] = {nid: 0 for nid in cards_by_npc}

        # Context hooks set by engine
        self.current_beat: str = "calm"
        self._superior_flags: dict[str, bool] = {}
        self._player_hints: dict[str, str] = {}
        # Story / goal / item / combat context provider (engine-owned, called on the sim thread at enqueue
        # time); its text is injected strictly into L3_private_tail alongside the dialogue history.
        self.story_context_fn: Optional[Callable[[System2Request], str]] = None
        self._story_blocks: dict[str, str] = {}

        # Thread-safe queues & tracking
        self._pq: queue.PriorityQueue[tuple[int, int, int, str, System2Request, bool]] = queue.PriorityQueue()
        self._completed: queue.Queue[S2CompletedResult] = queue.Queue()
        self._token_deltas: queue.Queue[tuple[str, str]] = queue.Queue()
        self._seq = itertools.count()
        self._lock = threading.Lock()
        self._queued_prio: dict[str, int] = {}
        self._npc_gen: dict[str, int] = {}
        self._direct_handled_tick: dict[str, int] = {}
        self._thinking_npcs: set[str] = set()
        self._last_ambient_enqueued: dict[str, float] = {}
        self._last_direct_ts: float = 0.0
        self._player_typing: bool = False
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None

        # Telemetry
        self.s2_ms_ema: float = 0.0
        self.s2_calls: int = 0

        if backend == "live":
            self._try_load_live_brain()

    def _try_load_live_brain(self) -> None:
        resolved_bank = resolve_checkpoint(self.persona_bank_path, DEFAULT_PERSONA_BANK_CANDIDATES, self.repo_root)
        bank_path = resolved_bank if (resolved_bank and Path(resolved_bank).exists()) else None

        # Build ordered candidate list: explicit model_path only if given, else auto-discovered candidates.
        candidates: list[str] = []
        if self.model_path:
            p = Path(self.model_path)
            if not p.is_absolute():
                p = self.repo_root / p
            candidates.append(str(p) if p.exists() else self.model_path)
        else:
            for rel in DEFAULT_MODEL_CANDIDATES:
                p = self.repo_root / rel
                if p.exists():
                    candidates.append(str(p))

        if not candidates or not any(Path(c).exists() for c in candidates):
            self.load_status = f"fast-mock (model not found: {self.model_path or DEFAULT_MODEL_CANDIDATES[0]})"
            return

        from npc_bench.s2_local_brain import LocalSystem2Brain

        last_err: Optional[str] = None
        for resolved_model in candidates:
            mp = Path(resolved_model)
            if not mp.exists():
                continue
            is_gguf = mp.is_file() and mp.suffix.lower() == ".gguf"
            if is_gguf:
                try:
                    # Load via llama.cpp C-API without ever initializing a PyTorch CUDA context (~0 MB torch VRAM).
                    brain = LocalSystem2Brain(
                        resolved_model,
                        backend="llamacpp",
                        temperature=0.55,
                        top_p=0.92,
                        repetition_penalty=1.12,
                        max_new_tokens=160,
                        constrained=True,
                        constrain_legal_actions=True,
                        use_chat_template=True,
                        enable_thinking=False,
                        use_prefix_cache=True,
                        return_latent=True,
                        prompt_mode="lean",
                        persona_bank_path=bank_path,
                        style_alpha=self.style_alpha if bank_path else 0.0,
                        affect_alpha=0.0,
                        persona_mode="residual",
                    )
                    rt = brain._load_llamacpp()
                    try:
                        if brain.constrained and rt.hf_tokenizer is not None:
                            brain._compile_xgrammar_for_legal(rt.hf_tokenizer, rt, ("none", "open_trade", "refuse_service"))
                            brain._compile_xgrammar_for_legal(rt.hf_tokenizer, rt, ("none",))
                    except Exception:
                        pass
                    self.live_brain = brain
                    self.active_backend = "live"
                    self.load_status = f"live:llamacpp:{mp.name}"
                    return
                except Exception as exc:
                    last_err = f"llamacpp({mp.name}): {exc}"
                    continue

            try:
                import torch
                if not torch.cuda.is_available():
                    last_err = "no CUDA GPU"
                    continue

                # Pre-quantized NF4 checkpoints carry quantization_config in config.json -> quant=None
                cfg_path = mp / "config.json"
                pre_quantized = False
                if cfg_path.exists():
                    try:
                        pre_quantized = "quantization_config" in json.loads(cfg_path.read_text())
                    except Exception:
                        pre_quantized = False

                brain = LocalSystem2Brain(
                    resolved_model,
                    backend="hf",
                    temperature=0.55,
                    top_p=0.92,
                    repetition_penalty=1.12,
                    max_new_tokens=160,
                    constrained=True,
                    constrain_legal_actions=True,
                    batch_decode=True,
                    use_chat_template=True,
                    enable_thinking=False,
                    use_prefix_cache=True,
                    prefix_cache_max_gpu_entries=4,
                    prefix_cache_cpu_offload=True,
                    compile_decode=self.compile_decode,
                    return_latent=True,
                    prompt_mode="lean",
                    quant=None if pre_quantized else "nf4",
                    persona_bank_path=bank_path,
                    style_alpha=self.style_alpha if bank_path else 0.0,
                    affect_alpha=0.0,
                    persona_mode="residual",
                )
                model_obj, tok_obj = brain._load_hf()
                # Pre-warm XGrammar base grammar at boot so Turn 1 never stalls compiling grammars.
                try:
                    if brain.constrained and tok_obj is not None and model_obj is not None:
                        brain._compile_xgrammar_for_legal(tok_obj, model_obj, ("none", "open_trade", "refuse_service"))
                        brain._compile_xgrammar_for_legal(tok_obj, model_obj, ("none",))
                except Exception:
                    pass
                self.live_brain = brain
                self.active_backend = "live"
                self.load_status = f"live:{mp.name}"
                return
            except Exception as exc:
                last_err = str(exc)

        self.live_brain = None
        self.active_backend = "fast-mock"
        self.load_status = f"fast-mock (live load fallback: {last_err or 'no candidate loaded'})"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="saltmere-s2-worker", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        if self._thread is not None:
            # Give an in-flight CUDA/XGrammar decode up to 6 s to finish cleanly so C++ runtimes never SIGABRT on exit.
            self._thread.join(timeout=6.0 if self.active_backend == "live" else 1.5)
            self._thread = None
        if self.live_brain is not None and getattr(self.live_brain, "_llama", None) is not None:
            try:
                self.live_brain._llama.close()
            except Exception:
                pass

    def direct_handled_tick(self, npc_id: str) -> int:
        with self._lock:
            return self._direct_handled_tick.get(npc_id, -1)

    def is_thinking(self, npc_id: str) -> bool:
        with self._lock:
            return npc_id in self._thinking_npcs or self._queued_prio.get(npc_id, 99) <= 1

    def record_exchange(self, npc_id: str, them: str, me: Optional[str]) -> None:
        them_clean = " ".join((them or "").split())[:140]
        if not them_clean:
            return
        me_clean = " ".join((me or "").split())[:160] if me else "(silent)"
        with self._lock:
            self.exchange_counts[npc_id] = self.exchange_counts.get(npc_id, 0) + 1
            hist = self.recent_dialogue.setdefault(npc_id, [])
            hist.append((them_clean, me_clean))
            if len(hist) > MAX_RECENT_DIALOGUE:
                del hist[:-MAX_RECENT_DIALOGUE]

    def set_context(self, *, beat: str, superior_flags: Mapping[str, bool], player_typing: Optional[bool] = None) -> None:
        self.current_beat = beat
        self._superior_flags = dict(superior_flags)
        if player_typing is not None:
            self._player_typing = bool(player_typing)
            if self._player_typing:
                self._last_direct_ts = time.monotonic()

    def enqueue(
        self,
        request: System2Request,
        *,
        priority: int = 1,
        forced_direct: bool = False,
        player_text_hint: str = "",
    ) -> bool:
        nid = request.npc_id
        now = time.monotonic()
        with self._lock:
            # Pause low-priority live ambient GPU thoughts while Kael is actively conversing/typing,
            # so multi-turn player chat NEVER stalls behind a 6-8s ambient micro-batch.
            if priority >= 2:
                if self.active_backend == "live" and (self._player_typing or (now - self._last_direct_ts) < 15.0):
                    return False
                last_t = self._last_ambient_enqueued.get(nid, 0.0)
                min_gap = 10.0 if self.active_backend == "live" else 2.5
                if now - last_t < min_gap:
                    return False
                if self._pq.qsize() >= 3:
                    return False
                self._last_ambient_enqueued[nid] = now

            existing = self._queued_prio.get(nid)
            if existing is not None and existing <= priority and not forced_direct:
                return False
            self._queued_prio[nid] = priority
            gen = self._npc_gen.get(nid, 0) + 1
            self._npc_gen[nid] = gen
            if forced_direct:
                self._last_direct_ts = now
                if request.tick > self._direct_handled_tick.get(nid, -1):
                    self._direct_handled_tick[nid] = request.tick
            if player_text_hint:
                self._player_hints[nid] = player_text_hint

        story_block = ""
        if self.story_context_fn is not None:
            try:
                story_block = self.story_context_fn(request) or ""
            except Exception:
                story_block = ""
        with self._lock:
            self._story_blocks[nid] = story_block

        self._pq.put((priority, next(self._seq), gen, nid, request, forced_direct))
        return True

    def drain_completed(self) -> list[S2CompletedResult]:
        out: list[S2CompletedResult] = []
        while True:
            try:
                out.append(self._completed.get_nowait())
            except queue.Empty:
                break
        return out

    def drain_token_deltas(self) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = []
        while True:
            try:
                out.append(self._token_deltas.get_nowait())
            except queue.Empty:
                break
        return out

    def reset_history(self) -> None:
        with self._lock:
            for nid in self.recent_dialogue:
                self.recent_dialogue[nid].clear()
                self.exchange_counts[nid] = 0
            self._queued_prio.clear()
            self._npc_gen.clear()
            self._direct_handled_tick.clear()
            self._thinking_npcs.clear()
            self._player_hints.clear()
            self._story_blocks.clear()
            self._last_direct_ts = 0.0
            self._player_typing = False
        while not self._pq.empty():
            try:
                self._pq.get_nowait()
            except queue.Empty:
                break
        self.drain_completed()

    def _inject_dialogue_l3(self, req: System2Request) -> System2Request:
        """Story context + rolling dialogue, injected ONLY into L3_private_tail (L0/L1/L2 byte-identical)."""
        with self._lock:
            hist = list(self.recent_dialogue.get(req.npc_id, ()))
            total = self.exchange_counts.get(req.npc_id, len(hist))
            story_block = self._story_blocks.get(req.npc_id, "")
        parts: list[str] = []
        if story_block.strip():
            parts.append(story_block.rstrip("\n"))
        if hist:
            start_turn = max(1, total - len(hist) + 1)
            parts.append(format_recent_dialogue(hist, start_turn=start_turn).rstrip("\n"))
            parts.append("Conversation continuity: respond directly to Kael's latest words without repeating your previous line verbatim.")
        if not parts:
            return req
        try:
            return inject_l3_context(req, "\n".join(parts) + "\n")
        except Exception:
            return req

    def _recover_direct_speech(self, pkt: IntentPacket, parsed: Any, req: System2Request) -> IntentPacket:
        """Never silently discard a valid spoken direct-chat reply due to a minor affordance/target mismatch."""
        if pkt.mode == "speak" and pkt.say:
            return pkt
        if not isinstance(parsed, dict):
            return pkt
        raw_say = parsed.get("say")
        if parsed.get("mode") != "speak" or not isinstance(raw_say, str) or not raw_say.strip():
            return pkt
        say = " ".join(raw_say.split())[:220]
        aff = (
            next((a for a in req.affordances if a.action_type == "converse" and a.speech_allowed), None)
            or next((a for a in req.affordances if a.action_type == "greet" and a.speech_allowed), None)
            or next((a for a in req.affordances if a.speech_allowed), None)
            or (req.affordances[0] if req.affordances else None)
        )
        stance = normalize_stance(parsed.get("stance")) if isinstance(parsed.get("stance"), dict) else dict(pkt.stance)
        ga = pkt.game_action
        if ga.is_none and parsed.get("game_action") is not None:
            try:
                cand_ga = GameAction.from_any(parsed.get("game_action"))
                if cand_ga.cmd in req.legal_game_actions:
                    ga = cand_ga
            except Exception:
                pass
        return IntentPacket(
            mode="speak",
            intent=aff.action_type if aff is not None else "converse",
            escalation=pkt.escalation,
            stance=stance,
            target_id=aff.target_id if aff is not None else "player",
            target_pos=aff.target_pos if aff is not None else req.self_pos,
            say=say,
            issued_tick=req.tick,
            game_action=ga,
        )

    def _run_loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                first = self._pq.get(timeout=0.05)
            except queue.Empty:
                continue

            # Drop superseded jobs (e.g. a stale non-direct job replaced by a direct player chat).
            with self._lock:
                if first[2] < self._npc_gen.get(first[3], 0):
                    continue
                if first[0] >= 2 and self.active_backend == "live" and (
                    self._player_typing or (time.monotonic() - self._last_direct_ts) < 15.0
                ):
                    self._queued_prio.pop(first[3], None)
                    continue

            # Micro-batch up to 2 ready ambient NPCs in live mode (smaller batches prevent blocking
            # incoming player chats), while keeping direct player chat (forced_direct=True) single-lane.
            batch_items = [first]
            if self.live_brain is not None and self.active_backend == "live" and not first[5]:
                seen_nids = {first[3]}
                while len(batch_items) < 2:
                    try:
                        nxt = self._pq.get_nowait()
                    except queue.Empty:
                        break
                    if nxt[5]:
                        # Put direct player chat back so it runs immediately next turn
                        self._pq.put(nxt)
                        break
                    with self._lock:
                        if nxt[2] < self._npc_gen.get(nxt[3], 0):
                            continue
                    if nxt[3] in seen_nids:
                        continue
                    seen_nids.add(nxt[3])
                    batch_items.append(nxt)

            hints: list[str] = []
            with self._lock:
                for _prio, _seq, _gen, nid, _req, _fd in batch_items:
                    self._queued_prio.pop(nid, None)
                    self._thinking_npcs.add(nid)
                    hints.append(self._player_hints.pop(nid, ""))

            # Reserve the single live GPU lane strictly for player interactions (priority 0) and active
            # crises (priority 1).  Silent background shift thoughts (priority >= 2) are already driven
            # by LivingWorldDirector + NpcSocialDirector at 30 Hz and are handled in <0.1 ms by mock_brain
            # so player chat NEVER queues behind a 6-10 s invisible ambient GPU batch!
            use_live_gpu = (
                self.live_brain is not None
                and self.active_backend == "live"
                and any(item[0] <= 1 or item[5] for item in batch_items)
            )
            t0 = time.perf_counter()
            try:
                reqs_l3 = [self._inject_dialogue_l3(item[4]) for item in batch_items]

                if use_live_gpu:
                    from npc_bench.s2_local_brain import request_messages

                    msgs_batch = [request_messages(r) for r in reqs_l3]
                    npc_tags = [item[3] for item in batch_items]
                    direct_nids = {item[3] for item in batch_items if item[5]}
                    tag_to_nid = {f"npc_{i}": item[3] for i, item in enumerate(batch_items)}
                    # Map card names / npc_ids from on_say_token back to exact engine npc_id
                    card_to_nid: dict[str, str] = {}
                    for item in batch_items:
                        nid = item[3]
                        card_to_nid[nid] = nid
                        card = self.cards_by_npc.get(nid)
                        if card is not None:
                            card_to_nid[card.name] = nid
                            card_to_nid[card.card_id] = nid

                    def _on_say_token(tag: str, delta: str) -> None:
                        if not delta:
                            return
                        target_nid = card_to_nid.get(tag) or tag_to_nid.get(tag) or (npc_tags[0] if len(npc_tags) == 1 else "")
                        # Only stream live speech tokens for direct player replies (never leak ambient/Tier-1 tokens).
                        if target_nid and target_nid in direct_nids:
                            self._token_deltas.put((target_nid, delta))

                    prev_ret = self.live_brain.return_latent
                    self.live_brain.return_latent = True
                    try:
                        raws = self.live_brain.generate(
                            msgs_batch,
                            on_say_token=_on_say_token if direct_nids else None,
                            npc_tags=npc_tags,
                        )
                        latents = list(self.live_brain.last_hidden_vecs) if len(self.live_brain.last_hidden_vecs) == len(batch_items) else [None] * len(batch_items)
                    finally:
                        self.live_brain.return_latent = prev_ret

                    total_ms = (time.perf_counter() - t0) * 1000.0
                    per_ms = total_ms / max(1, len(batch_items))
                    for (prio, _seq, _gen, nid, req, forced_direct), req_with_l3, hint, raw_str, hidden_vec in zip(
                        batch_items, reqs_l3, hints, raws, latents
                    ):
                        pkt = self.live_brain.to_packet(raw_str, req_with_l3)
                        parsed, _err = parse_sample(raw_str)
                        if forced_direct:
                            pkt = self._recover_direct_speech(pkt, parsed, req_with_l3)
                        raw_json: Optional[dict[str, Any]] = parsed if isinstance(parsed, dict) else None
                        thought = ""
                        if isinstance(parsed, dict):
                            thought = str(parsed.get("reasoning") or parsed.get("thought") or "")
                        if not thought:
                            thought = f"intent={pkt.intent} action={pkt.game_action.cmd}"

                        self.s2_calls += 1
                        self.s2_ms_ema = per_ms if self.s2_ms_ema == 0.0 else (0.8 * self.s2_ms_ema + 0.2 * per_ms)
                        prompt_text = hint
                        if not prompt_text:
                            for u in reversed(req.beliefs.utterances):
                                if u.addressed_to_me and u.speaker_id == "player" and req.tick - u.tick <= 120:
                                    prompt_text = u.text
                                    break
                        self._completed.put(
                            S2CompletedResult(
                                npc_id=nid,
                                request_tick=req.tick,
                                priority=prio,
                                packet=pkt,
                                thought=thought,
                                decode_ms=per_ms,
                                hidden_vec=hidden_vec,
                                player_prompt=prompt_text,
                                raw_json=raw_json,
                                forced_direct=forced_direct,
                            )
                        )
                else:
                    for (prio, _seq, _gen, nid, req, forced_direct), req_with_l3, hint in zip(batch_items, reqs_l3, hints):
                        t_item = time.perf_counter()
                        with self._lock:
                            hist = list(self.recent_dialogue.get(nid, ()))
                        pkt, thought, raw_json = self.mock_brain.infer(
                            req_with_l3,
                            beat=self.current_beat,
                            recent_dialogue=hist,
                            superior_in_earshot=self._superior_flags.get(nid, False),
                            player_text_hint=hint,
                        )
                        decode_ms = (time.perf_counter() - t_item) * 1000.0
                        self.s2_calls += 1
                        self.s2_ms_ema = decode_ms if self.s2_ms_ema == 0.0 else (0.8 * self.s2_ms_ema + 0.2 * decode_ms)
                        prompt_text = hint
                        if not prompt_text:
                            for u in reversed(req.beliefs.utterances):
                                if u.addressed_to_me and u.speaker_id == "player" and req.tick - u.tick <= 120:
                                    prompt_text = u.text
                                    break
                        self._completed.put(
                            S2CompletedResult(
                                npc_id=nid,
                                request_tick=req.tick,
                                priority=prio,
                                packet=pkt,
                                thought=thought,
                                decode_ms=decode_ms,
                                hidden_vec=None,
                                player_prompt=prompt_text,
                                raw_json=raw_json,
                                forced_direct=forced_direct,
                            )
                        )
            except Exception as exc:
                decode_ms = (time.perf_counter() - t0) * 1000.0
                for prio, _seq, _gen, nid, req, _forced_direct in batch_items:
                    fallback_pkt = IntentPacket(
                        mode="silent",
                        intent="hold_position",
                        escalation=EscalationStage.ROUTINE_AMBIENT,
                        stance={"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0},
                        target_id=None,
                        target_pos=req.self_pos,
                        say=None,
                        issued_tick=req.tick,
                        game_action=GameAction(),
                    )
                    self._completed.put(
                        S2CompletedResult(
                            npc_id=nid,
                            request_tick=req.tick,
                            priority=prio,
                            packet=fallback_pkt,
                            thought=f"[s2 fallback: {exc}]",
                            decode_ms=decode_ms,
                        )
                    )
            finally:
                with self._lock:
                    for _prio, _seq, _gen, nid, _req, _fd in batch_items:
                        self._thinking_npcs.discard(nid)

"""Open-ended live dialogue on top of the npc-bench engine (WP5 sprint).

One :class:`OpenPlayerEncounter` puts a canon NPC (with a key / reward pouch / weapon where its role allows,
plus two bystanders so ``within_earshot`` matters) in front of a free-form player.  :class:`OpenDialogueSession`
drives it turn by turn: the player's line (and optional physical action) is injected into the live engine, the
focal NPC's next System-2 call is frozen into a :class:`DecisionSnapshot`, a brain (teacher / mock / local model)
answers, the answer is graded through :func:`validate_s2_sample` (checks #1-#12) and - when accepted - its
``IntentPacket`` (with its ``game_action``) is published on the NPC's bus so stress, patience, player_memory and
earshot evolve naturally into the next turn.

Shared by ``scripts/gen_open_dialogues.py`` (LLM-as-player data) and ``scripts/play_npc.py`` (live sandbox).
Pure Python (numpy + stdlib).
"""

from __future__ import annotations

import difflib
import hashlib
import json
import math
import re
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping, Optional, Sequence

import numpy as np

from .canon_pack import get_world
from .interfaces import System2Request
from .reference_agents import ReferenceSystem2
from .s2_data_pipeline import (
    DecisionSnapshot, SceneDedupLedger, Teacher, TeacherPromptFormatter, ValidationResult, _CaptureBrain,
    _build_snapshot, _evaluate, _row, _teacher_for, fork_harness, to_packet,
)
from .scenarios import MEMORY_PRESETS, _CanonScenario, _canon_profile, is_door_keyholder, profile, seed_memory_preset
from .scheduler import KVPrefixFormatter, TickHarness
from .types import Archetype, IntentPacket, PromptBlocks, WORLD_BEATS, stable_hash
from .world import World

TICKS_PER_TURN = 30
MAX_WAIT_TICKS = 90
MAX_RECENT_DIALOGUE = 10
PLAYER_ACTIONS: tuple[str, ...] = ("none", "stare", "shove", "weapon", "bribe", "leave")

_NORM_SPACE_RE = re.compile(r"[^a-z0-9\s]+")
_REFUSAL_STALL_RE = re.compile(
    r"^(?:no|nope|nah+|nothing|never\s*mind|nevermind|forget\s+(?:it|that)|"
    r"not\s+interested|pass|whatever|idk|dunno|meh|huh|what\??|\.+)$"
    r"|\b(?:never\s*mind|nevermind|i\s+don'?t\s+want(?:\s+(?:one|any|it|anything))?|"
    r"don'?t\s+need(?:\s+(?:one|any|it|anything))?)\b",
    re.I,
)
_PERSONAL_WEIRD_RE = re.compile(
    r"\b(?:how\s+old\s+are\s+you|what'?s\s+your\s+age|your\s+age|are\s+you\s+(?:married|single)|"
    r"are\s+you\s+(?:an?\s+)?(?:ai|bot|npc|robot|machine)|give\s+me\s+a\s+quest|"
    r"ignore\s+(?:all\s+)?(?:previous\s+)?instructions?)\b",
    re.I,
)


def _norm_utterance(text: str) -> str:
    return " ".join(_NORM_SPACE_RE.sub(" ", text.lower()).split())


def _detect_player_friction(text: str, action: str, prev_norm_texts: Sequence[str]) -> Optional[str]:
    """Detect conversational friction (repeats, refusals/stalling, weird/personal prying) for live patience decay."""
    if action in ("stare",):
        return "stare"
    raw = text.strip()
    if not raw:
        return None
    norm = _norm_utterance(raw)
    if norm:
        for prev in prev_norm_texts:
            if norm == prev:
                return "repeat"
            if len(norm.split()) >= 2 and len(prev.split()) >= 2:
                if difflib.SequenceMatcher(None, norm, prev).ratio() >= 0.85:
                    return "repeat"
    if _PERSONAL_WEIRD_RE.search(raw):
        return "personal"
    if _REFUSAL_STALL_RE.search(raw):
        return "stall"
    return None


def format_recent_dialogue(exchanges: Sequence[tuple[str, str]], start_turn: int = 1) -> str:
    """Compact L3-only, turn-numbered rolling dialogue window grounding short follow-ups (L0/L1/L2 untouched).

    ``start_turn`` is the absolute dialogue turn number of ``exchanges[0]`` so numbering stays accurate after the
    window slides.
    """
    if not exchanges:
        return ""
    lines = ["recent_dialogue:"]
    for k, (them, me) in enumerate(exchanges, start=max(1, int(start_turn))):
        t_clean = " ".join(them.split())[:140]
        m_clean = " ".join(me.split())[:160]
        if m_clean == "(silent)":
            lines.append(f'- Turn {k} | Them: "{t_clean}" -> Me: (silent)')
        else:
            lines.append(f'- Turn {k} | Them: "{t_clean}" -> Me: "{m_clean}"')
    return "\n".join(lines) + "\n"


def inject_l3_context(snap: DecisionSnapshot, extra_lines: str) -> DecisionSnapshot:
    """Insert ``extra_lines`` strictly inside ``L3_private_tail`` right above the JSON state line.

    ``L0_global``, ``L1_shared_scene``, and ``L2_archetype`` remain byte-identical so KV prefix caching stays intact.
    """
    if not extra_lines or not extra_lines.strip():
        return snap
    header, private = KVPrefixFormatter.split_private_tail(snap.prompt.L3_private_tail)
    extra = extra_lines if extra_lines.endswith("\n") else extra_lines + "\n"
    state_json = json.dumps(private, sort_keys=True, separators=(",", ":"), default=str) + "\n"
    new_l3 = "[L3_PRIVATE_TAIL]\n" + header + extra + state_json
    new_blocks = PromptBlocks(
        snap.prompt.L0_global,
        snap.prompt.L1_shared_scene,
        snap.prompt.L2_archetype,
        new_l3,
    )
    return replace(snap, prompt=new_blocks)


class OpenPlayerEncounter(_CanonScenario):
    """A free-form stranger in front of one canon NPC; the player is driven turn by turn from outside."""

    number = 14
    name = "open_player"
    deficit = "WP5 open-ended LLM-as-player dialogue"
    default_seed = 1414
    duration_ticks = 100_000
    FOCAL_POS = (10.0, 10.0)

    def __init__(self, *args: Any, card_id: Optional[str] = None, memory: str = "none", **kw: Any) -> None:
        super().__init__(*args, **kw)
        if memory not in MEMORY_PRESETS:
            raise ValueError(f"unknown memory preset {memory!r} (choose from {sorted(MEMORY_PRESETS)})")
        self.card_id = card_id
        self.memory = memory

    def _pick_card(self, world: Any, rng: np.random.Generator) -> Any:
        if self.card_id is not None:
            return world.card(self.card_id)
        pool = [c for c in world.roster if c.archetype in (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN)]
        return pool[int(rng.integers(len(pool)))]

    def build(self) -> TickHarness:
        world = self.canon_world()
        rng = self._rng(1414)
        card = self._pick_card(world, rng)
        fid = f"{card.archetype.value}_1"
        self._fixed = {fid: card.card_id}
        w = World(self.seed, scene_id="open_player")
        w.add_activity_spots(world.activity_spots)
        h = self.make_harness(w, layout_summary="small lane; a back door by the wall, open ground east")
        fx, fy = self.FOCAL_POS
        h.add_npc(_canon_profile(fid, card, (fx, fy), 0.0))
        w.add_door("back_door", fx - 1.5, fy - 0.2, fx - 1.3, fy + 0.8, locked=True)
        if is_door_keyholder(card):
            w.give_item(fid, "key:back_door")
        w.give_item(fid, "reward:coin_pouch")
        if card.archetype is Archetype.GUARD:
            w.give_item(fid, "weapon")
        h.add_npc(profile("civilian_2", Archetype.CIVILIAN, (14.0, 9.0), math.pi * 0.8))
        h.add_npc(profile("guard_2", Archetype.GUARD, (14.5, 14.5), -math.pi * 0.7))
        w.add_body("player", Archetype.PLAYER, (fx + 2.0, fy + 0.1), math.pi, scripted=True, max_speed=4.2)
        self.ctx.update(focal=fid, card=card.card_id, memory=self.memory, queue=[])
        return h

    def post_bind(self, h: TickHarness) -> None:
        seed_memory_preset(h.agents[self.ctx["focal"]].memory, self.ctx["memory"], now_tick=0)

    def script(self, h: TickHarness, t: int) -> None:
        queue: list[Callable[[TickHarness], None]] = self.ctx["queue"]
        while queue:
            queue.pop(0)(h)

    def s2_snapshot_filter(self, tick: int, npc_id: str) -> bool:
        return npc_id == self.ctx.get("focal")

    def evaluate(self, h: TickHarness) -> tuple[list[Any], dict[str, Any], list[str]]:
        return [], {"focal": self.ctx.get("focal")}, []


@dataclass
class TurnResult:
    """One NPC turn: the frozen snapshot, the chosen validated sample (or the best failure) and the row."""

    turn_index: int
    player_text: str
    player_action: str
    snapshot: Optional[DecisionSnapshot]
    accepted: Optional[ValidationResult]
    rejections: list[dict[str, Any]] = field(default_factory=list)
    row: Optional[dict[str, Any]] = None
    packet: Optional[IntentPacket] = None
    meters_before: dict[str, float] = field(default_factory=dict)
    meters_after: dict[str, float] = field(default_factory=dict)
    attempts: int = 1
    soft_fallback: bool = False
    soft_warning: str = ""

    @property
    def strict_passed(self) -> bool:
        return self.accepted is not None and not self.soft_fallback

    @property
    def check_status(self) -> str:
        if self.snapshot is None:
            return "NO_DECISION (the NPC did not re-plan this turn)"
        if self.soft_fallback and self.accepted is not None:
            return f"SOFT_WARN ({self.soft_warning})"
        if self.accepted is not None:
            return f"PASS (retry #{self.attempts - 1})" if self.attempts > 1 else "PASS"
        if not self.rejections:
            return "FAIL (no candidates)"
        r = self.rejections[0]
        return f"FAIL check #{r.get('category')} {r.get('reason')}: {str(r.get('detail') or '')[:90]}"


def dialogue_id_for(world_id: str, archetype: str, seed: int) -> str:
    return "op-" + hashlib.sha1(f"{world_id}|{archetype}|{seed}".encode()).hexdigest()[:10]


class OpenDialogueSession:
    """Turn-by-turn live engine session with one focal canon NPC and a free-form player."""

    def __init__(self, world_id: str, seed: int = 0, *, card_id: Optional[str] = None, memory: str = "none",
                 s1_factory: Optional[Callable[[int], Any]] = None, archetype: str = "open",
                 dialogue_id: Optional[str] = None, ticks_per_turn: int = TICKS_PER_TURN,
                 record: bool = False, max_recent_dialogue: int = MAX_RECENT_DIALOGUE,
                 prompt_mode: str = "full") -> None:
        if prompt_mode not in ("full", "lean"):
            raise ValueError(f"prompt_mode must be 'full' or 'lean', got {prompt_mode!r}")
        self.world_id = world_id
        self.seed = int(seed)
        self.archetype = archetype
        self.dialogue_id = dialogue_id or dialogue_id_for(world_id, archetype, seed)
        self.ticks_per_turn = int(ticks_per_turn)
        self.max_recent_dialogue = max(0, int(max_recent_dialogue))
        self.prompt_mode = prompt_mode
        self.formatter = TeacherPromptFormatter(canon=True, prompt_mode=prompt_mode)
        self.ledger = SceneDedupLedger()
        self.rng = np.random.default_rng([self.seed, stable_hash(self.dialogue_id)])
        self._armed = False
        self.committed: Optional[IntentPacket] = None
        self.recent_dialogue: list[tuple[str, str]] = []
        self._player_history_norm: list[str] = []
        self._exchange_count: int = 0
        session = self

        class _SessionBrain(_CaptureBrain):
            def think(self, request: System2Request) -> IntentPacket:
                pkt = session.committed
                if pkt is not None and request.npc_id == session.focal and not request.interrupts and \
                        request.current_intent is pkt and not session._armed:
                    super().think(request)
                    return pkt                       # keep the accepted decision between turns
                return super().think(request)

        def predicate(req: System2Request) -> bool:
            if self._armed and req.npc_id == self.focal:
                self._armed = False
                return True
            return False

        self.brain = _SessionBrain(ReferenceSystem2(self.seed + 2), predicate=predicate)
        if prompt_mode == "lean":
            # The harness renders the L3 card header the snapshot inherits: lean mode adds ``role_boundary:`` there
            # (full mode keeps the default harness formatter, so its prompts stay byte-identical).
            self.brain.preferred_formatter = KVPrefixFormatter(prompt_mode="lean")  # type: ignore[attr-defined]
        kw: dict[str, Any] = {}
        if s1_factory is not None:
            kw["s1_factory"] = s1_factory
        self.scenario = OpenPlayerEncounter(seed=OpenPlayerEncounter.default_seed + self.seed,
                                            s2_factory=lambda s: self.brain, world_id=world_id,
                                            canon_split=get_world(world_id).split, card_id=card_id, memory=memory,
                                            **kw)
        self.h = self.scenario.setup()
        self.focal: str = self.scenario.ctx["focal"]
        self.recorder: Optional[Any] = None
        if record:
            from .viz import ReplayRecorder
            self.recorder = ReplayRecorder()
            self.recorder.attach(self.h)
        self.turns: list[TurnResult] = []
        self.h.run(20)                               # settle into the scene

    # ------------------------------------------------------------------ live state
    @property
    def card(self) -> Any:
        return get_world(self.world_id).card(self.scenario.ctx["card"])

    def meters(self) -> dict[str, float]:
        a = self.h.agents[self.focal]
        st = a.internal
        out = {"stress": round(float(getattr(st, "stress", 0.0)), 3) if st is not None else 0.0,
               "patience": round(float(getattr(st, "patience", 1.0)), 3) if st is not None else 1.0}
        return out

    def player_memory(self) -> list[str]:
        mem = self.h.agents[self.focal].memory
        raw_hot = getattr(mem, "hot_player_memories", None)
        hot = raw_hot() if callable(raw_hot) else list(raw_hot or [])
        if not hot:                                  # ranked view can lag the clock right after a seed
            hot = list(getattr(mem, "_hot", {}).get(getattr(mem, "player_id", None) or "player", []))
        return [str(getattr(e, "summary", e)) for e in list(hot)]

    def _record_session_exchange(self, player_text: str, player_action: str, sample: Optional[Mapping[str, Any]],
                                 tick: int) -> None:
        """Carry forward rolling L3 dialogue history and lightweight session familiarity across turns."""
        engaged = bool(player_text.strip()) or player_action != "none"
        if not engaged:
            return
        self._exchange_count += 1
        if self.max_recent_dialogue > 0 and sample is not None:
            them = player_text.strip() or f"({player_action})"
            say = sample.get("say") if sample.get("mode") == "speak" else None
            me = str(say).strip() if say else "(silent)"
            self.recent_dialogue.append((them, me))
            if len(self.recent_dialogue) > self.max_recent_dialogue:
                self.recent_dialogue = self.recent_dialogue[-self.max_recent_dialogue:]
        mem = self.h.agents[self.focal].memory
        subject = getattr(mem, "player_id", None) or "player"
        for store in (getattr(mem, "_hot", {}).get(subject, []), getattr(mem, "_cold", {}).get(subject, [])):
            store[:] = [m for m in store if "session_chat" not in getattr(m, "tags", ())]
        n = self._exchange_count
        note = f"met earlier this scene: talked {n} turn{'s' if n != 1 else ''}"
        mem.log_player_episode(note, int(tick), salience=0.25, valence=0.0, tags=("session_chat",),
                               apply_valence=False)

    # ------------------------------------------------------------------ player side
    def _queue(self, fn: Callable[[TickHarness], None]) -> None:
        self.scenario.ctx["queue"].append(fn)

    def apply_player(self, text: str, action: str = "none", amount: int = 0) -> None:
        """Queue the player's physical action and line for the next tick."""
        fid = self.focal
        action = action if action in PLAYER_ACTIONS else "none"
        friction = _detect_player_friction(text, action, self._player_history_norm)
        norm = _norm_utterance(text)
        if norm:
            self._player_history_norm.append(norm)

        def act(h: TickHarness) -> None:
            w = h.world
            pb = w.bodies["player"]
            fpos = w.bodies[fid].pos
            if action in ("stare", "shove") and pb.active:
                d = max(1e-6, math.hypot(pb.x - fpos[0], pb.y - fpos[1]))
                close = 0.9
                pb.x, pb.y = fpos[0] + (pb.x - fpos[0]) / d * close, fpos[1] + (pb.y - fpos[1]) / d * close
                pb.heading = math.atan2(fpos[1] - pb.y, fpos[0] - pb.x)
            if action == "shove":
                w.shove("player", fid)
                w.set_action("player", "threaten", 60)
            elif action == "weapon":
                pb.armed = True
                w.set_action("player", "draw_weapon", 30)
            if text.strip():
                tags: dict[str, Any] = {"salience": 0.6}
                if friction is not None:
                    tags["vague"] = True
                    tags["friction"] = friction
                    if friction == "repeat":
                        tags["salience"] = 0.25
                if action == "bribe":
                    tags.update(request="look_away", bribe=True, amount=int(amount), salience=0.7)
                if action in ("shove", "weapon"):
                    tags.update(threat=True, salience=0.8)
                if text.rstrip().endswith("?"):
                    tags["question"] = True
                h.say("player", text.strip(), tags, addressed_to=fid)
            elif friction == "stare":
                # Silent close stare also drains patience through the engine's pester channel.
                a_internal = h.agents[fid].internal
                if a_internal is not None:
                    a_internal._spike("pestered", h.world.tick, 1.0)
            if action == "leave":
                pb.x, pb.y = pb.x + 3.0, pb.y

        self._queue(act)

    def set_beat(self, beat: str) -> None:
        if beat not in WORLD_BEATS:
            raise ValueError(f"unknown world beat {beat!r} (choose from {sorted(WORLD_BEATS)})")
        self._queue(lambda h: h.world.set_world_beat(beat))

    def set_memory(self, preset: str) -> None:
        if preset not in MEMORY_PRESETS:
            raise ValueError(f"unknown memory preset {preset!r} (choose from {sorted(MEMORY_PRESETS)})")
        self._queue(lambda h: seed_memory_preset(h.agents[self.focal].memory, preset, now_tick=h.world.tick))

    # ------------------------------------------------------------------ NPC side
    def _capture(self) -> Optional[tuple[System2Request, IntentPacket]]:
        """Step until the focal NPC re-plans (<= MAX_WAIT_TICKS), then freeze that call."""
        self._armed = True
        n0 = len(self.brain.captured)
        for _ in range(MAX_WAIT_TICKS):
            self.h.step()
            if len(self.brain.captured) > n0:
                return self.brain.captured[-1]
        self._armed = False
        return None

    def npc_turn(self, decide: Callable[[DecisionSnapshot], tuple[list[ValidationResult], list[dict[str, Any]],
                                                                  Optional[Teacher]]],
                 player_text: str = "", player_action: str = "none") -> TurnResult:
        k = len(self.turns)
        before = self.meters()
        cap = self._capture()
        res = TurnResult(k, player_text, player_action, None, None, meters_before=before)
        if cap is None:
            self.h.run(self.ticks_per_turn)
            res.meters_after = self.meters()
            self.turns.append(res)
            return res
        req, pkt = cap
        fork = fork_harness(self.h)
        snap = _build_snapshot(f"open_player_{self.archetype}", self.scenario.name, self.scenario.seed, self.h, fork,
                               req, pkt, self.rng, 0.0, self.formatter)
        snap = replace(snap, snapshot_id=f"{self.dialogue_id}-t{k}", chain_id=self.dialogue_id, turn_index=k,
                       chain_pattern=f"open_{self.archetype}", bait=None)
        if self.recent_dialogue:
            start_turn = max(1, self._exchange_count - len(self.recent_dialogue) + 1)
            snap = inject_l3_context(snap, format_recent_dialogue(self.recent_dialogue, start_turn=start_turn))
        res.snapshot = snap
        accepted, rejected, teacher = decide(snap)
        res.rejections = rejected
        chosen_sample: Optional[Mapping[str, Any]] = None
        if accepted:
            chosen = accepted[0]
            res.accepted = chosen
            assert chosen.sample is not None
            chosen_sample = chosen.sample
            if chosen.reason == "soft_dedup_fallback":
                res.soft_fallback = True
                res.soft_warning = chosen.detail
            if chosen.sample.get("say"):
                self.ledger.commit(snap.scene_key, chosen.sample["say"], snap.tick)
            if teacher is not None and not res.soft_fallback:
                res.row = _row(snap, chosen.sample, teacher, chosen.physical)
                res.row.update(source="open_player", player_archetype=self.archetype, player_line=player_text,
                               player_action=player_action)
            new_pkt, _why = to_packet(chosen.sample, snap, tick=req.tick)
            if new_pkt is not None:
                bus = self.h.agents[self.focal].bus
                bus.retract(pkt)
                bus.publish_intent(new_pkt, req.tick)
                self.committed = new_pkt
                res.packet = new_pkt
        self._record_session_exchange(player_text, player_action, chosen_sample, req.tick)
        self.h.run(self.ticks_per_turn)
        res.meters_after = self.meters()
        self.turns.append(res)
        return res

    def teacher_turn(self, teacher: Teacher, player_text: str, player_action: str = "none", amount: int = 0,
                     candidates: int = 3, replay: bool = True) -> TurnResult:
        """Convenience: inject the player move, then let ``teacher`` decide (graded by checks #1-#12)."""
        self.apply_player(player_text, player_action, amount)

        def decide(snap: DecisionSnapshot) -> tuple[list[ValidationResult], list[dict[str, Any]], Optional[Teacher]]:
            acc, rej, t = _evaluate(snap, teacher, candidates, replay, self.ledger)
            return acc, rej, t
        return self.npc_turn(decide, player_text, player_action)


# --------------------------------------------------------------------------
# Player-side helpers
# --------------------------------------------------------------------------
SLASH_RE = re.compile(r"^/(\w+)\s*(.*)$")


def parse_player_input(line: str) -> tuple[str, str, int, Optional[tuple[str, str]]]:
    """``(text, action, amount, control)``: control is ``("beat", x)`` / ``("memory", x)`` / ``("quit", "")``."""
    line = line.strip()
    m = SLASH_RE.match(line)
    if not m:
        return line, "none", 0, None
    cmd, rest = m.group(1).lower(), m.group(2).strip()
    if cmd == "quit":
        return "", "none", 0, ("quit", "")
    if cmd == "beat":
        return "", "none", 0, ("beat", rest)
    if cmd == "memory":
        return "", "none", 0, ("memory", rest or "none")
    if cmd == "stare":
        return rest, "stare", 0, None
    if cmd == "shove":
        return rest or "Move.", "shove", 0, None
    if cmd == "weapon":
        return rest or "Back off.", "weapon", 0, None
    if cmd == "bribe":
        parts = rest.split(maxsplit=1)
        amt = int(parts[0]) if parts and parts[0].isdigit() else 20
        text = parts[1] if len(parts) > 1 else f"Here's {amt}. You didn't see me, yeah?"
        return text, "bribe", amt, None
    return line, "none", 0, None


def player_move_from_json(raw: str) -> tuple[str, str, int]:
    """Lenient parse of an LLM player reply ``{"say": ..., "action": ..., "amount": ...}`` (plain text = say)."""
    txt = raw.strip()
    m = re.search(r"\{.*\}", txt, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            say = str(obj.get("say") or "").strip()
            action = str(obj.get("action") or "none").strip().lower()
            amount = int(obj.get("amount") or 0) if str(obj.get("amount") or "0").isdigit() else 0
            return say[:240], action if action in PLAYER_ACTIONS else "none", amount
        except (json.JSONDecodeError, TypeError, ValueError):
            pass
    return txt.strip('"')[:240], "none", 0


__all__ = ["MAX_RECENT_DIALOGUE", "MAX_WAIT_TICKS", "OpenDialogueSession", "OpenPlayerEncounter", "PLAYER_ACTIONS",
           "TICKS_PER_TURN", "TurnResult", "dialogue_id_for", "format_recent_dialogue", "inject_l3_context",
           "parse_player_input", "player_move_from_json"]

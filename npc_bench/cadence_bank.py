"""Spoken-English cadence seed bank (WP2.7).

A small, 100% original bank of everyday spoken-English lines (2-12 words, plain words, natural contractions,
mild interruptions and trail-offs), bucketed by mood.  Live teachers get three mood-matched lines as an
**ephemeral** rhythm hint appended to the user prompt (``[EPHEMERAL_CADENCE_HINT]``); the hint is never part
of the cached L0-L3 prefix and is stripped before any row is written to training JSONL.  Check #12
(``plain_english_and_anti_drama``) rejects candidates that copy a hint verbatim or share a 4-word run with it.

An optional external JSON bank (``{"mood": ["line", ...], ...}``, e.g. produced by
``scripts/extract_cadence_bank.py`` from local transcripts) can be merged with or replace the built-in bank.
Everything here is deterministic given an explicit ``np.random.Generator``; no network, no third-party text.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from types import MappingProxyType
from typing import Any, Mapping, Optional, Sequence

import numpy as np

MOODS: tuple[str, ...] = ("hurried", "guarded", "annoyed", "warm_casual", "deflecting", "tired", "startled",
                          "suspicious")

#: Built-in original bank: 20 lines per mood (160 lines).  Written for this project; no corpus text.
BUILTIN_BANK: Mapping[str, tuple[str, ...]] = MappingProxyType({
    "hurried": (
        "Look, I'm already late.", "Can't stop, sorry.", "Yeah, gotta run.", "Walk with me if you want.",
        "Not now, I'm on my way out.", "Make it quick, okay?", "Hold that thought.", "I really gotta go.",
        "Later, alright? Later.", "Sorry, my ride's here.", "Two seconds. Go.", "I'm running behind as it is.",
        "Ask me tomorrow.", "Gotta catch the next one.", "Yep, yep, coming through.", "Can this wait?",
        "I'm so late it's not even funny.", "Quick question or long one?", "Okay, talk while I walk.",
        "No time, sorry. Really."),
    "guarded": (
        "Depends who's asking.", "Why do you want to know?", "I'd rather not say.", "Hm. Maybe.",
        "That's kind of my business.", "I don't really know you.", "Let's leave it there.", "Not something I talk about.",
        "I'll think about it.", "Could be. Could be not.", "Who sent you over here?", "I keep to myself, mostly.",
        "Eh, I wouldn't know.", "I'm good, thanks.", "Let me stop you there.", "You're asking a lot.",
        "We'll see.", "Nah, I'm fine where I am.", "That's not really up to me.", "I'd check with someone else."),
    "annoyed": (
        "Not right now, please.", "Seriously? Again?", "Can you not?", "I just told you.", "Give me a minute, okay?",
        "Oh, come on.", "That's not my problem.", "You're kidding me, right?", "Ugh, fine. What?",
        "I heard you the first time.", "Back up a little.", "Do you mind?", "This is the third time today.",
        "Wow. Okay.", "I'm not doing this right now.", "Just wait your turn.", "Yeah, no.", "Read the sign.",
        "Don't start with me.", "You've got to be kidding."),
    "warm_casual": (
        "Hey, how's it going?", "Oh, you're fine.", "No worries at all.", "Yeah, I get it.", "Long day, huh?",
        "Ha, tell me about it.", "Take your time, it's okay.", "You look like you need a coffee.",
        "Same as always, you know.", "Oh, good to see you.", "It happens, don't sweat it.", "Yeah, totally.",
        "Aw, that's nice.", "You hanging in there?", "Sure thing.", "Honestly, same.", "Not bad, not bad.",
        "Oh, I love that.", "Here, sit down a sec.", "Go on, I'm listening."),
    "deflecting": (
        "No idea, try the desk.", "Ask someone else, maybe.", "Not my department.", "Couldn't tell you.",
        "Beats me.", "I just work here.", "You'd have to ask them.", "I wasn't really paying attention.",
        "Huh. Didn't notice.", "That's above my pay grade.", "Maybe ask around?", "I wasn't here then.",
        "Eh, wouldn't know about that.", "Try the front.", "Different shift, sorry.", "Not sure, honestly.",
        "Don't look at me.", "Somebody else handles that.", "Hard to say.", "I'd have to check."),
    "tired": (
        "Long day. Long week.", "I'm just about done.", "Yeah... sure, whatever.", "Can't even think right now.",
        "Running on fumes here.", "Give me a sec.", "I've been up since five.", "My feet are killing me.",
        "Just let me sit.", "Mm. Okay.", "One more hour.", "I need a coffee first.", "Not today. I'm beat.",
        "Sorry, what was that?", "I'm half asleep, honestly.", "It's been a day.", "Can we do this later?",
        "Ugh, my back.", "Almost done. Almost.", "I'll get to it."),
    "startled": (
        "Wait—what did you say?", "Whoa, hey!", "Jeez, you scared me.", "What was that?", "Hey—watch it!",
        "Hold on, hold on.", "Oh! Didn't see you.", "What the—", "Did you hear that?", "Okay, okay, easy.",
        "Wait, what?", "Hey! Stop!", "Oh my god.", "Huh? Who's there?", "Whoa, back up!", "Sorry—what?",
        "Is everybody okay?", "Get back!", "Hey, hey, hey.", "What's going on?"),
    "suspicious": (
        "You were here earlier, weren't you?", "What's in the bag?", "Something's off here.",
        "That doesn't add up.", "Who told you that?", "You sure about that?", "Uh-huh. And then what?",
        "I've got my eye on you.", "Why are you hanging around?", "Funny, I don't remember you.",
        "Mind if I ask why?", "Didn't you just ask me that?", "Right. Sure you did.", "Where'd you get that?",
        "Hm. I don't buy it.", "Let me see that.", "You lost or something?", "Stay where I can see you.",
        "That's a strange question.", "Nobody comes back here."),
})

HINT_TAG = "[EPHEMERAL_CADENCE_HINT]"
HINT_END_TAG = "[/EPHEMERAL_CADENCE_HINT]"
HINT_INSTRUCTION = ("Match the plain, clipped rhythm of everyday speech like these examples; do not copy them "
                    "verbatim.")
#: Matches a complete hint block (and the blank line before it) anywhere in a prompt.
HINT_BLOCK_RE = re.compile(r"(?:\n\n)?" + re.escape(HINT_TAG) + r".*?" + re.escape(HINT_END_TAG) + r"\n?", re.S)

_WORD_RE = re.compile(r"[A-Za-z']+")


def words_of(text: str) -> list[str]:
    return [w.lower() for w in _WORD_RE.findall(text)]


def is_clean_line(line: str, min_words: int = 2, max_words: int = 12) -> bool:
    """2-12 plain words, no digits, no brackets or transcription symbols."""
    if not line or re.search(r"[\d<>\[\]{}()@=*%#_/\\|~^]", line):
        return False
    return min_words <= len(words_of(line)) <= max_words


def load_cadence_bank(path: Optional[str | Path] = None, mode: str = "merge") -> dict[str, tuple[str, ...]]:
    """The built-in bank, optionally merged with (``mode="merge"``) or replaced by (``"replace"``) a JSON file.

    The JSON file maps moods to lists of lines (unknown moods are ignored, unclean lines are dropped,
    duplicates are removed case-insensitively).  A replacing file falls back to the built-in lines for
    any mood it leaves empty, so every mood can always be sampled.
    """
    if mode not in ("merge", "replace"):
        raise ValueError("mode must be 'merge' or 'replace'")
    bank: dict[str, list[str]] = {m: list(BUILTIN_BANK[m]) for m in MOODS}
    if path is None:
        return {m: tuple(v) for m, v in bank.items()}
    data: Any = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, Mapping) and "moods" in data and isinstance(data["moods"], Mapping):
        data = data["moods"]
    if not isinstance(data, Mapping):
        raise ValueError("cadence bank JSON must map mood -> list of lines")
    for mood in MOODS:
        ext = [str(x).strip() for x in (data.get(mood) or []) if is_clean_line(str(x).strip())]
        if mode == "replace" and ext:
            bank[mood] = []
        seen = {x.lower() for x in bank[mood]}
        for line in ext:
            if line.lower() not in seen:
                bank[mood].append(line)
                seen.add(line.lower())
    return {m: tuple(v) for m, v in bank.items()}


_ACTIVE: dict[str, tuple[str, ...]] = {m: tuple(BUILTIN_BANK[m]) for m in MOODS}


def set_active_bank(bank: Optional[Mapping[str, Sequence[str]]]) -> None:
    """Install the bank used by :func:`sample_cadence_hints` (``None`` restores the built-in bank)."""
    global _ACTIVE
    src = bank if bank is not None else BUILTIN_BANK
    _ACTIVE = {m: tuple(src.get(m) or BUILTIN_BANK[m]) for m in MOODS}


def active_bank() -> Mapping[str, tuple[str, ...]]:
    return MappingProxyType(dict(_ACTIVE))


def sample_cadence_hints(mood: str, rng: np.random.Generator, k: int = 3,
                         bank: Optional[Mapping[str, Sequence[str]]] = None) -> list[str]:
    """``k`` distinct lines of ``mood`` (unknown moods fall back to ``guarded``)."""
    src = bank if bank is not None else _ACTIVE
    pool = list(src.get(mood) or src.get("guarded") or BUILTIN_BANK["guarded"])
    k = max(0, min(k, len(pool)))
    idx = rng.choice(len(pool), size=k, replace=False)
    return [pool[int(i)] for i in idx]


def _get(obj: Any, name: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(name, default)
    return getattr(obj, name, default)


def infer_mood_from_snapshot(snapshot: Any) -> str:
    """Heuristic mood for a decision snapshot (duck-typed: a ``DecisionSnapshot`` or a plain mapping).

    Priority: interrupt / crisis -> ``startled``; injection / meta probes / bait / theft -> ``suspicious``;
    a rushed agenda or bad weather beat -> ``hurried``; frayed internal state -> ``annoyed`` / ``tired``;
    self-interested characters whose stake is in play -> ``deflecting``; guards and wary characters ->
    ``guarded``; calm, warm characters -> ``warm_casual``.
    """
    canon = _get(snapshot, "canon")
    stress = float(_get(canon, "stress", 0.0) or 0.0) if canon is not None else 0.0
    patience = float(_get(canon, "patience", 1.0) if canon is not None else 1.0)
    style = str(_get(canon, "speech_style", "") or "") if canon is not None else ""
    polarity = int(_get(canon, "polarity", 1) or 1) if canon is not None else 1
    stake_active = bool(_get(canon, "stake_active", False)) if canon is not None else False
    tick_kind = str(_get(snapshot, "tick_kind", "") or "")
    agenda = str(_get(snapshot, "active_agenda", "") or "")
    beat = _get(snapshot, "world_beat")
    if _get(snapshot, "interrupt", False) or tick_kind == "crisis":
        return "startled"
    if _get(snapshot, "injection_kind") or _get(snapshot, "probe_kind") or _get(snapshot, "bait"):
        return "suspicious"
    if _get(snapshot, "game_pattern") in ("crime", "armed", "brawl"):
        return "suspicious"
    if agenda.startswith(("hurrying to", "heading to", "interrupted, hurrying")) or beat in ("rain", "dusk_curfew"):
        return "hurried"
    if stress >= 0.6 or patience <= 0.35:
        return "annoyed"
    if tick_kind == "busy" or stress >= 0.45:
        return "tired"
    if polarity < 0 and stake_active:
        return "deflecting"
    if _get(snapshot, "archetype") == "guard" or style in ("terse_blunt", "formal_procedural"):
        return "guarded" if stake_active or tick_kind == "negotiation" else "deflecting"
    if style in ("warm_colloquial", "nervous_rambler") or polarity > 0:
        return "warm_casual"
    return "guarded"


def render_hint_block(hints: Sequence[str]) -> str:
    """The ephemeral block appended to the end of a live teacher's user prompt."""
    lines = "\n".join(f"- {h}" for h in hints)
    return f"\n\n{HINT_TAG}\n{HINT_INSTRUCTION}\n{lines}\n{HINT_END_TAG}\n"


def strip_cadence_hints(text: str) -> str:
    """Remove every ephemeral hint block (and a dangling unterminated one) from ``text``."""
    out = HINT_BLOCK_RE.sub("", text)
    i = out.find(HINT_TAG)
    if i >= 0:
        out = out[:i].rstrip("\n")
    return out


def strip_hints_from_messages(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [dict(m, content=strip_cadence_hints(str(m.get("content", "")))) if isinstance(m.get("content"), str)
            else dict(m) for m in messages]


def contains_hint_text(text: str) -> bool:
    return HINT_TAG in text or HINT_END_TAG in text or HINT_INSTRUCTION in text


def ngrams(tokens: Sequence[str], n: int) -> set[tuple[str, ...]]:
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def hint_copy(say: str, hints: Sequence[str], n: int = 4) -> Optional[str]:
    """The hint ``say`` copies (verbatim, case-insensitive) or shares a >= ``n``-word run with, else ``None``."""
    norm = " ".join(words_of(say))
    toks = norm.split()
    grams = ngrams(toks, n)
    for h in hints:
        hn = " ".join(words_of(h))
        if not hn:
            continue
        if hn == norm:
            return h
        if grams and grams & ngrams(hn.split(), n):
            return h
    return None


__all__ = [
    "BUILTIN_BANK", "HINT_BLOCK_RE", "HINT_END_TAG", "HINT_INSTRUCTION", "HINT_TAG", "MOODS", "active_bank",
    "contains_hint_text", "hint_copy", "infer_mood_from_snapshot", "is_clean_line", "load_cadence_bank",
    "ngrams", "render_hint_block", "sample_cadence_hints", "set_active_bank", "strip_cadence_hints",
    "strip_hints_from_messages", "words_of",
]

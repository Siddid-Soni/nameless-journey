#!/usr/bin/env python3
"""Build a spoken-English cadence bank JSON from local conversation transcripts (WP2.7).

Usage::

    python scripts/extract_cadence_bank.py --input-dir <dir> --out data/cadence_bank.json

Supported inputs (searched recursively under ``--input-dir``):

* ``.trn`` - Santa Barbara Corpus of Spoken American English (SBCSAE) intonation-unit files: each line is
  ``<start> <end> [SPEAKER:] <text>`` (tab or space separated);
* ``.cha`` - TalkBank CHAT files: utterance tiers ``*ABC:\\t<text>`` (with tab-indented continuation lines);
  dependent tiers (``%mor``, ``%gra``, ...) and headers (``@...``) are skipped;
* ``.txt`` - plain transcripts, one utterance per line, optional ``NAME:`` speaker prefixes (``#`` comments).

Cleaning strips timestamps, speaker prefixes (``*ABC:``, ``MARILYN:``), CHAT / SBCSAE transcription
symbols (``<VOX ... VOX>`` / ``<...>`` scope markers - their words are kept, CHAT retracings
``<...> [/]`` are dropped, ``[...]`` codes are dropped while SBCSAE ``[overlap]`` words are kept,
``(H)``, ``(Hx)``, ``@`` laughter, ``=`` lengthening, ``--`` truncation, ``&`` fragments, ``xxx``
unintelligible, bullet time codes), keeps clean 2-14 word spoken lines, deduplicates them
case-insensitively and buckets them heuristically into the 8 cadence moods used by
:mod:`npc_bench.cadence_bank` (lines that match no mood are dropped).

Licensing note: external corpora such as SBCSAE are distributed under their own terms (SBCSAE is
CC BY-ND).  Lines extracted with this tool are used **only** as temporary rhythm hints shown to live
teacher models during generation; the ``[EPHEMERAL_CADENCE_HINT]`` block is stripped before any row is
saved to training JSONL, and check #12 rejects teacher outputs that copy a hint verbatim or share a
4-word run with it.  Do not commit extracted corpus text to the repository or ship it as training data.

Pure standard library; no network access.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Iterable, Optional, Sequence

MOODS: tuple[str, ...] = ("hurried", "guarded", "annoyed", "warm_casual", "deflecting", "tired", "startled",
                          "suspicious")

# --- cleaning -----------------------------------------------------------------------------------
TIMESTAMP_RE = re.compile(r"^\s*\d+(?:\.\d+)?\s+\d+(?:\.\d+)?\s*")           # SBCSAE "12.345 13.020"
BULLET_RE = re.compile(r"\x15[^\x15]*\x15")                                      # CHAT media bullets
SPEAKER_RE = re.compile(r"^\s*(?:\*[A-Z0-9]{2,4}:|[A-Z][A-Z0-9 _.'-]{0,24}:)\s*")
RETRACE_GROUP_RE = re.compile(r"<[^<>]*>\s*\[/{1,3}[^\]]*\]")                     # CHAT <so I> [/] (retraced words)
RETRACE_WORD_RE = re.compile(r"\S+\s*\[/{1,3}[^\]]*\]")                          # CHAT the [/] the
SB_SPAN_RE = re.compile(r"<([A-Z@%]{1,4})\s*(.*?)\s*\1>")                         # SBCSAE <VOX ... VOX>, <@ ... @>
ANGLE_RE = re.compile(r"<([^<>]*)>")                                              # remaining <...> scope: keep words
CODE_RE = re.compile(r"\[[^A-Za-z0-9\[\]][^\[\]]*\]")                              # CHAT codes [/] [= x] [+ x] [*] [: x]
OVERLAP_RE = re.compile(r"\[\d?\s*([^\[\]]*?)\s*\d?\]")                             # SBCSAE overlap [2 words 2]: keep
PAREN_CODE_RE = re.compile(r"\((?:H|Hx|TSK|COUGH|SNIFF|SWALLOW|THROAT|GASP|SIGH|[A-Z]{2,}|\.+|\d*\.?\d+)\)")
PAREN_ANY_RE = re.compile(r"\([^()]*\)")
SYMBOL_RE = re.compile(r"(@+\w*|=+|%+|~+|\^+|\+[.!?/\"<,]*|&[-=*]?\w*|\bxxx\b|\byyy\b|\bwww\b|\b0\w+|_+|#+|\|+)")
DASHES_RE = re.compile(r"\s*--+\s*")
SPACE_RE = re.compile(r"\s+")
WORD_RE = re.compile(r"[A-Za-z']+")


def clean_utterance(text: str) -> str:
    """Strip transcription markup from one utterance; returns '' when nothing speakable is left."""
    t = BULLET_RE.sub(" ", text)
    t = TIMESTAMP_RE.sub("", t)
    t = SPEAKER_RE.sub("", t)
    t = RETRACE_GROUP_RE.sub(" ", t)
    t = RETRACE_WORD_RE.sub(" ", t)
    for _ in range(3):                       # nested markup
        t = SB_SPAN_RE.sub(r" \2 ", t)
        t = CODE_RE.sub(" ", t)
        t = OVERLAP_RE.sub(r" \1 ", t)
        t = ANGLE_RE.sub(r" \1 ", t)
    t = PAREN_CODE_RE.sub(" ", t)
    t = PAREN_ANY_RE.sub(" ", t)
    t = SYMBOL_RE.sub(" ", t)
    t = DASHES_RE.sub("— ", t)
    t = re.sub(r"[{}<>\[\]()*\\/]", " ", t)
    t = SPACE_RE.sub(" ", t).strip(" ,;:")
    t = re.sub(r"\s+([,.!?])", r"\1", t)
    t = re.sub(r"([,.!?]){2,}", r"\1", t)
    t = re.sub(r"(—\s*)+$", "—", t)
    if not WORD_RE.search(t):
        return ""
    if t and t[0].isalpha():
        t = t[0].upper() + t[1:]
    if t and t[-1] not in ".!?—":
        t += "."
    return t


def keep_line(line: str, min_words: int = 2, max_words: int = 14) -> bool:
    if not line or re.search(r"\d", line):
        return False
    n = len(WORD_RE.findall(line))
    return min_words <= n <= max_words


# --- format readers -------------------------------------------------------------------------------
def read_trn(text: str) -> list[str]:
    out: list[str] = []
    for raw in text.splitlines():
        if not raw.strip():
            continue
        parts = raw.split("\t")
        body = parts[-1] if len(parts) >= 3 else raw
        out.append(body)
    return out


def read_cha(text: str) -> list[str]:
    out: list[str] = []
    current: Optional[str] = None
    for raw in text.splitlines():
        if raw.startswith("@") or raw.startswith("%"):
            if current is not None:
                out.append(current)
                current = None
            continue
        if raw.startswith("*"):
            if current is not None:
                out.append(current)
            current = raw
        elif raw.startswith(("\t", " ")) and current is not None:      # continuation line
            current += " " + raw.strip()
    if current is not None:
        out.append(current)
    return out


def read_txt(text: str) -> list[str]:
    return [ln for ln in text.splitlines() if ln.strip() and not ln.lstrip().startswith("#")]


READERS = {".trn": read_trn, ".cha": read_cha, ".txt": read_txt}


def extract_lines(paths: Iterable[Path]) -> list[str]:
    """Clean, filtered, de-duplicated spoken lines from every supported file (stable order)."""
    seen: set[str] = set()
    out: list[str] = []
    for p in sorted(paths):
        reader = READERS.get(p.suffix.lower())
        if reader is None:
            continue
        text = p.read_text(encoding="utf-8", errors="replace")
        for utt in reader(text):
            line = clean_utterance(utt)
            key = " ".join(w.lower() for w in WORD_RE.findall(line))
            if keep_line(line) and key not in seen:
                seen.add(key)
                out.append(line)
    return out


# --- mood bucketing -------------------------------------------------------------------------------
MOOD_PATTERNS: dict[str, tuple[str, ...]] = {
    "startled": (r"\bwhoa\b", r"\bwait\b.*\?", r"\bwhat the\b", r"\bjeez\b", r"\boh my god\b", r"^\W*hey\b.*!",
                 r"\bscared me\b", r"\bwhat was that\b", r"^\W*(oh|ah)!", r"—$"),
    "hurried": (r"\blate\b", r"\bgotta (go|run)\b", r"\bhurry\b", r"\bquick(ly)?\b", r"\brunning\b", r"\bno time\b",
                r"\bcan'?t stop\b", r"\bin a rush\b", r"\bgotta\b", r"\bright now\b"),
    "tired": (r"\btired\b", r"\bexhausted\b", r"\blong day\b", r"\bsleep\b", r"\bbeat\b", r"\bugh\b", r"\bmy (back|feet)\b",
              r"\bwhatever\b", r"\bso done\b", r"\bfumes\b"),
    "annoyed": (r"\bseriously\b", r"\bcome on\b", r"\bkidding\b", r"\bstop it\b", r"\bdon'?t start\b", r"\bagain\?",
                r"\bannoying\b", r"\bjust told you\b", r"\bgive me a (minute|break)\b", r"\bfor god'?s sake\b"),
    "suspicious": (r"\bwho told you\b", r"\bsure about\b", r"\bdon'?t buy\b", r"\bwhy (are|were|would|did) you\b",
                   r"\bwhere'?d you\b", r"\bsomething'?s (off|weird|wrong)\b", r"\breally\?", r"\bwhat'?s that\b",
                   r"\bhow do you know\b", r"\bdoesn'?t add up\b"),
    "deflecting": (r"\bno idea\b", r"\bdon'?t know\b", r"\bdunno\b", r"\bask (him|her|them|someone)\b",
                   r"\bbeats me\b", r"\bnot (my|sure)\b", r"\bcouldn'?t tell\b", r"\bwouldn'?t know\b",
                   r"\bi guess\b", r"\bmaybe\b"),
    "guarded": (r"\brather not\b", r"\bmy business\b", r"\bdepends\b", r"\bwe'?ll see\b", r"\bi'?m (good|fine)\b",
                r"\bnot really\b", r"\bleave it\b", r"\bhm+\b", r"\bwhy\?", r"\bprivate\b"),
    "warm_casual": (r"\byeah\b", r"\bhey\b", r"\bokay\b", r"\bcool\b", r"\bnice\b", r"\bawesome\b", r"\blove\b",
                    r"\bthanks?\b", r"\bha(ha)?\b", r"\bsure\b", r"\btotally\b", r"\bfunny\b"),
}
_COMPILED = {m: tuple(re.compile(p, re.I) for p in pats) for m, pats in MOOD_PATTERNS.items()}
#: Bucket priority: the first mood whose pattern matches wins.
MOOD_PRIORITY: tuple[str, ...] = ("startled", "hurried", "tired", "annoyed", "suspicious", "deflecting", "guarded",
                                  "warm_casual")


def mood_of(line: str) -> Optional[str]:
    for mood in MOOD_PRIORITY:
        if any(rx.search(line) for rx in _COMPILED[mood]):
            return mood
    return None


def bucket(lines: Sequence[str], per_mood: int = 200) -> dict[str, list[str]]:
    out: dict[str, list[str]] = {m: [] for m in MOODS}
    for line in lines:
        m = mood_of(line)
        if m is not None and len(out[m]) < per_mood:
            out[m].append(line)
    return out


def find_inputs(input_dir: Path) -> list[Path]:
    return sorted(p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in READERS)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Extract a mood-bucketed spoken-English cadence bank from local "
                                             ".trn / .cha / .txt transcripts (ephemeral generation hints only).")
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("data/cadence_bank.json"))
    ap.add_argument("--per-mood", type=int, default=200, help="cap on lines kept per mood")
    args = ap.parse_args(argv)
    if not args.input_dir.is_dir():
        ap.error(f"--input-dir {args.input_dir} is not a directory")
    files = find_inputs(args.input_dir)
    lines = extract_lines(files)
    bank = bucket(lines, args.per_mood)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"source": "local transcripts (ephemeral cadence hints only; never saved to training rows)",
               "files": len(files), "lines_kept": len(lines), "moods": bank}
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    counts = ", ".join(f"{m}={len(v)}" for m, v in bank.items())
    print(f"read {len(files)} files, kept {len(lines)} clean lines -> {args.out} ({counts})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

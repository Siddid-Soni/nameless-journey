#!/usr/bin/env python3
"""Phase 2/3: upgrade pipeline rows to Lean L0 v2 + ``role_boundary:`` + turn-numbered ``recent_dialogue:``.

    python scripts/format_s2_lean.py --train "data/s2_train_*.jsonl" "data/s2_open_player_*.jsonl" \\
        --holdout "data/s2_eval_holdout_*.jsonl"

Same loading / safety checks as ``scripts/format_s2_sft.py`` (malformed JSON and mode/say mismatches are
dropped) and the same hard guarantees (exit non-zero otherwise):

* **0** holdout-world rows in train and **0** worlds shared by train and holdout;
* **0** ``[EPHEMERAL_CADENCE_HINT]`` substrings anywhere (inputs and formatted outputs).

Every row (train and eval) is upgraded in place before SFT formatting:

1. the system message becomes :data:`npc_bench.s2_data_pipeline.LEAN_L0_V2`;
2. ``role_boundary_line(card)`` is inserted right after the ``name:`` line of the L3 ``[CHARACTER ...]`` block
   (looked up from ``world_id`` / ``card_id``; world-agnostic text derived from archetype + role title only);
3. multi-turn chains (same ``chain_id``, ordered by ``turn_index`` then file order) get a reconstructed
   turn-numbered ``recent_dialogue:`` block inserted strictly inside L3 right above the JSON state line, so
   L1 / L2 stay byte-identical.

Output rows are ``{"id", "messages", "prompt", "completion", "meta"}`` (``format_s2_sft`` layout).
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from format_s2_sft import LeakError, check_leakage, expand, format_row, format_stats, load_rows, mix_stats, write_jsonl  # noqa: E402

from npc_bench.cadence_bank import HINT_TAG  # noqa: E402
from npc_bench.canon_pack import approx_tokens, get_world, role_boundary_line  # noqa: E402
from npc_bench.open_play import MAX_RECENT_DIALOGUE, format_recent_dialogue  # noqa: E402
from npc_bench.s2_data_pipeline import LEAN_L0_V2  # noqa: E402
from npc_bench.s2_local_brain import STOP  # noqa: E402
from npc_bench.scheduler import KVPrefixFormatter  # noqa: E402

L3_TAG = "[L3_PRIVATE_TAIL]\n"


# --------------------------------------------------------------------------
# L3 surgery (L1 / L2 untouched)
# --------------------------------------------------------------------------
def split_user(content: str) -> tuple[str, str, str]:
    """``(L1+L2 prefix, L3 header, verbatim JSON state line)`` of a canon user message.

    Uses :meth:`KVPrefixFormatter.split_private_tail` to validate / parse the tail; the state line is kept
    byte-for-byte so only the header can change.
    """
    i = content.rfind(L3_TAG)
    if i < 0:
        raise ValueError("user message has no [L3_PRIVATE_TAIL] block")
    prefix, l3 = content[:i], content[i:]
    header, _state = KVPrefixFormatter.split_private_tail(l3)
    body = l3[len(L3_TAG):]
    state_line = body.rstrip("\n").split("\n")[-1]
    return prefix, header, state_line


def join_user(prefix: str, header: str, state_line: str) -> str:
    return prefix + L3_TAG + header + state_line + "\n"


def insert_role_boundary(header: str, line: str) -> tuple[str, bool]:
    """Insert ``line`` right after the ``name:`` line of the ``[CHARACTER ...]`` block (no-op if absent)."""
    if "role_boundary:" in header:
        return header, False
    lines = header.split("\n")
    in_card = False
    for j, ln in enumerate(lines):
        if ln.startswith("[CHARACTER "):
            in_card = True
            continue
        if in_card and ln.startswith("name: "):
            lines.insert(j + 1, line.rstrip("\n"))
            return "\n".join(lines), True
    return header, False


def l3_state(row: Mapping[str, Any]) -> dict[str, Any]:
    user = next((m["content"] for m in row["messages"] if m["role"] == "user"), "")
    try:
        return KVPrefixFormatter.parse_private_tail(user)
    except (ValueError, json.JSONDecodeError):
        return {}


def player_utterance(row: Mapping[str, Any]) -> str:
    """What the player said / did on ``row``'s turn (player_line > last heard to_me > (action) > "")."""
    line = str(row.get("player_line") or "").strip()
    if line:
        return line
    heard = l3_state(row).get("heard") or []
    for h in reversed(heard):
        if isinstance(h, Mapping) and h.get("to_me") is True and str(h.get("text") or "").strip():
            return str(h["text"]).strip()
    action = str(row.get("player_action") or "none")
    if action and action != "none":
        return f"({action})"
    return "(nearby / quiet)"


def npc_reply(row: Mapping[str, Any]) -> str:
    comp = row.get("completion") or {}
    say = comp.get("say") if comp.get("mode") == "speak" else None
    return str(say).strip() if say and str(say).strip() else "(silent)"


def chain_histories(rows: Sequence[Mapping[str, Any]]) -> dict[int, list[tuple[str, str]]]:
    """Row index -> prior ``(them, me)`` exchanges of its chain (empty for first turns / chainless rows)."""
    groups: dict[str, list[int]] = defaultdict(list)
    for i, r in enumerate(rows):
        if r.get("chain_id"):
            groups[str(r["chain_id"])].append(i)
    out: dict[int, list[tuple[str, str]]] = {}
    for idxs in groups.values():
        order = sorted(idxs, key=lambda i: (rows[i].get("turn_index") is None,
                                            rows[i].get("turn_index") if rows[i].get("turn_index") is not None else 0,
                                            i))
        hist: list[tuple[str, str]] = []
        for i in order:
            out[i] = list(hist)
            hist.append((player_utterance(rows[i]), npc_reply(rows[i])))
    return out


def upgrade_row(row: Mapping[str, Any], history: Sequence[tuple[str, str]], max_recent: int,
                counters: Counter) -> dict[str, Any]:
    """Return a copy of ``row`` with Lean L0 v2, ``role_boundary:`` and reconstructed ``recent_dialogue:``."""
    new = dict(row)
    msgs = [dict(m) for m in row["messages"]]
    for m in msgs:
        if m["role"] == "system":
            counters["l0_tokens_before"] += approx_tokens(m["content"])
            m["content"] = LEAN_L0_V2
            counters["l0_tokens_after"] += approx_tokens(LEAN_L0_V2)
    ui = next((j for j, m in enumerate(msgs) if m["role"] == "user"), None)
    if ui is not None and L3_TAG in msgs[ui]["content"]:
        prefix, header, state_line = split_user(msgs[ui]["content"])
        if "role_boundary:" not in header and row.get("world_id") and row.get("card_id"):
            try:
                card = get_world(str(row["world_id"])).card(str(row["card_id"]))
            except (KeyError, ValueError):
                card = None
                counters["card_lookup_failed"] += 1
            if card is not None:
                header, added = insert_role_boundary(header, role_boundary_line(card))
                counters["role_boundary_added"] += int(added)
        if "recent_dialogue:" not in header and history and max_recent > 0:
            window = list(history)[-max_recent:]
            start = len(history) - len(window) + 1
            header += format_recent_dialogue(window, start_turn=start)
            counters["recent_dialogue_reconstructed"] += 1
        new_user = join_user(prefix, header, state_line)
        assert new_user.startswith(prefix)            # L1 + L2 byte-identical
        assert KVPrefixFormatter.parse_private_tail(new_user) == KVPrefixFormatter.parse_private_tail(
            msgs[ui]["content"])
        msgs[ui]["content"] = new_user
    else:
        counters["no_l3_block"] += 1
    new["messages"] = msgs
    return new


def lean_rows(rows: Sequence[Mapping[str, Any]], max_recent: int) -> tuple[list[dict[str, Any]], Counter]:
    counters: Counter = Counter()
    hist = chain_histories(rows)
    out = [upgrade_row(r, hist.get(i, []), max_recent, counters) for i, r in enumerate(rows)]
    return out, counters


def format_lean(row: Mapping[str, Any]) -> dict[str, Any]:
    fr = format_row(row)
    user = next((m["content"] for m in fr["messages"] if m["role"] == "user"), "")
    fr["meta"].update(prompt_mode="lean", has_role_boundary="role_boundary:" in user,
                      has_recent_dialogue="recent_dialogue:" in user)
    return fr


def lean_stats(formatted: Sequence[Mapping[str, Any]], counters: Mapping[str, int]) -> dict[str, Any]:
    n = len(formatted)
    rb = sum(1 for r in formatted if r["meta"]["has_role_boundary"])
    rd = sum(1 for r in formatted if r["meta"]["has_recent_dialogue"])
    return {
        "rows": n,
        "role_boundary_rows": rb,
        "recent_dialogue_rows": rd,
        "role_boundary_added": int(counters.get("role_boundary_added", 0)),
        "recent_dialogue_reconstructed": int(counters.get("recent_dialogue_reconstructed", 0)),
        "card_lookup_failed": int(counters.get("card_lookup_failed", 0)),
        "no_l3_block": int(counters.get("no_l3_block", 0)),
        "l0_tokens_before_avg": round(counters.get("l0_tokens_before", 0) / n, 1) if n else 0.0,
        "l0_tokens_after_avg": round(counters.get("l0_tokens_after", 0) / n, 1) if n else 0.0,
        "prompt_tokens_avg": round(sum(approx_tokens(r["prompt"]) for r in formatted) / n, 1) if n else 0.0,
    }


def format_lean_stats(name: str, s: Mapping[str, Any]) -> str:
    return (f"[{name} lean] rows={s['rows']} role_boundary={s['role_boundary_rows']} "
            f"(+{s['role_boundary_added']} inserted) recent_dialogue={s['recent_dialogue_rows']} "
            f"(+{s['recent_dialogue_reconstructed']} reconstructed) card_lookup_failed={s['card_lookup_failed']} "
            f"no_l3={s['no_l3_block']} | L0 ~{s['l0_tokens_before_avg']} -> ~{s['l0_tokens_after_avg']} tok | "
            f"prompt ~{s['prompt_tokens_avg']} tok")


def run(train_paths: Sequence[Path], holdout_paths: Sequence[Path], out_train: Path, out_eval: Path,
        max_recent: int = MAX_RECENT_DIALOGUE) -> dict[str, Any]:
    if not train_paths:
        raise FileNotFoundError("no train files matched")
    train, train_dropped = load_rows(train_paths)
    holdout, holdout_dropped = load_rows(holdout_paths)
    worlds = check_leakage(train, holdout)
    lt, ct = lean_rows(train, max_recent)
    le, ce = lean_rows(holdout, max_recent)
    ft = [format_lean(r) for r in lt]
    fe = [format_lean(r) for r in le]
    for r in ft + fe:
        if HINT_TAG in json.dumps(r, ensure_ascii=False):
            raise LeakError(f"formatted row {r.get('id')}: contains {HINT_TAG}")
        assert r["completion"].endswith(STOP)
        assert r["messages"][0]["role"] == "system" and r["messages"][0]["content"] == LEAN_L0_V2
    write_jsonl(out_train, ft)
    write_jsonl(out_eval, fe)
    return {"train": mix_stats(train), "eval": mix_stats(holdout), "train_lean": lean_stats(ft, ct),
            "eval_lean": lean_stats(fe, ce), "train_dropped": train_dropped, "eval_dropped": holdout_dropped,
            **worlds, "out_train": str(out_train), "out_eval": str(out_eval)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", nargs="+", default=[str(ROOT / "data" / "s2_train_*.jsonl")])
    ap.add_argument("--holdout", nargs="+", default=[str(ROOT / "data" / "s2_eval_holdout_*.jsonl")])
    ap.add_argument("--out-train", type=Path, default=ROOT / "data" / "s2_lean_train.jsonl")
    ap.add_argument("--out-eval", type=Path, default=ROOT / "data" / "s2_lean_eval.jsonl")
    ap.add_argument("--max-recent-dialogue", type=int, default=MAX_RECENT_DIALOGUE)
    args = ap.parse_args(argv)
    try:
        rep = run(expand(args.train), expand(args.holdout), args.out_train, args.out_eval,
                  max(0, args.max_recent_dialogue))
    except (LeakError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(format_stats("train", rep["train"]))
    print(format_lean_stats("train", rep["train_lean"]))
    print(format_stats("eval", rep["eval"]))
    print(format_lean_stats("eval", rep["eval_lean"]))
    print(f"dropped: train {rep['train_dropped']} | eval {rep['eval_dropped']}")
    print(f"leakage: 0 holdout-world rows in train, 0 {HINT_TAG} substrings | train worlds {rep['train_worlds']} | "
          f"holdout worlds {rep['holdout_worlds']}")
    print(f"wrote {rep['out_train']} ({rep['train']['rows']} rows) and {rep['out_eval']} ({rep['eval']['rows']} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

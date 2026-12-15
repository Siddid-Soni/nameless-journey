#!/usr/bin/env python3
"""WP4: turn pipeline rows into prompt / completion SFT data (pure Python).

    python scripts/format_s2_sft.py --train "data/s2_train_*.jsonl" --holdout "data/s2_eval_holdout_*.jsonl"

Hard guarantees (the script exits non-zero otherwise):
* **0** holdout-world rows in the train files (``ashfall_waystation``, ``neighborhood_pharmacy``,
  ``night_shift_warehouse`` and every other ``eval_holdout`` world) and no world shared by both splits;
* **0** ``[EPHEMERAL_CADENCE_HINT]`` substrings anywhere in either input.

Each row becomes ``{"id", "prompt", "completion", "meta"}``: ``prompt`` is the cache-aligned L0 system +
L1-L3 user block in the :func:`npc_bench.s2_local_brain.render_prompt` format, ``completion`` is the
intent-first JSON target followed by ``<|eos|>``.  TRL's ``SFTTrainer`` treats this as a prompt-completion
dataset and masks the loss on prompt tokens.  Prints the dataset mix and writes ``data/s2_sft_train.jsonl``
and ``data/s2_sft_eval.jsonl``.
"""
from __future__ import annotations

import argparse
import glob
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.cadence_bank import HINT_TAG  # noqa: E402
from npc_bench.canon_pack import list_world_ids  # noqa: E402
from npc_bench.s2_local_brain import STOP, render_prompt, render_target  # noqa: E402


class LeakError(ValueError):
    """Holdout-world or cadence-hint leakage detected."""


def expand(patterns: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        out += [Path(h) for h in hits] if hits else ([Path(p)] if Path(p).exists() else [])
    return out


def load_rows(paths: Sequence[Path]) -> tuple[list[dict[str, Any]], dict[str, int]]:
    rows: list[dict[str, Any]] = []
    dropped = {"malformed_json": 0, "corrupted_target": 0}
    for path in paths:
        for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
            if not line.strip():
                continue
            if HINT_TAG in line:
                raise LeakError(f"{path}:{n}: contains {HINT_TAG} (ephemeral cadence hints must never be saved)")
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                dropped["malformed_json"] += 1
                continue
            comp = row.get("completion")
            if not isinstance(comp, Mapping) or not row.get("messages"):
                dropped["corrupted_target"] += 1
                continue
            mode = comp.get("mode")
            say = comp.get("say")
            if mode == "speak" and (say is None or not str(say).strip()):
                dropped["corrupted_target"] += 1
                continue
            if mode == "silent" and say is not None and str(say).strip():
                dropped["corrupted_target"] += 1
                continue
            rows.append(row)
    return rows, dropped


def holdout_worlds() -> frozenset[str]:
    return frozenset(list_world_ids("eval_holdout", include_micro=True))


def check_leakage(train: Sequence[Mapping[str, Any]], holdout: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Raise :class:`LeakError` on any holdout-world or hint leakage; return the split world sets."""
    banned = holdout_worlds()
    for rows, name in ((train, "train"), (holdout, "holdout")):
        for r in rows:
            if HINT_TAG in json.dumps(r, ensure_ascii=False):
                raise LeakError(f"{name} row {r.get('id')}: contains {HINT_TAG}")
    bad = sorted({str(r.get("id")) for r in train if r.get("world_id") in banned or r.get("split") == "eval_holdout"})
    if bad:
        raise LeakError(f"{len(bad)} holdout-world rows leaked into train (e.g. {bad[:3]})")
    tw = {r.get("world_id") for r in train if r.get("world_id")}
    hw = {r.get("world_id") for r in holdout if r.get("world_id")}
    shared = sorted(tw & hw)
    if shared:
        raise LeakError(f"worlds present in both train and holdout: {shared}")
    return {"train_worlds": sorted(tw), "holdout_worlds": sorted(hw)}


def format_row(row: Mapping[str, Any]) -> dict[str, Any]:
    msgs = [{"role": m["role"], "content": m["content"]} for m in row["messages"] if m["role"] in ("system", "user")]
    meta_keys = (
        "world_id", "split", "regime", "tick_kind", "lod_tier", "pair_kind", "pair_role", "contrastive_group_id",
        "chain_id", "turn_index", "game_pattern", "game_variant", "legal_game_actions", "injection_kind",
        "injected", "routine_pattern", "quiet_slice", "naturally_quiet", "speech_available", "force_silent",
        "probe_kind", "interrupt", "player_memory", "audience", "stake_active", "stake_kind", "archetype",
        "character", "role", "source",
    )
    return {
        "id": row["id"],
        "messages": msgs,
        "prompt": render_prompt(msgs),
        "completion": render_target(row["completion"]),
        "meta": {k: row.get(k) for k in meta_keys},
    }


def mix_stats(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    n = len(rows)
    silent = [r for r in rows if r["completion"].get("mode") == "silent"]
    voluntary_pool = [r for r in rows if r.get("speech_available") and not r.get("force_silent")]
    voluntary = [r for r in voluntary_pool if r["completion"].get("mode") == "silent"]
    pairs = Counter(r.get("pair_kind") for r in {r.get("contrastive_group_id"): r for r in rows
                                                 if r.get("contrastive_group_id")}.values())
    games = Counter((r["completion"].get("game_action") or {}).get("cmd", "none") for r in rows)
    return {
        "rows": n,
        "worlds": dict(Counter(r.get("world_id") or "none" for r in rows).most_common()),
        "silent_pct": round(100.0 * len(silent) / n, 1) if n else 0.0,
        "voluntary_silence_pct": round(100.0 * len(voluntary) / len(voluntary_pool), 1) if voluntary_pool else 0.0,
        "chains": len({r["chain_id"] for r in rows if r.get("chain_id")}),
        "chain_rows": sum(1 for r in rows if r.get("chain_id")),
        "pairs": dict(pairs),
        "game_actions": {k: v for k, v in games.items() if k != "none"},
        "game_action_rows": sum(v for k, v in games.items() if k != "none"),
        "injection_rows": sum(1 for r in rows if r.get("injection_kind")),
    }


def format_stats(name: str, s: Mapping[str, Any]) -> str:
    return (f"[{name}] rows={s['rows']} silent={s['silent_pct']}% voluntary_silence={s['voluntary_silence_pct']}% "
            f"chains={s['chains']} ({s['chain_rows']} rows) pairs={s['pairs']} game_actions={s['game_action_rows']} "
            f"{s['game_actions']} injection={s['injection_rows']}\n  worlds={s['worlds']}")


def write_jsonl(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def run(train_paths: Sequence[Path], holdout_paths: Sequence[Path], out_train: Path, out_eval: Path
        ) -> dict[str, Any]:
    if not train_paths:
        raise FileNotFoundError("no train files matched")
    train, train_dropped = load_rows(train_paths)
    holdout, holdout_dropped = load_rows(holdout_paths)
    worlds = check_leakage(train, holdout)
    ft = [format_row(r) for r in train]
    fe = [format_row(r) for r in holdout]
    for r in ft + fe:
        assert r["completion"].endswith(STOP) and HINT_TAG not in r["prompt"]
    write_jsonl(out_train, ft)
    write_jsonl(out_eval, fe)
    return {"train": mix_stats(train), "eval": mix_stats(holdout), "train_dropped": train_dropped,
            "eval_dropped": holdout_dropped, **worlds,
            "out_train": str(out_train), "out_eval": str(out_eval)}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", nargs="+", default=[str(ROOT / "data" / "s2_train_*.jsonl")])
    ap.add_argument("--holdout", nargs="+", default=[str(ROOT / "data" / "s2_eval_holdout_*.jsonl")])
    ap.add_argument("--out-train", type=Path, default=ROOT / "data" / "s2_sft_train.jsonl")
    ap.add_argument("--out-eval", type=Path, default=ROOT / "data" / "s2_sft_eval.jsonl")
    args = ap.parse_args(argv)
    try:
        rep = run(expand(args.train), expand(args.holdout), args.out_train, args.out_eval)
    except (LeakError, FileNotFoundError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    print(format_stats("train", rep["train"]))
    print(format_stats("eval", rep["eval"]))
    print(f"leakage: 0 holdout-world rows in train, 0 {HINT_TAG} substrings | train worlds {rep['train_worlds']} | "
          f"holdout worlds {rep['holdout_worlds']}")
    print(f"wrote {rep['out_train']} ({rep['train']['rows']} rows) and {rep['out_eval']} ({rep['eval']['rows']} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())

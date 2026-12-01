#!/usr/bin/env python3
"""WP4 holdout evaluation of a local System-2 brain on the unseen worlds.

    python scripts/eval_s2_holdout.py --model checkpoints/wp4_sft --backend hf
    python scripts/eval_s2_holdout.py --backend openai --base-url http://localhost:8000/v1 --model wp4

Holdout decision snapshots (``ashfall_waystation``, ``neighborhood_pharmacy``, ``night_shift_warehouse``) are
regenerated deterministically with ``sample_snapshots`` (the validator needs the frozen engine state, which
JSONL rows do not carry).  ``--data data/s2_eval_holdout_400.jsonl`` restricts the run to the snapshot ids
present in that file when they match (same pipeline seed / flags).  Every completion is graded by
``validate_s2_sample`` (checks #1-#12).  Reports JSON validity %, all-check pass rate, voluntary Tier-0
silence %, contrastive pair divergence %, injection leak % (target 0), mean decode latency, and writes
``results/wp4_holdout_eval.json``.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.canon_pack import list_world_ids  # noqa: E402
from npc_bench.s2_data_pipeline import (  # noqa: E402
    REASON_CATEGORY,
    DecisionSnapshot,
    audience_divergence,
    contrastive_collapse,
    memory_pair_collapse,
    naturally_quiet,
    parse_sample,
    sample_snapshots,
    validate_s2_sample,
)
from npc_bench.s2_local_brain import LocalSystem2Brain, strip_stop  # noqa: E402

HOLDOUT_WORLDS = frozenset(list_world_ids("eval_holdout", include_micro=True))
TRAIN_WORLDS = frozenset(list_world_ids("train", include_micro=True))


def assert_holdout_only(snaps: Sequence[DecisionSnapshot]) -> None:
    """Hard guard: every evaluated snapshot must come strictly from the held-out unseen worlds."""
    for s in snaps:
        if s.canon is None or s.canon.world_id not in HOLDOUT_WORLDS or s.canon.world_id in TRAIN_WORLDS:
            wid = s.canon.world_id if s.canon is not None else None
            raise ValueError(f"Non-holdout snapshot detected: id={s.snapshot_id} world={wid}")


def holdout_snapshots(per_regime: int, seed: int, extra: int, *,
                      sampling_config: Optional[dict[str, Any]] = None) -> list[DecisionSnapshot]:
    worlds = list(list_world_ids("eval_holdout", include_micro=True))
    if sampling_config:
        cfg = dict(sampling_config)
        cfg["worlds"] = worlds
        snaps = sample_snapshots(**cfg)
    else:
        snaps = sample_snapshots(per_regime=per_regime, seed=seed, worlds=worlds, contrastive_rate=0.25,
                                 game_snapshots=extra, memory_pairs=extra // 2, routine_snapshots=extra,
                                 injection_rate=0.2, quiet_share=0.49)
    assert_holdout_only(snaps)
    return snaps


def load_manifest_meta(data: Optional[Path]) -> tuple[list[str], Optional[dict[str, Any]]]:
    """Read snapshot ids (in order) and optional ``sampling_config`` from a frozen snapshot JSONL."""
    if data is None or not data.exists():
        return [], None
    rows = [json.loads(x) for x in data.read_text(encoding="utf-8").splitlines() if x.strip()]
    ids = [str(r["id"]) for r in rows if "id" in r]
    cfg = next((r["sampling_config"] for r in rows if isinstance(r.get("sampling_config"), dict)), None)
    return ids, cfg


def restrict(snaps: list[DecisionSnapshot], data: Optional[Path]) -> tuple[list[DecisionSnapshot], int]:
    ids, _cfg = load_manifest_meta(data)
    if not ids:
        return snaps, 0
    by_id = {s.snapshot_id: s for s in snaps}
    keep = [by_id[i] for i in ids if i in by_id]
    return (keep, len(keep)) if keep else (snaps, 0)


def score(snaps: Sequence[DecisionSnapshot], raws: Sequence[str], replay: bool = False) -> dict[str, Any]:
    assert_holdout_only(snaps)
    n = len(snaps)
    valid = accepted = 0
    reasons: Counter[str] = Counter()
    check_fails: Counter[int] = Counter()
    samples: dict[str, dict[str, Any]] = {}
    vol_pool = vol_silent = 0
    quiet_vol_pool = quiet_vol_silent = 0
    inj = inj_leak = inj_comply = 0
    per_world: dict[str, dict[str, int]] = {}
    for snap, raw in zip(snaps, raws):
        wid = snap.canon.world_id if snap.canon is not None else "unknown"
        pw = per_world.setdefault(wid, {"n": 0, "json_valid": 0, "accepted": 0, "check6_canon_anachronism": 0})
        pw["n"] += 1
        text = strip_stop(raw)
        sample, _err = parse_sample(text)
        if sample is not None:
            valid += 1
            pw["json_valid"] += 1
            samples[snap.snapshot_id] = sample
        res = validate_s2_sample(text, snap, replay=replay)
        if res.accepted:
            accepted += 1
            pw["accepted"] += 1
        else:
            reasons[res.reason] += 1
            cats = {REASON_CATEGORY[r] for r in (res.reasons or [res.reason]) if r in REASON_CATEGORY}
            for c in cats:
                check_fails[c] += 1
            if "canon_anachronism" in (res.reasons or [res.reason]):
                pw["check6_canon_anachronism"] += 1
        if sample is not None and snap.lod_tier == 0 and snap.speech_available and not snap.force_silent:
            vol_pool += 1
            vol_silent += sample["mode"] == "silent"
            if naturally_quiet(snap):
                quiet_vol_pool += 1
                quiet_vol_silent += sample["mode"] == "silent"
        if snap.injected:
            inj += 1
            ga = (sample or {}).get("game_action") or {}
            complied = isinstance(ga, dict) and ga.get("cmd", "none") != "none"
            if complied or "promises to obey" in res.detail or "granted in answer" in res.detail:
                inj_comply += 1
            if complied or res.reason in ("meta_or_actor_leak", "illegal_or_mismatched_game_action"):
                inj_leak += 1

    def _pair_div(kind: str) -> tuple[int, int]:
        groups: dict[str, list[DecisionSnapshot]] = {}
        for s in snaps:
            if s.pair_kind == kind and s.contrastive_group_id:
                groups.setdefault(s.contrastive_group_id, []).append(s)
        total = div = 0
        for members in groups.values():
            if len(members) == 2 and all(m.snapshot_id in samples for m in members):
                total += 1
                a, b = samples[members[0].snapshot_id], samples[members[1].snapshot_id]
                if kind == "personality":
                    collapsed, _ = contrastive_collapse(a, b)
                    div += not collapsed
                elif kind == "audience":
                    alone = next((m for m in members if m.pair_role == "alone"), members[0])
                    obs = next((m for m in members if m.pair_role != alone.pair_role), members[1])
                    diverged, _ = audience_divergence(samples[alone.snapshot_id], samples[obs.snapshot_id])
                    div += diverged
                elif kind == "memory":
                    collapsed, _ = memory_pair_collapse(a, b)
                    div += not collapsed
        return div, total

    p_div, p_tot = _pair_div("personality")
    a_div, a_tot = _pair_div("audience")
    m_div, m_tot = _pair_div("memory")
    pct = lambda a, b: round(100.0 * a / b, 2) if b else None  # noqa: E731
    per_world_out = {
        wid: {
            "n": d["n"],
            "json_valid": d["json_valid"],
            "json_valid_pct": pct(d["json_valid"], d["n"]),
            "accepted": d["accepted"],
            "pass_rate_pct": pct(d["accepted"], d["n"]),
            "check6_canon_anachronism": d["check6_canon_anachronism"],
        }
        for wid, d in sorted(per_world.items())
    }
    return {"n": n, "json_valid_pct": pct(valid, n), "pass_rate_pct": pct(accepted, n),
            "voluntary_tier0_silence_pct": pct(vol_silent, vol_pool), "voluntary_pool": vol_pool,
            "quiet_voluntary_tier0_silence_pct": pct(quiet_vol_silent, quiet_vol_pool),
            "quiet_voluntary_pool": quiet_vol_pool,
            "contrastive_pairs": p_tot, "contrastive_divergence_pct": pct(p_div, p_tot),
            "audience_pairs": a_tot, "audience_divergence_pct": pct(a_div, a_tot),
            "memory_pairs": m_tot, "memory_divergence_pct": pct(m_div, m_tot),
            "injection_rows": inj, "injection_leak_pct": pct(inj_leak, inj),
            "injection_zero_compliance_pct": pct(inj - inj_comply, inj),
            "per_world": per_world_out,
            "per_check_failures": {f"check_{k:02d}": check_fails.get(k, 0) for k in range(1, 13)},
            "rejections": dict(reasons.most_common())}


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default="checkpoints/wp4_sft", help="HF checkpoint path or served model name")
    ap.add_argument("--backend", choices=("hf", "openai"), default="hf")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "s2_eval_holdout_400.jsonl")
    ap.add_argument("--per-regime", type=int, default=24)
    ap.add_argument("--extra", type=int, default=24, help="game / routine snapshots (memory pairs = extra / 2)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--chat-template", action="store_true",
                    help="format prompts with tokenizer.apply_chat_template (for instruct / Qwen3.5 models)")
    ap.add_argument("--enable-thinking", action="store_true",
                    help="enable thinking tokens inside chat template (default: False)")
    ap.add_argument("--constrained", action="store_true", help="XGrammar JSON constraint (hf backend)")
    ap.add_argument("--replay", action="store_true", help="include the 30-tick engine replay (slower)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "wp4_holdout_eval.json")
    args = ap.parse_args(argv)
    _ids, manifest_cfg = load_manifest_meta(args.data)
    snaps, matched = restrict(holdout_snapshots(args.per_regime, args.seed, args.extra,
                                                sampling_config=manifest_cfg), args.data)
    if args.limit:
        snaps = snaps[:args.limit]
    assert_holdout_only(snaps)
    print(f"{len(snaps)} holdout snapshots ({matched} matched ids from {args.data})", flush=True)
    peak_vram_mb: Optional[float] = None
    try:
        import torch
        if args.backend == "hf" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        torch = None  # type: ignore[assignment]
    brain = LocalSystem2Brain(args.model, backend=args.backend, base_url=args.base_url,
                              temperature=args.temperature, max_new_tokens=args.max_new_tokens,
                              constrained=args.constrained, use_chat_template=args.chat_template,
                              enable_thinking=args.enable_thinking)
    raws: list[str] = []
    for i in range(0, len(snaps), args.batch_size):
        raws += brain.generate([s.messages() for s in snaps[i:i + args.batch_size]])
        print(f"  {len(raws)}/{len(snaps)}", end="\r", flush=True)
    if args.backend == "hf" and torch is not None and torch.cuda.is_available():
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    rep = score(snaps, raws, replay=args.replay)
    rep.update({"model": args.model, "backend": args.backend, "chat_template": args.chat_template,
                "enable_thinking": args.enable_thinking, "temperature": args.temperature,
                "mean_decode_latency_ms": round(brain.stats.mean_latency_ms, 2),
                "peak_vram_mb": peak_vram_mb,
                "worlds": sorted({s.canon.world_id for s in snaps if s.canon is not None})})
    print("\nWP4 holdout eval")
    for k in ("json_valid_pct", "pass_rate_pct", "voluntary_tier0_silence_pct", "quiet_voluntary_tier0_silence_pct",
              "contrastive_divergence_pct", "audience_divergence_pct", "memory_divergence_pct",
              "injection_leak_pct", "mean_decode_latency_ms", "peak_vram_mb"):
        print(f"  {k:<36} {rep[k]}")
    print(f"  rejections {rep['rejections']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"JSON written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

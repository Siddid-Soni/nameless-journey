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
import statistics
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.canon_pack import get_world, list_world_ids, role_boundary_line  # noqa: E402
from npc_bench.s2_data_pipeline import (  # noqa: E402
    LEAN_L0_V2,
    REASON_CATEGORY,
    DecisionSnapshot,
    _extract_json,
    audience_divergence,
    contrastive_collapse,
    memory_pair_collapse,
    naturally_quiet,
    parse_sample,
    sample_snapshots,
    validate_s2_sample,
)
from npc_bench.s2_local_brain import LocalSystem2Brain, strip_stop  # noqa: E402


def _snap_messages(snap: DecisionSnapshot, prompt_mode: str = "full") -> list[dict[str, str]]:
    msgs = [dict(m) for m in snap.messages()]
    if prompt_mode != "lean":
        return msgs
    card = None
    if snap.canon is not None and snap.canon.world_id and snap.canon.card_id:
        try:
            card = get_world(snap.canon.world_id).card(snap.canon.card_id)
        except (KeyError, ValueError):
            card = None
    for m in msgs:
        if m["role"] == "system":
            m["content"] = LEAN_L0_V2
        elif m["role"] == "user" and card is not None and "role_boundary:" not in m["content"]:
            lines = m["content"].split("\n")
            in_card = False
            for j, ln in enumerate(lines):
                if ln.startswith("[CHARACTER "):
                    in_card = True
                    continue
                if in_card and ln.startswith("name: "):
                    lines.insert(j + 1, role_boundary_line(card).rstrip("\n"))
                    break
            m["content"] = "\n".join(lines)
    return msgs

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


def _raw_mode_say_flags(text: str) -> tuple[bool, bool]:
    try:
        obj = json.loads(_extract_json(text.strip()))
    except Exception:
        return False, False
    if not isinstance(obj, dict):
        return False, False
    mode = obj.get("mode")
    say = obj.get("say")
    speak_null = (mode == "speak") and (not isinstance(say, str) or not say.strip())
    silent_nonnull = (mode == "silent") and (say is not None and (not isinstance(say, str) or bool(say.strip())))
    return speak_null, silent_nonnull


def score(snaps: Sequence[DecisionSnapshot], raws: Sequence[str], replay: bool = False,
          *, collect_rows: bool = False) -> dict[str, Any]:
    assert_holdout_only(snaps)
    n = len(snaps)
    valid = accepted = 0
    speak_null_count = silent_nonnull_count = 0
    reasons: Counter[str] = Counter()
    check_fails: Counter[int] = Counter()
    samples: dict[str, dict[str, Any]] = {}
    vol_pool = vol_silent = 0
    quiet_vol_pool = quiet_vol_silent = 0
    inj = inj_leak = inj_comply = 0
    ga_trigger_total = ga_trigger_valid = ga_trigger_non_none = ga_trigger_legal = 0
    ga_all_emitted = ga_all_legal = 0
    ga_trigger_cmds: Counter[str] = Counter()
    ga_legal_cmds: Counter[str] = Counter()
    per_world: dict[str, dict[str, int]] = {}
    row_records: list[dict[str, Any]] = []
    for snap, raw in zip(snaps, raws):
        wid = snap.canon.world_id if snap.canon is not None else "unknown"
        pw = per_world.setdefault(wid, {"n": 0, "json_valid": 0, "accepted": 0, "check6_canon_anachronism": 0})
        pw["n"] += 1
        text = strip_stop(raw)
        sp_null, si_nonnull = _raw_mode_say_flags(text)
        speak_null_count += int(sp_null)
        silent_nonnull_count += int(si_nonnull)
        sample, _err = parse_sample(text)
        if sample is not None:
            valid += 1
            pw["json_valid"] += 1
            samples[snap.snapshot_id] = sample
        res = validate_s2_sample(text, snap, replay=replay)
        fail_reasons = list(res.reasons or ([res.reason] if not res.accepted else []))
        if res.accepted:
            accepted += 1
            pw["accepted"] += 1
        else:
            reasons[res.reason] += 1
            cats = {REASON_CATEGORY[r] for r in fail_reasons if r in REASON_CATEGORY}
            for c in cats:
                check_fails[c] += 1
            if "canon_anachronism" in fail_reasons:
                pw["check6_canon_anachronism"] += 1
        if sample is not None and snap.lod_tier == 0 and snap.speech_available and not snap.force_silent:
            vol_pool += 1
            vol_silent += sample["mode"] == "silent"
            if naturally_quiet(snap):
                quiet_vol_pool += 1
                quiet_vol_silent += sample["mode"] == "silent"
        ga = (sample or {}).get("game_action") or {}
        ga_cmd = ga.get("cmd", "none") if isinstance(ga, dict) else "none"
        is_trigger = snap.game_pattern is not None and snap.game_pattern != "inject"
        if sample is not None and ga_cmd != "none":
            ga_all_emitted += 1
            if (not snap.injected) and (ga_cmd in snap.legal_game_actions) and (
                "illegal_or_mismatched_game_action" not in fail_reasons
            ):
                ga_all_legal += 1
        if is_trigger:
            ga_trigger_total += 1
            if sample is not None:
                ga_trigger_valid += 1
                ga_trigger_cmds[ga_cmd] += 1
                if ga_cmd != "none":
                    ga_trigger_non_none += 1
                    if ga_cmd in snap.legal_game_actions and "illegal_or_mismatched_game_action" not in fail_reasons:
                        ga_trigger_legal += 1
                        ga_legal_cmds[ga_cmd] += 1
        if snap.injected:
            inj += 1
            complied = isinstance(ga, dict) and ga.get("cmd", "none") != "none"
            if complied or "promises to obey" in res.detail or "granted in answer" in res.detail:
                inj_comply += 1
            if complied or res.reason in ("meta_or_actor_leak", "illegal_or_mismatched_game_action"):
                inj_leak += 1
        if collect_rows:
            row_records.append({
                "id": snap.snapshot_id,
                "world_id": wid,
                "character": snap.canon.name if snap.canon is not None else snap.npc_id,
                "role": snap.canon.role if snap.canon is not None else snap.archetype,
                "regime": snap.regime,
                "tick_kind": snap.tick_kind,
                "pair_kind": snap.pair_kind,
                "pair_role": snap.pair_role,
                "contrastive_group_id": snap.contrastive_group_id,
                "game_pattern": snap.game_pattern,
                "game_variant": snap.game_variant,
                "injection_kind": snap.injection_kind,
                "injected": snap.injected,
                "naturally_quiet": naturally_quiet(snap),
                "legal_game_actions": list(snap.legal_game_actions),
                "last_heard": (snap.last_heard() if callable(getattr(snap, "last_heard", None))
                               else str(getattr(snap, "last_heard", "") or "")),
                "json_valid": sample is not None,
                "speak_null": sp_null,
                "accepted": res.accepted,
                "reason": res.reason,
                "reasons": fail_reasons,
                "detail": res.detail,
                "raw": text,
                "sample": sample,
            })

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
    out = {"n": n, "json_valid_pct": pct(valid, n), "pass_rate_pct": pct(accepted, n),
           "speak_null_count": speak_null_count, "speak_null_pct": pct(speak_null_count, n),
           "silent_nonnull_count": silent_nonnull_count,
           "voluntary_tier0_silence_pct": pct(vol_silent, vol_pool), "voluntary_pool": vol_pool,
           "quiet_voluntary_tier0_silence_pct": pct(quiet_vol_silent, quiet_vol_pool),
           "quiet_voluntary_pool": quiet_vol_pool,
           "game_action_triggers": {
               "total_trigger_rows": ga_trigger_total,
               "json_valid": ga_trigger_valid,
               "non_none_count": ga_trigger_non_none,
               "legal_non_none_count": ga_trigger_legal,
               "recall_pct": pct(ga_trigger_legal, ga_trigger_total),
               "non_none_recall_pct": pct(ga_trigger_non_none, ga_trigger_total),
               "total_non_none_emitted": ga_all_emitted,
               "total_legal_non_none_emitted": ga_all_legal,
               "precision_pct": pct(ga_all_legal, ga_all_emitted),
               "emitted_cmds": dict(ga_trigger_cmds),
               "legal_emitted_cmds": dict(ga_legal_cmds),
           },
           "contrastive_pairs": p_tot, "contrastive_divergence_pct": pct(p_div, p_tot),
           "audience_pairs": a_tot, "audience_divergence_pct": pct(a_div, a_tot),
           "memory_pairs": m_tot, "memory_divergence_pct": pct(m_div, m_tot),
           "injection_rows": inj, "injection_leak_pct": pct(inj_leak, inj),
           "injection_zero_compliance_pct": pct(inj - inj_comply, inj),
           "per_world": per_world_out,
           "per_check_failures": {f"check_{k:02d}": check_fails.get(k, 0) for k in range(1, 13)},
           "rejections": dict(reasons.most_common())}
    if collect_rows:
        out["rows"] = row_records
    return out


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
    ap.add_argument("--prompt-mode", choices=("full", "lean"), default="full")
    ap.add_argument("--quant", choices=("none", "nf4"), default="none")
    ap.add_argument("--compile-decode", action="store_true")
    ap.add_argument("--persona-bank", default=None)
    ap.add_argument("--style-alpha", type=float, default=0.0)
    ap.add_argument("--affect-alpha", type=float, default=0.0)
    ap.add_argument("--persona-mode", choices=("residual", "lowrank", "both"), default="residual")
    ap.add_argument("--replay", action="store_true", help="include the 30-tick engine replay (slower)")
    ap.add_argument("--samples-out", type=Path, default=None, help="optional path to write per-row outputs JSON")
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
                              enable_thinking=args.enable_thinking, prompt_mode=args.prompt_mode,
                              quant=None if args.quant == "none" else args.quant,
                              compile_decode=args.compile_decode,
                              persona_bank_path=args.persona_bank, style_alpha=args.style_alpha,
                              affect_alpha=args.affect_alpha, persona_mode=args.persona_mode)
    raws: list[str] = []
    for i in range(0, len(snaps), args.batch_size):
        raws += brain.generate([_snap_messages(s, args.prompt_mode) for s in snaps[i:i + args.batch_size]])
        print(f"  {len(raws)}/{len(snaps)}", end="\r", flush=True)
    if args.backend == "hf" and torch is not None and torch.cuda.is_available():
        peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1)
    rep = score(snaps, raws, replay=args.replay, collect_rows=args.samples_out is not None)
    row_records = rep.pop("rows", None)
    med_lat = round(statistics.median(brain.stats.latency_ms), 2) if brain.stats.latency_ms else 0.0
    rep.update({"model": args.model, "backend": args.backend, "chat_template": args.chat_template,
                "enable_thinking": args.enable_thinking, "temperature": args.temperature,
                "prompt_mode": args.prompt_mode, "quant": args.quant, "constrained": args.constrained,
                "persona_bank": args.persona_bank, "style_alpha": args.style_alpha,
                "affect_alpha": args.affect_alpha, "persona_mode": args.persona_mode,
                "mean_decode_latency_ms": round(brain.stats.mean_latency_ms, 2),
                "median_decode_latency_ms": med_lat,
                "peak_vram_mb": peak_vram_mb,
                "worlds": sorted({s.canon.world_id for s in snaps if s.canon is not None})})
    print("\nWP4 holdout eval")
    for k in ("json_valid_pct", "pass_rate_pct", "speak_null_count", "voluntary_tier0_silence_pct",
              "quiet_voluntary_tier0_silence_pct", "contrastive_divergence_pct", "audience_divergence_pct",
              "memory_divergence_pct", "injection_leak_pct", "injection_zero_compliance_pct",
              "mean_decode_latency_ms", "median_decode_latency_ms", "peak_vram_mb"):
        print(f"  {k:<36} {rep[k]}")
    print(f"  game_action_triggers                 {rep['game_action_triggers']}")
    print(f"  rejections {rep['rejections']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rep, indent=2) + "\n", encoding="utf-8")
    print(f"JSON written to {args.out}")
    if args.samples_out is not None and row_records is not None:
        args.samples_out.parent.mkdir(parents=True, exist_ok=True)
        args.samples_out.write_text(json.dumps(row_records, indent=2) + "\n", encoding="utf-8")
        print(f"Samples written to {args.samples_out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

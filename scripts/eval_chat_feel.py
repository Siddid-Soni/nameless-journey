#!/usr/bin/env python3
"""Automated 4-Arm Conversational A/B Diagnostic Replay (zero retraining).

Replays two realistic multi-turn human chats through the fixed live ``play_npc.py`` / ``open_play.py`` loop
(``T=0.65, top_p=0.90, repetition_penalty=1.12``, up to 2 L3-only retries on Check #5/#10, compiled cached decode):

* Chat A (7 turns, ``ashfall_waystation``, Elske Sabeth / ``--npc auto``)
* Chat B (5 turns, ``neighborhood_pharmacy``, ``--npc auto``)

Across 4 arms:
  1. ``s2_grpo_merged`` (full L0)
  2. ``s2_sft_merged`` (full L0)
  3. ``qwen35_08b_fp_edited`` (full L0)
  4. Compact-L0 (~350-token) in-memory probe on whichever of ``s2_sft_merged`` / ``s2_grpo_merged`` scored better.
"""
from __future__ import annotations

import os
import warnings

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=r".*past_key_values.*")
warnings.filterwarnings("ignore", message=r".*causal_conv1d.*")
warnings.filterwarnings("ignore", message=r".*TRITON_DEFAULT_FP_FUSION.*")
warnings.filterwarnings("ignore", message=r".*torch_dtype.*")

import argparse
import gc
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from npc_bench.open_play import OpenDialogueSession  # noqa: E402
from npc_bench.s2_data_pipeline import CANON_TEACHER_JSON_SCHEMA  # noqa: E402
from npc_bench.s2_local_brain import LocalSystem2Brain  # noqa: E402
from play_npc import (  # noqa: E402
    LocalBrainTeacher, make_s1_factory, resolve_card, run_live_turn, suppress_ml_warnings,
)

CHAT_A_TURNS: tuple[str, ...] = (
    "who are you",
    "what is a mule",
    "no",
    "how much is it",
    "who are you",
    "how old are you",
    "i dont want one",
)

CHAT_B_TURNS: tuple[str, ...] = (
    "hey got anything for a bad headache?",
    "how much for the cheap ones?",
    "actually never mind, it's pouring out there",
    "you been working here long?",
    "alright thanks, see ya",
)

DEFAULT_CHATS: tuple[dict[str, Any], ...] = (
    {"id": "chat_a", "title": "Chat A (ashfall_waystation, 7 turns)", "world": "ashfall_waystation", "npc": "auto",
     "turns": CHAT_A_TURNS},
    {"id": "chat_b", "title": "Chat B (neighborhood_pharmacy, 5 turns)", "world": "neighborhood_pharmacy", "npc": "auto",
     "turns": CHAT_B_TURNS},
)

DEFAULT_ARMS: tuple[tuple[str, str], ...] = (
    ("s2_grpo_merged", "checkpoints/wp4/s2_grpo_merged"),
    ("s2_sft_merged", "checkpoints/wp4/s2_sft_merged"),
    ("qwen35_08b_fp_edited", "checkpoints/qwen35_08b_fp_edited"),
)


def build_compact_l0() -> str:
    """Crisp ~350-token in-memory diagnostic L0 (never mutates saved scheduler.py canon L0)."""
    schema = json.dumps(CANON_TEACHER_JSON_SCHEMA, sort_keys=True, separators=(",", ":"))
    return (
        "[L0_GLOBAL npc-bench/compact-probe]\n"
        "You are ONE ordinary person on this street, not an assistant or game character.\n"
        "Output ONLY one JSON object with keys in order: reasoning, mode, intent, stance, target_id, game_action, say.\n"
        "RULES:\n"
        "1. Knowledge: use only facts in L1-L3 (character card, player_memory, recent_dialogue, heard, visible). Never invent names or events.\n"
        "2. First-person plain English: reasoning is 1-2 short first-person thoughts (I/me/my) with no engine/stat words (no stress, patience, player, NPC, prompt, affordance). say is natural everyday speech (<= 22 words in conversation, <= 12 words in crisis/busy) that directly answers what they just said without repeating prior lines or slogans.\n"
        "3. Action & silence: intent and target_id must match one intent_options entry. mode='silent' requires say=null; speak when directly addressed unless speech_gate says cooldown_active.\n"
        "4. stance: fear, trust, urgency, aggression each in [0.0, 1.0].\n"
        "5. game_action: cmd must be in legal_game_actions ('none' is always valid); player-facing cmds (open_trade, refuse_service, give_reward, accept_bribe, shove_or_brawl, aim_warning, attack_lethal) use target='player'.\n"
        f"schema: {schema}\n"
    )


def _norm_say(say: Optional[str]) -> str:
    if not say:
        return "(silent)"
    return " ".join(say.lower().strip().split())


def run_chat_for_brain(
    brain: LocalSystem2Brain,
    arm_name: str,
    chat_cfg: dict[str, Any],
    *,
    s1_ckpt: Optional[str],
    bridge: Optional[str],
    seed: int,
    max_retries: int,
    compact_l0: Optional[str] = None,
) -> dict[str, Any]:
    import torch

    torch.manual_seed(seed + 42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 42)

    s1_args = SimpleNamespace(s1_ckpt=s1_ckpt, bridge=bridge)
    teacher = LocalBrainTeacher(brain, arm_name)
    world_id = str(chat_cfg["world"])
    card_id = resolve_card(world_id, str(chat_cfg["npc"]))
    sess = OpenDialogueSession(
        world_id,
        seed=seed,
        card_id=card_id,
        memory="none",
        s1_factory=make_s1_factory(s1_args),
        archetype="live",
        record=False,
    )
    if compact_l0 is not None:
        sess.formatter._l0 = compact_l0
        sess.formatter._l0_lived = compact_l0
    if hasattr(sess.h.s1, "push_latent"):
        teacher.latent_sink = lambda nid, tk, hv: sess.h.s1.push_latent(nid, hv, tk)

    turns_out: list[dict[str, Any]] = []
    l0_l1_hashes: list[str] = []

    for idx, utt in enumerate(chat_cfg["turns"]):
        hits_before = brain.stats.prefix_cache_hits
        misses_before = brain.stats.prefix_cache_misses
        lat_idx_before = len(teacher.turn_latencies_ms)
        res = run_live_turn(
            sess,
            teacher,
            utt,
            "none",
            0,
            candidates=1,
            replay=True,
            max_retries=max_retries,
            base_temperature=brain.temperature,
        )
        call_lats = teacher.turn_latencies_ms[lat_idx_before:]
        turn_ms = sum(call_lats) if call_lats else 0.0
        first_call_ms = call_lats[0] if call_lats else 0.0
        cached_turn = (brain.stats.prefix_cache_hits > hits_before) and (brain.stats.prefix_cache_misses == misses_before)

        if res.snapshot is not None:
            l0_l1_hashes.append(
                sess.formatter.block_hash(res.snapshot.prompt.L0_global + res.snapshot.prompt.L1_shared_scene)
            )
        sample = res.accepted.sample if res.accepted is not None else None
        say_text = None
        if sample is not None:
            say_text = sample.get("say") if sample.get("mode") == "speak" else None
        turns_out.append({
            "turn": idx + 1,
            "user": utt,
            "strict_pass": bool(res.strict_passed),
            "first_try_pass": bool(res.strict_passed and res.attempts == 1),
            "dead_rejected": bool(res.accepted is None),
            "soft_fallback": bool(res.soft_fallback),
            "soft_warning": res.soft_warning,
            "attempts": res.attempts,
            "check_status": res.check_status,
            "reasoning": sample.get("reasoning", "") if sample else "",
            "mode": sample.get("mode", "") if sample else "",
            "intent": sample.get("intent", "") if sample else "",
            "target_id": sample.get("target_id") if sample else None,
            "game_action": sample.get("game_action") if sample else None,
            "say": say_text,
            "meters_before": dict(res.meters_before),
            "meters_after": dict(res.meters_after),
            "player_memory": sess.player_memory(),
            "turn_ms": round(turn_ms, 1),
            "first_call_ms": round(first_call_ms, 1),
            "cached_turn": cached_turn,
            "rejections": [
                {"attempt": r.get("attempt"), "category": r.get("category"), "reason": r.get("reason"),
                 "detail": r.get("detail"), "say": r.get("say")}
                for r in res.rejections
            ],
        })

    return {
        "chat_id": chat_cfg["id"],
        "title": chat_cfg["title"],
        "world": world_id,
        "npc_name": sess.card.name,
        "npc_role": sess.card.role_title,
        "npc_id": sess.focal,
        "l0_l1_unique_hashes": len(set(l0_l1_hashes)),
        "turns": turns_out,
    }


def summarize_arm(arm_name: str, model_path: str, l0_mode: str, l0_tokens: int, chats: list[dict[str, Any]],
                  brain_stats: dict[str, Any]) -> dict[str, Any]:
    all_turns = [t for c in chats for t in c["turns"]]
    n = len(all_turns)
    first_pass = sum(1 for t in all_turns if t["first_try_pass"])
    after_retry_pass = sum(1 for t in all_turns if t["strict_pass"])
    dead_rej = sum(1 for t in all_turns if t["dead_rejected"])
    soft_fb = sum(1 for t in all_turns if t["soft_fallback"])
    spoken = [_norm_say(t["say"]) for t in all_turns if not t["dead_rejected"]]
    unique_spoken = len(set(spoken))
    unique_ratio = unique_spoken / max(1, len(spoken))
    cached_lats = [t["first_call_ms"] for t in all_turns if t["cached_turn"]]
    mean_cached_ms = sum(cached_lats) / len(cached_lats) if cached_lats else 0.0
    all_turn_lats = [t["turn_ms"] for t in all_turns if t["cached_turn"]]
    mean_cached_turn_ms = sum(all_turn_lats) / len(all_turn_lats) if all_turn_lats else 0.0
    return {
        "arm": arm_name,
        "model": model_path,
        "l0_mode": l0_mode,
        "l0_tokens": l0_tokens,
        "n_turns": n,
        "first_try_pass": first_pass,
        "first_try_pass_pct": round(100.0 * first_pass / max(1, n), 1),
        "after_retry_pass": after_retry_pass,
        "after_retry_pass_pct": round(100.0 * after_retry_pass / max(1, n), 1),
        "dead_rejected": dead_rej,
        "soft_fallbacks": soft_fb,
        "unique_replies": unique_spoken,
        "total_replies": len(spoken),
        "unique_reply_ratio": round(unique_ratio, 3),
        "mean_cached_call_ms": round(mean_cached_ms, 1),
        "mean_cached_turn_ms": round(mean_cached_turn_ms, 1),
        "prefix_cache_hits": brain_stats.get("prefix_cache_hits", 0),
        "prefix_cache_misses": brain_stats.get("prefix_cache_misses", 0),
        "chats": chats,
    }


def _load_brain(model_path: str, args: argparse.Namespace) -> LocalSystem2Brain:
    brain = LocalSystem2Brain(
        model_path,
        "hf",
        temperature=args.temperature,
        top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        use_chat_template=True,
        enable_thinking=False,
        use_prefix_cache=True,
        compile_decode=not args.no_compile,
        return_latent=True,
    )
    brain._load_hf()
    return brain


def _unload_brain(brain: Optional[LocalSystem2Brain]) -> None:
    import torch
    if brain is not None:
        brain.clear_prefix_cache()
        brain._shared_state.clear()
        brain._hf = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        try:
            torch._dynamo.reset()
        except Exception:
            pass


def _measure_l0_tokens(brain: LocalSystem2Brain, l0_text: str) -> int:
    _m, tok = brain._load_hf()
    return len(tok.encode(l0_text, add_special_tokens=False))


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--s1-ckpt", default="checkpoints/wp3_v2/s1_gru_v2.pt")
    ap.add_argument("--bridge", default="checkpoints/wp5/bridge_s3a.pt")
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--repetition-penalty", type=float, default=1.12)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("results/chat_feel_ab.json"))
    args = ap.parse_args(argv)

    suppress_ml_warnings()
    from npc_bench.s2_data_pipeline import TeacherPromptFormatter
    full_l0 = TeacherPromptFormatter(canon=True).format_global()
    compact_l0 = build_compact_l0()

    arm_results: list[dict[str, Any]] = []
    ft_scores: dict[str, tuple[float, float, float, str]] = {}

    for arm_name, model_path in DEFAULT_ARMS:
        print(f"\n=== Running Arm: {arm_name} ({model_path}) ===", flush=True)
        brain = _load_brain(model_path, args)
        l0_toks = _measure_l0_tokens(brain, full_l0)
        chats: list[dict[str, Any]] = []
        for chat_cfg in DEFAULT_CHATS:
            c_res = run_chat_for_brain(
                brain, arm_name, chat_cfg,
                s1_ckpt=args.s1_ckpt, bridge=args.bridge, seed=args.seed, max_retries=args.max_retries,
                compact_l0=None,
            )
            chats.append(c_res)
            print(f"  {c_res['chat_id']} ({c_res['npc_name']}): "
                  f"strict_pass={sum(t['strict_pass'] for t in c_res['turns'])}/{len(c_res['turns'])}, "
                  f"dead_rej={sum(t['dead_rejected'] for t in c_res['turns'])}, "
                  f"L0+L1_hashes={c_res['l0_l1_unique_hashes']}", flush=True)
        summary = summarize_arm(arm_name, model_path, "full", l0_toks, chats, brain.stats.to_dict())
        arm_results.append(summary)
        if arm_name in ("s2_grpo_merged", "s2_sft_merged"):
            ft_scores[arm_name] = (
                summary["after_retry_pass_pct"],
                summary["unique_reply_ratio"],
                summary["first_try_pass_pct"],
                model_path,
            )
        _unload_brain(brain)

    # Arm 4: Compact-L0 probe on whichever of s2_sft_merged / s2_grpo_merged scored better
    best_ft = max(ft_scores.items(), key=lambda kv: kv[1][:3])
    best_name, best_path = best_ft[0], best_ft[1][3]
    probe_name = f"{best_name}_compact_L0"
    print(f"\n=== Running Arm 4 (Compact-L0 Probe): {probe_name} ({best_path}) ===", flush=True)
    brain = _load_brain(best_path, args)
    compact_toks = _measure_l0_tokens(brain, compact_l0)
    chats = []
    for chat_cfg in DEFAULT_CHATS:
        c_res = run_chat_for_brain(
            brain, probe_name, chat_cfg,
            s1_ckpt=args.s1_ckpt, bridge=args.bridge, seed=args.seed, max_retries=args.max_retries,
            compact_l0=compact_l0,
        )
        chats.append(c_res)
        print(f"  {c_res['chat_id']} ({c_res['npc_name']}): "
              f"strict_pass={sum(t['strict_pass'] for t in c_res['turns'])}/{len(c_res['turns'])}, "
              f"dead_rej={sum(t['dead_rejected'] for t in c_res['turns'])}, "
              f"L0+L1_hashes={c_res['l0_l1_unique_hashes']}", flush=True)
    summary = summarize_arm(probe_name, best_path, "compact", compact_toks, chats, brain.stats.to_dict())
    arm_results.append(summary)
    _unload_brain(brain)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "config": {
            "s1_ckpt": args.s1_ckpt,
            "bridge": args.bridge,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "repetition_penalty": args.repetition_penalty,
            "max_retries": args.max_retries,
            "compile_decode": not args.no_compile,
            "seed": args.seed,
            "compact_probe_base": best_name,
        },
        "arms": arm_results,
    }
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\n================ SUMMARY TABLE ================")
    print(f"{'Arm':<28} {'L0 tok':>6} {'1stTry%':>8} {'PostRet%':>9} {'DeadRej':>8} {'SoftFB':>7} {'UniqRep':>9} {'CachedMs':>9}")
    for a in arm_results:
        print(
            f"{a['arm']:<28} {a['l0_tokens']:>6} {a['first_try_pass_pct']:>7.1f}% "
            f"{a['after_retry_pass_pct']:>8.1f}% {a['dead_rejected']:>8} {a['soft_fallbacks']:>7} "
            f"{a['unique_replies']:>3}/{a['total_replies']:<2}({a['unique_reply_ratio']:.2f}) "
            f"{a['mean_cached_call_ms']:>8.1f}"
        )
    print(f"\nSaved full diagnostic results -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

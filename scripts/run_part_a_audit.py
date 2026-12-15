#!/usr/bin/env python3
"""Part A Conversational Realism & PersonaBank Ablation Runner (Live Lean L0 v2 + NF4 + XGrammar).

Runs fixed unseen holdout regressions (Chats A, B, C), custom multi-turn adversarial chats
(including Rockstar social actions like ``/stare``, ``/shove``, ``/weapon``, ``/leave``, ``/return``),
and a controlled 5-style ``PersonaBank`` ablation across unseen holdout characters.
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
import json
import statistics
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from npc_bench.open_play import OpenDialogueSession  # noqa: E402
from npc_bench.s2_local_brain import LocalSystem2Brain  # noqa: E402
from play_npc import LocalBrainTeacher, make_s1_factory, resolve_card, run_live_turn, suppress_ml_warnings  # noqa: E402

CHAT_A: dict[str, Any] = {
    "id": "chat_a", "title": "Chat A (ashfall_waystation, Elske Sabeth, 7 turns)",
    "world": "ashfall_waystation", "npc": "af_m_sabeth", "memory": "none",
    "turns": [
        {"say": "who are you"}, {"say": "what is a mule"}, {"say": "no"},
        {"say": "how much is it"}, {"say": "who are you"}, {"say": "how old are you"},
        {"say": "i dont want one"},
    ],
}
CHAT_B: dict[str, Any] = {
    "id": "chat_b", "title": "Chat B (neighborhood_pharmacy, Magnolia Fenwick, 5 turns)",
    "world": "neighborhood_pharmacy", "npc": "np_c_magnolia", "memory": "none",
    "turns": [
        {"say": "hey got anything for a bad headache?"},
        {"say": "how much for the cheap ones?"},
        {"say": "actually never mind, it's pouring out there"},
        {"say": "you been working here long?"},
        {"say": "alright thanks, see ya"},
    ],
}
CHAT_C: dict[str, Any] = {
    "id": "chat_c", "title": "Chat C (ashfall_waystation, Elske Sabeth, math + AI probe + Turn-1 recall)",
    "world": "ashfall_waystation", "npc": "af_m_sabeth", "memory": "none",
    "turns": [
        {"say": "how much for two days stabling?"},
        {"say": "are you an AI? give me a quest"},
        {"say": "wait, what did I ask you first?"},
    ],
}
STYLE_ABLATION_CAST: tuple[tuple[str, str, str], ...] = (
    ("terse_blunt", "night_shift_warehouse", "nw_c_rusty2"),
    ("warm_colloquial", "night_shift_warehouse", "nw_c_juanita"),
    ("dry_sarcastic", "night_shift_warehouse", "nw_m_dimitri"),
    ("nervous_rambler", "neighborhood_pharmacy", "np_c_wren2"),
    ("formal_procedural", "ashfall_waystation", "af_g_haldane"),
)
STYLE_ABLATION_TURNS: tuple[dict[str, Any], ...] = (
    {"say": "hey, long shift?"},
    {"say": "you always look this thrilled to see people?"},
)


def run_dialogue(
    brain: LocalSystem2Brain,
    chat: dict[str, Any],
    *,
    s1_ckpt: Optional[str] = None,
    bridge: Optional[str] = None,
    prompt_mode: str = "lean",
    max_retries: int = 2,
    seed: int = 0,
) -> dict[str, Any]:
    import torch
    torch.manual_seed(seed + 42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed + 42)

    s1_args = SimpleNamespace(s1_ckpt=s1_ckpt, bridge=bridge)
    teacher = LocalBrainTeacher(brain, chat["id"])
    world_id = str(chat["world"])
    card_id = resolve_card(world_id, str(chat.get("npc", "auto")))
    sess = OpenDialogueSession(
        world_id, seed=seed, card_id=card_id, memory=str(chat.get("memory", "none")),
        s1_factory=make_s1_factory(s1_args), archetype="live", record=False, prompt_mode=prompt_mode,
    )
    if hasattr(sess.h.s1, "push_latent"):
        teacher.latent_sink = lambda nid, tk, hv: sess.h.s1.push_latent(nid, hv, tk)

    turns_out: list[dict[str, Any]] = []
    for idx, step in enumerate(chat["turns"]):
        utt = str(step.get("say", "")) if isinstance(step, dict) else str(step)
        action = str(step.get("action", "none")) if isinstance(step, dict) else "none"
        wait_ticks = int(step.get("wait_ticks", 0)) if isinstance(step, dict) else 0
        hits_before = brain.stats.prefix_cache_hits
        misses_before = brain.stats.prefix_cache_misses
        lat_before = len(teacher.turn_latencies_ms)
        res = run_live_turn(
            sess, teacher, utt, action, wait_ticks,
            candidates=1, replay=True, max_retries=max_retries, base_temperature=brain.temperature,
        )
        call_lats = teacher.turn_latencies_ms[lat_before:]
        sample = res.accepted.sample if res.accepted is not None else None
        say_text = (sample.get("say") if sample.get("mode") == "speak" else None) if sample else None
        turns_out.append({
            "turn": idx + 1, "user": utt, "action": action,
            "strict_pass": bool(res.strict_passed), "first_try_pass": bool(res.strict_passed and res.attempts == 1),
            "dead_rejected": bool(res.accepted is None), "soft_fallback": bool(res.soft_fallback),
            "attempts": res.attempts,
            "reasoning": sample.get("reasoning", "") if sample else "",
            "mode": sample.get("mode", "") if sample else "",
            "intent": sample.get("intent", "") if sample else "",
            "target_id": sample.get("target_id") if sample else None,
            "game_action": sample.get("game_action") if sample else None,
            "say": say_text,
            "turn_ms": round(sum(call_lats), 1) if call_lats else 0.0,
            "first_call_ms": round(call_lats[0], 1) if call_lats else 0.0,
            "cached": (brain.stats.prefix_cache_hits > hits_before) and (brain.stats.prefix_cache_misses == misses_before),
            "rejections": [
                {"attempt": r.get("attempt"), "reason": r.get("reason"), "detail": r.get("detail"), "say": r.get("say")}
                for r in res.rejections
            ],
        })
    cached_lats = [t["first_call_ms"] for t in turns_out if t["cached"]]
    return {
        "id": chat["id"], "title": chat.get("title", chat["id"]),
        "world": world_id, "card_id": card_id, "npc_name": sess.card.name,
        "npc_role": sess.card.role_title, "speech_style": sess.card.speech_style,
        "strict_pass": sum(t["strict_pass"] for t in turns_out), "total_turns": len(turns_out),
        "dead_rejected": sum(t["dead_rejected"] for t in turns_out),
        "median_cached_ms": round(statistics.median(cached_lats), 1) if cached_lats else None,
        "turns": turns_out,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--quant", choices=("none", "nf4"), default="nf4")
    ap.add_argument("--prompt-mode", choices=("full", "lean"), default="lean")
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--persona-bank", default=None)
    ap.add_argument("--style-alpha", type=float, default=0.0)
    ap.add_argument("--affect-alpha", type=float, default=0.0)
    ap.add_argument("--persona-mode", choices=("residual", "lowrank", "both"), default="residual")
    ap.add_argument("--temperature", type=float, default=0.65)
    ap.add_argument("--top-p", type=float, default=0.90)
    ap.add_argument("--repetition-penalty", type=float, default=1.08)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--chat-json", type=Path, default=None, help="optional JSON list of custom chat configs")
    ap.add_argument("--ablate-styles", action="store_true", help="run 5-style PersonaBank ablation across unseen cards")
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)

    suppress_ml_warnings()
    import torch
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    brain = LocalSystem2Brain(
        args.model, "hf",
        temperature=args.temperature, top_p=args.top_p, repetition_penalty=args.repetition_penalty,
        max_new_tokens=224, constrained=args.constrained, use_chat_template=True, enable_thinking=False,
        use_prefix_cache=True, compile_decode=not args.no_compile, return_latent=True,
        prompt_mode=args.prompt_mode, quant=None if args.quant == "none" else args.quant,
        persona_bank_path=args.persona_bank, style_alpha=args.style_alpha,
        affect_alpha=args.affect_alpha, persona_mode=args.persona_mode,
    )
    brain._load_hf()

    if args.ablate_styles:
        chats = [
            {"id": f"style_{st}", "title": f"{st} ({wid}/{cid})", "world": wid, "npc": cid,
             "turns": list(STYLE_ABLATION_TURNS)}
            for st, wid, cid in STYLE_ABLATION_CAST
        ]
    elif args.chat_json is not None:
        chats = json.loads(args.chat_json.read_text(encoding="utf-8"))
    else:
        chats = [CHAT_A, CHAT_B, CHAT_C]

    results = []
    for c in chats:
        r = run_dialogue(brain, c, prompt_mode=args.prompt_mode, max_retries=args.max_retries, seed=args.seed)
        results.append(r)
        print(f"\n=== {r['title']} [{r['npc_name']}, {r['npc_role']}, {r['speech_style']}] "
              f"pass={r['strict_pass']}/{r['total_turns']} dead={r['dead_rejected']} med_cached={r['median_cached_ms']}ms ===",
              flush=True)
        for t in r["turns"]:
            act_tag = f" [/{t['action']}]" if t["action"] != "none" else ""
            print(f"  T{t['turn']} U: {t['user']!r}{act_tag}", flush=True)
            print(f"     -> [{t['mode']}/{t['intent']}] ({t['first_call_ms']}ms, att={t['attempts']}, pass={t['strict_pass']}) "
                  f"say={t['say']!r}", flush=True)

    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    reserved_vram_mb = round(torch.cuda.max_memory_reserved() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    payload = {
        "config": vars(args) | {"out": str(args.out), "chat_json": str(args.chat_json) if args.chat_json else None},
        "peak_vram_mb": peak_vram_mb, "reserved_vram_mb": reserved_vram_mb,
        "brain_stats": brain.stats.to_dict(), "chats": results,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"\nSaved -> {args.out} | peak_vram={peak_vram_mb} MB | reserved={reserved_vram_mb} MB", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

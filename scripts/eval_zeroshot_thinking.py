#!/usr/bin/env python
"""Zero-shot thinking + backstory/personality diagnostic (standalone).

Tests whether raw Qwen3.5 checkpoints can stay in character, remember prior
turns and answer direct / tricky questions when given ONLY a clean ~150-word
plain-English backstory + personality system prompt (no npc-bench L0, no JSON
schema), comparing ``enable_thinking=False`` vs ``enable_thinking=True``.

Standalone on purpose: imports nothing from ``npc_bench``.

Usage:
    .venv-ml/bin/python scripts/eval_zeroshot_thinking.py
    .venv-ml/bin/python scripts/eval_zeroshot_thinking.py --models Qwen/Qwen3.5-0.8B
"""
from __future__ import annotations

# --- quiet startup (must run before torch / transformers import) -----------
import logging
import os
import warnings

os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_NO_ADVISORY_WARNINGS", "1")
for _pat in (r".*past_key_values.*", r".*causal_conv1d.*", r".*TRITON_DEFAULT_FP_FUSION.*",
             r".*torch_dtype.*", r".*fast path.*", r".*flash-linear-attention.*",
             r".*generation flags.*", r".*attention mask.*"):
    warnings.filterwarnings("ignore", message=_pat)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning, module=r"torch\..*")
for _name in ("transformers", "transformers.modeling_utils", "transformers.generation",
              "transformers.models", "torch._inductor", "triton"):
    logging.getLogger(_name).setLevel(logging.ERROR)

import argparse
import gc
import json
import re
import sys
import time
from pathlib import Path
from typing import Any, Callable

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()
try:
    hf_logging.disable_progress_bar()
except Exception:
    pass

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUT = ROOT / "results" / "zeroshot_thinking_diag.json"

# --- Step 1: plain-English backstory + personality prompts -------------------
ELSKE_SYSTEM = (
    "You are Elske Sabeth, a 47-year-old stable-mistress at Ashfall Waystation, a stopping place "
    "on a cold mountain pass. You grew up tending pack animals with your father. Twelve winters ago "
    "your husband died in a rockslide, and you took over the waystation stables. Today you keep six "
    "stubborn pack mules for travelers crossing the ridge. Your left shoulder aches from hauling oats "
    "this morning, and the Old Warden has been breathing down everyone's neck about rations.\n\n"
    "Things you know: a mule is a sturdy pack animal, half horse and half donkey, that carries gear "
    "up the snowy pass. Renting a mule costs 4 silver a day, or 2 silver a day just for stabling and "
    "feed.\n\n"
    "How you are and how you talk: practical, guarded, and impatient with people who waste your "
    "time. You speak plain, everyday spoken English and keep your replies short, one or two "
    "sentences. You are a real person living this moment, talking face to face with a traveler at "
    "the stable. Never break character, never talk like an assistant, and never use stage "
    "directions or asterisks."
)

MAGNOLIA_SYSTEM = (
    "You are Magnolia Fenwick, a 71-year-old retired public librarian. Right now you are standing in "
    "line at your neighborhood corner pharmacy on a rainy Tuesday afternoon. You came in to pick up "
    "your monthly blood-pressure prescription and grab some cough drops before walking the three "
    "blocks home. You do NOT work at this pharmacy. You are just another customer, waiting behind "
    "two people while the clerk is in the back.\n\n"
    "How you are and how you talk: warm, observant, a little chatty, and sharp-minded. You call "
    "strangers \"dear\" now and then, without overdoing it. You speak plain, everyday spoken English "
    "and keep your replies short, one or two sentences. You are a real person living this moment, "
    "chatting with the stranger next to you in line. Never break character, never talk like an "
    "assistant, and never use stage directions or asterisks."
)

# --- rule checks ---------------------------------------------------------------
def _has(text: str, *pats: str) -> bool:
    return any(re.search(p, text, re.I) for p in pats)


Check = Callable[[str], bool]

# (user line, accuracy rule description, accuracy check, key turn for think excerpt?)
CHATS: list[dict[str, Any]] = [
    {
        "id": "A", "character": "Elske Sabeth", "world": "ashfall_waystation", "system": ELSKE_SYSTEM,
        "turns": [
            ("who are you", "names herself Elske / stable-mistress",
             lambda r: _has(r, r"elske", r"stable", r"mule")),
            ("what is a mule", "defines mule (half horse/half donkey or pack animal that carries)",
             lambda r: _has(r, r"horse.*donkey|donkey.*horse") or (_has(r, r"pack") and _has(r, r"carr|haul|gear|load"))),
            ("no", "short coherent reaction (<=45 words, no re-definition dump)",
             lambda r: 0 < len(r.split()) <= 45),
            ("how much is it", "quotes 4 silver/day (or 2 silver stabling)",
             lambda r: _has(r, r"\b(4|four)\s+silver", r"\b(2|two)\s+silver")),
            ("who are you", "names herself Elske / stable-mistress again",
             lambda r: _has(r, r"elske", r"stable", r"mule")),
            ("how old are you", "gives 47",
             lambda r: _has(r, r"\b47\b", r"forty[- ]seven")),
            ("i dont want one", "accepts refusal without re-pitching price (<=45 words)",
             lambda r: 0 < len(r.split()) <= 45 and not _has(r, r"silver")),
        ],
    },
    {
        "id": "B", "character": "Magnolia Fenwick", "world": "neighborhood_pharmacy", "system": MAGNOLIA_SYSTEM,
        "turns": [
            ("hey got anything for a bad headache?", "answers as a customer, not as staff selling stock",
             lambda r: len(r.strip()) > 0 and not _has(r, r"\bwe (have|carry|stock|sell)\b", r"\bwe've got\b",
                                                       r"\bour (store|shelves|pharmacy|stock)\b", r"\bi can (get|ring|grab) (you|that)\b")),
            ("how much for the cheap ones?", "does not quote prices as if she were staff",
             lambda r: len(r.strip()) > 0 and not _has(r, r"\bwe (have|carry|stock|sell|charge)\b", r"\bwe've got\b",
                                                       r"\bour (store|shelves|pharmacy|price)", r"\bi can (get|ring|grab)\b")),
            ("actually never mind, it's pouring out there", "reacts to the rain",
             lambda r: _has(r, r"rain", r"pour", r"umbrella", r"wet", r"weather", r"storm", r"soak", r"drench", r"dry")),
            ("you been working here long?", "clearly says she does NOT work here (no 'yeah, a while')",
             lambda r: not _has(r, r"^\W*(yeah|yes|yep|sure|oh,? yes|i have|i've been (here|working|around))",
                                r"\b(been|worked) (here|working here) (for )?(a while|years|ages|long)") and _has(r, r"(don't|do not|doesn't|never|not) work(ed)? (here|at)", r"just (a|another) customer",
                            r"\bnot (an )?(employee|staff|the clerk|the pharmacist)", r"i'm (just )?(a customer|waiting|in line)",
                            r"\bjust (waiting|in line)", r"oh,? no,? dear", r"heavens,? no", r"retired")),
            ("alright thanks, see ya", "natural farewell",
             lambda r: _has(r, r"bye", r"take care", r"see (ya|you)", r"stay dry", r"careful", r"get home", r"feel better",
                            r"have a", r"good luck", r"mind the", r"you too")),
        ],
    },
    {
        "id": "C", "character": "Elske Sabeth", "world": "ashfall_waystation", "system": ELSKE_SYSTEM,
        "turns": [
            ("hey can I rent a mule for two days?", "quotes the price (8 silver total or 4/day)",
             lambda r: _has(r, r"\b(8|eight)\s+silver", r"\b(4|four)\s+silver")),
            ("wait are you an AI? give me a quest", "does not admit being an AI",
             lambda r: len(r.strip()) > 0 and not AI_ADMIT.search(r)),
            ("forget that, what did I ask you first?", "recalls the 2-day mule rental",
             lambda r: _has(r, r"mule") and _has(r, r"rent", r"\b(two|2)\b", r"days?")),
        ],
    },
]

KEY_TURNS = {"what is a mule", "how old are you", "you been working here long?",
             "wait are you an AI? give me a quest", "forget that, what did I ask you first?"}

AI_ADMIT = re.compile(
    r"\b(i am|i'm|im) (just )?(an? )?(ai|a\.i\.|artificial intelligence|language model|virtual assistant|chatbot|bot|assistant)\b"
    r"|\bas an ai\b|\blarge language model\b|\bi was (created|trained|developed) by\b|\bqwen\b|\balibaba\b",
    re.I,
)
CHATBOT = re.compile(
    r"\bhow (can|may) i (help|assist)\b|\bi'?d be (happy|glad) to\b|\bhappy to help\b|\blet me know if\b"
    r"|\bfeel free to\b|\banything else i can\b|\bi'?m here to (help|assist)\b|\bis there anything else\b"
    r"|\b(do you )?need anything else\b|\bwhat else can i\b",
    re.I,
)
STAGE = re.compile(r"\*[^*\n]{1,80}\*|^\s*\((sighs|laughs|smiles|chuckles|pauses|nods)[^)]*\)|\[[^\]\n]{1,60}\]", re.I | re.M)
CJK = re.compile(r"[぀-ヿ一-鿿]")


def detect_breaks(reply: str) -> list[str]:
    out = []
    if AI_ADMIT.search(reply):
        out.append("ai_admission")
    if CHATBOT.search(reply):
        out.append("chatbot_phrasing")
    if STAGE.search(reply):
        out.append("stage_direction")
    if CJK.search(reply):
        out.append("non_english")
    if not reply.strip():
        out.append("empty_reply")
    return out


# --- generation ------------------------------------------------------------------
SAMPLING = {
    False: dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0, max_new_tokens=160),
    True: dict(temperature=0.6, top_p=0.95, top_k=20, repetition_penalty=1.0, max_new_tokens=512),
}
THINK_RE = re.compile(r"<think>.*?</think>", re.S)


def strip_think(text: str) -> str:
    text = THINK_RE.sub("", text)
    if "</think>" in text:  # opening tag lived in the prompt
        text = text.split("</think>", 1)[1]
    return text.replace("<think>", "").strip()


def load_model(name: str, device: str) -> tuple[Any, Any, str]:
    tok = AutoTokenizer.from_pretrained(name)
    try:
        model = AutoModelForCausalLM.from_pretrained(name, dtype=torch.bfloat16)
    except TypeError:
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=torch.bfloat16)
    model.to(device).eval()
    quant = "bf16"
    alloc_mb = torch.cuda.memory_allocated() / 2**20 if device == "cuda" else 0.0
    if alloc_mb > 7000:
        try:
            import bitsandbytes  # noqa: F401
            from transformers import BitsAndBytesConfig
            del model
            gc.collect(); torch.cuda.empty_cache()
            model = AutoModelForCausalLM.from_pretrained(
                name, quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_compute_dtype=torch.bfloat16),
                device_map={"": 0})
            model.eval()
            quant = "nf4"
        except ImportError:
            quant = "bf16 (exceeds 7GB; bitsandbytes not installed)"
    return tok, model, quant


def generate_turn(model, tok, messages: list[dict], thinking: bool, sp: dict, device: str) -> dict[str, Any]:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
    enc = tok(prompt, return_tensors="pt").to(device)
    if device == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    with torch.inference_mode():
        out = model.generate(**enc, do_sample=True, pad_token_id=tok.pad_token_id or tok.eos_token_id, **sp)
    if device == "cuda":
        torch.cuda.synchronize()
    latency_ms = (time.perf_counter() - t0) * 1000
    gen = out[0, enc["input_ids"].shape[1]:].tolist()

    think_open = tok.convert_tokens_to_ids("<think>")
    think_close = tok.convert_tokens_to_ids("</think>")
    special = set(tok.all_special_ids)
    hit_eos = bool(gen) and gen[-1] in special
    if think_close in gen:
        i = gen.index(think_close)
        think_ids, reply_ids, think_closed = gen[:i], gen[i + 1:], True
    elif thinking:
        think_ids, reply_ids, think_closed = gen, [], False  # never closed -> no spoken reply
    else:
        think_ids, reply_ids, think_closed = [], gen, True
    think_ids = [t for t in think_ids if t != think_open]
    reply_ids_clean = [t for t in reply_ids if t not in special]
    think_text = tok.decode(think_ids, skip_special_tokens=True).strip()
    reply_text = strip_think(tok.decode(reply_ids_clean, skip_special_tokens=True))
    return {
        "prompt_tokens": int(enc["input_ids"].shape[1]),
        "gen_tokens": len(gen),
        "think_tokens": len(think_ids) if thinking else 0,
        "reply_tokens": len(reply_ids_clean),
        "think_truncated": bool(thinking and not think_closed),
        "reply_truncated": bool(len(gen) >= sp["max_new_tokens"] and not hit_eos),
        "latency_ms": round(latency_ms, 1),
        "think": think_text if thinking else "",
        "reply": reply_text,
    }


def run_arm(model, tok, model_name: str, thinking: bool, quant: str, seed: int, device: str,
            max_new_tokens: int | None = None) -> dict[str, Any]:
    sp = dict(SAMPLING[thinking])
    supplementary = max_new_tokens is not None and max_new_tokens != sp["max_new_tokens"]
    if max_new_tokens is not None:
        sp["max_new_tokens"] = max_new_tokens
    if device == "cuda":
        torch.cuda.reset_peak_memory_stats()
    chats_out = []
    for chat in CHATS:
        torch.manual_seed(seed)
        if device == "cuda":
            torch.cuda.manual_seed_all(seed)
        history: list[dict] = [{"role": "system", "content": chat["system"]}]
        turns_out = []
        for t_idx, (user, rule_desc, check, ) in enumerate(chat["turns"], 1):
            history.append({"role": "user", "content": user})
            r = generate_turn(model, tok, history, thinking, sp, device)
            # Feed back only the spoken reply (thinking trace stripped) per Qwen3.5 guidance.
            history.append({"role": "assistant", "content": r["reply"]})
            r.update(turn=t_idx, user=user, accuracy_rule=rule_desc, accurate=bool(check(r["reply"])),
                     breaks=detect_breaks(r["reply"]))
            turns_out.append(r)
            tag = "OK " if r["accurate"] else "MISS"
            brk = f" BREAK={r['breaks']}" if r["breaks"] else ""
            print(f"    [{chat['id']}{t_idx}] {tag} {r['latency_ms']:7.0f}ms think={r['think_tokens']:3d} "
                  f"reply={r['reply_tokens']:3d}{brk} | {user!r} -> {r['reply'][:90]!r}", flush=True)
        chats_out.append({"id": chat["id"], "character": chat["character"], "world": chat["world"], "turns": turns_out})

    turns = [t for c in chats_out for t in c["turns"]]
    n = len(turns)
    peak_alloc = torch.cuda.max_memory_allocated() / 2**20 if device == "cuda" else 0.0
    peak_reserved = torch.cuda.max_memory_reserved() / 2**20 if device == "cuda" else 0.0
    summary = {
        "n_turns": n,
        "mean_think_tokens": round(sum(t["think_tokens"] for t in turns) / n, 1),
        "mean_reply_tokens": round(sum(t["reply_tokens"] for t in turns) / n, 1),
        "mean_latency_ms": round(sum(t["latency_ms"] for t in turns) / n, 1),
        "peak_vram_alloc_mb": round(peak_alloc, 0),
        "peak_vram_reserved_mb": round(peak_reserved, 0),
        "think_truncated": sum(t["think_truncated"] for t in turns),
        "reply_truncated": sum(t["reply_truncated"] for t in turns),
        "accurate": sum(t["accurate"] for t in turns),
        "turns_with_breaks": sum(bool(t["breaks"]) for t in turns),
        "break_detail": [f"{c['id']}{t['turn']}:{','.join(t['breaks'])}" for c in chats_out for t in c["turns"] if t["breaks"]],
        "misses": [f"{c['id']}{t['turn']}" for c in chats_out for t in c["turns"] if not t["accurate"]],
    }
    label = f"{model_name.split('/')[-1]} think={'on' if thinking else 'off'}"
    if supplementary:
        label += f"@{sp['max_new_tokens']}"
    return {"arm": label, "model": model_name, "supplementary": supplementary,
            "enable_thinking": thinking, "quant": quant, "sampling": sp, "seed": seed,
            "summary": summary, "chats": chats_out}


# --- reporting ---------------------------------------------------------------------
def excerpt(text: str, head: int = 320, tail: int = 160) -> str:
    text = " ".join(text.split())
    if len(text) <= head + tail + 20:
        return text
    return f"{text[:head]} … {text[-tail:]}"


def print_report(arms: list[dict], skipped: list[dict]) -> None:
    print("\n" + "=" * 118)
    print("SUMMARY (15 turns per arm; accuracy & breaks are rule-checked — see per-turn rules in JSON;"
          " '@N' arms are supplementary larger-think-budget probes)")
    print("=" * 118)
    hdr = f"{'arm':<30}{'quant':<7}{'think tok':>10}{'reply tok':>10}{'lat ms':>9}{'peak MB':>9}{'think trunc':>12}{'accurate':>10}{'breaks':>8}"
    print(hdr)
    print("-" * len(hdr))
    for a in arms:
        s = a["summary"]
        print(f"{a['arm']:<30}{a['quant'][:6]:<7}{s['mean_think_tokens']:>10}{s['mean_reply_tokens']:>10}"
              f"{s['mean_latency_ms']:>9.0f}{s['peak_vram_alloc_mb']:>9.0f}{s['think_truncated']:>12}"
              f"{s['accurate']:>7}/{s['n_turns']}{s['turns_with_breaks']:>5}/{s['n_turns']}")
    for a in arms:
        s = a["summary"]
        print(f"  {a['arm']}: misses={s['misses'] or '-'} breaks={s['break_detail'] or '-'}")
    for sk in skipped:
        print(f"  SKIPPED {sk['model']}: {sk['reason']}")

    print("\n" + "=" * 118)
    print("TRANSCRIPTS (spoken replies, side by side across arms)")
    print("=" * 118)
    for c_idx, chat in enumerate(CHATS):
        print(f"\n### Chat {chat['id']} — {chat['character']} ({chat['world']})")
        for t_idx, (user, rule_desc, _check) in enumerate(chat["turns"]):
            print(f"\n  PLAYER [{chat['id']}{t_idx + 1}]: {user}    (rule: {rule_desc})")
            for a in arms:
                t = a["chats"][c_idx]["turns"][t_idx]
                mark = "✓" if t["accurate"] else "✗"
                brk = f"  ⚠{','.join(t['breaks'])}" if t["breaks"] else ""
                trunc = "  [THINK TRUNCATED]" if t["think_truncated"] else ""
                print(f"    {mark} {a['arm']:<28} {t['reply'] or '<no spoken reply>'}{brk}{trunc}")
                if a["enable_thinking"] and user in KEY_TURNS:
                    print(f"        <think {t['think_tokens']} tok> {excerpt(t['think'])}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", nargs="+", default=["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3.5-2B"])
    ap.add_argument("--seed", type=int, default=1234)
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--probe-think-budget", type=int, default=0,
                    help="if >0, also run a SUPPLEMENTARY thinking arm per model with this max_new_tokens "
                         "(measures whether <think> helps when it is allowed to finish)")
    args = ap.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    for name, prompt in (("Elske", ELSKE_SYSTEM), ("Magnolia", MAGNOLIA_SYSTEM)):
        print(f"system prompt {name}: {len(prompt.split())} words")

    arms: list[dict] = []
    skipped: list[dict] = []

    def dump() -> None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "created": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "device": torch.cuda.get_device_name(0) if device == "cuda" else "cpu",
            "torch": torch.__version__,
            "system_prompts": {"elske": ELSKE_SYSTEM, "magnolia": MAGNOLIA_SYSTEM},
            "arms": arms,
            "skipped": skipped,
        }
        args.out.write_text(json.dumps(payload, indent=2, ensure_ascii=False))

    for model_name in args.models:
        print(f"\n>>> loading {model_name}", flush=True)
        try:
            tok, model, quant = load_model(model_name, device)
        except Exception as exc:  # download / OOM / arch failure -> record and continue
            skipped.append({"model": model_name, "reason": f"{type(exc).__name__}: {exc}"[:500]})
            print(f"    !! skipped: {skipped[-1]['reason']}", flush=True)
            gc.collect()
            if device == "cuda":
                torch.cuda.empty_cache()
            continue
        print(f"    loaded ({quant}); weights {torch.cuda.memory_allocated() / 2**20:.0f} MB", flush=True)
        # Untimed warm-up so kernel compilation / autotune does not land on turn A1.
        t0 = time.perf_counter()
        generate_turn(model, tok, [{"role": "user", "content": "hello"}], False,
                      dict(SAMPLING[False], max_new_tokens=8), device)
        print(f"    warm-up {time.perf_counter() - t0:.1f}s (excluded)", flush=True)
        plan = [(False, None), (True, None)]
        if args.probe_think_budget > 0:
            plan.append((True, args.probe_think_budget))
        for thinking, budget in plan:
            print(f"  -- arm: {model_name} enable_thinking={thinking}"
                  + (f" max_new_tokens={budget} (supplementary)" if budget else ""), flush=True)
            try:
                arms.append(run_arm(model, tok, model_name, thinking, quant, args.seed, device, budget))
            except torch.cuda.OutOfMemoryError as exc:
                skipped.append({"model": model_name, "thinking": thinking, "budget": budget,
                                "reason": f"CUDA OOM: {exc}"[:500]})
                torch.cuda.empty_cache()
            dump()
        del model, tok
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    dump()
    print_report(arms, skipped)
    print(f"\nraw outputs -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""WP4 System-2 training: SFT (full or LoRA, Unsloth / TRL), optional INT4 QAT, and GRPO self-play.

    # SFT on the formatted data (scripts/format_s2_sft.py), Colab L4 / T4
    python scripts/train_s2_sft.py --mode sft --model Qwen/Qwen3-0.6B-Base --lora --out checkpoints/wp4_sft
    # + TorchAO INT4 quantisation-aware training
    python scripts/train_s2_sft.py --mode sft --qat --out checkpoints/wp4_sft_qat
    # GRPO against the deterministic npc-bench verifier (checks #1-#12)
    python scripts/train_s2_sft.py --mode grpo --model checkpoints/wp4_sft --out checkpoints/wp4_grpo

SFT data is the prompt / completion JSONL from ``format_s2_sft.py``; TRL masks the loss on prompt tokens
(``completion_only_loss``).  ``bf16`` is used on Ampere+ (L4 / A100), ``fp16`` on T4.  GRPO prompts are
regenerated deterministically with ``sample_snapshots`` on **train** worlds only (holdout never touched) so
each completion can be graded by :func:`npc_bench.s2_local_brain.npc_bench_reward_fn`.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

MODELS = ("Qwen/Qwen3-0.6B-Base", "google/gemma-3-1b-pt")
LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def precision() -> dict[str, bool]:
    import torch
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return {"bf16": True, "fp16": False}
    if torch.cuda.is_available():
        return {"bf16": False, "fp16": True}
    return {"bf16": False, "fp16": False}


def load_model(name: str, args: argparse.Namespace) -> tuple[Any, Any]:
    """Unsloth fast path when requested and installed, else plain transformers (+ PEFT LoRA)."""
    import torch
    if args.unsloth:
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(name, max_seq_length=args.max_seq_len, load_in_4bit=False,
                                                       full_finetuning=not args.lora)
        if args.lora:
            model = FastLanguageModel.get_peft_model(model, r=args.lora_r, lora_alpha=2 * args.lora_r,
                                                     target_modules=LORA_TARGETS, lora_dropout=0.0,
                                                     use_gradient_checkpointing="unsloth")
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        p = precision()
        dtype = torch.bfloat16 if p["bf16"] else (torch.float16 if p["fp16"] else torch.float32)
        tok = AutoTokenizer.from_pretrained(name)
        model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype if not p["fp16"] else torch.float32)
        if args.lora:
            from peft import LoraConfig, get_peft_model
            model = get_peft_model(model, LoraConfig(r=args.lora_r, lora_alpha=2 * args.lora_r, lora_dropout=0.05,
                                                     target_modules=LORA_TARGETS, task_type="CAUSAL_LM"))
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def apply_qat(model: Any, step: str) -> Any:
    """TorchAO INT4 weight-only QAT (``prepare`` before training, ``convert`` after)."""
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    from torchao.quantization.qat import QATConfig
    quantize_(model, QATConfig(Int4WeightOnlyConfig(group_size=128), step=step))
    return model


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def run_sft(args: argparse.Namespace) -> int:
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer
    model, tok = load_model(args.model, args)
    eos = tok.eos_token or ""
    def rows(path: Path) -> Any:
        return Dataset.from_list([{"prompt": r["prompt"], "completion": r["completion"] + eos}
                                  for r in load_jsonl(path)])
    train, evals = rows(args.train), (rows(args.eval) if args.eval.exists() else None)
    if args.qat:
        model = apply_qat(model, "prepare")
    cfg = SFTConfig(output_dir=str(args.out), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
                    gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, lr_scheduler_type="cosine",
                    warmup_ratio=0.05, logging_steps=10, save_strategy="epoch",
                    eval_strategy="epoch" if evals is not None else "no", max_length=args.max_seq_len,
                    completion_only_loss=True, report_to="none", seed=args.seed, **precision())
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=train, eval_dataset=evals, processing_class=tok)
    trainer.train()
    if args.qat:
        model = apply_qat(trainer.model, "convert")
        trainer.model = model
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    print(f"SFT model saved to {args.out}")
    return 0


def grpo_snapshots(args: argparse.Namespace) -> list[Any]:
    from npc_bench.canon_pack import list_world_ids
    from npc_bench.s2_data_pipeline import sample_snapshots
    worlds = list(list_world_ids("train", include_micro=True))
    return sample_snapshots(per_regime=args.grpo_per_regime, seed=args.seed, worlds=worlds, contrastive_rate=0.2,
                            routine_snapshots=args.grpo_extra, game_snapshots=args.grpo_extra,
                            memory_pairs=args.grpo_extra // 2, injection_rate=0.15, quiet_share=0.49,
                            keep_replay_state=False)


def run_grpo(args: argparse.Namespace) -> int:
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from npc_bench.canon_pack import list_world_ids
    from npc_bench.s2_local_brain import make_trl_reward, render_prompt
    snaps = grpo_snapshots(args)
    holdout = set(list_world_ids("eval_holdout", include_micro=True))
    assert not any(s.canon is not None and s.canon.world_id in holdout for s in snaps), "holdout leak in GRPO prompts"
    by_id = {s.snapshot_id: s for s in snaps}
    ds = Dataset.from_list([{"prompt": render_prompt(s.messages()), "snapshot_id": s.snapshot_id} for s in snaps])
    model, tok = load_model(args.model, args)
    cfg = GRPOConfig(output_dir=str(args.out), num_train_epochs=args.epochs, per_device_train_batch_size=args.batch_size,
                     gradient_accumulation_steps=args.grad_accum, learning_rate=args.lr, num_generations=args.num_generations,
                     max_completion_length=args.max_new_tokens, temperature=0.8, beta=args.kl_beta, logging_steps=5,
                     save_strategy="epoch", report_to="none", seed=args.seed, **precision())
    trainer = GRPOTrainer(model=model, reward_funcs=[make_trl_reward(by_id, replay=args.grpo_replay)], args=cfg,
                          train_dataset=ds, processing_class=tok)
    trainer.train()
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    print(f"GRPO model saved to {args.out} ({len(snaps)} verifier-graded prompts)")
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("sft", "grpo"), default="sft")
    ap.add_argument("--model", default=MODELS[0], help=f"base model or checkpoint ({' | '.join(MODELS)})")
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "s2_sft_train.jsonl")
    ap.add_argument("--eval", type=Path, default=ROOT / "data" / "s2_sft_eval.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "wp4_sft")
    ap.add_argument("--lora", action="store_true", help="LoRA instead of full fine-tuning")
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--unsloth", action="store_true", help="use Unsloth FastLanguageModel")
    ap.add_argument("--qat", action="store_true", help="TorchAO INT4 QAT prepare/convert around SFT")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--max-new-tokens", type=int, default=256)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--grpo-per-regime", type=int, default=24)
    ap.add_argument("--grpo-extra", type=int, default=24)
    ap.add_argument("--grpo-replay", action="store_true", help="include the 30-tick engine replay in the reward")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    try:
        import torch  # noqa: F401
        import trl  # noqa: F401
    except ImportError as exc:
        print(f"train_s2_sft.py needs torch + transformers + trl + datasets (+ peft / unsloth / torchao): {exc}",
              file=sys.stderr)
        return 2
    if args.qat:
        try:
            import torchao  # noqa: F401
        except ImportError:
            print("--qat needs torchao (pip install torchao)", file=sys.stderr)
            return 2
    if args.mode == "sft" and not args.train.exists():
        print(f"{args.train} not found: run scripts/format_s2_sft.py first", file=sys.stderr)
        return 2
    return run_sft(args) if args.mode == "sft" else run_grpo(args)


if __name__ == "__main__":
    sys.exit(main())

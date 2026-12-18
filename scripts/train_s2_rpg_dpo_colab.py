#!/usr/bin/env python3
"""Colab A100 LoRA RPO-DPO trainer for Qwen/Qwen3.5-4B (WP2.7 RPG Speech-to-Action v1).

Features:
- Pure BF16 LoRA RPO-DPO (`loss_type=["sigmoid", "sft"]`, `loss_weights=[1.0, 0.2]`) with zero
  extra reference model VRAM (TRL PEFT adapter-disable reference).
- Live training speed monitor callback (logs steps/s, s/step, ETA, VRAM, loss, margin every step).
- Merges LoRA into BF16 and saves both the small LoRA adapter (`lora_adapter/`) and merged BF16
  checkpoint (`merged_bf16/`) for clean `Q4_K_M` GGUF conversion.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer


class SpeedMonitorCallback(TrainerCallback):
    def __init__(self) -> None:
        self.t_start = time.time()
        self.t_last = time.time()
        self.last_step = 0

    def on_step_end(self, args, state, control, **kwargs):
        step = state.global_step
        if step == 0 or (step % 5 != 0 and step != state.max_steps):
            return
        now = time.time()
        dt = max(now - self.t_last, 1e-6)
        dsteps = max(step - self.last_step, 1)
        sec_per_step = dt / dsteps
        rem_s = sec_per_step * max(0, state.max_steps - step)
        vram_gb = torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
        print(
            f"[SPEED] step {step:3d}/{state.max_steps} | {sec_per_step:.2f} s/step "
            f"({1.0/sec_per_step:.2f} step/s) | elapsed {(now-self.t_start)/60:.1f}m | "
            f"ETA {rem_s/60:.1f}m | peak_vram={vram_gb:.2f} GB",
            flush=True,
        )
        self.t_last = now
        self.last_step = step


def format_prompt_chat(tokenizer, messages: list[dict[str, str]]) -> str:
    try:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages,
            tokenize=False,
            add_generation_prompt=True,
        )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3.5-4B")
    ap.add_argument("--data", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2.5e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rpo-sft-weight", type=float, default=0.2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=1400)
    ap.add_argument("--merge", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"Loading tokenizer & model {args.model} (BF16)...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    # Hard guard against holdout leaks
    for r in raw_rows:
        cid = str(r.get("card_id", "")).lower()
        w = str(r.get("world", "")).lower()
        if any(bad in cid for bad in ("af_", "np_", "nw_")) or any(
            bad in w for bad in ("ashfall", "pharmacy", "night shift warehouse")
        ):
            raise RuntimeError(f"Holdout leak detected in training data: {r.get('id')} {cid} {w}")

    eos = tok.eos_token or "<|im_end|>"
    ds_rows = []
    for r in raw_rows:
        p_txt = format_prompt_chat(tok, r["prompt"])
        c_txt = r["chosen"][0]["content"] + eos
        rej_txt = r["rejected"][0]["content"] + eos
        ds_rows.append({"prompt": p_txt, "chosen": c_txt, "rejected": rej_txt})

    ds = Dataset.from_list(ds_rows)
    print(f"Prepared {len(ds)} clean RPG DPO pairs (zero holdout leak).", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        device_map="cuda",
        trust_remote_code=True,
    )
    model.config.use_cache = False

    # Target attention + linear projections cleanly (works for both Qwen3 and Qwen3.5 hybrid DeltaNet/Attention)
    target_modules = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=target_modules,
    )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    dpo_cfg = DPOConfig(
        output_dir=str(args.out_dir / "work"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=8,
        beta=args.beta,
        loss_type=["sigmoid", "sft"],
        loss_weights=[1.0, args.rpo_sft_weight],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        max_length=args.max_length,
        logging_steps=5,
        save_strategy="no",
        report_to="none",
        seed=42,
        remove_unused_columns=False,
    )

    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=dpo_cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_cfg,
        callbacks=[SpeedMonitorCallback()],
    )
    t0 = time.time()
    train_res = trainer.train()
    elapsed_m = (time.time() - t0) / 60.0
    print(f"Training complete in {elapsed_m:.2f} min! Metrics: {train_res.metrics}", flush=True)

    adapter_dir = args.out_dir / "lora_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))
    print(f"Saved LoRA adapter -> {adapter_dir}", flush=True)

    summary = {
        "base_model": args.model,
        "pairs": len(ds),
        "elapsed_min": round(elapsed_m, 2),
        "metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in train_res.metrics.items()},
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if args.merge:
        print("Merging LoRA into BF16 checkpoint...", flush=True)
        merged = trainer.model.merge_and_unload()
        merged_dir = args.out_dir / "merged_bf16"
        merged.save_pretrained(str(merged_dir), safe_serialization=True)
        tok.save_pretrained(str(merged_dir))
        print(f"Saved merged BF16 -> {merged_dir}", flush=True)
        del merged

    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

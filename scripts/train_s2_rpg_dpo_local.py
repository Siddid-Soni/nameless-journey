#!/usr/bin/env python3
"""Local RTX 3070 Ti (8 GB VRAM) 4-bit QLoRA RPO-DPO trainer for Qwen3.5-4B (WP2.7 RPG v1).

Uses the locally cached `techwithsergiu/Qwen3.5-text-4B-bnb-4bit` text-only NF4 backbone,
trains LoRA r=16 with `loss_type=["sigmoid", "sft"]` (`loss_weights=[1.0, 0.2]`),
`paged_adamw_8bit`, gradient checkpointing, and live speed/VRAM monitoring, then merges
the LoRA weights cleanly into dequantized BF16 and exports `Q4_K_M` GGUF via
`scripts/export_gguf.py`.
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

import torch
from datasets import Dataset
from peft import LoraConfig, PeftModel, prepare_model_for_kbit_training
from transformers import AutoModelForCausalLM, AutoTokenizer, TrainerCallback
from trl import DPOConfig, DPOTrainer

ROOT = Path(__file__).resolve().parents[1]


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


def dequantize_and_merge_to_bf16(base_nf4_dir: Path, adapter_dir: Path, merged_bf16_dir: Path) -> None:
    """Dequantize NF4 base weights to BF16 using tested export_gguf helper, merge LoRA on CPU, and save."""
    sys.path.insert(0, str(ROOT))
    from scripts.export_gguf import _dequantize_bnb_nf4_to_bf16

    tmp_bf16 = merged_bf16_dir.parent / "_tmp_base_bf16"
    if tmp_bf16.exists():
        shutil.rmtree(tmp_bf16)
    _dequantize_bnb_nf4_to_bf16(base_nf4_dir, tmp_bf16)

    print(f"[merge] Applying LoRA {adapter_dir} onto BF16 base on CPU...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(str(tmp_bf16), dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    peft_m = PeftModel.from_pretrained(base_m, str(adapter_dir), device_map="cpu")
    merged = peft_m.merge_and_unload()
    if merged_bf16_dir.exists():
        shutil.rmtree(merged_bf16_dir)
    merged.save_pretrained(str(merged_bf16_dir), safe_serialization=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json"):
        src_f = tmp_bf16 / fn
        if src_f.is_file():
            shutil.copy2(src_f, merged_bf16_dir / fn)
    del merged, peft_m, base_m
    shutil.rmtree(tmp_bf16, ignore_errors=True)
    gc.collect()
    print(f"[merge] Merged BF16 checkpoint ready at {merged_bf16_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="techwithsergiu/Qwen3.5-text-4B-bnb-4bit")
    ap.add_argument("--data", type=Path, default=Path("data/s2_rpg_dpo_train.jsonl"))
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/exp_s2_rpg_v1"))
    ap.add_argument("--epochs", type=float, default=1.5)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--beta", type=float, default=0.1)
    ap.add_argument("--rpo-sft-weight", type=float, default=0.2)
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--max-length", type=int, default=1152)
    ap.add_argument("--export-gguf", action="store_true")
    args = ap.parse_args()

    os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
    print(f"Loading cached NF4 model {args.model} on RTX 3070 Ti...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    raw_rows = [json.loads(l) for l in args.data.read_text(encoding="utf-8").splitlines() if l.strip()]
    for r in raw_rows:
        cid = str(r.get("card_id", "")).lower()
        w = str(r.get("world", "")).lower()
        if any(bad in cid for bad in ("af_", "np_", "nw_")) or any(
            bad in w for bad in ("ashfall", "pharmacy", "night shift warehouse")
        ):
            raise RuntimeError(f"Holdout leak detected: {r.get('id')}")

    eos = tok.eos_token or "<|im_end|>"
    ds_rows = []
    for r in raw_rows:
        # Format compact no-whitespace JSON target so model naturally emits < 55-token (< 550ms) replies!
        c_obj = json.loads(r["chosen"][0]["content"])
        r_obj = json.loads(r["rejected"][0]["content"])
        c_compact = json.dumps(c_obj, ensure_ascii=False, separators=(",", ":"))
        r_compact = json.dumps(r_obj, ensure_ascii=False, separators=(",", ":"))
        ds_rows.append({
            "prompt": format_prompt_chat(tok, r["prompt"]),
            "chosen": c_compact + eos,
            "rejected": r_compact + eos,
        })
    ds = Dataset.from_list(ds_rows)
    print(f"Prepared {len(ds)} compact RPG DPO pairs (0 holdout leaks).", flush=True)

    model = AutoModelForCausalLM.from_pretrained(
        args.model,
        device_map={"": 0},
        trust_remote_code=True,
        local_files_only=True,
    )
    model.config.use_cache = False
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)

    peft_cfg = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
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
        optim="paged_adamw_8bit",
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
    print(f"Local QLoRA DPO complete in {elapsed_m:.2f} min! Metrics: {train_res.metrics}", flush=True)

    adapter_dir = args.out_dir / "lora_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tok.save_pretrained(str(adapter_dir))

    summary = {
        "base_model": args.model,
        "device": "local_rtx_3070_ti_8gb_qlora",
        "pairs": len(ds),
        "elapsed_min": round(elapsed_m, 2),
        "metrics": {k: float(v) if isinstance(v, (int, float)) else v for k, v in train_res.metrics.items()},
        "peak_vram_gb": round(torch.cuda.max_memory_allocated() / (1024 ** 3), 2) if torch.cuda.is_available() else 0.0,
    }
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    # Free GPU memory completely before merge & GGUF export
    del trainer, model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if args.export_gguf:
        from huggingface_hub import snapshot_download
        base_dir = Path(snapshot_download(args.model, local_files_only=True))
        merged_dir = args.out_dir / "merged_bf16"
        dequantize_and_merge_to_bf16(base_dir, adapter_dir, merged_dir)
        gguf_out = args.out_dir / "qwen35_4b_rpg_dpo_q4km.gguf"
        print(f"[export] Converting {merged_dir} -> {gguf_out} (Q4_K_M)...", flush=True)
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "export_gguf.py"), "--src", str(merged_dir), "--out", str(gguf_out), "--quant", "Q4_K_M"],
            check=True,
        )
        # Clean up large 8 GB temporary merged_bf16 once GGUF is verified
        if gguf_out.is_file() and gguf_out.stat().st_size > 1_000_000_000:
            shutil.rmtree(merged_dir, ignore_errors=True)
            print(f"[export] Verified {gguf_out} ({gguf_out.stat().st_size / 1e9:.2f} GB) and cleaned tmp BF16!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

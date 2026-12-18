#!/usr/bin/env python3
"""Merge a LoRA adapter at calibrated scale `lambda` (e.g. 0.40) onto NF4->BF16 base and export Q4_K_M GGUF."""
from __future__ import annotations

import argparse
import gc
import shutil
import subprocess
import sys
from pathlib import Path

import torch
from huggingface_hub import snapshot_download
from peft import PeftModel
from transformers import AutoModelForCausalLM

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.export_gguf import _dequantize_bnb_nf4_to_bf16  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="techwithsergiu/Qwen3.5-text-4B-bnb-4bit")
    ap.add_argument("--adapter", type=Path, required=True)
    ap.add_argument("--scale", type=float, default=0.40)
    ap.add_argument("--out-gguf", type=Path, required=True)
    ap.add_argument("--quant", default="Q4_K_M")
    args = ap.parse_args()

    out_dir = args.out_gguf.parent
    tmp_bf16 = out_dir / "_tmp_cal_base_bf16"
    merged_dir = out_dir / "_tmp_cal_merged_bf16"
    for d in (tmp_bf16, merged_dir):
        if d.exists():
            shutil.rmtree(d)

    base_dir = Path(snapshot_download(args.base, local_files_only=True))
    _dequantize_bnb_nf4_to_bf16(base_dir, tmp_bf16)

    print(f"[cal-merge] Loading BF16 base & applying {args.adapter} at scale={args.scale:.2f}...", flush=True)
    base_m = AutoModelForCausalLM.from_pretrained(str(tmp_bf16), dtype=torch.bfloat16, device_map="cpu", trust_remote_code=True)
    peft_m = PeftModel.from_pretrained(base_m, str(args.adapter), device_map="cpu")
    with torch.no_grad():
        for name, param in peft_m.named_parameters():
            if "lora_B" in name:
                param.mul_(args.scale)
    merged = peft_m.merge_and_unload()
    merged.save_pretrained(str(merged_dir), safe_serialization=True)
    for fn in ("tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "generation_config.json", "special_tokens_map.json"):
        src_f = tmp_bf16 / fn
        if src_f.is_file():
            shutil.copy2(src_f, merged_dir / fn)

    del merged, peft_m, base_m
    shutil.rmtree(tmp_bf16, ignore_errors=True)
    gc.collect()

    print(f"[cal-merge] Exporting {args.out_gguf} ({args.quant})...", flush=True)
    subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "export_gguf.py"), "--src", str(merged_dir), "--out", str(args.out_gguf), "--quant", args.quant],
        check=True,
    )
    if args.out_gguf.is_file() and args.out_gguf.stat().st_size > 1_000_000_000:
        shutil.rmtree(merged_dir, ignore_errors=True)
        print(f"[cal-merge] Done: {args.out_gguf} ({args.out_gguf.stat().st_size / 1e9:.2f} GB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

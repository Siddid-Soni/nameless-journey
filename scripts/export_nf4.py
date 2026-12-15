#!/usr/bin/env python3
"""Export a merged HF text CausalLM checkpoint to a compact pre-quantized bnb-4bit NF4 (FP16-compute) checkpoint."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="merged BF16/FP16 HF checkpoint directory")
    ap.add_argument("--out", type=Path, required=True, help="output directory for pre-quantized NF4 checkpoint")
    ap.add_argument("--compute-dtype", choices=("fp16", "bf16"), default="fp16")
    args = ap.parse_args()

    cdtype = torch.float16 if args.compute_dtype == "fp16" else torch.bfloat16
    bnb_cfg = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=cdtype,
        bnb_4bit_use_double_quant=True,
    )
    tok = AutoTokenizer.from_pretrained(str(args.src))
    model = AutoModelForCausalLM.from_pretrained(str(args.src), quantization_config=bnb_cfg, device_map={"": 0})
    model.eval()
    args.out.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(args.out))
    tok.save_pretrained(str(args.out))
    size_mb = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / (1024 ** 2)
    print(f"[export_nf4] saved {args.out} ({size_mb:.1f} MB, compute_dtype={args.compute_dtype})", flush=True)
    del model, tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""Merge Stage-1 SFT LoRA + linearly interpolated V3/V4 DPO LoRA soup and export FP16-compute NF4."""
from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def _apply_lora_dir(model: torch.nn.Module, lora_dir: Path, weight: float = 1.0) -> int:
    cfg = json.loads((lora_dir / "adapter_config.json").read_text(encoding="utf-8"))
    alpha = float(cfg.get("lora_alpha", cfg.get("r", 16)))
    r = float(cfg.get("r", 16))
    scale = (alpha / r) * float(weight)
    sd = load_file(str(lora_dir / "adapter_model.safetensors"), device="cpu")
    by_mod: dict[str, dict[str, torch.Tensor]] = {}
    for k, v in sd.items():
        # base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight
        mod_path = k
        if mod_path.startswith("base_model.model."):
            mod_path = mod_path[len("base_model.model."):]
        if ".lora_A." in mod_path:
            m, _ = mod_path.split(".lora_A.", 1)
            by_mod.setdefault(m, {})["A"] = v
        elif ".lora_B." in mod_path:
            m, _ = mod_path.split(".lora_B.", 1)
            by_mod.setdefault(m, {})["B"] = v

    named = dict(model.named_modules())
    applied = 0
    with torch.no_grad():
        for mname, pair in by_mod.items():
            mod = named.get(mname)
            if mod is None or not hasattr(mod, "weight"):
                raise KeyError(f"Module {mname!r} not found in base model")
            A = pair["A"].float()
            B = pair["B"].float()
            delta = (B @ A) * scale
            mod.weight.data.add_(delta.to(mod.weight.dtype))
            applied += 1
    return applied


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base", default="Qwen/Qwen3-4B-Instruct-2507")
    ap.add_argument("--sft-lora", type=Path, required=True)
    ap.add_argument("--dpo-a", type=Path, required=True, help="V3 DPO LoRA (weight 1 - lam)")
    ap.add_argument("--dpo-b", type=Path, required=True, help="V4 DPO LoRA (weight lam)")
    ap.add_argument("--lam", type=float, default=0.50, help="Interpolation weight on dpo-b in [0, 1]")
    ap.add_argument("--tmp-merged", type=Path, default=Path("/tmp/qwen3_4b_v4_cal_bf16"))
    ap.add_argument("--out-nf4", type=Path, required=True)
    args = ap.parse_args()

    print(f"[soup] loading {args.base} in bf16 on CPU...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.base)
    model = AutoModelForCausalLM.from_pretrained(args.base, dtype=torch.bfloat16, low_cpu_mem_usage=True)

    n_sft = _apply_lora_dir(model, args.sft_lora, weight=1.0)
    n_a = _apply_lora_dir(model, args.dpo_a, weight=1.0 - args.lam)
    n_b = _apply_lora_dir(model, args.dpo_b, weight=args.lam)
    print(f"[soup] merged SFT({n_sft}) + {1.0 - args.lam:.2f}*V3({n_a}) + {args.lam:.2f}*V4({n_b})", flush=True)

    args.tmp_merged.mkdir(parents=True, exist_ok=True)
    model.config.use_cache = True
    model.save_pretrained(str(args.tmp_merged))
    tok.save_pretrained(str(args.tmp_merged))
    del model
    gc.collect()

    print(f"[soup] quantizing merged BF16 -> FP16-compute NF4 at {args.out_nf4}...", flush=True)
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_compute_dtype=torch.float16,
        bnb_4bit_use_double_quant=True,
    )
    qmodel = AutoModelForCausalLM.from_pretrained(
        str(args.tmp_merged), quantization_config=bnb, device_map={"": 0}
    )
    qmodel.config.use_cache = True
    args.out_nf4.mkdir(parents=True, exist_ok=True)
    qmodel.save_pretrained(str(args.out_nf4))
    tok.save_pretrained(str(args.out_nf4))
    del qmodel
    torch.cuda.empty_cache()
    print(f"[soup] DONE -> {args.out_nf4}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

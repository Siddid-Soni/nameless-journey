#!/usr/bin/env python3
"""Export an HF CausalLM checkpoint (BF16/FP16 or pre-quantized bnb NF4) to GGUF (default Q4_K_M).

Usage:
    PYTHONPATH=. .venv-ml/bin/python scripts/export_gguf.py \
        --src checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_nf4 \
        --out checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf
"""
from __future__ import annotations

import argparse
import gc
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONVERTER = REPO_ROOT / "third_party" / "llama_cpp" / "scripts" / "convert_hf_to_gguf.py"


def _find_llama_quantize() -> Path:
    candidates = [
        REPO_ROOT / "third_party" / "llama_cpp" / "llama-b13331" / "llama-quantize",
        REPO_ROOT / "third_party" / "llama_cpp" / "build" / "bin" / "llama-quantize",
        REPO_ROOT / "third_party" / "llama_cpp" / "llama-quantize",
    ]
    for p in candidates:
        if p.is_file():
            return p
    found = shutil.which("llama-quantize")
    if found:
        return Path(found)
    # Recursive fallback inside third_party/llama_cpp
    tp = REPO_ROOT / "third_party" / "llama_cpp"
    if tp.is_dir():
        for p in tp.rglob("llama-quantize"):
            if p.is_file():
                return p
    raise FileNotFoundError("llama-quantize binary not found (expected under third_party/llama_cpp/)")


def _dequantize_bnb_nf4_to_bf16(src_dir: Path, dst_dir: Path) -> None:
    """Dequantize a pre-quantized bitsandbytes NF4 safetensors checkpoint into clean BF16 HF safetensors."""
    import bitsandbytes.functional as bnb_F

    dst_dir.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Copy tokenizer / chat template / generation config files verbatim
    for fname in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
        "chat_template.jinja",
        "generation_config.json",
    ):
        src_f = src_dir / fname
        if src_f.is_file():
            shutil.copy2(src_f, dst_dir / fname)

    # Clean config.json (remove quantization_config, force bfloat16 dtype)
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    cfg.pop("quantization_config", None)
    cfg["dtype"] = "bfloat16"
    cfg["torch_dtype"] = "bfloat16"
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    st_files = sorted(src_dir.glob("*.safetensors"))
    if not st_files:
        raise FileNotFoundError(f"No .safetensors files found in {src_dir}")

    t0 = time.perf_counter()
    # Collect all tensors and group bitsandbytes metadata keys by their parent weight name.
    out_tensors: dict[str, torch.Tensor] = {}
    n_dequant = 0
    n_plain = 0

    for st_path in st_files:
        with safe_open(str(st_path), framework="pt", device="cpu") as f:
            all_keys = list(f.keys())
            meta_by_base: dict[str, dict[str, torch.Tensor]] = {}
            base_keys: list[str] = []
            for k in all_keys:
                if ".weight." in k:
                    base, suffix = k.split(".weight.", 1)
                    base_w = base + ".weight"
                    meta_by_base.setdefault(base_w, {})[suffix] = f.get_tensor(k)
                else:
                    base_keys.append(k)

            for k in base_keys:
                t = f.get_tensor(k)
                if k in meta_by_base:
                    qs_dict = meta_by_base[k]
                    qstate = bnb_F.QuantState.from_dict(qs_dict, device=device)
                    w_dq = bnb_F.dequantize_4bit(t.to(device), qstate).to(torch.bfloat16).cpu().contiguous()
                    out_tensors[k] = w_dq
                    n_dequant += 1
                else:
                    out_tensors[k] = t.to(torch.bfloat16).contiguous() if t.is_floating_point() else t.contiguous()
                    n_plain += 1

    # Save sharded (~4 GB max per shard) so peak memory stays modest and convert_hf_to_gguf reads cleanly.
    total_bytes = sum(t.numel() * t.element_size() for t in out_tensors.values())
    max_shard_bytes = 4 * 1024 * 1024 * 1024
    shards: list[dict[str, torch.Tensor]] = []
    cur: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    for k in sorted(out_tensors.keys()):
        t = out_tensors[k]
        b = t.numel() * t.element_size()
        if cur and cur_bytes + b > max_shard_bytes:
            shards.append(cur)
            cur = {}
            cur_bytes = 0
        cur[k] = t
        cur_bytes += b
    if cur:
        shards.append(cur)

    if len(shards) == 1:
        save_file(shards[0], str(dst_dir / "model.safetensors"), metadata={"format": "pt"})
    else:
        weight_map: dict[str, str] = {}
        n_shards = len(shards)
        for i, shard in enumerate(shards, 1):
            fname = f"model-{i:05d}-of-{n_shards:05d}.safetensors"
            save_file(shard, str(dst_dir / fname), metadata={"format": "pt"})
            for k in shard:
                weight_map[k] = fname
        index = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (dst_dir / "model.safetensors.index.json").write_text(json.dumps(index, indent=2) + "\n", encoding="utf-8")

    del out_tensors, shards
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    dt = time.perf_counter() - t0
    print(
        f"[export_gguf] dequantized {n_dequant} NF4 + {n_plain} plain tensors -> {dst_dir} "
        f"({total_bytes / (1024 ** 3):.2f} GB BF16 in {dt:.1f}s)",
        flush=True,
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--src", type=Path, required=True, help="Source HF checkpoint directory (BF16/FP16 or bnb NF4)")
    ap.add_argument("--out", type=Path, required=True, help="Output .gguf file path")
    ap.add_argument("--quant", default="Q4_K_M", help="GGUF quantization type (default: Q4_K_M; use f16/bf16 to skip quant)")
    ap.add_argument("--outtype", choices=("f16", "bf16"), default="f16", help="Intermediate unquantized GGUF dtype")
    ap.add_argument("--converter", type=Path, default=DEFAULT_CONVERTER, help="Path to convert_hf_to_gguf.py")
    ap.add_argument("--keep-intermediate", action="store_true", help="Keep temporary BF16/F16 intermediate files")
    args = ap.parse_args()

    src_dir = args.src.resolve()
    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    is_bnb = isinstance(cfg.get("quantization_config"), dict) and cfg["quantization_config"].get("quant_method") == "bitsandbytes"

    tmp_root = Path(tempfile.mkdtemp(prefix=".tmp_gguf_", dir=str(out_path.parent)))
    try:
        if is_bnb:
            hf_dir = tmp_root / "hf_bf16"
            _dequantize_bnb_nf4_to_bf16(src_dir, hf_dir)
        else:
            hf_dir = src_dir

        q_upper = args.quant.upper()
        if q_upper in ("F16", "BF16"):
            raw_gguf = out_path
        else:
            raw_gguf = tmp_root / f"model_{args.outtype}.gguf"

        t0 = time.perf_counter()
        conv_env = os.environ.copy()
        gguf_py = args.converter.parent / "gguf-py"
        if gguf_py.is_dir():
            conv_env["PYTHONPATH"] = f"{gguf_py}:{conv_env.get('PYTHONPATH', '')}".rstrip(":")
        cmd_conv = [
            sys.executable,
            str(args.converter),
            str(hf_dir),
            "--outfile",
            str(raw_gguf),
            "--outtype",
            args.outtype,
        ]
        print(f"[export_gguf] running: {' '.join(cmd_conv)}", flush=True)
        subprocess.run(cmd_conv, check=True, env=conv_env)
        print(
            f"[export_gguf] converted HF -> {raw_gguf.name} "
            f"({raw_gguf.stat().st_size / (1024 ** 3):.2f} GB in {time.perf_counter() - t0:.1f}s)",
            flush=True,
        )
        if is_bnb and not args.keep_intermediate:
            shutil.rmtree(hf_dir, ignore_errors=True)

        if q_upper not in ("F16", "BF16"):
            quant_bin = _find_llama_quantize()
            env = os.environ.copy()
            lib_dir = str(quant_bin.parent)
            env["LD_LIBRARY_PATH"] = f"{lib_dir}:{env.get('LD_LIBRARY_PATH', '')}".rstrip(":")
            t1 = time.perf_counter()
            cmd_q = [str(quant_bin), str(raw_gguf), str(out_path), q_upper]
            print(f"[export_gguf] running: {' '.join(cmd_q)}", flush=True)
            subprocess.run(cmd_q, check=True, env=env)
            print(
                f"[export_gguf] quantized -> {out_path} "
                f"({out_path.stat().st_size / (1024 ** 3):.2f} GB in {time.perf_counter() - t1:.1f}s)",
                flush=True,
            )
    finally:
        if args.keep_intermediate:
            print(f"[export_gguf] kept intermediate dir: {tmp_root}", flush=True)
        else:
            shutil.rmtree(tmp_root, ignore_errors=True)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""WP5 V2 bridge training (Colab L4 / T4 or CPU): System-2 ``h_t`` -> System-1 FiLM conditioning.

Stages
------
``--extract-latents``  run a saved System-2 HF checkpoint over formatted ``s2_train_*.jsonl`` rows (prompt +
                       completion), hook the FINAL decoder layer at the ``"intent"``/``"stance"`` header and cache
                       ``h_t``; each System-1 frame of ``--s1-data`` is then paired with an ``h_t`` whose decided intent
                       matches the frame's symbolic intent (staleness drawn 0-1500 ms).  Writes one ``.npz`` with
                       ``h_t, staleness_ms, obs, cond, action_chunks, chunk_mask, interrupt_label, intent_idx, stance``
                       (+ ``token_ids`` / ``span_idx`` / ``latent_idx`` for stage 3b LoRA co-tuning).
``--stage 3a``         frozen-backbone bridge alignment: frozen WP3 System 1, trainable :class:`LatentFiLMBridge`,
                       ``L = L_s1_action + lambda_align * L_symbolic_alignment + lambda_int * L_interrupt``.
``--stage 3b``         low-LR (1e-5) closed-loop joint co-tuning: bridge + System 1 unfrozen (and System-2 LoRA
                       adapters when ``--s2-ckpt`` + ``--s2-lora`` are given: ``h_t`` is then recomputed with grad).

    python scripts/train_bridge.py --extract-latents --s2-ckpt checkpoints/wp4_s2 \\
        --s2-jsonl data/s2_train_sft.jsonl --s1-data data/s1_train.npz --latents-out data/wp5_latents.npz
    python scripts/train_bridge.py --stage 3a --s1-ckpt checkpoints/wp3/gru.pt --data data/wp5_latents.npz
    python scripts/train_bridge.py --stage 3b --s1-ckpt checkpoints/wp3/gru.pt --data data/wp5_latents.npz \\
        --init-bridge checkpoints/wp5_bridge.pt
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from npc_bench.bridge import (  # noqa: E402
    LatentFiLMBridge, bridge_losses, extract_intent_hidden_state, find_decoder_layers, find_intent_span_end,
    load_bridge, save_bridge,
)
from npc_bench.obs_encoder import COND_DIM, COND_LAYOUT, INTENT_VOCAB, OBS_LAYOUT  # noqa: E402
from npc_bench.s1_models import load_checkpoint, save_checkpoint  # noqa: E402
from npc_bench.types import STANCE_KEYS  # noqa: E402

DATA_KEYS = ("h_t", "staleness_ms", "obs", "cond", "action_chunks", "chunk_mask", "interrupt_label", "intent_idx",
             "stance")
_INTENT = {n: i for i, n in enumerate(INTENT_VOCAB)}


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------
# latent extraction
# --------------------------------------------------------------------------
def _completion_labels(completion: Any) -> tuple[int, np.ndarray]:
    obj = completion
    if isinstance(completion, str):
        txt = completion.split("<|eos|>")[0]
        try:
            obj = json.loads(txt[txt.index("{"): txt.rindex("}") + 1])
        except ValueError:
            obj = {}
    intent = str(obj.get("intent", "none"))
    st = obj.get("stance") or {}
    stance = np.array([float(st.get(k, 0.0)) for k in STANCE_KEYS], dtype=np.float32)
    return _INTENT.get(intent, _INTENT["other"]), np.clip(stance, 0.0, 1.0)


def extract_latents(s2_ckpt: str, jsonl_paths: Sequence[Path], s1_data: Path, out: Path, *, device: torch.device,
                    max_rows: Optional[int] = None, max_len: int = 2048, seed: int = 0,
                    model: Any = None, tokenizer: Any = None) -> Path:
    if model is None or tokenizer is None:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        tokenizer = AutoTokenizer.from_pretrained(s2_ckpt)
        model = AutoModelForCausalLM.from_pretrained(s2_ckpt, torch_dtype=torch.bfloat16 if device.type == "cuda"
                                                     else torch.float32).to(device).eval()
    hs, intents, stances, tok_rows, spans = [], [], [], [], []
    for path in jsonl_paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            prompt = row.get("prompt")
            comp = row.get("completion")
            if prompt is None:              # raw pipeline rows: rebuild a plain prompt from the messages
                prompt = "\n".join(m["content"] for m in row["messages"] if m["role"] in ("system", "user"))
            comp_txt = comp if isinstance(comp, str) else json.dumps(comp, ensure_ascii=False)
            ids = tokenizer(prompt + comp_txt, return_tensors="pt", truncation=True, max_length=max_len)["input_ids"]
            n_prompt = len(tokenizer(prompt, truncation=True, max_length=max_len)["input_ids"])
            span = n_prompt + find_intent_span_end(tokenizer, ids[0, n_prompt:].tolist())
            h = extract_intent_hidden_state(model, tokenizer, ids.to(device), span)
            it, st = _completion_labels(comp)
            hs.append(h[0].cpu().numpy())
            intents.append(it)
            stances.append(st)
            tok_rows.append(ids[0].numpy().astype(np.int32))
            spans.append(span)
            if max_rows is not None and len(hs) >= max_rows:
                break
    if not hs:
        raise ValueError("no System-2 rows found")
    H = np.stack(hs).astype(np.float32)
    lat_int = np.asarray(intents, dtype=np.int64)
    d = np.load(s1_data)
    cond = np.asarray(d["cond"], dtype=np.float32)
    n = cond.shape[0]
    frame_int = cond[:, COND_LAYOUT["intent"]].argmax(-1)
    rng = np.random.default_rng(seed)
    by_int: dict[int, np.ndarray] = {i: np.flatnonzero(lat_int == i) for i in np.unique(lat_int)}
    pick = np.empty(n, dtype=np.int64)
    for f in range(n):
        pool = by_int.get(int(frame_int[f]))
        pick[f] = int(rng.choice(pool)) if pool is not None and len(pool) else int(rng.integers(len(H)))
    width = max(len(t) for t in tok_rows)
    tok = np.zeros((len(tok_rows), width), dtype=np.int32)
    for i, t in enumerate(tok_rows):
        tok[i, :len(t)] = t
    mask = np.asarray(d["chunk_mask"], np.float32) if "chunk_mask" in d.files else \
        np.ones(np.asarray(d["action_chunks"]).shape[:2], np.float32)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, h_t=H[pick], staleness_ms=rng.uniform(0, 1500, (n, 1)).astype(np.float32),
                        obs=np.asarray(d["obs"], np.float32), cond=cond,
                        action_chunks=np.asarray(d["action_chunks"], np.float32), chunk_mask=mask,
                        interrupt_label=np.asarray(d["interrupt_label"], np.float32),
                        intent_idx=frame_int.astype(np.int64), stance=np.stack(stances)[pick].astype(np.float32),
                        latent_idx=pick, token_ids=tok, span_idx=np.asarray(spans, np.int64))
    return out


# --------------------------------------------------------------------------
# training
# --------------------------------------------------------------------------
def load_data(path: Path, max_frames: Optional[int] = None) -> dict[str, np.ndarray]:
    d = np.load(path)
    missing = [k for k in DATA_KEYS if k not in d.files]
    if missing:
        raise KeyError(f"{path}: missing {missing} (run --extract-latents first)")
    out = {k: np.asarray(d[k]) for k in d.files}
    if max_frames is not None:
        n = min(max_frames, out["obs"].shape[0])
        out = {k: (v[:n] if v.shape[:1] == d["obs"].shape[:1] else v) for k, v in out.items()}
    return out


def s1_forward(s1: nn.Module, obs: torch.Tensor, cond: torch.Tensor, target: torch.Tensor, mask: torch.Tensor
               ) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-frame System-1 pass with the bridged cond -> (masked action loss, interrupt logit)."""
    if getattr(s1, "recurrent", False):
        chunk, logit, _ = s1.step(obs, cond, s1.initial_state(obs.shape[0], obs.device))
        m = mask.unsqueeze(-1)
        loss = (((chunk - target) ** 2) * m).sum() / (m.sum() * chunk.shape[-1]).clamp(min=1.0)
        return loss, logit
    return s1.flow_loss(obs, cond, target, mask)


def hidden_with_grad(model: nn.Module, input_ids: torch.Tensor, span_idx: torch.Tensor) -> torch.Tensor:
    """Final-layer hidden state at ``span_idx`` WITH gradients (stage 3b LoRA co-tuning)."""
    _p, layers = find_decoder_layers(model)
    cap: dict[str, torch.Tensor] = {}
    handle = layers[-1].register_forward_hook(lambda _m, _i, o: cap.__setitem__("h", o[0] if isinstance(o, tuple) else o))
    try:
        model(input_ids=input_ids, attention_mask=(input_ids != 0).long())
    finally:
        handle.remove()
    h = cap["h"]
    return h[torch.arange(h.shape[0], device=h.device), span_idx].float()


def train(args: argparse.Namespace, s1: Optional[nn.Module] = None, s2_model: Any = None) -> dict[str, Any]:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    data = load_data(args.data, args.max_frames)
    if s1 is None:
        s1, _ = load_checkpoint(args.s1_ckpt, map_location=str(device))
    s1 = s1.to(device)
    s2_dim = int(data["h_t"].shape[1])
    if args.init_bridge is not None:
        bridge, _ = load_bridge(args.init_bridge, map_location=str(device))
    else:
        bridge = LatentFiLMBridge(s2_dim=s2_dim, cond_dim=COND_DIM, width=args.width, dropout=args.dropout)
    bridge = bridge.to(device).train()
    stage = args.stage
    params: list[dict[str, Any]] = [{"params": bridge.parameters(), "lr": args.lr if stage == "3a" else args.lr_3b}]
    if stage == "3a":
        s1.eval()
        for p in s1.parameters():
            p.requires_grad_(False)
    else:
        s1.train()
        for p in s1.parameters():
            p.requires_grad_(True)
        params.append({"params": s1.parameters(), "lr": args.lr_3b})
        if s2_model is not None:
            lora = [p for n, p in s2_model.named_parameters() if "lora_" in n]
            for p in lora:
                p.requires_grad_(True)
            if lora:
                params.append({"params": lora, "lr": args.lr_3b})
    opt = torch.optim.AdamW(params, weight_decay=args.weight_decay)
    n = data["obs"].shape[0]
    rng = np.random.default_rng(args.seed)
    t = {k: torch.from_numpy(np.asarray(data[k])) for k in DATA_KEYS}
    pos = float(t["interrupt_label"].mean())
    pos_weight = torch.tensor(min(args.max_pos_weight, (1 - pos) / max(pos, 1e-6)), device=device)
    cond_sl = OBS_LAYOUT["cond"]
    hist: list[dict[str, float]] = []
    t0 = time.perf_counter()
    for step in range(args.steps):
        idx = torch.from_numpy(rng.integers(0, n, size=min(args.batch_size, n)))
        b = {k: v[idx].to(device) for k, v in t.items()}
        if s2_model is not None and stage == "3b" and "token_ids" in data:
            li = torch.from_numpy(np.asarray(data["latent_idx"])[idx.numpy()])
            ids = torch.from_numpy(np.asarray(data["token_ids"])[li.numpy()]).long().to(device)
            h_t = hidden_with_grad(s2_model, ids, torch.from_numpy(np.asarray(data["span_idx"])[li.numpy()]).to(device))
        else:
            h_t = b["h_t"].float()
        film, aux = bridge(h_t, b["staleness_ms"].float())
        obs = b["obs"].float().clone()
        obs[:, cond_sl] = film
        l_act, logit = s1_forward(s1, obs, film, b["action_chunks"].float(), b["chunk_mask"].float())
        l_int = nn.functional.binary_cross_entropy_with_logits(logit.reshape(-1), b["interrupt_label"].float(),
                                                               pos_weight=pos_weight)
        al = bridge_losses((film, aux), b["cond"].float(), b["intent_idx"], b["stance"].float())
        loss = l_act + args.lambda_align * al["align"] + args.lambda_int * l_int
        opt.zero_grad(set_to_none=True)
        loss.backward()
        nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.grad_clip)
        opt.step()
        rec = {"step": step, "loss": float(loss), "l_s1_action": float(l_act), "l_align": float(al["align"]),
               "l_interrupt": float(l_int), "cond_mse": float(al["cond_mse"])}
        hist.append(rec)
        if args.log_every and (step % args.log_every == 0 or step == args.steps - 1):
            print(f"  [{stage}] step {step:5d} loss {rec['loss']:.4f} act {rec['l_s1_action']:.4f} "
                  f"align {rec['l_align']:.4f} int {rec['l_interrupt']:.4f}", flush=True)
    metrics = {"final": hist[-1] if hist else {}, "first": hist[0] if hist else {}, "steps": args.steps,
               "elapsed_s": round(time.perf_counter() - t0, 2)}
    cfg = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    out = save_bridge(bridge, args.out, stage=stage, metrics=metrics,
                      extra={"args": cfg, "s1_ckpt": str(args.s1_ckpt), "s1_arch": getattr(s1, "arch", None),
                             "lambda_align": args.lambda_align, "lambda_int": args.lambda_int,
                             "s2_dim": s2_dim, "cond_dim": COND_DIM})
    if stage == "3b" and args.s1_out is not None:
        save_checkpoint(s1, args.s1_out, metrics=metrics, extra={"wp5_stage": "3b", "bridge": str(out)})
    return {"bridge": str(out), **metrics}


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("3a", "3b"), default="3a")
    ap.add_argument("--extract-latents", action="store_true")
    ap.add_argument("--s2-ckpt", type=str, default=None, help="saved System-2 HF checkpoint dir")
    ap.add_argument("--s2-lora", type=str, default=None, help="(3b) PEFT LoRA adapter dir to co-tune")
    ap.add_argument("--s2-jsonl", type=Path, nargs="+", default=None, help="formatted s2_train_*.jsonl")
    ap.add_argument("--s1-data", type=Path, default=ROOT / "data" / "s1_train.npz")
    ap.add_argument("--latents-out", type=Path, default=ROOT / "data" / "wp5_latents.npz")
    ap.add_argument("--max-rows", type=int, default=None)
    ap.add_argument("--s1-ckpt", type=Path, default=None)
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "wp5_latents.npz")
    ap.add_argument("--init-bridge", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "wp5_bridge.pt")
    ap.add_argument("--s1-out", type=Path, default=ROOT / "checkpoints" / "wp5_s1_cotuned.pt")
    ap.add_argument("--steps", type=int, default=3000)
    ap.add_argument("--batch-size", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-3b", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=256)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--lambda-align", type=float, default=0.5)
    ap.add_argument("--lambda-int", type=float, default=0.5)
    ap.add_argument("--max-pos-weight", type=float, default=200.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    device = pick_device(args.device)
    if args.extract_latents:
        if not args.s2_ckpt or not args.s2_jsonl:
            ap.error("--extract-latents needs --s2-ckpt and --s2-jsonl")
        out = extract_latents(args.s2_ckpt, args.s2_jsonl, args.s1_data, args.latents_out, device=device,
                              max_rows=args.max_rows, seed=args.seed)
        print(f"cached latents -> {out}")
        return 0
    if args.s1_ckpt is None:
        ap.error("--stage 3a/3b needs --s1-ckpt (a WP3 System-1 checkpoint)")
    s2_model = None
    if args.stage == "3b" and args.s2_ckpt and args.s2_lora:
        from peft import PeftModel
        from transformers import AutoModelForCausalLM
        base = AutoModelForCausalLM.from_pretrained(args.s2_ckpt).to(device)
        s2_model = PeftModel.from_pretrained(base, args.s2_lora, is_trainable=True).train()
    print(f"train_bridge stage {args.stage} on {device}: s1={args.s1_ckpt} data={args.data}")
    res = train(args, s2_model=s2_model)
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

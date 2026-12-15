#!/usr/bin/env python3
"""WP5 V2 LatentFiLMBridge training (local RTX 3070 Ti or CPU).

Stages
------
``--stage 3a``  Frozen-backbone bridge alignment:
                * Freezes ``checkpoints/wp3_v2/s1_gru_v2.pt`` (exact V1 weights).
                * Trains ONLY :class:`LatentFiLMBridge` on ``data/wp5_bridge_train.npz`` with hybrid
                  continuous + CE ``misc`` action loss + ``0.25 * align_loss`` + ``25%`` random ``has_latent``
                  dropout (cosine schedule ``1e-3 -> 1e-5``).
                * Logs step-0 V1 baseline vs. trained val action MSE, step-0 MSE, rare-``misc`` macro F1,
                  and ``align_head`` MSE / R^2 / intent accuracy / stance MAE.
``--stage 3b``  Low-LR joint Bridge + S1 co-tuning:
                * Unfreezes ``s1_gru_v2.pt`` + ``bridge_s3a.pt`` together at conservative cosine LR
                  (``2e-5 -> 2e-6``, 12 epochs) on a balanced 50/50 mix of ``data/wp5_bridge_train.npz``
                  (real ``h_t``) and ``--s1-mix-data data/s1_train.npz`` (``has_latent = 0``).
                * Re-calibrates ``interrupt_threshold`` on ``--holdout-calib data/s1_eval_holdout.npz``
                  targeting ``calm FPR < 0.1%``.
                * Saves ``checkpoints/wp5/s1_v2_bridged.pt`` and ``checkpoints/wp5/bridge_s3b.pt``.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stage", choices=("3a", "3b"), default="3a")
    ap.add_argument("--s1-ckpt", type=Path, default=ROOT / "checkpoints" / "wp3_v2" / "s1_gru_v2.pt")
    ap.add_argument("--data", type=Path, default=ROOT / "data" / "wp5_bridge_train.npz")
    ap.add_argument("--val", type=Path, default=ROOT / "data" / "wp5_bridge_val.npz")
    ap.add_argument("--s1-mix-data", type=Path, default=ROOT / "data" / "s1_train.npz")
    ap.add_argument("--holdout-calib", type=Path, default=ROOT / "data" / "s1_eval_holdout.npz")
    ap.add_argument("--init-bridge", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "wp5" / "bridge_s3a.pt")
    ap.add_argument("--s1-out", type=Path, default=ROOT / "checkpoints" / "wp5" / "s1_v2_bridged.pt")
    ap.add_argument("--epochs", type=int, default=None, help="epoch-based recurrent-window training (WP5 default: 25 for 3a, 12 for 3b)")
    ap.add_argument("--steps", type=int, default=3000, help="legacy step-based mode when --epochs is omitted")
    ap.add_argument("--seq-len", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--lr-min", type=float, default=1e-5)
    ap.add_argument("--lr-3b", type=float, default=2e-5)
    ap.add_argument("--lr-3b-min", type=float, default=2e-6)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--width", type=int, default=128)
    ap.add_argument("--mix-dim", type=int, default=96)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--latent-dropout", type=float, default=0.25)
    ap.add_argument("--lambda-align", type=float, default=0.25)
    ap.add_argument("--lambda-int", type=float, default=0.15)
    ap.add_argument("--max-pos-weight", type=float, default=200.0)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--max-frames", type=int, default=None)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--export-bridged-onnx", type=Path, default=None,
                    help="also export the final System 1 (frozen s1_gru_v2 in 3a, co-tuned S1 in 3b) as a 4-input "
                         "bridged ONNX graph (obs, cond, state, film_deltas) for BridgedSystem1Wrapper(backend='onnx')")
    return ap


if __name__ == "__main__" and any(a in ("-h", "--help") for a in sys.argv[1:]):
    build_parser().parse_args()  # prints --help and exits before the torch stack is imported

import torch  # noqa: E402
from torch import nn  # noqa: E402

from npc_bench.bridge import (  # noqa: E402
    LatentFiLMBridge,
    bridge_losses,
    extract_intent_hidden_state,
    find_decoder_layers,
    find_intent_span_end,
    load_bridge,
    save_bridge,
)
from npc_bench.obs_encoder import COND_DIM, COND_LAYOUT, INTENT_VOCAB, OBS_LAYOUT  # noqa: E402
from npc_bench.s1_models import load_checkpoint, save_checkpoint  # noqa: E402
from npc_bench.types import STANCE_KEYS  # noqa: E402

import train_s1  # noqa: E402

_INTENT = {n: i for i, n in enumerate(INTENT_VOCAB)}
CONT_DIMS: tuple[int, ...] = (0, 1, 2, 3, 12, 13)


def pick_device(name: str) -> torch.device:
    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)


# --------------------------------------------------------------------------
# Data loading (supports both compact h_bank+h_idx and dense h_t)
# --------------------------------------------------------------------------
def load_bridge_npz(path: Path, max_frames: Optional[int] = None) -> dict[str, np.ndarray]:
    d = np.load(path)
    out = {k: np.asarray(d[k]) for k in d.files}
    n_tot = int(out["obs"].shape[0])
    if max_frames is not None and max_frames < n_tot:
        n = int(max_frames)
        out = {k: (v[:n] if v.shape[:1] == (n_tot,) else v) for k, v in out.items()}
    if "has_latent" not in out:
        if "h_idx" in out:
            out["has_latent"] = (out["h_idx"] >= 0).astype(np.float32)
        else:
            out["has_latent"] = np.ones(out["obs"].shape[0], dtype=np.float32)
    if "intent_idx" not in out:
        out["intent_idx"] = out["cond"][:, COND_LAYOUT["intent"]].argmax(axis=-1).astype(np.int64)
    if "stance" not in out:
        out["stance"] = out["cond"][:, COND_LAYOUT["stance"]].astype(np.float32)
    return out


def _s2_dim_of(data: dict[str, np.ndarray]) -> int:
    if "h_bank" in data:
        return int(data["h_bank"].shape[1])
    return int(data["h_t"].shape[1])


def _gather_h(data: dict[str, np.ndarray], idx_np: np.ndarray, device: torch.device,
              h_bank_t: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Gather ``h_t`` matching ``idx_np`` (arbitrary shape -> ``(*idx_np.shape, s2_dim)`` float32)."""
    if "h_bank" in data:
        h_idx = data["h_idx"][idx_np]
        valid = h_idx >= 0
        safe_idx = np.where(valid, h_idx, 0)
        if h_bank_t is not None:
            h = h_bank_t[torch.from_numpy(safe_idx).long().to(device)]
        else:
            h = torch.from_numpy(data["h_bank"][safe_idx].astype(np.float32)).to(device)
        mask = torch.from_numpy(valid.astype(np.float32)).to(device).unsqueeze(-1)
        return h * mask
    return torch.from_numpy(data["h_t"][idx_np].astype(np.float32)).to(device)


def _window_batch(
    data: dict[str, np.ndarray],
    starts: np.ndarray,
    seq_len: int,
    device: torch.device,
    h_bank_t: Optional[torch.Tensor] = None,
    has_latent_override: Optional[float] = None,
    s2_dim: Optional[int] = None,
) -> dict[str, torch.Tensor]:
    """``(B, T)`` recurrent windows.  ``s2_dim`` is the bridge's backbone width (1024 / 2048 / 2560): it sizes the
    all-zero ``h_t`` of ``has_latent_override`` batches (e.g. the Stage-3b ``s1_train.npz`` mix, which has no
    ``h_bank``) and is checked against gathered real ``h_t`` so mixed batches always concatenate."""
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)  # (B, T)
    b: dict[str, torch.Tensor] = {
        "obs": torch.from_numpy(data["obs"][idx].astype(np.float32)).to(device),
        "cond": torch.from_numpy(data["cond"][idx].astype(np.float32)).to(device),
        "action_chunks": torch.from_numpy(data["action_chunks"][idx].astype(np.float32)).to(device),
        "chunk_mask": torch.from_numpy(data["chunk_mask"][idx].astype(np.float32)).to(device),
        "interrupt_label": torch.from_numpy(data["interrupt_label"][idx].astype(np.float32)).to(device),
        "staleness_ms": torch.from_numpy(
            data["staleness_ms"][idx].astype(np.float32) if "staleness_ms" in data
            else np.zeros(idx.shape, dtype=np.float32)
        ).to(device),
    }
    if has_latent_override is not None:
        B, T = idx.shape
        if s2_dim is None:
            s2_dim = _s2_dim_of(data) if ("h_bank" in data or "h_t" in data) else 1024
        b["h_t"] = torch.zeros((B, T, int(s2_dim)), dtype=torch.float32, device=device)
        b["has_latent"] = torch.full((B, T), float(has_latent_override), dtype=torch.float32, device=device)
        b["intent_idx"] = torch.from_numpy(data["cond"][idx][..., COND_LAYOUT["intent"]].argmax(-1).astype(np.int64)).to(device)
        b["stance"] = torch.from_numpy(data["cond"][idx][..., COND_LAYOUT["stance"]].astype(np.float32)).to(device)
    else:
        b["h_t"] = _gather_h(data, idx, device, h_bank_t=h_bank_t)
        if s2_dim is not None and int(b["h_t"].shape[-1]) != int(s2_dim):
            raise ValueError(f"h_t width {int(b['h_t'].shape[-1])} != s2_dim {int(s2_dim)}")
        b["has_latent"] = torch.from_numpy(data["has_latent"][idx].astype(np.float32)).to(device)
        b["intent_idx"] = torch.from_numpy(data["intent_idx"][idx].astype(np.int64)).to(device)
        b["stance"] = torch.from_numpy(data["stance"][idx].astype(np.float32)).to(device)
    return b


# --------------------------------------------------------------------------
# Hybrid continuous + CE misc loss (exact match to WP3.5 s1_gru_v2.pt)
# --------------------------------------------------------------------------
def _bridge_window_forward(
    s1: nn.Module,
    bridge: LatentFiLMBridge,
    b: dict[str, torch.Tensor],
    *,
    pos_weight: torch.Tensor,
    misc_class_weights: Optional[torch.Tensor],
    misc_loss: str = "ce",
    misc_ce_weight: float = 0.25,
    lambda_align: float = 0.25,
    lambda_int: float = 0.15,
    latent_dropout: float = 0.0,
    weighted: bool = True,
) -> tuple[torch.Tensor, dict[str, Any]]:
    B, T = b["obs"].shape[:2]
    dev = b["obs"].device
    dt = b["obs"].dtype

    has_lat = b["has_latent"]
    if latent_dropout > 0.0 and bridge.training:
        keep = (torch.rand_like(has_lat) >= latent_dropout).to(has_lat.dtype)
        has_lat_eff = has_lat * keep
    else:
        has_lat_eff = has_lat

    # Vectorize bridge forward across all (B*T) frames at once!
    h_flat = b["h_t"].reshape(B * T, -1)
    st_flat = b["staleness_ms"].reshape(B * T)
    m_flat = has_lat_eff.reshape(B * T)
    (dg_in, db_in, dg_out, db_out), aux = bridge.forward_deltas(h_flat, st_flat, m_flat)
    H = dg_in.shape[-1]
    dg_in = dg_in.reshape(B, T, H)
    db_in = db_in.reshape(B, T, H)
    dg_out = dg_out.reshape(B, T, H)
    db_out = db_out.reshape(B, T, H)

    # Recurrent GRU rollout across T steps with additive FiLM deltas
    h_state = s1.initial_state(B, dev)
    chunks, logits = [], []
    for t in range(T):
        c, lg, h_state = s1.step(
            b["obs"][:, t],
            b["cond"][:, t],
            h_state,
            film_deltas=(dg_in[:, t], db_in[:, t], dg_out[:, t], db_out[:, t]),
        )
        chunks.append(c)
        logits.append(lg)
    chunk = torch.stack(chunks, dim=1)   # (B, T, K, D)
    logit = torch.stack(logits, dim=1)   # (B, T)

    mask = b["chunk_mask"].unsqueeze(-1)
    tgt = b["action_chunks"]
    K = chunk.shape[-2]
    if misc_loss == "ce" and chunk.shape[-1] >= 12:
        cont_idx = [i for i in CONT_DIMS if i < chunk.shape[-1]]
        c_pred = chunk[..., cont_idx]
        c_tgt = tgt[..., cont_idx]
        if weighted:
            k = torch.arange(K, device=dev, dtype=dt)
            hw = torch.exp(-0.08 * k)
            hw[0] = hw[0] * 1.5
            hw = hw / hw.mean()
            dw = torch.tensor([2.5 if i < 4 else 1.0 for i in cont_idx], device=dev, dtype=dt)
            w_cont = hw.view(1, 1, K, 1) * dw.view(1, 1, 1, -1)
            cont_loss = (((c_pred - c_tgt) ** 2) * w_cont * mask).sum() / (w_cont * mask).sum().clamp(min=1.0)
            vel_l1 = (chunk[:, :, 0, :2] - tgt[:, :, 0, :2]).abs().mean()
            cont_loss = cont_loss + 0.10 * vel_l1
            hw_m = torch.exp(-0.15 * k)
            hw_m[0] = 3.0
            hw_m = hw_m / hw_m.mean()
            hw_m = hw_m.view(1, 1, K)
        else:
            cont_loss = (((c_pred - c_tgt) ** 2) * mask).sum() / (mask.sum() * len(cont_idx)).clamp(min=1.0)
            hw_m = torch.ones((1, 1, K), device=dev, dtype=dt)
        misc_logits = chunk[..., 4:12].reshape(-1, 8)
        misc_tgt = tgt[..., 4:12].argmax(dim=-1).reshape(-1)
        cls_w = misc_class_weights if weighted else None
        ce_all = nn.functional.cross_entropy(misc_logits, misc_tgt, weight=cls_w, reduction="none").reshape(B, T, K)
        ce_term = (ce_all * hw_m * b["chunk_mask"]).sum() / (hw_m * b["chunk_mask"]).sum().clamp(min=1.0)
        act_loss = cont_loss + misc_ce_weight * ce_term
    else:
        act_loss = (((chunk - tgt) ** 2) * mask).sum() / (mask.sum() * chunk.shape[-1]).clamp(min=1.0)

    l_int = nn.functional.binary_cross_entropy_with_logits(logit, b["interrupt_label"], pos_weight=pos_weight)
    # Alignment loss uses the TRUE un-dropped has_latent mask so align_head learns from every real h_t
    al = bridge_losses(
        (aux["align_pred"], aux),
        b["cond"].reshape(B * T, -1),
        b["intent_idx"].reshape(B * T),
        b["stance"].reshape(B * T, -1),
        has_latent=b["has_latent"].reshape(B * T),
    )
    delta_reg = (dg_in.pow(2).mean() + db_in.pow(2).mean() + dg_out.pow(2).mean() + db_out.pow(2).mean()) * 0.25
    total = act_loss + lambda_align * al["align"] + lambda_int * l_int + 1e-3 * delta_reg
    return total, {
        "chunk": chunk,
        "logit": logit,
        "act_loss": act_loss,
        "align_loss": al["align"],
        "cond_mse": al["cond_mse"],
        "l_int": l_int,
        "aux": aux,
    }


@torch.no_grad()
def evaluate_bridge(
    s1: nn.Module,
    bridge: LatentFiLMBridge,
    data: dict[str, np.ndarray],
    starts: np.ndarray,
    seq_len: int,
    batch_size: int,
    device: torch.device,
    *,
    pos_weight: torch.Tensor,
    misc_loss: str = "ce",
    max_windows: int = 4096,
    force_zero_latent: bool = False,
) -> dict[str, Any]:
    s1.eval()
    bridge.eval()
    h_bank_t = torch.from_numpy(data["h_bank"].astype(np.float32)).to(device) if "h_bank" in data else None
    if len(starts) > max_windows:
        starts = starts[np.linspace(0, len(starts) - 1, max_windows).astype(np.int64)]

    se = se1 = n = n1 = 0.0
    se_lat = n_lat = 0.0
    misc_preds, misc_trues = [], []
    al_preds, al_trues = [], []
    int_correct = int_total = 0
    stance_ae = 0.0
    stance_n = 0

    for i in range(0, len(starts), batch_size):
        b = _window_batch(data, starts[i:i + batch_size], seq_len, device, h_bank_t=h_bank_t,
                          s2_dim=int(bridge.s2_dim))
        if force_zero_latent:
            b["has_latent"] = torch.zeros_like(b["has_latent"])
        _loss, out = _bridge_window_forward(
            s1, bridge, b, pos_weight=pos_weight, misc_class_weights=None,
            misc_loss=misc_loss, latent_dropout=0.0, weighted=False,
        )
        pred = out["chunk"]
        if misc_loss == "ce" and pred.shape[-1] >= 12:
            pred_eval = pred.clone()
            pred_eval[..., 4:12] = torch.softmax(pred[..., 4:12], dim=-1)
        else:
            pred_eval = pred
        m = b["chunk_mask"].unsqueeze(-1)
        d = (pred_eval - b["action_chunks"]) * m
        se += float((d ** 2).sum())
        n += float(m.sum()) * d.shape[-1]
        se1 += float((d[:, :, 0] ** 2).sum())
        n1 += float(m[:, :, 0].sum()) * d.shape[-1]

        # Action MSE strictly on active has_latent==1 frames (measures true bridge gain!)
        lm = (b["has_latent"] > 0.5).unsqueeze(-1).unsqueeze(-1).float() * m
        if float(lm.sum()) > 0:
            se_lat += float((((pred_eval - b["action_chunks"]) * lm) ** 2).sum())
            n_lat += float(lm.sum()) * d.shape[-1]

        misc_preds.append(pred[:, :, 0, 4:12].argmax(dim=-1).reshape(-1).cpu().numpy())
        misc_trues.append(b["action_chunks"][:, :, 0, 4:12].argmax(dim=-1).reshape(-1).cpu().numpy())

        # Alignment head metrics on active has_latent==1 frames
        B, T = b["obs"].shape[:2]
        am = b["has_latent"].reshape(B * T) > 0.5
        if bool(am.any()):
            ap = out["aux"]["align_pred"][am]
            at = b["cond"].reshape(B * T, -1)[am]
            al_preds.append(ap.cpu().numpy())
            al_trues.append(at.cpu().numpy())
            int_pred = out["aux"]["intent_logits"][am].argmax(dim=-1)
            int_true = b["intent_idx"].reshape(B * T)[am]
            int_correct += int((int_pred == int_true).sum().item())
            int_total += int(int_true.numel())
            st_pred = out["aux"]["stance_pred"][am]
            st_true = b["stance"].reshape(B * T, -1)[am]
            stance_ae += float((st_pred - st_true).abs().sum().item())
            stance_n += int(st_true.numel())

    mm = train_s1.misc_class_metrics(np.concatenate(misc_preds), np.concatenate(misc_trues)) if misc_preds else {
        "macro_f1": 0.0, "rare_macro_f1": 0.0, "per_class": {}
    }
    align_mse = align_r2 = 0.0
    if al_preds:
        P = np.concatenate(al_preds, axis=0)
        Y = np.concatenate(al_trues, axis=0)
        align_mse = float(np.mean((P - Y) ** 2))
        var_y = float(np.var(Y))
        align_r2 = float(1.0 - align_mse / max(var_y, 1e-8))
    return {
        "action_mse": se / max(n, 1.0),
        "active_latent_action_mse": se_lat / max(n_lat, 1.0),
        "step0_mse": se1 / max(n1, 1.0),
        "misc_macro_f1": mm["macro_f1"],
        "misc_rare_f1": mm["rare_macro_f1"],
        "align_mse": align_mse,
        "align_r2": align_r2,
        "align_intent_acc": int_correct / max(1, int_total),
        "align_stance_mae": stance_ae / max(1, stance_n),
        "windows": int(len(starts)),
    }


# --------------------------------------------------------------------------
# Main training routine (supports both WP5 epoch training & legacy step smoke test)
# --------------------------------------------------------------------------
def _maybe_export_bridged_onnx(args: argparse.Namespace, s1: nn.Module, res: dict[str, Any]) -> None:
    """``--export-bridged-onnx``: export the final System 1 as a 4-input bridged ONNX graph."""
    out = getattr(args, "export_bridged_onnx", None)
    if out is None:
        return
    if getattr(s1, "arch", None) != "gru":
        print(f"  [export] skipped: bridged ONNX needs a GRU System 1 (got {getattr(s1, 'arch', None)!r})", flush=True)
        return
    from npc_bench.s1_models import export_bridged_gru_onnx
    path = export_bridged_gru_onnx(s1, out)
    res["bridged_onnx"] = str(path)
    print(f"  [export] bridged ONNX -> {path}", flush=True)


def train(args: argparse.Namespace, s1: Optional[nn.Module] = None, s2_model: Any = None) -> dict[str, Any]:
    device = pick_device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    data = load_bridge_npz(args.data, args.max_frames)
    s1_payload: dict[str, Any] = {}
    if s1 is None:
        s1, s1_payload = load_checkpoint(args.s1_ckpt, map_location=str(device))
    s1 = s1.to(device)
    misc_loss = str(s1_payload.get("extra", {}).get("misc_loss", "ce")) if s1_payload else "mse"
    s2_dim = _s2_dim_of(data)
    s1_hidden = int(getattr(s1, "hidden", 192))

    if args.init_bridge is not None:
        bridge, _ = load_bridge(args.init_bridge, map_location=str(device))
        if int(bridge.s2_dim) != s2_dim:
            raise ValueError(f"--init-bridge s2_dim {bridge.s2_dim} != data h_t width {s2_dim} "
                             "(collect and train with the same System-2 backbone)")
    else:
        bridge = LatentFiLMBridge(
            s2_dim=s2_dim,
            cond_dim=COND_DIM,
            s1_hidden=s1_hidden,
            bottleneck=args.width,
            mix_dim=args.mix_dim,
            dropout=args.dropout,
        )
    bridge = bridge.to(device)

    stage = args.stage
    use_windows = ("episode_ids" in data and "npc_ids" in data and args.epochs is not None and args.epochs > 0)

    # Legacy step-based path (used by unit test test_stage3a_two_steps_and_bridged_wrapper)
    if not use_windows:
        bridge.train()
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
        opt = torch.optim.AdamW(params, weight_decay=args.weight_decay)
        n = data["obs"].shape[0]
        rng = np.random.default_rng(args.seed)
        pos = float(data["interrupt_label"].mean())
        pos_weight = torch.tensor(min(args.max_pos_weight, (1 - pos) / max(pos, 1e-6)), device=device)
        h_bank_t = torch.from_numpy(data["h_bank"].astype(np.float32)).to(device) if "h_bank" in data else None
        hist: list[dict[str, float]] = []
        t0 = time.perf_counter()
        for step in range(args.steps):
            idx = rng.integers(0, n, size=min(args.batch_size, n))
            b = {
                "obs": torch.from_numpy(data["obs"][idx].astype(np.float32)).unsqueeze(1).to(device),
                "cond": torch.from_numpy(data["cond"][idx].astype(np.float32)).unsqueeze(1).to(device),
                "action_chunks": torch.from_numpy(data["action_chunks"][idx].astype(np.float32)).unsqueeze(1).to(device),
                "chunk_mask": torch.from_numpy(data["chunk_mask"][idx].astype(np.float32)).unsqueeze(1).to(device),
                "interrupt_label": torch.from_numpy(data["interrupt_label"][idx].astype(np.float32)).unsqueeze(1).to(device),
                "staleness_ms": torch.from_numpy(data["staleness_ms"][idx].astype(np.float32)).reshape(-1, 1).to(device),
                "has_latent": torch.from_numpy(data["has_latent"][idx].astype(np.float32)).unsqueeze(1).to(device),
                "intent_idx": torch.from_numpy(data["intent_idx"][idx].astype(np.int64)).unsqueeze(1).to(device),
                "stance": torch.from_numpy(data["stance"][idx].astype(np.float32)).unsqueeze(1).to(device),
                "h_t": _gather_h(data, idx, device, h_bank_t=h_bank_t).unsqueeze(1),
            }
            loss, out = _bridge_window_forward(
                s1, bridge, b, pos_weight=pos_weight, misc_class_weights=None,
                misc_loss=misc_loss, lambda_align=args.lambda_align, lambda_int=args.lambda_int,
                latent_dropout=0.0, weighted=False,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.grad_clip)
            opt.step()
            rec = {"step": step, "loss": float(loss), "l_s1_action": float(out["act_loss"]),
                   "l_align": float(out["align_loss"]), "l_interrupt": float(out["l_int"]),
                   "cond_mse": float(out["cond_mse"])}
            hist.append(rec)
        metrics = {"final": hist[-1] if hist else {}, "first": hist[0] if hist else {}, "steps": args.steps,
                   "elapsed_s": round(time.perf_counter() - t0, 2)}
        out_p = save_bridge(bridge, args.out, stage=stage, metrics=metrics,
                            extra={"s1_ckpt": str(args.s1_ckpt), "s2_dim": s2_dim, "cond_dim": COND_DIM})
        res_legacy: dict[str, Any] = {"bridge": str(out_p), **metrics}
        _maybe_export_bridged_onnx(args, s1, res_legacy)
        return res_legacy

    # ----------------------------------------------------------------------
    # Full WP5 Recurrent-Window Training (Stage 3a / Stage 3b)
    # ----------------------------------------------------------------------
    val_data = load_bridge_npz(args.val) if args.val is not None and args.val.exists() else data
    seq_len = int(args.seq_len)
    tr_starts = train_s1.make_windows(data["episode_ids"], data["npc_ids"], seq_len)
    va_starts = train_s1.make_windows(val_data["episode_ids"], val_data["npc_ids"], seq_len)
    h_bank_t = torch.from_numpy(data["h_bank"].astype(np.float32)).to(device) if "h_bank" in data else None

    # Optional Stage 3b S1 baseline data mix (has_latent=0)
    mix_data: Optional[dict[str, np.ndarray]] = None
    mix_starts: Optional[np.ndarray] = None
    if stage == "3b" and args.s1_mix_data is not None and args.s1_mix_data.exists():
        mix_data = train_s1.load_npz(args.s1_mix_data)
        mix_starts = train_s1.make_windows(mix_data["episode_ids"], mix_data["npc_ids"], seq_len)
        mix_starts = train_s1._oversample_rare_windows(mix_data, mix_starts, seq_len)
        print(f"  [3b] Loaded S1 mix dataset {args.s1_mix_data}: {len(mix_starts)} oversampled windows", flush=True)

    # Oversample rare reflexes moderately in bridge train data (keep general trajectory distribution intact)
    tr_starts_os = tr_starts
    pos = float(data["interrupt_label"].mean())
    pos_weight = torch.tensor(min(args.max_pos_weight, (1.0 - pos) / max(pos, 1e-6)), device=device)
    misc_cls_w = (torch.from_numpy(train_s1.compute_misc_class_weights(data)).to(device=device, dtype=torch.float32)
                  if misc_loss == "ce" else None)

    # Record exact Step-0 V1 baseline before any gradient update!
    v1_step0 = evaluate_bridge(s1, bridge, val_data, va_starts, seq_len, args.batch_size, device,
                               pos_weight=pos_weight, misc_loss=misc_loss)
    print(f"  [{stage}] Step-0 (V1 baseline) val: act_mse={v1_step0['action_mse']:.6f} "
          f"lat_mse={v1_step0['active_latent_action_mse']:.6f} step0_mse={v1_step0['step0_mse']:.6f} "
          f"rare_f1={v1_step0['misc_rare_f1']:.4f} align_r2={v1_step0['align_r2']:.4f}", flush=True)

    if stage == "3a":
        s1.eval()
        for p in s1.parameters():
            p.requires_grad_(False)
        lr_init, lr_min = float(args.lr), float(args.lr_min)
        param_groups: list[dict[str, Any]] = [{"params": list(bridge.parameters()), "lr": lr_init}]
    else:
        for p in s1.parameters():
            p.requires_grad_(True)
        for p in bridge.parameters():
            p.requires_grad_(True)
        lr_init, lr_min = float(args.lr_3b), float(args.lr_3b_min)
        param_groups = [
            {"params": list(bridge.parameters()), "lr": lr_init},
            {"params": list(s1.parameters()), "lr": lr_init},
        ]

    opt = torch.optim.AdamW(param_groups, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(tr_starts_os) / args.batch_size))
    total_steps = args.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, total_steps), eta_min=lr_min)
    rng = np.random.default_rng(args.seed)

    best_score = float("inf")
    best_bridge_sd = copy.deepcopy(bridge.state_dict())
    best_s1_sd = copy.deepcopy(s1.state_dict()) if stage == "3b" else None
    best_val = dict(v1_step0)
    history: list[dict[str, Any]] = []
    t0 = time.perf_counter()

    for ep in range(1, args.epochs + 1):
        bridge.train()
        if stage == "3b":
            s1.train()
        perm = rng.permutation(len(tr_starts_os))
        ep_loss = ep_act = ep_al = 0.0
        n_steps = 0
        for i in range(0, len(perm), args.batch_size):
            st_b = tr_starts_os[perm[i:i + args.batch_size]]
            if len(st_b) < 4:
                continue
            if stage == "3b" and mix_data is not None and mix_starts is not None:
                # 50/50 balanced batch: half real-h_t bridge windows, half S1 train windows (has_latent=0)
                half = max(2, len(st_b) // 2)
                b_br = _window_batch(data, st_b[:half], seq_len, device, h_bank_t=h_bank_t, s2_dim=s2_dim)
                m_idx = mix_starts[rng.integers(0, len(mix_starts), size=half)]
                b_s1 = _window_batch(mix_data, m_idx, seq_len, device, has_latent_override=0.0, s2_dim=s2_dim)
                b = {k: torch.cat([b_br[k], b_s1[k]], dim=0) for k in b_br}
            else:
                b = _window_batch(data, st_b, seq_len, device, h_bank_t=h_bank_t, s2_dim=s2_dim)

            loss, out = _bridge_window_forward(
                s1, bridge, b,
                pos_weight=pos_weight,
                misc_class_weights=misc_cls_w,
                misc_loss=misc_loss,
                misc_ce_weight=0.25,
                lambda_align=args.lambda_align,
                lambda_int=args.lambda_int,
                latent_dropout=args.latent_dropout,
                weighted=True,
            )
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_([p for g in opt.param_groups for p in g["params"]], args.grad_clip)
            opt.step()
            sched.step()
            ep_loss += float(loss.detach())
            ep_act += float(out["act_loss"].detach())
            ep_al += float(out["align_loss"].detach())
            n_steps += 1

        val = evaluate_bridge(s1, bridge, val_data, va_starts, seq_len, args.batch_size, device,
                              pos_weight=pos_weight, misc_loss=misc_loss)
        # Select checkpoint by active-latent action MSE (with slight tie-breaker on full action MSE)
        score = 0.7 * val["active_latent_action_mse"] + 0.3 * val["action_mse"]
        if score < best_score:
            best_score = score
            best_bridge_sd = copy.deepcopy(bridge.state_dict())
            if stage == "3b":
                best_s1_sd = copy.deepcopy(s1.state_dict())
            best_val = dict(val)

        rec = {
            "epoch": ep,
            "lr": float(opt.param_groups[0]["lr"]),
            "train_loss": ep_loss / max(1, n_steps),
            "train_act": ep_act / max(1, n_steps),
            "train_align": ep_al / max(1, n_steps),
            **{f"val_{k}": v for k, v in val.items()},
        }
        history.append(rec)
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"  [{stage}] ep {ep:2d}/{args.epochs} lr={rec['lr']:.2e} "
                f"tr_loss={rec['train_loss']:.4f} | val act_mse={val['action_mse']:.6f} "
                f"lat_mse={val['active_latent_action_mse']:.6f} step0={val['step0_mse']:.6f} "
                f"rare_f1={val['misc_rare_f1']:.4f} align_r2={val['align_r2']:.4f} "
                f"int_acc={val['align_intent_acc']*100:.1f}% st_mae={val['align_stance_mae']:.4f}",
                flush=True,
            )

    bridge.load_state_dict(best_bridge_sd)
    if stage == "3b" and best_s1_sd is not None:
        s1.load_state_dict(best_s1_sd)

    # Verify Tier-2 fallback (has_latent=0) after training
    t2_val = evaluate_bridge(s1, bridge, val_data, va_starts, seq_len, args.batch_size, device,
                             pos_weight=pos_weight, misc_loss=misc_loss, force_zero_latent=True)

    # Stage 3b: re-calibrate interrupt_threshold on s1_eval_holdout.npz (calm FPR < 0.1%)
    calib_info: Optional[dict[str, Any]] = None
    calibrated_thr = float(s1_payload.get("extra", {}).get("interrupt_threshold", 0.96))
    if stage == "3b" and args.holdout_calib is not None and args.holdout_calib.exists():
        hd = train_s1.load_npz(args.holdout_calib)
        h_starts = train_s1.make_windows(hd["episode_ids"], hd["npc_ids"], seq_len)
        calib_info = train_s1.calibrate_interrupt_threshold(
            s1, hd, h_starts, seq_len, args.batch_size, device, max_fpr=0.001,
        )
        calibrated_thr = float(calib_info["calibrated_threshold"])
        print(
            f"  [3b] Re-calibrated interrupt_threshold={calibrated_thr:.3f} "
            f"(calm FPR={calib_info['calibrated_fpr']*100:.4f}%, F1={calib_info['calibrated_f1']:.4f}, "
            f"AUROC={calib_info.get('full_val_auroc')})",
            flush=True,
        )

    metrics = {
        "stage": stage,
        "bridge_params": bridge.count_params(),
        "v1_step0_val": v1_step0,
        "best_val": best_val,
        "tier2_fallback_val": t2_val,
        "calibration": calib_info,
        "epochs": args.epochs,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "history": history,
    }
    out_p = save_bridge(
        bridge, args.out, stage=stage, metrics=metrics,
        extra={
            "s1_ckpt": str(args.s1_ckpt),
            "s1_arch": getattr(s1, "arch", "gru"),
            "s2_dim": s2_dim,
            "cond_dim": COND_DIM,
            "s1_hidden": s1_hidden,
            "lambda_align": args.lambda_align,
            "lambda_int": args.lambda_int,
            "latent_dropout": args.latent_dropout,
        },
    )
    res_out: dict[str, Any] = {"bridge": str(out_p), "metrics": {k: v for k, v in metrics.items() if k != "history"}}
    if stage == "3b" and args.s1_out is not None:
        s1_extra = dict(s1_payload.get("extra", {}))
        s1_extra.update({
            "wp5_stage": "3b",
            "bridge": str(out_p),
            "misc_loss": misc_loss,
            "interrupt_threshold": calibrated_thr,
        })
        s1_metrics = dict(s1_payload.get("metrics", {}))
        s1_metrics["calibrated_threshold"] = calibrated_thr
        if calib_info is not None:
            s1_metrics["wp5_calibration"] = calib_info
        save_checkpoint(s1, args.s1_out, metrics=s1_metrics, extra=s1_extra)
        res_out["s1_out"] = str(args.s1_out)

    _maybe_export_bridged_onnx(args, s1, res_out)
    summary_path = Path(args.out).with_suffix(".summary.json")
    summary_path.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    return res_out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = build_parser()
    args = ap.parse_args(argv)
    if args.epochs is None:
        args.epochs = 25 if args.stage == "3a" else 12
    print(f"=== train_bridge stage {args.stage} | s1={args.s1_ckpt} data={args.data} epochs={args.epochs} ===", flush=True)
    res = train(args)
    print(json.dumps(res, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

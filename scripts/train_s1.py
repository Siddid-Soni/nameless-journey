#!/usr/bin/env python3
"""WP3 System-1 training: GRU+FiLM vs CfC+ACT+FiLM vs Flow-Matching+ACT+FiLM (Colab-T4 ready).

    python scripts/train_s1.py --train data/s1_train.npz --val data/s1_eval_holdout.npz \
        --arch all --epochs 30 --batch-size 512 --out-dir checkpoints/wp3 --export-onnx

Data: the WP2 ``.npz`` (``obs``, ``cond``, ``action_chunks``, ``chunk_mask``, ``interrupt_label``,
``episode_ids``, ``npc_ids``).  Frames are cut into contiguous per-(episode, NPC) windows of
``--seq-len`` ticks; recurrent models are unrolled (BPTT) over each window from a zero state, the
stateless flow model sees the same frames flattened.  Normalisation statistics come from the train
split only.  Loss = masked chunk MSE (flow: conditional flow-matching velocity MSE) + ``--bce-weight`` x
``BCEWithLogits(pos_weight = #neg / #pos)`` on ``interrupt_label``.  AdamW + cosine LR + grad clipping;
the best checkpoint per arch (lowest val action MSE + interrupt term) is kept; ``--export-onnx`` exports
the winner's single-step forward with ``torch.onnx.export``.
"""
from __future__ import annotations

import argparse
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

try:
    import torch
    from torch import nn
    HAS_TORCH = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_TORCH = False

KEYS = ("obs", "cond", "action_chunks", "chunk_mask", "interrupt_label", "episode_ids", "npc_ids")


# --------------------------------------------------------------------------
# Data (pure numpy)
# --------------------------------------------------------------------------
def load_npz(path: str | Path, max_frames: Optional[int] = None) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    missing = [k for k in KEYS if k not in d.files and k != "chunk_mask"]
    if missing:
        raise KeyError(f"{path}: missing arrays {missing}")
    out = {k: np.asarray(d[k]) for k in KEYS if k in d.files}
    if "chunk_mask" not in out:
        out["chunk_mask"] = np.ones(out["action_chunks"].shape[:2], dtype=np.float32)
    if max_frames is not None and out["obs"].shape[0] > max_frames:
        out = {k: v[:max_frames] for k, v in out.items()}
    return out


def make_windows(episode_ids: np.ndarray, npc_ids: np.ndarray, seq_len: int) -> np.ndarray:
    """Start indices of non-overlapping ``seq_len`` windows inside contiguous (episode, npc) runs."""
    key = episode_ids.astype(np.int64) * 1_000_003 + npc_ids.astype(np.int64)
    breaks = np.flatnonzero(np.diff(key) != 0) + 1
    starts = np.concatenate([[0], breaks])
    ends = np.concatenate([breaks, [key.shape[0]]])
    out = [np.arange(s, e - seq_len + 1, seq_len) for s, e in zip(starts, ends) if e - s >= seq_len]
    return np.concatenate(out).astype(np.int64) if out else np.zeros(0, dtype=np.int64)


def binary_f1(probs: np.ndarray, labels: np.ndarray, threshold: float = 0.5) -> float:
    pred = probs > threshold
    pos = labels > 0.5
    tp = float(np.sum(pred & pos))
    fp = float(np.sum(pred & ~pos))
    fn = float(np.sum(~pred & pos))
    return 0.0 if tp == 0 else 2 * tp / (2 * tp + fp + fn)


def auroc(scores: np.ndarray, labels: np.ndarray) -> Optional[float]:
    """Mann-Whitney AUROC with tie-averaged ranks (``None`` when only one class is present)."""
    pos = labels > 0.5
    n_pos, n_neg = int(pos.sum()), int((~pos).sum())
    if n_pos == 0 or n_neg == 0:
        return None
    order = np.argsort(scores, kind="mergesort")
    s = scores[order]
    ranks = np.empty(len(s), dtype=np.float64)
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and s[j + 1] == s[i]:
            j += 1
        ranks[i:j + 1] = (i + j) / 2.0 + 1.0
        i = j + 1
    r = np.empty_like(ranks)
    r[order] = ranks
    return float((r[pos].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


# --------------------------------------------------------------------------
# Training (torch)
# --------------------------------------------------------------------------
def _batch(data: dict[str, np.ndarray], starts: np.ndarray, seq_len: int, device: Any) -> dict[str, "torch.Tensor"]:
    idx = (starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1))          # (B, T)
    return {k: torch.from_numpy(np.ascontiguousarray(data[k][idx])).to(device, non_blocking=True)
            for k in ("obs", "cond", "action_chunks", "chunk_mask", "interrupt_label")}


# Per-misc-class loss multipliers for legacy MSE mode (matches MISC_ACTIONS order: none, dodge,
# lock_stall, report_witness, draw_weapon, investigate, seek_cover, use_affordance).
MISC_CLASS_WEIGHTS = (1.0, 25.0, 25.0, 45.0, 8.0, 3.0, 8.0, 2.0)
CONT_DIMS = (0, 1, 2, 3, 12, 13)


def compute_misc_class_weights(train: dict[str, np.ndarray], cap: float = 20.0) -> np.ndarray:
    """Capped square-root inverse-frequency class weights over step-0 discrete ``misc`` classes (8,)."""
    ac = train["action_chunks"]
    if ac.shape[-1] < 12 or ac.shape[0] == 0:
        return np.ones(8, dtype=np.float32)
    cls = ac[:, 0, 4:12].argmax(axis=-1)
    counts = np.bincount(cls, minlength=8).astype(np.float64)
    ref = max(float(counts.max()), 1.0)
    w = np.ones(8, dtype=np.float64)
    for c in range(8):
        if counts[c] > 0:
            w[c] = min(float(cap), math.sqrt(ref / counts[c]))
        else:
            w[c] = 1.0
    w[0] = 1.0
    return w.astype(np.float32)


def misc_class_metrics(pred_cls: np.ndarray, true_cls: np.ndarray) -> dict[str, Any]:
    """Per-class precision / recall / F1 for all 8 discrete ``MISC_ACTIONS`` plus non-none macro F1."""
    from npc_bench.types import MISC_ACTIONS
    per_class: dict[str, dict[str, Any]] = {}
    non_none_f1s: list[float] = []
    rare_f1s: list[float] = []
    for idx, name in enumerate(MISC_ACTIONS):
        tp = int(np.sum((pred_cls == idx) & (true_cls == idx)))
        sup = int(np.sum(true_cls == idx))
        prd = int(np.sum(pred_cls == idx))
        prec = tp / prd if prd else 0.0
        rec = tp / sup if sup else 0.0
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0.0 else 0.0
        per_class[name] = {"support": sup, "pred": prd, "tp": tp, "precision": round(prec, 4),
                           "recall": round(rec, 4), "f1": round(f1, 4)}
        if idx > 0 and sup > 0:
            non_none_f1s.append(f1)
        if idx in (1, 2, 3) and sup > 0:
            rare_f1s.append(f1)
    return {
        "per_class": per_class,
        "macro_f1": float(np.mean(non_none_f1s)) if non_none_f1s else 0.0,
        "rare_macro_f1": float(np.mean(rare_f1s)) if rare_f1s else 0.0,
    }


def concat_datasets(datasets: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    """Concatenate multiple ``.npz`` dicts while keeping ``episode_ids`` strictly disjoint across sources."""
    if len(datasets) == 1:
        return datasets[0]
    ep_offset = 0
    shifted: list[dict[str, np.ndarray]] = []
    for d in datasets:
        ep = d["episode_ids"].astype(np.int64)
        ep_min = int(ep.min()) if len(ep) else 0
        ep_new = (ep - ep_min + ep_offset).astype(np.int32)
        ep_offset = (int(ep_new.max()) + 1) if len(ep_new) else ep_offset
        copy_d = dict(d)
        copy_d["episode_ids"] = ep_new
        shifted.append(copy_d)
    return {k: np.concatenate([d[k] for d in shifted], axis=0) for k in KEYS}


def _build_action_weights(target: "torch.Tensor") -> "torch.Tensor":
    """Return ``(B, ..., K, D)`` per-element loss weights (horizon decay + motor focus + rare-misc boost)."""
    K, D = target.shape[-2], target.shape[-1]
    dev, dt = target.device, target.dtype
    # Horizon weights: sharper focus on step 0..3 while preserving smooth 16-step chunks
    k = torch.arange(K, device=dev, dtype=dt)
    hw = torch.exp(-0.15 * k)
    hw[0] = hw[0] * 2.5
    hw = hw / hw.mean()
    # Base dimension weights: emphasize continuous velocity/facing (0:4) and misc (4:12)
    dw = torch.ones(D, device=dev, dtype=dt)
    if D >= 4:
        dw[0:2] = 2.5
        dw[2:4] = 2.5
    w = hw.view(*([1] * (target.ndim - 2)), K, 1) * dw.view(*([1] * (target.ndim - 1)), D)
    if D >= 12:
        cls_w = torch.tensor(MISC_CLASS_WEIGHTS, device=dev, dtype=dt)
        misc_idx = target[..., 4:12].argmax(dim=-1)
        mw = cls_w[misc_idx].unsqueeze(-1)
        w = w.expand_as(target).clone()
        w[..., 4:12] = w[..., 4:12] * mw
    else:
        w = w.expand_as(target)
    return w


def _oversample_rare_windows(train: dict[str, np.ndarray], starts: np.ndarray, seq_len: int) -> np.ndarray:
    """Oversample training windows containing rare reflexes (report_witness, dodge, lock_stall, interrupt)
    or rare compliance intents (stand_down, comply_move, pick_up_item)."""
    if len(starts) == 0:
        return starts
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    ac = train["action_chunks"][idx, 0, 4:12]  # (W, T, 8)
    misc_cls = ac.argmax(axis=-1)
    has_ultra_rare = np.any((misc_cls == 1) | (misc_cls == 2) | (misc_cls == 3), axis=1)
    has_reflex = np.any((misc_cls == 4) | (misc_cls == 6), axis=1) | np.any(train["interrupt_label"][idx] > 0.5, axis=1)
    # Rare compliance intents in cond (stand_down=24, comply_move=25, pick_up_item=31)
    has_rare_intent = np.zeros(len(starts), dtype=bool)
    if train["cond"].shape[1] >= 32:
        c_rare = train["cond"][idx][:, :, [24, 25, 31]]
        has_rare_intent = np.any(c_rare > 0.5, axis=(1, 2))
    extra = [starts]
    if has_ultra_rare.any():
        extra.extend([starts[has_ultra_rare]] * 12)
    if has_reflex.any():
        extra.extend([starts[has_reflex & ~has_ultra_rare]] * 3)
    if has_rare_intent.any():
        extra.extend([starts[has_rare_intent & ~has_ultra_rare & ~has_reflex]] * 3)
    return np.concatenate(extra)


def _forward(model: "nn.Module", b: dict[str, "torch.Tensor"], pos_weight: "torch.Tensor", bce_weight: float,
             sample_flow: bool, weighted: bool = True, misc_loss: str = "mse",
             misc_class_weights: Optional["torch.Tensor"] = None, misc_ce_weight: float = 0.25
             ) -> tuple["torch.Tensor", dict[str, "torch.Tensor"]]:
    """Loss over a (B, T) window batch; returns the loss and per-frame predictions."""
    B, T = b["obs"].shape[:2]
    ce_term = torch.zeros((), device=b["obs"].device, dtype=b["obs"].dtype)
    if model.recurrent:
        h = model.initial_state(B, b["obs"].device)
        chunks, logits = [], []
        for t in range(T):
            c, lg, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
            chunks.append(c)
            logits.append(lg)
        chunk = torch.stack(chunks, 1)
        logit = torch.stack(logits, 1)
        mask = b["chunk_mask"].unsqueeze(-1)
        tgt = b["action_chunks"]
        if misc_loss == "ce" and chunk.shape[-1] >= 12:
            K = chunk.shape[-2]
            dev, dt = chunk.device, chunk.dtype
            cont_idx = [i for i in CONT_DIMS if i < chunk.shape[-1]]
            c_pred = chunk[..., cont_idx]
            c_tgt = tgt[..., cont_idx]
            if weighted:
                k = torch.arange(K, device=dev, dtype=dt)
                hw = torch.exp(-0.15 * k)
                hw[0] = hw[0] * 2.5
                hw = hw / hw.mean()
                dw = torch.tensor([2.5 if i < 4 else 1.0 for i in cont_idx], device=dev, dtype=dt)
                w_cont = hw.view(1, 1, K, 1) * dw.view(1, 1, 1, -1)
                err = (c_pred - c_tgt) ** 2
                cont_loss = (err * w_cont * mask).sum() / (w_cont * mask).sum().clamp(min=1.0)
                vel_l1 = (chunk[:, :, 0, :2] - tgt[:, :, 0, :2]).abs().mean()
                cont_loss = cont_loss + 0.10 * vel_l1
                # Strong step-0 horizon weight on discrete misc cross-entropy
                hw_m = torch.exp(-0.20 * k)
                hw_m[0] = 4.0
                hw_m = hw_m / hw_m.mean()
                hw_m = hw_m.view(1, 1, K)
            else:
                cont_loss = ((c_pred - c_tgt) ** 2 * mask).sum() / (mask.sum() * len(cont_idx)).clamp(min=1.0)
                hw_m = torch.ones((1, 1, K), device=dev, dtype=dt)
            misc_logits = chunk[..., 4:12].reshape(-1, 8)
            misc_tgt = tgt[..., 4:12].argmax(dim=-1).reshape(-1)
            cls_w = misc_class_weights if weighted else None
            ce_all = nn.functional.cross_entropy(misc_logits, misc_tgt, weight=cls_w, reduction="none").reshape(B, T, K)
            ce_term = (ce_all * hw_m * b["chunk_mask"]).sum() / (hw_m * b["chunk_mask"]).sum().clamp(min=1.0)
            act_loss = cont_loss + misc_ce_weight * ce_term
        else:
            sq = (chunk - tgt) ** 2
            if weighted:
                w = _build_action_weights(tgt)
                act_loss = (sq * w * mask).sum() / (w * mask).sum().clamp(min=1.0)
                # Small step-0 velocity L1 penalty suppresses stationary micro-drift
                vel_l1 = (chunk[:, :, 0, :2] - tgt[:, :, 0, :2]).abs().mean()
                act_loss = act_loss + 0.10 * vel_l1
            else:
                act_loss = (sq * mask).sum() / (mask.sum() * chunk.shape[-1]).clamp(min=1.0)
    else:
        flat = {k: v.reshape(B * T, *v.shape[2:]) for k, v in b.items()}
        w = _build_action_weights(flat["action_chunks"]) if weighted else None
        act_loss, lg = model.flow_loss(flat["obs"], flat["cond"], flat["action_chunks"], flat["chunk_mask"], weight=w)
        logit = lg.reshape(B, T)
        if sample_flow:
            chunk = model.sample(model.context(flat["obs"], flat["cond"])).reshape(B, T, *flat["action_chunks"].shape[1:])
        else:
            chunk = None
    bce = nn.functional.binary_cross_entropy_with_logits(logit, b["interrupt_label"], pos_weight=pos_weight)
    return act_loss + bce_weight * bce, {"chunk": chunk, "logit": logit, "act_loss": act_loss, "bce": bce, "ce": ce_term}


def evaluate(model: "nn.Module", data: dict[str, np.ndarray], starts: np.ndarray, seq_len: int, batch: int,
             device: Any, pos_weight: "torch.Tensor", bce_weight: float, max_windows: int = 4096,
             misc_loss: str = "mse", misc_ce_weight: float = 0.25) -> dict[str, Any]:
    model.eval()
    if len(starts) > max_windows:
        starts = starts[np.linspace(0, len(starts) - 1, max_windows).astype(np.int64)]
    se = ae = se1 = n = n1 = 0.0
    loss_sum = 0.0
    probs, labels = [], []
    misc_preds, misc_trues = [], []
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            b = _batch(data, starts[i:i + batch], seq_len, device)
            loss, out = _forward(model, b, pos_weight, bce_weight, sample_flow=True, weighted=False,
                                 misc_loss=misc_loss, misc_ce_weight=misc_ce_weight)
            m = b["chunk_mask"].unsqueeze(-1)
            pred_chunk = out["chunk"]
            if misc_loss == "ce" and pred_chunk.shape[-1] >= 12:
                # Convert logits to probabilities for comparable MSE reporting
                pred_eval = pred_chunk.clone()
                pred_eval[..., 4:12] = torch.softmax(pred_chunk[..., 4:12], dim=-1)
            else:
                pred_eval = pred_chunk
            d = (pred_eval - b["action_chunks"]) * m
            se += float((d ** 2).sum())
            ae += float(d.abs().sum())
            n += float(m.sum()) * d.shape[-1]
            se1 += float((d[:, :, 0] ** 2).sum())
            n1 += float(m[:, :, 0].sum()) * d.shape[-1]
            loss_sum += float(loss) * len(starts[i:i + batch])
            probs.append(torch.sigmoid(out["logit"]).reshape(-1).cpu().numpy())
            labels.append(b["interrupt_label"].reshape(-1).cpu().numpy())
            if pred_chunk.shape[-1] >= 12:
                misc_preds.append(pred_chunk[:, :, 0, 4:12].argmax(dim=-1).reshape(-1).cpu().numpy())
                misc_trues.append(b["action_chunks"][:, :, 0, 4:12].argmax(dim=-1).reshape(-1).cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros(0)
    y = np.concatenate(labels) if labels else np.zeros(0)
    mm = misc_class_metrics(np.concatenate(misc_preds), np.concatenate(misc_trues)) if misc_preds else {
        "per_class": {}, "macro_f1": 0.0, "rare_macro_f1": 0.0}
    return {"loss": loss_sum / max(1, len(starts)), "action_mse": se / max(n, 1.0), "action_l1": ae / max(n, 1.0),
            "step_mse": se1 / max(n1, 1.0), "interrupt_f1": binary_f1(p, y), "interrupt_auroc": auroc(p, y),
            "interrupt_pos_rate": float(y.mean()) if len(y) else 0.0, "windows": int(len(starts)),
            "misc_macro_f1": mm["macro_f1"], "misc_rare_f1": mm["rare_macro_f1"], "misc_per_class": mm["per_class"]}


def calibrate_interrupt_threshold(
    model: "nn.Module",
    data: dict[str, np.ndarray],
    starts: np.ndarray,
    seq_len: int,
    batch: int,
    device: Any,
    max_fpr: float = 0.001,
    grid_min: float = 0.20,
    grid_max: float = 0.98,
    grid_steps: int = 79,
) -> dict[str, float]:
    """Sweep thresholds in ``[grid_min, grid_max]`` to maximize interrupt F1 with calm-frame FPR < ``max_fpr``."""
    model.eval()
    probs, labels = [], []
    with torch.no_grad():
        for i in range(0, len(starts), batch):
            b = _batch(data, starts[i:i + batch], seq_len, device)
            B, T = b["obs"].shape[:2]
            if model.recurrent:
                h = model.initial_state(B, b["obs"].device)
                logits = []
                for t in range(T):
                    _, lg, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
                    logits.append(lg)
                logit = torch.stack(logits, 1)
            else:
                flat_obs = b["obs"].reshape(B * T, -1)
                flat_cond = b["cond"].reshape(B * T, -1)
                logit = model.interrupt(model.context(flat_obs, flat_cond)).reshape(B, T)
            probs.append(torch.sigmoid(logit).reshape(-1).cpu().numpy())
            labels.append(b["interrupt_label"].reshape(-1).cpu().numpy())
    p = np.concatenate(probs) if probs else np.zeros(0, dtype=np.float32)
    y = np.concatenate(labels) if labels else np.zeros(0, dtype=np.float32)
    pos = y > 0.5
    neg = ~pos
    n_neg = max(1, int(neg.sum()))
    best_valid: Optional[tuple[float, float, float]] = None  # (f1, -fpr, th)
    best_fallback: Optional[tuple[float, float, float]] = None  # (-fpr, f1, th)
    for th in np.linspace(grid_min, grid_max, grid_steps):
        th_f = float(round(float(th), 4))
        pred = p > th_f
        fpr = float(np.sum(pred & neg)) / n_neg
        f1 = binary_f1(p, y, th_f)
        if fpr < max_fpr:
            cand = (f1, -fpr, th_f)
            if best_valid is None or cand > best_valid:
                best_valid = cand
        fb = (-fpr, f1, th_f)
        if best_fallback is None or fb > best_fallback:
            best_fallback = fb
    if best_valid is not None:
        f1_sel, neg_fpr, th_sel = best_valid
        fpr_sel = -neg_fpr
    elif best_fallback is not None:
        neg_fpr, f1_sel, th_sel = best_fallback
        fpr_sel = -neg_fpr
    else:
        th_sel, f1_sel, fpr_sel = 0.5, 0.0, 0.0
    auc = auroc(p, y)
    return {
        "calibrated_threshold": float(th_sel),
        "calibrated_f1": float(f1_sel),
        "calibrated_fpr": float(fpr_sel),
        "full_val_auroc": float(auc) if auc is not None else None,
        "full_val_frames": int(len(y)),
    }


def _resolve_misc_loss(arch: str, requested: str) -> str:
    if arch == "flow":
        return "mse"
    if requested == "auto":
        return "ce" if arch == "gru" else "mse"
    return requested


def train_arch(arch: str, train: dict[str, np.ndarray], val: dict[str, np.ndarray], args: argparse.Namespace,
               device: Any, stats: dict[str, np.ndarray]) -> dict[str, Any]:
    from npc_bench.s1_models import build_s1_model, count_params, load_checkpoint, save_checkpoint
    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    dims = dict(obs_dim=train["obs"].shape[1], cond_dim=train["cond"].shape[1],
                action_dim=train["action_chunks"].shape[2], chunk_len=train["action_chunks"].shape[1])
    init_ckpt = getattr(args, "init_checkpoint", None)
    if init_ckpt is not None:
        model, init_payload = load_checkpoint(init_ckpt, map_location=str(device))
        if model.arch != arch:
            raise ValueError(f"--init-checkpoint {init_ckpt} has arch={model.arch!r}, expected {arch!r}")
        model = model.to(device)
    else:
        model = build_s1_model(arch, **dims).to(device)
        model.set_normalization(stats)
    misc_loss = _resolve_misc_loss(arch, getattr(args, "misc_loss", "auto"))
    misc_ce_weight = float(getattr(args, "misc_ce_weight", 0.25))
    misc_cap = float(getattr(args, "misc_class_weight_cap", 20.0))
    misc_cls_w_np = compute_misc_class_weights(train, cap=misc_cap)
    misc_cls_w = torch.from_numpy(misc_cls_w_np).to(device) if misc_loss == "ce" else None
    n_params = count_params(model)
    tr_starts_raw = make_windows(train["episode_ids"], train["npc_ids"], args.seq_len)
    va_starts = make_windows(val["episode_ids"], val["npc_ids"], args.seq_len)
    if len(tr_starts_raw) == 0 or len(va_starts) == 0:
        raise ValueError(f"no {args.seq_len}-tick windows in train ({len(tr_starts_raw)}) or val ({len(va_starts)})")
    tr_starts = _oversample_rare_windows(train, tr_starts_raw, args.seq_len)
    pos = float(train["interrupt_label"].sum())
    neg = float(train["interrupt_label"].shape[0] - pos)
    pos_weight = torch.tensor(min(args.max_pos_weight, neg / max(pos, 1.0)), device=device)
    lr = args.lr * (0.5 if arch == "flow" else 1.0)
    min_lr = float(getattr(args, "min_lr", 1e-5))
    min_ratio = min(1.0, max(0.0, min_lr / max(lr, 1e-12)))
    bce_weight = args.bce_weight * (2.0 if arch == "flow" else 1.0)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=args.weight_decay)
    steps_per_epoch = max(1, math.ceil(len(tr_starts) / args.batch_size))
    if args.max_steps_per_epoch:
        steps_per_epoch = min(steps_per_epoch, args.max_steps_per_epoch)
    total = max(1, steps_per_epoch * args.epochs)

    def _lr_scale(s: int) -> float:
        warm = min(1.0, (s + 1) / max(1, args.warmup_steps))
        cos = 0.5 * (1.0 + math.cos(math.pi * min(1.0, s / total)))
        return warm * (min_ratio + (1.0 - min_ratio) * cos)

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_scale)
    best: Optional[dict[str, Any]] = None
    out_name = getattr(args, "out_name", None)
    ckpt = Path(args.out_dir) / (out_name if out_name else f"s1_{arch}.pt")
    history = []
    t_arch0 = time.perf_counter()
    print(f"[{arch}] params={n_params:,} misc_loss={misc_loss} windows train={len(tr_starts):,} val={len(va_starts):,} "
          f"pos_weight={float(pos_weight):.1f} device={device}", flush=True)
    if misc_loss == "ce":
        print(f"[{arch}] misc_class_weights={[round(float(x), 2) for x in misc_cls_w_np]} "
              f"(ce_weight={misc_ce_weight})", flush=True)
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(len(tr_starts))[:steps_per_epoch * args.batch_size]
        t0 = time.perf_counter()
        tl = ta = tb = tce = 0.0
        for i in range(steps_per_epoch):
            sel = perm[i * args.batch_size:(i + 1) * args.batch_size]
            if len(sel) == 0:
                break
            b = _batch(train, tr_starts[sel], args.seq_len, device)
            loss, out = _forward(model, b, pos_weight, bce_weight, sample_flow=False, weighted=True,
                                 misc_loss=misc_loss, misc_class_weights=misc_cls_w, misc_ce_weight=misc_ce_weight)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            opt.step()
            sched.step()
            tl += float(loss.detach())
            ta += float(out["act_loss"].detach())
            tb += float(out["bce"].detach())
            tce += float(out["ce"].detach())
        k = max(1, steps_per_epoch)
        vm = evaluate(model, val, va_starts, args.seq_len, args.batch_size, device, pos_weight, bce_weight,
                      args.val_windows, misc_loss=misc_loss, misc_ce_weight=misc_ce_weight)
        score = vm["action_mse"] + 0.1 * (1.0 - vm["interrupt_f1"])
        if misc_loss == "ce":
            score += 0.05 * (1.0 - vm["misc_macro_f1"])
        row = {"epoch": epoch, "train_loss": tl / k, "train_action": ta / k, "train_bce": tb / k,
               "train_misc_ce": tce / k, "lr": opt.param_groups[0]["lr"], "seconds": time.perf_counter() - t0,
               "score": score, **{f"val_{kk}": vv for kk, vv in vm.items() if kk != "misc_per_class"}}
        history.append(row)
        auc = "n/a" if vm["interrupt_auroc"] is None else f"{vm['interrupt_auroc']:.3f}"
        pc = vm.get("misc_per_class", {})
        rare_str = ""
        if pc:
            rare_str = (f" | miscF1 {vm['misc_macro_f1']:.3f} "
                        f"(dg {pc.get('dodge', {}).get('f1', 0):.2f} "
                        f"ls {pc.get('lock_stall', {}).get('f1', 0):.2f} "
                        f"rw {pc.get('report_witness', {}).get('f1', 0):.2f})")
        print(f"[{arch}] ep {epoch:>3} train {tl / k:.4f} (act {ta / k:.4f} bce {tb / k:.4f}) | val mse "
              f"{vm['action_mse']:.4f} l1 {vm['action_l1']:.4f} step {vm['step_mse']:.4f} F1 "
              f"{vm['interrupt_f1']:.3f} AUROC {auc}{rare_str} | {row['seconds']:.1f}s", flush=True)
        if best is None or score < best["score"]:
            best = dict(row)
            save_checkpoint(model, ckpt, metrics=best, extra={
                "history": history, "args": {kk: str(vv) if isinstance(vv, Path) else vv for kk, vv in vars(args).items()},
                "misc_loss": misc_loss, "misc_class_weights": misc_cls_w_np.tolist(),
            })
    assert best is not None
    train_seconds = time.perf_counter() - t_arch0
    best_model, payload = load_checkpoint(ckpt, map_location=str(device))
    best_model = best_model.to(device)
    max_fpr = float(getattr(args, "max_fpr", 0.001))
    cal = calibrate_interrupt_threshold(best_model, val, va_starts, args.seq_len, args.batch_size, device,
                                        max_fpr=max_fpr)
    # Full holdout evaluation for exact per-class rare-misc precision / recall / F1
    full_vm = evaluate(best_model, val, va_starts, args.seq_len, args.batch_size, device, pos_weight, bce_weight,
                       max_windows=len(va_starts), misc_loss=misc_loss, misc_ce_weight=misc_ce_weight)
    best.update(cal)
    best["full_val_misc_macro_f1"] = full_vm["misc_macro_f1"]
    best["full_val_misc_rare_f1"] = full_vm["misc_rare_f1"]
    best["full_val_misc_per_class"] = full_vm["misc_per_class"]
    best["train_seconds"] = round(train_seconds, 2)
    extra = dict(payload.get("extra", {}))
    extra["history"] = history
    extra["interrupt_threshold"] = cal["calibrated_threshold"]
    extra["calibration"] = cal
    extra["misc_loss"] = misc_loss
    extra["misc_class_weights"] = misc_cls_w_np.tolist()
    save_checkpoint(best_model, ckpt, metrics=best, extra=extra)
    print(f"[{arch}] calibrated threshold={cal['calibrated_threshold']:.2f} "
          f"(F1={cal['calibrated_f1']:.3f}, calm_FPR={cal['calibrated_fpr']*100:.3f}%, "
          f"train_time={train_seconds:.1f}s)", flush=True)
    if full_vm.get("misc_per_class"):
        print(f"[{arch}] full-holdout step-0 misc metrics (macro_f1={full_vm['misc_macro_f1']:.4f}, "
              f"rare_f1={full_vm['misc_rare_f1']:.4f}):", flush=True)
        for cname, st in full_vm["misc_per_class"].items():
            print(f"    {cname:<16} sup={st['support']:>6,} pred={st['pred']:>6,} tp={st['tp']:>6,} "
                  f"P={st['precision']:.3f} R={st['recall']:.3f} F1={st['f1']:.3f}", flush=True)
    return {"arch": arch, "params": n_params, "checkpoint": str(ckpt), "best": best, "history": history}


def export_onnx(checkpoint: str | Path, out_path: str | Path, opset: int = 17) -> Path:
    from npc_bench.s1_models import ExportWrapper, load_checkpoint
    model, _ = load_checkpoint(checkpoint)
    wrap = ExportWrapper(model).eval()
    obs = torch.zeros(25, model.obs_dim)
    cond = torch.zeros(25, model.cond_dim)
    inputs: tuple[Any, ...] = (obs, cond)
    names_in = ["obs", "cond"]
    names_out = ["action_chunk", "beta_logit"]
    if model.recurrent:
        inputs = (obs, cond, model.initial_state(25))
        names_in.append("h")
        names_out.append("h_out")
    axes = {n: {0: "npcs"} for n in names_in + names_out}
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(wrap, inputs, str(out), input_names=names_in, output_names=names_out, dynamic_axes=axes,
                      opset_version=opset, dynamo=False)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "s1_train.npz")
    ap.add_argument("--extra-train", type=Path, nargs="*", default=[],
                    help="optional additional .npz datasets (e.g. DAgger rollouts) concatenated with --train")
    ap.add_argument("--extra-repeat", type=int, default=1,
                    help="repeat factor for --extra-train windows in the training mixture (default: 1)")
    ap.add_argument("--val", type=Path, default=ROOT / "data" / "s1_eval_holdout.npz")
    ap.add_argument("--arch", default="all", choices=("all", "gru", "cfc", "flow"))
    ap.add_argument("--misc-loss", default="auto", choices=("auto", "ce", "mse"),
                    help="loss on discrete misc channels 4:12 ('auto': ce for gru, mse for cfc/flow)")
    ap.add_argument("--misc-ce-weight", type=float, default=0.25)
    ap.add_argument("--misc-class-weight-cap", type=float, default=20.0)
    ap.add_argument("--init-checkpoint", type=Path, default=None,
                    help="optional checkpoint to warm-start weights & normalization (e.g. DAgger fine-tune)")
    ap.add_argument("--out-name", type=str, default=None,
                    help="optional checkpoint filename inside --out-dir (default: s1_<arch>.pt)")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=512, help="windows per batch (frames = batch x seq-len)")
    ap.add_argument("--seq-len", type=int, default=16, help="BPTT window (ticks)")
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--min-lr", type=float, default=1e-5)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup-steps", type=int, default=200)
    ap.add_argument("--grad-clip", type=float, default=1.0)
    ap.add_argument("--bce-weight", type=float, default=0.5)
    ap.add_argument("--max-pos-weight", type=float, default=25.0)
    ap.add_argument("--max-fpr", type=float, default=0.001, help="max calm-frame FPR for interrupt threshold calibration")
    ap.add_argument("--max-train-frames", type=int, default=None)
    ap.add_argument("--max-val-frames", type=int, default=None)
    ap.add_argument("--max-steps-per-epoch", type=int, default=0, help="0 = full epoch")
    ap.add_argument("--val-windows", type=int, default=4096)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--out-dir", type=Path, default=ROOT / "checkpoints" / "wp3")
    ap.add_argument("--export-onnx", action="store_true", help="export the best arch's single-step model to ONNX")
    args = ap.parse_args(argv)
    if not HAS_TORCH:
        print("train_s1.py needs PyTorch: pip install torch (optionally ncps for the wired CfC)", file=sys.stderr)
        return 2
    from npc_bench.s1_models import normalization_stats
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else
                          ("cpu" if args.device == "auto" else args.device))
    if args.export_onnx:
        try:
            import onnx  # noqa: F401
        except ImportError:
            print("ERROR: --export-onnx needs the 'onnx' package (pip install onnx onnxscript)", file=sys.stderr)
            return 2
    from npc_bench.obs_encoder import COND_DIM, OBS_DIM
    train_parts = [load_npz(args.train, args.max_train_frames)]
    for ep in args.extra_train:
        extra_d = load_npz(ep)
        for _ in range(max(1, int(args.extra_repeat))):
            train_parts.append(extra_d)
    train = concat_datasets(train_parts)
    val = load_npz(args.val, args.max_val_frames)
    for name, d in (("train", train), ("val", val)):
        if d["obs"].shape[1] != OBS_DIM or d["cond"].shape[1] != COND_DIM:
            print(f"ERROR: {name} file has obs/cond dims {d['obs'].shape[1]}/{d['cond'].shape[1]}, the encoder is "
                  f"{OBS_DIM}/{COND_DIM}; regenerate it with python -m npc_bench.data_gen", file=sys.stderr)
            return 2
    stats = normalization_stats(train["obs"], train["cond"])     # train split only
    archs = ["gru", "cfc", "flow"] if args.arch == "all" else [args.arch]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    results = [train_arch(a, train, val, args, device, stats) for a in archs]
    winner = min(results, key=lambda r: r["best"]["score"])
    summary: dict[str, Any] = {"winner": winner["arch"], "results": [
        {k: r[k] for k in ("arch", "params", "checkpoint", "best")} for r in results]}
    print("\narch   params    val_mse   val_l1   step_mse  F1     AUROC  miscF1 best_ep")
    for r in results:
        b = r["best"]
        auc = "n/a" if b["val_interrupt_auroc"] is None else f"{b['val_interrupt_auroc']:.3f}"
        mf1 = b.get("full_val_misc_macro_f1", b.get("val_misc_macro_f1", 0.0))
        print(f"{r['arch']:<6} {r['params']:<9,} {b['val_action_mse']:<9.4f} {b['val_action_l1']:<8.4f} "
              f"{b['val_step_mse']:<9.4f} {b['val_interrupt_f1']:<6.3f} {auc:<6} {mf1:<6.3f} {b['epoch']}")
    print(f"winner: {winner['arch']} ({winner['checkpoint']})")
    if args.export_onnx:
        path = export_onnx(winner["checkpoint"], args.out_dir / f"s1_{winner['arch']}.onnx")
        summary["onnx"] = str(path)
        print(f"ONNX export: {path}")
    (args.out_dir / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())

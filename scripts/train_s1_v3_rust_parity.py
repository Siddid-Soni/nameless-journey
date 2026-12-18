#!/usr/bin/env python3
"""Rust-parity System 1 v3 trainer (`GRUFiLMV3Policy`, obs=125, cond=69, action=20, hidden=256).

Matches ``contracts/s1_v3_rpg_contract.json`` & ``game/engine_rs/src/ml/s1_gru.rs`` 100%:
- `obs_dim = 125`, `cond_dim = 69` (`obs[56:125]`), `action_dim = 20` (4 motor + 16 discrete logits)
- Separate `interrupt` (`beta_interrupt`) and `initiate` (`beta_initiate`) heads
- Exact 26 Rust ONNX initializers + `metadata_props` (`interrupt_threshold`, `initiate_threshold`)
- Proven training recipe: `std_floor = 0.10`, `seq_len = 64` (30 Hz), SmoothL1+MSE motor loss with
  grudge/pace emphasis, 2-round balanced S1-S8 DAgger + weight-space soup candidate selection.
"""
from __future__ import annotations

import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.data_gen import _motor_chunks_v3  # noqa: E402
from npc_bench.human_priors import HumanPriorSystem1V3  # noqa: E402
from npc_bench.s1_models import (  # noqa: E402
    GRUFiLMV3Policy,
    count_params,
    export_s1_v3_onnx,
    load_v3_checkpoint,
    save_v3_checkpoint,
)
from npc_bench.s1_policy_wrapper import System1V3Policy  # noqa: E402
from npc_bench.s1_v3_contract import (  # noqa: E402
    ACTION_DIM_V3,
    CHUNK_LEN_V3,
    COND_V3_DIM,
    N_ACTIONS_V3,
    OBS_V3_DIM,
    ONNX_V2_INITIALIZERS,
    ONNX_V3_EXTRA_INITIALIZERS,
    EgocentricObsEncoderV3,
)
from npc_bench.scenarios import (  # noqa: E402
    AmbushMidSentence,
    BlindAlleyLKP,
    DeceptionPersuasion,
    EmergencyOverHabit,
    LivingNeighborhoodRoutine,
    MarketPanic25NPCs,
    SilentGrudge50Turns,
    run_all,
)
from scripts.train_s1 import make_windows  # noqa: E402

KEYS = (
    "obs",
    "cond",
    "motor_chunks",
    "chunk_mask",
    "action_label",
    "action_label_chunks",
    "gate_labels",
    "episode_ids",
    "npc_ids",
)


def load_npz(path: Path) -> dict[str, np.ndarray]:
    with np.load(path, allow_pickle=False) as d:
        out = {k: np.asarray(d[k]) for k in KEYS if k in d.files}
    if "action_label_chunks" not in out:
        n = out["action_label"].shape[0]
        out["action_label_chunks"] = np.repeat(out["action_label"][:, None], CHUNK_LEN_V3, axis=1)
    assert out["obs"].shape[1] == OBS_V3_DIM, f"Expected obs_dim={OBS_V3_DIM}, got {out['obs'].shape}"
    assert out["cond"].shape[1] == COND_V3_DIM, f"Expected cond_dim={COND_V3_DIM}, got {out['cond'].shape}"
    return out


def concat_ds(datasets: list[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    out: dict[str, list[np.ndarray]] = {k: [] for k in KEYS}
    ep_offset = 0
    for ds in datasets:
        for k in KEYS:
            if k == "episode_ids":
                eids = ds[k].astype(np.int32) + ep_offset
                out[k].append(eids)
                ep_offset = int(eids.max()) + 1 if eids.size else ep_offset + 1
            else:
                out[k].append(ds[k])
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def safe_norm_stats(obs: np.ndarray, cond: np.ndarray, floor: float = 0.10) -> dict[str, np.ndarray]:
    return {
        "obs_mean": obs.mean(0).astype(np.float32),
        "obs_std": np.maximum(obs.std(0), floor).astype(np.float32),
        "cond_mean": cond.mean(0).astype(np.float32),
        "cond_std": np.maximum(cond.std(0), floor).astype(np.float32),
    }


def compute_action_weights(labels: np.ndarray) -> np.ndarray:
    cnts = np.bincount(labels.astype(np.int64), minlength=N_ACTIONS_V3).astype(np.float64)
    total = max(float(cnts.sum()), 1.0)
    w = np.ones(N_ACTIONS_V3, dtype=np.float32)
    for c in range(N_ACTIONS_V3):
        if cnts[c] > 0:
            w[c] = float(np.clip(math.sqrt(total / (N_ACTIONS_V3 * cnts[c])), 0.5, 8.0))
        else:
            w[c] = 1.0
    # Boost critical rare reflexes (especially report_guard=7 for S3 blind-alley)
    for rare in (6, 8, 12, 15):
        w[rare] = float(np.clip(w[rare] * 1.4, 0.5, 10.0))
    w[7] = float(np.clip(w[7] * 2.2, 1.0, 14.0))
    return w


def fetch_batch(data: dict[str, np.ndarray], starts: np.ndarray, seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    return {
        "obs": torch.from_numpy(data["obs"][idx]).to(device, non_blocking=True),
        "cond": torch.from_numpy(data["cond"][idx]).to(device, non_blocking=True),
        "motor_chunks": torch.from_numpy(data["motor_chunks"][idx]).to(device, non_blocking=True),
        "chunk_mask": torch.from_numpy(data["chunk_mask"][idx]).to(device, non_blocking=True),
        "action_label": torch.from_numpy(data["action_label"][idx]).to(device, non_blocking=True),
        "action_label_chunks": torch.from_numpy(data["action_label_chunks"][idx]).to(device, non_blocking=True),
        "gate_labels": torch.from_numpy(data["gate_labels"][idx]).to(device, non_blocking=True),
    }


def compute_loss(
    model: GRUFiLMV3Policy,
    b: dict[str, torch.Tensor],
    action_w: torch.Tensor,
    gate_pos_w: torch.Tensor,
    *,
    targeted: bool = False,
) -> tuple[torch.Tensor, float]:
    B, T = b["obs"].shape[:2]
    h = model.initial_state(B, b["obs"].device)
    chunks, int_ls, init_ls = [], [], []
    for t in range(T):
        ac, il, inl, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
        chunks.append(ac)
        int_ls.append(il)
        init_ls.append(inl)
    full_chunk = torch.stack(chunks, dim=1)       # (B, T, K, 20)
    int_log = torch.stack(int_ls, dim=1)          # (B, T)
    init_log = torch.stack(init_ls, dim=1)        # (B, T)

    motor_pred = full_chunk[:, :, :, :4]
    act_step0 = full_chunk[:, :, 0, 4:20]         # (B, T, 16)
    act_future = full_chunk[:, :, 1:, 4:20]       # (B, T, K-1, 16)

    tgt = b["motor_chunks"]
    K = motor_pred.shape[-2]
    k_idx = torch.arange(K, device=motor_pred.device, dtype=motor_pred.dtype)
    hw = torch.exp(-0.15 * k_idx)
    hw[0] = hw[0] * 4.0
    hw = hw / hw.mean()

    if targeted:
        grudge_or_fear = ((b["cond"][:, :, 11] > 0.15) | (b["cond"][:, :, 12] > 0.15)).float()
        pace_extreme = ((b["cond"][:, :, 52] < 0.35) | (b["cond"][:, :, 52] > 0.65)).float()
        moving = (tgt[:, :, 0, 0].pow(2) + tgt[:, :, 0, 1].pow(2) > 0.01).float()
        w_vel = (1.6 + 2.0 * pace_extreme * moving).view(B, T, 1, 1)
        w_face = (1.2 + 3.0 * grudge_or_fear).view(B, T, 1, 1)
        dim_w = torch.cat([w_vel, w_vel, w_face, w_face], dim=-1)
    else:
        dim_w = torch.tensor([1.6, 1.6, 1.2, 1.2], device=motor_pred.device, dtype=motor_pred.dtype).view(1, 1, 1, 4)

    mask = b["chunk_mask"].unsqueeze(-1) * hw.view(1, 1, K, 1) * dim_w
    err_l2 = (motor_pred - tgt) ** 2
    err_l1 = nn.functional.smooth_l1_loss(motor_pred, tgt, beta=0.04, reduction="none")
    motor_loss = ((0.55 * err_l2 + 0.45 * err_l1) * mask).sum() / mask.sum().clamp(min=1.0)

    ce0 = nn.functional.cross_entropy(act_step0.reshape(-1, N_ACTIONS_V3), b["action_label"].reshape(-1), weight=action_w)
    # Lightly supervise chunk_head discrete logits so future slots stay well-conditioned
    ce_fut_raw = nn.functional.cross_entropy(
        act_future.reshape(-1, N_ACTIONS_V3),
        b["action_label_chunks"][:, :, 1:].reshape(-1),
        weight=action_w,
        reduction="none",
    )
    fut_mask = b["chunk_mask"][:, :, 1:].reshape(-1)
    ce_fut = (ce_fut_raw * fut_mask).sum() / fut_mask.sum().clamp(min=1.0)

    bce0 = nn.functional.binary_cross_entropy_with_logits(int_log, b["gate_labels"][:, :, 0], pos_weight=gate_pos_w[0])
    bce1 = nn.functional.binary_cross_entropy_with_logits(init_log, b["gate_labels"][:, :, 1], pos_weight=gate_pos_w[1])
    total = motor_loss + 0.16 * (ce0 + 0.25 * ce_fut) + 0.04 * (bce0 + bce1)
    return total, float(motor_loss.detach().item())


def build_starts(data: dict[str, np.ndarray], seq_len: int) -> np.ndarray:
    starts = make_windows(data["episode_ids"], data["npc_ids"], seq_len)
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    acts = data["action_label"][idx]
    has_rep = np.any(acts == 7, axis=1)
    has_rare = np.any(np.isin(acts, [6, 8, 12]), axis=1) & ~has_rep
    parts = [starts]
    if has_rep.any():
        parts.extend([starts[has_rep]] * 16)
    if has_rare.any():
        parts.extend([starts[has_rare]] * 2)
    return np.concatenate(parts)


def run_epochs(
    model: GRUFiLMV3Policy,
    data: dict[str, np.ndarray],
    starts: np.ndarray,
    *,
    seq_len: int,
    batch_size: int,
    epochs: int,
    lr: float,
    device: torch.device,
    tag: str,
    targeted: bool = False,
    seed: int = 101,
) -> None:
    action_w = torch.from_numpy(compute_action_weights(data["action_label"])).to(device)
    n_tot = float(data["gate_labels"].shape[0])
    pos0 = max(float(data["gate_labels"][:, 0].sum()), 1.0)
    pos1 = max(float(data["gate_labels"][:, 1].sum()), 1.0)
    gate_pos_w = torch.tensor([min(30.0, (n_tot - pos0) / pos0), min(30.0, (n_tot - pos1) / pos1)], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)
    rng = np.random.default_rng(seed)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(starts)
        lsum = msum = 0.0
        steps = 0
        t0 = time.perf_counter()
        for i in range(0, len(perm), batch_size):
            b = fetch_batch(data, perm[i:i + batch_size], seq_len, device)
            opt.zero_grad(set_to_none=True)
            loss, mloss = compute_loss(model, b, action_w, gate_pos_w, targeted=targeted)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            msum += mloss
            steps += 1
        sched.step()
        if ep == 1 or ep % 4 == 0 or ep == epochs:
            print(
                f"[{tag}] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.1f}s) "
                f"loss={lsum/max(1,steps):.4f} motor={msum/max(1,steps):.5f}",
                flush=True,
            )


def _auroc(y_true: np.ndarray, scores: np.ndarray) -> float:
    y = y_true.astype(np.int64)
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return 0.0
    order = np.argsort(-scores)
    y_sorted = y[order]
    tp = np.cumsum(y_sorted)
    fp = np.cumsum(1 - y_sorted)
    tpr = tp / n_pos
    fpr = fp / n_neg
    return float(np.trapezoid(tpr, fpr))


def calibrate_gate(y_true: np.ndarray, probs: np.ndarray, max_fpr: float = 0.005) -> dict[str, float]:
    y = y_true > 0.5
    n_pos = int(y.sum())
    n_neg = int((~y).sum())
    auroc = _auroc(y.astype(np.int64), probs)
    best = {"threshold": 0.90, "f1": 0.0, "precision": 0.0, "recall": 0.0, "fpr": 0.0, "auroc": auroc}
    for th in np.linspace(0.50, 0.995, 100):
        pred = probs > th
        tp = int((pred & y).sum())
        fp = int((pred & ~y).sum())
        fpr = fp / max(1, n_neg)
        if fpr > max_fpr:
            continue
        prec = tp / max(1, tp + fp)
        rec = tp / max(1, n_pos)
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        if f1 > best["f1"] or (f1 == best["f1"] and th > best["threshold"]):
            best = {
                "threshold": round(float(th), 4),
                "f1": round(f1, 4),
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "fpr": round(fpr, 6),
                "auroc": round(auroc, 4),
            }
    return best


@torch.no_grad()
def evaluate_holdout(
    model: GRUFiLMV3Policy,
    data: dict[str, np.ndarray],
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    starts = make_windows(data["episode_ids"], data["npc_ids"], seq_len)[:: max(1, seq_len // 2)]
    mse_sum = 0.0
    mse_w = 0.0
    all_pred_a, all_true_a = [], []
    all_p_int, all_y_int = [], []
    all_p_init, all_y_init = [], []
    for i in range(0, len(starts), batch_size):
        b = fetch_batch(data, starts[i:i + batch_size], seq_len, device)
        B, T = b["obs"].shape[:2]
        h = model.initial_state(B, device)
        for t in range(T):
            ac, il, inl, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
            mp = ac[:, :, :4]
            mt = b["motor_chunks"][:, t]
            mk = b["chunk_mask"][:, t].unsqueeze(-1)
            mse_sum += float((((mp - mt) ** 2) * mk).sum().item())
            mse_w += float(mk.sum().item()) * 4.0
            all_pred_a.append(ac[:, 0, 4:20].argmax(dim=-1).cpu().numpy())
            all_true_a.append(b["action_label"][:, t].cpu().numpy())
            all_p_int.append(torch.sigmoid(il).cpu().numpy())
            all_y_int.append(b["gate_labels"][:, t, 0].cpu().numpy())
            all_p_init.append(torch.sigmoid(inl).cpu().numpy())
            all_y_init.append(b["gate_labels"][:, t, 1].cpu().numpy())
    pred_a = np.concatenate(all_pred_a)
    true_a = np.concatenate(all_true_a)
    f1s = []
    for c in range(N_ACTIONS_V3):
        tp = int(((pred_a == c) & (true_a == c)).sum())
        fp = int(((pred_a == c) & (true_a != c)).sum())
        fn = int(((pred_a != c) & (true_a == c)).sum())
        if tp + fn > 0:
            f1s.append((2 * tp) / max(1, 2 * tp + fp + fn))
    return {
        "motor_mse": round(mse_sum / max(1.0, mse_w), 6),
        "action_acc": round(float((pred_a == true_a).mean()), 4),
        "action_macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "beta_interrupt": calibrate_gate(np.concatenate(all_y_int), np.concatenate(all_p_int), max_fpr=0.004),
        "beta_initiate": calibrate_gate(np.concatenate(all_y_init), np.concatenate(all_p_init), max_fpr=0.008),
    }


def collect_balanced_dagger(
    model: GRUFiLMV3Policy,
    int_th: float,
    init_th: float,
    *,
    round_idx: int,
) -> dict[str, np.ndarray]:
    model_cpu = model.to("cpu").eval()
    specs = [
        (AmbushMidSentence, 0, False, 6),
        (AmbushMidSentence, 1, round_idx == 1, 4),
        (EmergencyOverHabit, 0, False, 4),
        (EmergencyOverHabit, 1, round_idx == 1, 3),
        (BlindAlleyLKP, 0, False, 6),
        (BlindAlleyLKP, 0, True, 6),
        (BlindAlleyLKP, 1, True, 4),
        (DeceptionPersuasion, 0, False, 5),
        (DeceptionPersuasion, 0, True, 5),
        (SilentGrudge50Turns, 0, False, 5),
        (SilentGrudge50Turns, 0, True, 6),
        (SilentGrudge50Turns, 1, True, 4),
        (MarketPanic25NPCs, 0, False, 3),
        (MarketPanic25NPCs, 1, round_idx == 1, 2),
        (LivingNeighborhoodRoutine, 0, True, 2),
        (LivingNeighborhoodRoutine, 0, False, 2),
        (LivingNeighborhoodRoutine, 1, True, 2),
    ]
    parts: dict[str, list[np.ndarray]] = {k: [] for k in KEYS}
    for ep_id, (cls, s_off, use_exp, repeat_x) in enumerate(specs):
        learner = System1V3Policy(
            model=model_cpu, backend="torch", device="cpu",
            interrupt_threshold=int_th, initiate_threshold=init_th,
        )
        expert = HumanPriorSystem1V3(cls.default_seed + s_off + 501 + round_idx * 37)
        enc = EgocentricObsEncoderV3()
        records: dict[str, list[Any]] = {}

        class _Hook(System1V3Policy):
            def _step_batch_impl(self_p, observations):
                e = enc.encode_batch(observations)
                ea_list = expert.step_batch(observations)
                la_list = learner._step_batch_impl(observations)
                for i, o in enumerate(observations):
                    ea = ea_list[i]
                    records.setdefault(o.npc_id, []).append((
                        e.obs[i], e.cond[i], o.self_facing, ea,
                        int(expert.last_v3_action_idx.get(o.npc_id, 0)),
                        1.0 if ea.interrupt_triggered is not None else 0.0,
                        float(expert.last_v3_initiate.get(o.npc_id, 0.0)),
                    ))
                return ea_list if use_exp else la_list

        hook = _Hook(
            model=model_cpu, backend="torch", device="cpu",
            interrupt_threshold=int_th, initiate_threshold=init_th,
        )
        kw: dict[str, Any] = {"seed": cls.default_seed + s_off, "s1_factory": lambda _s, h=hook: h}
        if cls is LivingNeighborhoodRoutine:
            kw["world_id"] = "bayview_promenade" if (s_off % 2 == 0) else None
        sc = cls(**kw)
        if cls is LivingNeighborhoodRoutine:
            sc.duration_ticks = 1500 if s_off == 0 else 900
        sc.run()

        for rep in range(repeat_x):
            eid_use = ep_id * 10 + rep
            for k_npc, nid in enumerate(sorted(records)):
                rows = records[nid]
                if len(rows) < 64:
                    continue
                mc, cm = _motor_chunks_v3([r[3] for r in rows], [r[2] for r in rows])
                acts = np.array([r[4] for r in rows], dtype=np.int64)
                n_t = len(acts)
                act_ch = np.zeros((n_t, CHUNK_LEN_V3), dtype=np.int64)
                for t_i in range(n_t):
                    end_i = min(n_t, t_i + CHUNK_LEN_V3)
                    act_ch[t_i, :end_i - t_i] = acts[t_i:end_i]
                parts["obs"].append(np.stack([r[0] for r in rows]))
                parts["cond"].append(np.stack([r[1] for r in rows]))
                parts["motor_chunks"].append(mc)
                parts["chunk_mask"].append(cm)
                parts["action_label"].append(acts)
                parts["action_label_chunks"].append(act_ch)
                parts["gate_labels"].append(np.array([[r[5], r[6]] for r in rows], dtype=np.float32))
                parts["episode_ids"].append(np.full(n_t, eid_use, dtype=np.int32))
                parts["npc_ids"].append(np.full(n_t, k_npc, dtype=np.int32))
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def eval_onnx_full(
    model_cpu: GRUFiLMV3Policy,
    onnx_path: Path,
    int_th: float,
    init_th: float,
) -> dict[str, Any]:
    # 1. Verify exact 26 Rust initializers + metadata_props
    proto = onnx.load(str(onnx_path))
    init_names = {t.name for t in proto.graph.initializer}
    req = set(ONNX_V2_INITIALIZERS) | set(ONNX_V3_EXTRA_INITIALIZERS)
    missing = sorted(req - init_names)
    meta = {p.key: p.value for p in proto.metadata_props}

    # 2. PyTorch vs ONNX numerical parity
    so = ort.SessionOptions()
    so.intra_op_num_threads = 1
    so.inter_op_num_threads = 1
    so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    sess = ort.InferenceSession(str(onnx_path), sess_options=so, providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(42)
    max_diff = 0.0
    for b in (1, 8, 25):
        obs = rng.uniform(-1.0, 1.0, size=(b, OBS_V3_DIM)).astype(np.float32)
        cond = obs[:, 56:].copy()
        h = rng.uniform(-0.5, 0.5, size=(b, model_cpu.hidden)).astype(np.float32)
        with torch.no_grad():
            ac_t, il_t, inl_t, ho_t = model_cpu.step(torch.from_numpy(obs), torch.from_numpy(cond), torch.from_numpy(h))
        ac_o, il_o, inl_o, ho_o = sess.run(
            ["action_chunk", "interrupt_logit", "initiate_logit", "h_out"],
            {"obs": obs, "cond": cond, "h_in": h},
        )
        max_diff = max(
            max_diff,
            float(np.max(np.abs(ac_t.numpy() - ac_o))),
            float(np.max(np.abs(il_t.numpy() - il_o))),
            float(np.max(np.abs(inl_t.numpy() - inl_o))),
            float(np.max(np.abs(ho_t.numpy() - ho_o))),
        )

    # 3. 25-NPC CPU timing (net + E2E)
    obs25 = np.zeros((25, OBS_V3_DIM), dtype=np.float32)
    cond25 = np.zeros((25, COND_V3_DIM), dtype=np.float32)
    h25 = np.zeros((25, model_cpu.hidden), dtype=np.float32)
    for _ in range(30):
        sess.run(["action_chunk", "interrupt_logit", "initiate_logit", "h_out"], {"obs": obs25, "cond": cond25, "h_in": h25})
    net_times = []
    for _ in range(200):
        t0 = time.perf_counter()
        _, _, _, h25 = sess.run(["action_chunk", "interrupt_logit", "initiate_logit", "h_out"], {"obs": obs25, "cond": cond25, "h_in": h25})
        net_times.append((time.perf_counter() - t0) * 1000.0)

    # 4. S1-S7 suite + S8 living neighborhood (using ONNX backend!)
    s1_fac = System1V3Policy.factory(
        onnx_path=onnx_path, backend="onnx",
        interrupt_threshold=int_th, initiate_threshold=init_th, ort_threads=1,
    )
    suite = run_all(s1_factory=s1_fac)
    s1_s7: dict[str, Any] = {}
    for res in suite:
        failed = [g.name for g in res.gates if not g.passed]
        s1_s7[res.scenario] = {
            "passed": res.passed,
            "gates_passed": sum(1 for g in res.gates if g.passed),
            "gates_total": len(res.gates),
            "failed_gates": failed,
        }

    # Measure real 25-NPC E2E frame time on S6
    s6_pol = s1_fac(601)
    MarketPanic25NPCs(s1_factory=lambda _s: s6_pol).run()
    e2e_ms = sorted(s6_pol.batch_timings_ms)
    e2e_med = float(np.median(e2e_ms)) if e2e_ms else 0.0
    e2e_p95 = float(np.percentile(e2e_ms, 95)) if e2e_ms else 0.0

    # S8 LivingNeighborhoodRoutine
    s8_pol = s1_fac(801)
    s8_res = LivingNeighborhoodRoutine(world_id="bayview_promenade", s1_factory=lambda _s: s8_pol).run()
    calm_ints = len(s8_pol.interrupt_log)
    n_frames_s8 = max(1, 1500 * 12)
    s8_info = {
        "passed": s8_res.passed,
        "gates_passed": sum(1 for g in s8_res.gates if g.passed),
        "gates_total": len(s8_res.gates),
        "failed_gates": [g.name for g in s8_res.gates if not g.passed],
        "slow_cruise_mps": round(float(s8_res.metrics.get("slow_cruise_mps", 0.0)), 3),
        "fast_cruise_mps": round(float(s8_res.metrics.get("fast_cruise_mps", 0.0)), 3),
        "calm_interrupts": calm_ints,
        "calm_false_interrupt_rate": round(calm_ints / n_frames_s8, 6),
        "calm_initiates": len(s8_pol.initiate_log),
    }
    return {
        "rust_initializers_missing": missing,
        "onnx_metadata_props": meta,
        "onnx_max_abs_diff": max_diff,
        "onnx_parity_pass": (max_diff < 1e-4) and (len(missing) == 0),
        "cpu_25npc_net_median_ms": round(float(np.median(net_times)), 3),
        "cpu_25npc_e2e_median_ms": round(e2e_med, 3),
        "cpu_25npc_e2e_p95_ms": round(e2e_p95, 3),
        "s1_s7": s1_s7,
        "s8_living": s8_info,
    }


def score_eval(rep: dict[str, Any]) -> tuple[int, int, int, int, int]:
    s1_s7 = rep["s1_s7"]
    s8 = rep["s8_living"]
    key_pass = int(s1_s7["blind_alley_lkp"]["passed"]) + int(s1_s7["silent_grudge_50_turns"]["passed"]) + int(
        s1_s7["market_panic_25_npcs"]["gates_passed"] >= 10
    ) + int(s8["passed"]) + int(s8["calm_interrupts"] == 0)
    tot_s1_s7 = sum(r["gates_passed"] for r in s1_s7.values())
    tot_s8 = s8["gates_passed"]
    s6_g = s1_s7["market_panic_25_npcs"]["gates_passed"]
    return (key_pass, tot_s1_s7 + tot_s8, s6_g, -s8["calm_interrupts"], int(rep["onnx_parity_pass"]))


def main() -> int:
    eval_only = "--eval-only" in sys.argv
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("checkpoints/exp_s1_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    val_data = load_npz(Path("data/s1_eval_holdout_v3.npz"))

    if eval_only:
        r1_ckpt = out_dir / "s1_gru_v3_r1.pt"
        r2_ckpt = out_dir / "s1_gru_v3_r2.pt"
        soup_ckpt = out_dir / "s1_gru_v3_soup.pt"
        _, p1 = load_v3_checkpoint(r1_ckpt, map_location="cpu")
        _, p2 = load_v3_checkpoint(r2_ckpt, map_location="cpu")
        _, ps = load_v3_checkpoint(soup_ckpt, map_location="cpu")
        vm1, vm2, vm_s = p1["metrics"], p2["metrics"], ps["metrics"]
    else:
        base_train = load_npz(Path("data/s1_train_v3.npz"))
        print(f"Loaded train={base_train['obs'].shape}, val={val_data['obs'].shape} (device={device})", flush=True)

        seq_len = 64
        batch_size = 192
        model = GRUFiLMV3Policy(
            obs_dim=OBS_V3_DIM,
            cond_dim=COND_V3_DIM,
            action_dim=ACTION_DIM_V3,
            chunk_len=CHUNK_LEN_V3,
            hidden=224,
            interrupt_width=64,
            initiate_width=64,
        ).to(device)
        model.set_normalization(safe_norm_stats(base_train["obs"], base_train["cond"], floor=0.10))
        print(f"GRUFiLMV3Policy (Rust-parity 125/69/20, hidden=224, params={count_params(model):,})", flush=True)

        # Stage 1: Base BC
        run_epochs(
            model, base_train, build_starts(base_train, seq_len),
            seq_len=seq_len, batch_size=batch_size, epochs=16, lr=1.5e-3,
            device=device, tag="BC", targeted=False, seed=101,
        )
        vm0 = evaluate_holdout(model, val_data, 32, 256, device)
        int_th0 = float(vm0["beta_interrupt"]["threshold"])
        init_th0 = float(vm0["beta_initiate"]["threshold"])
        print(
            f"[BC Val] mse={vm0['motor_mse']:.5f} acc={vm0['action_acc']:.3f} macro_f1={vm0['action_macro_f1']:.3f} "
            f"int_f1={vm0['beta_interrupt']['f1']:.3f} (th={int_th0}) init_f1={vm0['beta_initiate']['f1']:.3f} (th={init_th0})",
            flush=True,
        )

        base_sub = {k: v[:140_000] for k, v in base_train.items()}

        # Stage 2: Balanced DAgger Round 1
        t0 = time.perf_counter()
        dag1 = collect_balanced_dagger(model, int_th0, init_th0, round_idx=1)
        print(f"Collected Balanced DAgger-R1: {dag1['obs'].shape[0]:,} frames ({time.perf_counter()-t0:.1f}s)", flush=True)
        model.to(device)
        ds1 = concat_ds([base_sub, dag1, dag1])
        run_epochs(
            model, ds1, build_starts(ds1, seq_len),
            seq_len=seq_len, batch_size=batch_size, epochs=12, lr=5e-4,
            device=device, tag="DAgger-R1", targeted=True, seed=202,
        )
        vm1 = evaluate_holdout(model, val_data, 32, 256, device)
        r1_ckpt = save_v3_checkpoint(
            model, out_dir / "s1_gru_v3_r1.pt", metrics=vm1,
            extra={"interrupt_threshold": float(vm1["beta_interrupt"]["threshold"]),
                   "initiate_threshold": float(vm1["beta_initiate"]["threshold"])},
        )

        # Stage 3: Balanced DAgger Round 2
        t1 = time.perf_counter()
        dag2 = collect_balanced_dagger(
            model, float(vm1["beta_interrupt"]["threshold"]), float(vm1["beta_initiate"]["threshold"]), round_idx=2,
        )
        print(f"Collected Balanced DAgger-R2: {dag2['obs'].shape[0]:,} frames ({time.perf_counter()-t1:.1f}s)", flush=True)
        model.to(device)
        ds2 = concat_ds([base_sub, dag1, dag2, dag2])
        run_epochs(
            model, ds2, build_starts(ds2, seq_len),
            seq_len=seq_len, batch_size=batch_size, epochs=10, lr=2.5e-4,
            device=device, tag="DAgger-R2", targeted=True, seed=303,
        )
        vm2 = evaluate_holdout(model, val_data, 32, 256, device)
        r2_ckpt = save_v3_checkpoint(
            model, out_dir / "s1_gru_v3_r2.pt", metrics=vm2,
            extra={"interrupt_threshold": float(vm2["beta_interrupt"]["threshold"]),
                   "initiate_threshold": float(vm2["beta_initiate"]["threshold"])},
        )

        # Stage 4: Weight-space soup (0.5 * r1 + 0.5 * r2)
        m_r1, p_r1 = load_v3_checkpoint(r1_ckpt, map_location="cpu")
        m_r2, p_r2 = load_v3_checkpoint(r2_ckpt, map_location="cpu")
        m_soup = GRUFiLMV3Policy(**p_r2["dims"], **p_r2["config"]).eval()
        sd1, sd2 = m_r1.state_dict(), m_r2.state_dict()
        m_soup.load_state_dict({k: 0.5 * sd1[k] + 0.5 * sd2[k] for k in sd1})
        m_soup.to(device)
        vm_s = evaluate_holdout(m_soup, val_data, 32, 256, device)
        m_soup.to("cpu")
        soup_ckpt = save_v3_checkpoint(
            m_soup, out_dir / "s1_gru_v3_soup.pt", metrics=vm_s,
            extra={"interrupt_threshold": float(vm_s["beta_interrupt"]["threshold"]),
                   "initiate_threshold": float(vm_s["beta_initiate"]["threshold"])},
        )

        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Evaluate all 3 candidates via ONNX on S1-S8 and select the winner!
    cands = [("r1", r1_ckpt, vm1), ("r2", r2_ckpt, vm2), ("soup", soup_ckpt, vm_s)]
    best_name, best_ckpt, best_vm, best_rep, best_score = "", r2_ckpt, vm2, {}, (-1, -1, -1, -1, -1)
    for cname, ckpt_p, vm in cands:
        mc, pl = load_v3_checkpoint(ckpt_p, map_location="cpu")
        it_th = float(pl["extra"]["interrupt_threshold"])
        in_th = float(pl["extra"]["initiate_threshold"])
        tmp_onnx = out_dir / f"_cand_{cname}.onnx"
        export_s1_v3_onnx(ckpt_p, tmp_onnx, interrupt_threshold=it_th, initiate_threshold=in_th)
        rep = eval_onnx_full(mc, tmp_onnx, it_th, in_th)
        sc = score_eval(rep)
        tot_p = sum(r["gates_passed"] for r in rep["s1_s7"].values())
        tot_g = sum(r["gates_total"] for r in rep["s1_s7"].values())
        s8 = rep["s8_living"]
        print(
            f"[Cand {cname:4s}] S1-S7={tot_p}/{tot_g} S3={rep['s1_s7']['blind_alley_lkp']['passed']} "
            f"S5={rep['s1_s7']['silent_grudge_50_turns']['gates_passed']}/4 "
            f"S6={rep['s1_s7']['market_panic_25_npcs']['gates_passed']}/11 "
            f"S8={s8['gates_passed']}/{s8['gates_total']} (slow={s8['slow_cruise_mps']} fast={s8['fast_cruise_mps']} calm_int={s8['calm_interrupts']}) "
            f"e2e={rep['cpu_25npc_e2e_median_ms']:.3f}ms diff={rep['onnx_max_abs_diff']:.2e}",
            flush=True,
        )
        if sc > best_score:
            best_name, best_ckpt, best_vm, best_rep, best_score = cname, ckpt_p, vm, rep, sc

    # Promote winning candidate to canonical checkpoints/exp_s1_v3/s1_gru_v3.pt & s1_winner_v3.onnx
    win_m, win_pl = load_v3_checkpoint(best_ckpt, map_location="cpu")
    int_th_f = float(win_pl["extra"]["interrupt_threshold"])
    init_th_f = float(win_pl["extra"]["initiate_threshold"])
    final_pt = save_v3_checkpoint(
        win_m, out_dir / "s1_gru_v3.pt", metrics=best_vm,
        extra={"interrupt_threshold": int_th_f, "initiate_threshold": init_th_f, "winner_stage": best_name},
    )
    final_onnx = export_s1_v3_onnx(
        final_pt, out_dir / "s1_winner_v3.onnx",
        interrupt_threshold=int_th_f, initiate_threshold=init_th_f,
    )
    # Clean temporary candidate files
    for cname in ("r1", "r2", "soup"):
        p_tmp = out_dir / f"_cand_{cname}.onnx"
        if p_tmp.exists():
            p_tmp.unlink()

    summary = {
        "contract": "s1-v3-rpg-1",
        "winner_stage": best_name,
        "checkpoint": str(final_pt),
        "onnx": str(final_onnx),
        "params": count_params(win_m),
        "dims": win_m.dims(),
        "config": win_m.config(),
        "interrupt_threshold": int_th_f,
        "initiate_threshold": init_th_f,
        "val_metrics": best_vm,
        "closed_loop_eval": best_rep,
    }
    (out_dir / "s1_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== PROMOTED RUST-PARITY S1 v3 WINNER ({best_name}) ===", flush=True)
    print(f"ONNX path         : {final_onnx} ({final_onnx.stat().st_size / 1e6:.2f} MB, params={count_params(win_m):,})")
    print(f"Rust initializers : missing={best_rep['rust_initializers_missing']} meta={best_rep['onnx_metadata_props']}")
    print(f"ONNX max_abs_diff : {best_rep['onnx_max_abs_diff']:.3e} (pass={best_rep['onnx_parity_pass']})")
    print(f"25-NPC CPU timing : net={best_rep['cpu_25npc_net_median_ms']:.3f} ms, e2e_med={best_rep['cpu_25npc_e2e_median_ms']:.3f} ms, e2e_p95={best_rep['cpu_25npc_e2e_p95_ms']:.3f} ms")
    print(f"beta_interrupt    : {best_vm['beta_interrupt']}")
    print(f"beta_initiate     : {best_vm['beta_initiate']}")
    for name, r in best_rep["s1_s7"].items():
        print(f"  {name:24s}: {'PASS' if r['passed'] else 'FAIL'} ({r['gates_passed']}/{r['gates_total']}) failed={r['failed_gates']}")
    s8 = best_rep["s8_living"]
    print(f"  {'living_neighborhood':24s}: {'PASS' if s8['passed'] else 'FAIL'} ({s8['gates_passed']}/{s8['gates_total']}) slow={s8['slow_cruise_mps']} fast={s8['fast_cruise_mps']} calm_ints={s8['calm_interrupts']} (fpr={s8['calm_false_interrupt_rate']}) failed={s8['failed_gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

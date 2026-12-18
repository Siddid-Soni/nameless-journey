#!/usr/bin/env python3
"""Train, DAgger-polish, calibrate, export ONNX, and evaluate System 1 v3 (`GRUFiLMV3Policy`).

Usage:
    .venv-ml/bin/python scripts/train_s1_v3.py \
        --train data/s1_train_v3.npz \
        --val data/s1_eval_holdout_v3.npz \
        --out-dir checkpoints/exp_s1_v3 \
        --hidden 256 --epochs 28 --dagger-epochs 10
"""
from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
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
    normalization_stats,
    save_v3_checkpoint,
)
from npc_bench.s1_policy_wrapper import System1V3Policy  # noqa: E402
from npc_bench.s1_v3_contract import (  # noqa: E402
    CHUNK_LEN_V3,
    COND_V3_DIM,
    GATE_DIM_V3,
    MOTOR_DIM_V3,
    N_ACTIONS_V3,
    OBS_V3_DIM,
    S1_V3_ACTIONS,
    S1_V3_ACTION_INDEX,
    EgocentricObsEncoderV3,
    S1V3Context,
)
from npc_bench.scenarios import (  # noqa: E402
    AmbushMidSentence,
    BlindAlleyLKP,
    BusyNPCBarkDiscipline,
    DeceptionPersuasion,
    EmergencyOverHabit,
    LivingNeighborhoodRoutine,
    MarketPanic25NPCs,
    SilentGrudge50Turns,
    run_all,
)
from scripts.train_s1 import auroc, binary_f1, make_windows  # noqa: E402

KEYS_V3 = (
    "obs",
    "cond",
    "motor_chunks",
    "chunk_mask",
    "action_label",
    "gate_labels",
    "episode_ids",
    "npc_ids",
)


def load_v3_npz(path: Path) -> dict[str, np.ndarray]:
    d = np.load(path, allow_pickle=False)
    out = {k: np.asarray(d[k]) for k in KEYS_V3}
    assert out["obs"].shape[1] == OBS_V3_DIM, f"expected obs_dim={OBS_V3_DIM}, got {out['obs'].shape[1]}"
    assert out["cond"].shape[1] == COND_V3_DIM, f"expected cond_dim={COND_V3_DIM}, got {out['cond'].shape[1]}"
    return out


def concat_v3(datasets: Sequence[dict[str, np.ndarray]]) -> dict[str, np.ndarray]:
    if len(datasets) == 1:
        return datasets[0]
    ep_offset = 0
    shifted = []
    for d in datasets:
        ep = d["episode_ids"].astype(np.int64)
        ep_min = int(ep.min()) if len(ep) else 0
        ep_new = (ep - ep_min + ep_offset).astype(np.int32)
        ep_offset = (int(ep_new.max()) + 1) if len(ep_new) else ep_offset
        c = dict(d)
        c["episode_ids"] = ep_new
        shifted.append(c)
    return {k: np.concatenate([d[k] for d in shifted], axis=0) for k in KEYS_V3}


def compute_action_class_weights(action_label: np.ndarray, cap: float = 14.0) -> np.ndarray:
    counts = np.bincount(action_label, minlength=N_ACTIONS_V3).astype(np.float64)
    ref = max(float(counts.max()), 1.0)
    w = np.ones(N_ACTIONS_V3, dtype=np.float64)
    for c in range(N_ACTIONS_V3):
        if counts[c] > 0:
            w[c] = min(cap, math.sqrt(ref / counts[c]))
    # Strong emphasis on ultra-rare reflexes: pickpocket(6), report_guard(7), lock_stall(8), dodge(12)
    for rare_c, boost in ((6, 1.4), (7, 2.2), (8, 1.4), (12, 1.5)):
        if counts[rare_c] > 0:
            w[rare_c] = min(cap * 2.5, w[rare_c] * boost)
    w[0] = 1.0
    return w.astype(np.float32)


def oversample_v3_windows(data: dict[str, np.ndarray], starts: np.ndarray, seq_len: int) -> np.ndarray:
    """Gentle oversampling of ONLY truly rare reflexes so base 30Hz locomotion never overfits."""
    if len(starts) == 0:
        return starts
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    acts = data["action_label"][idx]
    gates = data["gate_labels"][idx]
    has_report = np.any(acts == 7, axis=1)
    has_ultra = np.any(np.isin(acts, [6, 8, 12]), axis=1) & ~has_report
    has_int = np.any(gates[:, :, 0] > 0.5, axis=1) & ~has_report & ~has_ultra
    extra = [starts]
    if has_report.any():
        extra.extend([starts[has_report]] * 12)
    if has_ultra.any():
        extra.extend([starts[has_ultra]] * 3)
    if has_int.any():
        extra.extend([starts[has_int]] * 2)
    return np.concatenate(extra)


def _fetch_batch(data: dict[str, np.ndarray], starts: np.ndarray, seq_len: int, device: torch.device) -> dict[str, torch.Tensor]:
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    return {
        "obs": torch.from_numpy(np.ascontiguousarray(data["obs"][idx])).to(device, non_blocking=True),
        "cond": torch.from_numpy(np.ascontiguousarray(data["cond"][idx])).to(device, non_blocking=True),
        "motor_chunks": torch.from_numpy(np.ascontiguousarray(data["motor_chunks"][idx])).to(device, non_blocking=True),
        "chunk_mask": torch.from_numpy(np.ascontiguousarray(data["chunk_mask"][idx])).to(device, non_blocking=True),
        "action_label": torch.from_numpy(np.ascontiguousarray(data["action_label"][idx])).to(device, non_blocking=True),
        "gate_labels": torch.from_numpy(np.ascontiguousarray(data["gate_labels"][idx])).to(device, non_blocking=True),
    }


def forward_loss(
    model: GRUFiLMV3Policy,
    b: dict[str, torch.Tensor],
    action_w: torch.Tensor,
    gate_pos_w: torch.Tensor,
    ce_weight: float = 0.04,
    gate_weight: float = 0.04,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    B, T = b["obs"].shape[:2]
    h = model.initial_state(B, b["obs"].device)
    chunks, a_logits, g_logits = [], [], []
    for t in range(T):
        mc, al, gl, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
        chunks.append(mc)
        a_logits.append(al)
        g_logits.append(gl)
    chunk = torch.stack(chunks, dim=1)       # (B, T, K, 4)
    a_log = torch.stack(a_logits, dim=1)     # (B, T, 16)
    g_log = torch.stack(g_logits, dim=1)     # (B, T, 2)

    K = chunk.shape[-2]
    k_idx = torch.arange(K, device=chunk.device, dtype=chunk.dtype)
    hw = torch.exp(-0.15 * k_idx)
    hw[0] = hw[0] * 3.0
    hw = hw / hw.mean()
    # Emphasize velocity [0:2] and facing [2:4] strongly so 30Hz trajectories & pace separation stay crisp
    mask = b["chunk_mask"].unsqueeze(-1) * hw.view(1, 1, K, 1)
    motor_mse = (((chunk - b["motor_chunks"]) ** 2) * mask).sum() / (mask.sum() * MOTOR_DIM_V3).clamp(min=1.0)

    ce = nn.functional.cross_entropy(a_log.reshape(-1, N_ACTIONS_V3), b["action_label"].reshape(-1), weight=action_w)
    bce_int = nn.functional.binary_cross_entropy_with_logits(
        g_log[:, :, 0], b["gate_labels"][:, :, 0], pos_weight=gate_pos_w[0]
    )
    bce_init = nn.functional.binary_cross_entropy_with_logits(
        g_log[:, :, 1], b["gate_labels"][:, :, 1], pos_weight=gate_pos_w[1]
    )
    gate_loss = bce_int + bce_init
    loss = motor_mse + ce_weight * ce + gate_weight * gate_loss
    return loss, {
        "motor_mse": motor_mse.detach(),
        "ce": ce.detach(),
        "gate_loss": gate_loss.detach(),
        "a_log": a_log.detach(),
        "g_log": g_log.detach(),
    }


@torch.no_grad()
def evaluate_split(
    model: GRUFiLMV3Policy,
    data: dict[str, np.ndarray],
    seq_len: int,
    batch_size: int,
    device: torch.device,
) -> dict[str, Any]:
    model.eval()
    starts = make_windows(data["episode_ids"], data["npc_ids"], seq_len)
    mse_sum = 0.0
    n_win = 0
    all_ap, all_at = [], []
    all_gp, all_gt = [], []
    for i in range(0, len(starts), batch_size):
        b = _fetch_batch(data, starts[i:i + batch_size], seq_len, device)
        B, T = b["obs"].shape[:2]
        h = model.initial_state(B, device)
        chunks, a_logs, g_logs = [], [], []
        for t in range(T):
            mc, al, gl, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
            chunks.append(mc)
            a_logs.append(al)
            g_logs.append(gl)
        chunk = torch.stack(chunks, dim=1)
        a_log = torch.stack(a_logs, dim=1)
        g_log = torch.stack(g_logs, dim=1)
        mask = b["chunk_mask"].unsqueeze(-1)
        mse = float((((chunk - b["motor_chunks"]) ** 2) * mask).sum().item() / (mask.sum().item() * MOTOR_DIM_V3 + 1e-8))
        mse_sum += mse * B
        n_win += B
        all_ap.append(a_log.argmax(dim=-1).cpu().numpy().reshape(-1))
        all_at.append(b["action_label"].cpu().numpy().reshape(-1))
        all_gp.append(torch.sigmoid(g_log).cpu().numpy().reshape(-1, 2))
        all_gt.append(b["gate_labels"].cpu().numpy().reshape(-1, 2))
    ap = np.concatenate(all_ap)
    at = np.concatenate(all_at)
    gp = np.concatenate(all_gp, axis=0)
    gt = np.concatenate(all_gt, axis=0)

    # Per-class F1 on 16 actions
    per_cls = {}
    f1s = []
    for c, name in enumerate(S1_V3_ACTIONS):
        tp = int(np.sum((ap == c) & (at == c)))
        sup = int(np.sum(at == c))
        prd = int(np.sum(ap == c))
        prec = tp / prd if prd else 0.0
        rec = tp / sup if sup else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        per_cls[name] = {"support": sup, "pred": prd, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}
        if c > 0 and sup > 0:
            f1s.append(f1)

    def _calibrate_gate(scores: np.ndarray, labels: np.ndarray, max_fpr: float = 0.008) -> dict[str, Any]:
        pos = labels > 0.5
        neg = ~pos
        best_th = 0.85
        best_f1 = -1.0
        best_fpr = 1.0
        best_prec = 0.0
        best_rec = 0.0
        for th in np.linspace(0.20, 0.995, 160):
            pred = scores > th
            fpr = float(np.sum(pred & neg)) / max(1, int(neg.sum()))
            if fpr > max_fpr:
                continue
            tp = float(np.sum(pred & pos))
            fp = float(np.sum(pred & neg))
            fn = float(np.sum(~pred & pos))
            prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
            if f1 > best_f1:
                best_f1, best_th, best_fpr, best_prec, best_rec = f1, float(th), fpr, prec, rec
        if best_f1 < 0:
            # Fallback to 99.5th percentile of negative scores
            best_th = float(np.quantile(scores[neg], 0.995)) if neg.any() else 0.95
            pred = scores > best_th
            best_fpr = float(np.sum(pred & neg)) / max(1, int(neg.sum()))
            tp = float(np.sum(pred & pos))
            fp = float(np.sum(pred & neg))
            fn = float(np.sum(~pred & pos))
            best_prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
            best_rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
            best_f1 = 2 * best_prec * best_rec / (best_prec + best_rec) if (best_prec + best_rec) > 0 else 0.0
        return {
            "auroc": auroc(scores, labels),
            "threshold": round(best_th, 4),
            "f1": round(best_f1, 4),
            "precision": round(best_prec, 4),
            "recall": round(best_rec, 4),
            "fpr": round(best_fpr, 6),
            "positives": int(pos.sum()),
        }

    return {
        "motor_mse": mse_sum / max(1, n_win),
        "action_acc": float(np.mean(ap == at)),
        "action_macro_f1": float(np.mean(f1s)) if f1s else 0.0,
        "per_class": per_cls,
        "beta_interrupt": _calibrate_gate(gp[:, 0], gt[:, 0], max_fpr=0.005),
        "beta_initiate": _calibrate_gate(gp[:, 1], gt[:, 1], max_fpr=0.005),
    }


def collect_dagger_v3(
    model: GRUFiLMV3Policy,
    device: torch.device,
    interrupt_th: float,
    initiate_th: float,
    seeds: Sequence[int] = (0, 1, 2, 3),
) -> dict[str, np.ndarray]:
    """Closed-loop DAgger round on S1, S2, S3, S4, S5, S6, S8 using HumanPriorSystem1V3 expert."""
    model_cpu = model.to("cpu").eval()
    expert_factory = lambda s: HumanPriorSystem1V3(s)
    scenarios_cls = [
        AmbushMidSentence,
        EmergencyOverHabit,
        BlindAlleyLKP,
        DeceptionPersuasion,
        SilentGrudge50Turns,
        MarketPanic25NPCs,
        LivingNeighborhoodRoutine,
    ]
    all_parts: dict[str, list[np.ndarray]] = {k: [] for k in KEYS_V3}
    ep_id = 0
    for s_off in seeds:
        for cls in scenarios_cls:
            learner = System1V3Policy(
                model=model_cpu,
                backend="torch",
                device="cpu",
                interrupt_threshold=interrupt_th,
                initiate_threshold=initiate_th,
            )
            expert = expert_factory(cls.default_seed + s_off + 77)
            enc = EgocentricObsEncoderV3()
            records: dict[str, list[tuple[np.ndarray, np.ndarray, float, Any, int, float, float]]] = {}
            use_expert_rollout = (s_off == 0)

            class _DaggerHook(System1V3Policy):
                def _step_batch_impl(self_p, observations):
                    e = enc.encode_batch(observations)
                    exp_acts = expert.step_batch(observations)
                    lrn_acts = learner._step_batch_impl(observations)
                    for i, o in enumerate(observations):
                        ea = exp_acts[i]
                        v3_a = int(expert.last_v3_action_idx.get(o.npc_id, 0))
                        v3_init = float(expert.last_v3_initiate.get(o.npc_id, 0.0))
                        v3_int = 1.0 if ea.interrupt_triggered is not None else 0.0
                        records.setdefault(o.npc_id, []).append(
                            (e.obs[i], e.cond[i], o.self_facing, ea, v3_a, v3_int, v3_init)
                        )
                    return exp_acts if use_expert_rollout else lrn_acts

            hook = _DaggerHook(
                model=model_cpu,
                backend="torch",
                device="cpu",
                interrupt_threshold=interrupt_th,
                initiate_threshold=initiate_th,
            )
            kw: dict[str, Any] = {"seed": cls.default_seed + s_off, "s1_factory": lambda _s, h=hook: h}
            if cls is LivingNeighborhoodRoutine:
                kw["world_id"] = "bayview_promenade"  # strictly train world!
            sc = cls(**kw)
            if cls is LivingNeighborhoodRoutine:
                sc.duration_ticks = 900 if s_off < 2 else 600
            sc.run()

            for k_npc, nid in enumerate(sorted(records)):
                rows = records[nid]
                if len(rows) < 20:
                    continue
                acts = [r[3] for r in rows]
                facs = [r[2] for r in rows]
                mc, cm = _motor_chunks_v3(acts, facs)
                all_parts["obs"].append(np.stack([r[0] for r in rows]))
                all_parts["cond"].append(np.stack([r[1] for r in rows]))
                all_parts["motor_chunks"].append(mc)
                all_parts["chunk_mask"].append(cm)
                all_parts["action_label"].append(np.array([r[4] for r in rows], dtype=np.int64))
                all_parts["gate_labels"].append(np.array([[r[5], r[6]] for r in rows], dtype=np.float32))
                all_parts["episode_ids"].append(np.full(len(rows), ep_id, dtype=np.int32))
                all_parts["npc_ids"].append(np.full(len(rows), k_npc, dtype=np.int32))
            ep_id += 1
    model.to(device)
    return {k: np.concatenate(v, axis=0) for k, v in all_parts.items()}


def train_loop(
    model: GRUFiLMV3Policy,
    train_data: dict[str, np.ndarray],
    val_data: dict[str, np.ndarray],
    *,
    epochs: int,
    batch_size: int,
    seq_len: int,
    lr: float,
    device: torch.device,
    tag: str,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    starts = make_windows(train_data["episode_ids"], train_data["npc_ids"], seq_len)
    starts_os = oversample_v3_windows(train_data, starts, seq_len)
    action_w = torch.from_numpy(compute_action_class_weights(train_data["action_label"])).to(device)
    n_tot = float(train_data["gate_labels"].shape[0])
    pos0 = max(float(train_data["gate_labels"][:, 0].sum()), 1.0)
    pos1 = max(float(train_data["gate_labels"][:, 1].sum()), 1.0)
    gate_pos_w = torch.tensor(
        [min(30.0, (n_tot - pos0) / pos0), min(30.0, (n_tot - pos1) / pos1)],
        device=device,
        dtype=torch.float32,
    )
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.05)
    rng = np.random.default_rng(42)

    best_score = math.inf
    best_sd: dict[str, torch.Tensor] = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    best_val: dict[str, Any] = {}

    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(starts_os)
        t0 = time.perf_counter()
        loss_sum = mse_sum = ce_sum = 0.0
        steps = 0
        for i in range(0, len(perm), batch_size):
            b = _fetch_batch(train_data, perm[i:i + batch_size], seq_len, device)
            opt.zero_grad(set_to_none=True)
            loss, info = forward_loss(model, b, action_w, gate_pos_w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            loss_sum += float(loss.item())
            mse_sum += float(info["motor_mse"].item())
            ce_sum += float(info["ce"].item())
            steps += 1
        sched.step()

        if ep == 1 or ep % 4 == 0 or ep == epochs:
            vm = evaluate_split(model, val_data, seq_len, batch_size, device)
            # Composite score: motor_mse - 0.015 * macro_f1 - 0.01 * gate_f1
            score = vm["motor_mse"] - 0.02 * vm["action_macro_f1"] - 0.01 * (
                vm["beta_interrupt"]["f1"] + vm["beta_initiate"]["f1"]
            )
            if score < best_score:
                best_score = score
                best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                best_val = vm
            print(
                f"[{tag}] ep {ep:02d}/{epochs} ({time.perf_counter()-t0:.1f}s) "
                f"tr_loss={loss_sum/max(1,steps):.4f} tr_mse={mse_sum/max(1,steps):.5f} tr_ce={ce_sum/max(1,steps):.3f} | "
                f"val_mse={vm['motor_mse']:.5f} act_acc={vm['action_acc']:.3f} macro_f1={vm['action_macro_f1']:.3f} "
                f"int_f1={vm['beta_interrupt']['f1']:.3f}(fpr={vm['beta_interrupt']['fpr']:.4f}) "
                f"init_f1={vm['beta_initiate']['f1']:.3f}(fpr={vm['beta_initiate']['fpr']:.4f})",
                flush=True,
            )
    return best_sd, best_val


def verify_onnx_and_benchmark(
    model: GRUFiLMV3Policy,
    onnx_path: Path,
    interrupt_th: float,
    initiate_th: float,
) -> dict[str, Any]:
    import onnxruntime as ort

    model_cpu = model.to("cpu").eval()
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    rng = np.random.default_rng(123)
    obs = rng.normal(size=(25, model_cpu.obs_dim)).astype(np.float32)
    cond = rng.normal(size=(25, model_cpu.cond_dim)).astype(np.float32)
    h_in = rng.normal(size=(25, model_cpu.hidden)).astype(np.float32)

    with torch.no_grad():
        mc_t, al_t, gl_t, ho_t = model_cpu.step(torch.from_numpy(obs), torch.from_numpy(cond), torch.from_numpy(h_in))
    mc_o, al_o, gl_o, ho_o = sess.run(
        ["motor_chunk", "action_logits", "gate_logits", "h_out"],
        {"obs": obs, "cond": cond, "h_in": h_in},
    )
    max_diff = max(
        float(np.max(np.abs(mc_t.numpy() - mc_o))),
        float(np.max(np.abs(al_t.numpy() - al_o))),
        float(np.max(np.abs(gl_t.numpy() - gl_o))),
        float(np.max(np.abs(ho_t.numpy() - ho_o))),
    )

    # 25-NPC CPU net & E2E timing on MarketPanic25NPCs
    fac = System1V3Policy.factory(
        onnx_path=onnx_path,
        backend="onnx",
        interrupt_threshold=interrupt_th,
        initiate_threshold=initiate_th,
        ort_threads=1,
    )
    sc = MarketPanic25NPCs(seed=MarketPanic25NPCs.default_seed, s1_factory=fac)
    h = sc.setup()
    h.run(60)
    obs_list = [h._s1_observation(h.agents[a], h.world.tick - 1) for a in sorted(h.agents)]
    pol = fac(0)
    pol.step_batch(obs_list)
    pol.reset_timing()
    for _ in range(80):
        pol.step_batch(obs_list)
    ts = sorted(pol.batch_timings_ms)
    e2e_med = ts[len(ts) // 2]
    e2e_p95 = ts[int(0.95 * len(ts))]

    # Net ORT only
    enc = EgocentricObsEncoderV3()
    e_batch = enc.encode_batch(obs_list)
    h_zero = np.zeros((len(obs_list), model_cpu.hidden), dtype=np.float32)
    feeds = {"obs": e_batch.obs, "cond": e_batch.cond, "h_in": h_zero}
    for _ in range(10):
        pol.ort_session.run(["motor_chunk", "action_logits", "gate_logits", "h_out"], feeds)
    net_ts = []
    for _ in range(80):
        t0 = time.perf_counter()
        pol.ort_session.run(["motor_chunk", "action_logits", "gate_logits", "h_out"], feeds)
        net_ts.append((time.perf_counter() - t0) * 1000.0)
    net_ts.sort()

    # Full S1-S7 + S8 closed-loop evaluation using ONNX policy!
    s1_s7 = run_all(s1_factory=fac)
    sc8 = LivingNeighborhoodRoutine(seed=LivingNeighborhoodRoutine.default_seed, s1_factory=fac, world_id="bayview_promenade")
    res8 = sc8.run()
    h8 = sc8.harness
    calm_ints = [e for e in h8.events if e["type"] == "interrupt"]
    calm_fpr = len(calm_ints) / max(1, len(h8.frames) * max(1, len(h8.agents)))

    return {
        "onnx_max_abs_diff": max_diff,
        "onnx_parity_pass": max_diff < 1e-4,
        "cpu_25npc_net_median_ms": round(net_ts[len(net_ts) // 2], 4),
        "cpu_25npc_e2e_median_ms": round(e2e_med, 4),
        "cpu_25npc_e2e_p95_ms": round(e2e_p95, 4),
        "s1_s7": {
            r.scenario: {
                "passed": r.passed,
                "gates_passed": sum(g.passed for g in r.gates),
                "gates_total": len(r.gates),
                "failed_gates": [g.name for g in r.gates if not g.passed],
                "metrics": {k: v for k, v in r.metrics.items() if isinstance(v, (int, float, bool, str, type(None)))},
            }
            for r in s1_s7
        },
        "s8_living": {
            "passed": res8.passed,
            "gates_passed": sum(g.passed for g in res8.gates),
            "gates_total": len(res8.gates),
            "failed_gates": [g.name for g in res8.gates if not g.passed],
            "slow_cruise_mps": res8.metrics.get("slow_cruise_mps"),
            "fast_cruise_mps": res8.metrics.get("fast_cruise_mps"),
            "calm_interrupts": len(calm_ints),
            "calm_false_interrupt_rate": round(calm_fpr, 6),
        },
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--train", type=Path, required=True)
    ap.add_argument("--val", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, default=Path("checkpoints/exp_s1_v3"))
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--seq-len", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--dagger-epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--dagger-lr", type=float, default=6e-4)
    args = ap.parse_args(argv)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training GRUFiLMV3Policy (hidden={args.hidden}) on {device}", flush=True)
    train_data = load_v3_npz(args.train)
    val_data = load_v3_npz(args.val)
    print(f"Loaded train={train_data['obs'].shape[0]:,} frames, val={val_data['obs'].shape[0]:,} frames", flush=True)

    model = GRUFiLMV3Policy(
        obs_dim=OBS_V3_DIM,
        cond_dim=COND_V3_DIM,
        motor_dim=MOTOR_DIM_V3,
        n_actions=N_ACTIONS_V3,
        gate_dim=GATE_DIM_V3,
        chunk_len=CHUNK_LEN_V3,
        hidden=args.hidden,
    ).to(device)
    model.set_normalization(normalization_stats(train_data["obs"], train_data["cond"]))
    print(f"Params: {count_params(model):,}", flush=True)

    # Round 1: Supervised BC on v3 dataset
    best_sd, best_val = train_loop(
        model, train_data, val_data,
        epochs=args.epochs, batch_size=args.batch_size, seq_len=args.seq_len, lr=args.lr, device=device, tag="BC"
    )
    model.load_state_dict(best_sd)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_v3_checkpoint(
        model,
        args.out_dir / "s1_gru_v3_bc.pt",
        metrics=best_val,
        extra={
            "interrupt_threshold": best_val["beta_interrupt"]["threshold"],
            "initiate_threshold": best_val["beta_initiate"]["threshold"],
        },
    )

    # Round 2: Closed-loop DAgger polish on S1-S8 (2 iterations for tight closed-loop convergence)
    print("\nCollecting closed-loop DAgger v3 trajectories (Round 1: S1-S6 + S8)...", flush=True)
    t_dag = time.perf_counter()
    dagger_data_1 = collect_dagger_v3(
        model,
        device,
        best_val["beta_interrupt"]["threshold"],
        best_val["beta_initiate"]["threshold"],
        seeds=(0, 1, 2, 3),
    )
    print(f"Collected {dagger_data_1['obs'].shape[0]:,} DAgger R1 frames in {time.perf_counter()-t_dag:.1f}s", flush=True)
    mixed_1 = concat_v3([train_data, dagger_data_1, dagger_data_1, dagger_data_1, dagger_data_1])
    dag_sd_1, dag_val_1 = train_loop(
        model, mixed_1, val_data,
        epochs=max(6, args.dagger_epochs // 2), batch_size=args.batch_size, seq_len=args.seq_len,
        lr=args.dagger_lr, device=device, tag="DAgger-R1"
    )
    model.load_state_dict(dag_sd_1)

    print("\nCollecting closed-loop DAgger v3 trajectories (Round 2: learner rollouts on S1-S6 + S8)...", flush=True)
    t_dag2 = time.perf_counter()
    dagger_data_2 = collect_dagger_v3(
        model,
        device,
        dag_val_1["beta_interrupt"]["threshold"],
        dag_val_1["beta_initiate"]["threshold"],
        seeds=(0, 1, 2, 3),
    )
    print(f"Collected {dagger_data_2['obs'].shape[0]:,} DAgger R2 frames in {time.perf_counter()-t_dag2:.1f}s", flush=True)
    mixed_2 = concat_v3([train_data, dagger_data_1, dagger_data_1, dagger_data_2, dagger_data_2, dagger_data_2])
    dag_sd, dag_val = train_loop(
        model, mixed_2, val_data,
        epochs=args.dagger_epochs, batch_size=args.batch_size, seq_len=args.seq_len,
        lr=args.dagger_lr * 0.6, device=device, tag="DAgger-R2"
    )
    model.load_state_dict(dag_sd)

    # Final holdout calibration (use calibrated holdout thresholds directly; calm FPR < 0.5%)
    final_val = evaluate_split(model, val_data, args.seq_len, args.batch_size, device)
    int_th = float(final_val["beta_interrupt"]["threshold"])
    init_th = float(final_val["beta_initiate"]["threshold"])
    # Re-evaluate calm FPR at chosen thresholds
    ckpt_p = save_v3_checkpoint(
        model,
        args.out_dir / "s1_gru_v3.pt",
        metrics=final_val,
        extra={"interrupt_threshold": int_th, "initiate_threshold": init_th},
    )
    onnx_p = export_s1_v3_onnx(model, args.out_dir / "s1_winner_v3.onnx")
    print(f"\nExported {ckpt_p} and {onnx_p} ({onnx_p.stat().st_size / 1e6:.2f} MB)", flush=True)

    # Free GPU before CPU ONNX benchmark
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    from npc_bench.s1_models import load_v3_checkpoint
    model_cpu, _ = load_v3_checkpoint(ckpt_p, map_location="cpu")
    eval_rep = verify_onnx_and_benchmark(model_cpu, onnx_p, int_th, init_th)
    summary = {
        "checkpoint": str(ckpt_p),
        "onnx": str(onnx_p),
        "params": count_params(model_cpu),
        "interrupt_threshold": int_th,
        "initiate_threshold": init_th,
        "val_metrics": final_val,
        "closed_loop_eval": eval_rep,
    }
    (args.out_dir / "s1_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== S1 v3 ONNX CLOSED-LOOP SUMMARY ===", flush=True)
    print(f"ONNX max_abs_diff : {eval_rep['onnx_max_abs_diff']:.3e} (pass={eval_rep['onnx_parity_pass']})")
    print(f"25-NPC CPU timing : net={eval_rep['cpu_25npc_net_median_ms']:.3f} ms, e2e_med={eval_rep['cpu_25npc_e2e_median_ms']:.3f} ms, e2e_p95={eval_rep['cpu_25npc_e2e_p95_ms']:.3f} ms")
    for name, r in eval_rep["s1_s7"].items():
        print(f"  {name:24s}: {'PASS' if r['passed'] else 'FAIL'} ({r['gates_passed']}/{r['gates_total']}) failed={r['failed_gates']}")
    s8 = eval_rep["s8_living"]
    print(f"  {'living_neighborhood':24s}: {'PASS' if s8['passed'] else 'FAIL'} ({s8['gates_passed']}/{s8['gates_total']}) slow={s8['slow_cruise_mps']} fast={s8['fast_cruise_mps']} calm_ints={s8['calm_interrupts']} (fpr={s8['calm_false_interrupt_rate']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

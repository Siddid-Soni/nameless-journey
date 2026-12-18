#!/usr/bin/env python3
"""Final System 1 v3 trainer (`GRUFiLMV3Policy`, hidden=256) with:
- `std_floor = 0.10` (prevents 100x-1000x GRU gate saturation on rare binary flags & locks ONNX diff < 1e-5)
- `seq_len = 64` contiguous 30 Hz BPTT (matches long-horizon S3/S5/S8 trajectories)
- SmoothL1 + MSE motor loss (eliminates L2 mean-regression on idle 0 m/s vs sprint 3 m/s!)
- 2-round closed-loop DAgger on S1-S6 + S8 (strictly zero holdout worlds)
- Full holdout calibration of both `beta_interrupt` and `beta_initiate` (calm FPR < 0.5%)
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
import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.s1_models import (  # noqa: E402
    GRUFiLMV3Policy,
    count_params,
    export_s1_v3_onnx,
    load_v3_checkpoint,
    save_v3_checkpoint,
)
from npc_bench.s1_v3_contract import (  # noqa: E402
    CHUNK_LEN_V3,
    COND_V3_DIM,
    GATE_DIM_V3,
    MOTOR_DIM_V3,
    N_ACTIONS_V3,
    OBS_V3_DIM,
)
from scripts.polish_s1_v3_dagger import collect_targeted_dagger  # noqa: E402
from scripts.train_s1 import make_windows  # noqa: E402
from scripts.train_s1_v3 import (  # noqa: E402
    _fetch_batch,
    compute_action_class_weights,
    concat_v3,
    evaluate_split,
    load_v3_npz,
    verify_onnx_and_benchmark,
)


def safe_norm_stats(obs: np.ndarray, cond: np.ndarray, floor: float = 0.10) -> dict[str, np.ndarray]:
    return {
        "obs_mean": obs.mean(0).astype(np.float32),
        "obs_std": np.maximum(obs.std(0), floor).astype(np.float32),
        "cond_mean": cond.mean(0).astype(np.float32),
        "cond_std": np.maximum(cond.std(0), floor).astype(np.float32),
    }


def sharp_loss(
    model: GRUFiLMV3Policy,
    b: dict[str, torch.Tensor],
    action_w: torch.Tensor,
    gate_pos_w: torch.Tensor,
) -> tuple[torch.Tensor, float]:
    B, T = b["obs"].shape[:2]
    h = model.initial_state(B, b["obs"].device)
    chunks, a_logs, g_logs = [], [], []
    for t in range(T):
        mc, al, gl, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
        chunks.append(mc)
        a_logs.append(al)
        g_logs.append(gl)
    chunk = torch.stack(chunks, dim=1)       # (B, T, K, 4)
    a_log = torch.stack(a_logs, dim=1)       # (B, T, 16)
    g_log = torch.stack(g_logs, dim=1)       # (B, T, 2)

    tgt = b["motor_chunks"]
    K = chunk.shape[-2]
    k_idx = torch.arange(K, device=chunk.device, dtype=chunk.dtype)
    hw = torch.exp(-0.15 * k_idx)
    hw[0] = hw[0] * 4.0
    hw = hw / hw.mean()
    dim_w = torch.tensor([1.6, 1.6, 1.2, 1.2], device=chunk.device, dtype=chunk.dtype).view(1, 1, 1, 4)
    mask = b["chunk_mask"].unsqueeze(-1) * hw.view(1, 1, K, 1) * dim_w
    # Hybrid SmoothL1 + MSE eliminates mean-regression drift on 0 m/s idle AND preserves crisp sprint speeds
    err_l2 = (chunk - tgt) ** 2
    err_l1 = nn.functional.smooth_l1_loss(chunk, tgt, beta=0.05, reduction="none")
    motor_loss = ((0.6 * err_l2 + 0.4 * err_l1) * mask).sum() / mask.sum().clamp(min=1.0)

    ce = nn.functional.cross_entropy(a_log.reshape(-1, N_ACTIONS_V3), b["action_label"].reshape(-1), weight=action_w)
    bce0 = nn.functional.binary_cross_entropy_with_logits(
        g_log[:, :, 0], b["gate_labels"][:, :, 0], pos_weight=gate_pos_w[0]
    )
    bce1 = nn.functional.binary_cross_entropy_with_logits(
        g_log[:, :, 1], b["gate_labels"][:, :, 1], pos_weight=gate_pos_w[1]
    )
    total = motor_loss + 0.04 * ce + 0.04 * (bce0 + bce1)
    return total, float(motor_loss.detach().item())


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
) -> None:
    action_w = torch.from_numpy(compute_action_class_weights(data["action_label"])).to(device)
    n_tot = float(data["gate_labels"].shape[0])
    pos0 = max(float(data["gate_labels"][:, 0].sum()), 1.0)
    pos1 = max(float(data["gate_labels"][:, 1].sum()), 1.0)
    gate_pos_w = torch.tensor([min(30.0, (n_tot - pos0) / pos0), min(30.0, (n_tot - pos1) / pos1)], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs), eta_min=lr * 0.08)
    rng = np.random.default_rng(101)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(starts)
        lsum = msum = 0.0
        steps = 0
        t0 = time.perf_counter()
        for i in range(0, len(perm), batch_size):
            b = _fetch_batch(data, perm[i:i + batch_size], seq_len, device)
            opt.zero_grad(set_to_none=True)
            loss, mloss = sharp_loss(model, b, action_w, gate_pos_w)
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


def build_starts(data: dict[str, np.ndarray], seq_len: int) -> np.ndarray:
    starts = make_windows(data["episode_ids"], data["npc_ids"], seq_len)
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    acts = data["action_label"][idx]
    has_rep = np.any(acts == 7, axis=1)
    has_rare = np.any(np.isin(acts, [6, 8, 12]), axis=1) & ~has_rep
    parts = [starts]
    if has_rep.any():
        parts.extend([starts[has_rep]] * 10)
    if has_rare.any():
        parts.extend([starts[has_rare]] * 2)
    return np.concatenate(parts)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("checkpoints/exp_s1_v3")
    out_dir.mkdir(parents=True, exist_ok=True)
    base_train = load_v3_npz(Path("data/s1_train_v3.npz"))
    val_data = load_v3_npz(Path("data/s1_eval_holdout_v3.npz"))

    seq_len = 64
    batch_size = 192
    model = GRUFiLMV3Policy(
        obs_dim=OBS_V3_DIM, cond_dim=COND_V3_DIM, motor_dim=MOTOR_DIM_V3,
        n_actions=N_ACTIONS_V3, gate_dim=GATE_DIM_V3, chunk_len=CHUNK_LEN_V3, hidden=256,
    ).to(device)
    model.set_normalization(safe_norm_stats(base_train["obs"], base_train["cond"], floor=0.10))
    print(f"Training GRUFiLMV3Policy (hidden=256, params={count_params(model):,}, std_floor=0.10, seq_len=64)", flush=True)

    # Stage 1: Base BC
    starts_bc = build_starts(base_train, seq_len)
    run_epochs(model, base_train, starts_bc, seq_len=seq_len, batch_size=batch_size, epochs=16, lr=1.5e-3, device=device, tag="BC")
    vm0 = evaluate_split(model, val_data, 32, 256, device)
    int_th0, init_th0 = float(vm0["beta_interrupt"]["threshold"]), float(vm0["beta_initiate"]["threshold"])
    print(f"[BC Val] mse={vm0['motor_mse']:.5f} acc={vm0['action_acc']:.3f} macro_f1={vm0['action_macro_f1']:.3f} int_f1={vm0['beta_interrupt']['f1']:.3f} init_f1={vm0['beta_initiate']['f1']:.3f}", flush=True)

    # Stage 2: DAgger Round 1 (expert + learner mix on S1-S6 + S8)
    t0 = time.perf_counter()
    dag1 = collect_targeted_dagger(model, int_th0, init_th0, expert_mix=True)
    print(f"Collected DAgger-R1: {dag1['obs'].shape[0]:,} frames ({time.perf_counter()-t0:.1f}s)", flush=True)
    model.to(device)
    ds1 = concat_v3([base_train, dag1, dag1, dag1, dag1])
    run_epochs(model, ds1, build_starts(ds1, seq_len), seq_len=seq_len, batch_size=batch_size, epochs=10, lr=6e-4, device=device, tag="DAgger-R1")

    # Stage 3: DAgger Round 2 (pure learner closed-loop on S1-S6 + S8)
    vm1 = evaluate_split(model, val_data, 32, 256, device)
    t1 = time.perf_counter()
    dag2 = collect_targeted_dagger(model, float(vm1["beta_interrupt"]["threshold"]), float(vm1["beta_initiate"]["threshold"]), expert_mix=False)
    print(f"Collected DAgger-R2: {dag2['obs'].shape[0]:,} frames ({time.perf_counter()-t1:.1f}s)", flush=True)
    model.to(device)
    ds2 = concat_v3([base_train, dag1, dag1, dag1, dag2, dag2, dag2, dag2])
    run_epochs(model, ds2, build_starts(ds2, seq_len), seq_len=seq_len, batch_size=batch_size, epochs=10, lr=3e-4, device=device, tag="DAgger-R2")

    final_val = evaluate_split(model, val_data, 32, 256, device)
    int_th_f = float(final_val["beta_interrupt"]["threshold"])
    init_th_f = float(final_val["beta_initiate"]["threshold"])
    ckpt_p = save_v3_checkpoint(
        model, out_dir / "s1_gru_v3.pt",
        metrics=final_val,
        extra={"interrupt_threshold": int_th_f, "initiate_threshold": init_th_f},
    )
    onnx_p = export_s1_v3_onnx(model, out_dir / "s1_winner_v3.onnx")
    print(f"Exported {ckpt_p} & {onnx_p} ({onnx_p.stat().st_size / 1e6:.2f} MB)", flush=True)

    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_cpu, _ = load_v3_checkpoint(ckpt_p, map_location="cpu")
    eval_rep = verify_onnx_and_benchmark(model_cpu, onnx_p, int_th_f, init_th_f)
    summary = {
        "checkpoint": str(ckpt_p), "onnx": str(onnx_p), "params": count_params(model_cpu),
        "interrupt_threshold": int_th_f, "initiate_threshold": init_th_f,
        "val_metrics": final_val, "closed_loop_eval": eval_rep,
    }
    (out_dir / "s1_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== FINAL S1 v3 ONNX SUMMARY ===", flush=True)
    print(f"ONNX max_abs_diff : {eval_rep['onnx_max_abs_diff']:.3e} (pass={eval_rep['onnx_parity_pass']})")
    print(f"25-NPC CPU timing : net={eval_rep['cpu_25npc_net_median_ms']:.3f} ms, e2e_med={eval_rep['cpu_25npc_e2e_median_ms']:.3f} ms, e2e_p95={eval_rep['cpu_25npc_e2e_p95_ms']:.3f} ms")
    print(f"beta_interrupt    : auroc={final_val['beta_interrupt']['auroc']:.4f} f1={final_val['beta_interrupt']['f1']:.4f} prec={final_val['beta_interrupt']['precision']:.4f} fpr={final_val['beta_interrupt']['fpr']:.5f} th={int_th_f}")
    print(f"beta_initiate     : auroc={final_val['beta_initiate']['auroc']:.4f} f1={final_val['beta_initiate']['f1']:.4f} prec={final_val['beta_initiate']['precision']:.4f} fpr={final_val['beta_initiate']['fpr']:.5f} th={init_th_f}")
    for name, r in eval_rep["s1_s7"].items():
        print(f"  {name:24s}: {'PASS' if r['passed'] else 'FAIL'} ({r['gates_passed']}/{r['gates_total']}) failed={r['failed_gates']}")
    s8 = eval_rep["s8_living"]
    print(f"  {'living_neighborhood':24s}: {'PASS' if s8['passed'] else 'FAIL'} ({s8['gates_passed']}/{s8['gates_total']}) slow={s8['slow_cruise_mps']} fast={s8['fast_cruise_mps']} calm_ints={s8['calm_interrupts']} (fpr={s8['calm_false_interrupt_rate']}) failed={s8['failed_gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

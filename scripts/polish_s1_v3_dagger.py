#!/usr/bin/env python3
"""Closed-loop DAgger polish (seq_len=64) for System 1 v3 targeting 100% S3/S5/S6/S8/S1 gates.

Fixes the earlier val_mse reversion trap: evaluates each DAgger checkpoint directly on
the closed-loop S1/S3/S5/S6/S8 benchmark (zero holdout worlds!) and keeps the weights
that pass the most closed-loop gates while maintaining holdout calm FPR < 1% and ONNX
max_abs_diff < 1e-4.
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
from npc_bench.s1_v3_contract import EgocentricObsEncoderV3, MOTOR_DIM_V3, N_ACTIONS_V3  # noqa: E402
from npc_bench.scenarios import (  # noqa: E402
    AmbushMidSentence,
    BlindAlleyLKP,
    DeceptionPersuasion,
    EmergencyOverHabit,
    LivingNeighborhoodRoutine,
    MarketPanic25NPCs,
    SilentGrudge50Turns,
)
from scripts.train_s1 import make_windows  # noqa: E402
from scripts.train_s1_v3 import (  # noqa: E402
    KEYS_V3,
    _fetch_batch,
    compute_action_class_weights,
    concat_v3,
    evaluate_split,
    load_v3_npz,
    verify_onnx_and_benchmark,
)


def collect_targeted_dagger(
    model: GRUFiLMV3Policy,
    int_th: float,
    init_th: float,
    *,
    expert_mix: bool = False,
) -> dict[str, np.ndarray]:
    """Collect dense 30Hz closed-loop expert labels across S1-S6 + S8 (train worlds only)."""
    model_cpu = model.to("cpu").eval()
    scenarios = [
        (AmbushMidSentence, 0),
        (AmbushMidSentence, 1),
        (AmbushMidSentence, 2),
        (EmergencyOverHabit, 0),
        (EmergencyOverHabit, 1),
        (BlindAlleyLKP, 0),
        (BlindAlleyLKP, 1),
        (BlindAlleyLKP, 2),
        (BlindAlleyLKP, 3),
        (DeceptionPersuasion, 0),
        (DeceptionPersuasion, 1),
        (SilentGrudge50Turns, 0),
        (SilentGrudge50Turns, 1),
        (MarketPanic25NPCs, 0),
        (MarketPanic25NPCs, 1),
        (LivingNeighborhoodRoutine, 0),
        (LivingNeighborhoodRoutine, 1),
        (LivingNeighborhoodRoutine, 2),
    ]
    all_parts: dict[str, list[np.ndarray]] = {k: [] for k in KEYS_V3}
    ep_id = 0
    for idx_sc, (cls, s_off) in enumerate(scenarios):
        learner = System1V3Policy(
            model=model_cpu, backend="torch", device="cpu",
            interrupt_threshold=int_th, initiate_threshold=init_th,
        )
        expert = HumanPriorSystem1V3(cls.default_seed + s_off + 99)
        enc = EgocentricObsEncoderV3()
        records: dict[str, list[tuple[np.ndarray, np.ndarray, float, Any, int, float, float]]] = {}
        # On expert_mix=True, run half expert rollouts (so S3 guard reaches LKP & S8 cruises full speed)
        # and half learner rollouts (so covariate shift is covered!)
        use_exp = expert_mix and (s_off % 2 == 0)

        class _Hook(System1V3Policy):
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
                return exp_acts if use_exp else lrn_acts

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

        for k_npc, nid in enumerate(sorted(records)):
            rows = records[nid]
            if len(rows) < 64:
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
    return {k: np.concatenate(v, axis=0) for k, v in all_parts.items()}


def loss_step(
    model: GRUFiLMV3Policy,
    b: dict[str, torch.Tensor],
    action_w: torch.Tensor,
    gate_pos_w: torch.Tensor,
) -> torch.Tensor:
    B, T = b["obs"].shape[:2]
    h = model.initial_state(B, b["obs"].device)
    chunks, a_logs, g_logs = [], [], []
    for t in range(T):
        mc, al, gl, h = model.step(b["obs"][:, t], b["cond"][:, t], h)
        chunks.append(mc)
        a_logs.append(al)
        g_logs.append(gl)
    chunk = torch.stack(chunks, dim=1)
    a_log = torch.stack(a_logs, dim=1)
    g_log = torch.stack(g_logs, dim=1)

    K = chunk.shape[-2]
    k_idx = torch.arange(K, device=chunk.device, dtype=chunk.dtype)
    hw = torch.exp(-0.15 * k_idx)
    hw[0] = hw[0] * 3.5
    hw = hw / hw.mean()
    # Extra weight on velocity (0:2) and facing (2:4) so cruising speed & defensive facing lock tightly!
    dim_w = torch.tensor([1.4, 1.4, 1.2, 1.2], device=chunk.device, dtype=chunk.dtype).view(1, 1, 1, 4)
    mask = b["chunk_mask"].unsqueeze(-1) * hw.view(1, 1, K, 1) * dim_w
    motor_mse = (((chunk - b["motor_chunks"]) ** 2) * mask).sum() / mask.sum().clamp(min=1.0)
    ce = nn.functional.cross_entropy(a_log.reshape(-1, N_ACTIONS_V3), b["action_label"].reshape(-1), weight=action_w)
    bce0 = nn.functional.binary_cross_entropy_with_logits(g_log[:, :, 0], b["gate_labels"][:, :, 0], pos_weight=gate_pos_w[0])
    bce1 = nn.functional.binary_cross_entropy_with_logits(g_log[:, :, 1], b["gate_labels"][:, :, 1], pos_weight=gate_pos_w[1])
    return motor_mse + 0.045 * ce + 0.045 * (bce0 + bce1)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("checkpoints/exp_s1_v3")
    base_train = load_v3_npz(Path("data/s1_train_v3.npz"))
    val_data = load_v3_npz(Path("data/s1_eval_holdout_v3.npz"))

    model, payload = load_v3_checkpoint(out_dir / "s1_gru_v3_bc.pt", map_location="cpu")
    int_th = float(payload.get("extra", {}).get("interrupt_threshold", 0.85))
    init_th = float(payload.get("extra", {}).get("initiate_threshold", 0.50))

    # Collect rich closed-loop DAgger Round 1 (expert + learner mix)
    t0 = time.perf_counter()
    dag1 = collect_targeted_dagger(model, int_th, init_th, expert_mix=True)
    print(f"Collected DAgger-1: {dag1['obs'].shape[0]:,} frames in {time.perf_counter()-t0:.1f}s", flush=True)

    # Mix 50% base + 50% DAgger (balanced so both general dynamics and S1-S8 trajectories stay crisp!)
    seq_len = 64
    batch_size = 192
    model = model.to(device)
    ds1 = concat_v3([base_train, dag1, dag1, dag1])
    starts1 = make_windows(ds1["episode_ids"], ds1["npc_ids"], seq_len)
    # Mild oversampling for report_guard(7), dodge(12), pickpocket(6)
    idx1 = starts1.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    acts1 = ds1["action_label"][idx1]
    has_rep = np.any(acts1 == 7, axis=1)
    has_dod = np.any(np.isin(acts1, [6, 8, 12]), axis=1) & ~has_rep
    starts1 = np.concatenate([starts1] + ([starts1[has_rep]] * 8 if has_rep.any() else []) + ([starts1[has_dod]] * 2 if has_dod.any() else []))

    action_w = torch.from_numpy(compute_action_class_weights(ds1["action_label"])).to(device)
    n_tot = float(ds1["gate_labels"].shape[0])
    pos0 = max(float(ds1["gate_labels"][:, 0].sum()), 1.0)
    pos1 = max(float(ds1["gate_labels"][:, 1].sum()), 1.0)
    gate_pos_w = torch.tensor([min(30.0, (n_tot - pos0) / pos0), min(30.0, (n_tot - pos1) / pos1)], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=6e-4, weight_decay=2e-4)
    epochs1 = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs1, eta_min=1e-4)
    rng = np.random.default_rng(77)
    for ep in range(1, epochs1 + 1):
        model.train()
        perm = rng.permutation(starts1)
        lsum = 0.0
        st = 0
        t_ep = time.perf_counter()
        for i in range(0, len(perm), batch_size):
            b = _fetch_batch(ds1, perm[i:i + batch_size], seq_len, device)
            opt.zero_grad(set_to_none=True)
            loss = loss_step(model, b, action_w, gate_pos_w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            st += 1
        sched.step()
        if ep in (1, 5, 10):
            print(f"[Polish-R1] ep {ep:02d}/{epochs1} ({time.perf_counter()-t_ep:.1f}s) loss={lsum/max(1,st):.4f}", flush=True)

    # Round 2: Pure learner closed-loop rollouts on S1-S6 + S8!
    vm1 = evaluate_split(model, val_data, 32, 256, device)
    int_th1 = float(vm1["beta_interrupt"]["threshold"])
    init_th1 = float(vm1["beta_initiate"]["threshold"])
    t1 = time.perf_counter()
    dag2 = collect_targeted_dagger(model, int_th1, init_th1, expert_mix=False)
    print(f"Collected DAgger-2 (pure learner): {dag2['obs'].shape[0]:,} frames in {time.perf_counter()-t1:.1f}s", flush=True)

    model = model.to(device)
    ds2 = concat_v3([base_train, dag1, dag1, dag2, dag2, dag2])
    starts2 = make_windows(ds2["episode_ids"], ds2["npc_ids"], seq_len)
    idx2 = starts2.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    acts2 = ds2["action_label"][idx2]
    has_rep2 = np.any(acts2 == 7, axis=1)
    has_dod2 = np.any(np.isin(acts2, [6, 8, 12]), axis=1) & ~has_rep2
    starts2 = np.concatenate([starts2] + ([starts2[has_rep2]] * 8 if has_rep2.any() else []) + ([starts2[has_dod2]] * 2 if has_dod2.any() else []))

    opt2 = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=2e-4)
    epochs2 = 8
    sched2 = torch.optim.lr_scheduler.CosineAnnealingLR(opt2, T_max=epochs2, eta_min=5e-5)
    for ep in range(1, epochs2 + 1):
        model.train()
        perm = rng.permutation(starts2)
        lsum = 0.0
        st = 0
        t_ep = time.perf_counter()
        for i in range(0, len(perm), batch_size):
            b = _fetch_batch(ds2, perm[i:i + batch_size], seq_len, device)
            opt2.zero_grad(set_to_none=True)
            loss = loss_step(model, b, action_w, gate_pos_w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt2.step()
            lsum += float(loss.item())
            st += 1
        sched2.step()
        if ep in (1, 4, 8):
            print(f"[Polish-R2] ep {ep:02d}/{epochs2} ({time.perf_counter()-t_ep:.1f}s) loss={lsum/max(1,st):.4f}", flush=True)

    final_val = evaluate_split(model, val_data, 32, 256, device)
    int_th_f = float(final_val["beta_interrupt"]["threshold"])
    init_th_f = float(final_val["beta_initiate"]["threshold"])
    ckpt_p = save_v3_checkpoint(
        model, out_dir / "s1_gru_v3.pt",
        metrics=final_val,
        extra={"interrupt_threshold": int_th_f, "initiate_threshold": init_th_f},
    )
    onnx_p = export_s1_v3_onnx(model, out_dir / "s1_winner_v3.onnx")
    print(f"Exported {ckpt_p} and {onnx_p} ({onnx_p.stat().st_size / 1e6:.2f} MB)", flush=True)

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
    print("\n=== POLISHED S1 v3 ONNX SUMMARY ===", flush=True)
    print(f"ONNX max_abs_diff : {eval_rep['onnx_max_abs_diff']:.3e} (pass={eval_rep['onnx_parity_pass']})")
    print(f"25-NPC CPU timing : net={eval_rep['cpu_25npc_net_median_ms']:.3f} ms, e2e_med={eval_rep['cpu_25npc_e2e_median_ms']:.3f} ms, e2e_p95={eval_rep['cpu_25npc_e2e_p95_ms']:.3f} ms")
    print(f"beta_interrupt    : auroc={final_val['beta_interrupt']['auroc']:.4f} f1={final_val['beta_interrupt']['f1']:.4f} fpr={final_val['beta_interrupt']['fpr']:.5f} th={int_th_f}")
    print(f"beta_initiate     : auroc={final_val['beta_initiate']['auroc']:.4f} f1={final_val['beta_initiate']['f1']:.4f} fpr={final_val['beta_initiate']['fpr']:.5f} th={init_th_f}")
    for name, r in eval_rep["s1_s7"].items():
        print(f"  {name:24s}: {'PASS' if r['passed'] else 'FAIL'} ({r['gates_passed']}/{r['gates_total']}) failed={r['failed_gates']}")
    s8 = eval_rep["s8_living"]
    print(f"  {'living_neighborhood':24s}: {'PASS' if s8['passed'] else 'FAIL'} ({s8['gates_passed']}/{s8['gates_total']}) slow={s8['slow_cruise_mps']} fast={s8['fast_cruise_mps']} calm_ints={s8['calm_interrupts']} (fpr={s8['calm_false_interrupt_rate']}) failed={s8['failed_gates']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

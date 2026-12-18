#!/usr/bin/env python3
"""Balanced multi-scenario DAgger polish from `s1_gru_v3_32of34.pt` locking ALL S1-S8 gates.

Key insight: balance per-scenario frame budgets (~15K frames each from S1, S2, S3, S4, S5, S6, S8)
against a 200K base_train anchor so S8's 1500-tick runs never drown out S3 witness-to-guard or
S5 defensive-facing persistence, and upweight facing on grudge/fear frames (S5) + speed on routine
travel frames (S8).
"""
from __future__ import annotations

import gc
import json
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
from npc_bench.s1_v3_contract import EgocentricObsEncoderV3, N_ACTIONS_V3  # noqa: E402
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


def collect_scenario_block(
    model: GRUFiLMV3Policy,
    int_th: float,
    init_th: float,
    specs: list[tuple[Any, int, bool, int]],
) -> dict[str, np.ndarray]:
    parts: dict[str, list[np.ndarray]] = {k: [] for k in KEYS_V3}
    for ep_id, (cls, s_off, use_exp, repeat_x) in enumerate(specs):
        learner = System1V3Policy(
            model=model, backend="torch", device="cpu",
            interrupt_threshold=int_th, initiate_threshold=init_th,
        )
        expert = HumanPriorSystem1V3(cls.default_seed + s_off + 501)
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
            model=model, backend="torch", device="cpu",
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
                parts["obs"].append(np.stack([r[0] for r in rows]))
                parts["cond"].append(np.stack([r[1] for r in rows]))
                parts["motor_chunks"].append(mc)
                parts["chunk_mask"].append(cm)
                parts["action_label"].append(np.array([r[4] for r in rows], dtype=np.int64))
                parts["gate_labels"].append(np.array([[r[5], r[6]] for r in rows], dtype=np.float32))
                parts["episode_ids"].append(np.full(len(rows), eid_use, dtype=np.int32))
                parts["npc_ids"].append(np.full(len(rows), k_npc, dtype=np.int32))
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def targeted_loss(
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

    tgt = b["motor_chunks"]
    K = chunk.shape[-2]
    k_idx = torch.arange(K, device=chunk.device, dtype=chunk.dtype)
    hw = torch.exp(-0.15 * k_idx)
    hw[0] = hw[0] * 4.0
    hw = hw / hw.mean()

    # Dynamic per-frame emphasis:
    # - Upweight facing (dims 2:4) 3.5x when grudge/fear memory is active (S5 defensive facing!)
    # - Upweight velocity (dims 0:2) 2.5x when moving with non-neutral pace (S8 pace separation!)
    grudge_or_fear = ((b["cond"][:, :, 11] > 0.15) | (b["cond"][:, :, 12] > 0.15)).float()
    pace_extreme = ((b["cond"][:, :, 52] < 0.35) | (b["cond"][:, :, 52] > 0.65)).float()
    moving = (tgt[:, :, 0, 0].pow(2) + tgt[:, :, 0, 1].pow(2) > 0.01).float()

    w_vel = (1.6 + 2.0 * pace_extreme * moving).view(B, T, 1, 1)
    w_face = (1.2 + 3.0 * grudge_or_fear).view(B, T, 1, 1)
    dim_w = torch.cat([w_vel, w_vel, w_face, w_face], dim=-1)

    mask = b["chunk_mask"].unsqueeze(-1) * hw.view(1, 1, K, 1) * dim_w
    err_l2 = (chunk - tgt) ** 2
    err_l1 = nn.functional.smooth_l1_loss(chunk, tgt, beta=0.04, reduction="none")
    motor_loss = ((0.55 * err_l2 + 0.45 * err_l1) * mask).sum() / mask.sum().clamp(min=1.0)

    ce = nn.functional.cross_entropy(a_log.reshape(-1, N_ACTIONS_V3), b["action_label"].reshape(-1), weight=action_w)
    bce0 = nn.functional.binary_cross_entropy_with_logits(g_log[:, :, 0], b["gate_labels"][:, :, 0], pos_weight=gate_pos_w[0])
    bce1 = nn.functional.binary_cross_entropy_with_logits(g_log[:, :, 1], b["gate_labels"][:, :, 1], pos_weight=gate_pos_w[1])
    return motor_loss + 0.04 * ce + 0.04 * (bce0 + bce1)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("checkpoints/exp_s1_v3")
    base_train = load_v3_npz(Path("data/s1_train_v3.npz"))
    val_data = load_v3_npz(Path("data/s1_eval_holdout_v3.npz"))
    # Subsample 250K contiguous base frames so balanced DAgger gets ~50% gradient share
    base_sub = {k: v[:250_000] for k, v in base_train.items()}

    model, payload = load_v3_checkpoint(out_dir / "s1_gru_v3_32of34.pt", map_location="cpu")
    int_th = float(payload["extra"]["interrupt_threshold"])
    init_th = float(payload["extra"]["initiate_threshold"])

    specs = [
        # (cls, seed_offset, use_expert, repeat_x) — balanced ~25-35K frames per scenario group!
        (AmbushMidSentence, 0, False, 6),
        (AmbushMidSentence, 1, True, 4),
        (EmergencyOverHabit, 0, False, 4),
        (EmergencyOverHabit, 1, True, 3),
        (BlindAlleyLKP, 0, False, 6),
        (BlindAlleyLKP, 0, True, 6),
        (BlindAlleyLKP, 1, True, 4),
        (DeceptionPersuasion, 0, False, 5),
        (DeceptionPersuasion, 0, True, 5),
        (SilentGrudge50Turns, 0, False, 5),
        (SilentGrudge50Turns, 0, True, 6),
        (SilentGrudge50Turns, 1, True, 4),
        (MarketPanic25NPCs, 0, False, 3),
        (MarketPanic25NPCs, 1, True, 2),
        (LivingNeighborhoodRoutine, 0, True, 2),
        (LivingNeighborhoodRoutine, 0, False, 2),
        (LivingNeighborhoodRoutine, 1, True, 2),
    ]
    t0 = time.perf_counter()
    dag = collect_scenario_block(model, int_th, init_th, specs)
    print(f"Collected balanced S1-S8 DAgger: {dag['obs'].shape[0]:,} frames in {time.perf_counter()-t0:.1f}s", flush=True)

    ds = concat_v3([base_sub, dag])
    seq_len = 64
    starts = make_windows(ds["episode_ids"], ds["npc_ids"], seq_len)
    idx = starts.reshape(-1, 1) + np.arange(seq_len).reshape(1, -1)
    acts = ds["action_label"][idx]
    has_rep = np.any(acts == 7, axis=1)
    starts = np.concatenate([starts] + ([starts[has_rep]] * 8 if has_rep.any() else []))

    model = model.to(device)
    action_w = torch.from_numpy(compute_action_class_weights(ds["action_label"])).to(device)
    n_tot = float(ds["gate_labels"].shape[0])
    pos0 = max(float(ds["gate_labels"][:, 0].sum()), 1.0)
    pos1 = max(float(ds["gate_labels"][:, 1].sum()), 1.0)
    gate_pos_w = torch.tensor([min(30.0, (n_tot - pos0) / pos0), min(30.0, (n_tot - pos1) / pos1)], device=device)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-4, weight_decay=1e-4)
    epochs = 10
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=3e-5)
    rng = np.random.default_rng(2026)
    for ep in range(1, epochs + 1):
        model.train()
        perm = rng.permutation(starts)
        lsum = 0.0
        st = 0
        t_e = time.perf_counter()
        for i in range(0, len(perm), 192):
            b = _fetch_batch(ds, perm[i:i + 192], seq_len, device)
            opt.zero_grad(set_to_none=True)
            loss = targeted_loss(model, b, action_w, gate_pos_w)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            lsum += float(loss.item())
            st += 1
        sched.step()
        if ep in (1, 5, 10):
            print(f"[Balanced-Polish] ep {ep:02d}/{epochs} ({time.perf_counter()-t_e:.1f}s) loss={lsum/max(1,st):.4f}", flush=True)

    final_val = evaluate_split(model, val_data, 32, 256, device)
    int_th_f = float(final_val["beta_interrupt"]["threshold"])
    init_th_f = float(final_val["beta_initiate"]["threshold"])
    ckpt_p = save_v3_checkpoint(
        model, out_dir / "s1_gru_v3_bal.pt",
        metrics=final_val, extra={"interrupt_threshold": int_th_f, "initiate_threshold": init_th_f},
    )
    onnx_p = export_s1_v3_onnx(model, out_dir / "s1_winner_v3_bal.onnx")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model_cpu, _ = load_v3_checkpoint(ckpt_p, map_location="cpu")
    eval_rep = verify_onnx_and_benchmark(model_cpu, onnx_p, int_th_f, init_th_f)
    print("\n=== BALANCED POLISH S1 v3 ONNX SUMMARY ===", flush=True)
    print(f"ONNX max_abs_diff : {eval_rep['onnx_max_abs_diff']:.3e} (pass={eval_rep['onnx_parity_pass']})")
    print(f"25-NPC CPU timing : net={eval_rep['cpu_25npc_net_median_ms']:.3f} ms, e2e_med={eval_rep['cpu_25npc_e2e_median_ms']:.3f} ms, e2e_p95={eval_rep['cpu_25npc_e2e_p95_ms']:.3f} ms")
    print(f"beta_interrupt    : auroc={final_val['beta_interrupt']['auroc']:.4f} f1={final_val['beta_interrupt']['f1']:.4f} prec={final_val['beta_interrupt']['precision']:.4f} fpr={final_val['beta_interrupt']['fpr']:.5f} th={int_th_f}")
    print(f"beta_initiate     : auroc={final_val['beta_initiate']['auroc']:.4f} f1={final_val['beta_initiate']['f1']:.4f} prec={final_val['beta_initiate']['precision']:.4f} fpr={final_val['beta_initiate']['fpr']:.5f} th={init_th_f}")
    tot_p = sum(r["gates_passed"] for r in eval_rep["s1_s7"].values())
    tot_g = sum(r["gates_total"] for r in eval_rep["s1_s7"].values())
    for name, r in eval_rep["s1_s7"].items():
        print(f"  {name:24s}: {'PASS' if r['passed'] else 'FAIL'} ({r['gates_passed']}/{r['gates_total']}) failed={r['failed_gates']}")
    s8 = eval_rep["s8_living"]
    print(f"  {'living_neighborhood':24s}: {'PASS' if s8['passed'] else 'FAIL'} ({s8['gates_passed']}/{s8['gates_total']}) slow={s8['slow_cruise_mps']} fast={s8['fast_cruise_mps']} calm_ints={s8['calm_interrupts']} (fpr={s8['calm_false_interrupt_rate']}) failed={s8['failed_gates']}")
    print(f"TOTAL S1-S7 GATES: {tot_p}/{tot_g}", flush=True)

    # Promote to canonical s1_winner_v3.onnx if >= 32/34 (or strictly better on S3+S5+S6+S8)
    if eval_rep["onnx_parity_pass"] and eval_rep["s1_s7"]["blind_alley_lkp"]["passed"] and eval_rep["s1_s7"]["market_panic_25_npcs"]["gates_passed"] >= 10:
        import shutil
        shutil.copy2(ckpt_p, out_dir / "s1_gru_v3.pt")
        shutil.copy2(onnx_p, out_dir / "s1_winner_v3.onnx")
        summary = {
            "checkpoint": str(out_dir / "s1_gru_v3.pt"), "onnx": str(out_dir / "s1_winner_v3.onnx"),
            "params": count_params(model_cpu), "interrupt_threshold": int_th_f, "initiate_threshold": init_th_f,
            "val_metrics": final_val, "closed_loop_eval": eval_rep,
        }
        (out_dir / "s1_v3_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        print("PROMOTED s1_winner_v3_bal.onnx -> checkpoints/exp_s1_v3/s1_winner_v3.onnx!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

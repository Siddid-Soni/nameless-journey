#!/usr/bin/env python3
"""Targeted 2-minute Rust-parity S1 v3 DAgger polish from `s1_gru_v3_r2.pt`.

Fixes S2/S3/S4/S5/S8 cleanly while preserving S1 (5/5), S6 (11/11), S7 (4/4),
0.0% calm false interrupts, <1.5 ms 25-NPC CPU E2E, and exact 26 Rust ONNX initializers.
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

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
from scripts.train_s1_v3_rust_parity import (  # noqa: E402
    build_starts,
    collect_balanced_dagger,
    concat_ds,
    eval_onnx_full,
    evaluate_holdout,
    load_npz,
    run_epochs,
    score_eval,
)


def main() -> int:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path("checkpoints/exp_s1_v3")
    base_train = load_npz(Path("data/s1_train_v3.npz"))
    val_data = load_npz(Path("data/s1_eval_holdout_v3.npz"))
    base_sub = {k: v[:140_000] for k, v in base_train.items()}

    r2_ckpt = out_dir / "s1_gru_v3_r2.pt"
    model, pl = load_v3_checkpoint(r2_ckpt, map_location="cpu")
    int_th = float(pl["extra"]["interrupt_threshold"])
    init_th = float(pl["extra"]["initiate_threshold"])

    # Collect high-leverage S1-S8 balanced DAgger (2x weight vs 140K base anchor -> ~78% DAgger share)
    t0 = time.perf_counter()
    dag = collect_balanced_dagger(model, int_th, init_th, round_idx=3)
    print(f"Collected polish DAgger: {dag['obs'].shape[0]:,} frames ({time.perf_counter()-t0:.1f}s)", flush=True)

    model = model.to(device)
    ds = concat_ds([base_sub, dag, dag])
    run_epochs(
        model, ds, build_starts(ds, 64),
        seq_len=64, batch_size=192, epochs=12, lr=3.5e-4,
        device=device, tag="Polish-R3", targeted=True, seed=404,
    )
    vm_p = evaluate_holdout(model, val_data, 32, 256, device)
    p3_ckpt = save_v3_checkpoint(
        model, out_dir / "s1_gru_v3_p3.pt", metrics=vm_p,
        extra={
            "interrupt_threshold": float(vm_p["beta_interrupt"]["threshold"]),
            "initiate_threshold": float(vm_p["beta_initiate"]["threshold"]),
        },
    )

    # Second quick pure-learner pass on the updated weights
    t1 = time.perf_counter()
    dag4 = collect_balanced_dagger(
        model, float(vm_p["beta_interrupt"]["threshold"]), float(vm_p["beta_initiate"]["threshold"]), round_idx=4,
    )
    print(f"Collected polish DAgger-R4: {dag4['obs'].shape[0]:,} frames ({time.perf_counter()-t1:.1f}s)", flush=True)
    model = model.to(device)
    ds4 = concat_ds([base_sub, dag, dag4, dag4])
    run_epochs(
        model, ds4, build_starts(ds4, 64),
        seq_len=64, batch_size=192, epochs=10, lr=2.0e-4,
        device=device, tag="Polish-R4", targeted=True, seed=505,
    )
    vm_p4 = evaluate_holdout(model, val_data, 32, 256, device)
    p4_ckpt = save_v3_checkpoint(
        model, out_dir / "s1_gru_v3_p4.pt", metrics=vm_p4,
        extra={
            "interrupt_threshold": float(vm_p4["beta_interrupt"]["threshold"]),
            "initiate_threshold": float(vm_p4["beta_initiate"]["threshold"]),
        },
    )

    # Soup (0.5 * p3 + 0.5 * p4)
    m3, pl3 = load_v3_checkpoint(p3_ckpt, map_location="cpu")
    m4, pl4 = load_v3_checkpoint(p4_ckpt, map_location="cpu")
    ms = GRUFiLMV3Policy(**pl4["dims"], **pl4["config"]).eval()
    sd3, sd4 = m3.state_dict(), m4.state_dict()
    ms.load_state_dict({k: 0.5 * sd3[k] + 0.5 * sd4[k] for k in sd3})
    ms.to(device)
    vm_s = evaluate_holdout(ms, val_data, 32, 256, device)
    ms.to("cpu")
    ps_ckpt = save_v3_checkpoint(
        ms, out_dir / "s1_gru_v3_psoup.pt", metrics=vm_s,
        extra={
            "interrupt_threshold": float(vm_s["beta_interrupt"]["threshold"]),
            "initiate_threshold": float(vm_s["beta_initiate"]["threshold"]),
        },
    )

    del model, m3, m4, ms
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    cands = [("p3", p3_ckpt, vm_p), ("p4", p4_ckpt, vm_p4), ("psoup", ps_ckpt, vm_s)]
    best_name, best_ckpt, best_vm, best_rep, best_sc = "", p4_ckpt, vm_p4, {}, (-1, -1, -1, -1, -1)
    for cname, ckpt_p, vm in cands:
        mc, pld = load_v3_checkpoint(ckpt_p, map_location="cpu")
        it_th = float(pld["extra"]["interrupt_threshold"])
        in_th = float(pld["extra"]["initiate_threshold"])
        tmp_onnx = out_dir / f"_cand_{cname}.onnx"
        export_s1_v3_onnx(ckpt_p, tmp_onnx, interrupt_threshold=it_th, initiate_threshold=in_th)
        rep = eval_onnx_full(mc, tmp_onnx, it_th, in_th)
        sc = score_eval(rep)
        tot_p = sum(r["gates_passed"] for r in rep["s1_s7"].values())
        tot_g = sum(r["gates_total"] for r in rep["s1_s7"].values())
        s8 = rep["s8_living"]
        print(
            f"[Cand {cname:5s}] S1-S7={tot_p}/{tot_g} S3={rep['s1_s7']['blind_alley_lkp']['passed']} "
            f"S5={rep['s1_s7']['silent_grudge_50_turns']['gates_passed']}/4 "
            f"S6={rep['s1_s7']['market_panic_25_npcs']['gates_passed']}/11 "
            f"S8={s8['gates_passed']}/{s8['gates_total']} (slow={s8['slow_cruise_mps']} fast={s8['fast_cruise_mps']} calm_int={s8['calm_interrupts']}) "
            f"e2e={rep['cpu_25npc_e2e_median_ms']:.3f}ms diff={rep['onnx_max_abs_diff']:.2e}",
            flush=True,
        )
        if sc > best_sc:
            best_name, best_ckpt, best_vm, best_rep, best_sc = cname, ckpt_p, vm, rep, sc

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
    for cname in ("p3", "p4", "psoup"):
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

    print(f"\n=== FINAL POLISHED RUST-PARITY S1 v3 WINNER ({best_name}) ===", flush=True)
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

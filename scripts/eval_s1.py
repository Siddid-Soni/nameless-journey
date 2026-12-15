#!/usr/bin/env python3
"""WP3 System-1 showdown: learned GRU / CfC / Flow-Matching checkpoints vs Reference and HumanPrior.

    python scripts/eval_s1.py --checkpoints checkpoints/wp3 --out results/wp3_showdown.json [--replay]

For every policy: the WP1 7-deficit suite, the WP2 Stale-Intent Stress Table (0 / 500 / 1000 ms System-2
lag on Scenarios 1, 5, 6), Scenario 8 ``living_neighborhood_routine`` (low-pace vs high-pace cruising
speed separation) and a 25-NPC batched ms/frame timing.  Learned policies run through
:class:`npc_bench.s1_policy_wrapper.TorchSystem1Policy`.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.human_priors import HumanPriorSystem1  # noqa: E402
from npc_bench.interfaces import BaseSystem1Policy  # noqa: E402
from npc_bench.metrics import crowd_dispersion, motion_realism  # noqa: E402
from npc_bench.reference_agents import ReferenceSystem1  # noqa: E402
from npc_bench.scenarios import (  # noqa: E402
    AmbushMidSentence,
    LivingNeighborhoodRoutine,
    MarketPanic25NPCs,
    Scenario,
    SilentGrudge50Turns,
    run_all,
)
from npc_bench.types import MS_PER_TICK  # noqa: E402

STRESS = (AmbushMidSentence, SilentGrudge50Turns, MarketPanic25NPCs)
Factory = Callable[[int], BaseSystem1Policy]


def baseline_policies() -> dict[str, Factory]:
    return {"ReferenceSystem1": lambda s: ReferenceSystem1(s), "HumanPriorSystem1": lambda s: HumanPriorSystem1(s)}


def learned_policies(specs: Sequence[str | Path], **kw: Any) -> dict[str, Factory]:
    from npc_bench.s1_policy_wrapper import TorchSystem1Policy
    out: dict[str, Factory] = {}
    for s in specs:
        text = str(s)
        custom_name: Optional[str] = None
        if "=" in text and not Path(text).exists():
            custom_name, text = text.split("=", 1)
        p = Path(text)
        fac_kw = dict(kw)
        if custom_name:
            fac_kw["name"] = custom_name
        fac = TorchSystem1Policy.factory(p, **fac_kw)
        out[custom_name or fac(0).name] = fac
    return out


def onnx_policies(specs: Sequence[str], **kw: Any) -> dict[str, Factory]:
    """Parse ``[Name=]onnx_path[:ckpt_path]`` specs into ``OnnxSystem1Policy`` factories."""
    from npc_bench.s1_policy_wrapper import OnnxSystem1Policy
    out: dict[str, Factory] = {}
    for spec in specs:
        custom_name: Optional[str] = None
        rest = spec
        if "=" in rest:
            custom_name, rest = rest.split("=", 1)
        if ":" in rest:
            onnx_p, ckpt_p = rest.split(":", 1)
        else:
            onnx_p, ckpt_p = rest, None
        fac_kw = dict(kw)
        if custom_name:
            fac_kw["name"] = custom_name
        fac = OnnxSystem1Policy.factory(Path(onnx_p), Path(ckpt_p) if ckpt_p else None, **fac_kw)
        out[custom_name or fac(0).name] = fac
    return out


def find_checkpoints(spec: Sequence[str]) -> list[str]:
    paths: list[str] = []
    for s in spec:
        if "=" in s and not Path(s).exists():
            name, raw = s.split("=", 1)
            p = Path(raw)
            if not p.exists():
                raise FileNotFoundError(f"checkpoint {raw} not found")
            paths.append(f"{name}={p}")
            continue
        p = Path(s)
        if p.is_dir():
            paths += [str(p / f"s1_{a}.pt") for a in ("gru", "cfc", "flow") if (p / f"s1_{a}.pt").exists()]
        elif p.exists():
            paths.append(str(p))
        else:
            raise FileNotFoundError(f"checkpoint {s} not found")
    return paths


def _ambush_reflex_stats(h: Any, res: Any) -> dict[str, Any]:
    m = res.metrics
    at = m.get("attack_tick")
    rt = m.get("reaction_tick")
    it = m.get("interrupt_tick")
    pre_ints = [e for e in h.events if e["type"] == "interrupt" and at is not None and e["tick"] < at]
    calm_ticks = int(at) if at is not None else len(h.frames)
    return {
        "attack_tick": at,
        "reaction_tick": rt,
        "interrupt_tick": it,
        "reaction_latency_ms": ((rt - at + 1) * MS_PER_TICK) if (at is not None and rt is not None) else None,
        "interrupt_latency_ms": ((it - at + 1) * MS_PER_TICK) if (at is not None and it is not None) else None,
        "pre_attack_false_interrupts": len(pre_ints),
        "calm_false_interrupt_rate": len(pre_ints) / max(1, calm_ticks * max(1, len(h.agents))),
        "attack_evaded": m.get("attack_evaded"),
    }


def run_stress(factory: Factory, lags: Sequence[int], seed_offset: int = 0,
               scenarios: Sequence[type[Scenario]] = STRESS) -> list[dict[str, Any]]:
    rows = []
    for cls in scenarios:
        for lag in lags:
            ticks = int(round(lag / MS_PER_TICK))
            sc = cls(seed=cls.default_seed + seed_offset, s1_factory=factory, s2_latency_ticks=ticks)
            res = sc.run()
            h = sc.harness
            row = {"scenario": cls.name, "number": cls.number, "lag_ms": lag,
                   "gates_passed": sum(g.passed for g in res.gates), "gates_total": len(res.gates),
                   "failed_gates": [g.name for g in res.gates if not g.passed], **motion_realism(h),
                   "s1_ms_per_frame": h.s1.mean_batch_ms(), "n_npcs": len(h.agents)}
            if cls is AmbushMidSentence:
                row.update(_ambush_reflex_stats(h, res))
            if cls is MarketPanic25NPCs and "shout_tick" in res.metrics:
                t0 = int(res.metrics["shout_tick"])
                t1 = min(len(h.frames) - 1, t0 + sc.ctx.get("window", 180))
                row.update({f"crowd_{k}": v for k, v in crowd_dispersion(
                    h, sc.ctx["civilians"], t0, t1, tuple(sc.ctx["theft_pos"])).items()})
            rows.append(row)
    return rows


def run_living(factory: Factory, world: Optional[str], seed_offset: int = 0,
               duration_ticks: Optional[int] = None) -> dict[str, Any]:
    sc = LivingNeighborhoodRoutine(seed=LivingNeighborhoodRoutine.default_seed + seed_offset, s1_factory=factory,
                                   world_id=world)
    if duration_ticks is not None:
        sc.duration_ticks = duration_ticks
    res = sc.run()
    m = res.metrics
    h = sc.harness
    slow, fast = m.get("slow_cruise_mps"), m.get("fast_cruise_mps")
    int_events = [e for e in h.events if e["type"] == "interrupt"]
    total_npc_frames = max(1, len(h.frames) * max(1, len(h.agents)))
    return {"passed": res.passed, "gates_passed": sum(g.passed for g in res.gates), "gates_total": len(res.gates),
            "failed_gates": [g.name for g in res.gates if not g.passed], "slow_cruise_mps": slow,
            "fast_cruise_mps": fast,
            "pace_separation_mps": (fast - slow) if slow is not None and fast is not None else None,
            "linger_dwell_s": m.get("linger_dwell_s"), "hurry_dwell_s": m.get("hurry_dwell_s"),
            "calm_interrupts": len(int_events),
            "calm_false_interrupt_rate": len(int_events) / total_npc_frames,
            "s1_ms_per_frame": h.s1.mean_batch_ms()}


def time_25(factory: Factory, reps: int = 50, seed_offset: int = 0) -> dict[str, Any]:
    """Median / mean ms per batched 25-NPC System-1 frame on Scenario 6's final observations."""
    sc = MarketPanic25NPCs(seed=MarketPanic25NPCs.default_seed + seed_offset, s1_factory=factory)
    h = sc.setup()
    h.run(60)
    obs = [h._s1_observation(h.agents[a], h.world.tick - 1) for a in sorted(h.agents)]
    pol = factory(0)
    pol.step_batch(obs)
    pol.reset_timing()
    for _ in range(reps):
        pol.step_batch(obs)
    ts = sorted(pol.batch_timings_ms)
    out: dict[str, Any] = {"n_npcs": len(obs), "reps": reps, "median_ms": ts[len(ts) // 2],
                           "mean_ms": sum(ts) / len(ts), "p95_ms": ts[min(len(ts) - 1, int(0.95 * len(ts)))]}
    enc_t = []
    from npc_bench.obs_encoder import EgocentricObsEncoder
    enc = EgocentricObsEncoder()
    for _ in range(reps):
        t0 = time.perf_counter()
        e = enc.encode_batch(obs)
        enc_t.append((time.perf_counter() - t0) * 1000.0)
    out["encoder_median_ms"] = sorted(enc_t)[len(enc_t) // 2]
    ort_sess = getattr(pol, "ort_session", None)
    if ort_sess is not None:
        import numpy as np
        in_names = getattr(pol, "_ort_in_names")
        out_names = getattr(pol, "_ort_out_names")
        feeds: dict[str, Any] = {in_names[0]: e.obs, in_names[1]: e.cond}
        if getattr(pol, "recurrent", False):
            feeds[in_names[2]] = np.zeros((len(obs), int(getattr(pol, "_hidden_dim", 192))), dtype=np.float32)
        for _ in range(5):
            ort_sess.run(out_names, feeds)
        fw_ort = []
        for _ in range(reps):
            t0 = time.perf_counter()
            ort_sess.run(out_names, feeds)
            fw_ort.append((time.perf_counter() - t0) * 1000.0)
        fw_ort.sort()
        out["cpu_forward_median_ms"] = fw_ort[len(fw_ort) // 2]
        out["cpu_forward_p95_ms"] = fw_ort[min(len(fw_ort) - 1, int(0.95 * len(fw_ort)))]
        out["forward_median_ms"] = out["cpu_forward_median_ms"]
    model = getattr(pol, "model", None)
    if model is not None:                      # network-only forward (batch = 25), the <2 ms budget item
        import copy
        import torch
        # CPU timing
        m_cpu = copy.deepcopy(model).to("cpu").eval()
        o_cpu, c_cpu = torch.from_numpy(e.obs), torch.from_numpy(e.cond)
        st_cpu = m_cpu.initial_state(len(obs), "cpu") if m_cpu.recurrent else None
        with torch.inference_mode():
            for _ in range(5):
                m_cpu.step(o_cpu, c_cpu, st_cpu)
            fw_cpu = []
            for _ in range(reps):
                t0 = time.perf_counter()
                m_cpu.step(o_cpu, c_cpu, st_cpu)
                fw_cpu.append((time.perf_counter() - t0) * 1000.0)
        fw_cpu.sort()
        out["cpu_forward_median_ms"] = fw_cpu[len(fw_cpu) // 2]
        out["cpu_forward_p95_ms"] = fw_cpu[min(len(fw_cpu) - 1, int(0.95 * len(fw_cpu)))]
        out["forward_median_ms"] = out["cpu_forward_median_ms"]
        # GPU timing if available
        if torch.cuda.is_available():
            m_gpu = copy.deepcopy(model).to("cuda").eval()
            o_gpu, c_gpu = o_cpu.to("cuda"), c_cpu.to("cuda")
            st_gpu = m_gpu.initial_state(len(obs), "cuda") if m_gpu.recurrent else None
            with torch.inference_mode():
                for _ in range(10):
                    m_gpu.step(o_gpu, c_gpu, st_gpu)
                torch.cuda.synchronize()
                fw_gpu = []
                for _ in range(reps):
                    torch.cuda.synchronize()
                    t0 = time.perf_counter()
                    m_gpu.step(o_gpu, c_gpu, st_gpu)
                    torch.cuda.synchronize()
                    fw_gpu.append((time.perf_counter() - t0) * 1000.0)
            fw_gpu.sort()
            out["gpu_forward_median_ms"] = fw_gpu[len(fw_gpu) // 2]
            out["gpu_forward_p95_ms"] = fw_gpu[min(len(fw_gpu) - 1, int(0.95 * len(fw_gpu)))]
    return out


def evaluate_policy(name: str, factory: Factory, lags: Sequence[int], world: Optional[str], seed_offset: int,
                    timing_reps: int) -> dict[str, Any]:
    t0 = time.perf_counter()
    suite = run_all(seed_offset=seed_offset, s1_factory=factory)
    # Also run Scenario 1 directly to capture detailed interrupt reflex metrics at default 200ms lag
    sc1 = AmbushMidSentence(seed=AmbushMidSentence.default_seed + seed_offset, s1_factory=factory)
    res1 = sc1.run()
    reflex = _ambush_reflex_stats(sc1.harness, res1)
    return {
        "policy": name,
        "interrupt_threshold": getattr(factory(0), "interrupt_threshold", None),
        "deficits": [{"number": r.number, "scenario": r.scenario, "passed": r.passed,
                      "gates_passed": sum(g.passed for g in r.gates), "gates_total": len(r.gates),
                      "failed_gates": [g.name for g in r.gates if not g.passed]} for r in suite],
        "deficits_passed": sum(r.passed for r in suite),
        "ambush_reflex": reflex,
        "stress": run_stress(factory, lags, seed_offset),
        "living": run_living(factory, world, seed_offset),
        "timing_25": time_25(factory, timing_reps, seed_offset),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def _n(v: Any, nd: int = 2) -> str:
    return "n/a" if v is None else f"{v:.{nd}f}"


def format_showdown(reports: Sequence[dict[str, Any]]) -> str:
    names = [r["policy"] for r in reports]
    w = max(18, *(len(n) for n in names)) + 2
    lines = ["7-Deficit suite (gates passed / total)", f"  {'#':<2} {'Scenario':<26}" + "".join(f"{n:<{w}}" for n in names)]
    for i, d in enumerate(reports[0]["deficits"]):
        cells = []
        for r in reports:
            x = r["deficits"][i]
            cells.append(f"{x['gates_passed']}/{x['gates_total']} {'PASS' if x['passed'] else 'FAIL'}")
        lines.append(f"  {d['number']:<2} {d['scenario']:<26}" + "".join(f"{c:<{w}}" for c in cells))
    lines.append(f"  {'':<2} {'deficits passed':<26}" + "".join(f"{str(r['deficits_passed']) + '/7':<{w}}" for r in reports))
    lines += ["", "Stale-Intent Stress (gates | jerk mean | overshoot m | gaze lead ms)"]
    for k, row in enumerate(reports[0]["stress"]):
        label = f"  {row['number']}. {row['scenario']} @ {row['lag_ms']} ms"
        cells = []
        for r in reports:
            x = r["stress"][k]
            cells.append(f"{x['gates_passed']}/{x['gates_total']} | {_n(x['jerk_moving_mean'], 1)} | "
                         f"{_n(x['overshoot_mean_m'])} | {_n(x['gaze_lead_mean_ms'], 0)}")
        lines.append(label)
        lines += [f"      {n:<{w}} {c}" for n, c in zip(names, cells)]
    lines += ["", "Scenario 1 learned interrupt reflex (target < 100 ms, low calm false-interrupts)"]
    for r in reports:
        ax = r.get("ambush_reflex") or {}
        lines.append(f"  {r['policy']:<{w}} react {_n(ax.get('reaction_latency_ms'), 1)} ms | "
                     f"interrupt {_n(ax.get('interrupt_latency_ms'), 1)} ms | "
                     f"pre_attack_fp {ax.get('pre_attack_false_interrupts', 'n/a')} | "
                     f"thr {_n(r.get('interrupt_threshold'), 2)}")
    lines += ["", "Scenario 8 living_neighborhood_routine (low-pace vs high-pace cruise, m/s)"]
    for r in reports:
        lv = r["living"]
        lines.append(f"  {r['policy']:<{w}} slow {_n(lv['slow_cruise_mps'])} fast {_n(lv['fast_cruise_mps'])} "
                     f"sep {_n(lv['pace_separation_mps'])} gates {lv['gates_passed']}/{lv['gates_total']} | "
                     f"calm_int {lv.get('calm_interrupts', 0)} ({_n((lv.get('calm_false_interrupt_rate') or 0.0) * 100, 3)}%)")
    lines += ["", "25-NPC batched System-1 frame (target < 2.0 ms)"]
    for r in reports:
        t = r["timing_25"]
        fw_cpu = t.get("cpu_forward_median_ms", t.get("forward_median_ms"))
        fw_gpu = t.get("gpu_forward_median_ms")
        ok = "OK" if (fw_cpu if fw_cpu is not None else t["median_ms"]) < 2.0 else "SLOW"
        lines.append(f"  {r['policy']:<{w}} frame median {t['median_ms']:.3f} ms (p95 {t['p95_ms']:.3f}) | encoder "
                     f"{t['encoder_median_ms']:.3f} ms | net CPU {_n(fw_cpu, 3)} ms | GPU {_n(fw_gpu, 3)} ms  [{ok}]")
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--checkpoints", "--ckpt-dir", dest="checkpoints", nargs="+",
                    default=[str(ROOT / "checkpoints" / "wp3")],
                    help="checkpoint files ([Name=]path.pt) or directories holding s1_{gru,cfc,flow}.pt")
    ap.add_argument("--onnx", nargs="*", default=[],
                    help="optional ONNX models as [Name=]model.onnx[:meta_ckpt.pt]")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "wp3_showdown.json")
    ap.add_argument("--lags", default="0,500,1000")
    ap.add_argument("--world", default="bayview_promenade", help="Scenario 8 world ('none' = generic spots)")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--timing-reps", type=int, default=50)
    ap.add_argument("--interrupt-threshold", type=float, default=None,
                    help="override calibrated interrupt threshold stored in checkpoint")
    ap.add_argument("--no-baselines", action="store_true")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--replay", action="store_true", help="export HTML replays for every learned policy")
    ap.add_argument("--replay-dir", type=Path, default=ROOT / "results" / "replays")
    args = ap.parse_args(argv)
    try:
        import torch
    except ImportError:
        print("eval_s1.py needs PyTorch: pip install torch", file=sys.stderr)
        return 2
    if args.device == "cpu":
        torch.set_num_threads(1)
    lags = [int(x) for x in args.lags.split(",") if x.strip()]
    world = None if args.world == "none" else args.world
    policies: dict[str, Factory] = {} if args.no_baselines else baseline_policies()
    learned = learned_policies(find_checkpoints(args.checkpoints), interrupt_threshold=args.interrupt_threshold,
                               device=args.device)
    if args.onnx:
        learned.update(onnx_policies(args.onnx, interrupt_threshold=args.interrupt_threshold))
    if not learned:
        print(f"no WP3 checkpoints found in {args.checkpoints}", file=sys.stderr)
        return 2
    policies.update(learned)
    reports = []
    for name, fac in policies.items():
        print(f"evaluating {name} ...", flush=True)
        reports.append(evaluate_policy(name, fac, lags, world, args.seed_offset, args.timing_reps))
    print("\nWP3 System-1 Showdown\n")
    print(format_showdown(reports))
    out: dict[str, Any] = {"benchmark": "npc-bench", "work_package": 3, "lags_ms": lags, "world": world,
                           "policies": reports}
    if args.replay:
        from npc_bench.scenarios import BlindAlleyLKP
        from npc_bench.viz import ReplayRecorder, export_replay_html
        paths = []
        for name, fac in learned.items():
            for cls in (AmbushMidSentence, BlindAlleyLKP, SilentGrudge50Turns, MarketPanic25NPCs):
                sc = cls(seed=cls.default_seed + args.seed_offset, s1_factory=fac)
                rec = ReplayRecorder(title=f"Scenario {cls.number}: {cls.name} ({name})")
                sc.run(attach=rec.attach)
                paths.append(str(export_replay_html(rec.to_trace(sc.harness),
                                                    args.replay_dir / f"s{cls.number}_{cls.name}__{name}.html")))
            sc8 = LivingNeighborhoodRoutine(seed=LivingNeighborhoodRoutine.default_seed + args.seed_offset,
                                            s1_factory=fac, world_id=world)
            rec8 = ReplayRecorder(title=f"Scenario 8: living_neighborhood_routine ({name})")
            sc8.run(attach=rec8.attach)
            suffix = f"__{world}" if world else ""
            paths.append(str(export_replay_html(
                rec8.to_trace(sc8.harness),
                args.replay_dir / f"s8_living_neighborhood_routine__{name}{suffix}.html")))
        out["replays"] = paths
        print(f"\n{len(paths)} replays written to {args.replay_dir}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"\nJSON written to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

#!/usr/bin/env python3
"""WP5 Closed-Loop Evaluation & V1 vs. V2 LatentFiLMBridge Showdown.

Evaluates closed-loop System 2 (``s2_grpo_merged`` + ``TeacherPromptFormatter(canon=True)`` + prefix caching)
paired with:
  * V1 Symbolic: ``s1_gru_v2.pt`` (or ``s1_winner_v2.onnx``)
  * V2 Bridge Stage 3a: frozen ``s1_gru_v2.pt`` + ``bridge_s3a.pt``
  * V2 Bridge Stage 3b: co-tuned ``s1_v2_bridged.pt`` + ``bridge_s3b.pt``

Runs:
  1. Full 7-Deficit suite (S1-S7, default 200 ms simulated lag)
  2. Stale-Intent Stress Table (0 / 500 / 1000 ms lag on S1 Ambush, S5 Silent Grudge, S6 Market Panic)
  3. Scenario 8 (living_neighborhood_routine, bayview_promenade)
  4. 25-NPC CPU System-1 (+ Bridge) timing benchmark
  5. Optional HTML5 replay export for S1, S4, S5, S6, S8
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.metrics import crowd_dispersion, motion_realism  # noqa: E402
from npc_bench.s2_local_brain import BrainStats, LocalSystem2Brain  # noqa: E402
from npc_bench.scenarios import (  # noqa: E402
    ALL_SCENARIOS,
    AmbushMidSentence,
    DeceptionPersuasion,
    LivingNeighborhoodRoutine,
    MarketPanic25NPCs,
    Scenario,
    SilentGrudge50Turns,
)
from npc_bench.types import MS_PER_TICK  # noqa: E402
from npc_bench.viz import ReplayRecorder, export_replay_html  # noqa: E402

STRESS_SCENARIOS: tuple[type[Scenario], ...] = (AmbushMidSentence, SilentGrudge50Turns, MarketPanic25NPCs)
REPLAY_NUMBERS: frozenset[int] = frozenset({1, 4, 5, 6, 8})


def _merge_brain_stats(dst: BrainStats, src: BrainStats) -> None:
    dst.calls += src.calls
    dst.parse_errors += src.parse_errors
    dst.illegal += src.illegal
    dst.fallbacks += src.fallbacks
    dst.latency_ms.extend(src.latency_ms)
    dst.errors.extend(src.errors)
    dst.prefix_cache_hits += src.prefix_cache_hits
    dst.prefix_cache_misses += src.prefix_cache_misses
    dst.prefill_tokens_saved += src.prefill_tokens_saved


def _stats_summary(st: BrainStats) -> dict[str, Any]:
    d = st.to_dict()
    d["json_valid_pct"] = round(100.0 * (1.0 - st.parse_error_rate), 3)
    d["illegal_affordances"] = st.illegal
    d["p50_latency_ms"] = round(float(np.median(st.latency_ms)), 2) if st.latency_ms else 0.0
    d["p95_latency_ms"] = round(float(np.percentile(st.latency_ms, 95)), 2) if st.latency_ms else 0.0
    return d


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


def _gate_rows(res: Any) -> list[dict[str, Any]]:
    return [
        {
            "name": g.name,
            "measured": g.measured if isinstance(g.measured, (int, float, bool, str, type(None))) else str(g.measured),
            "op": g.op,
            "threshold": g.threshold,
            "unit": g.unit,
            "passed": bool(g.passed),
        }
        for g in res.gates
    ]


def _wire_bridge_callback(h: Any) -> None:
    """Attach System-2 -> BridgedSystem1Wrapper latent handoff respecting exact bus latency."""
    s1, s2 = h.s1, h.s2
    push = getattr(s1, "push_latent", None)
    if push is None or not hasattr(s2, "on_latent"):
        return
    lat_ticks = int(h.s2_latency_ticks)

    def _on_latent(npc_id: str, tick: int, h_vec: Any) -> None:
        try:
            push(npc_id, h_vec, tick, release_tick=tick + lat_ticks)
        except TypeError:
            push(npc_id, h_vec, tick)

    s2.on_latent = _on_latent


def _time_25_cpu(s1_factory: Callable[[int], Any], reps: int = 80, seed_offset: int = 0) -> dict[str, Any]:
    """25-NPC CPU batched frame time (including bridge overhead when bridged)."""
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:  # pragma: no cover - ONNX-only environment
        torch = None  # type: ignore[assignment]

    sc = MarketPanic25NPCs(seed=MarketPanic25NPCs.default_seed + seed_offset, s1_factory=s1_factory)
    h = sc.setup()
    h.run(60)
    obs = [h._s1_observation(h.agents[a], h.world.tick - 1) for a in sorted(h.agents)]
    pol = s1_factory(0)
    # Seed 8 Tier-0/1 NPCs with realistic latents (leaving 17 Tier-2 crowd NPCs with has_latent=0)
    if hasattr(pol, "push_latent") and hasattr(pol, "bridge"):
        s2_dim = int(pol.bridge.s2_dim)
        rng = np.random.default_rng(0)
        for o in obs[:8]:
            pol.push_latent(o.npc_id, rng.normal(size=(s2_dim,)).astype(np.float32), o.tick)
    pol.step_batch(obs)
    pol.reset_timing()
    for _ in range(reps):
        pol.step_batch(obs)
    ts = sorted(pol.batch_timings_ms)
    out: dict[str, Any] = {
        "n_npcs": len(obs),
        "reps": reps,
        "median_ms": round(float(ts[len(ts) // 2]), 4),
        "mean_ms": round(float(sum(ts) / len(ts)), 4),
        "p95_ms": round(float(ts[min(len(ts) - 1, int(0.95 * len(ts)))]), 4),
    }

    # Measure raw CPU forward (and isolated bridge delta if bridged)
    from npc_bench.obs_encoder import EgocentricObsEncoder
    enc = EgocentricObsEncoder().encode_batch(obs)
    if getattr(pol, "ort_session", None) is not None:
        sess = pol.ort_session
        in_names = pol._ort_in_names
        out_names = pol._ort_out_names
        feeds = {in_names[0]: enc.obs, in_names[1]: enc.cond}
        if getattr(pol, "recurrent", False):
            feeds[in_names[2]] = np.zeros((len(obs), int(pol._hidden_dim)), dtype=np.float32)
        bridged_onnx = len(in_names) >= 4 and hasattr(pol, "_compute_film_deltas_np")
        ids_t = tuple(o.npc_id for o in obs)
        ticks_t = [int(o.tick) for o in obs]
        if bridged_onnx:
            d = pol._compute_film_deltas_np(ids_t, ticks_t, obs)
            feeds[in_names[3]] = (np.array(d, copy=True) if d is not None
                                  else np.zeros((len(obs), 4 * int(pol._hidden_dim)), dtype=np.float32))
        for _ in range(5):
            sess.run(out_names, feeds)
        fw = []
        for _ in range(reps):
            t0 = time.perf_counter()
            sess.run(out_names, feeds)
            fw.append((time.perf_counter() - t0) * 1000.0)
        fw.sort()
        out["cpu_forward_median_ms"] = round(float(fw[len(fw) // 2]), 4)
        out["bridge_overhead_median_ms"] = 0.0
        if bridged_onnx:
            for _ in range(5):
                pol._compute_film_deltas_np(ids_t, ticks_t, obs)
            bfw = []
            for _ in range(reps):
                t0 = time.perf_counter()
                pol._compute_film_deltas_np(ids_t, ticks_t, obs)
                bfw.append((time.perf_counter() - t0) * 1000.0)
            bfw.sort()
            out["bridge_overhead_median_ms"] = round(float(bfw[len(bfw) // 2]), 4)
            out["backend"] = "onnx_bridged"
    elif getattr(pol, "model", None) is not None:
        m_cpu = copy.deepcopy(pol.model).to("cpu").eval()
        o_cpu = torch.from_numpy(enc.obs)
        c_cpu = torch.from_numpy(enc.cond)
        st_cpu = m_cpu.initial_state(len(obs), "cpu") if m_cpu.recurrent else None
        with torch.inference_mode():
            for _ in range(5):
                m_cpu.step(o_cpu, c_cpu, st_cpu)
            fw = []
            for _ in range(reps):
                t0 = time.perf_counter()
                m_cpu.step(o_cpu, c_cpu, st_cpu)
                fw.append((time.perf_counter() - t0) * 1000.0)
        fw.sort()
        out["cpu_forward_median_ms"] = round(float(fw[len(fw) // 2]), 4)
        if getattr(pol, "bridge", None) is not None and hasattr(pol, "compute_film_deltas"):
            ids_t = tuple(o.npc_id for o in obs)
            ticks_t = [int(o.tick) for o in obs]
            with torch.inference_mode():
                for _ in range(5):
                    pol.compute_film_deltas(ids_t, ticks_t, obs)
                bfw = []
                for _ in range(reps):
                    t0 = time.perf_counter()
                    pol.compute_film_deltas(ids_t, ticks_t, obs)
                    bfw.append((time.perf_counter() - t0) * 1000.0)
            bfw.sort()
            out["bridge_overhead_median_ms"] = round(float(bfw[len(bfw) // 2]), 4)
        else:
            out["bridge_overhead_median_ms"] = 0.0
    return out


def _make_s1_factory(s1_ckpt: str, bridge_ckpt: Optional[str] = None, *,
                     device: str = "cpu", name: Optional[str] = None, bridged_onnx: Optional[str] = None,
                     crisis_override: bool = True) -> Callable[[int], Any]:
    """S1 factory: plain Torch / ONNX S1, Torch ``BridgedSystem1Wrapper`` (``bridge_ckpt``) or ONNX-accelerated
    ``BridgedSystem1Wrapper`` (``bridge_ckpt`` + ``bridged_onnx``; ``s1_ckpt`` then only supplies metadata such as
    ``interrupt_threshold`` / ``misc_loss``)."""
    if bridge_ckpt is not None and bridged_onnx is not None:
        from npc_bench.bridge import BridgedSystem1Wrapper
        meta = None if s1_ckpt.endswith(".onnx") else s1_ckpt
        return BridgedSystem1Wrapper.factory(meta, bridge_ckpt, backend="onnx", onnx_path=bridged_onnx,
                                             name=name, crisis_override=crisis_override)
    if s1_ckpt.endswith(".onnx") or ".onnx:" in s1_ckpt:
        from npc_bench.s1_policy_wrapper import OnnxSystem1Policy
        if ":" in s1_ckpt:
            onnx_p, meta_p = s1_ckpt.split(":", 1)
            meta = Path(meta_p)
        else:
            onnx_p = s1_ckpt
            sib = Path(onnx_p).with_name("s1_gru_v2.pt")
            meta = sib if sib.exists() else None
        return OnnxSystem1Policy.factory(Path(onnx_p), meta, name=name)
    if bridge_ckpt is not None:
        from npc_bench.bridge import BridgedSystem1Wrapper, load_bridge
        from npc_bench.s1_models import load_checkpoint
        model, payload = load_checkpoint(s1_ckpt, map_location=device)
        bridge, _bpay = load_bridge(bridge_ckpt, map_location=device)
        th = payload.get("extra", {}).get("interrupt_threshold")
        if th is None:
            th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
        misc_loss = str(payload.get("extra", {}).get("misc_loss", "ce"))
        return lambda seed: BridgedSystem1Wrapper(
            model,
            bridge=bridge,
            seed=seed,
            interrupt_threshold=float(th),
            misc_loss=misc_loss,
            device=device,
            name=name,
            crisis_override=crisis_override,
        )
    from npc_bench.s1_policy_wrapper import TorchSystem1Policy
    return TorchSystem1Policy.factory(s1_ckpt, device=device, name=name)


def evaluate_closed_loop(
    policy_name: str,
    s1_factory: Callable[[int], Any],
    s2_factory: Callable[[int], LocalSystem2Brain],
    *,
    lags: Sequence[int] = (0, 500, 1000),
    s8_world: str = "bayview_promenade",
    seed_offset: int = 0,
    timing_reps: int = 80,
    replay_dir: Optional[Path] = None,
    replay_tag: Optional[str] = None,
) -> dict[str, Any]:
    t_all = time.perf_counter()
    agg_s2 = BrainStats()
    deficits_s2 = BrainStats()
    deficits_out: list[dict[str, Any]] = []
    ambush_reflex: dict[str, Any] = {}
    highlights: dict[str, Any] = {}

    print(f"\n=== Evaluating [{policy_name}] ===", flush=True)
    # 1. Full 7-Deficit Suite (default 200 ms simulated lag)
    for cls in ALL_SCENARIOS:
        t0 = time.perf_counter()
        sc = cls(seed=cls.default_seed + seed_offset, s1_factory=s1_factory, s2_factory=s2_factory)
        rec = ReplayRecorder() if (replay_dir is not None and cls.number in REPLAY_NUMBERS) else None

        def _attach(h: Any, r: Optional[ReplayRecorder] = rec) -> None:
            _wire_bridge_callback(h)
            if r is not None:
                r.attach(h)

        res = sc.run(attach=_attach)
        h = sc.harness
        s2_st = h.s2.stats
        _merge_brain_stats(agg_s2, s2_st)
        _merge_brain_stats(deficits_s2, s2_st)
        gp = sum(g.passed for g in res.gates)
        gt = len(res.gates)
        row: dict[str, Any] = {
            "number": cls.number,
            "scenario": cls.name,
            "passed": bool(res.passed),
            "gates_passed": gp,
            "gates_total": gt,
            "failed_gates": [g.name for g in res.gates if not g.passed],
            "gates": _gate_rows(res),
            "s2_calls_by_tier": res.metrics.get("s2_calls_by_tier", {}),
            "s2_stats": _stats_summary(s2_st),
            "elapsed_s": round(time.perf_counter() - t0, 2),
        }
        if cls is AmbushMidSentence:
            ambush_reflex = _ambush_reflex_stats(h, res)
            row["ambush_reflex"] = ambush_reflex
            highlights["S1_ambush"] = ambush_reflex
        elif cls is DeceptionPersuasion:
            highlights["S4_deception"] = {
                "buffer_before_lie": res.metrics.get("buffer_before_lie"),
                "buffer_after_lie": res.metrics.get("buffer_after_lie"),
                "intents_checked": res.metrics.get("intents_checked"),
                "invalid_intents": res.metrics.get("invalid_intents"),
                "gates": {g.name: {"measured": g.measured, "passed": g.passed} for g in res.gates},
            }
            row["highlights"] = highlights["S4_deception"]
        elif cls is SilentGrudge50Turns:
            highlights["S5_grudge"] = {
                "relationship_at_return": res.metrics.get("relationship_at_return"),
                "gates": {g.name: {"measured": g.measured, "passed": g.passed} for g in res.gates},
            }
            row["highlights"] = highlights["S5_grudge"]
        elif cls is MarketPanic25NPCs:
            t0_s = int(res.metrics.get("shout_tick", 60))
            t1_s = min(len(h.frames) - 1, t0_s + sc.ctx.get("window", 180))
            disp = crowd_dispersion(h, sc.ctx["civilians"], t0_s, t1_s, tuple(sc.ctx["theft_pos"]))
            mr = motion_realism(h)
            highlights["S6_market"] = {
                "merchants_locked": res.metrics.get("merchants_locked"),
                "tier2_s2_calls": res.metrics.get("s2_calls_by_tier", {}).get("2", 0),
                "flee_resultant_length": res.metrics.get("flee_resultant_length"),
                "jerk_moving_mean": mr.get("jerk_moving_mean"),
                "crowd_dispersion": disp,
                "gates": {g.name: {"measured": g.measured, "passed": g.passed} for g in res.gates},
            }
            row["highlights"] = highlights["S6_market"]
        deficits_out.append(row)
        if rec is not None and replay_dir is not None:
            tag = replay_tag or policy_name.lower().replace(" ", "_")
            out_html = replay_dir / f"s{cls.number}_{cls.name}_{tag}.html"
            export_replay_html(rec.to_trace(h), out_html)
        print(
            f"  [S{cls.number} {cls.name:<26}] {gp:2d}/{gt:<2d} {'PASS' if res.passed else 'FAIL'} | "
            f"S2 calls={s2_st.calls:3d} valid={100*(1-s2_st.parse_error_rate):.1f}% "
            f"illegal={s2_st.illegal} mean={s2_st.mean_latency_ms:.0f}ms "
            f"hit={s2_st.prefix_cache_hit_rate*100:.0f}% ({row['elapsed_s']:.1f}s)",
            flush=True,
        )

    # 2. Stale-Intent Stress Table (0 / 500 / 1000 ms lag on S1, S5, S6)
    stress_out: list[dict[str, Any]] = []
    for cls in STRESS_SCENARIOS:
        for lag in lags:
            t0 = time.perf_counter()
            ticks = int(round(lag / MS_PER_TICK))
            sc = cls(seed=cls.default_seed + seed_offset, s1_factory=s1_factory, s2_factory=s2_factory,
                     s2_latency_ticks=ticks)
            res = sc.run(attach=_wire_bridge_callback)
            h = sc.harness
            s2_st = h.s2.stats
            _merge_brain_stats(agg_s2, s2_st)
            mr = motion_realism(h)
            row_s: dict[str, Any] = {
                "scenario": cls.name,
                "number": cls.number,
                "lag_ms": int(lag),
                "passed": bool(res.passed),
                "gates_passed": sum(g.passed for g in res.gates),
                "gates_total": len(res.gates),
                "failed_gates": [g.name for g in res.gates if not g.passed],
                **mr,
                "s1_ms_per_frame": h.s1.mean_batch_ms(),
                "s2_calls": s2_st.calls,
                "s2_mean_ms": round(s2_st.mean_latency_ms, 1),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
            if cls is AmbushMidSentence:
                row_s.update(_ambush_reflex_stats(h, res))
            if cls is MarketPanic25NPCs and "shout_tick" in res.metrics:
                t0_s = int(res.metrics["shout_tick"])
                t1_s = min(len(h.frames) - 1, t0_s + sc.ctx.get("window", 180))
                row_s.update({f"crowd_{k}": v for k, v in crowd_dispersion(
                    h, sc.ctx["civilians"], t0_s, t1_s, tuple(sc.ctx["theft_pos"])).items()})
            stress_out.append(row_s)
            print(
                f"  [Stress S{cls.number} @{lag:4d}ms] {row_s['gates_passed']}/{row_s['gates_total']} | "
                f"jerk={mr.get('jerk_moving_mean', 0):.2f} over={mr.get('overshoot_mean_m', 0):.3f} "
                f"osc={mr.get('oscillations', 0)} gaze={mr.get('gaze_lead_mean_ms', 0) or 0:.0f}ms "
                f"({row_s['elapsed_s']:.1f}s)",
                flush=True,
            )

    # 3. Scenario 8: living_neighborhood_routine
    t0 = time.perf_counter()
    sc8 = LivingNeighborhoodRoutine(
        seed=LivingNeighborhoodRoutine.default_seed + seed_offset,
        s1_factory=s1_factory,
        s2_factory=s2_factory,
        world_id=None if s8_world.lower() == "none" else s8_world,
    )
    rec8 = ReplayRecorder() if replay_dir is not None else None

    def _attach8(h: Any) -> None:
        _wire_bridge_callback(h)
        if rec8 is not None:
            rec8.attach(h)

    res8 = sc8.run(attach=_attach8)
    h8 = sc8.harness
    _merge_brain_stats(agg_s2, h8.s2.stats)
    m8 = res8.metrics
    slow, fast = m8.get("slow_cruise_mps"), m8.get("fast_cruise_mps")
    int_events = [e for e in h8.events if e["type"] == "interrupt"]
    total_npc_frames = max(1, len(h8.frames) * max(1, len(h8.agents)))
    living_out = {
        "passed": bool(res8.passed),
        "gates_passed": sum(g.passed for g in res8.gates),
        "gates_total": len(res8.gates),
        "failed_gates": [g.name for g in res8.gates if not g.passed],
        "gates": _gate_rows(res8),
        "slow_cruise_mps": slow,
        "fast_cruise_mps": fast,
        "pace_separation_mps": (fast - slow) if slow is not None and fast is not None else None,
        "linger_dwell_s": m8.get("linger_dwell_s"),
        "hurry_dwell_s": m8.get("hurry_dwell_s"),
        "calm_interrupts": len(int_events),
        "calm_false_interrupt_rate": len(int_events) / total_npc_frames,
        "s1_ms_per_frame": h8.s1.mean_batch_ms(),
        "s2_stats": _stats_summary(h8.s2.stats),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    if rec8 is not None and replay_dir is not None:
        tag = replay_tag or policy_name.lower().replace(" ", "_")
        export_replay_html(rec8.to_trace(h8), replay_dir / f"s8_living_neighborhood_routine_{tag}.html")
    print(
        f"  [S8 living_routine] {living_out['gates_passed']}/{living_out['gates_total']} | "
        f"slow={slow or 0:.2f} fast={fast or 0:.2f} sep={(living_out['pace_separation_mps'] or 0):.2f} m/s | "
        f"calm_int={len(int_events)} ({living_out['calm_false_interrupt_rate']*100:.3f}%) ({living_out['elapsed_s']:.1f}s)",
        flush=True,
    )

    # 4. 25-NPC CPU timing
    timing_25 = _time_25_cpu(s1_factory, reps=timing_reps, seed_offset=seed_offset)
    print(
        f"  [Timing 25-NPC CPU] frame={timing_25['median_ms']:.3f}ms "
        f"net={timing_25.get('cpu_forward_median_ms', 0):.3f}ms "
        f"bridge={timing_25.get('bridge_overhead_median_ms', 0):.4f}ms",
        flush=True,
    )

    total_gates_passed = sum(d["gates_passed"] for d in deficits_out)
    total_gates = sum(d["gates_total"] for d in deficits_out)
    return {
        "policy": policy_name,
        "interrupt_threshold": getattr(s1_factory(0), "interrupt_threshold", None),
        "deficits": deficits_out,
        "deficits_passed": sum(d["passed"] for d in deficits_out),
        "deficits_gates_passed": total_gates_passed,
        "deficits_gates_total": total_gates,
        "deficits_s2_stats": _stats_summary(deficits_s2),
        "ambush_reflex": ambush_reflex,
        "highlights": highlights,
        "stress": stress_out,
        "living": living_out,
        "timing_25": timing_25,
        "s2_overall_stats": _stats_summary(agg_s2),
        "elapsed_s": round(time.perf_counter() - t_all, 2),
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2-model", default="checkpoints/wp4/s2_grpo_merged")
    ap.add_argument("--s1-v1", default="checkpoints/wp3_v2/s1_gru_v2.pt",
                    help="V1 System-1 checkpoint (.pt or .onnx)")
    ap.add_argument("--v2-3a", default=None, help="optional Stage 3a bridge checkpoint (paired with --s1-v1)")
    ap.add_argument("--v2-3b-s1", default=None, help="optional Stage 3b co-tuned System-1 checkpoint")
    ap.add_argument("--v2-3b-bridge", default=None, help="optional Stage 3b bridge checkpoint")
    ap.add_argument("--reuse-v1", type=Path, default=None,
                    help="reuse an already-recorded V1 baseline JSON (e.g. results/wp5_v1_baseline.json)")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "wp5_showdown.json")
    ap.add_argument("--lags", default="0,500,1000")
    ap.add_argument("--world", default="bayview_promenade")
    ap.add_argument("--seed-offset", type=int, default=0)
    ap.add_argument("--timing-reps", type=int, default=80)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--compile-decode", action="store_true")
    ap.add_argument("--no-prefix-cache", action="store_true")
    ap.add_argument("--export-replays", action="store_true")
    ap.add_argument("--replay-dir", type=Path, default=ROOT / "results" / "replays_wp5")
    ap.add_argument("--prompt-mode", choices=("full", "lean"), default="full",
                    help="System-2 prompt layout: full L0 (default) or Lean L0 v2")
    ap.add_argument("--quant", choices=("none", "nf4"), default="none", help="S2 weight quantisation")
    ap.add_argument("--constrained", action="store_true", help="XGrammar JSON-schema constrained S2 decoding")
    ap.add_argument("--persona-bank", default=None, help="PersonaBank .pt for activation steering")
    ap.add_argument("--style-alpha", type=float, default=0.0)
    ap.add_argument("--affect-alpha", type=float, default=0.0)
    ap.add_argument("--persona-mode", choices=("residual", "lowrank", "both"), default="residual")
    ap.add_argument("--v2-3a-onnx", default=None,
                    help="bridged ONNX export of the Stage-3a S1 (4 inputs) -> ONNX-accelerated V2_Bridge_3a")
    ap.add_argument("--v2-3b-onnx", default=None,
                    help="bridged ONNX export of the Stage-3b S1 (4 inputs) -> ONNX-accelerated V2_Bridge_3b")
    ap.add_argument("--no-crisis-override", action="store_true",
                    help="disable the reflex crisis-override gate (A/B against the V2 stale-h_t behaviour)")
    args = ap.parse_args(argv)
    crisis_override = not args.no_crisis_override

    lags = [int(x) for x in args.lags.split(",") if x.strip()]
    replay_dir = args.replay_dir if args.export_replays else None
    if replay_dir is not None:
        replay_dir.mkdir(parents=True, exist_ok=True)

    s2_backend = "llamacpp" if str(args.s2_model).lower().endswith(".gguf") else "hf"
    s2_factory = LocalSystem2Brain.factory(
        args.s2_model,
        s2_backend,
        temperature=0.0,
        max_new_tokens=args.max_new_tokens,
        use_chat_template=True,
        enable_thinking=False,
        use_prefix_cache=not args.no_prefix_cache,
        return_latent=True,
        compile_decode=args.compile_decode,
        use_teacher_formatter=True,
        prompt_mode=args.prompt_mode,
        quant=None if args.quant == "none" else args.quant,
        constrained=bool(args.constrained),
        persona_bank_path=args.persona_bank,
        style_alpha=float(args.style_alpha),
        affect_alpha=float(args.affect_alpha),
        persona_mode=args.persona_mode,
    )
    run_meta = {"s2_model": args.s2_model, "prompt_mode": args.prompt_mode, "quant": args.quant,
                "constrained": bool(args.constrained), "persona_bank": args.persona_bank,
                "style_alpha": args.style_alpha, "affect_alpha": args.affect_alpha,
                "persona_mode": args.persona_mode, "crisis_override": crisis_override}

    reports: list[dict[str, Any]] = []
    # 1. V1 Symbolic
    if args.reuse_v1 is not None and args.reuse_v1.exists():
        prev = json.loads(args.reuse_v1.read_text(encoding="utf-8"))
        v1_rep = prev["reports"][0] if "reports" in prev else prev
        print(f"Reusing recorded V1 baseline from {args.reuse_v1} ({v1_rep['policy']})", flush=True)
        reports.append(v1_rep)
    else:
        s1_v1_fac = _make_s1_factory(args.s1_v1, None, device="cpu", name="V1_Symbolic")
        rep = evaluate_closed_loop(
            "V1_Symbolic",
            s1_v1_fac,
            s2_factory,
            lags=lags,
            s8_world=args.world,
            seed_offset=args.seed_offset,
            timing_reps=args.timing_reps,
            replay_dir=replay_dir,
            replay_tag="v1",
        )
        reports.append(rep)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**run_meta, "reports": reports}, indent=2), encoding="utf-8")

    # 2. V2 Stage 3a (frozen S1 + bridge_s3a)
    if args.v2_3a:
        s1_3a_fac = _make_s1_factory(args.s1_v1, args.v2_3a, device="cpu", name="V2_Bridge_3a",
                                     bridged_onnx=args.v2_3a_onnx, crisis_override=crisis_override)
        rep_3a = evaluate_closed_loop(
            "V2_Bridge_3a",
            s1_3a_fac,
            s2_factory,
            lags=lags,
            s8_world=args.world,
            seed_offset=args.seed_offset,
            timing_reps=args.timing_reps,
            replay_dir=None,  # export replays for V1 vs winning V2 (3b)
        )
        reports.append(rep_3a)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({**run_meta, "reports": reports}, indent=2), encoding="utf-8")

    # 3. V2 Stage 3b (co-tuned S1 + bridge_s3b)
    if args.v2_3b_s1 and args.v2_3b_bridge:
        s1_3b_fac = _make_s1_factory(args.v2_3b_s1, args.v2_3b_bridge, device="cpu", name="V2_Bridge_3b",
                                     bridged_onnx=args.v2_3b_onnx, crisis_override=crisis_override)
        rep_3b = evaluate_closed_loop(
            "V2_Bridge_3b",
            s1_3b_fac,
            s2_factory,
            lags=lags,
            s8_world=args.world,
            seed_offset=args.seed_offset,
            timing_reps=args.timing_reps,
            replay_dir=replay_dir,
            replay_tag="v2_3b",
        )
        reports.append(rep_3b)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({**run_meta, "reports": reports}, indent=2), encoding="utf-8")
    print(f"\nSaved evaluation report -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

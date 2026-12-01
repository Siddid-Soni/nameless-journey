#!/usr/bin/env python3
"""Run the npc-bench 7-deficit scorecard plus the WP2 Stale-Intent Stress scorecard.

* WP1: all seven seeded diagnostic scenarios with the deterministic reference
  controllers (pass/fail gates vs thresholds), plus the same suite with
  ``HumanPriorSystem1`` side by side.
* WP2: Scenarios 1, 5 and 6 under 0 / 500 / 1000 ms injected System-2 lag for
  ``ReferenceSystem1`` vs ``HumanPriorSystem1`` with continuous motion-realism
  headroom metrics (jerk, overshoot/oscillation, gaze-before-body lead, crowd
  dispersion/entropy, batched 25-NPC frame time).
* ``--replay`` exports self-contained HTML5 replays of Scenarios 1, 3, 5 and 6.
* ``--world <world_id|random>`` (WP2.5) additionally runs the 7 scenarios canon-bound to that world
  (character personas + named ties; informational "canon scorecard") and binds the replays to it, so
  they show character names, faction tags and ally / rival tie lines.
* WP2.6: Scenario 8 ``living_neighborhood_routine`` runs as an informational living-world gate
  (``HumanPriorSystem1``; bound to ``--world`` or, by default, ``bayview_promenade``): pace / linger
  speed and dwell separation, the zero-LLM world-beat shelter shift and System-2 agenda mutation.
  ``--replay`` also exports its HTML replay (activity spots, world-beat pill, per-NPC agenda on hover).

Writes a structured JSON report (default ``results/baseline_scorecard.json``).
"""
from __future__ import annotations

import argparse
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from npc_bench import TICK_HZ, __version__
from npc_bench.human_priors import HumanPriorSystem1
from npc_bench.interfaces import BaseSystem1Policy
from npc_bench.metrics import Gate, ScenarioResult, crowd_dispersion, motion_realism
from npc_bench.obs_encoder import EgocentricObsEncoder
from npc_bench.reference_agents import ReferenceSystem1
from npc_bench.scenarios import (
    AmbushMidSentence,
    BlindAlleyLKP,
    LivingNeighborhoodRoutine,
    MarketPanic25NPCs,
    Scenario,
    SilentGrudge50Turns,
    run_all,
)
from npc_bench.types import MS_PER_TICK
from npc_bench.viz import ReplayRecorder, export_replay_html

ROOT = Path(__file__).resolve().parent


def _fmt(value: Any) -> str:
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 1000 else f"{value:.0f}"
    if value is None:
        return "n/a"
    return str(value)


def _gate_row(g: Gate) -> tuple[str, str, str, str]:
    unit = f" {g.unit}" if g.unit and not isinstance(g.measured, bool) else ""
    return (g.name, _fmt(g.measured) + unit, f"{g.op} {_fmt(g.threshold)}{unit}", "PASS" if g.passed else "FAIL")


def format_scorecard(results: Sequence[ScenarioResult]) -> str:
    rows: list[tuple[str, str, str, str, str, str]] = []
    for r in results:
        for i, g in enumerate(r.gates):
            name, measured, threshold, verdict = _gate_row(g)
            rows.append((str(r.number) if i == 0 else "", r.scenario if i == 0 else "", name, measured,
                         threshold, verdict))
        rows.append(("", "", "", "", "", ""))
    header = ("#", "Scenario", "Gate", "Measured", "Threshold", "Result")
    widths = [max(len(header[c]), *(len(row[c]) for row in rows)) for c in range(len(header))]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [sep, "| " + " | ".join(h.ljust(w) for h, w in zip(header, widths)) + " |", sep.replace("-", "=")]
    for row in rows[:-1]:
        if not any(row):
            lines.append(sep)
            continue
        lines.append("| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |")
    lines.append(sep)
    return "\n".join(lines)


def format_summary(results: Sequence[ScenarioResult]) -> str:
    lines = []
    for r in results:
        verdict = "PASS" if r.passed else "FAIL"
        lines.append(f"  [{verdict}] {r.number}. {r.scenario:<26} {r.deficit}")
    n_pass = sum(r.passed for r in results)
    lines.append(f"\n  {n_pass}/{len(results)} deficits passed")
    return "\n".join(lines)


POLICIES: dict[str, Callable[[int], BaseSystem1Policy]] = {
    "ReferenceSystem1": lambda s: ReferenceSystem1(s),
    "HumanPriorSystem1": lambda s: HumanPriorSystem1(s),
}
STRESS_SCENARIOS: tuple[type[Scenario], ...] = (AmbushMidSentence, SilentGrudge50Turns, MarketPanic25NPCs)
REPLAY_SCENARIOS: tuple[type[Scenario], ...] = (AmbushMidSentence, BlindAlleyLKP, SilentGrudge50Turns,
                                                MarketPanic25NPCs)


def _encoder_batch_ms(sc: Scenario, reps: int = 30) -> float:
    """Wall-clock of one batched egocentric encode of every NPC in the final frame."""
    h = sc.harness
    obs = [h._s1_observation(h.agents[aid], h.world.tick - 1) for aid in sorted(h.agents)]
    enc = EgocentricObsEncoder()
    enc.encode_batch(obs)
    t0 = time.perf_counter()
    for _ in range(reps):
        enc.encode_batch(obs)
    return (time.perf_counter() - t0) * 1000.0 / reps


def run_stress(lags_ms: Sequence[int], seed_offset: int = 0) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for cls in STRESS_SCENARIOS:
        for pname, factory in POLICIES.items():
            for lag in lags_ms:
                ticks = int(round(lag / MS_PER_TICK))
                sc = cls(seed=cls.default_seed + seed_offset, s1_factory=factory, s2_latency_ticks=ticks)
                res = sc.run()
                h = sc.harness
                m = motion_realism(h)
                row: dict[str, Any] = {
                    "scenario": cls.name, "number": cls.number, "policy": pname, "lag_ms": lag, "lag_ticks": ticks,
                    "gates_passed": sum(g.passed for g in res.gates), "gates_total": len(res.gates),
                    "failed_gates": [g.name for g in res.gates if not g.passed], **m,
                    "s1_ms_per_frame": h.s1.mean_batch_ms(), "n_npcs": len(h.agents),
                }
                if cls is MarketPanic25NPCs and "shout_tick" in res.metrics:
                    t0 = int(res.metrics["shout_tick"])
                    t1 = min(len(h.frames) - 1, t0 + sc.ctx.get("window", 180))
                    row.update({f"crowd_{k}": v for k, v in crowd_dispersion(
                        h, sc.ctx["civilians"], t0, t1, tuple(sc.ctx["theft_pos"])).items()})
                    row["encoder_batch_ms"] = _encoder_batch_ms(sc)
                rows.append(row)
    return rows


def _num(v: Any, nd: int = 1) -> str:
    if v is None:
        return "n/a"
    return f"{v:.{nd}f}"


def format_stress(rows: Sequence[dict[str, Any]]) -> str:
    header = ("Scenario", "S1 policy", "S2 lag", "Gates", "Jerk mean*", "Jerk p95*", "Overshoot", "Oscill.",
              "Gaze lead", "Crowd disp/H", "S1 ms/frame")
    body: list[tuple[str, ...]] = []
    prev = None
    for r in rows:
        crowd = "-"
        if "crowd_dispersion_m" in r:
            crowd = f"{r['crowd_dispersion_m']:.2f}m/{r['crowd_heading_entropy_bits']:.2f}b"
        scen = f"{r['number']}. {r['scenario']}" if r["scenario"] != prev else ""
        prev = r["scenario"]
        body.append((scen, r["policy"], f"{r['lag_ms']} ms", f"{r['gates_passed']}/{r['gates_total']}",
                     _num(r["jerk_moving_mean"]), _num(r["jerk_moving_p95"]), f"{r['overshoot_mean_m']:.2f} m",
                     str(r["oscillations"]), f"{_num(r['gaze_lead_mean_ms'], 0)} ms", crowd,
                     f"{r['s1_ms_per_frame']:.3f}"))
    widths = [max(len(header[c]), *(len(b[c]) for b in body)) for c in range(len(header))]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    lines = [sep, "| " + " | ".join(h.ljust(w) for h, w in zip(header, widths)) + " |", sep.replace("-", "=")]
    for i, b in enumerate(body):
        if i and b[0]:
            lines.append(sep)
        lines.append("| " + " | ".join(c.ljust(w) for c, w in zip(b, widths)) + " |")
    lines.append(sep)
    return "\n".join(lines)


def format_stress_notes(rows: Sequence[dict[str, Any]]) -> str:
    out = []
    for r in rows:
        if r["failed_gates"]:
            out.append(f"  - {r['scenario']} / {r['policy']} @ {r['lag_ms']} ms: failed {', '.join(r['failed_gates'])}")
    enc = [r for r in rows if "encoder_batch_ms" in r]
    if enc:
        out.append(f"  - batched 25-NPC frame: S1 {enc[0]['s1_ms_per_frame']:.3f} ms (Reference) / "
                   + " / ".join(f"{r['s1_ms_per_frame']:.3f} ms ({r['policy']} @ {r['lag_ms']} ms)"
                                for r in enc if r["policy"] == "HumanPriorSystem1")
                   + f"; EgocentricObsEncoder.encode_batch {enc[0]['encoder_batch_ms']:.3f} ms")
    return "\n".join(out)


def format_comparison(ref: Sequence[ScenarioResult], hp: Sequence[ScenarioResult]) -> str:
    lines = [f"  {'#':<2} {'Scenario':<26} {'ReferenceSystem1':<18} {'HumanPriorSystem1':<18}"]
    for a, b in zip(ref, hp):
        fa = f"{sum(g.passed for g in a.gates)}/{len(a.gates)} {'PASS' if a.passed else 'FAIL'}"
        fb = f"{sum(g.passed for g in b.gates)}/{len(b.gates)} {'PASS' if b.passed else 'FAIL'}"
        lines.append(f"  {a.number:<2} {a.scenario:<26} {fa:<18} {fb:<18}")
    lines.append(f"  {'':<2} {'deficits passed':<26} {sum(r.passed for r in ref)}/{len(ref):<16} "
                 f"{sum(r.passed for r in hp)}/{len(hp)}")
    return "\n".join(lines)


def export_replays(out_dir: Path, seed_offset: int = 0, world_id: Optional[str] = None) -> list[Path]:
    paths = []
    suffix = f"__{world_id}" if world_id else ""
    for cls in REPLAY_SCENARIOS:
        for pname, factory in POLICIES.items():
            sc = cls(seed=cls.default_seed + seed_offset, s1_factory=factory, world_id=world_id)
            title = f"Scenario {cls.number}: {cls.name} ({pname})"
            rec = ReplayRecorder(title=title)
            sc.run(attach=rec.attach)
            paths.append(export_replay_html(rec.to_trace(sc.harness),
                                            out_dir / f"s{cls.number}_{cls.name}__{pname}{suffix}.html"))
    living_world = world_id or LIVING_DEFAULT_WORLD
    cls = LivingNeighborhoodRoutine
    rec = ReplayRecorder(title=f"Scenario {cls.number}: {cls.name} (HumanPriorSystem1, {living_world})")
    _res, sc = run_living(living_world, seed_offset, attach=rec.attach)
    paths.append(export_replay_html(rec.to_trace(sc.harness),
                                    out_dir / f"s{cls.number}_{cls.name}__HumanPriorSystem1__{living_world}.html"))
    return paths


LIVING_DEFAULT_WORLD = "bayview_promenade"


def run_living(world_id: Optional[str], seed_offset: int = 0, attach: Optional[Callable[[Any], None]] = None
               ) -> tuple[ScenarioResult, LivingNeighborhoodRoutine]:
    sc = LivingNeighborhoodRoutine(seed=LivingNeighborhoodRoutine.default_seed + seed_offset,
                                   s1_factory=POLICIES["HumanPriorSystem1"], world_id=world_id)
    return sc.run(attach=attach), sc


def format_living(res: ScenarioResult) -> str:
    m = res.metrics
    lines = [format_scorecard([res]), "",
             f"  world: {m.get('world')} | cruising speed low-pace {m['slow_cruise_mps']:.2f} m/s "
             f"{sorted(m['slow_cohort'].values())} vs high-pace {m['fast_cruise_mps']:.2f} m/s "
             f"{sorted(m['fast_cohort'].values())}",
             f"  dwell high-linger {m['linger_dwell_s']:.1f} s vs low-linger {m['hurry_dwell_s']:.1f} s | "
             f"stop-and-look pauses {m['linger_pauses']}",
             f"  world beat '{m['beat']}' @ t={m['beat_tick']}: exposed {len(m['exposed_at_beat'])} -> pivoted "
             f"{len(m['pivoted'])} (closing on shelter {m['pivoters_closing']}); Tier-2 pivoters "
             f"{len(m['tier2_pivoters'])} with {m['tier2_s2_calls']} System-2 calls"]
    for a in m["agenda_mutations"]:
        lines.append(f"  agenda mutation t={a['tick']}: {a['npc']} {a['intent']} {a['before']} -> {a['after']} "
                     f"(applied={a['applied']})")
    for k, v in sorted(m.get("walk_ups", {}).items()):
        lines.append(f"  walk-up [{k}] t={v['tick']} -> {v['npc']}: \"{v['text']}\"")
    lines.append(f"  [{'PASS' if res.passed else 'FAIL'}] 8. living_neighborhood_routine (informational)")
    return "\n".join(lines)


def format_canon_scorecard(results: Sequence[ScenarioResult], world_id: str) -> str:
    lines = [f"{'Scenario':<28} {'Gates':>7}  {'Cast (world)':<26} ties ally/rival  failing gates"]
    for r in results:
        c = r.metrics.get("canon", {})
        fails = "; ".join(f"{g.name}={_fmt(g.measured)}" for g in r.gates if not g.passed) or "-"
        lines.append(f"{r.scenario:<28} {sum(g.passed for g in r.gates):>3}/{len(r.gates):<3}  "
                     f"{c.get('world_id', world_id):<26} {c.get('ally_ties', 0):>4}/{c.get('rival_ties', 0):<6}    {fails}")
    return "\n".join(lines)


def build_report(results: Sequence[ScenarioResult], seed_offset: int, elapsed_s: float,
                 determinism: Optional[dict[str, Any]]) -> dict[str, Any]:
    return {
        "benchmark": "npc-bench",
        "work_package": 2.6,
        "version": __version__,
        "tick_hz": TICK_HZ,
        "seed_offset": seed_offset,
        "python": platform.python_version(),
        "elapsed_s": round(elapsed_s, 3),
        "all_passed": all(r.passed for r in results),
        "passed": sum(r.passed for r in results),
        "total": len(results),
        "determinism": determinism,
        "scenarios": [dict(r.to_dict(), digest=r.deterministic_digest()) for r in results],
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed-offset", type=int, default=0, help="offset added to every scenario's fixed seed")
    parser.add_argument("--output", type=Path, default=ROOT / "results" / "baseline_scorecard.json")
    parser.add_argument("--verify-determinism", action="store_true",
                        help="run everything twice and assert identical deterministic digests")
    parser.add_argument("--replay", action="store_true",
                        help="export HTML5 replays of Scenarios 1, 3, 5 and 6 (both System-1 policies)")
    parser.add_argument("--replay-dir", type=Path, default=ROOT / "results" / "replays")
    parser.add_argument("--no-stress", action="store_true", help="skip the WP2 stale-intent stress scorecard")
    parser.add_argument("--stress-lags", type=str, default="0,500,1000", help="comma-separated S2 lags in ms")
    parser.add_argument("--world", type=str, default=None,
                        help="WP2.5: bind replays (and an extra canon scorecard) to a world canon id or 'random'")
    args = parser.parse_args(argv)
    if args.world is not None and args.world != "random":
        from npc_bench.canon_pack import WORLDS
        if args.world not in WORLDS:
            parser.error(f"unknown --world {args.world!r}; choose from {', '.join(WORLDS)} or 'random'")

    t0 = time.perf_counter()
    results = run_all(seed_offset=args.seed_offset)
    elapsed = time.perf_counter() - t0
    determinism: Optional[dict[str, Any]] = None
    if args.verify_determinism:
        again = run_all(seed_offset=args.seed_offset)
        same = [a.deterministic_digest() == b.deterministic_digest() for a, b in zip(results, again)]
        determinism = {"verified": all(same), "per_scenario": {r.scenario: s for r, s in zip(results, same)}}

    print(f"\nnpc-bench v{__version__} - WP1 7-Deficit Baseline Scorecard (ReferenceSystem1) "
          f"({TICK_HZ} Hz, seed offset {args.seed_offset}, {elapsed:.1f} s)\n")
    print(format_scorecard(results))
    print(format_summary(results))
    edge = [(r.scenario, e) for r in results for e in r.edge_cases]
    if edge:
        print("\nEdge cases flagged during the run:")
        for scenario, note in edge:
            print(f"  - {scenario}: {note}")
    if determinism is not None:
        print(f"\nDeterminism (two identical-seed runs): {'IDENTICAL' if determinism['verified'] else 'MISMATCH'}")

    report_extra: dict[str, Any] = {}
    if not args.no_stress:
        t1 = time.perf_counter()
        hp_results = run_all(seed_offset=args.seed_offset, s1_factory=POLICIES["HumanPriorSystem1"])
        print("\nWP1 7-deficit gates by System-1 policy (default 200 ms System-2 lag)\n")
        print(format_comparison(results, hp_results))
        lags = [int(x) for x in args.stress_lags.split(",") if x.strip()]
        stress = run_stress(lags, args.seed_offset)
        print(f"\nWP2 Stale-Intent Stress Scorecard: ReferenceSystem1 vs HumanPriorSystem1 "
              f"(S2 lag {', '.join(f'{x} ms' for x in lags)}; {time.perf_counter() - t1:.1f} s)\n")
        print(format_stress(stress))
        notes = format_stress_notes(stress)
        if notes:
            print("Notes:")
            print(notes)
        print("  *Jerk in m/s^3 over moving NPC frames (speed >= 0.3 m/s; all-frame values in the JSON); overshoot = travel past static locomotion targets; "
              "oscillations = heading reversals + arrival re-entries;\n  gaze lead = head-before-velocity "
              "alignment (ms, higher = more human); crowd = civilian dispersion (m) / flee-heading entropy (bits, max 3).")
        report_extra["wp1_human_prior"] = [dict(r.to_dict(), digest=r.deterministic_digest()) for r in hp_results]
        report_extra["stress"] = stress
    if args.world is not None:
        canon_hp = run_all(seed_offset=args.seed_offset, s1_factory=POLICIES["HumanPriorSystem1"], world_id=args.world)
        print(f"\nWP2.5 canon-bound 7-deficit gates (world {args.world}, HumanPriorSystem1; informational - "
              f"card personas replace the hand-tuned ones)\n")
        print(format_canon_scorecard(canon_hp, args.world))
        report_extra["canon"] = {"world": args.world,
                                 "scenarios": [dict(r.to_dict(), digest=r.deterministic_digest()) for r in canon_hp]}
    living_world = args.world or LIVING_DEFAULT_WORLD
    t2 = time.perf_counter()
    living, _sc = run_living(living_world, args.seed_offset)
    print(f"\nWP2.6 Scenario 8 living_neighborhood_routine (HumanPriorSystem1, world {living_world}; informational "
          f"living-world gate; {time.perf_counter() - t2:.1f} s)\n")
    print(format_living(living))
    report_extra["living_world"] = dict(living.to_dict(), digest=living.deterministic_digest())
    if args.replay:
        paths = export_replays(args.replay_dir, args.seed_offset, args.world)
        print(f"\nHTML5 replays written to {args.replay_dir}:")
        for pth in paths:
            print(f"  {pth.name}  ({pth.stat().st_size / 1024:.0f} KB)")
        report_extra["replays"] = [str(pth) for pth in paths]

    args.output.parent.mkdir(parents=True, exist_ok=True)
    report = build_report(results, args.seed_offset, elapsed, determinism)
    report.update(report_extra)
    args.output.write_text(json.dumps(report, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    print(f"\nJSON report written to {args.output}")
    ok = report["all_passed"] and (determinism is None or determinism["verified"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())

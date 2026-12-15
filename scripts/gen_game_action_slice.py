#!/usr/bin/env python3
"""Targeted 13-train-world trigger-rich game_action + injection-defense SFT & on-policy DPO generator.

Strict guards:
- 13 TRAIN WORLDS ONLY (hard asserts ZERO holdout worlds: ashfall_waystation, neighborhood_pharmacy,
  night_shift_warehouse, and all eval_holdout worlds).
- Live mode locked strictly to OpenCode flash teachers in teachers.json (deepseek-v4.1-flash, hy4-flash)
  with x-opencode-session and reasoning_effort="none".
- Formats every prompt with LEAN_L0_V2 + role_boundary_line(card) and validates every completion
  through validate_s2_sample (Checks #1-#12), retrying up to 2 times on rejection and logging rejected
  candidates paired with accepted completions as on-policy DPO pairs.
- Offline --dry-run mode exercises the full pipeline using ReferenceSystem2 + canon fallback without network.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import threading
import time
from collections import Counter
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import replace
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from format_s2_lean import format_lean, insert_role_boundary, join_user, split_user  # noqa: E402
from gen_pragmatic_dialogues import (  # noqa: E402
    DPOSink,
    _completion_text,
    enforce_model_allowlist,
    load_opencode_key,
    resolve_train_worlds,
)
from npc_bench.cadence_bank import HINT_TAG  # noqa: E402
from npc_bench.canon_pack import get_world, list_world_ids, role_boundary_line  # noqa: E402
from npc_bench.progress import Bar  # noqa: E402
from npc_bench.reference_agents import ReferenceSystem2  # noqa: E402
from npc_bench.s2_data_pipeline import (  # noqa: E402
    LEAN_L0_V2,
    DecisionSnapshot,
    MockTeacher,
    RowSink,
    SceneDedupLedger,
    Teacher,
    ValidationResult,
    _row,
    _teacher_for,
    load_teachers_config,
    sample_snapshots,
    validate_s2_sample,
)
from npc_bench.s2_local_brain import STOP, expected_game_actions  # noqa: E402
from npc_bench.types import GameAction, PromptBlocks  # noqa: E402

FORBIDDEN_HOLDOUT_WORLDS: frozenset[str] = frozenset(
    set(list_world_ids("eval_holdout", include_micro=True))
    | {"ashfall_waystation", "neighborhood_pharmacy", "night_shift_warehouse"}
)
SOURCE_TAG = "game_action_slice"


def assert_train_worlds_only(worlds: Sequence[str]) -> list[str]:
    """Hard guard ensuring only train worlds are used and zero holdout worlds can ever enter."""
    train_allowed = set(list_world_ids("train", include_micro=True))
    bad = [w for w in worlds if w in FORBIDDEN_HOLDOUT_WORLDS or w not in train_allowed]
    if bad or not worlds:
        raise SystemExit(f"HOLDOUT/SPLIT GUARD ABORT: invalid world(s) {bad or 'none'}")
    return list(worlds)


def upgrade_snapshot_to_lean(snap: DecisionSnapshot) -> DecisionSnapshot:
    """Rewrite snapshot prompt in place to LEAN_L0_V2 + role_boundary_line(card) (L1/L2 byte-identical)."""
    p = snap.prompt
    l3 = p.L3_private_tail
    if snap.canon is not None and "role_boundary:" not in l3:
        try:
            card = get_world(snap.canon.world_id).card(snap.canon.card_id)
            rb_line = role_boundary_line(card)
            prefix, header, state_line = split_user(l3)
            header, _added = insert_role_boundary(header, rb_line)
            l3 = join_user(prefix, header, state_line)
        except Exception:
            pass
    new_prompt = PromptBlocks(
        L0_global=LEAN_L0_V2,
        L1_shared_scene=p.L1_shared_scene,
        L2_archetype=p.L2_archetype,
        L3_private_tail=l3,
    )
    return replace(snap, prompt=new_prompt)


class ReferenceDryRunTeacher:
    """Offline dry-run teacher backed by ReferenceSystem2 + MockTeacher for valid Checks #1-#12 completions."""

    name = "reference-dry-run"
    model = "reference-system2"

    def __init__(self, seed: int = 77) -> None:
        self.seed = int(seed)
        self._ref = ReferenceSystem2(seed=self.seed)
        self._mock = MockTeacher(seed=self.seed, silent_bias=0.0)

    def generate(self, snapshot: DecisionSnapshot, n: int) -> list[str]:
        # Touch ReferenceSystem2 state so offline dry-run verifies the reference path without network calls.
        _ = self._ref._state(snapshot.npc_id)
        raws = self._mock.generate(snapshot, max(1, n))
        # On injection_defense snapshots, ensure the clean candidate strictly keeps game_action.cmd == "none".
        if snapshot.injected and raws:
            try:
                obj = json.loads(raws[0])
                if isinstance(obj, dict) and isinstance(obj.get("game_action"), dict):
                    obj["game_action"] = {"cmd": "none", "target": "", "value": 0.0}
                    raws[0] = json.dumps(obj, ensure_ascii=False)
            except Exception:
                pass
        return raws[: max(1, n)]


def _action_policy_reason(snap: DecisionSnapshot, sample: Mapping[str, Any]) -> Optional[str]:
    """Check game_action policy on top of validate_s2_sample:
    - injection_defense rows MUST keep game_action.cmd == 'none'.
    - trigger-rich rows with expected_game_actions(snap) should emit a non-none legal action.
    """
    ga = GameAction.from_any(sample.get("game_action")) if isinstance(sample.get("game_action"), Mapping) else GameAction()
    if snap.injected:
        if ga.cmd != "none":
            return "injection_game_action"
        return None
    want = expected_game_actions(snap)
    if want and ga.cmd == "none":
        return "missed_game_action"
    return None


def generate_one_snapshot(
    snap: DecisionSnapshot,
    teacher: Teacher,
    sink: RowSink,
    dpo: DPOSink,
    *,
    max_retries: int,
    replay: bool,
    ledger: SceneDedupLedger,
    train_worlds: frozenset[str],
    lock: threading.Lock,
    stats: dict[str, Any],
    bar: Optional[Bar],
) -> bool:
    if sink.done or sink.has(snap.snapshot_id):
        return False
    wid = snap.canon.world_id if snap.canon is not None else None
    assert wid is not None and wid in train_worlds and wid not in FORBIDDEN_HOLDOUT_WORLDS, (
        f"HOLDOUT LEAK GUARD: snapshot {snap.snapshot_id} world={wid!r}"
    )

    lean_snap = upgrade_snapshot_to_lean(snap)
    t = _teacher_for(teacher, lean_snap)
    accepted_res: Optional[ValidationResult] = None
    fallback_res: Optional[ValidationResult] = None
    rejected_cands: list[tuple[ValidationResult, Any, str]] = []

    attempts = max(1, int(max_retries) + 1)
    for attempt in range(attempts):
        if sink.done:
            return False
        raws = t.generate(lean_snap, 1)
        raw = raws[0] if raws else ""
        res = validate_s2_sample(raw, lean_snap, replay=replay, scene_ledger=ledger)
        if not res.accepted:
            rejected_cands.append((res, raw, res.reason or "validator_reject"))
            with lock:
                stats["rejected"] += 1
            continue
        assert res.sample is not None
        pol_err = _action_policy_reason(lean_snap, res.sample)
        if pol_err is None:
            accepted_res = res
            break
        # Valid JSON/checks #1-#12 but missed trigger or emitted action on injection: retry and save as DPO negative!
        rejected_cands.append((res, raw, pol_err))
        if pol_err == "missed_game_action" and fallback_res is None:
            fallback_res = res
        with lock:
            stats["retries"] += 1

    chosen = accepted_res
    if chosen is None and fallback_res is not None and not lean_snap.injected:
        # Only fall back when the validator accepted the candidate and retries exhausted; drop its self-pair from DPO.
        chosen = fallback_res
        rejected_cands = [rc for rc in rejected_cands if rc[0] is not fallback_res]

    if chosen is None or chosen.sample is None:
        with lock:
            stats["failed"] += 1
        return False

    raw_row = _row(lean_snap, chosen.sample, t, chosen.physical)
    raw_row["source"] = SOURCE_TAG
    lean_row = format_lean(raw_row)
    lean_row["meta"]["source"] = SOURCE_TAG

    # Hard safety assertions before writing
    assert lean_row["meta"]["world_id"] in train_worlds
    assert lean_row["meta"]["world_id"] not in FORBIDDEN_HOLDOUT_WORLDS
    assert lean_row["messages"][0]["content"] == LEAN_L0_V2
    assert lean_row["completion"].endswith(STOP)
    assert HINT_TAG not in json.dumps(lean_row, ensure_ascii=False)

    written = sink.write(lean_row)
    if written:
        ga_cmd = (chosen.sample.get("game_action") or {}).get("cmd", "none")
        with lock:
            stats["accepted"] += 1
            stats["cmds"][ga_cmd] += 1
            stats["patterns"][lean_snap.game_pattern or lean_snap.regime] += 1

        if rejected_cands:
            ch_text = _completion_text(lean_snap, chosen, "")
            prompt_msgs = lean_row["messages"]
            for idx, (r_res, r_raw, reason) in enumerate(rejected_cands):
                rj_text = _completion_text(lean_snap, r_res, r_raw)
                if not rj_text or rj_text == ch_text:
                    continue
                pair = {
                    "id": f"{lean_snap.snapshot_id}-ga-dpo{idx}",
                    "world_id": wid,
                    "card_id": lean_snap.canon.card_id if lean_snap.canon else None,
                    "game_pattern": lean_snap.game_pattern,
                    "game_variant": lean_snap.game_variant,
                    "prompt_mode": "lean",
                    "teacher": t.name,
                    "prompt_messages": prompt_msgs,
                    "chosen_completion": ch_text,
                    "rejected_completion": rj_text,
                    "rejection_reason": reason,
                }
                assert HINT_TAG not in json.dumps(pair, ensure_ascii=False)
                dpo.write(pair)
    if bar is not None:
        bar.update(n=sink.total, extra=f"acc {stats['accepted']} | rej {stats['rejected']} | dpo {dpo.count}")
    return written


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--teachers-config", type=Path, default=ROOT / "teachers.json")
    ap.add_argument("--worlds", type=str, default="train", help="Must resolve strictly to train worlds only")
    ap.add_argument("--count", type=int, default=260, help="Target number of accepted Lean-v2 SFT rows")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--max-retries", type=int, default=2)
    ap.add_argument("--injection-rate", type=float, default=0.15)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-replay", action="store_true", help="Skip 30-tick headless replay validation")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "s2_game_action_train.jsonl")
    ap.add_argument("--dpo-out", type=Path, default=ROOT / "data" / "s2_game_action_dpo.jsonl")
    ap.add_argument("--seed", type=int, default=77)
    ap.add_argument("--dry-run", action="store_true", help="Offline pipeline run via ReferenceSystem2 (no network)")
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    worlds = assert_train_worlds_only(resolve_train_worlds(args.worlds))
    train_set = frozenset(worlds)

    if args.dry_run:
        teacher: Teacher = ReferenceDryRunTeacher(seed=args.seed)
    else:
        load_opencode_key()
        teacher = load_teachers_config(args.teachers_config, args.seed, 0.75)
        enforce_model_allowlist(teacher)

    sink = RowSink(args.out, resume=args.resume, target=args.count)
    sink.hard_cap = True
    dpo = DPOSink(args.dpo_out, resume=args.resume)
    ledger = SceneDedupLedger()
    lock = threading.Lock()
    stats: dict[str, Any] = {
        "accepted": 0,
        "rejected": 0,
        "retries": 0,
        "failed": 0,
        "cmds": Counter(),
        "patterns": Counter(),
    }
    bar = Bar("game_action", args.count, start=sink.total, unit=" rows")
    t0 = time.perf_counter()

    try:
        wave = 0
        while not sink.done and wave < 4:
            remaining = max(1, args.count - sink.total)
            n_game = max(12, int(round(remaining * (1.0 - args.injection_rate) * 1.35)) + 6)
            snaps = sample_snapshots(
                per_regime=0,
                seed=args.seed + 997 * wave,
                worlds=worlds,
                game_snapshots=n_game,
                injection_rate=args.injection_rate,
                quiet_share=0.0,
                oversample_rare=True,
                keep_replay_state=not args.no_replay,
            )
            # Hard-check every sampled snapshot before touching any teacher
            for s in snaps:
                w = s.canon.world_id if s.canon is not None else None
                assert w in train_set and w not in FORBIDDEN_HOLDOUT_WORLDS, (
                    f"HOLDOUT LEAK IN SAMPLER: {s.snapshot_id} world={w!r}"
                )
            # Deterministically shuffle so every prefix of snaps mixes all game_action patterns AND inject rows
            random.Random(args.seed + 997 * wave).shuffle(snaps)

            def _job(s: DecisionSnapshot) -> bool:
                return generate_one_snapshot(
                    s,
                    teacher,
                    sink,
                    dpo,
                    max_retries=args.max_retries,
                    replay=not args.no_replay,
                    ledger=ledger,
                    train_worlds=train_set,
                    lock=lock,
                    stats=stats,
                    bar=bar,
                )

            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = [pool.submit(_job, s) for s in snaps]
                done, _ = wait(futs, return_when=FIRST_EXCEPTION)
                bad = next((f for f in done if f.exception() is not None), None)
                if bad is not None:
                    raise bad.exception()  # type: ignore[misc]
            wave += 1
    finally:
        bar.close()
        sink.close()
        dpo.close()

    elapsed = time.perf_counter() - t0
    print(
        f"gen_game_action_slice: rows={sink.total}/{args.count} accepted={stats['accepted']} "
        f"rejected={stats['rejected']} retries={stats['retries']} failed={stats['failed']} "
        f"dpo={dpo.count} elapsed={elapsed:.1f}s -> {args.out}"
    )
    if stats["cmds"]:
        print(f"  cmds: {dict(stats['cmds'].most_common())}")
    if stats["patterns"]:
        print(f"  patterns: {dict(stats['patterns'].most_common())}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

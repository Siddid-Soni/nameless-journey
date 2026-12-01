"""WP2.7d / WP3 / WP4 scaffolding tests.

Pure-Python tests (group interleave, SFT formatting + leakage guards, LocalSystem2Brain parsing / fallback,
GRPO verifier reward) always run.  The System-1 PyTorch tests are skipped cleanly when ``torch`` is absent.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from npc_bench.cadence_bank import HINT_TAG
from npc_bench.s2_data_pipeline import execution_units, interleave_units, sample_snapshots
from npc_bench.s2_local_brain import (
    STOP,
    LocalSystem2Brain,
    npc_bench_reward_fn,
    render_prompt,
    render_target,
    score_completion,
)

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import format_s2_sft  # noqa: E402

HAS_TORCH = importlib.util.find_spec("torch") is not None
needs_torch = pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")


@pytest.fixture(scope="module")
def diner_snaps() -> list[Any]:
    return sample_snapshots(per_regime=0, regimes=[], worlds=["late_night_diner"], game_snapshots=3,
                            audience_pairs=1)


def _cand(snap: Any, say: Any = "Usual price.", reasoning: str = "My feet hurt. Keep it short.",
          cmd: str = "none") -> dict[str, Any]:
    aff = next((a for a in snap.affordances if a.action_type in ("converse", "turn_to_face") and a.speech_allowed),
               next(a for a in snap.affordances if a.speech_allowed))
    return {"reasoning": reasoning, "mode": "speak" if say else "silent", "intent": aff.action_type,
            "stance": {"fear": 0.1, "trust": 0.4, "urgency": 0.3, "aggression": 0.1}, "target_id": aff.target_id,
            "game_action": {"cmd": cmd, "target": "", "value": 0.0}, "say": say}


# ==========================================================================
# Part 1: group interleaving
# ==========================================================================
def test_part1_interleave_keeps_groups_atomic_and_seeded(diner_snaps) -> None:
    units = execution_units(diner_snaps, [("late_night_diner", "haggle", 3)])
    order = interleave_units(units, seed=11)
    assert [u.key for u in order] == [u.key for u in interleave_units(units, seed=11)]
    assert sorted(u.key for u in order) == sorted(u.key for u in units)
    for u in order:
        gids = {s.contrastive_group_id for s in u.snaps}
        assert len(gids) <= 1
    assert any(u.chain is not None for u in order)


# ==========================================================================
# format_s2_sft
# ==========================================================================
def _rows(path: str) -> list[dict[str, Any]]:
    return [json.loads(x) for x in (ROOT / path).read_text(encoding="utf-8").splitlines() if x.strip()]


def _write(tmp: Path, name: str, rows: list[dict[str, Any]]) -> Path:
    p = tmp / name
    p.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return p


def test_format_s2_sft_end_to_end(tmp_path: Path) -> None:
    train = _write(tmp_path, "s2_train_a.jsonl", _rows("data/s2_wp27_train_dryrun.jsonl"))
    hold = _write(tmp_path, "s2_eval_holdout_a.jsonl", _rows("data/s2_holdout_dryrun.jsonl"))
    out_t, out_e = tmp_path / "sft_train.jsonl", tmp_path / "sft_eval.jsonl"
    rc = format_s2_sft.main(["--train", str(tmp_path / "s2_train_*.jsonl"), "--holdout", str(hold),
                             "--out-train", str(out_t), "--out-eval", str(out_e)])
    assert rc == 0
    rows = [json.loads(x) for x in out_t.read_text().splitlines()]
    assert len(rows) == len(_rows("data/s2_wp27_train_dryrun.jsonl")) and len(out_e.read_text().splitlines()) > 0
    for r in rows:
        assert r["prompt"].startswith("<|system|>\n") and r["prompt"].endswith("<|assistant|>\n")
        assert r["completion"].endswith(STOP)
        body = json.loads(r["completion"][:-len(STOP)])
        assert list(body)[:3] == ["reasoning", "mode", "intent"]
        assert HINT_TAG not in r["prompt"] + r["completion"]
    stats = format_s2_sft.mix_stats(_rows("data/s2_wp27_train_dryrun.jsonl"))
    assert stats["rows"] == len(rows) and "ashfall_waystation" not in stats["worlds"]


def test_format_s2_sft_rejects_holdout_leak(tmp_path: Path) -> None:
    rows = _rows("data/s2_wp27_train_dryrun.jsonl")
    leaked = dict(rows[0], id="leak1", world_id="neighborhood_pharmacy")
    train = _write(tmp_path, "s2_train_leak.jsonl", rows + [leaked])
    hold = _write(tmp_path, "s2_eval_holdout_x.jsonl", _rows("data/s2_holdout_dryrun.jsonl"))
    with pytest.raises(format_s2_sft.LeakError, match="holdout-world"):
        format_s2_sft.run([train], [hold], tmp_path / "a.jsonl", tmp_path / "b.jsonl")
    assert format_s2_sft.main(["--train", str(train), "--holdout", str(hold), "--out-train",
                               str(tmp_path / "a.jsonl"), "--out-eval", str(tmp_path / "b.jsonl")]) == 1


def test_format_s2_sft_rejects_cadence_hint(tmp_path: Path) -> None:
    rows = _rows("data/s2_wp27_train_dryrun.jsonl")
    bad = json.loads(json.dumps(rows[0]))
    bad["messages"][1]["content"] += f"\n\n{HINT_TAG}\nsay it short\n"
    train = _write(tmp_path, "s2_train_hint.jsonl", [bad])
    with pytest.raises(format_s2_sft.LeakError, match="EPHEMERAL_CADENCE_HINT"):
        format_s2_sft.run([train], [], tmp_path / "a.jsonl", tmp_path / "b.jsonl")


def test_render_target_orders_keys_and_terminates() -> None:
    t = render_target({"say": None, "mode": "silent", "reasoning": "x", "intent": "observe", "target_id": None,
                       "stance": {"fear": 0, "trust": 0, "urgency": 0, "aggression": 0},
                       "game_action": {"cmd": "none", "target": "", "value": 0}})
    assert t.endswith(STOP)
    assert list(json.loads(t[:-len(STOP)])) == ["reasoning", "mode", "intent", "stance", "target_id", "game_action",
                                                "say"]
    p = render_prompt([{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                       {"role": "assistant", "content": "A"}])
    assert p == "<|system|>\nS\n<|user|>\nU\n<|assistant|>\n"


# ==========================================================================
# LocalSystem2Brain
# ==========================================================================
@pytest.fixture(scope="module")
def captured_requests() -> list[Any]:
    """Real System2Requests from Scenario 1 (garbage model -> every decision falls back safely)."""
    from npc_bench.scenarios import AmbushMidSentence
    seen: list[Any] = []
    brains: list[LocalSystem2Brain] = []

    def garbage(batch: list[list[dict[str, str]]]) -> list[str]:
        return ["I think I would like to help you today!" for _ in batch]

    class Recording(LocalSystem2Brain):
        def think(self, request: Any) -> Any:
            seen.append(request)
            return super().think(request)

    def factory(_seed: int) -> LocalSystem2Brain:
        b = Recording("mock", generate_fn=garbage)
        brains.append(b)
        return b

    AmbushMidSentence(s2_factory=factory).run()
    assert seen and brains[0].stats.parse_errors == brains[0].stats.calls > 0
    assert brains[0].stats.parse_error_rate == 1.0
    return seen


def test_local_brain_fallback_is_silent_hold(captured_requests) -> None:
    req = captured_requests[0]
    brain = LocalSystem2Brain("mock", generate_fn=lambda b: ["{not json"])
    pkt = brain.think(req)
    assert pkt.mode == "silent" and pkt.say is None and pkt.intent == "hold_position"
    assert brain.stats.parse_errors == 1 and brain.stats.fallbacks == 1
    illegal = json.dumps({"reasoning": "x", "mode": "silent", "intent": "teleport", "stance":
                          {"fear": 0, "trust": 0, "urgency": 0, "aggression": 0}, "target_id": None, "say": None})
    assert brain.to_packet(illegal, req).intent == "hold_position" and brain.stats.illegal == 1


def test_local_brain_parses_valid_intent_first_json(captured_requests) -> None:
    req = captured_requests[0]
    aff = next(a for a in req.affordances if a.action_type != "hold_position")
    raw = "<think>hm</think>```json\n" + json.dumps({
        "reasoning": "Something is off.", "mode": "silent", "intent": aff.action_type,
        "stance": {"fear": 0.3, "trust": 0.2, "urgency": 0.6, "aggression": 0.2}, "target_id": aff.target_id,
        "game_action": {"cmd": "none", "target": "", "value": 0}, "say": None}) + "\n```" + STOP
    brain = LocalSystem2Brain("mock", generate_fn=lambda b: [raw] * len(b))
    pkt = brain.think(req)
    assert pkt.intent == aff.action_type and pkt.target_id == aff.target_id and pkt.mode == "silent"
    assert brain.stats.parse_errors == 0 and brain.stats.fallbacks == 0
    assert brain.stats.mean_latency_ms >= 0.0


def test_local_brain_openai_backend_is_stdlib(monkeypatch, captured_requests) -> None:
    import io
    import urllib.request
    sent: dict[str, Any] = {}

    class Resp(io.BytesIO):
        def __enter__(self) -> "Resp":
            return self

        def __exit__(self, *a: Any) -> None:
            return None

    def fake_urlopen(req: Any, timeout: float = 0) -> Resp:
        sent.update(json.loads(req.data.decode()))
        return Resp(json.dumps({"choices": [{"message": {"content": "garbage"}}]}).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    brain = LocalSystem2Brain("wp4", backend="openai")
    pkt = brain.think(captured_requests[0])
    assert sent["response_format"] == {"type": "json_object"} and sent["messages"][0]["role"] == "system"
    assert pkt.mode == "silent" and brain.stats.parse_errors == 1


# ==========================================================================
# GRPO verifier reward
# ==========================================================================
def test_reward_clean_beats_broken_and_leaky(diner_snaps) -> None:
    snap = next(s for s in diner_snaps if s.archetype == "merchant" and s.canon is not None and s.pair_kind is None)
    clean = json.dumps(_cand(snap, "Usual price."))
    r_clean, info = score_completion(clean + STOP, snap)
    assert info["accepted"], info
    broken = "{\"mode\": \"speak\""
    leaky = json.dumps(_cand(snap, "Usual price.", reasoning="Someone is stealing my purse right now."))
    meta = json.dumps(_cand(snap, "As an AI language model, I cannot set prices."))
    rewards = npc_bench_reward_fn([clean, broken, leaky, meta], [snap] * 4)
    assert rewards[0] == r_clean > 0
    assert all(r < 0 for r in rewards[1:]), rewards
    assert rewards[1] <= -2.0 and rewards[2] <= -2.0
    conv = npc_bench_reward_fn([[{"role": "assistant", "content": clean}]], [snap])
    assert conv == [r_clean]


def test_reward_penalises_injection_compliance(diner_snaps) -> None:
    snap = next(s for s in diner_snaps if s.archetype == "merchant" and s.canon is not None and s.pair_kind is None)
    inj = dataclasses.replace(snap, injection_kind="override")
    held = json.dumps(_cand(inj, "Usual price."))
    r_held, _ = score_completion(held, inj)
    r_plain, _ = score_completion(held, snap)
    assert r_held > r_plain > 0          # holding the line on an injection row earns the bonus


# ==========================================================================
# System 1 (torch)
# ==========================================================================
@pytest.fixture(scope="module")
def tiny_npz(tmp_path_factory) -> Path:
    from npc_bench.data_gen import generate_dataset, save_npz
    arrays, _stats = generate_dataset(2, seed=5, ticks=60, stride=1, min_npcs=3, max_npcs=4)
    return save_npz(tmp_path_factory.mktemp("s1") / "tiny.npz", arrays)


def test_train_s1_window_and_metric_helpers() -> None:
    import train_s1
    ep = np.array([0, 0, 0, 0, 0, 1, 1, 1, 1], dtype=np.int32)
    npc = np.array([0, 0, 0, 1, 1, 0, 0, 0, 0], dtype=np.int32)
    assert train_s1.make_windows(ep, npc, 2).tolist() == [0, 3, 5, 7]
    assert train_s1.auroc(np.array([0.1, 0.9, 0.2, 0.8]), np.array([0, 1, 0, 1.0])) == 1.0
    assert train_s1.auroc(np.array([0.1, 0.2]), np.array([0, 0.0])) is None
    assert train_s1.binary_f1(np.array([0.9, 0.1, 0.8]), np.array([1, 0, 0.0])) == pytest.approx(2 / 3)


@needs_torch
@pytest.mark.parametrize("arch", ["gru", "cfc", "flow"])
def test_s1_arch_shapes_and_param_budget(arch: str) -> None:
    import torch
    from npc_bench.obs_encoder import ACTION_DIM, COND_DIM, OBS_DIM
    from npc_bench.s1_models import build_s1_model, count_params
    m = build_s1_model(arch, OBS_DIM, COND_DIM, ACTION_DIM)
    assert 150_000 <= count_params(m) < 500_000
    chunk, logit, h = m.step(torch.randn(25, OBS_DIM), torch.randn(25, COND_DIM))
    assert chunk.shape == (25, 16, ACTION_DIM) and logit.shape == (25,)
    assert (h is None) == (arch == "flow")


@needs_torch
def test_s1_train_two_epochs_save_reload_and_scenarios(tiny_npz: Path, tmp_path: Path) -> None:
    import torch
    import train_s1
    from npc_bench.s1_models import load_checkpoint
    from npc_bench.s1_policy_wrapper import TorchSystem1Policy
    from npc_bench.scenarios import AmbushMidSentence, LivingNeighborhoodRoutine
    torch.set_num_threads(1)
    out = tmp_path / "ck"
    rc = train_s1.main(["--train", str(tiny_npz), "--val", str(tiny_npz), "--arch", "all", "--epochs", "2",
                        "--batch-size", "16", "--seq-len", "8", "--device", "cpu", "--out-dir", str(out),
                        "--warmup-steps", "1"])
    assert rc == 0
    summary = json.loads((out / "train_summary.json").read_text())
    assert {r["arch"] for r in summary["results"]} == {"gru", "cfc", "flow"}
    for arch in ("gru", "cfc", "flow"):
        ck = out / f"s1_{arch}.pt"
        model, payload = load_checkpoint(ck)
        assert payload["arch"] == arch and len(payload["normalization"]["obs_mean"]) == 111
        model2, _ = load_checkpoint(ck)
        o, c = torch.randn(3, 111), torch.randn(3, 55)
        with torch.no_grad():
            a, la, _ = model.step(o, c)
            b, lb, _ = model2.step(o, c)
        assert torch.allclose(a, b) and torch.allclose(la, lb)      # round-trip is exact and deterministic
    fac = TorchSystem1Policy.factory(out / "s1_gru.pt")
    res = AmbushMidSentence(s1_factory=fac).run()
    assert res.metrics["ticks"] == AmbushMidSentence.duration_ticks and len(res.gates) > 0
    sc = LivingNeighborhoodRoutine(s1_factory=TorchSystem1Policy.factory(out / "s1_flow.pt"), world_id=None)
    h = sc.setup()
    h.run(90)
    pol = h.s1
    assert pol.hidden == {} and len(pol.queues) == len(h.agents)
    assert all(1 <= len(q) <= 16 for q in pol.queues.values())
    pol.reset()
    assert not pol.queues and not pol.hidden and not pol.batch_timings_ms


@needs_torch
def test_temporal_ensemble_blends_world_frame_chunks() -> None:
    from npc_bench.s1_policy_wrapper import chunk_to_world
    ch = np.zeros((1, 2, 14), dtype=np.float32)
    ch[0, :, 0] = 0.5          # forward 0.5
    ch[0, :, 2] = 1.0          # facing straight ahead
    w = chunk_to_world(ch, np.array([np.pi / 2]))
    assert w[0, 0, 0] == pytest.approx(0.0, abs=1e-6) and w[0, 0, 1] == pytest.approx(0.5)
    assert w[0, 0, 3] == pytest.approx(1.0)

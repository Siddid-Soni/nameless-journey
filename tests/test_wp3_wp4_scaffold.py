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


def test_reward_anti_silence_and_earned_game_action(diner_snaps) -> None:
    snap = next(s for s in diner_snaps if s.archetype == "merchant" and s.canon is not None and s.pair_kind is None)
    # 1. Direct interaction tick: speaking cleanly beats refusing with silence
    direct = dataclasses.replace(
        snap, tick_kind="negotiation", speech_available=True, force_silent=False,
        quiet_slice=False, game_pattern="trade", game_variant="warm",
        legal_game_actions=("none", "open_trade", "refuse_service"),
        player_memory="",
    )
    speak_none = _cand(direct, "Fresh coffee, two bucks.")
    silent_none = _cand(direct, None)
    r_speak, i_sp = score_completion(json.dumps(speak_none), direct)
    r_silent, i_si = score_completion(json.dumps(silent_none), direct)
    assert i_sp["accepted"] and i_si["accepted"]
    assert r_speak > r_silent + 1.0      # +0.6 speak vs -0.8 silent on direct interaction

    # 2. Earned game_action shaping: legal open_trade on warm trade beats passive none
    speak_trade = dict(speak_none, game_action={"cmd": "open_trade", "target": "player", "value": 1.0})
    r_trade, i_tr = score_completion(json.dumps(speak_trade), direct)
    assert i_tr["accepted"], i_tr
    assert r_trade > r_speak + 0.9       # +0.8 earned vs -0.3 passive none

    # 3. Quiet tick: clean silence with say=null gets the +0.6 bonus
    quiet = dataclasses.replace(
        snap, lod_tier=0, tick_kind="ambient", interrupt=False, quiet_slice=True,
        speech_available=True, force_silent=False, game_pattern=None, game_variant=None,
    )
    r_q_silent, i_qs = score_completion(json.dumps(_cand(quiet, None)), quiet)
    r_q_speak, i_qp = score_completion(json.dumps(_cand(quiet, "Slow morning.")), quiet)
    assert i_qs["accepted"] and i_qp["accepted"]
    assert r_q_silent > r_q_speak

    # 4. Explicit penalty for mode="speak" with say=null and mode="silent" with non-empty say
    bad_speak_null = dict(speak_none, mode="speak", say=None)
    bad_silent_say = dict(silent_none, mode="silent", say="Hello there.")
    r_bn, i_bn = score_completion(json.dumps(bad_speak_null), direct)
    r_bs, i_bs = score_completion(json.dumps(bad_silent_say), direct)
    assert not i_bn["accepted"] and i_bn["mode_say_mismatch"] and r_bn == pytest.approx(-1.5)
    assert not i_bs["accepted"] and i_bs["mode_say_mismatch"] and r_bs == pytest.approx(-1.5)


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


@needs_torch
def test_s1_misc_loss_ce_metadata_and_onnx_parity(tiny_npz: Path, tmp_path: Path) -> None:
    import torch
    import train_s1
    from npc_bench.s1_models import load_checkpoint
    from npc_bench.s1_policy_wrapper import OnnxSystem1Policy, TorchSystem1Policy
    from npc_bench.scenarios import AmbushMidSentence
    torch.set_num_threads(1)
    out = tmp_path / "ce_ck"
    rc = train_s1.main(["--train", str(tiny_npz), "--val", str(tiny_npz), "--arch", "gru",
                        "--misc-loss", "ce", "--epochs", "2", "--batch-size", "16", "--seq-len", "8",
                        "--device", "cpu", "--out-dir", str(out), "--out-name", "s1_gru_ce.pt",
                        "--warmup-steps", "1"])
    assert rc == 0
    ckpt = out / "s1_gru_ce.pt"
    model, payload = load_checkpoint(ckpt)
    assert payload["extra"]["misc_loss"] == "ce"
    assert "full_val_misc_macro_f1" in payload["metrics"]
    pt_pol = TorchSystem1Policy.factory(ckpt, device="cpu")(0)
    assert pt_pol.misc_loss == "ce"
    if importlib.util.find_spec("onnx") is None or importlib.util.find_spec("onnxruntime") is None:
        return
    import onnx
    import onnxruntime as ort
    onnx_path = train_s1.export_onnx(ckpt, out / "s1_gru_ce.onnx")
    onnx.checker.check_model(onnx.load(str(onnx_path)))
    # Raw batch=25 numerical parity vs PyTorch
    obs = torch.randn(25, model.obs_dim)
    cond = torch.randn(25, model.cond_dim)
    h0 = model.initial_state(25)
    with torch.inference_mode():
        pt_chunk, pt_logit, pt_h = model.step(obs, cond, h0)
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    ort_chunk, ort_logit, ort_h = sess.run(None, {"obs": obs.numpy(), "cond": cond.numpy(), "h": h0.numpy()})
    assert float(np.max(np.abs(pt_chunk.numpy() - ort_chunk))) < 1e-4
    assert float(np.max(np.abs(pt_logit.numpy() - ort_logit))) < 1e-4
    assert float(np.max(np.abs(pt_h.numpy() - ort_h))) < 1e-4
    # Closed-loop wrapper parity (PyTorch vs ONNX backend)
    ort_pol = OnnxSystem1Policy.factory(onnx_path, ckpt)(0)
    assert ort_pol.backend == "onnx" and ort_pol.misc_loss == "ce"
    sc = AmbushMidSentence(seed=AmbushMidSentence.default_seed)
    h = sc.setup()
    h.run(20)
    frame_obs = [h._s1_observation(h.agents[a], h.world.tick - 1) for a in sorted(h.agents)]
    a_pt = pt_pol.step_batch(frame_obs)
    a_ort = ort_pol.step_batch(frame_obs)
    assert len(a_pt) == len(a_ort) > 0
    for x, y in zip(a_pt, a_ort):
        assert abs(x.vx - y.vx) < 1e-4 and abs(x.vy - y.vy) < 1e-4
        assert abs(x.facing_rad - y.facing_rad) < 1e-4
        assert x.misc_action == y.misc_action
    ort_pol.reset()
    assert not ort_pol.queues and not ort_pol.hidden and not ort_pol.batch_timings_ms


# ==========================================================================
# WP5: Hybrid prefix-cache parity, LatentFiLMBridge zero-init & CPU budget
# ==========================================================================
@needs_torch
def test_wp5_prefix_cache_deep_clone_parity_and_immutability() -> None:
    """Cached vs uncached greedy generation produces 100% identical tokens across 3 distinct L3 tails,
    with zero cross-turn mutation of either full-attention KV tensors or DeltaNet/conv recurrent states."""
    import types
    import torch
    from torch import nn
    from npc_bench.s2_local_brain import LocalSystem2Brain, clone_hybrid_cache

    torch.manual_seed(7)

    class _FakeHybridLayer:
        def __init__(self, is_linear: bool) -> None:
            self.is_linear = is_linear
            if is_linear:
                self.conv_states: dict[int, torch.Tensor] = {}
                self.recurrent_states: dict[int, torch.Tensor] = {}
                self.has_previous_state: dict[int, bool] = {0: False}
            else:
                self.keys: torch.Tensor | None = None
                self.values: torch.Tensor | None = None

    class _FakeHybridCache:
        def __init__(self) -> None:
            self.layers = [_FakeHybridLayer(True), _FakeHybridLayer(False)]

    class _MiniHybridBackbone(nn.Module):
        def __init__(self, vocab: int = 128, dim: int = 32) -> None:
            super().__init__()
            self.emb = nn.Embedding(vocab, dim)
            self.w_rec = nn.Linear(dim, dim, bias=False)
            self.w_q = nn.Linear(dim, dim, bias=False)
            self.w_k = nn.Linear(dim, dim, bias=False)
            self.w_v = nn.Linear(dim, dim, bias=False)

        def forward(self, input_ids: torch.Tensor, cache: Any = None, cache_position: Any = None,
                    use_cache: bool = True) -> Any:
            x = self.emb(input_ids)  # (B, T, D)
            if cache is None:
                cache = _FakeHybridCache()
            lin, attn = cache.layers[0], cache.layers[1]
            # Layer 0: recurrent DeltaNet-style state + conv state updated in-place
            s = lin.recurrent_states.get(0)
            if s is None:
                s = torch.zeros(x.shape[0], x.shape[-1], dtype=x.dtype, device=x.device)
            conv_prev = lin.conv_states.get(0)
            if conv_prev is None:
                conv_prev = torch.zeros(x.shape[0], 2, x.shape[-1], dtype=x.dtype, device=x.device)
            outs = []
            for t in range(x.shape[1]):
                xt = x[:, t]
                c_mix = 0.5 * xt + 0.25 * conv_prev[:, -1] + 0.25 * conv_prev[:, -2]
                conv_prev = torch.cat([conv_prev[:, 1:], xt.unsqueeze(1)], dim=1)
                s = 0.85 * s + 0.15 * torch.tanh(self.w_rec(c_mix))
                outs.append(s)
            lin.conv_states[0] = conv_prev
            lin.recurrent_states[0] = s
            lin.has_previous_state[0] = True
            h = torch.stack(outs, dim=1)
            # Layer 1: full causal attention with growing KV cache
            q, k, v = self.w_q(h), self.w_k(h), self.w_v(h)
            if attn.keys is not None and attn.values is not None:
                k_all = torch.cat([attn.keys, k], dim=1)
                v_all = torch.cat([attn.values, v], dim=1)
            else:
                k_all, v_all = k, v
            attn.keys, attn.values = k_all, v_all
            t_q, t_k = q.shape[1], k_all.shape[1]
            scores = (q @ k_all.transpose(-1, -2)) / (q.shape[-1] ** 0.5)
            pos_q = torch.arange(t_k - t_q, t_k, device=q.device).unsqueeze(1)
            pos_k = torch.arange(t_k, device=q.device).unsqueeze(0)
            scores = scores.masked_fill(pos_k > pos_q, float("-inf"))
            h_out = h + torch.softmax(scores, dim=-1) @ v_all
            return types.SimpleNamespace(last_hidden_state=h_out, past_key_values=cache)

    class _MiniHybridLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MiniHybridBackbone(vocab=128, dim=32)
            self.lm_head = nn.Linear(32, 128, bias=False)
            self.config = types.SimpleNamespace(eos_token_id=127)

        @property
        def device(self) -> torch.device:
            return next(self.parameters()).device

    class _CharTok:
        eos_token_id = 127
        pad_token_id = 0
        chat_template = None

        def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
            return [min(126, max(1, ord(c))) for c in s]

        def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
            return "".join(chr(i) for i in ids if not (skip_special_tokens and i in (0, 127)))

    model = _MiniHybridLM().eval()
    tok = _CharTok()
    shared_prefix = "[L1_SHARED_SCENE]\nscene: plaza\n[L2_ARCHETYPE guard]\nrole: guard\n"
    turns = [
        [{"role": "system", "content": "S0 rules"}, {"role": "user", "content": shared_prefix + "[L3_PRIVATE_TAIL]\nturn_alpha=1"}],
        [{"role": "system", "content": "S0 rules"}, {"role": "user", "content": shared_prefix + "[L3_PRIVATE_TAIL]\nturn_beta=22"}],
        [{"role": "system", "content": "S0 rules"}, {"role": "user", "content": shared_prefix + "[L3_PRIVATE_TAIL]\nturn_gamma=333"}],
    ]

    b_uncached = LocalSystem2Brain("mini", "hf", use_prefix_cache=False, max_new_tokens=16,
                                   temperature=0.0, shared_hf=(model, tok))
    outs_u, lats_u = b_uncached.generate_with_latents(turns)

    b_cached = LocalSystem2Brain("mini", "hf", use_prefix_cache=True, max_new_tokens=16,
                                 temperature=0.0, shared_hf=(model, tok))
    out0, lat0 = b_cached.generate_with_latents([turns[0]])
    assert len(b_cached._prefix_cache) == 1
    key0 = next(iter(b_cached._prefix_cache))
    snap = clone_hybrid_cache(b_cached._prefix_cache[key0])

    outs_12, lats_12 = b_cached.generate_with_latents(turns[1:])
    outs_c = out0 + outs_12
    lats_c = lat0 + lats_12

    assert b_cached.stats.prefix_cache_misses == 1 and b_cached.stats.prefix_cache_hits == 2
    assert outs_u == outs_c, "Cached greedy outputs must match uncached 100% identically across all 3 turns"
    for hu, hc in zip(lats_u, lats_c):
        assert hu is not None and hc is not None and hu.shape == (32,) and hc.shape == (32,)
        assert np.allclose(hu, hc, atol=1e-5)

    cur = b_cached._prefix_cache[key0]
    assert torch.equal(snap.layers[0].conv_states[0], cur.layers[0].conv_states[0])
    assert torch.equal(snap.layers[0].recurrent_states[0], cur.layers[0].recurrent_states[0])
    assert torch.equal(snap.layers[1].keys, cur.layers[1].keys)
    assert torch.equal(snap.layers[1].values, cur.layers[1].values)


@needs_torch
def test_wp5_bridge_zero_init_identity_tier2_fallback_and_cpu_overhead() -> None:
    """Verify LatentFiLMBridge: (1) <250K params, (2) step-0 V2==V1 exact max_abs_diff==0.0,
    (3) has_latent==0 Tier-2 exact fallback, and (4) 25-NPC CPU overhead < 0.25 ms/frame."""
    import time
    import torch
    from npc_bench.bridge import BridgedSystem1Wrapper, LatentFiLMBridge
    from npc_bench.obs_encoder import ACTION_DIM, COND_DIM, OBS_DIM
    from npc_bench.s1_models import build_s1_model
    from npc_bench.scenarios import MarketPanic25NPCs

    torch.set_num_threads(1)
    s1 = build_s1_model("gru", OBS_DIM, COND_DIM, ACTION_DIM, chunk_len=16, hidden=192).eval()
    bridge = LatentFiLMBridge(s2_dim=1024, cond_dim=COND_DIM, s1_hidden=192).eval()
    assert bridge.count_params() < 250_000

    obs = torch.randn(25, OBS_DIM)
    cond = torch.randn(25, COND_DIM)
    h0 = s1.initial_state(25)
    h_t = torch.randn(25, 1024)
    stale = torch.rand(25) * 1500.0
    mask_all = torch.ones(25)

    with torch.inference_mode():
        c_v1, l_v1, hn_v1 = s1.step(obs, cond, h0)
        deltas0, aux0 = bridge.forward_deltas(h_t, stale, mask_all)
        c_v2, l_v2, hn_v2 = s1.step(obs, cond, h0, film_deltas=deltas0)
    assert float((c_v1 - c_v2).abs().max()) == 0.0
    assert float((l_v1 - l_v2).abs().max()) == 0.0
    assert float((hn_v1 - hn_v2).abs().max()) == 0.0
    assert aux0["align_pred"].shape == (25, COND_DIM)

    # Non-zero bridge weights: Tier-2 (has_latent=0) must remain bit-for-bit identical to V1
    torch.nn.init.normal_(bridge.delta_head.weight, std=0.05)
    mask_t2 = torch.zeros(25)
    mask_t2[:8] = 1.0
    with torch.inference_mode():
        deltas1, _ = bridge.forward_deltas(h_t, stale, mask_t2)
        c_mix, l_mix, _ = s1.step(obs, cond, h0, film_deltas=deltas1)
    assert float((c_v1[8:] - c_mix[8:]).abs().max()) == 0.0
    assert float((l_v1[8:] - l_mix[8:]).abs().max()) == 0.0
    assert float((c_v1[:8] - c_mix[:8]).abs().max()) > 0.0

    # 25-NPC CPU overhead budget (< 0.25 ms/frame)
    sc = MarketPanic25NPCs(seed=MarketPanic25NPCs.default_seed)
    h = sc.setup()
    h.run(15)
    frame_obs = [h._s1_observation(h.agents[a], h.world.tick - 1) for a in sorted(h.agents)]
    ids = tuple(o.npc_id for o in frame_obs)
    ticks = [int(o.tick) for o in frame_obs]
    wrapper = BridgedSystem1Wrapper(s1, bridge=bridge, device="cpu")
    rng = np.random.default_rng(0)
    for o in frame_obs[:8]:
        wrapper.push_latent(o.npc_id, rng.normal(size=(1024,)).astype(np.float32), o.tick)
    for _ in range(10):
        wrapper.compute_film_deltas(ids, ticks)
    times = []
    for _ in range(100):
        t0 = time.perf_counter()
        wrapper.compute_film_deltas(ids, ticks)
        times.append((time.perf_counter() - t0) * 1000.0)
    times.sort()
    median_ms = times[len(times) // 2]
    assert median_ms < 0.25, f"Bridge 25-NPC CPU overhead {median_ms:.4f} ms >= 0.25 ms"


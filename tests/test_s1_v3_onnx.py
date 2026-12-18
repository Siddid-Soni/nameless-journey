"""Tests for System 1 v3 GRUFiLMV3Policy, ONNX export parity, and Rust initializer lock."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
ort = pytest.importorskip("onnxruntime")
onnx = pytest.importorskip("onnx")

from npc_bench.s1_models import GRUFiLMV3Policy, export_s1_v3_onnx, load_v3_checkpoint, save_v3_checkpoint
from npc_bench.s1_v3_contract import (
    ACTION_DIM_V3,
    CHUNK_LEN_V3,
    COND_V3_DIM,
    OBS_V3_DIM,
    ONNX_V2_INITIALIZERS,
    ONNX_V3_EXTRA_INITIALIZERS,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
REQUIRED_INIT_NAMES = set(ONNX_V2_INITIALIZERS) | set(ONNX_V3_EXTRA_INITIALIZERS)


def test_s1_v3_model_and_onnx_export_roundtrip(tmp_path: Path) -> None:
    model = GRUFiLMV3Policy(
        obs_dim=OBS_V3_DIM,
        cond_dim=COND_V3_DIM,
        action_dim=ACTION_DIM_V3,
        chunk_len=CHUNK_LEN_V3,
        hidden=192,
        interrupt_width=64,
        initiate_width=64,
    ).eval()
    ckpt = save_v3_checkpoint(
        model,
        tmp_path / "s1_v3.pt",
        extra={"interrupt_threshold": 0.91, "initiate_threshold": 0.68},
    )
    reloaded, payload = load_v3_checkpoint(ckpt, map_location="cpu")
    assert payload["dims"]["obs_dim"] == OBS_V3_DIM
    assert payload["dims"]["cond_dim"] == COND_V3_DIM
    assert payload["dims"]["action_dim"] == ACTION_DIM_V3

    onnx_p = export_s1_v3_onnx(ckpt, tmp_path / "s1_v3.onnx")

    # Verify exact Rust OnnxWeights initializer contract + metadata_props
    proto = onnx.load(str(onnx_p))
    init_names = {t.name for t in proto.graph.initializer}
    missing = REQUIRED_INIT_NAMES - init_names
    assert not missing, f"Missing Rust ONNX initializers: {sorted(missing)}"
    meta = {p.key: p.value for p in proto.metadata_props}
    assert abs(float(meta["interrupt_threshold"]) - 0.91) < 1e-4
    assert abs(float(meta["initiate_threshold"]) - 0.68) < 1e-4

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    in_names = [i.name for i in sess.get_inputs()]
    out_names = [o.name for o in sess.get_outputs()]
    assert in_names == ["obs", "cond", "h_in"]
    assert out_names == ["action_chunk", "interrupt_logit", "initiate_logit", "h_out"]

    rng = np.random.default_rng(7)
    for batch in (1, 8, 25):
        obs = rng.uniform(-1.0, 1.0, size=(batch, OBS_V3_DIM)).astype(np.float32)
        cond = obs[:, 56:].copy()
        h_in = rng.uniform(-0.5, 0.5, size=(batch, 192)).astype(np.float32)
        with torch.no_grad():
            ac_t, il_t, inl_t, ho_t = reloaded.step(
                torch.from_numpy(obs), torch.from_numpy(cond), torch.from_numpy(h_in)
            )
        ac_o, il_o, inl_o, ho_o = sess.run(out_names, {"obs": obs, "cond": cond, "h_in": h_in})
        assert ac_o.shape == (batch, CHUNK_LEN_V3, ACTION_DIM_V3)
        assert il_o.shape == (batch,)
        assert inl_o.shape == (batch,)
        assert ho_o.shape == (batch, 192)
        max_diff = max(
            float(np.max(np.abs(ac_t.numpy() - ac_o))),
            float(np.max(np.abs(il_t.numpy() - il_o))),
            float(np.max(np.abs(inl_t.numpy() - inl_o))),
            float(np.max(np.abs(ho_t.numpy() - ho_o))),
        )
        assert max_diff < 1e-4


def test_exported_s1_winner_v3_onnx_contract() -> None:
    onnx_p = REPO_ROOT / "checkpoints" / "exp_s1_v3" / "s1_winner_v3.onnx"
    if not onnx_p.is_file():
        pytest.skip("s1_winner_v3.onnx not yet trained")
    proto = onnx.load(str(onnx_p))
    init_names = {t.name for t in proto.graph.initializer}
    missing = REQUIRED_INIT_NAMES - init_names
    assert not missing, f"s1_winner_v3.onnx missing Rust initializers: {sorted(missing)}"
    meta = {p.key: p.value for p in proto.metadata_props}
    assert "interrupt_threshold" in meta and "initiate_threshold" in meta

    sess = ort.InferenceSession(str(onnx_p), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["obs", "cond", "h_in"]
    assert [o.name for o in sess.get_outputs()] == ["action_chunk", "interrupt_logit", "initiate_logit", "h_out"]
    hidden = sess.get_inputs()[2].shape[-1]
    outs = sess.run(
        ["action_chunk", "interrupt_logit", "initiate_logit", "h_out"],
        {
            "obs": np.zeros((25, OBS_V3_DIM), dtype=np.float32),
            "cond": np.zeros((25, COND_V3_DIM), dtype=np.float32),
            "h_in": np.zeros((25, hidden), dtype=np.float32),
        },
    )
    assert all(np.all(np.isfinite(x)) for x in outs)
    assert outs[0].shape == (25, CHUNK_LEN_V3, ACTION_DIM_V3)
    assert outs[1].shape == (25,)
    assert outs[2].shape == (25,)

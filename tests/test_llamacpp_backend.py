"""Unit and integration tests for the native llama.cpp C-API System-2 backend."""
from __future__ import annotations

from pathlib import Path
import numpy as np
import pytest

from npc_bench.persona_bank import CANON_STYLES, PersonaBank
from npc_bench.s2_llamacpp import build_cvec_buffer, discover_tokenizer_dir
from npc_bench.s2_local_brain import LocalSystem2Brain


def test_build_cvec_buffer_layer_layout() -> None:
    torch = pytest.importorskip("torch")

    hidden = 16
    n_layer = 36
    target_layers = list(range(16, 26))
    style_vecs = {
        s: {l: torch.full((hidden,), float(l) / 100.0) for l in target_layers}
        for s in CANON_STYLES
    }
    norms = {f"style:{s}": {l: 2.0 for l in target_layers} for s in CANON_STYLES}
    bank = PersonaBank(
        model_name="test",
        hidden_size=hidden,
        target_layers=target_layers,
        style_vectors=style_vecs,
        vector_norms=norms,
    )
    buf, il_start, il_end = build_cvec_buffer(bank, n_layer, "terse_blunt", style_alpha=0.5, affect_alpha=0.0)
    assert buf is not None
    assert il_start == 16
    assert il_end == 25
    assert buf.dtype == np.float32
    assert buf.shape == ((n_layer - 1) * hidden,)
    mat = buf.reshape(n_layer - 1, hidden)
    # Layers outside 16..25 must be exact zeros
    assert np.all(mat[:15] == 0.0)
    assert np.all(mat[25:] == 0.0)
    # Layer l sits at row (l - 1) matching llama_adapter_cvec::apply offset n_embd * (il - 1)
    for l in target_layers:
        expected_val = 0.5 * 2.0 / np.sqrt(hidden)
        assert np.allclose(mat[l - 1], expected_val, atol=1e-5)

    # Zero alpha yields None
    buf0, s0, e0 = build_cvec_buffer(bank, n_layer, "terse_blunt", style_alpha=0.0, affect_alpha=0.0)
    assert buf0 is None and s0 == -1 and e0 == -1


def test_discover_tokenizer_dir(tmp_path: Path) -> None:
    hf_dir = tmp_path / "s2_dpo_v4_cal_nf4"
    hf_dir.mkdir()
    (hf_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    gguf = tmp_path / "s2_dpo_v4_cal_q4km.gguf"
    gguf.write_bytes(b"GGUF")
    assert discover_tokenizer_dir(gguf) == hf_dir


def test_local_brain_accepts_llamacpp_backend() -> None:
    brain = LocalSystem2Brain("dummy.gguf", backend="llamacpp", generate_fn=lambda batch: ['{}'] * len(batch))
    assert brain.backend == "llamacpp"
    assert brain.generate([[{"role": "user", "content": "hi"}]]) == ["{}"]


@pytest.mark.skipif(
    not Path("checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf").is_file(),
    reason="local Q4_K_M GGUF checkpoint not present",
)
def test_llamacpp_live_gguf_smoke_no_torch_cuda() -> None:
    gguf = Path("checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf")
    bank = Path("checkpoints/exp_qwen3_4b_v4_cal/persona_bank_v4.pt")
    if bank.is_file():
        pytest.importorskip("torch")
    brain = LocalSystem2Brain(
        str(gguf),
        backend="llamacpp",
        temperature=0.0,
        max_new_tokens=160,
        constrained=True,
        constrain_legal_actions=True,
        use_chat_template=True,
        enable_thinking=False,
        use_prefix_cache=True,
        return_latent=True,
        prompt_mode="lean",
        persona_bank_path=str(bank) if bank.is_file() else None,
        style_alpha=0.5 if bank.is_file() else 0.0,
        affect_alpha=0.0,
        persona_mode="residual",
    )
    try:
        msgs = [
            {"role": "system", "content": "Reply in compact JSON only."},
            {"role": "user", "content": "[L3_PRIVATE_TAIL]\nspeech_style: terse_blunt\nlegal_game_actions: none\nKael says: Evening."},
        ]
        streamed: list[str] = []
        raw = brain.generate([msgs], on_say_token=lambda _t, d: streamed.append(d), npc_tags=["sw_m_hesk"])[0]
        assert raw.startswith("{") and raw.endswith("}")
        assert brain.last_hidden_vec is not None
        assert brain.last_hidden_vec.shape == (2560,)
        assert np.isfinite(brain.last_hidden_vec).all()
        assert float(np.linalg.norm(brain.last_hidden_vec)) > 1.0
    finally:
        if brain._llama is not None:
            brain._llama.close()

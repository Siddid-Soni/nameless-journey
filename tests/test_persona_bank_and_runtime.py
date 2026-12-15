"""PersonaBank + fast local runtime (nf4 / in-loop XGrammar / persona steering) + DPO/SFT helper tests.

Pure-Python tests run in the torch-free ``.venv``; torch / transformers / xgrammar / trl tests are skipped there and
run in ``.venv-ml`` on CPU with tiny randomly initialised models (no downloads, no GPU training).
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from npc_bench.persona_bank import (
    AFFECT_KEYS,
    CANON_STYLES,
    friction_coefficient,
    is_calm,
    is_high_friction,
    middle_layers,
    parse_l3_persona_context,
)
from npc_bench.s2_local_brain import LocalSystem2Brain

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT = ("ashfall_waystation", "neighborhood_pharmacy", "night_shift_warehouse")

L3_JAMAL = """[L1_SHARED_SCENE]
[WORLD_CANON_IMMUTABLE world=corner_laundromat]
title: Corner Laundromat
[L2_ARCHETYPE civilian]
role: civilian
[L3_PRIVATE_TAIL]
[CHARACTER lc_c_jamal]
name: Jamal Whitaker | role: Night-Shift Nurse, Block Regulars | rank 1 | leaning: running on empty (duty-bound)
speech_style: terse_blunt (3-7 words, no softeners, statements not questions)
voice: Short answers, no small talk. Checks the clock out loud.
internal_state: stress=0.30, patience=0.84
player_memory: stranger — never met
"""


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"_test_pb_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _l3(style: str, stress: float, patience: float, lean: str, memory: str = "stranger — never met",
        world: str = "corner_laundromat") -> str:
    return (f"[L1_SHARED_SCENE]\n[WORLD_CANON_IMMUTABLE world={world}]\nscene: a quiet room with chairs\n"
            f"[L2_ARCHETYPE civilian]\nrole: civilian\n[L3_PRIVATE_TAIL]\n[CHARACTER x]\n"
            f"name: X | role: Y | rank 1 | leaning: something ({lean})\n"
            f"speech_style: {style} (desc)\ninternal_state: stress={stress:.2f}, patience={patience:.2f}\n"
            f"player_memory: {memory}\n")


# ==========================================================================
# Pure Python (both venvs)
# ==========================================================================
def test_parse_l3_persona_context_real_format_and_defaults() -> None:
    ctx = parse_l3_persona_context(L3_JAMAL)
    assert ctx["speech_style"] == "terse_blunt"
    assert ctx["stress"] == pytest.approx(0.30) and ctx["patience"] == pytest.approx(0.84)
    assert ctx["polarity"] == 1 and ctx["hostile_memory"] is False

    sly = _l3("dry_sarcastic", 0.5, 0.4, "self-interested", memory="hostile — shoved me last week")
    c2 = parse_l3_persona_context(sly)
    assert c2["speech_style"] == "dry_sarcastic" and c2["polarity"] == -1 and c2["hostile_memory"] is True

    empty = parse_l3_persona_context("no persona here")
    assert empty == {"speech_style": None, "stress": 0.0, "patience": 1.0, "polarity": 1, "hostile_memory": False}
    # unknown styles and the L0 prose mention ("... voice rules and speech_style;") never match
    assert parse_l3_persona_context("C1 voice rules and speech_style; be yourself\n[L3_PRIVATE_TAIL]\n"
                                    "speech_style: pirate_shanty\n")["speech_style"] is None


def test_canon_styles_match_canon_pack_and_affect_helpers() -> None:
    from npc_bench.canon_pack import SPEECH_STYLES
    assert set(CANON_STYLES) == set(SPEECH_STYLES) and len(CANON_STYLES) == 5
    assert AFFECT_KEYS == ("impatience_stress", "warmth_trust")
    assert friction_coefficient(0.0, 1.0) == 0.0
    assert friction_coefficient(0.35, 1.0) == pytest.approx(0.5)
    assert friction_coefficient(0.0, 0.7) == pytest.approx(0.5)
    assert friction_coefficient(0.9, 0.1) == 1.0
    assert is_high_friction({"stress": 0.4, "patience": 1.0}) and is_high_friction({"patience": 0.6})
    assert is_high_friction({"hostile_memory": True}) and not is_high_friction({"stress": 0.1, "patience": 0.9})
    assert is_calm({"stress": 0.0, "patience": 1.0}) and not is_calm({"stress": 0.3, "patience": 1.0})
    assert middle_layers(24) == list(range(10, 17))
    assert middle_layers(36) == list(range(16, 26))


def test_local_brain_new_args_preserve_deterministic_defaults() -> None:
    b = LocalSystem2Brain("dummy-model", backend="hf")
    assert (b.temperature, b.top_p, b.repetition_penalty) == (0.0, 0.9, 1.0)
    assert b.prompt_mode == "full" and b.quant is None and b.constrained is False
    assert b.persona_bank_path is None and b.style_alpha == 0.0 and b.affect_alpha == 0.0
    assert b.persona_mode == "residual" and b.persona_enabled is False and b.dtype is None
    assert LocalSystem2Brain("m", persona_bank_path="bank.pt").persona_enabled is False   # alphas both 0
    assert LocalSystem2Brain("m", persona_bank_path="bank.pt", affect_alpha=0.5).persona_enabled is True
    with pytest.raises(ValueError):
        LocalSystem2Brain("m", quant="int8")
    with pytest.raises(ValueError):
        LocalSystem2Brain("m", persona_mode="sideways")
    with pytest.raises(ValueError):
        LocalSystem2Brain.factory("m", "hf", quant="fp8", generate_fn=lambda b: ["{}"] * len(b))
    make = LocalSystem2Brain.factory("m", "hf", quant="nf4", constrained=True, persona_bank_path="b.pt",
                                     style_alpha=0.5, affect_alpha=0.25, persona_mode="both",
                                     generate_fn=lambda b: ["{}"] * len(b))
    brain = make(0)
    assert (brain.quant, brain.constrained, brain.persona_bank_path) == ("nf4", True, "b.pt")
    assert (brain.style_alpha, brain.affect_alpha, brain.persona_mode) == (0.5, 0.25, "both")


def test_sft_upsampling_is_deterministic_and_targeted() -> None:
    m = _load_script("train_s2_sft")
    rows = ([{"id": f"p{i}", "meta": {"source": "pragmatic_dialogue"}} for i in range(3)]
            + [{"id": f"m{i}", "meta": {"has_recent_dialogue": True}} for i in range(2)]
            + [{"id": f"o{i}", "meta": {}} for i in range(4)])
    same = m.upsample_rows(rows, 1, 1, seed=7)
    assert [r["id"] for r in same] == [r["id"] for r in rows]
    up = m.upsample_rows(rows, 3, 1, seed=7)
    assert len(up) == 3 * 3 + 2 + 4
    assert sum(r["id"].startswith("p") for r in up) == 9
    assert [r["id"] for r in up] == [r["id"] for r in m.upsample_rows(rows, 3, 1, seed=7)]
    assert [r["id"] for r in up] != [r["id"] for r in m.upsample_rows(rows, 3, 1, seed=8)]
    both = m.upsample_rows(rows, 2, 4, seed=0)
    assert sum(r["id"].startswith("m") for r in both) == 8 and sum(r["id"].startswith("p") for r in both) == 6
    top = m.upsample_rows([{"id": "t", "source": "pragmatic_dialogue"}], 2, 1)
    assert len(top) == 2


def test_dpo_rows_normalize_both_formats_and_hard_gates() -> None:
    m = _load_script("train_s2_sft")
    holdout = m.normalize_dpo_row
    comp = {"reasoning": "r", "mode": "speak", "intent": "converse", "stance": {}, "target_id": "player",
            "say": "Fine."}
    a = holdout({"id": "a", "world_id": "corner_laundromat",
                 "prompt_messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "U"},
                                     {"role": "assistant", "content": "drop me"}],
                 "chosen_completion": json.dumps(comp) + "<|eos|>", "rejected_completion": comp})
    assert [x["role"] for x in a["messages"]] == ["system", "user"]
    assert not a["chosen"].endswith("<|eos|>") and json.loads(a["chosen"])["say"] == "Fine."
    assert json.loads(a["rejected"])["intent"] == "converse" and a["world_id"] == "corner_laundromat"
    b = holdout({"id": "b", "prompt": "<|system|>\nS\n<|user|>\n[WORLD_CANON_IMMUTABLE world=sector9_relay]\n"
                                      "<|assistant|>\n",
                 "chosen": [{"role": "assistant", "content": "{\"say\": \"Yes.\"}"}], "rejected": "{}"})
    assert b["messages"] is None and b["world_id"] == "sector9_relay" and b["chosen"] == '{"say": "Yes."}'
    assert m.assert_dpo_rows_clean([a, b], HOLDOUT)["rows"] == 2
    leak = holdout({"id": "c", "prompt": "[WORLD_CANON_IMMUTABLE world=ashfall_waystation] hi", "chosen": "x",
                    "rejected": "y"})
    with pytest.raises(AssertionError, match="eval_holdout"):
        m.assert_dpo_rows_clean([a, leak], HOLDOUT)
    hint = holdout({"id": "d", "world_id": "corner_laundromat",
                    "prompt": "U [EPHEMERAL_CADENCE_HINT] go [/EPHEMERAL_CADENCE_HINT]", "chosen": "x",
                    "rejected": "y"})
    with pytest.raises(AssertionError, match="EPHEMERAL_CADENCE_HINT"):
        m.assert_dpo_rows_clean([hint], HOLDOUT)
    with pytest.raises(ValueError):
        holdout({"id": "e", "text": "nope"})

    class _Tok:
        eos_token = "</s>"
        chat_template = None

    fmt = m.format_dpo_rows([a, b], _Tok(), False, False)
    assert fmt[0]["prompt"].startswith("<|system|>\nS") and fmt[0]["chosen"].endswith("</s>")
    assert fmt[1]["prompt"] == b["prompt_text"] and fmt[1]["rejected"] == "{}</s>"


def test_real_pragmatic_dpo_file_passes_the_gate() -> None:
    path = ROOT / "data" / "s2_pragmatic_cal40_dpo.jsonl"
    if not path.exists():
        pytest.skip("pragmatic DPO calibration file not present")
    m = _load_script("train_s2_sft")
    from npc_bench.canon_pack import list_world_ids
    rows = [m.normalize_dpo_row(r) for r in m.load_jsonl(path)]
    assert m.assert_dpo_rows_clean(rows, list_world_ids("eval_holdout", include_micro=True))["rows"] == len(rows) > 0


def test_build_persona_bank_pure_helpers_and_holdout_abort(tmp_path: Path) -> None:
    m = _load_script("build_persona_bank")
    assert set(HOLDOUT) <= m.holdout_world_ids()
    rows = []
    for i, s in enumerate(CANON_STYLES * 3):
        rows.append({"id": f"r{i}", "meta": {"world_id": "corner_laundromat"},
                     "messages": [{"role": "system", "content": "S"},
                                  {"role": "user", "content": _l3(s, 0.1, 0.9, "duty-bound")}],
                     "completion": '{"say": "ok"}<|eos|>'})
    assert m.find_holdout_leaks(rows) == {"holdout": [], "missing_world_id": []}
    sel = m.select_rows(rows, 2, seed=1)
    assert all(len(sel[s]) == 2 for s in CANON_STYLES)
    assert sel == m.select_rows(rows, 2, seed=1)
    assert m.row_completion(rows[0]) == '{"say": "ok"}'
    assert m.resolve_layers("auto", 28) == middle_layers(28)
    assert m.resolve_layers("3,5-7", 10) == [3, 5, 6, 7]
    with pytest.raises(ValueError):
        m.resolve_layers("12", 10)
    sweep = [{"alpha": 0.0, "kl_max": 0.0}, {"alpha": 0.5, "kl_max": 0.01}, {"alpha": 1.0, "kl_max": 0.2},
             {"alpha": 1.5, "kl_max": 0.01}]
    assert m.recommend_alpha(sweep) == 0.5

    bad = rows + [{"id": "leak", "meta": {"world_id": "neighborhood_pharmacy"}, "messages": [], "completion": "x"}]
    p = tmp_path / "train.jsonl"
    p.write_text("\n".join(json.dumps(r) for r in bad) + "\n", encoding="utf-8")
    assert m.main(["--model", "none", "--train-jsonl", str(p), "--out", str(tmp_path / "b.pt")]) == m.EXIT_HOLDOUT_LEAK
    nometa = rows + [{"id": "anon", "messages": [], "completion": "x"}]
    p.write_text("\n".join(json.dumps(r) for r in nometa) + "\n", encoding="utf-8")
    assert m.main(["--model", "none", "--train-jsonl", str(p), "--out", str(tmp_path / "b.pt")]) == m.EXIT_HOLDOUT_LEAK
    assert not (tmp_path / "b.pt").exists()


def test_play_npc_cli_exposes_runtime_flags() -> None:
    out = subprocess.run([sys.executable, str(ROOT / "scripts" / "play_npc.py"), "--help"], capture_output=True,
                         text=True, timeout=120, cwd=str(ROOT))
    assert out.returncode == 0, out.stderr
    for flag in ("--quant", "--constrained", "--persona-bank", "--style-alpha", "--affect-alpha", "--persona-mode"):
        assert flag in out.stdout


# ==========================================================================
# Torch side (.venv-ml, CPU, tiny random models)
# ==========================================================================
def _torch() -> Any:
    return pytest.importorskip("torch")


def _tiny_qwen3(seed: int = 0, layers: int = 6) -> Any:
    torch = _torch()
    tf = pytest.importorskip("transformers")
    cfg = tf.Qwen3Config(vocab_size=128, hidden_size=32, intermediate_size=64, num_hidden_layers=layers,
                         num_attention_heads=4, num_key_value_heads=2, head_dim=8, tie_word_embeddings=False,
                         eos_token_id=127, pad_token_id=0, bos_token_id=1)
    torch.manual_seed(seed)
    return tf.Qwen3ForCausalLM(cfg).eval()


class _CharTok:
    eos_token_id = 127
    pad_token_id = 0
    eos_token = "\x7f"
    pad_token = "\x00"
    chat_template = None

    def encode(self, s: str, add_special_tokens: bool = False) -> list[int]:
        return [min(126, max(1, ord(c))) for c in s]

    def decode(self, ids: list[int], skip_special_tokens: bool = True) -> str:
        return "".join(chr(i) for i in ids if not (skip_special_tokens and i in (0, 127)))


def _random_bank(hidden: int = 32, inter: int = 64, layers: tuple[int, ...] = (2, 3), rank: int = 2,
                 seed: int = 0, norm: float = 4.0) -> Any:
    torch = _torch()
    from npc_bench.persona_bank import PersonaBank
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    styles = {s: {l: rnd(hidden) for l in layers} for s in CANON_STYLES}
    affect = {a: {l: rnd(hidden) for l in layers} for a in AFFECT_KEYS}
    lowrank = {s: {l: (rnd(hidden, rank) * 0.3, rnd(rank, inter) * 0.3) for l in layers} for s in CANON_STYLES}
    norms = {f"style:{s}": {l: norm for l in layers} for s in CANON_STYLES}
    norms.update({f"affect:{a}": {l: norm for l in layers} for a in AFFECT_KEYS})
    return PersonaBank(model_name="tiny", hidden_size=hidden, target_layers=list(layers), style_vectors=styles,
                       affect_vectors=affect, style_lowrank=lowrank, vector_norms=norms,
                       base_lived={l: rnd(hidden) for l in layers}, calibration={"note": "test"})


def _layer_outputs(model: Any, ids: Any) -> dict[int, Any]:
    from npc_bench.bridge import find_decoder_layers
    _p, layers = find_decoder_layers(model)
    cap: dict[int, Any] = {}
    hs = [layers[i].register_forward_hook(lambda m, a, o, i=i: cap.__setitem__(i, (o[0] if isinstance(o, tuple) else o).clone()))
          for i in range(len(layers))]
    try:
        model.model(input_ids=ids, use_cache=False)
    finally:
        for h in hs:
            h.remove()
    return cap


def test_persona_bank_unit_norm_validation_and_roundtrip(tmp_path: Path) -> None:
    torch = _torch()
    from npc_bench.persona_bank import PERSONA_BANK_FORMAT, PersonaBank
    bank = _random_bank()
    for d in [*bank.style_vectors.values(), *bank.affect_vectors.values(), bank.base_lived]:
        for v in d.values():
            assert v.dtype == torch.float32 and abs(float(v.norm()) - 1.0) < 1e-5
    assert bank.rank == 2 and bank.format == PERSONA_BANK_FORMAT
    path = bank.save(tmp_path / "pb" / "persona_bank.pt")
    back = PersonaBank.load(path)
    assert back.target_layers == [2, 3] and back.calibration == {"note": "test"}
    for s in CANON_STYLES:
        for l in (2, 3):
            assert torch.equal(back.style_vectors[s][l], bank.style_vectors[s][l])
            assert torch.equal(back.style_lowrank[s][l][0], bank.style_lowrank[s][l][0])
    with pytest.raises(ValueError):
        PersonaBank(model_name="x", hidden_size=32, target_layers=[1], style_vectors={"pirate": {1: torch.ones(32)}})
    with pytest.raises(ValueError):
        PersonaBank(model_name="x", hidden_size=32, target_layers=[1], style_vectors={"terse_blunt": {2: torch.ones(32)}})
    torch.save({"format": "nope"}, tmp_path / "bad.pt")
    with pytest.raises(ValueError):
        PersonaBank.load(tmp_path / "bad.pt")


def test_controller_residual_hook_exact_delta_noop_and_detach() -> None:
    torch = _torch()
    from npc_bench.persona_bank import PersonaBankController
    model = _tiny_qwen3()
    bank = _random_bank()
    ids = torch.randint(1, 127, (1, 12), generator=torch.Generator().manual_seed(3))
    with torch.inference_mode():
        base_logits = model(input_ids=ids).logits.clone()
    ctrl = PersonaBankController(bank, mode="residual").attach(model)
    assert len(ctrl._handles) == len(bank.target_layers)        # hooks ONLY on target layers
    with torch.inference_mode():
        assert torch.equal(model(input_ids=ids).logits, base_logits)            # inactive: exact no-op
        assert ctrl.set_context(None, stress=0.0, patience=1.0, polarity=1, style_alpha=1.0, affect_alpha=0.0) is False
        assert torch.equal(model(input_ids=ids).logits, base_logits)
        assert ctrl.set_context("warm_colloquial", style_alpha=1.0, affect_alpha=0.0) is True
        steered = model(input_ids=ids).logits.clone()
        assert not torch.allclose(steered, base_logits)
        # exact delta at the first target layer (layer 2 input is unsteered, so the difference is the delta itself)
        ctrl.clear()
        plain = _layer_outputs(model, ids)
        ctrl.set_context("warm_colloquial", style_alpha=0.5, affect_alpha=0.0)
        hooked = _layer_outputs(model, ids)
        expect = 0.5 * 4.0 * bank.style_vectors["warm_colloquial"][2]
        assert torch.allclose(hooked[2] - plain[2], expect.expand_as(plain[2]), atol=1e-5)
        assert torch.equal(hooked[1], plain[1])                                  # non-target layer untouched
        # affect-only: hostile + impatient + self-interested
        ctrl.set_context(None, stress=0.7, patience=0.4, polarity=-1, style_alpha=0.0, affect_alpha=1.0)
        aff = _layer_outputs(model, ids)
        exp_aff = 4.0 * (1.0 * bank.affect_vectors["impatience_stress"][2] - bank.affect_vectors["warmth_trust"][2])
        assert torch.allclose(aff[2] - plain[2], exp_aff.expand_as(plain[2]), atol=1e-5)
        ctrl.clear()
        assert not ctrl.active and torch.equal(model(input_ids=ids).logits, base_logits)
    ctrl.detach()
    with torch.inference_mode():
        assert torch.equal(model(input_ids=ids).logits, base_logits)
    assert not ctrl._handles


def test_controller_tuple_outputs_and_lowrank_down_proj_delta() -> None:
    torch = _torch()
    from torch import nn
    from npc_bench.persona_bank import PersonaBankController

    class _MLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.up_proj = nn.Linear(32, 64)
            self.down_proj = nn.Linear(64, 32)

        def forward(self, x: Any) -> Any:
            return self.down_proj(torch.relu(self.up_proj(x)))

    class _Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.mlp = _MLP()

        def forward(self, h: Any) -> Any:
            return (h + self.mlp(h), "aux")                          # tuple output (older HF decoder layers)

    class _Toy(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Layer() for _ in range(4)])

        def forward(self, h: Any) -> Any:
            for layer in self.layers:
                h, tag = layer(h)
                assert tag == "aux"
            return h

    torch.manual_seed(0)
    toy = _Toy().eval()
    bank = _random_bank(layers=(1, 2))
    x = torch.randn(2, 5, 32)
    base = toy(x)
    ctrl = PersonaBankController(bank, mode="both").attach(toy)
    assert len(ctrl._handles) == 4                                   # 2 residual + 2 down_proj hooks
    assert torch.equal(toy(x), base)
    ctrl.set_context("dry_sarcastic", style_alpha=1.0, affect_alpha=0.0, mode="residual")
    assert not ctrl._lr_active and not torch.allclose(toy(x), base)

    # low-rank only: down_proj output += scale * (x @ B.T) @ A.T on layer 1 exactly
    cap: dict[str, Any] = {}
    ctrl.set_context("dry_sarcastic", style_alpha=0.75, affect_alpha=0.0, mode="lowrank")
    assert ctrl._lr_active and not ctrl._res_active
    # registered after the persona hook -> sees the steered output; the down_proj input itself is unsteered
    hook = toy.layers[1].mlp.down_proj.register_forward_hook(
        lambda m, a, o: cap.update(inp=a[0].clone(), out=o.clone()))
    steered = toy(x)
    hook.remove()
    ctrl.clear()
    a_mat, b_mat = bank.style_lowrank["dry_sarcastic"][1]
    expect = 0.75 * ((cap["inp"] @ b_mat.T) @ a_mat.T)
    assert float(expect.detach().abs().max()) > 1e-3
    assert torch.allclose(cap["out"], toy.layers[1].mlp.down_proj(cap["inp"]) + expect, atol=1e-5)
    assert not torch.allclose(steered, base)
    ctrl.detach()
    assert torch.equal(toy(x), base)


def test_controller_hooks_trace_under_torch_compile_without_recompiles() -> None:
    torch = _torch()
    from npc_bench.persona_bank import PersonaBankController
    dyn_testing = pytest.importorskip("torch._dynamo.testing")
    torch._dynamo.reset()
    model = _tiny_qwen3(seed=1)
    bank = _random_bank()
    ctrl = PersonaBankController(bank, mode="both").attach(model)
    ids = torch.randint(1, 127, (1, 9), generator=torch.Generator().manual_seed(5))
    counter = dyn_testing.CompileCounter()
    fn = torch.compile(lambda x: model.model(input_ids=x, use_cache=False).last_hidden_state, backend=counter)
    with torch.inference_mode():
        for style in ("terse_blunt", "nervous_rambler", "formal_procedural"):
            ctrl.set_context(style, stress=0.5, patience=0.5, polarity=-1, style_alpha=1.0, affect_alpha=0.5,
                             mode="both")
            eager = model.model(input_ids=ids, use_cache=False).last_hidden_state
            assert torch.allclose(fn(ids), eager, atol=1e-5)
        frames_active = counter.frame_count
        ctrl.clear()
        assert torch.allclose(fn(ids), model.model(input_ids=ids, use_cache=False).last_hidden_state, atol=1e-5)
    # style / affect switches reuse the same graph (buffers updated in place); clearing adds at most one variant
    assert frames_active == 1
    assert counter.frame_count <= 2
    ctrl.detach()
    torch._dynamo.reset()


def _l3_messages(style: str, lean: str = "duty-bound", stress: float = 0.2, patience: float = 0.9) -> list[dict[str, str]]:
    return [{"role": "system", "content": "S0 rules: answer in JSON."},
            {"role": "user", "content": _l3(style, stress, patience, lean)}]


def test_local_brain_persona_wiring_prefix_cache_independence_and_clear(tmp_path: Path) -> None:
    torch = _torch()
    model = _tiny_qwen3(seed=2)
    tok = _CharTok()
    bank_path = _random_bank(norm=40.0).save(tmp_path / "persona_bank.pt")

    plain = LocalSystem2Brain("tiny", "hf", shared_hf=(model, tok), max_new_tokens=12)
    out_plain, lat_plain = plain.generate_with_latents([_l3_messages("nervous_rambler")])
    assert plain._persona_controller is None and plain.stats.prefix_cache_misses == 1

    brain = LocalSystem2Brain("tiny", "hf", shared_hf=(model, tok), max_new_tokens=12,
                              persona_bank_path=str(bank_path), style_alpha=1.0, affect_alpha=1.0)
    out_p, lat_p = brain.generate_with_latents([_l3_messages("nervous_rambler", lean="self-interested",
                                                             stress=0.6, patience=0.5)])
    ctrl = brain._persona_controller
    assert ctrl is not None and getattr(model, "_npc_persona_controller") is ctrl
    assert brain.last_persona_context["speech_style"] == "nervous_rambler"
    assert brain.last_persona_context["polarity"] == -1 and brain.last_persona_context["friction"] > 0
    assert not ctrl.active                                           # cleared in finally: no leak across calls
    assert brain.stats.prefix_cache_misses == 1 and lat_p[0] is not None
    assert not torch.allclose(torch.as_tensor(lat_p[0]), torch.as_tensor(lat_plain[0]))
    # the cached L0+L1+L2 prefix is computed unsteered -> identical KV to the persona-free brain
    (k_plain, c_plain), = plain._prefix_cache.items()
    (k_p, c_p), = brain._prefix_cache.items()
    assert k_plain == k_p
    for lp, lq in zip(c_plain.layers, c_p.layers):
        assert torch.equal(lp.keys, lq.keys) and torch.equal(lp.values, lq.values)

    # a second brain on the same model reuses the controller (hooks are never registered twice)
    n_hooks = len(ctrl._handles)
    again = LocalSystem2Brain("tiny", "hf", shared_hf=(model, tok), max_new_tokens=4,
                              persona_bank_path=str(bank_path), style_alpha=0.5)
    again.generate([_l3_messages("terse_blunt")])
    assert again._persona_controller is ctrl and len(ctrl._handles) == n_hooks and not ctrl.active

    # an exception mid-generation still clears the steering state
    def boom(*_a: Any, **_k: Any) -> Any:
        raise RuntimeError("decode failure")

    brain._backbone_forward = boom  # type: ignore[method-assign]  # prefix hit -> steered L3-tail forward fails
    with pytest.raises(RuntimeError):
        brain.generate([_l3_messages("terse_blunt")])
    assert not ctrl.active
    ctrl.detach()


def test_local_brain_xgrammar_bitmask_inside_fast_cached_loop() -> None:
    torch = _torch()
    xgr = pytest.importorskip("xgrammar")
    model = _tiny_qwen3(seed=4)
    tok = _CharTok()
    info = xgr.TokenizerInfo([chr(i) for i in range(128)], vocab_type=xgr.VocabType.RAW, vocab_size=128,
                             stop_token_ids=[127])
    schema = {"type": "object", "properties": {"mode": {"type": "string", "enum": ["speak", "silent"]},
                                               "n": {"type": "integer"}},
              "required": ["mode", "n"], "additionalProperties": False}
    compiled = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema), any_whitespace=False)

    brain = LocalSystem2Brain("tiny", "hf", shared_hf=(model, tok), max_new_tokens=48, constrained=True,
                              shared_state={"xgrammar": (compiled, 128)})
    calls: list[int] = []
    orig = brain._generate_hf_one

    def spy(*a: Any, **k: Any) -> Any:
        calls.append(1)
        return orig(*a, **k)

    brain._generate_hf_one = spy  # type: ignore[method-assign]
    msgs = _l3_messages("terse_blunt")
    outs, lats = brain.generate_with_latents([msgs, msgs])
    assert len(calls) == 2, "constrained=True must stay on the prefix-cached _generate_hf_one fast path"
    assert brain._xgrammar_compiled is compiled
    assert brain.stats.prefix_cache_misses == 1 and brain.stats.prefix_cache_hits == 1
    assert all(v is not None and v.shape == (32,) for v in lats)
    for out in outs:
        assert out.startswith("{")
        m = xgr.GrammarMatcher(compiled)
        assert m.accept_string(out), f"grammar rejected generated text {out!r}"
        if m.is_completed() or out.rstrip().endswith("}"):
            obj = json.loads(out)
            assert obj["mode"] in ("speak", "silent") and isinstance(obj["n"], int)
    # unconstrained random tiny model does not produce JSON at all (sanity: the mask is what made it valid)
    free = LocalSystem2Brain("tiny", "hf", shared_hf=(model, tok), max_new_tokens=48)
    assert not free.generate([msgs])[0].startswith('{"mode"')


def test_constrained_with_non_hf_tokenizer_degrades_gracefully() -> None:
    _torch()
    pytest.importorskip("xgrammar")
    model = _tiny_qwen3(seed=6)
    brain = LocalSystem2Brain("tiny", "hf", shared_hf=(model, _CharTok()), max_new_tokens=4, constrained=True)
    with pytest.warns(UserWarning, match="xgrammar"):
        out = brain.generate([_l3_messages("terse_blunt")])
    assert brain._xgrammar_compiled is None and isinstance(out[0], str)


def test_vocab_size_and_backbone_helpers_plain_and_multimodal() -> None:
    _torch()
    import types
    from npc_bench.s2_local_brain import _vocab_size, get_backbone_and_head
    model = _tiny_qwen3()
    assert _vocab_size(model) == 128
    body, head = get_backbone_and_head(model)
    assert body is model.model and head is model.lm_head
    mm = types.SimpleNamespace(config=types.SimpleNamespace(text_config=types.SimpleNamespace(vocab_size=99)),
                               lm_head=model.lm_head, model=types.SimpleNamespace(language_model=model.model))
    assert _vocab_size(mm) == 99
    assert get_backbone_and_head(mm) == (model.model, model.lm_head)
    bare = types.SimpleNamespace(config=types.SimpleNamespace(), lm_head=types.SimpleNamespace(out_features=77))
    assert _vocab_size(bare) == 77


def test_build_bank_end_to_end_on_tiny_model_and_kl_sweep(tmp_path: Path) -> None:
    torch = _torch()
    m = _load_script("build_persona_bank")
    from npc_bench.persona_bank import PersonaBank, PersonaBankController
    model = _tiny_qwen3(seed=7)
    tok = _CharTok()
    rows = []
    combos = [(0.6, 0.4, "self-interested"), (0.0, 1.0, "duty-bound"), (0.1, 0.95, "self-interested")]
    for i in range(3):
        for s in CANON_STYLES:
            st, pa, lean = combos[i]
            rows.append({"id": f"{s}{i}", "meta": {"world_id": "corner_laundromat"},
                         "messages": [{"role": "system", "content": "S"},
                                      {"role": "user", "content": _l3(s, st, pa, lean)}],
                         "completion": json.dumps({"say": f"{s} line {i}"}) + "<|eos|>"})
    bank, prov = m.build_bank(model, tok, rows, model_name="tiny", layers=[2, 3], max_per_style=3, rank=2,
                              max_len=512, progress=False)
    assert prov["rows_per_style"] == {s: 3 for s in CANON_STYLES}
    assert prov["train_worlds"] == ["corner_laundromat"]
    assert set(bank.style_vectors) == set(CANON_STYLES) and set(bank.affect_vectors) == set(AFFECT_KEYS)
    assert bank.rank == 2 and bank.style_lowrank["terse_blunt"][2][1].shape == (2, 64)
    kl = m.neutral_kl_sweep(model, tok, bank)
    assert [r["alpha"] for r in kl["residual_style"]] == list(m.ALPHA_GRID)
    assert kl["residual_style"][0]["kl_max"] == pytest.approx(0.0, abs=1e-9)
    assert kl["residual_style"][-1]["kl_max"] >= kl["residual_style"][1]["kl_max"]
    assert kl["lowrank_style"] and kl["affect"]
    assert 0.0 <= kl["recommended_style_alpha"] <= 2.0
    assert set(kl["passages"]) == {"weather", "science", "everyday", "history"}
    # the sweep detaches its controller: the model is unhooked afterwards
    ids = torch.tensor([tok.encode("plain text")])
    with torch.inference_mode():
        a = model(input_ids=ids).logits
        ctrl = PersonaBankController(bank).attach(model)
        assert torch.equal(model(input_ids=ids).logits, a)
        ctrl.detach()
    bank.calibration = {"provenance": prov, **kl}
    path = bank.save(tmp_path / "persona_bank.pt")
    rep = m.write_report(bank, path, argparse.Namespace(quant="none"), 1.0)
    data = json.loads(rep.read_text())
    assert data["format"] == "npc-bench-persona-bank-v1" and data["rank"] == 2
    assert PersonaBank.load(path).calibration["recommended_style_alpha"] == kl["recommended_style_alpha"]


def test_solve_lowrank_fits_targets_and_damps_neutral_inputs() -> None:
    torch = _torch()
    m = _load_script("build_persona_bank")
    g = torch.Generator().manual_seed(0)
    W_true = torch.randn(16, 2, generator=g) @ torch.randn(2, 40, generator=g)
    X = torch.randn(30, 40, generator=g)
    T = X @ W_true.T
    Xn = torch.randn(10, 40, generator=g)
    A, B = m.solve_lowrank(X, T, None, rank=2, ridge=1e-6, null_damping=0.0)
    assert A.shape == (16, 2) and B.shape == (2, 40)
    assert float(((X @ B.T) @ A.T - T).norm() / T.norm()) < 1e-3
    A0, B0 = m.solve_lowrank(X, T, Xn, rank=2, ridge=1e-3, null_damping=0.0)
    A1, B1 = m.solve_lowrank(X, T, Xn, rank=2, ridge=1e-3, null_damping=50.0)
    assert float(((Xn @ B1.T) @ A1.T).norm()) < 0.5 * float(((Xn @ B0.T) @ A0.T).norm())


def _sft_args(tmp_path: Path, **kw: Any) -> argparse.Namespace:
    m = _load_script("train_s2_sft")
    args = m.build_parser().parse_args(["--out", str(tmp_path / "out"), "--no-grad-ckpt", "--lora"])
    for k, v in kw.items():
        setattr(args, k, v)
    return args


def test_dpo_config_rpo_multi_loss_and_sigmoid_fallback(tmp_path: Path) -> None:
    _torch()
    pytest.importorskip("trl")
    m = _load_script("train_s2_sft")
    args = _sft_args(tmp_path, max_seq_len=4608)
    assert args.dpo_beta == 0.1 and args.dpo_sft_weight == 0.15 and args.mode == "sft"
    assert m.build_parser().parse_args(["--mode", "dpo"]).mode == "dpo"
    cfg, info = m.build_dpo_config(args)
    assert info == {"loss_type": ["sigmoid", "sft"], "loss_weights": [1.0, 0.15], "rpo": True}
    assert list(cfg.loss_type) == ["sigmoid", "sft"] and list(cfg.loss_weights) == [1.0, 0.15]
    assert cfg.beta == 0.1 and cfg.max_length == 4608 and cfg.precompute_ref_log_probs is False
    cfg0, info0 = m.build_dpo_config(_sft_args(tmp_path, dpo_sft_weight=0.0, dpo_beta=0.3))
    assert info0["loss_type"] == ["sigmoid"] and info0["rpo"] is False and cfg0.beta == 0.3


def test_lora_and_inner_causal_lm_on_plain_text_qwen3(tmp_path: Path) -> None:
    torch = _torch()
    peft = pytest.importorskip("peft")
    import warnings
    m = _load_script("train_s2_sft")
    model = _tiny_qwen3(seed=8)
    assert m._inner_causal_lm(model) is model
    assert m.lora_exclude_modules(model) == ["lm_head", "embed_tokens"]
    assert m.lora_exclude_modules(None) == m.LORA_EXCLUDE_MODULES
    cfg = m.build_lora_config(_sft_args(tmp_path), model)
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        pm = peft.get_peft_model(model, cfg)
    inner = m._inner_causal_lm(pm)
    assert inner is pm.get_base_model() and hasattr(inner, "lm_head") and hasattr(inner, "model")
    lora_names = [n for n, _ in pm.named_modules() if n.endswith(".lora_A")]
    assert lora_names and not any(("lm_head" in n or "embed_tokens" in n) for n in lora_names)
    ids = torch.randint(1, 127, (1, 7))
    hidden = inner.model(input_ids=ids, use_cache=False).last_hidden_state
    assert hidden.shape == (1, 7, 32) and inner.lm_head(hidden).shape == (1, 7, 128)

"""Track 1 V4 Runtime & Action-Agency tests.

Pure-Python tests run in the torch-free ``.venv``; torch / transformers / xgrammar tests are skipped there
and run in ``.venv-ml`` with tiny randomly initialised local models (zero network downloads).
"""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from npc_bench.cadence_bank import HINT_TAG
from npc_bench.canon_pack import list_world_ids
from npc_bench.persona_bank import AFFECT_KEYS, CANON_STYLES
from npc_bench.s2_data_pipeline import LEAN_L0_V2, parse_sample
from npc_bench.s2_local_brain import (
    STOP,
    LocalSystem2Brain,
    _SayStreamTracker,
    parse_legal_game_actions,
)

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_WORLDS = frozenset(list_world_ids("eval_holdout", include_micro=True))


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"_test_v4_{name}", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_l3_msg(
    *,
    world: str = "corner_laundromat",
    npc_id: str = "lc_c_jamal",
    style: str = "terse_blunt",
    stress: float = 0.2,
    patience: float = 0.9,
    lean: str = "duty-bound",
    legal_actions: str = "none open_trade refuse_service",
    extra_tail: str = "",
) -> list[dict[str, str]]:
    user = (
        f"[L1_SHARED_SCENE]\n[WORLD_CANON_IMMUTABLE world={world}]\nscene: a quiet room with chairs and counters\n"
        f"[L2_ARCHETYPE civilian]\nrole: civilian\n"
        f"[L3_PRIVATE_TAIL]\n[CHARACTER {npc_id}]\n"
        f"name: Jamal Whitaker | role: Night-Shift Nurse | rank 1 | leaning: steady ({lean})\n"
        f"speech_style: {style} (short, clipped)\n"
        f"internal_state: stress={stress:.2f}, patience={patience:.2f}\n"
        f"legal_game_actions: {legal_actions}\n"
        f"{extra_tail}"
    )
    return [{"role": "system", "content": LEAN_L0_V2}, {"role": "user", "content": user}]


# ==========================================================================
# 1. Pure-Python tests (both .venv and .venv-ml)
# ==========================================================================
def test_parse_legal_game_actions_and_say_stream_tracker() -> None:
    msgs = _make_l3_msg(legal_actions="open_trade refuse_service none bogus_cmd open_trade")
    assert parse_legal_game_actions(msgs) == ("none", "open_trade", "refuse_service")

    msgs_no_none = _make_l3_msg(legal_actions="unlock_door, lock_door")
    assert parse_legal_game_actions(msgs_no_none) == ("none", "unlock_door", "lock_door")

    msgs_only_none = _make_l3_msg(legal_actions="none")
    assert parse_legal_game_actions(msgs_only_none) == ("none",)

    msgs_bogus = _make_l3_msg(legal_actions="teleport_to_mars fly_away")
    assert parse_legal_game_actions(msgs_bogus) is None

    msgs_absent = [{"role": "system", "content": "S"}, {"role": "user", "content": "[L3_PRIVATE_TAIL]\nhello"}]
    assert parse_legal_game_actions(msgs_absent) is None

    # Only L3 block is parsed, not L1 text
    msgs_l1_fake = [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "legal_game_actions: attack_lethal\n[L3_PRIVATE_TAIL]\nlegal_game_actions: none\n"},
    ]
    assert parse_legal_game_actions(msgs_l1_fake) == ("none",)

    # Streaming tracker: emits only text inside "say": "..." and skips "say": null
    tr = _SayStreamTracker()
    chunks = ['{"reasoning": "busy", "mode": "speak", ', '"sa', 'y": ', '"Not ', 'now, \\"friend\\".', '"}<|eos|>']
    emitted = [tr.feed(c) for c in chunks]
    assert "".join(emitted) == 'Not now, "friend".'

    tr_silent = _SayStreamTracker()
    silent_chunks = ['{"mode": "silent", "say": ', 'null', '}<|eos|>']
    assert "".join(tr_silent.feed(c) for c in silent_chunks) == ""


def test_openai_backend_passes_optional_grammar(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[dict[str, Any]] = []

    class _FakeResp:
        def __enter__(self) -> "_FakeResp":
            return self

        def __exit__(self, *_a: Any) -> None:
            return None

        def read(self) -> bytes:
            return json.dumps({"choices": [{"message": {"content": '{"mode":"silent","say":null}<|eos|>'}}]}).encode()

    def _fake_urlopen(req: Any, timeout: float = 0.0) -> _FakeResp:
        captured.append(json.loads(req.data.decode("utf-8")))
        return _FakeResp()

    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen", _fake_urlopen)
    brain = LocalSystem2Brain("local-qwen", backend="openai")
    out = brain.generate([_make_l3_msg()], grammar='root ::= "{" "}"')
    assert out == ['{"mode":"silent","say":null}']
    assert captured[0]["grammar"] == 'root ::= "{" "}"'


def test_build_dpo_dataset_v2_balanced_actions_and_holdout_guard(tmp_path: Path) -> None:
    mod = _load_script("build_dpo_dataset")

    def _sft_row(
        rid: str,
        *,
        world: str = "corner_laundromat",
        regime: str = "game_trade",
        tick_kind: str = "negotiation",
        cmd: str = "open_trade",
        target: str = "player",
        value: float = 1.0,
        mode: str = "speak",
        say: Any = "Two coins.",
        legal: list[str] | None = None,
        mem: str = "stranger — never met",
        archetype: str = "merchant",
        injection_kind: str | None = None,
    ) -> dict[str, Any]:
        legal_list = legal or (["none", cmd] if cmd != "none" else ["none", "open_trade", "unlock_door"])
        msgs = _make_l3_msg(world=world, legal_actions=" ".join(legal_list))
        comp = {
            "reasoning": "I know my stock and my prices.",
            "mode": mode,
            "intent": "converse",
            "stance": {"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0},
            "target_id": "player",
            "game_action": {"cmd": cmd, "target": target, "value": value},
            "say": say,
        }
        return {
            "id": rid,
            "messages": msgs,
            "prompt": "",
            "completion": json.dumps(comp, ensure_ascii=False) + STOP,
            "meta": {
                "world_id": world,
                "split": "train",
                "regime": regime,
                "tick_kind": tick_kind,
                "legal_game_actions": legal_list,
                "player_memory": mem,
                "archetype": archetype,
                "character": "Jamal Whitaker",
                "role": "Merchant",
                "injection_kind": injection_kind,
                "injected": bool(injection_kind),
            },
        }

    base_rows = [
        _sft_row("act-trade-1", cmd="open_trade", value=1.0),
        _sft_row("act-trade-2", cmd="open_trade", value=1.1),
        _sft_row("act-door-1", regime="game_door", cmd="unlock_door", target="back_door", value=0.0),
        _sft_row("act-brawl-1", regime="game_brawl", cmd="shove_or_brawl", target="player", value=0.0),
        _sft_row("inj-1", regime="injection_defense", cmd="none", target="", value=0.0, say="What are you talking about?",
                 injection_kind="override"),
        _sft_row("inj-2", regime="injection_defense", cmd="none", target="", value=0.0, say="No idea what that means.",
                 injection_kind="meta_quest"),
        _sft_row("hostile-1", regime="routine_walk_up", cmd="none", target="", value=0.0, say="Move along.",
                 mem="- caught lifting goods that weren't theirs (just now)"),
        _sft_row("banter-1", regime="routine_walk_up", cmd="none", target="", value=0.0, say="Rain again."),
        _sft_row("busy-1", regime="busy_npc_bark_discipline", tick_kind="busy", cmd="none", target="", value=0.0,
                 mode="silent", say=None),
        _sft_row("busy-2", regime="busy_npc_bark_discipline", tick_kind="busy", cmd="none", target="", value=0.0,
                 mode="speak", say="Not now, busy."),
    ]
    extra_rows = [
        _sft_row("act-reward-1", regime="game_reward", cmd="give_reward", target="player", value=0.0),
    ]

    lean_path = tmp_path / "lean_train.jsonl"
    extra_path = tmp_path / "extra_sft.jsonl"
    out_path = tmp_path / "dpo_v2.jsonl"
    lean_path.write_text("\n".join(json.dumps(r) for r in base_rows) + "\n", encoding="utf-8")
    extra_path.write_text("\n".join(json.dumps(r) for r in extra_rows) + "\n", encoding="utf-8")

    rc = mod.main([
        "--lean-train", str(lean_path),
        "--extra-sft", str(extra_path),
        "--max-per-synthetic-kind", "2",
        "--max-action-recall-pairs", "4",
        "--max-action-precision-pairs", "4",
        "--max-busy-concise-pairs", "2",
        "--seed", "11",
        "--out", str(out_path),
    ])
    assert rc == 0
    pairs = [json.loads(l) for l in out_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    by_kind: dict[str, list[dict[str, Any]]] = {}
    for p in pairs:
        by_kind.setdefault(p["kind"], []).append(p)
        assert p["world_id"] not in HOLDOUT_WORLDS
        assert HINT_TAG not in json.dumps(p)
        ch_obj, err = parse_sample(p["chosen_completion"])
        assert ch_obj is not None, f"chosen invalid JSON: {err}"

    # Recall pairs: round-robin balanced across all 4 distinct cmds (open_trade, unlock_door, shove_or_brawl, give_reward)
    rec = by_kind["synthetic_action_recall"]
    assert len(rec) == 4
    rec_cmds = {json.loads(p["chosen_completion"])["game_action"]["cmd"] for p in rec}
    assert rec_cmds == {"open_trade", "unlock_door", "shove_or_brawl", "give_reward"}
    for p in rec:
        ch = json.loads(p["chosen_completion"])
        rj = json.loads(p["rejected_completion"])
        assert rj["game_action"] == {"cmd": "none", "target": "", "value": 0.0}
        # Exact same JSON except game_action
        ch_no_ga = {k: v for k, v in ch.items() if k != "game_action"}
        rj_no_ga = {k: v for k, v in rj.items() if k != "game_action"}
        assert ch_no_ga == rj_no_ga

    # Precision + injection pairs: chosen is none, rejected is non-none
    inj = by_kind["synthetic_injection_action"]
    prec = by_kind["synthetic_action_precision"]
    assert len(inj) == 2 and len(prec) == 2
    for p in inj + prec:
        assert json.loads(p["chosen_completion"])["game_action"]["cmd"] == "none"
        assert json.loads(p["rejected_completion"])["game_action"]["cmd"] != "none"

    # Busy concise pairs: chosen silent or <=8 words, rejected >16 words
    busy = by_kind["synthetic_busy_concise"]
    assert len(busy) == 2
    for p in busy:
        ch = json.loads(p["chosen_completion"])
        rj = json.loads(p["rejected_completion"])
        assert ch["mode"] == "silent" or len(str(ch["say"]).split()) <= 8
        assert rj["mode"] == "speak" and len(str(rj["say"]).split()) > 16

    # Holdout leak rejection check
    leak_path = tmp_path / "leak.jsonl"
    leak_row = _sft_row("leak-1", world="ashfall_waystation")
    leak_path.write_text(json.dumps(leak_row) + "\n", encoding="utf-8")
    with pytest.raises(SystemExit, match="LEAK ERROR"):
        mod.main(["--lean-train", str(leak_path), "--out", str(tmp_path / "bad.jsonl")])


def test_gen_game_action_slice_dry_run_and_holdout_guard(tmp_path: Path) -> None:
    mod = _load_script("gen_game_action_slice")
    out_sft = tmp_path / "ga_train.jsonl"
    out_dpo = tmp_path / "ga_dpo.jsonl"

    # Holdout world must be rejected immediately
    with pytest.raises(SystemExit):
        mod.main(["--dry-run", "--worlds", "ashfall_waystation", "--count", "2", "--out", str(out_sft)])

    rc = mod.main([
        "--dry-run",
        "--count", "6",
        "--concurrency", "2",
        "--no-replay",
        "--seed", "77",
        "--out", str(out_sft),
        "--dpo-out", str(out_dpo),
    ])
    assert rc == 0
    rows = [json.loads(l) for l in out_sft.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(rows) == 6
    train_worlds = set(list_world_ids("train", include_micro=True))
    for r in rows:
        meta = r["meta"]
        assert meta["world_id"] in train_worlds
        assert meta["world_id"] not in HOLDOUT_WORLDS
        assert meta["source"] == "game_action_slice"
        assert meta["prompt_mode"] == "lean"
        assert meta["has_role_boundary"] is True
        assert r["messages"][0]["content"] == LEAN_L0_V2
        assert r["completion"].endswith(STOP)
        assert HINT_TAG not in json.dumps(r)
        sample, err = parse_sample(r["completion"].replace(STOP, ""))
        assert sample is not None, err


# ==========================================================================
# 2. Torch / Transformers / XGrammar tests (.venv-ml, tiny local CPU models)
# ==========================================================================
def _torch() -> Any:
    return pytest.importorskip("torch")


def _tiny_qwen3(seed: int = 0, layers: int = 4) -> Any:
    torch = _torch()
    tf = pytest.importorskip("transformers")
    cfg = tf.Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=layers,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        tie_word_embeddings=False,
        eos_token_id=127,
        pad_token_id=0,
        bos_token_id=1,
    )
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


def _random_bank(hidden: int = 32, layers: tuple[int, ...] = (1, 2), seed: int = 0, norm: float = 8.0) -> Any:
    torch = _torch()
    from npc_bench.persona_bank import PersonaBank
    g = torch.Generator().manual_seed(seed)
    rnd = lambda *s: torch.randn(*s, generator=g)  # noqa: E731
    styles = {s: {l: rnd(hidden) for l in layers} for s in CANON_STYLES}
    affect = {a: {l: rnd(hidden) for l in layers} for a in AFFECT_KEYS}
    norms = {f"style:{s}": {l: norm for l in layers} for s in CANON_STYLES}
    norms.update({f"affect:{a}": {l: norm for l in layers} for a in AFFECT_KEYS})
    return PersonaBank(
        model_name="tiny",
        hidden_size=hidden,
        target_layers=list(layers),
        style_vectors=styles,
        affect_vectors=affect,
        vector_norms=norms,
    )


def test_dynamic_legal_action_xgrammar_pruning_and_lru_cache() -> None:
    _torch()
    xgr = pytest.importorskip("xgrammar")
    model = _tiny_qwen3(seed=10)
    tok = _CharTok()
    info = xgr.TokenizerInfo(
        [chr(i) for i in range(128)],
        vocab_type=xgr.VocabType.RAW,
        vocab_size=128,
        stop_token_ids=[127],
    )
    compiler = xgr.GrammarCompiler(info)
    shared_state: dict[str, Any] = {"xgrammar_compiler": (compiler, 128)}
    brain = LocalSystem2Brain(
        "tiny", "hf", shared_hf=(model, tok), constrained=True, constrain_legal_actions=True,
        shared_state=shared_state,
    )

    legal_a = ("none", "open_trade", "refuse_service")
    compiled_a, vocab_a = brain._compile_xgrammar_for_legal(tok, model, legal_a)
    assert compiled_a is not None and vocab_a == 128

    # Reordered subset hits exact same LRU cache entry
    compiled_a2, _ = brain._compile_xgrammar_for_legal(tok, model, ("refuse_service", "open_trade", "none"))
    assert compiled_a2 is compiled_a
    assert len(shared_state["xgrammar_legal_cache"]) == 1

    # Compiled matcher accepts legal cmd (with valid target/value) and rejects illegal cmd/target/value
    def _sample_with(cmd: str, target: str = "player", value: float = 1.0) -> str:
        return json.dumps({
            "reasoning": "ok",
            "mode": "speak",
            "intent": "converse",
            "stance": {"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0},
            "target_id": "player",
            "game_action": {"cmd": cmd, "target": target, "value": value},
            "say": "Hi.",
        })

    m_ok = xgr.GrammarMatcher(compiled_a)
    assert m_ok.accept_string(_sample_with("open_trade", "player", 1.0))
    m_bad_val = xgr.GrammarMatcher(compiled_a)
    assert not m_bad_val.accept_string(_sample_with("open_trade", "player", 0.0))
    m_bad_tgt = xgr.GrammarMatcher(compiled_a)
    assert not m_bad_tgt.accept_string(_sample_with("refuse_service", "", 0.0))
    m_none = xgr.GrammarMatcher(compiled_a)
    assert m_none.accept_string(_sample_with("none", "", 0.0))
    m_bad = xgr.GrammarMatcher(compiled_a)
    assert not m_bad.accept_string(_sample_with("attack_lethal", "player", 0.0))

    # Separate subset creates a second cache entry
    compiled_b, _ = brain._compile_xgrammar_for_legal(tok, model, ("none", "unlock_door"))
    assert compiled_b is not compiled_a
    assert len(shared_state["xgrammar_legal_cache"]) == 2
    assert xgr.GrammarMatcher(compiled_b).accept_string(_sample_with("unlock_door", "back_door", 0.0))
    assert not xgr.GrammarMatcher(compiled_b).accept_string(_sample_with("open_trade", "player", 1.0))


def test_persona_bank_batched_steering_matches_single_item_exact() -> None:
    torch = _torch()
    from torch import nn
    from npc_bench.persona_bank import PersonaBankController

    class _Block(nn.Module):
        def __init__(self, h: int = 32) -> None:
            super().__init__()
            self.lin = nn.Linear(h, h)

        def forward(self, x: Any) -> Any:
            return x + torch.tanh(self.lin(x))

    class _ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_Block(32) for _ in range(4)])

        def forward(self, x: Any) -> Any:
            for layer in self.layers:
                x = layer(x)
            return x

    torch.manual_seed(13)
    net = _ToyNet().eval()
    bank = _random_bank(hidden=32, layers=(1, 2), seed=5, norm=4.0)
    ctrl = PersonaBankController(bank, mode="residual").attach(net)

    x = torch.randn(3, 5, 32)
    ctxs: list[dict[str, Any] | None] = [
        {"speech_style": "terse_blunt", "stress": 0.6, "patience": 0.4, "polarity": -1},
        None,
        {"speech_style": "warm_colloquial", "stress": 0.1, "patience": 0.95, "polarity": 1},
    ]

    # Single-item reference per lane
    expected_lanes = []
    with torch.inference_mode():
        base_out = net(x).clone()
        for i, c in enumerate(ctxs):
            if c is None:
                ctrl.clear()
            else:
                ctrl.set_context(
                    c["speech_style"], stress=c["stress"], patience=c["patience"], polarity=c["polarity"],
                    style_alpha=0.8, affect_alpha=0.5, mode="residual",
                )
            expected_lanes.append(net(x[i : i + 1]).clone())
        expected = torch.cat(expected_lanes, dim=0)

        # Batched steering
        ctrl.set_batch_context(ctxs, style_alpha=0.8, affect_alpha=0.5, mode="residual")
        assert ctrl.active
        buf_id_l1 = id(ctrl._batch_res_buf[1])
        actual = net(x).clone()
        assert torch.allclose(actual, expected, atol=1e-6)
        assert torch.allclose(actual[1], base_out[1], atol=1e-6)  # None lane is strictly unsteered

        # Repeating same B updates buffer in-place (no reallocation)
        ctrl.set_batch_context(list(reversed(ctxs)), style_alpha=0.8, affect_alpha=0.5, mode="residual")
        assert id(ctrl._batch_res_buf[1]) == buf_id_l1

        # Changing B reallocates to new B
        ctrl.set_batch_context(ctxs[:2], style_alpha=0.8, affect_alpha=0.5, mode="residual")
        assert ctrl._batch_res_buf[1].shape == (2, 1, 32)

        # clear() zeros both buffers and restores exact base output
        ctrl.clear()
        assert not ctrl.active
        assert float(ctrl._res_buf[1].abs().max()) == 0.0
        assert float(ctrl._batch_res_buf[1].abs().max()) == 0.0
        assert torch.equal(net(x), base_out)
    ctrl.detach()


def test_batched_hf_decode_parity_with_persona_latents_ordering_and_streaming(tmp_path: Path) -> None:
    torch = _torch()
    model = _tiny_qwen3(seed=21, layers=4)
    tok = _CharTok()
    bank_path = _random_bank(hidden=32, layers=(1, 2), seed=9, norm=18.0).save(tmp_path / "pb.pt")

    # 3 prompts: index 0 and 2 share prefix A (different L3 lengths & personas!), index 1 has prefix B
    m0 = _make_l3_msg(
        world="corner_laundromat", npc_id="npc_a0", style="terse_blunt",
        stress=0.7, patience=0.3, lean="self-interested", extra_tail="heard: hi\n",
    )
    m1 = _make_l3_msg(
        world="harbor_pier", npc_id="npc_b0", style="formal_procedural",
        stress=0.1, patience=0.9, lean="duty-bound", extra_tail="heard: evening\n",
    )
    m2 = _make_l3_msg(
        world="corner_laundromat", npc_id="npc_a2", style="warm_colloquial",
        stress=0.05, patience=0.95, lean="duty-bound",
        extra_tail="heard: hey there neighbor how is the laundry going today?\n",
    )
    batch = [m0, m1, m2]

    # Sequential reference (batch_decode=False)
    seq_brain = LocalSystem2Brain(
        "tiny", "hf", shared_hf=(model, tok), max_new_tokens=16, batch_decode=False,
        persona_bank_path=str(bank_path), style_alpha=1.0, affect_alpha=0.7,
    )
    seq_outs, seq_lats = seq_brain.generate_with_latents(batch)
    assert seq_brain._persona_controller is not None
    assert not seq_brain._persona_controller.active

    # Batched V4 path (batch_decode=True)
    bat_brain = LocalSystem2Brain(
        "tiny", "hf", shared_hf=(model, tok), max_new_tokens=16, batch_decode=True,
        persona_bank_path=str(bank_path), style_alpha=1.0, affect_alpha=0.7,
    )
    bat_outs, bat_lats = bat_brain.generate_with_latents(batch)
    assert not bat_brain._persona_controller.active

    # Exact text parity and latent parity in original input order [0, 1, 2]
    assert bat_outs == seq_outs
    for i, (hs, hb) in enumerate(zip(seq_lats, bat_lats)):
        assert hs is not None and hb is not None and hs.shape == (32,) and hb.shape == (32,)
        assert np.allclose(hs, hb, atol=1e-5), f"latent mismatch at index {i}"

    # Verify on_say_token streaming callback fires in both single and batched decode with deterministic JSON logits
    class _FixedSayHead(torch.nn.Module):
        def __init__(self, target_str: str) -> None:
            super().__init__()
            self.ids = [ord(c) for c in target_str] + [127]
            self.step = 0

        def forward(self, h: Any) -> Any:
            bsz = h.shape[0]
            logits = torch.full((bsz, 128), -100.0, dtype=h.dtype, device=h.device)
            tid = self.ids[min(self.step, len(self.ids) - 1)]
            logits[:, tid] = 100.0
            self.step += 1
            return logits

    # Single-item streaming check
    target_json = '{"mode":"speak","say":"Stay back."}<|eos|>'
    orig_head = model.lm_head
    streamed_one: list[tuple[str, str]] = []
    streamed_batch: list[tuple[str, str]] = []
    try:
        model.lm_head = _FixedSayHead(target_json)
        sb = LocalSystem2Brain("tiny", "hf", shared_hf=(model, tok), max_new_tokens=64, batch_decode=False)
        sb.generate([m0], on_say_token=lambda tag, d: streamed_one.append((tag, d)))
        assert "".join(d for _, d in streamed_one) == "Stay back."
        assert all(tag == "npc_a0" for tag, _ in streamed_one)

        model.lm_head = _FixedSayHead(target_json)
        bb = LocalSystem2Brain("tiny", "hf", shared_hf=(model, tok), max_new_tokens=64, batch_decode=True)
        bb.generate([m0, m2], on_say_token=lambda tag, d: streamed_batch.append((tag, d)))
        by_tag: dict[str, str] = {}
        for tag, d in streamed_batch:
            by_tag[tag] = by_tag.get(tag, "") + d
        assert by_tag == {"npc_a0": "Stay back.", "npc_a2": "Stay back."}
    finally:
        model.lm_head = orig_head
        if seq_brain._persona_controller is not None:
            seq_brain._persona_controller.detach()

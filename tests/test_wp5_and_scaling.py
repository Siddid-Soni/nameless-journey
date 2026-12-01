"""WP5 sprint: concurrent generation, open LLM-as-player rollouts, live sandbox, latent FiLM bridge."""
from __future__ import annotations

import importlib.util
import json
import sys
import threading
from collections import defaultdict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

from npc_bench.cadence_bank import HINT_TAG
from npc_bench.canon_pack import list_world_ids
from npc_bench.open_play import OpenDialogueSession, parse_player_input, player_move_from_json
from npc_bench.s2_data_pipeline import (
    GAME_CYCLE, RARE_ACTION_REGIMES, OpenAICompatibleTeacher, RowSink, game_cycle_for, routine_cycle_for,
    run_pipeline,
)

ROOT = Path(__file__).resolve().parents[1]
HAS_TORCH = importlib.util.find_spec("torch") is not None


def _script(name: str):
    spec = importlib.util.spec_from_file_location(f"_wp5_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


# --------------------------------------------------------------------------
# local OpenAI-compatible stub
# --------------------------------------------------------------------------
class _Stub:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.sessions: dict[str, int] = defaultdict(int)
        self.requests = 0

    @staticmethod
    def answer(messages: list[dict]) -> str:
        """A plain, valid silent decision bound to the first listed affordance."""
        state: dict = {}
        for line in reversed(messages[-1]["content"].splitlines()):
            if line.startswith("{") and '"affordances"' in line:
                state = json.loads(line)
                break
        affs = state.get("affordances") or [{"action_type": "hold_position", "target_id": None}]
        pick = next((a for a in affs if a["action_type"] in ("hold_position", "observe", "look_around")), affs[0])
        return json.dumps({"reasoning": "I keep an eye on things and stay put.", "mode": "silent",
                           "intent": pick["action_type"], "stance": {"fear": 0.1, "trust": 0.5, "urgency": 0.1,
                                                                     "aggression": 0.1},
                           "target_id": pick["target_id"], "game_action": {"cmd": "none", "target": "", "value": 0.0},
                           "say": None})

    def serve(self):
        stub = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):  # noqa: D401 - silence
                pass

            def do_POST(self):  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                sid = self.headers.get("x-opencode-session", "")
                with stub.lock:
                    stub.sessions[sid] += 1
                    stub.requests += 1
                n = int(body.get("n", 1))
                choices = [{"index": i, "message": {"role": "assistant", "content": stub.answer(body["messages"])},
                            "finish_reason": "stop"} for i in range(n)]
                data = json.dumps({"choices": choices}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

        srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return srv


@pytest.fixture()
def stub_server():
    stub = _Stub()
    srv = stub.serve()
    yield stub, f"http://127.0.0.1:{srv.server_address[1]}"
    srv.shutdown()


def _rows(path: Path) -> list[dict]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


def _concurrent_run(url: str, out: Path, target: int, resume: bool, passes: int = 1
                    ) -> tuple[OpenAICompatibleTeacher, list[dict]]:
    """Mirrors the CLI: one pass, or (``--resume``) up to ``passes`` passes with the CLI's seed schedule."""
    teacher = OpenAICompatibleTeacher(url, "stub-model", api_key="x", opencode_session=True, retries=0)
    sink = RowSink(out, resume=resume, target=target)
    try:
        for k in range(passes):
            if sink.done:
                break
            run_pipeline(teacher, per_regime=1, candidates=1, seed=3 + 7919 * k,
                         worlds=list(list_world_ids("train"))[:3], chains=2, replay=False, sink=sink,
                         concurrency=4, quiet_share=0.3, max_quiet=4)
    finally:
        sink.close()
    return teacher, _rows(out)


def test_concurrency4_threadsafe_jsonl_chains_and_resume(stub_server, tmp_path):
    stub, url = stub_server
    out = tmp_path / "c4.jsonl"
    teacher, rows = _concurrent_run(url, out, target=10_000, resume=False)
    assert rows, "stub produced no accepted rows"
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids)), "duplicate snapshot ids under concurrency"
    full = len(rows)
    # chains: strictly sequential turn order within a chain_id, and one x-opencode-session per chain
    chains: dict[str, list[int]] = defaultdict(list)
    for r in rows:
        if r.get("chain_id") and r["id"].startswith(r["chain_id"] + "-t"):
            chains[r["chain_id"]].append(int(r["turn_index"]))
    assert chains, "no multi-turn chain rows were generated"
    for cid, turns in chains.items():
        assert turns == sorted(turns), f"chain {cid} turns written out of order: {turns}"
        sid = teacher._sessions[cid]
        assert stub.sessions[sid] >= len(turns)
    assert len({teacher._sessions[c] for c in chains}) == len(chains)
    # deterministic, capped --resume: stop at half, then resume to the full count
    out2 = tmp_path / "resume.jsonl"
    half = max(2, full // 2)
    _t, part = _concurrent_run(url, out2, target=half, resume=False)
    assert len(part) == half, "concurrent sink overshot --count"
    _t, done = _concurrent_run(url, out2, target=full, resume=True, passes=6)
    ids2 = [r["id"] for r in done]
    assert len(ids2) == full and len(set(ids2)) == full
    assert [r["id"] for r in done[:half]] == [r["id"] for r in part], "resume must keep the existing rows"
    _t, again = _concurrent_run(url, out2, target=full, resume=True)
    assert [r["id"] for r in again] == ids2, "resume at target must be a no-op"


def test_oversample_rare_actions_cycles():
    base = game_cycle_for(False)
    rare = game_cycle_for(True)
    assert base == GAME_CYCLE and len(rare) > len(base)
    count = lambda cyc, pat: sum(1 for p, _ in cyc if p == pat)  # noqa: E731
    for pat in ("door", "reward", "crime", "brawl", "armed"):
        assert count(rare, pat) / len(rare) > count(base, pat) / len(base)
    assert count(rare, "door") and {v for p, v in rare if p == "door"} == {"warm", "stranger"}
    assert routine_cycle_for(True).count("agenda") == 3 and "routine_agenda" in RARE_ACTION_REGIMES


def test_gen_open_dialogues_mock_rows_format(tmp_path):
    gen = _script("gen_open_dialogues")
    fmt = _script("format_s2_sft")
    out = tmp_path / "open.jsonl"
    assert gen.main(["--mode", "mock", "--count", "12", "--concurrency", "4", "--out", str(out)]) == 0
    rows = _rows(out)
    assert len(rows) == 12 and len({r["id"] for r in rows}) == 12
    holdout = set(list_world_ids("eval_holdout", include_micro=True))
    for r in rows:
        assert HINT_TAG not in json.dumps(r)
        assert r["source"] == "open_player" and r["player_archetype"] in gen.ARCHETYPE_KEYS
        assert r["world_id"] not in holdout and r["chain_id"] and r["messages"][-1]["role"] == "assistant"
        for k in ("completion", "kv_block_sha256", "stress", "patience", "legal_game_actions", "player_memory"):
            assert k in r
    res = fmt.run([out], [], tmp_path / "sft_train.jsonl", tmp_path / "sft_eval.jsonl")
    assert res["train"]["rows"] == 12
    # resume is a no-op at target
    assert gen.main(["--mode", "mock", "--count", "12", "--resume", "--out", str(out)]) == 0
    assert len(_rows(out)) == 12


def test_open_session_state_evolves_and_parsers():
    from npc_bench.s2_data_pipeline import MockTeacher
    s = OpenDialogueSession("saltmere_wharf", seed=3, archetype="rude_impatience")
    t = MockTeacher(0)
    r0 = s.teacher_turn(t, "hello??", "none")
    assert r0.snapshot is not None and r0.accepted is not None
    r1 = s.teacher_turn(t, "move", "shove")
    assert r1.meters_after["stress"] > r0.meters_after["stress"]
    assert parse_player_input("/bribe 40 take it")[1:3] == ("bribe", 40)
    assert parse_player_input("/beat rain")[3] == ("beat", "rain")
    assert player_move_from_json('{"say": "yo", "action": "stare", "amount": 0}') == ("yo", "stare", 0)
    assert player_move_from_json("just text")[1] == "none"


def test_play_npc_scripted_session(tmp_path):
    play = _script("play_npc")
    html = tmp_path / "live.html"
    rc = play.main(["--world", "corner_laundromat", "--s2-backend", "mock", "--script-turns", "hey whats up",
                    "/memory hostile", "/bribe 30", "/beat rain", "/shove get out of my way", "/quit",
                    "--export-replay", str(html)])
    assert rc == 0 and html.exists()
    text = html.read_text(encoding="utf-8")
    assert "<canvas" in text.lower()


# --------------------------------------------------------------------------
# torch-only smoke tests
# --------------------------------------------------------------------------
@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_bridge_forward_and_qwen35_hook():
    import torch
    from torch import nn

    from npc_bench.bridge import LatentFiLMBridge, extract_intent_hidden_state, find_decoder_layers
    from npc_bench.obs_encoder import COND_DIM, INTENT_VOCAB

    b = LatentFiLMBridge(s2_dim=48, width=64)
    film, aux = b(torch.randn(5, 48), torch.rand(5, 1) * 1500)
    assert film.shape == (5, COND_DIM) and aux["intent_logits"].shape == (5, len(INTENT_VOCAB))
    assert aux["stance_pred"].shape == (5, 4) and float(aux["stance_pred"].min()) >= 0.0

    class Layer(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.lin = nn.Linear(48, 48)

        def forward(self, x):
            return (torch.tanh(self.lin(x)),)

    class TextModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = nn.Embedding(64, 48)
            self.layers = nn.ModuleList([Layer(), Layer()])

    class Inner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = TextModel()

    class Qwen35Like(nn.Module):          # model.language_model.layers, like Qwen3_5ForConditionalGeneration
        def __init__(self) -> None:
            super().__init__()
            self.model = Inner()

        def forward(self, input_ids, attention_mask=None, use_cache=False):
            x = self.model.language_model.embed_tokens(input_ids)
            for layer in self.model.language_model.layers:
                x = layer(x)[0]
            self.last = x
            return x

    m = Qwen35Like()
    assert find_decoder_layers(m)[0] == "model.language_model.layers"
    ids = torch.randint(0, 64, (2, 9))
    h = extract_intent_hidden_state(m, None, ids, [3, 7])
    assert h.dtype == torch.float32 and h.shape == (2, 48)
    assert torch.allclose(h[0], m.last[0, 3]) and torch.allclose(h[1], m.last[1, 7])
    assert not m.model.language_model.layers[-1]._forward_hooks


@pytest.mark.skipif(not HAS_TORCH, reason="torch not installed")
def test_stage3a_two_steps_and_bridged_wrapper(tmp_path):
    import torch

    from npc_bench.bridge import BridgedSystem1Wrapper, load_bridge
    from npc_bench.obs_encoder import ACTION_DIM, COND_DIM, OBS_DIM
    from npc_bench.s1_models import build_s1_model

    tb = _script("train_bridge")
    rng = np.random.default_rng(0)
    n, k, s2 = 64, 16, 32
    cond = rng.normal(size=(n, COND_DIM)).astype(np.float32)
    np.savez(tmp_path / "lat.npz", h_t=rng.normal(size=(n, s2)).astype(np.float32),
             staleness_ms=rng.uniform(0, 1500, (n, 1)).astype(np.float32),
             obs=rng.normal(size=(n, OBS_DIM)).astype(np.float32), cond=cond,
             action_chunks=rng.normal(size=(n, k, ACTION_DIM)).astype(np.float32),
             chunk_mask=np.ones((n, k), np.float32), interrupt_label=(rng.random(n) < 0.2).astype(np.float32),
             intent_idx=rng.integers(0, 21, n), stance=rng.random((n, 4)).astype(np.float32))
    s1 = build_s1_model("gru", OBS_DIM, COND_DIM, ACTION_DIM, chunk_len=k)
    before = {kk: v.clone() for kk, v in s1.state_dict().items()}
    args = tb.build_parser().parse_args(["--stage", "3a", "--s1-ckpt", "unused.pt", "--data", str(tmp_path / "lat.npz"),
                                         "--steps", "2", "--batch-size", "16", "--width", "32", "--device", "cpu",
                                         "--out", str(tmp_path / "wp5_bridge.pt"), "--log-every", "0"])
    res = tb.train(args, s1=s1)
    assert np.isfinite(res["final"]["loss"]) and res["steps"] == 2
    assert all(torch.equal(before[kk], v) for kk, v in s1.state_dict().items()), "stage 3a must freeze System 1"
    bridge, payload = load_bridge(tmp_path / "wp5_bridge.pt")
    assert payload["stage"] == "3a" and payload["extra"]["s2_dim"] == s2 and bridge.s2_dim == s2

    # live wrapper inside the engine: push h_t for the focal NPC and step physics
    wrapper_holder = {}

    def factory(seed):
        wrapper_holder["w"] = BridgedSystem1Wrapper(s1, bridge=bridge, seed=seed)
        return wrapper_holder["w"]

    sess = OpenDialogueSession("saltmere_wharf", seed=1, s1_factory=factory)
    w = wrapper_holder["w"]
    w.push_latent(sess.focal, torch.randn(s2), sess.h.world.tick)
    sess.h.run(10)
    assert w.blend_log and 0.0 < w.blend_log[-1]["alpha"] <= 1.0
    alphas = [e["alpha"] for e in w.blend_log]
    assert alphas[1] > alphas[0], "blend weight should ramp in smoothly"


def test_parallel_snapshot_sampling_matches_serial() -> None:
    """--sample-workers: process-pool sampling yields exactly the serial snapshot list (ids, order, prompts)."""
    import dataclasses
    from npc_bench.canon_pack import list_world_ids
    from npc_bench.s2_data_pipeline import sample_snapshots
    kw = dict(per_regime=2, seed=3, regimes=["silent_grudge_50_turns", "busy_npc_bark_discipline"],
              worlds=list(list_world_ids("train"))[:2], contrastive_rate=0.5, audience_pairs=1,
              routine_snapshots=2, routine_pairs=1, probe_rate=0.1, game_snapshots=2, memory_pairs=1,
              injection_rate=0.1, quiet_share=0.4, max_quiet=2)
    a = sample_snapshots(**kw, workers=1)
    b = sample_snapshots(**kw, workers=2)
    assert [s.snapshot_id for s in a] == [s.snapshot_id for s in b] and len(a) > 5
    for x, y in zip(a, b):
        assert x.messages() == y.messages()
        assert all(getattr(x, f.name) == getattr(y, f.name) for f in dataclasses.fields(x)
                   if f.name not in ("replay_state", "beliefs"))
    # replay (fork_harness deep-copies the shipped harness) must work and agree on process-shipped snapshots
    from npc_bench.s2_data_pipeline import MockTeacher, validate_s2_sample
    mock = MockTeacher(seed=0)
    for x, y in list(zip(a, b))[:6]:
        raw = mock.generate(x, 1)[0]
        rx, ry = validate_s2_sample(raw, x), validate_s2_sample(raw, y)
        assert (rx.accepted, rx.reason, rx.physical) == (ry.accepted, ry.reason, ry.physical)

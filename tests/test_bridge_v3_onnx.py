"""Bridge V3: reflex crisis-override gate, ONNX-accelerated bridged System 1, Qwen3.5-4B (s2_dim=2560) wiring.

Pure-Python tests (CLI ``--help``, torch-free core imports) run everywhere; the ML / ONNX tests skip cleanly without
``torch`` / ``onnxruntime`` and must all pass in ``.venv-ml``.
"""
from __future__ import annotations

import dataclasses
import importlib.util
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
S2_DIM_4B = 2560
REAL_S1 = ROOT / "checkpoints" / "wp3_v2" / "s1_gru_v2.pt"


# --------------------------------------------------------------------------
# pure-Python
# --------------------------------------------------------------------------
@pytest.mark.parametrize("script,flags", [
    ("collect_bridge_data", ("--prompt-mode", "--quant", "--constrained", "--persona-bank", "--style-alpha",
                             "--affect-alpha", "--persona-mode")),
    ("train_bridge", ("--export-bridged-onnx", "--stage")),
    ("eval_bridge", ("--prompt-mode", "--quant", "--constrained", "--persona-bank", "--style-alpha",
                     "--affect-alpha", "--persona-mode", "--v2-3a-onnx", "--v2-3b-onnx", "--no-crisis-override")),
    ("play_npc", ("--s1-bridged-onnx", "--bridge")),
])
def test_cli_help(script, flags):
    res = subprocess.run([sys.executable, str(ROOT / "scripts" / f"{script}.py"), "--help"], cwd=ROOT,
                         capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr
    for f in flags:
        assert f in res.stdout, f"{script} --help is missing {f}"


def test_core_modules_never_import_torch():
    code = ("import sys\n"
            "import npc_bench.interfaces, npc_bench.obs_encoder\n"
            "bad = [m for m in ('torch', 'onnxruntime') if m in sys.modules]\n"
            "assert not bad, bad\n")
    res = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert res.returncode == 0, res.stderr


# --------------------------------------------------------------------------
# helpers (torch side)
# --------------------------------------------------------------------------
def _load_script(name: str):
    spec = importlib.util.spec_from_file_location(f"_bv3_{name}", ROOT / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _s1_model():
    from npc_bench.s1_models import GRUFiLMPolicy, load_checkpoint
    if REAL_S1.exists():
        return load_checkpoint(REAL_S1)[0].eval()
    import torch
    torch.manual_seed(0)
    return GRUFiLMPolicy(111, 55, 14, 16, 192).eval()


def _nonzero_bridge(s2_dim: int = S2_DIM_4B, seed: int = 0, std: float = 0.05):
    import torch

    from npc_bench.bridge import LatentFiLMBridge
    torch.manual_seed(seed)
    b = LatentFiLMBridge(s2_dim=s2_dim, s1_hidden=192)
    with torch.no_grad():
        b.delta_head.weight.normal_(0.0, std)
        b.delta_head.bias.normal_(0.0, std)
    return b.eval()


def _market_obs(ticks: int = 30):
    from npc_bench.scenarios import MarketPanic25NPCs
    sc = MarketPanic25NPCs(seed=MarketPanic25NPCs.default_seed)
    h = sc.setup()
    h.run(ticks)
    return [h._s1_observation(h.agents[a], h.world.tick - 1) for a in sorted(h.agents)]


def _at_tick(obs, tick):
    return [dataclasses.replace(o, tick=int(tick)) for o in obs]


@pytest.fixture(scope="module")
def ml_stack(tmp_path_factory):
    pytest.importorskip("torch")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    from npc_bench.s1_models import export_bridged_gru_onnx
    model = _s1_model()
    onnx_path = export_bridged_gru_onnx(model, tmp_path_factory.mktemp("bv3") / "s1_bridged.onnx")
    return model, onnx_path


def _wrappers(model, onnx_path, bridge, **kw):
    from npc_bench.bridge import BridgedSystem1Wrapper
    meta = dict(interrupt_threshold=0.5, misc_loss="ce")
    meta.update(kw)
    w_t = BridgedSystem1Wrapper(model, bridge=bridge, seed=0, **meta)
    w_o = BridgedSystem1Wrapper(None, None, bridge=bridge, seed=0, backend="onnx", onnx_path=onnx_path, **meta)
    return w_t, w_o


# --------------------------------------------------------------------------
# 1. bridged ONNX export parity
# --------------------------------------------------------------------------
def test_bridged_export_parity_zero_and_nonzero(ml_stack):
    import onnxruntime as ort
    import torch

    from npc_bench.s1_models import BridgedGRUExportWrapper
    model, onnx_path = ml_stack
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    assert [i.name for i in sess.get_inputs()] == ["obs", "cond", "state", "film_deltas"]
    assert [o.name for o in sess.get_outputs()] == ["chunk", "beta_logit", "next_state"]
    from npc_bench.obs_encoder import EgocentricObsEncoder
    rng = np.random.default_rng(1)
    enc = EgocentricObsEncoder().encode_batch(_market_obs())  # in-distribution encoder features
    for n in (1, 7, 25):
        obs = np.ascontiguousarray(enc.obs[:n])
        cond = np.ascontiguousarray(enc.cond[:n])
        state = np.tanh(rng.normal(size=(n, 192))).astype(np.float32) * 0.5
        for deltas in (np.zeros((n, 4 * 192), np.float32), rng.normal(size=(n, 4 * 192)).astype(np.float32) * 0.1):
            with torch.no_grad():
                d_t = torch.from_numpy(deltas)
                ref = model.step(torch.from_numpy(obs), torch.from_numpy(cond), torch.from_numpy(state),
                                 film_deltas=tuple(d_t.chunk(4, dim=-1)))
                wrap = BridgedGRUExportWrapper(model)(torch.from_numpy(obs), torch.from_numpy(cond),
                                                      torch.from_numpy(state), d_t)
            got = sess.run(None, {"obs": obs, "cond": cond, "state": state, "film_deltas": deltas})
            for r, w, g in zip(ref, wrap, got):
                assert torch.equal(r, w)
                assert float(np.abs(r.numpy() - g).max()) < 1e-4
            if not deltas.any():  # zero deltas == the plain unbridged step
                with torch.no_grad():
                    plain = model.step(torch.from_numpy(obs), torch.from_numpy(cond), torch.from_numpy(state))
                for r, p in zip(ref, plain):
                    assert float((r - p).abs().max()) < 1e-6


# --------------------------------------------------------------------------
# 2. LatentFiLMBridge(s2_dim=2560) + _window_batch(s2_dim=2560)
# --------------------------------------------------------------------------
def test_bridge_2560_forward_save_load_zero_init_and_window_batch(tmp_path):
    torch = pytest.importorskip("torch")
    from npc_bench.bridge import LatentFiLMBridge, load_bridge, save_bridge
    from npc_bench.obs_encoder import ACTION_DIM, COND_DIM, OBS_DIM

    b = LatentFiLMBridge(s2_dim=S2_DIM_4B).eval()
    assert b.count_params() < 600_000
    h = torch.randn(6, S2_DIM_4B)
    st = torch.rand(6) * 1500
    align, aux = b(h, st)
    assert align.shape == (6, COND_DIM) and aux["d_gamma_in"].shape == (6, 192)
    for k in ("d_gamma_in", "d_beta_in", "d_gamma_out", "d_beta_out"):  # zero-init residual guarantee
        assert float(aux[k].detach().abs().max()) == 0.0
    nb = _nonzero_bridge()
    with torch.no_grad():
        _d, _aux = nb.forward_deltas(h, st, torch.zeros(6))
    for d in _d:  # has_latent == 0 -> exact zero
        assert float(d.abs().max()) == 0.0
    save_bridge(nb, tmp_path / "b2560.pt", stage="3a", extra={"s2_dim": S2_DIM_4B})
    lb, payload = load_bridge(tmp_path / "b2560.pt")
    assert lb.s2_dim == S2_DIM_4B and payload["config"]["s2_dim"] == S2_DIM_4B
    with torch.no_grad():
        for x, y in zip(nb.forward_deltas(h, st)[0], lb.forward_deltas(h, st)[0]):
            assert torch.equal(x, y)

    tb = _load_script("train_bridge")
    rng = np.random.default_rng(0)
    n, k, m = 40, 16, 5
    cond = rng.normal(size=(n, COND_DIM)).astype(np.float32)
    data = {"obs": rng.normal(size=(n, OBS_DIM)).astype(np.float32), "cond": cond,
            "action_chunks": rng.normal(size=(n, k, ACTION_DIM)).astype(np.float32),
            "chunk_mask": np.ones((n, k), np.float32), "interrupt_label": np.zeros(n, np.float32),
            "staleness_ms": rng.uniform(0, 1500, n).astype(np.float32),
            "h_bank": rng.normal(size=(m, S2_DIM_4B)).astype(np.float32),
            "h_idx": rng.integers(-1, m, n).astype(np.int32), "has_latent": np.ones(n, np.float32),
            "intent_idx": rng.integers(0, 21, n), "stance": rng.random((n, 4)).astype(np.float32)}
    mix = {kk: v for kk, v in data.items() if kk not in ("h_bank", "h_idx", "has_latent", "intent_idx", "stance")}
    assert tb._s2_dim_of(data) == S2_DIM_4B
    dev = torch.device("cpu")
    starts = np.array([0, 3, 10, 20])
    b_br = tb._window_batch(data, starts, 8, dev, s2_dim=S2_DIM_4B)
    b_s1 = tb._window_batch(mix, starts, 8, dev, has_latent_override=0.0, s2_dim=S2_DIM_4B)
    assert b_br["h_t"].shape == (4, 8, S2_DIM_4B) and b_s1["h_t"].shape == (4, 8, S2_DIM_4B)
    merged = {kk: torch.cat([b_br[kk], b_s1[kk]], dim=0) for kk in b_br}
    assert merged["h_t"].shape == (8, 8, S2_DIM_4B) and float(merged["has_latent"][4:].abs().max()) == 0.0
    with pytest.raises(ValueError):
        tb._window_batch(data, starts, 8, dev, s2_dim=1024)


# --------------------------------------------------------------------------
# 3. NumPy bridge parity + full ONNX vs Torch rollout parity
# --------------------------------------------------------------------------
def test_numpy_bridge_delta_parity():
    torch = pytest.importorskip("torch")
    from npc_bench.bridge import _BridgeNumpy
    b = _nonzero_bridge(std=0.2)
    bnp = _BridgeNumpy(b)
    h = torch.randn(9, S2_DIM_4B) * 2.0
    st = torch.tensor([0.0, 33.3, 100.0, 499.0, 1000.0, 1499.0, 1500.0, 3000.0, float("nan")])
    with torch.no_grad():
        z_ref = b.encode_h(h)
        d_ref = torch.cat(b.forward_deltas_from_zh(z_ref, st), dim=-1).numpy()
    z_np = bnp.encode_h(h.numpy())
    assert float(np.abs(z_np - z_ref.numpy()).max()) < 1e-5
    d_np = bnp.deltas_from_zh(z_ref.numpy(), st.numpy())
    assert d_np.dtype == np.float32 and d_np.shape == (9, 4 * 192)
    assert float(np.abs(d_np - d_ref).max()) < 1e-5
    # zero-init head -> exact zero deltas
    from npc_bench.bridge import LatentFiLMBridge
    assert not _BridgeNumpy(LatentFiLMBridge(s2_dim=S2_DIM_4B).eval()).deltas_from_zh(z_np, st.numpy()).any()


def test_onnx_vs_torch_bridged_rollout_parity(ml_stack):
    model, onnx_path = ml_stack
    bridge = _nonzero_bridge()
    w_t, w_o = _wrappers(model, onnx_path, bridge)
    base = _market_obs()
    t0 = int(base[0].tick)
    rng = np.random.default_rng(3)
    active = [o.npc_id for o in base[:8]]  # 17 remaining NPCs = Tier-2 crowd without latents
    max_diff = 0.0
    for step in range(24):
        tick = t0 + step
        if step in (0, 9):
            for j, nid in enumerate(active):
                h = rng.normal(size=S2_DIM_4B).astype(np.float32)
                rel = tick + (5 if j % 3 == 0 else 0)  # some latents wait on the bus (pending release_tick)
                w_t.push_latent(nid, h, tick, release_tick=rel)
                w_o.push_latent(nid, h, tick, release_tick=rel)
        obs = _at_tick(base, tick)
        a_t = w_t.step_batch(obs)
        a_o = w_o.step_batch(obs)
        for x, y in zip(a_t, a_o):
            max_diff = max(max_diff, abs(x.vx - y.vx), abs(x.vy - y.vy),
                           abs(np.cos(x.facing_rad) - np.cos(y.facing_rad)), abs(np.sin(x.facing_rad) - np.sin(y.facing_rad)))
            assert x.misc_action == y.misc_action
        max_diff = max(max_diff, float(np.abs(w_t._h_buf.numpy() - w_o._h_buf).max()))
    assert max_diff < 1e-3, max_diff
    assert len(w_o.latents) == len(active) and not w_o.pending_latents
    # Tier-2 rows really are exact zero; active rows non-zero
    d = w_o._compute_film_deltas_np(tuple(o.npc_id for o in base), [t0 + 24] * len(base), _at_tick(base, t0 + 24))
    assert d is not None and not d[8:].any() and np.abs(d[:8]).max() > 0.0


def test_onnx_bridged_zero_head_matches_plain_s1(ml_stack):
    """Zero-init delta_head (training step 0) -> ONNX bridged S1 == unbridged Torch S1."""
    from npc_bench.bridge import LatentFiLMBridge
    from npc_bench.s1_policy_wrapper import TorchSystem1Policy
    model, onnx_path = ml_stack
    _w_t, w_o = _wrappers(model, onnx_path, LatentFiLMBridge(s2_dim=S2_DIM_4B).eval())
    plain = TorchSystem1Policy(model, seed=0, interrupt_threshold=0.5, misc_loss="ce")
    base = _market_obs()
    for o in base[:8]:
        w_o.push_latent(o.npc_id, np.ones(S2_DIM_4B, np.float32), int(o.tick))
    for step in range(6):
        obs = _at_tick(base, int(base[0].tick) + step)
        for x, y in zip(plain.step_batch(obs), w_o.step_batch(obs)):
            assert abs(x.vx - y.vx) < 1e-4 and abs(x.vy - y.vy) < 1e-4 and x.misc_action == y.misc_action


# --------------------------------------------------------------------------
# 4. Reflex crisis-override gate
# --------------------------------------------------------------------------
def _ambush(o, tick):
    from npc_bench.types import PerceptEvent, SalienceTier, SensoryChannel
    hit = PerceptEvent(int(tick), SensoryChannel.DIRECT_VISUAL, "attacker_x", o.self_pos, 1.0,
                       {"kind": "attacked", "attacker": "attacker_x", "vector": (1.0, 0.0), "attack_tick": int(tick)})
    return dataclasses.replace(o, tick=int(tick), percepts=tuple(o.percepts) + (hit,),
                               activity=dataclasses.replace(o.activity, tier=SalienceTier.SURVIVAL))


def _survival(o, tick):
    from npc_bench.types import SalienceTier
    return dataclasses.replace(o, tick=int(tick), activity=dataclasses.replace(o.activity, tier=SalienceTier.SURVIVAL))


def test_is_crisis_reflex_obs_egocentric():
    pytest.importorskip("torch")
    from npc_bench.bridge import is_crisis_reflex_obs
    from npc_bench.mind_state import AttackBelief, HazardBelief
    o = _market_obs()[2]
    t = int(o.tick)
    assert is_crisis_reflex_obs(o) == (False, -1)
    assert is_crisis_reflex_obs(_ambush(o, t)) == (True, t)
    assert is_crisis_reflex_obs(_survival(o, t)) == (True, t)
    bel = dataclasses.replace(o.beliefs, attacked=AttackBelief("x", t - 4, (1.0, 0.0), o.self_pos))
    assert is_crisis_reflex_obs(dataclasses.replace(o, beliefs=bel)) == (True, t - 4)
    old = dataclasses.replace(o.beliefs, attacked=AttackBelief("x", t - 40, (1.0, 0.0), o.self_pos))
    assert is_crisis_reflex_obs(dataclasses.replace(o, beliefs=old))[0] is False
    near = (o.self_pos[0] + 3.0, o.self_pos[1])
    hz = {"fire": HazardBelief("fire", near, 1.0, t, t)}
    assert is_crisis_reflex_obs(dataclasses.replace(o, beliefs=dataclasses.replace(o.beliefs, hazards=hz)))[0]
    hz_c = {"fire": HazardBelief("fire", near, 1.0, t, t, contained=True)}
    assert not is_crisis_reflex_obs(dataclasses.replace(o, beliefs=dataclasses.replace(o.beliefs, hazards=hz_c)))[0]


@pytest.mark.parametrize("backend", ["torch", "onnx"])
def test_crisis_override_gate(ml_stack, backend):
    import torch
    model, onnx_path = ml_stack
    bridge = _nonzero_bridge(std=0.1)
    calm = _market_obs()[2]
    nid = calm.npc_id
    rng = np.random.default_rng(7)
    h_calm = rng.normal(size=S2_DIM_4B).astype(np.float32)
    h_fresh = rng.normal(size=S2_DIM_4B).astype(np.float32)

    def deltas_of(w, o):
        if backend == "onnx":
            d = w._compute_film_deltas_np((nid,), [int(o.tick)], [o])
            return None if d is None else d.copy()
        d = w.compute_film_deltas((nid,), [int(o.tick)], [o])
        return None if d is None else torch.cat(d, dim=-1).numpy().copy()

    def run(crisis_override: bool):
        w_t, w_o = _wrappers(model, onnx_path, bridge, crisis_override=crisis_override)
        w = w_t if backend == "torch" else w_o
        w.push_latent(nid, h_calm, 5)
        w.push_latent(nid, h_calm, 5, release_tick=17)  # stale pre-crisis latent still on the bus
        for t in range(5, 15):
            w.step_batch([dataclasses.replace(calm, tick=t)])
        assert w.latents[nid].alpha > 0.5
        o15 = _ambush(calm, 15)
        h_prev = w._h_buf.clone() if backend == "torch" else w._h_buf.copy()
        d15 = deltas_of(w, o15)
        # undo the probe's ramp bookkeeping effect by stepping with the same observation
        w.step_batch([o15])
        return w, d15, h_prev, o15

    # ---- gate ON: stale pre-crisis delta is zeroed at the ambush tick -> exactly unbridged S1 ----
    w, d15, h_prev, o15 = run(True)
    assert d15 is None, "stale pre-crisis h_t must get FiLM weight 0.0 on the ambush tick"
    assert w._crisis_onset_tick[nid] == 15 and w.crisis_log and w.crisis_log[0]["latent_tick"] == 5
    assert nid not in w.pending_latents, "stale pending latents (tick < onset) must be pruned"
    enc = w.encoder.__class__().encode_batch([o15])
    if backend == "torch":
        with torch.no_grad():
            _c, _l, h_ref = model.step(torch.from_numpy(enc.obs), torch.from_numpy(enc.cond), h_prev)
        assert float((w._h_buf - h_ref).abs().max()) < 1e-5
    else:
        with torch.no_grad():
            _c, _l, h_ref = model.step(torch.from_numpy(enc.obs), torch.from_numpy(enc.cond), torch.from_numpy(h_prev))
        assert float(np.abs(w._h_buf - h_ref.numpy()).max()) < 1e-4
    for t in range(16, 20):  # crisis persists (SURVIVAL), stale latent stays gated, never re-released at 17
        w.step_batch([_survival(calm, t)])
        assert w.latents[nid].tick == 5 and w.latents[nid].alpha == 0.0
    # fresh post-crisis h_t ramps back in smoothly from alpha = 0
    w.push_latent(nid, h_fresh, 20)
    alphas = []
    for t in range(20, 26):
        o = _survival(calm, t)
        d = deltas_of(w, o)
        assert d is not None and np.abs(d).max() > 0.0
        alphas.append(w.blend_log[-1]["alpha"])
        w.step_batch([o])
    assert alphas[0] < 0.3 and all(b > a for a, b in zip(alphas, alphas[1:])), alphas

    # ---- gate OFF: the stale calm delta keeps modulating S1 during the ambush ----
    w_off, d15_off, _h, _o = run(False)
    assert d15_off is not None and np.abs(d15_off).max() > 0.0
    assert not w_off.crisis_log


# --------------------------------------------------------------------------
# 5. 25-NPC ONNX bridged CPU latency
# --------------------------------------------------------------------------
def test_onnx_bridged_25npc_cpu_latency(ml_stack, capsys):
    import torch
    model, onnx_path = ml_stack
    torch.set_num_threads(1)
    from npc_bench.bridge import BridgedSystem1Wrapper
    pol = BridgedSystem1Wrapper(None, REAL_S1 if REAL_S1.exists() else None, bridge=_nonzero_bridge(),
                                backend="onnx", onnx_path=onnx_path, ort_threads=1, seed=0)
    base = _market_obs(60)
    assert len(base) == 25
    t0 = int(base[0].tick)
    rng = np.random.default_rng(0)
    for o in base[:8]:  # 8 active Tier-0/1 latents, 17 Tier-2 crowd NPCs
        pol.push_latent(o.npc_id, rng.normal(size=S2_DIM_4B).astype(np.float32), t0)
    frames = [_at_tick(base, t0 + i) for i in range(60)]
    for f in frames[:10]:
        pol.step_batch(f)
    ts = []
    for f in frames[10:60]:
        t = time.perf_counter()
        pol.step_batch(f)
        ts.append((time.perf_counter() - t) * 1000.0)
    ids = tuple(o.npc_id for o in base)
    bt = []
    for i in range(50):
        t = time.perf_counter()
        pol._compute_film_deltas_np(ids, [t0 + 60 + i] * 25, None)
        bt.append((time.perf_counter() - t) * 1000.0)
    med, bmed = statistics.median(ts), statistics.median(bt)
    with capsys.disabled():
        print(f"\n[bridge-v3] 25-NPC ONNX bridged frame median={med:.3f} ms p95={sorted(ts)[47]:.3f} ms "
              f"bridge_np={bmed:.4f} ms ({'s1_gru_v2.pt' if REAL_S1.exists() else 'fresh GRU'})")
    assert med < 2.0, f"median {med:.3f} ms/frame"

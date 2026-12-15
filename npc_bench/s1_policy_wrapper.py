"""WP3/WP3.5 :class:`TorchSystem1Policy`: saved System-1 checkpoints as a drop-in ``BaseSystem1Policy``.

Supports both PyTorch (``backend="torch"``) and ONNX Runtime CPU (``backend="onnx"``) execution with
preallocated NumPy buffers, contiguous batched hidden states, and an O(1) circular-buffer ACT temporal
ensemble (``w_a = exp(-m * a)`` on world-frame velocity & facing ``0:4``, unblended step-0 logits/scores
for discrete ``misc`` ``4:12``).  An upward ``[INTERRUPT]`` fires when ``sigmoid(beta_omega) > threshold``
(rising edge, then at most once per ``refractory_ticks``).

The policy only ever sees ``System1Observation`` (epistemic wall unchanged).
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:  # pragma: no cover - pure-Python env
    torch = None  # type: ignore[assignment]
    HAS_TORCH = False

from .interfaces import BaseSystem1Policy, System1Observation
from .obs_encoder import ACTION_DIM, ACTION_LAYOUT, COND_DIM, OBS_DIM, SPEED_NORM, EgocentricObsEncoder
from .types import MISC_ACTIONS, InterruptEvent, MotorAction, clamp

_VEL = ACTION_LAYOUT["velocity"]
_FACE = ACTION_LAYOUT["facing"]
_MISC = ACTION_LAYOUT["misc"]
_INT = ACTION_LAYOUT["interrupt"]
_MISC_TUPLE = tuple(MISC_ACTIONS)


def chunk_to_world(chunk: np.ndarray, headings: np.ndarray) -> np.ndarray:
    """Rotate ``(N, K, ACTION_DIM)`` heading-frame chunks into the world frame (heading 0)."""
    out = np.array(chunk, dtype=np.float64, copy=True)
    c = np.cos(headings).reshape(-1, 1)
    s = np.sin(headings).reshape(-1, 1)
    for sl in (_VEL, _FACE):
        a = chunk[:, :, sl.start].astype(np.float64)
        b = chunk[:, :, sl.start + 1].astype(np.float64)
        out[:, :, sl.start] = a * c - b * s
        out[:, :, sl.start + 1] = a * s + b * c
    return out


def _rotate_motion_to_world(chunk: np.ndarray, headings: np.ndarray, out4: np.ndarray) -> None:
    """Rotate ``chunk[:, :, 0:4]`` (velocity + facing cos/sin) into world frame in-place into ``out4``."""
    c = np.cos(headings).astype(np.float32).reshape(-1, 1)
    s = np.sin(headings).astype(np.float32).reshape(-1, 1)
    v0 = chunk[:, :, 0]
    v1 = chunk[:, :, 1]
    out4[:, :, 0] = v0 * c - v1 * s
    out4[:, :, 1] = v0 * s + v1 * c
    f0 = chunk[:, :, 2]
    f1 = chunk[:, :, 3]
    out4[:, :, 2] = f0 * c - f1 * s
    out4[:, :, 3] = f0 * s + f1 * c


class _QueueCountProxy:
    """Lightweight view exposing ``len(pol.queues[npc_id])`` (1..chunk_len) without per-tick deque overhead."""

    __slots__ = ("_policy", "_npc_id")

    def __init__(self, policy: "TorchSystem1Policy", npc_id: str) -> None:
        self._policy = policy
        self._npc_id = npc_id

    def __len__(self) -> int:
        idx = self._policy._roster_idx.get(self._npc_id)
        if idx is not None and self._policy._ens_counts is not None:
            return int(self._policy._ens_counts[idx])
        st = self._policy._ens_store.get(self._npc_id)
        return int(st[2]) if st is not None else 0


def _build_ort_session(onnx_path: str | Path, num_threads: int = 1) -> Any:
    import onnxruntime as ort
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = max(1, int(num_threads))
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


class TorchSystem1Policy(BaseSystem1Policy):
    """Batched learned System 1 (GRU / CfC / Flow-Matching) with PyTorch or ONNX Runtime backend."""

    def __init__(self, model: Any = None, checkpoint: Optional[str | Path] = None, *, seed: int = 0,
                 interrupt_threshold: Optional[float] = None, ensemble_decay: float = 0.35,
                 temporal_ensemble: bool = True, refractory_ticks: int = 15, clamp_speed: bool = True,
                 idle_deadzone: float = 0.06, misc_loss: Optional[str] = None, device: str = "cpu",
                 backend: str = "torch", onnx_path: Optional[str | Path] = None,
                 ort_session: Any = None, ort_threads: int = 1, name: Optional[str] = None) -> None:
        super().__init__()
        self.backend = str(backend).lower()
        if self.backend not in ("torch", "onnx"):
            raise ValueError(f"unsupported backend {backend!r}; choose 'torch' or 'onnx'")
        payload: dict[str, Any] = {}
        self.model: Any = None
        self.ort_session: Any = None
        self.device: Any = None

        if self.backend == "onnx":
            if checkpoint is not None and HAS_TORCH:
                payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
            if ort_session is not None:
                self.ort_session = ort_session
            elif onnx_path is not None:
                self.ort_session = _build_ort_session(onnx_path, num_threads=ort_threads)
            else:
                raise ValueError("backend='onnx' requires onnx_path or ort_session")
            in_names = [i.name for i in self.ort_session.get_inputs()]
            out_meta = self.ort_session.get_outputs()
            self._ort_in_names = in_names
            self._ort_out_names = [o.name for o in out_meta]
            self.recurrent = len(in_names) >= 3
            self._hidden_dim = int(self.ort_session.get_inputs()[2].shape[-1]) if self.recurrent else 0
            chunk_shape = out_meta[0].shape
            self.chunk_len = int(chunk_shape[1]) if isinstance(chunk_shape[1], int) else int(
                payload.get("dims", {}).get("chunk_len", 16))
            arch = str(payload.get("arch", "gru"))
            self.name = name or f"Onnx{arch.upper()}System1"
        else:
            if not HAS_TORCH:
                raise ImportError("TorchSystem1Policy(backend='torch') requires PyTorch")
            from .s1_models import load_checkpoint
            if model is None:
                if checkpoint is None:
                    raise ValueError("pass a model or a checkpoint path")
                model, payload = load_checkpoint(checkpoint, map_location=device)
            if model.obs_dim != OBS_DIM or model.cond_dim != COND_DIM or model.action_dim != ACTION_DIM:
                raise ValueError(f"checkpoint dims ({model.obs_dim}, {model.cond_dim}, {model.action_dim}) do not match "
                                 f"the encoder ({OBS_DIM}, {COND_DIM}, {ACTION_DIM})")
            self.model = model.to(device).eval()
            self.device = torch.device(device)
            self.recurrent = bool(model.recurrent)
            self._hidden_dim = int(model.hidden) if self.recurrent else 0
            self.chunk_len = int(model.chunk_len)
            self.name = name or f"Torch{model.arch.upper()}System1"

        self.seed = int(seed)
        if interrupt_threshold is None:
            th = payload.get("extra", {}).get("interrupt_threshold")
            if th is None:
                th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
            interrupt_threshold = float(th)
        self.interrupt_threshold = float(interrupt_threshold)
        if misc_loss is None:
            misc_loss = str(payload.get("extra", {}).get("misc_loss", "mse"))
        self.misc_loss = str(misc_loss)
        self.ensemble_decay = float(ensemble_decay)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.refractory_ticks = int(refractory_ticks)
        self.clamp_speed = bool(clamp_speed)
        self.idle_deadzone = float(idle_deadzone)
        self._decay_lut = np.array([math.exp(-self.ensemble_decay * a) for a in range(self.chunk_len)],
                                   dtype=np.float32)
        self._decay_lut_col = self._decay_lut.reshape(1, self.chunk_len, 1)
        self.encoder = EgocentricObsEncoder()

        # Public state dicts (preserved for test & external inspection compatibility)
        self.hidden: dict[str, Any] = {}
        self.queues: dict[str, _QueueCountProxy] = {}
        self.last_prob: dict[str, float] = {}
        self.last_fire: dict[str, int] = {}
        self.interrupt_log: list[dict[str, Any]] = []

        # Fast preallocated contiguous roster buffers
        self._roster: tuple[str, ...] = ()
        self._roster_idx: dict[str, int] = {}
        self._h_buf: Any = None
        self._world4_buf: Optional[np.ndarray] = None
        self._headings_buf: Optional[np.ndarray] = None
        self._ens_acc: Optional[np.ndarray] = None       # (N, K, 4) float32
        self._ens_w: Optional[np.ndarray] = None         # (N, K) float32
        self._ens_counts: Optional[np.ndarray] = None    # (N,) int32
        self._ens_last_tick: Optional[np.ndarray] = None  # (N,) int64
        self._ens_store: dict[str, tuple[np.ndarray, np.ndarray, int, int]] = {}

    # ------------------------------------------------------------------ API
    @classmethod
    def factory(cls, checkpoint: Optional[str | Path] = None, **kwargs: Any) -> Callable[[int], "TorchSystem1Policy"]:
        """Scenario ``s1_factory``: loads the model/session once; every scenario gets fresh per-NPC state."""
        kw = dict(kwargs)
        backend = str(kw.get("backend", "torch")).lower()
        if backend == "onnx":
            onnx_path = kw.pop("onnx_path", None)
            if onnx_path is None and checkpoint is not None and str(checkpoint).endswith(".onnx"):
                onnx_path = checkpoint
                checkpoint = None
            if onnx_path is None:
                raise ValueError("factory(..., backend='onnx') requires onnx_path (or a .onnx path)")
            payload: dict[str, Any] = {}
            if checkpoint is not None and HAS_TORCH:
                payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
            if kw.get("interrupt_threshold") is None:
                th = payload.get("extra", {}).get("interrupt_threshold")
                if th is None:
                    th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
                kw["interrupt_threshold"] = float(th)
            if kw.get("misc_loss") is None:
                kw["misc_loss"] = str(payload.get("extra", {}).get("misc_loss", "mse"))
            sess = _build_ort_session(onnx_path, num_threads=int(kw.get("ort_threads", 1)))
            kw["ort_session"] = sess
            kw["backend"] = "onnx"
            return lambda seed: cls(None, checkpoint, seed=seed, **kw)

        from .s1_models import load_checkpoint
        if checkpoint is None:
            raise ValueError("factory() requires a checkpoint path")
        model, payload = load_checkpoint(checkpoint, map_location=kw.get("device", "cpu"))
        if kw.get("interrupt_threshold") is None:
            th = payload.get("extra", {}).get("interrupt_threshold")
            if th is None:
                th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
            kw["interrupt_threshold"] = float(th)
        if kw.get("misc_loss") is None:
            kw["misc_loss"] = str(payload.get("extra", {}).get("misc_loss", "mse"))
        return lambda seed: cls(model, seed=seed, **kw)

    def __deepcopy__(self, memo: dict[int, Any]) -> "TorchSystem1Policy":
        import copy
        cls = self.__class__
        out = cls.__new__(cls)
        memo[id(self)] = out
        # Share immutable inference engines (ORT session / eval PyTorch model / bridge)
        shared_keys = {"ort_session", "model", "bridge", "device", "_bridge_np"}
        for k, v in self.__dict__.items():
            if k in shared_keys:
                setattr(out, k, v)
            elif k == "queues":
                setattr(out, k, {nid: _QueueCountProxy(out, nid) for nid in v})
            else:
                setattr(out, k, copy.deepcopy(v, memo))
        return out

    def reset(self) -> None:
        """Clear recurrent states, ACT queues, interrupt edges and the encoder's facing memory."""
        self.encoder.reset()
        self.hidden.clear()
        self.queues.clear()
        self.last_prob.clear()
        self.last_fire.clear()
        self.interrupt_log.clear()
        self._roster = ()
        self._roster_idx.clear()
        self._h_buf = None
        self._world4_buf = None
        self._headings_buf = None
        self._ens_acc = None
        self._ens_w = None
        self._ens_counts = None
        self._ens_last_tick = None
        self._ens_store.clear()
        self.reset_timing()

    def step(self, obs: System1Observation) -> MotorAction:
        return self._step_batch_impl([obs])[0]

    # -------------------------------------------------------- roster cache
    def _ensure_roster(self, ids: tuple[str, ...]) -> None:
        if ids == self._roster:
            return
        # Persist previous roster state into per-NPC stores before switching
        if self._roster:
            if self.recurrent and self._h_buf is not None:
                for k, nid in enumerate(self._roster):
                    self.hidden[nid] = self._h_buf[k]
            if self._ens_acc is not None and self._ens_w is not None and \
                    self._ens_counts is not None and self._ens_last_tick is not None:
                for k, nid in enumerate(self._roster):
                    self._ens_store[nid] = (
                        self._ens_acc[k].copy(),
                        self._ens_w[k].copy(),
                        int(self._ens_counts[k]),
                        int(self._ens_last_tick[k]),
                    )
        n = len(ids)
        K = self.chunk_len
        self._roster = ids
        self._roster_idx = {nid: k for k, nid in enumerate(ids)}
        self._world4_buf = np.empty((n, K, 4), dtype=np.float32)
        self._headings_buf = np.empty(n, dtype=np.float64)
        self._ens_acc = np.zeros((n, K, 4), dtype=np.float32)
        self._ens_w = np.zeros((n, K), dtype=np.float32)
        self._ens_counts = np.zeros(n, dtype=np.int32)
        self._ens_last_tick = np.full(n, -10 ** 9, dtype=np.int64)
        for k, nid in enumerate(ids):
            if self.temporal_ensemble and nid not in self.queues:
                self.queues[nid] = _QueueCountProxy(self, nid)
            st = self._ens_store.get(nid)
            if st is not None:
                self._ens_acc[k] = st[0]
                self._ens_w[k] = st[1]
                self._ens_counts[k] = st[2]
                self._ens_last_tick[k] = st[3]
        if self.recurrent:
            if self.backend == "onnx":
                h_buf = np.zeros((n, self._hidden_dim), dtype=np.float32)
                for k, nid in enumerate(ids):
                    prev = self.hidden.get(nid)
                    if prev is not None:
                        h_buf[k] = prev
                self._h_buf = h_buf
            else:
                h_buf = self.model.initial_state(n, self.device)
                for k, nid in enumerate(ids):
                    prev = self.hidden.get(nid)
                    if prev is not None:
                        h_buf[k].copy_(prev)
                self._h_buf = h_buf
        else:
            self._h_buf = None

    # -------------------------------------------------------------- batched
    def _step_batch_impl(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        if not observations:
            return []
        ids = tuple(o.npc_id for o in observations)
        self._ensure_roster(ids)

        if self.backend == "onnx":
            enc = self.encoder.encode_batch(observations)
            feeds: dict[str, np.ndarray] = {self._ort_in_names[0]: enc.obs, self._ort_in_names[1]: enc.cond}
            if self.recurrent:
                feeds[self._ort_in_names[2]] = self._h_buf
            res = self.ort_session.run(self._ort_out_names, feeds)
            chunk_np = res[0]
            logit_np = res[1]
            if self.recurrent:
                self._h_buf = res[2]
            probs = 1.0 / (1.0 + np.exp(-np.clip(logit_np, -40.0, 40.0)))
        else:
            with torch.inference_mode():
                obs_t, cond_t = self._encode(observations)
                state = self._h_buf if self.recurrent else None
                chunk, logit, new_state = self.model.step(obs_t, cond_t, state)
                if new_state is not None:
                    self._h_buf = new_state
                chunk_np = chunk.detach().cpu().numpy()
                probs = torch.sigmoid(logit.detach()).cpu().numpy()
        return self._decode_actions(observations, chunk_np, probs)

    def _decode_actions(self, observations: Sequence[System1Observation], chunk_np: np.ndarray,
                        probs: np.ndarray) -> list[MotorAction]:
        """World-frame rotation + interrupt edges + ACT temporal ensemble + decode (roster already ensured)."""
        n = len(observations)
        K = self.chunk_len
        headings = self._headings_buf
        assert headings is not None
        for k, o in enumerate(observations):
            headings[k] = o.self_facing
        world4 = self._world4_buf
        assert world4 is not None
        _rotate_motion_to_world(chunk_np, headings, world4)

        # Interrupt edge detection
        fires = [False] * n
        for k, o in enumerate(observations):
            fires[k] = self._should_fire(o.npc_id, o.tick, float(probs[k]))

        # O(1) vectorized circular-buffer ACT temporal ensembling on (0:4)
        if self.temporal_ensemble:
            acc = self._ens_acc
            wbuf = self._ens_w
            counts = self._ens_counts
            last_ticks = self._ens_last_tick
            assert acc is not None and wbuf is not None and counts is not None and last_ticks is not None
            # Common fast path: all NPCs share the same tick (100% of TickHarness frames)
            tick0 = int(observations[0].tick)
            same_tick = all(int(o.tick) == tick0 for o in observations)
            if same_tick:
                dt0 = tick0 - int(last_ticks[0])
                uniform_prev = bool(np.all(last_ticks == last_ticks[0]))
                if uniform_prev and dt0 == 1:
                    expired = (tick0 - 1) % K
                    acc[:, expired, :] = 0.0
                    wbuf[:, expired] = 0.0
                elif uniform_prev and dt0 == 0:
                    pass
                else:
                    for k in range(n):
                        dt = tick0 - int(last_ticks[k])
                        if dt >= K or dt < 0:
                            acc[k].fill(0.0)
                            wbuf[k].fill(0.0)
                            counts[k] = 0
                        elif dt > 0:
                            lt = int(last_ticks[k])
                            for s in range(dt):
                                slot = (lt + s) % K
                                acc[k, slot, :] = 0.0
                                wbuf[k, slot] = 0.0
                for k in range(n):
                    if fires[k]:
                        acc[k].fill(0.0)
                        wbuf[k].fill(0.0)
                        counts[k] = 0
                pos = tick0 % K
                rem = K - pos
                w_world = world4 * self._decay_lut_col
                acc[:, pos:, :] += w_world[:, :rem, :]
                wbuf[:, pos:] += self._decay_lut[:rem]
                if pos > 0:
                    acc[:, :pos, :] += w_world[:, rem:, :]
                    wbuf[:, :pos] += self._decay_lut[rem:]
                counts[:] = np.minimum(K, counts + 1)
                last_ticks[:] = tick0
                out4 = acc[:, pos, :] / np.maximum(wbuf[:, pos:pos + 1], 1e-12)
            else:
                out4 = np.empty((n, 4), dtype=np.float32)
                for k, o in enumerate(observations):
                    tk = int(o.tick)
                    dt = tk - int(last_ticks[k])
                    if fires[k] or dt >= K or dt < 0:
                        acc[k].fill(0.0)
                        wbuf[k].fill(0.0)
                        counts[k] = 0
                    elif dt > 0:
                        lt = int(last_ticks[k])
                        for s in range(dt):
                            slot = (lt + s) % K
                            acc[k, slot, :] = 0.0
                            wbuf[k, slot] = 0.0
                    pos = tk % K
                    rem = K - pos
                    w_row = world4[k] * self._decay_lut[:, None]
                    acc[k, pos:, :] += w_row[:rem, :]
                    wbuf[k, pos:] += self._decay_lut[:rem]
                    if pos > 0:
                        acc[k, :pos, :] += w_row[rem:, :]
                        wbuf[k, :pos] += self._decay_lut[rem:]
                    counts[k] = min(K, int(counts[k]) + 1)
                    last_ticks[k] = tk
                    out4[k] = acc[k, pos, :] / max(float(wbuf[k, pos]), 1e-12)
        else:
            out4 = world4[:, 0, :]

        # Vectorized decode (unblended step-0 logits/scores for discrete misc 4:12)
        vx_arr = out4[:, 0] * SPEED_NORM
        vy_arr = out4[:, 1] * SPEED_NORM
        sp_arr = np.hypot(vx_arr, vy_arr)
        face_arr = np.arctan2(out4[:, 3], out4[:, 2])
        misc_idx = np.argmax(chunk_np[:, 0, _MISC], axis=1)

        deadzone = self.idle_deadzone
        do_clamp = self.clamp_speed
        out: list[MotorAction] = []
        for k, o in enumerate(observations):
            vx = float(vx_arr[k])
            vy = float(vy_arr[k])
            sp = float(sp_arr[k])
            if sp < deadzone:
                vx, vy = 0.0, 0.0
            elif do_clamp and sp > o.max_speed > 0.0:
                scale = o.max_speed / sp
                vx *= scale
                vy *= scale
            event = None
            if fires[k]:
                p_val = float(probs[k])
                event = InterruptEvent("learned_interrupt", None, int(o.tick), clamp(p_val, 0.0, 1.0))
                self.interrupt_log.append({"npc": o.npc_id, "tick": int(o.tick), "p": p_val})
            out.append(MotorAction(vx, vy, float(face_arr[k]), _MISC_TUPLE[int(misc_idx[k])], event))  # type: ignore[arg-type]
        return out

    def _encode(self, observations: Sequence[System1Observation]) -> tuple[Any, Any]:
        """One batched encode -> ``(obs, cond)`` tensors (WP5: overridden by the latent bridge wrapper)."""
        enc = self.encoder.encode_batch(observations)
        return torch.from_numpy(enc.obs).to(self.device), torch.from_numpy(enc.cond).to(self.device)

    def _should_fire(self, npc_id: str, tick: int, p: float) -> bool:
        above = p > self.interrupt_threshold
        was = self.last_prob.get(npc_id, 0.0) > self.interrupt_threshold
        self.last_prob[npc_id] = p
        if not above:
            return False
        last = self.last_fire.get(npc_id)
        if was and last is not None and tick - last < self.refractory_ticks:
            return False
        self.last_fire[npc_id] = tick
        return True


class OnnxSystem1Policy(TorchSystem1Policy):
    """Convenience wrapper: ``TorchSystem1Policy(..., backend='onnx')``."""

    def __init__(self, onnx_path: str | Path, checkpoint: Optional[str | Path] = None, **kwargs: Any) -> None:
        kwargs["backend"] = "onnx"
        kwargs["onnx_path"] = onnx_path
        super().__init__(None, checkpoint, **kwargs)

    @classmethod
    def factory(cls, onnx_path: str | Path, checkpoint: Optional[str | Path] = None,  # type: ignore[override]
                **kwargs: Any) -> Callable[[int], "TorchSystem1Policy"]:
        kwargs["backend"] = "onnx"
        kwargs["onnx_path"] = onnx_path
        return TorchSystem1Policy.factory(checkpoint, **kwargs)


__all__ = ["OnnxSystem1Policy", "TorchSystem1Policy", "chunk_to_world"]

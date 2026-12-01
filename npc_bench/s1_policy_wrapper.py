"""WP3 :class:`TorchSystem1Policy`: any saved WP3 checkpoint as a drop-in ``BaseSystem1Policy``.

Per frame: every active NPC is encoded in one ``EgocentricObsEncoder.encode_batch`` call, the model runs
one batched forward (``batch = num_npcs``), recurrent hidden states are kept per NPC (GRU / CfC), and each
NPC's predicted 16-step chunks are blended with ACT exponential temporal ensembling (``w_i = exp(-m * i)``,
``i = 0`` the oldest chunk still covering this tick, ``m = 0.01``).  Chunks are rotated from the
prediction-tick heading frame into the world frame before blending, so chunks issued at different
headings agree on direction.  An upward ``[INTERRUPT]`` fires when ``sigmoid(beta_omega) > threshold``
(rising edge, then at most once per ``refractory_ticks``).

The policy only ever sees ``System1Observation`` (epistemic wall unchanged).  ``torch`` is required.
"""
from __future__ import annotations

import math
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from .interfaces import BaseSystem1Policy, System1Observation
from .obs_encoder import ACTION_DIM, ACTION_LAYOUT, COND_DIM, OBS_DIM, EgocentricObsEncoder, decode_action
from .s1_models import load_checkpoint
from .types import InterruptEvent, MotorAction, clamp

_VEL = ACTION_LAYOUT["velocity"]
_FACE = ACTION_LAYOUT["facing"]
_INT = ACTION_LAYOUT["interrupt"]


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


class TorchSystem1Policy(BaseSystem1Policy):
    """Batched learned System 1 (GRU / CfC / Flow-Matching checkpoints)."""

    def __init__(self, model: Any = None, checkpoint: Optional[str | Path] = None, *, seed: int = 0,
                 interrupt_threshold: Optional[float] = None, ensemble_decay: float = 0.35,
                 temporal_ensemble: bool = True, refractory_ticks: int = 15, clamp_speed: bool = True,
                 idle_deadzone: float = 0.06, device: str = "cpu", name: Optional[str] = None) -> None:
        super().__init__()
        payload: dict[str, Any] = {}
        if model is None:
            if checkpoint is None:
                raise ValueError("pass a model or a checkpoint path")
            model, payload = load_checkpoint(checkpoint, map_location=device)
        if model.obs_dim != OBS_DIM or model.cond_dim != COND_DIM or model.action_dim != ACTION_DIM:
            raise ValueError(f"checkpoint dims ({model.obs_dim}, {model.cond_dim}, {model.action_dim}) do not match "
                             f"the encoder ({OBS_DIM}, {COND_DIM}, {ACTION_DIM})")
        self.model = model.to(device).eval()
        self.device = torch.device(device)
        self.name = name or f"Torch{model.arch.upper()}System1"
        self.seed = int(seed)
        if interrupt_threshold is None:
            th = payload.get("extra", {}).get("interrupt_threshold")
            if th is None:
                th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
            interrupt_threshold = float(th)
        self.interrupt_threshold = float(interrupt_threshold)
        self.ensemble_decay = float(ensemble_decay)
        self.temporal_ensemble = bool(temporal_ensemble)
        self.refractory_ticks = int(refractory_ticks)
        self.clamp_speed = bool(clamp_speed)
        self.idle_deadzone = float(idle_deadzone)
        self.chunk_len = int(model.chunk_len)
        self._decay_lut = [math.exp(-self.ensemble_decay * a) for a in range(self.chunk_len)]
        self.encoder = EgocentricObsEncoder()
        self.hidden: dict[str, torch.Tensor] = {}
        self.queues: dict[str, deque[tuple[int, np.ndarray]]] = {}
        self.last_prob: dict[str, float] = {}
        self.last_fire: dict[str, int] = {}
        self.interrupt_log: list[dict[str, Any]] = []

    # ------------------------------------------------------------------ API
    @classmethod
    def factory(cls, checkpoint: str | Path, **kwargs: Any) -> Callable[[int], "TorchSystem1Policy"]:
        """Scenario ``s1_factory``: loads the checkpoint once, every scenario gets fresh per-NPC state."""
        model, payload = load_checkpoint(checkpoint, map_location=kwargs.get("device", "cpu"))
        kw = dict(kwargs)
        if kw.get("interrupt_threshold") is None:
            th = payload.get("extra", {}).get("interrupt_threshold")
            if th is None:
                th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
            kw["interrupt_threshold"] = float(th)
        return lambda seed: cls(model, seed=seed, **kw)

    def reset(self) -> None:
        """Clear recurrent states, ACT queues, interrupt edges and the encoder's facing memory."""
        self.encoder.reset()
        self.hidden.clear()
        self.queues.clear()
        self.last_prob.clear()
        self.last_fire.clear()
        self.interrupt_log.clear()
        self.reset_timing()

    def step(self, obs: System1Observation) -> MotorAction:
        return self._step_batch_impl([obs])[0]

    # -------------------------------------------------------------- batched
    @torch.inference_mode()
    def _step_batch_impl(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        if not observations:
            return []
        ids = [o.npc_id for o in observations]
        obs_t, cond_t = self._encode(observations)
        state = None
        if self.model.recurrent:
            hs = [self.hidden.get(i) for i in ids]
            zero = self.model.initial_state(1, self.device)[0]
            state = torch.stack([h if h is not None else zero for h in hs])
        chunk, logit, new_state = self.model.step(obs_t, cond_t, state)
        if new_state is not None:
            for k, i in enumerate(ids):
                self.hidden[i] = new_state[k]
        chunk_np = chunk.float().cpu().numpy()
        probs = torch.sigmoid(logit.float()).cpu().numpy()
        headings = np.array([o.self_facing for o in observations], dtype=np.float64)
        world = chunk_to_world(chunk_np, headings)
        out: list[MotorAction] = []
        for k, o in enumerate(observations):
            fire = self._should_fire(o.npc_id, o.tick, float(probs[k]))
            if fire:
                # Drop stale pre-crisis chunks so reflex motor actions execute immediately
                self.queues.pop(o.npc_id, None)
            vec = self._blend(o.npc_id, o.tick, world[k])
            vec[_INT.start] = 0.0
            act = decode_action(vec.astype(np.float32), 0.0, tick=o.tick, interrupt_threshold=0.5)
            vx, vy = act.vx, act.vy
            sp = math.hypot(vx, vy)
            if sp < self.idle_deadzone:
                vx, vy = 0.0, 0.0
            elif self.clamp_speed and sp > o.max_speed > 0.0:
                vx, vy = vx * o.max_speed / sp, vy * o.max_speed / sp
            event = None
            if fire:
                event = InterruptEvent("learned_interrupt", None, int(o.tick), clamp(float(probs[k]), 0.0, 1.0))
                self.interrupt_log.append({"npc": o.npc_id, "tick": int(o.tick), "p": float(probs[k])})
            out.append(MotorAction(vx, vy, act.facing_rad, act.misc_action, event))
        return out

    def _encode(self, observations: Sequence[System1Observation]) -> tuple[torch.Tensor, torch.Tensor]:
        """One batched encode -> ``(obs, cond)`` tensors (WP5: overridden by the latent bridge wrapper)."""
        enc = self.encoder.encode_batch(observations)
        return torch.from_numpy(enc.obs).to(self.device), torch.from_numpy(enc.cond).to(self.device)

    def _blend(self, npc_id: str, tick: int, world_chunk: np.ndarray) -> np.ndarray:
        """Recency-weighted temporal ensemble on continuous motion (0:4); step-0 for discrete misc (4:12)."""
        vec = np.array(world_chunk[0], dtype=np.float64)
        if not self.temporal_ensemble:
            return vec
        q = self.queues.setdefault(npc_id, deque())
        q.append((int(tick), world_chunk[:, :4]))
        while q and tick - q[0][0] >= self.chunk_len:
            q.popleft()
        acc0 = acc1 = acc2 = acc3 = wsum = 0.0
        lut = self._decay_lut
        clen = self.chunk_len
        for born, ch in q:
            age = tick - born
            if 0 <= age < clen:
                w = lut[age]
                row = ch[age]
                acc0 += w * float(row[0])
                acc1 += w * float(row[1])
                acc2 += w * float(row[2])
                acc3 += w * float(row[3])
                wsum += w
        if wsum > 0.0:
            inv = 1.0 / wsum
            vec[0] = acc0 * inv
            vec[1] = acc1 * inv
            vec[2] = acc2 * inv
            vec[3] = acc3 * inv
        return vec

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


__all__ = ["TorchSystem1Policy", "chunk_to_world"]

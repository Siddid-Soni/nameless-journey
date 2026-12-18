"""WP3 System-1 PyTorch policies: GRU+FiLM, CfC+ACT+FiLM and Flow-Matching+ACT+FiLM.

All three architectures consume the WP2 egocentric encoder output (``obs: (B, 111)`` and the FiLM
conditioning slice ``cond: (B, 55)``) and emit

* an ACT action chunk ``(B, chunk_len, ACTION_DIM)`` expressed in the NPC's heading frame at the
  prediction tick (exactly the ``action_chunks`` layout written by :mod:`npc_bench.data_gen`), and
* a binary option-termination / interrupt logit ``beta_omega(s)`` ``(B,)`` (``sigmoid > threshold``
  fires an upward ``[INTERRUPT]``).

Feature normalisation (``obs_mean`` / ``obs_std`` / ``cond_mean`` / ``cond_std``) lives inside each
model as buffers, so a checkpoint is self-contained and an ONNX export needs no side files.

``torch`` is imported here unconditionally: this module is only imported by the WP3 ML files
(``s1_policy_wrapper``, ``scripts/train_s1.py``, ``scripts/eval_s1.py``), never by the pure-Python core.
``ncps`` is optional; without it :class:`CfCACTFiLMPolicy` uses :class:`ClosedFormCfCCell`.
"""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Mapping, Optional

import numpy as np
import torch
from torch import Tensor, nn

try:  # optional liquid-network backend
    from ncps.torch import CfC as _NcpsCfC
    from ncps.wirings import AutoNCP as _AutoNCP
    HAS_NCPS = True
except ImportError:  # pragma: no cover - depends on the environment
    _NcpsCfC = None
    _AutoNCP = None
    HAS_NCPS = False

CHECKPOINT_FORMAT = "npc-bench-wp3-s1-v1"
ARCHS = ("gru", "cfc", "flow")
State = Optional[Tensor]


# --------------------------------------------------------------------------
# Shared building blocks
# --------------------------------------------------------------------------
class FiLMModulator(nn.Module):
    """Feature-wise linear modulation ``gamma(c) * x + beta(c)`` (initialised to the identity)."""

    def __init__(self, cond_dim: int, hidden_dim: int) -> None:
        super().__init__()
        self.proj = nn.Linear(cond_dim, 2 * hidden_dim)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: Tensor, cond: Tensor) -> Tensor:
        gamma, beta = self.proj(cond).chunk(2, dim=-1)
        return (1.0 + gamma) * x + beta


class InterruptHead(nn.Module):
    """Binary option-termination head: ``beta_omega(s)`` logit, shape ``(B,)``."""

    def __init__(self, hidden_dim: int, width: int = 64) -> None:
        super().__init__()
        self.net = nn.Sequential(nn.Linear(hidden_dim, width), nn.SiLU(), nn.Linear(width, 1))

    def forward(self, h: Tensor) -> Tensor:
        return self.net(h).squeeze(-1)


def sinusoidal_embedding(t: Tensor, dim: int) -> Tensor:
    """Transformer-style embedding of flow time ``t in [0, 1]`` (``(B,)`` -> ``(B, dim)``)."""
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device, dtype=t.dtype) / max(1, half - 1))
    ang = t.reshape(-1, 1) * 1000.0 * freqs.reshape(1, -1)
    emb = torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)
    return emb if dim % 2 == 0 else torch.cat([emb, torch.zeros_like(emb[:, :1])], dim=-1)


class ClosedFormCfCCell(nn.Module):
    """Pure-PyTorch closed-form continuous-time cell (Hasani et al. 2022, "CfC", default mode).

    ``h' = tanh(f1(z)) * (1 - sigma(t_a(z) * ts + t_b(z))) + sigma(t_a(z) * ts + t_b(z)) * tanh(f2(z))`` with a
    shared backbone ``z = LeCun-tanh(W [x, h])``.
    """

    def __init__(self, input_size: int, hidden_size: int, backbone: int = 0) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        bb = backbone or hidden_size
        self.backbone = nn.Linear(input_size + hidden_size, bb)
        self.ff1 = nn.Linear(bb, hidden_size)
        self.ff2 = nn.Linear(bb, hidden_size)
        self.time_a = nn.Linear(bb, hidden_size)
        self.time_b = nn.Linear(bb, hidden_size)

    def forward(self, x: Tensor, h: Tensor, ts: float = 1.0) -> Tensor:
        z = 1.7159 * torch.tanh(0.666 * self.backbone(torch.cat([x, h], dim=-1)))
        f1 = torch.tanh(self.ff1(z))
        f2 = torch.tanh(self.ff2(z))
        interp = torch.sigmoid(self.time_a(z) * ts + self.time_b(z))
        return f1 * (1.0 - interp) + interp * f2


class _NormMixin(nn.Module):
    """Normalisation buffers shared by every architecture."""

    def _init_norm(self, obs_dim: int, cond_dim: int) -> None:
        self.register_buffer("obs_mean", torch.zeros(obs_dim))
        self.register_buffer("obs_std", torch.ones(obs_dim))
        self.register_buffer("cond_mean", torch.zeros(cond_dim))
        self.register_buffer("cond_std", torch.ones(cond_dim))

    def set_normalization(self, stats: Mapping[str, Any]) -> None:
        for k in ("obs_mean", "obs_std", "cond_mean", "cond_std"):
            v = torch.as_tensor(np.asarray(stats[k], dtype=np.float32))
            if k.endswith("_std"):
                v = torch.clamp(v, min=1e-3)
            getattr(self, k).copy_(v.to(getattr(self, k).device))

    def normalization(self) -> dict[str, list[float]]:
        return {k: getattr(self, k).detach().cpu().tolist() for k in ("obs_mean", "obs_std", "cond_mean", "cond_std")}

    def _norm(self, obs: Tensor, cond: Tensor) -> tuple[Tensor, Tensor]:
        return (obs - self.obs_mean) / self.obs_std, (cond - self.cond_mean) / self.cond_std


# --------------------------------------------------------------------------
# Architectures
# --------------------------------------------------------------------------
class GRUFiLMPolicy(_NormMixin):
    """Fast stateful GRU, FiLM-modulated before and after the recurrence; single-step + chunk head."""

    arch = "gru"
    recurrent = True
    generative = False

    def __init__(self, obs_dim: int, cond_dim: int, action_dim: int, chunk_len: int = 16, hidden: int = 192) -> None:
        super().__init__()
        self.obs_dim, self.cond_dim, self.action_dim, self.chunk_len, self.hidden = \
            obs_dim, cond_dim, action_dim, chunk_len, hidden
        self._init_norm(obs_dim, cond_dim)
        self.inp = nn.Sequential(nn.Linear(obs_dim, hidden), nn.SiLU())
        self.film_in = FiLMModulator(cond_dim, hidden)
        self.cell = nn.GRUCell(hidden, hidden)
        self.film_out = FiLMModulator(cond_dim, hidden)
        self.step_head = nn.Linear(hidden, action_dim)
        self.chunk_head = nn.Linear(hidden, (chunk_len - 1) * action_dim)
        self.interrupt = InterruptHead(hidden)

    def config(self) -> dict[str, Any]:
        return {"hidden": self.hidden}

    def initial_state(self, batch: int, device: Any = None) -> Tensor:
        return torch.zeros(batch, self.hidden, device=device)

    def step(self, obs: Tensor, cond: Tensor, state: State = None,
             film_deltas: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None) -> tuple[Tensor, Tensor, State]:
        o, c = self._norm(obs, cond)
        if state is None:
            state = self.initial_state(o.shape[0], o.device)
        h_in = self.inp(o)
        if film_deltas is None:
            x = self.film_in(h_in, c)
            h = self.cell(x, state)
            z = self.film_out(h, c)
        else:
            dg_in, db_in, dg_out, db_out = film_deltas
            g_in, b_in = self.film_in.proj(c).chunk(2, dim=-1)
            x = (1.0 + g_in + dg_in) * h_in + (b_in + db_in)
            h = self.cell(x, state)
            g_out, b_out = self.film_out.proj(c).chunk(2, dim=-1)
            z = (1.0 + g_out + dg_out) * h + (b_out + db_out)
        first = self.step_head(z).unsqueeze(1)
        rest = self.chunk_head(z).reshape(-1, self.chunk_len - 1, self.action_dim)
        return torch.cat([first, rest], dim=1), self.interrupt(z), h


class CfCACTFiLMPolicy(_NormMixin):
    """Closed-form continuous-time recurrence (``ncps`` CfC + AutoNCP wiring when available) with FiLM and an
    ACT 16-step action-chunk head."""

    arch = "cfc"
    recurrent = True
    generative = False

    def __init__(self, obs_dim: int, cond_dim: int, action_dim: int, chunk_len: int = 16, hidden: int = 192,
                 use_ncps: Optional[bool] = None, ncp_output: int = 96) -> None:
        super().__init__()
        self.obs_dim, self.cond_dim, self.action_dim, self.chunk_len, self.hidden = \
            obs_dim, cond_dim, action_dim, chunk_len, hidden
        self.use_ncps = HAS_NCPS if use_ncps is None else bool(use_ncps)
        if self.use_ncps and not HAS_NCPS:
            raise ImportError("use_ncps=True but the 'ncps' package is not installed")
        self._init_norm(obs_dim, cond_dim)
        self.inp = nn.Sequential(nn.Linear(obs_dim, hidden), nn.SiLU())
        self.film_in = FiLMModulator(cond_dim, hidden)
        if self.use_ncps:
            self.ncp_output = ncp_output
            self.rnn = _NcpsCfC(hidden, _AutoNCP(hidden, ncp_output), batch_first=True, return_sequences=True)
            ctx = ncp_output
        else:
            self.ncp_output = hidden
            self.rnn = ClosedFormCfCCell(hidden, hidden)
            ctx = hidden
        self.ctx_dim = ctx
        self.film_out = FiLMModulator(cond_dim, ctx)
        self.chunk_head = nn.Sequential(nn.Linear(ctx, 2 * ctx), nn.SiLU(), nn.Linear(2 * ctx, chunk_len * action_dim))
        self.interrupt = InterruptHead(ctx)

    def config(self) -> dict[str, Any]:
        return {"hidden": self.hidden, "use_ncps": self.use_ncps, "ncp_output": self.ncp_output}

    def initial_state(self, batch: int, device: Any = None) -> Tensor:
        return torch.zeros(batch, self.hidden, device=device)

    def step(self, obs: Tensor, cond: Tensor, state: State = None) -> tuple[Tensor, Tensor, State]:
        o, c = self._norm(obs, cond)
        if state is None:
            state = self.initial_state(o.shape[0], o.device)
        x = self.film_in(self.inp(o), c)
        if self.use_ncps:
            out, h = self.rnn(x.unsqueeze(1), state)
            y = out[:, -1]
        else:
            h = self.rnn(x, state)
            y = h
        z = self.film_out(y, c)
        chunk = self.chunk_head(z).reshape(-1, self.chunk_len, self.action_dim)
        return chunk, self.interrupt(z), h


class FlowMatchingACTFiLMPolicy(_NormMixin):
    """Conditional rectified-flow policy: ``v_theta(x_t, t, h(obs, cond))`` over ``(B, 16, ACTION_DIM)`` chunks.

    Training regresses the straight-line velocity ``x1 - x0``; inference integrates ``dx/dt = v`` from
    ``x0 = noise_scale * N(0, I)`` (``noise_scale = 0`` -> deterministic) with ``ode_steps`` Euler steps.
    """

    arch = "flow"
    recurrent = False
    generative = True

    def __init__(self, obs_dim: int, cond_dim: int, action_dim: int, chunk_len: int = 16, hidden: int = 128,
                 width: int = 256, time_dim: int = 64, ode_steps: int = 4) -> None:
        super().__init__()
        self.obs_dim, self.cond_dim, self.action_dim, self.chunk_len, self.hidden = \
            obs_dim, cond_dim, action_dim, chunk_len, hidden
        self.width, self.time_dim, self.ode_steps = width, time_dim, ode_steps
        self._init_norm(obs_dim, cond_dim)
        self.ctx = nn.Sequential(nn.Linear(obs_dim, hidden), nn.SiLU())
        self.film_ctx = FiLMModulator(cond_dim, hidden)
        self.ctx_out = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU())
        flat = chunk_len * action_dim
        self.v_in = nn.Linear(flat + time_dim, width)
        self.film1 = FiLMModulator(hidden, width)
        self.v_mid = nn.Linear(width, width)
        self.film2 = FiLMModulator(hidden, width)
        self.v_out = nn.Linear(width, flat)
        self.interrupt = InterruptHead(hidden)
        self.act = nn.SiLU()

    def config(self) -> dict[str, Any]:
        return {"hidden": self.hidden, "width": self.width, "time_dim": self.time_dim, "ode_steps": self.ode_steps}

    def initial_state(self, batch: int, device: Any = None) -> None:
        return None

    def context(self, obs: Tensor, cond: Tensor) -> Tensor:
        o, c = self._norm(obs, cond)
        return self.ctx_out(self.film_ctx(self.ctx(o), c))

    def velocity(self, x_t: Tensor, t: Tensor, h: Tensor) -> Tensor:
        b = x_t.shape[0]
        z = torch.cat([x_t.reshape(b, -1), sinusoidal_embedding(t, self.time_dim)], dim=-1)
        z = self.act(self.film1(self.v_in(z), h))
        z = self.act(self.film2(self.v_mid(z), h))
        return self.v_out(z).reshape(b, self.chunk_len, self.action_dim)

    def flow_loss(self, obs: Tensor, cond: Tensor, target: Tensor, mask: Optional[Tensor] = None,
                  generator: Optional[torch.Generator] = None, weight: Optional[Tensor] = None) -> tuple[Tensor, Tensor]:
        """Conditional flow-matching loss (masked MSE on the velocity) plus the interrupt logit."""
        h = self.context(obs, cond)
        x0 = torch.randn(target.shape, device=target.device, dtype=target.dtype, generator=generator)
        t = torch.rand(target.shape[0], device=target.device, dtype=target.dtype, generator=generator)
        x_t = (1.0 - t).view(-1, 1, 1) * x0 + t.view(-1, 1, 1) * target
        err = (self.velocity(x_t, t, h) - (target - x0)) ** 2
        if weight is not None:
            err = err * weight
        if mask is not None:
            m = mask.unsqueeze(-1)
            denom = (m * weight).sum().clamp(min=1.0) if weight is not None else (m.sum() * self.action_dim).clamp(min=1.0)
            loss = (err * m).sum() / denom
        else:
            loss = (err.sum() / weight.sum().clamp(min=1.0)) if weight is not None else err.mean()
        return loss, self.interrupt(h)

    def sample(self, h: Tensor, noise_scale: float = 0.0, steps: Optional[int] = None,
               generator: Optional[torch.Generator] = None) -> Tensor:
        n = steps or self.ode_steps
        shape = (h.shape[0], self.chunk_len, self.action_dim)
        x = torch.zeros(shape, device=h.device, dtype=h.dtype)
        if noise_scale > 0.0:
            x = noise_scale * torch.randn(shape, device=h.device, dtype=h.dtype, generator=generator)
        dt = 1.0 / n
        for i in range(n):
            t = torch.full((shape[0],), i * dt, device=h.device, dtype=h.dtype)
            x = x + dt * self.velocity(x, t, h)
        return x

    def step(self, obs: Tensor, cond: Tensor, state: State = None, noise_scale: float = 0.0
             ) -> tuple[Tensor, Tensor, State]:
        h = self.context(obs, cond)
        return self.sample(h, noise_scale), self.interrupt(h), None


MODEL_CLASSES: dict[str, type[nn.Module]] = {"gru": GRUFiLMPolicy, "cfc": CfCACTFiLMPolicy,
                                             "flow": FlowMatchingACTFiLMPolicy}


class ExportWrapper(nn.Module):
    """ONNX-friendly single-step forward: ``(obs, cond[, h]) -> (chunk, beta_logit[, h'])``."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: Tensor, cond: Tensor, state: Optional[Tensor] = None) -> tuple[Tensor, ...]:
        chunk, logit, h = self.model.step(obs, cond, state)  # type: ignore[operator]
        return (chunk, logit) if h is None else (chunk, logit, h)


class BridgedGRUExportWrapper(nn.Module):
    """ONNX-friendly bridged GRU step: ``(obs, cond, state, film_deltas[B, 4*hidden]) -> (chunk, logit, state')``.

    ``film_deltas`` packs the WP5 bridge's additive residual FiLM deltas ``(dg_in, db_in, dg_out, db_out)`` along
    the last axis, so one ORT session serves both bridged NPCs and unbridged ones (all-zero rows)."""

    def __init__(self, model: nn.Module) -> None:
        super().__init__()
        if getattr(model, "arch", None) != "gru":
            raise ValueError(f"BridgedGRUExportWrapper needs a GRUFiLMPolicy, got arch={getattr(model, 'arch', None)!r}")
        self.model = model

    def forward(self, obs: Tensor, cond: Tensor, state: Tensor, film_deltas: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        dg_in, db_in, dg_out, db_out = film_deltas.chunk(4, dim=-1)
        chunk, logit, new_state = self.model.step(obs, cond, state,  # type: ignore[operator]
                                                  film_deltas=(dg_in, db_in, dg_out, db_out))
        return chunk, logit, new_state


def export_bridged_gru_onnx(model_or_ckpt: nn.Module | str | Path, out_path: str | Path, opset: int = 17) -> Path:
    """Export :class:`BridgedGRUExportWrapper` (inputs ``obs, cond, state, film_deltas``; outputs ``chunk,
    beta_logit, next_state``; dynamic batch axis 0) with the legacy TorchScript exporter (``dynamo=False``)."""
    if isinstance(model_or_ckpt, (str, Path)):
        model, _ = load_checkpoint(model_or_ckpt, map_location="cpu")
    else:
        model = model_or_ckpt
    was_training = model.training
    orig_device = next(model.parameters()).device
    model = model.to("cpu").eval()
    try:
        wrap = BridgedGRUExportWrapper(model).eval()
        b, hid = 4, int(model.hidden)  # type: ignore[attr-defined]
        inputs = (torch.zeros(b, model.obs_dim), torch.zeros(b, model.cond_dim),  # type: ignore[attr-defined]
                  torch.zeros(b, hid), torch.zeros(b, 4 * hid))
        names_in = ["obs", "cond", "state", "film_deltas"]
        names_out = ["chunk", "beta_logit", "next_state"]
        axes = {n: {0: "npcs"} for n in names_in + names_out}
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            torch.onnx.export(wrap, inputs, str(out), input_names=names_in, output_names=names_out,
                              dynamic_axes=axes, opset_version=opset, dynamo=False)
    finally:
        model.to(orig_device)
        model.train(was_training)
    return out


# --------------------------------------------------------------------------
# Factory / checkpoints
# --------------------------------------------------------------------------
def build_s1_model(arch: str, obs_dim: int, cond_dim: int, action_dim: int, chunk_len: int = 16,
                   **kwargs: Any) -> nn.Module:
    """Instantiate one WP3 System-1 architecture (``gru`` | ``cfc`` | ``flow``)."""
    if arch not in MODEL_CLASSES:
        raise ValueError(f"unknown arch {arch!r}; choose from {', '.join(ARCHS)}")
    return MODEL_CLASSES[arch](obs_dim, cond_dim, action_dim, chunk_len, **kwargs)


def count_params(model: nn.Module) -> int:
    return int(sum(p.numel() for p in model.parameters() if p.requires_grad))


def save_checkpoint(model: nn.Module, path: str | Path, metrics: Optional[Mapping[str, Any]] = None,
                    extra: Optional[Mapping[str, Any]] = None) -> Path:
    """Write a self-contained checkpoint (architecture config, weights, normalisation stats, metrics)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT,
        "arch": model.arch,  # type: ignore[attr-defined]
        "dims": {"obs_dim": model.obs_dim, "cond_dim": model.cond_dim,  # type: ignore[attr-defined]
                 "action_dim": model.action_dim, "chunk_len": model.chunk_len},  # type: ignore[attr-defined]
        "config": model.config(),  # type: ignore[operator]
        "normalization": model.normalization(),  # type: ignore[operator]
        "params": count_params(model),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metrics": dict(metrics or {}),
        "extra": dict(extra or {}),
    }
    torch.save(payload, p)
    return p


def load_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    """Rebuild the exact architecture from a checkpoint and load its weights + normalisation stats."""
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint (format={payload.get('format')!r})")
    cfg = dict(payload["config"])
    if payload["arch"] == "cfc" and cfg.get("use_ncps") and not HAS_NCPS:
        raise ImportError(f"{path} was trained with ncps CfC; install 'ncps' to load it")
    model = build_s1_model(payload["arch"], **payload["dims"], **cfg)
    model.load_state_dict(payload["state_dict"])
    model.set_normalization(payload["normalization"])  # type: ignore[operator]
    model.eval()
    return model, payload


def normalization_stats(obs: np.ndarray, cond: np.ndarray) -> dict[str, np.ndarray]:
    """Per-feature mean / std (std floored at 1e-3 so constant one-hot slots stay finite)."""
    return {"obs_mean": obs.mean(0).astype(np.float32), "obs_std": np.maximum(obs.std(0), 1e-3).astype(np.float32),
            "cond_mean": cond.mean(0).astype(np.float32), "cond_std": np.maximum(cond.std(0), 1e-3).astype(np.float32)}


CHECKPOINT_FORMAT_V3 = "npc-bench-wp2.7-s1-v3-rust"


class GRUFiLMV3Policy(_NormMixin):
    """System 1 v3 GRU + FiLM + ACT policy aligned 100% with Rust ``s1_gru.rs``.

    Architecture & initializer names match ``contracts/s1_v3_rpg_contract.json``:
    - ``obs_dim = 125``, ``cond_dim = 69`` (``obs[56:125]``)
    - ``action_dim = 20`` = ``4`` motor ``(v_fwd/4, v_lat/4, cos_rel, sin_rel)`` + ``16``
      ``S1_V3_ACTIONS`` logits packed in ``step_head`` (step 0) and ``chunk_head`` (steps 1..K-1)
    - Separate dual event gate heads: ``interrupt`` (``beta_interrupt``) and ``initiate`` (``beta_initiate``)
    """

    arch = "gru_v3"
    recurrent = True
    generative = False

    def __init__(
        self,
        obs_dim: int = 125,
        cond_dim: int = 69,
        action_dim: int = 20,
        chunk_len: int = 16,
        hidden: int = 256,
        interrupt_width: int = 64,
        initiate_width: int = 64,
    ) -> None:
        super().__init__()
        self.obs_dim = int(obs_dim)
        self.cond_dim = int(cond_dim)
        self.action_dim = int(action_dim)
        self.motor_dim = 4
        self.n_actions = int(action_dim) - 4
        self.chunk_len = int(chunk_len)
        self.hidden = int(hidden)
        self.interrupt_width = int(interrupt_width)
        self.initiate_width = int(initiate_width)
        self._init_norm(self.obs_dim, self.cond_dim)
        self.inp = nn.Sequential(nn.Linear(self.obs_dim, self.hidden), nn.SiLU())
        self.film_in = FiLMModulator(self.cond_dim, self.hidden)
        self.cell = nn.GRUCell(self.hidden, self.hidden)
        self.film_out = FiLMModulator(self.cond_dim, self.hidden)
        self.step_head = nn.Linear(self.hidden, self.action_dim)
        self.chunk_head = nn.Linear(self.hidden, (self.chunk_len - 1) * self.action_dim)
        self.interrupt = InterruptHead(self.hidden, self.interrupt_width)
        self.initiate = InterruptHead(self.hidden, self.initiate_width)

    def config(self) -> dict[str, Any]:
        return {
            "hidden": self.hidden,
            "interrupt_width": self.interrupt_width,
            "initiate_width": self.initiate_width,
        }

    def dims(self) -> dict[str, int]:
        return {
            "obs_dim": self.obs_dim,
            "cond_dim": self.cond_dim,
            "action_dim": self.action_dim,
            "chunk_len": self.chunk_len,
        }

    def initial_state(self, batch: int, device: Any = None) -> Tensor:
        return torch.zeros(batch, self.hidden, device=device)

    def step(
        self,
        obs: Tensor,
        cond: Tensor,
        h_in: State = None,
        film_deltas: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        o, c = self._norm(obs, cond)
        if h_in is None:
            h_in = self.initial_state(o.shape[0], o.device)
        if film_deltas is None:
            x = self.film_in(self.inp(o), c)
            h_out = self.cell(x, h_in)
            z = self.film_out(h_out, c)
        else:
            dg_in, db_in, dg_out, db_out = film_deltas
            x = self.film_in(self.inp(o), c, dg_in, db_in)
            h_out = self.cell(x, h_in)
            z = self.film_out(h_out, c, dg_out, db_out)
        first = self.step_head(z).unsqueeze(1)
        rest = self.chunk_head(z).reshape(-1, self.chunk_len - 1, self.action_dim)
        action_chunk = torch.cat([first, rest], dim=1)
        int_logit = self.interrupt(z)
        init_logit = self.initiate(z)
        return action_chunk, int_logit, init_logit, h_out


class ExportWrapperV3(nn.Module):
    """Clean ONNX wrapper for Rust ``onnx_weights.rs`` & ``ort``.

    Inputs: ``(obs [B, 125], cond [B, 69], h_in [B, H])``
    Outputs: ``(action_chunk [B, K, 20], interrupt_logit [B], initiate_logit [B], h_out [B, H])``
    """

    def __init__(self, model: GRUFiLMV3Policy) -> None:
        super().__init__()
        self.model = model

    def forward(self, obs: Tensor, cond: Tensor, h_in: Tensor) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        return self.model.step(obs, cond, h_in)


def save_v3_checkpoint(
    model: GRUFiLMV3Policy,
    path: str | Path,
    metrics: Optional[Mapping[str, Any]] = None,
    extra: Optional[Mapping[str, Any]] = None,
) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "format": CHECKPOINT_FORMAT_V3,
        "arch": model.arch,
        "dims": model.dims(),
        "config": model.config(),
        "normalization": model.normalization(),
        "params": count_params(model),
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "metrics": dict(metrics or {}),
        "extra": dict(extra or {}),
    }
    torch.save(payload, p)
    return p


def load_v3_checkpoint(path: str | Path, map_location: str = "cpu") -> tuple[GRUFiLMV3Policy, dict[str, Any]]:
    payload = torch.load(Path(path), map_location=map_location, weights_only=False)
    if payload.get("format") != CHECKPOINT_FORMAT_V3:
        raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT_V3} checkpoint (format={payload.get('format')!r})")
    model = GRUFiLMV3Policy(**payload["dims"], **payload["config"])
    model.load_state_dict(payload["state_dict"])
    model.set_normalization(payload["normalization"])
    model.eval()
    return model, payload


def export_s1_v3_onnx(
    model_or_ckpt: GRUFiLMV3Policy | str | Path,
    out_path: str | Path,
    opset: int = 17,
    *,
    interrupt_threshold: Optional[float] = None,
    initiate_threshold: Optional[float] = None,
) -> Path:
    """Export :class:`GRUFiLMV3Policy` to ONNX with dynamic batch axis, exact Rust ``model.*``
    initializers, and ``metadata_props`` for ``interrupt_threshold`` / ``initiate_threshold``."""
    payload: dict[str, Any] = {}
    if isinstance(model_or_ckpt, (str, Path)):
        model, payload = load_v3_checkpoint(model_or_ckpt, map_location="cpu")
    else:
        model = model_or_ckpt
    extra = payload.get("extra", {})
    metrics = payload.get("metrics", {})
    if interrupt_threshold is None:
        interrupt_threshold = float(extra.get("interrupt_threshold", metrics.get("interrupt_threshold", 0.90)))
    if initiate_threshold is None:
        initiate_threshold = float(extra.get("initiate_threshold", metrics.get("initiate_threshold", 0.65)))

    was_training = model.training
    orig_device = next(model.parameters()).device
    model = model.to("cpu").eval()
    try:
        wrap = ExportWrapperV3(model).eval()
        b = 4
        inputs = (
            torch.zeros(b, model.obs_dim, dtype=torch.float32),
            torch.zeros(b, model.cond_dim, dtype=torch.float32),
            torch.zeros(b, model.hidden, dtype=torch.float32),
        )
        names_in = ["obs", "cond", "h_in"]
        names_out = ["action_chunk", "interrupt_logit", "initiate_logit", "h_out"]
        axes = {n: {0: "batch"} for n in names_in + names_out}
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with torch.no_grad():
            torch.onnx.export(
                wrap,
                inputs,
                str(out),
                input_names=names_in,
                output_names=names_out,
                dynamic_axes=axes,
                opset_version=opset,
                dynamo=False,
                do_constant_folding=False,
            )
        # Embed metadata_props + ensure all 26 Rust initializers live in graph.initializer (even if zero-init was emitted as a Constant node)
        import onnx
        from onnx import numpy_helper

        proto = onnx.load(str(out))
        present = {t.name for t in proto.graph.initializer}
        promoted: set[str] = set()
        for k, v in model.state_dict().items():
            full_name = f"model.{k}"
            if full_name not in present and v.is_floating_point():
                arr = v.detach().cpu().numpy().astype(np.float32)
                proto.graph.initializer.append(numpy_helper.from_array(arr, name=full_name))
                present.add(full_name)
                promoted.add(full_name)
        if promoted:
            kept_nodes = [
                nd for nd in proto.graph.node
                if not (nd.op_type in ("Constant", "Identity") and len(nd.output) == 1 and nd.output[0] in promoted)
            ]
            del proto.graph.node[:]
            proto.graph.node.extend(kept_nodes)
        meta = {
            "contract": "s1-v3-rpg-1",
            "interrupt_threshold": f"{float(interrupt_threshold):.6f}",
            "initiate_threshold": f"{float(initiate_threshold):.6f}",
        }
        existing = {p.key: p for p in proto.metadata_props}
        for k, v in meta.items():
            if k in existing:
                existing[k].value = v
            else:
                entry = proto.metadata_props.add()
                entry.key = k
                entry.value = v
        onnx.save(proto, str(out))
    finally:
        model.to(orig_device)
        model.train(was_training)
    return out


__all__ = ["ARCHS", "BridgedGRUExportWrapper", "CHECKPOINT_FORMAT", "CHECKPOINT_FORMAT_V3", "HAS_NCPS",
           "ClosedFormCfCCell", "CfCACTFiLMPolicy", "ExportWrapper", "ExportWrapperV3",
           "FiLMModulator", "FlowMatchingACTFiLMPolicy", "GRUFiLMPolicy", "GRUFiLMV3Policy", "InterruptHead",
           "MODEL_CLASSES", "build_s1_model", "count_params", "export_bridged_gru_onnx", "export_s1_v3_onnx",
           "load_checkpoint", "load_v3_checkpoint", "normalization_stats", "save_checkpoint", "save_v3_checkpoint",
           "sinusoidal_embedding"]

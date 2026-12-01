"""WP5 V2 latent cohesion bridge: System-2 hidden state ``h_t`` -> System-1 FiLM conditioning.

* :class:`LatentFiLMBridge` maps ``(h_t [B, s2_dim], staleness_ms [B, 1])`` to ``(film_cond [B, cond_dim],
  aux)`` where ``aux`` holds the symbolic anchor heads (``intent_logits`` over ``INTENT_VOCAB`` and
  ``stance_pred = [fear, trust, urgency, aggression]``).  ``staleness_ms`` is encoded with the same ARP
  sinusoidal positional encoding the symbolic encoder uses, then ``[LayerNorm(h_t), PE(staleness_ms)]`` runs
  through a compact residual GELU MLP (2 layers, dropout).
* :func:`extract_intent_hidden_state` registers a forward hook on the FINAL text-decoder layer (auto-detected for
  ``model.layers`` / ``model.model.layers`` / ``model.language_model.layers`` / ``language_model.model.layers``,
  so Qwen3.5-0.8B ``Qwen3_5ForConditionalGeneration`` (hidden 1024), Qwen3-0.6B and Qwen2.5-0.5B behave
  identically) and returns the float32 hidden state at the last token of the ``"intent"`` / ``"stance"`` header -
  no ``output_hidden_states=True`` path involved.
* :class:`BridgedSystem1Wrapper` is a :class:`TorchSystem1Policy` that accepts live ``(h_t, staleness)`` pushes from
  System 2 and blends the bridge's conditioning into the FiLM input (both the ``cond`` tensor and the cond slice of
  the observation, so the two never disagree), ramping in smoothly and decaying back to the symbolic cond as the
  latent goes stale.

``torch`` is required (this module is never imported by the pure-Python core).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .obs_encoder import COND_DIM, INTENT_VOCAB, OBS_LAYOUT
from .s1_policy_wrapper import TorchSystem1Policy
from .types import STANCE_KEYS

BRIDGE_FORMAT = "npc-bench-wp5-bridge-v1"
TICK_MS = 1000.0 / 30.0
STALENESS_MAX_MS = 1500.0
INTENT_HEADER_KEYS: tuple[str, ...] = ("intent", "stance")


def arp_staleness_pe(staleness_ms: Tensor, dim: int = 16, max_ms: float = STALENESS_MAX_MS) -> Tensor:
    """ARP sinusoidal PE of staleness (``[B, 1]`` or ``[B]`` ms -> ``[B, dim]``); matches ``obs_encoder.staleness_pe``
    for its first octaves (``w_k = (pi / 2) 2^k`` on ``s = clip(ms, 0, max) / max``), extended to ``dim``."""
    if dim % 2:
        raise ValueError("PE dimension must be even")
    s = torch.nan_to_num(staleness_ms.float().reshape(-1, 1), nan=max_ms, posinf=max_ms).clamp(0.0, max_ms) / max_ms
    k = torch.arange(dim // 2, device=s.device, dtype=s.dtype)
    w = 0.5 * math.pi * torch.pow(2.0, k)
    ang = s * w
    return torch.stack([torch.sin(ang), torch.cos(ang)], dim=-1).reshape(s.shape[0], dim)


class _ResidualBlock(nn.Module):
    def __init__(self, width: int, dropout: float) -> None:
        super().__init__()
        self.norm = nn.LayerNorm(width)
        self.ff = nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Dropout(dropout), nn.Linear(width, width))

    def forward(self, x: Tensor) -> Tensor:
        return x + self.ff(self.norm(x))


class LatentFiLMBridge(nn.Module):
    """``(h_t, staleness_ms) -> (film_cond, {"intent_logits", "stance_pred"})``."""

    def __init__(self, s2_dim: int = 1024, cond_dim: int = COND_DIM, width: int = 256, pe_dim: int = 16,
                 dropout: float = 0.1, n_intents: int = len(INTENT_VOCAB), stance_dim: int = len(STANCE_KEYS)) -> None:
        super().__init__()
        self.s2_dim, self.cond_dim, self.width, self.pe_dim = int(s2_dim), int(cond_dim), int(width), int(pe_dim)
        self.dropout_p = float(dropout)
        self.n_intents, self.stance_dim = int(n_intents), int(stance_dim)
        self.h_norm = nn.LayerNorm(self.s2_dim)
        self.inp = nn.Linear(self.s2_dim + self.pe_dim, self.width)
        self.act = nn.GELU()
        self.drop = nn.Dropout(self.dropout_p)
        self.blocks = nn.Sequential(_ResidualBlock(self.width, self.dropout_p),
                                    _ResidualBlock(self.width, self.dropout_p))
        self.out_norm = nn.LayerNorm(self.width)
        self.film_head = nn.Linear(self.width, self.cond_dim)
        self.intent_head = nn.Linear(self.width, self.n_intents)
        self.stance_head = nn.Linear(self.width, self.stance_dim)

    def config(self) -> dict[str, Any]:
        return {"s2_dim": self.s2_dim, "cond_dim": self.cond_dim, "width": self.width, "pe_dim": self.pe_dim,
                "dropout": self.dropout_p, "n_intents": self.n_intents, "stance_dim": self.stance_dim}

    def trunk(self, h_t: Tensor, staleness_ms: Tensor) -> Tensor:
        pe = arp_staleness_pe(staleness_ms, self.pe_dim).to(h_t.dtype)
        x = torch.cat([self.h_norm(h_t.float()).to(h_t.dtype), pe], dim=-1)
        return self.out_norm(self.blocks(self.drop(self.act(self.inp(x)))))

    def forward(self, h_t: Tensor, staleness_ms: Tensor) -> tuple[Tensor, dict[str, Tensor]]:
        z = self.trunk(h_t, staleness_ms)
        stance = torch.sigmoid(self.stance_head(z))           # fear, trust, urgency, aggression in [0, 1]
        return self.film_head(z), {"intent_logits": self.intent_head(z), "stance_pred": stance}


def bridge_losses(bridge_out: tuple[Tensor, Mapping[str, Tensor]], cond_symbolic: Tensor,
                  intent_idx: Optional[Tensor] = None, stance: Optional[Tensor] = None) -> dict[str, Tensor]:
    """``L_symbolic_alignment``: FiLM cond close to the symbolic cond + intent CE + stance MSE."""
    film, aux = bridge_out
    out = {"cond_mse": nn.functional.mse_loss(film, cond_symbolic)}
    total = out["cond_mse"]
    if intent_idx is not None:
        out["intent_ce"] = nn.functional.cross_entropy(aux["intent_logits"], intent_idx.long())
        total = total + out["intent_ce"]
    if stance is not None:
        out["stance_mse"] = nn.functional.mse_loss(aux["stance_pred"], stance)
        total = total + out["stance_mse"]
    out["align"] = total
    return out


# --------------------------------------------------------------------------
# Final-layer hidden-state extraction
# --------------------------------------------------------------------------
_LAYER_PATHS: tuple[str, ...] = ("model.language_model.layers", "language_model.model.layers",
                                 "model.language_model.model.layers", "language_model.layers", "model.layers",
                                 "transformer.h", "layers")


def find_decoder_layers(model: nn.Module) -> tuple[str, nn.ModuleList]:
    """Locate the text-decoder layer list (multimodal wrappers first, plain causal LMs next)."""
    for path in _LAYER_PATHS:
        obj: Any = model
        ok = True
        for part in path.split("."):
            if not hasattr(obj, part):
                ok = False
                break
            obj = getattr(obj, part)
        if ok and isinstance(obj, (nn.ModuleList, list, tuple)) and len(obj) > 0:
            return path, obj  # type: ignore[return-value]
    raise ValueError("could not find the text decoder layers (looked for " + ", ".join(_LAYER_PATHS) + ")")


def find_intent_span_end(tokenizer: Any, input_ids: Sequence[int] | Tensor,
                         keys: Sequence[str] = INTENT_HEADER_KEYS) -> int:
    """Index of the last token of the LAST ``"intent"`` / ``"stance"`` JSON key header (``"intent":``) in
    ``input_ids``; the hidden state there summarises the decision before ``say`` is decoded."""
    ids = input_ids.tolist() if isinstance(input_ids, Tensor) else list(input_ids)
    if ids and isinstance(ids[0], list):
        ids = ids[0]
    best = -1
    text_so_far = ""
    for i, tok in enumerate(ids):
        text_so_far += tokenizer.decode([tok])
        tail = text_so_far[-24:].replace(" ", "")
        if any(tail.endswith(f'"{k}":') for k in keys):
            best = i
    if best < 0:
        raise ValueError(f"no {list(keys)} header found in the sequence")
    return best


@torch.no_grad()
def extract_intent_hidden_state(model: nn.Module, tokenizer: Any, input_ids: Tensor,
                                intent_span_end_idx: Optional[int | Sequence[int]] = None,
                                attention_mask: Optional[Tensor] = None) -> Tensor:
    """Float32 ``h_t [B, hidden]`` from the final decoder layer at ``intent_span_end_idx`` (auto-found when None).

    A forward hook captures the last layer's output (tuple or tensor) during one plain forward; the hook is
    always removed, even on error."""
    _path, layers = find_decoder_layers(model)
    captured: dict[str, Tensor] = {}

    def hook(_mod: nn.Module, _inp: Any, out: Any) -> None:
        captured["h"] = out[0] if isinstance(out, (tuple, list)) else out

    handle = layers[-1].register_forward_hook(hook)
    try:
        if input_ids.dim() == 1:
            input_ids = input_ids.unsqueeze(0)
        kw: dict[str, Any] = {"input_ids": input_ids}
        if attention_mask is not None:
            kw["attention_mask"] = attention_mask
        try:
            model(**kw, use_cache=False)
        except TypeError:
            model(**kw)
    finally:
        handle.remove()
    if "h" not in captured:
        raise RuntimeError("final decoder layer hook did not fire")
    hs = captured["h"]
    if hs.dim() == 2:
        hs = hs.unsqueeze(0)
    B = hs.shape[0]
    if intent_span_end_idx is None:
        idx = [find_intent_span_end(tokenizer, input_ids[b]) for b in range(B)]
    elif isinstance(intent_span_end_idx, int):
        idx = [intent_span_end_idx] * B
    else:
        idx = list(intent_span_end_idx)
    sel = torch.stack([hs[b, int(i)] for b, i in enumerate(idx)])
    return sel.float()


# --------------------------------------------------------------------------
# Bridged System 1
# --------------------------------------------------------------------------
@dataclass
class _LatentSlot:
    h: Tensor
    tick: int
    alpha: float = 0.0


class BridgedSystem1Wrapper(TorchSystem1Policy):
    """:class:`TorchSystem1Policy` whose FiLM conditioning blends in System 2's live latent.

    ``cond_used = (1 - a) * cond_symbolic + a * bridge(h_t, staleness)``; ``a`` ramps towards ``max_alpha`` with
    rate ``ramp`` per tick after each push (no step change -> no motor jerk) and is multiplied by
    ``exp(-staleness / stale_tau_ms)`` so an old latent hands control back to the symbolic cond.  The blended cond
    is written into the observation's cond slice too, so FiLM and trunk see one consistent intent."""

    def __init__(self, model: Any = None, checkpoint: Any = None, *, bridge: Optional[LatentFiLMBridge] = None,
                 max_alpha: float = 1.0, ramp: float = 0.2, stale_tau_ms: float = 1500.0, **kw: Any) -> None:
        super().__init__(model, checkpoint, **kw)
        if bridge is None:
            raise ValueError("BridgedSystem1Wrapper needs a LatentFiLMBridge")
        if bridge.cond_dim != COND_DIM:
            raise ValueError(f"bridge cond_dim {bridge.cond_dim} != COND_DIM {COND_DIM}")
        self.bridge = bridge.to(self.device).eval()
        self.max_alpha, self.ramp, self.stale_tau_ms = float(max_alpha), float(ramp), float(stale_tau_ms)
        self.latents: dict[str, _LatentSlot] = {}
        self.blend_log: list[dict[str, float]] = []
        self.name = (kw.get("name") or self.name) + "+Bridge"

    def push_latent(self, npc_id: str, h_t: Tensor | np.ndarray, tick: int) -> None:
        """System 2 hands over a fresh ``h_t`` decided at ``tick`` (keeps the current blend weight)."""
        h = torch.as_tensor(np.asarray(h_t) if not isinstance(h_t, Tensor) else h_t, dtype=torch.float32)
        h = h.reshape(-1).to(self.device)
        if h.shape[0] != self.bridge.s2_dim:
            raise ValueError(f"h_t has {h.shape[0]} dims, bridge expects {self.bridge.s2_dim}")
        prev = self.latents.get(npc_id)
        self.latents[npc_id] = _LatentSlot(h, int(tick), prev.alpha if prev is not None else 0.0)

    def clear_latent(self, npc_id: str) -> None:
        self.latents.pop(npc_id, None)

    def reset(self) -> None:
        super().reset()
        self.latents.clear()
        self.blend_log.clear()

    @torch.inference_mode()
    def blended_cond(self, ids: Sequence[str], ticks: Sequence[int], cond_t: Tensor) -> Tensor:
        rows = [k for k, i in enumerate(ids) if i in self.latents]
        if not rows:
            return cond_t
        slots = [self.latents[ids[k]] for k in rows]
        stale = torch.tensor([[max(0.0, (ticks[k] - s.tick) * TICK_MS)] for k, s in zip(rows, slots)],
                             device=self.device)
        film, _aux = self.bridge(torch.stack([s.h for s in slots]), stale)
        out = cond_t.clone()
        for j, (k, s) in enumerate(zip(rows, slots)):
            s.alpha = min(self.max_alpha, s.alpha + self.ramp * (self.max_alpha - s.alpha) + 1e-6)
            a = s.alpha * math.exp(-float(stale[j, 0]) / self.stale_tau_ms)
            out[k] = (1.0 - a) * cond_t[k] + a * film[j].to(cond_t.dtype)
            self.blend_log.append({"tick": float(ticks[k]), "alpha": a})
        if len(self.blend_log) > 4096:
            del self.blend_log[:2048]
        return out

    @torch.inference_mode()
    def _step_batch_impl(self, observations: Sequence[Any]) -> list[Any]:
        if not observations or not self.latents:
            return super()._step_batch_impl(observations)
        ids = [o.npc_id for o in observations]
        ticks = [int(o.tick) for o in observations]
        enc = self.encoder.encode_batch(observations)
        cond_t = torch.from_numpy(enc.cond).to(self.device)
        cond_b = self.blended_cond(ids, ticks, cond_t)
        self._override = (enc, cond_b)
        try:
            return super()._step_batch_impl(observations)
        finally:
            self._override = None

    def _encode(self, observations: Sequence[Any]) -> tuple[Tensor, Tensor]:
        ov = getattr(self, "_override", None)
        if ov is None:
            return super()._encode(observations)
        enc, cond_b = ov
        obs_t = torch.from_numpy(enc.obs).to(self.device).clone()
        obs_t[:, OBS_LAYOUT["cond"]] = cond_b.to(obs_t.dtype)
        return obs_t, cond_b


def save_bridge(bridge: LatentFiLMBridge, path: Any, *, stage: str, metrics: Optional[Mapping[str, Any]] = None,
                extra: Optional[Mapping[str, Any]] = None) -> Any:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": BRIDGE_FORMAT, "stage": stage, "config": bridge.config(),
                "state_dict": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
                "metrics": dict(metrics or {}), "extra": dict(extra or {}),
                "intent_vocab": list(INTENT_VOCAB), "stance_keys": list(STANCE_KEYS)}, p)
    return p


def load_bridge(path: Any, map_location: str = "cpu") -> tuple[LatentFiLMBridge, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    if payload.get("format") != BRIDGE_FORMAT:
        raise ValueError(f"{path}: not a {BRIDGE_FORMAT} checkpoint")
    b = LatentFiLMBridge(**payload["config"])
    b.load_state_dict(payload["state_dict"])
    return b.eval(), payload


__all__ = ["BRIDGE_FORMAT", "BridgedSystem1Wrapper", "LatentFiLMBridge", "arp_staleness_pe", "bridge_losses",
           "extract_intent_hidden_state", "find_decoder_layers", "find_intent_span_end", "load_bridge", "save_bridge"]

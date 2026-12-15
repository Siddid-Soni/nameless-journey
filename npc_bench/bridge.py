"""WP5 V2 latent cohesion bridge: System-2 hidden state ``h_t`` -> additive residual FiLM deltas on System 1.

* :class:`LatentFiLMBridge` consumes ``(h_t [B, 1024], staleness_ms [B], has_latent [B])``:
  - Bottleneck MLP: ``LayerNorm(1024) -> Linear(1024, 128) -> LayerNorm(128) -> SiLU -> Dropout(0.1)`` -> ``z_h``.
  - Staleness fusion: ``concat([z_h, PE(staleness_ms)]) -> Linear(128 + 16, 96) -> LayerNorm(96) -> SiLU -> Dropout(0.1)``.
  - Zero-initialized residual FiLM projection ``Linear(96, 4 * s1_hidden)`` producing additive deltas
    ``(d_gamma_in, d_beta_in, d_gamma_out, d_beta_out)`` applied directly onto :class:`GRUFiLMPolicy`'s
    ``film_in`` and ``film_out`` parameters, gated strictly by ``has_latent``.
  - Auxiliary symbolic alignment head ``align_head: 128 -> COND_DIM`` trained to predict the symbolic
    stance/intent conditioning vector from ``h_t`` so the bridge latent stays grounded.
  - Compact parameter count (``229,207`` params at defaults: ``< 250K``) and ``< 0.10 ms/frame`` CPU overhead
    for 25 NPCs.
* **Zero-Init Residual Guarantee:**
  1. At training step 0, ``delta_head`` weight & bias are exact ``0.0``, so V2 is bit-for-bit identical to V1
     (``max_abs_diff == 0.0``).
  2. For Tier-2 background NPCs or ticks before System 2 has spoken (``has_latent == 0``), all four deltas are
     multiplied by ``0.0``, so V2 cleanly falls back to ``s1_gru_v2`` with exact ``0.0`` degradation.
* :class:`BridgedSystem1Wrapper` is a :class:`TorchSystem1Policy` that accepts live ``(h_t, tick[, release_tick])``
  pushes from System 2, respects simulated bus latency via ``release_tick``, and applies the additive FiLM deltas
  smoothly onto ``GRUFiLMPolicy.step(..., film_deltas=...)`` (falling back to blended cond for non-GRU models).
* V3: a reflex crisis-override gate (:func:`is_crisis_reflex_obs`, egocentric only) zeroes stale pre-crisis
  latents the instant an ambush / survival crisis starts, and ``backend="onnx"`` runs a 4-input bridged ORT graph
  (:func:`npc_bench.s1_models.export_bridged_gru_onnx`) with a pure-NumPy bridge delta path.  ``s2_dim`` is any
  backbone width (1024 for Qwen3.5-0.8B, 2560 for Qwen3.5-4B).

``torch`` is required (this module is never imported by the pure-Python core).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import Tensor, nn

from .obs_encoder import COND_DIM, COND_LAYOUT, INTENT_VOCAB, OBS_LAYOUT
from .s1_policy_wrapper import TorchSystem1Policy
from .types import STANCE_KEYS, SalienceTier, SensoryChannel

BRIDGE_FORMAT = "npc-bench-wp5-bridge-v2"
LEGACY_BRIDGE_FORMAT = "npc-bench-wp5-bridge-v1"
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


class LatentFiLMBridge(nn.Module):
    """Lightweight residual FiLM bridge ``(h_t, staleness_ms, has_latent) -> (align_pred, aux_with_deltas)``."""

    def __init__(self, s2_dim: int = 1024, cond_dim: int = COND_DIM, s1_hidden: int = 192,
                 bottleneck: Optional[int] = None, width: int = 128, mix_dim: int = 96, pe_dim: int = 16,
                 dropout: float = 0.1, n_intents: int = len(INTENT_VOCAB), stance_dim: int = len(STANCE_KEYS)
                 ) -> None:
        super().__init__()
        bn = int(bottleneck if bottleneck is not None else width)
        self.s2_dim = int(s2_dim)
        self.cond_dim = int(cond_dim)
        self.s1_hidden = int(s1_hidden)
        self.bottleneck = bn
        self.width = bn
        self.mix_dim = int(mix_dim)
        self.pe_dim = int(pe_dim)
        self.dropout_p = float(dropout)
        self.n_intents = int(n_intents)
        self.stance_dim = int(stance_dim)

        # Bottleneck MLP: 1024 -> 128 (LayerNorm + SiLU + Dropout 0.1)
        self.h_norm = nn.LayerNorm(self.s2_dim)
        self.h_proj = nn.Linear(self.s2_dim, self.bottleneck)
        self.b_norm = nn.LayerNorm(self.bottleneck)
        self.act = nn.SiLU()
        self.drop = nn.Dropout(self.dropout_p)

        # Staleness fusion MLP: (128 + pe_dim) -> mix_dim
        self.mix_proj = nn.Linear(self.bottleneck + self.pe_dim, self.mix_dim)
        self.m_norm = nn.LayerNorm(self.mix_dim)

        # Zero-initialized residual FiLM delta head: produces (d_gamma_in, d_beta_in, d_gamma_out, d_beta_out)
        self.delta_head = nn.Linear(self.mix_dim, 4 * self.s1_hidden)
        nn.init.zeros_(self.delta_head.weight)
        nn.init.zeros_(self.delta_head.bias)

        # Auxiliary symbolic alignment head: 128 -> COND_DIM (grounds h_t in symbolic intent/stance space)
        self.align_head = nn.Linear(self.bottleneck, self.cond_dim)

    def config(self) -> dict[str, Any]:
        return {
            "s2_dim": self.s2_dim,
            "cond_dim": self.cond_dim,
            "s1_hidden": self.s1_hidden,
            "bottleneck": self.bottleneck,
            "mix_dim": self.mix_dim,
            "pe_dim": self.pe_dim,
            "dropout": self.dropout_p,
            "n_intents": self.n_intents,
            "stance_dim": self.stance_dim,
        }

    def count_params(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def encode_h(self, h_t: Tensor) -> Tensor:
        return self.drop(self.act(self.b_norm(self.h_proj(self.h_norm(h_t.float())))))

    def forward_deltas_from_zh(
        self,
        z_h: Tensor,
        staleness_ms: Tensor,
        has_latent: Optional[Tensor] = None,
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """Fast per-frame path when ``z_h = encode_h(h_t)`` is pre-cached at S2 push time."""
        pe = arp_staleness_pe(staleness_ms, self.pe_dim).to(z_h.dtype)
        z = self.drop(self.act(self.m_norm(self.mix_proj(torch.cat([z_h, pe], dim=-1)))))
        raw_deltas = self.delta_head(z)
        if has_latent is not None:
            mask = has_latent.to(device=raw_deltas.device, dtype=raw_deltas.dtype).reshape(-1, 1)
            raw_deltas = raw_deltas * mask
        return raw_deltas.chunk(4, dim=-1)  # type: ignore[return-value]

    def forward_deltas(
        self,
        h_t: Tensor,
        staleness_ms: Tensor,
        has_latent: Optional[Tensor] = None,
    ) -> tuple[tuple[Tensor, Tensor, Tensor, Tensor], dict[str, Tensor]]:
        """Return ``((d_gamma_in, d_beta_in, d_gamma_out, d_beta_out), aux)``.

        All four residual FiLM deltas are multiplied by ``has_latent`` (shape ``(B, 1)``), guaranteeing exact
        ``0.0`` deltas whenever ``has_latent == 0`` (Tier-2 crowd NPCs or pre-S2 ticks) or at training step 0.
        """
        dtype = h_t.dtype if h_t.is_floating_point() else torch.float32
        z_h = self.encode_h(h_t)
        dg_in, db_in, dg_out, db_out = (d.to(dtype) for d in self.forward_deltas_from_zh(z_h, staleness_ms, has_latent))
        align_pred = self.align_head(z_h).to(dtype)
        intent_sl = COND_LAYOUT["intent"]
        stance_sl = COND_LAYOUT["stance"]
        aux = {
            "align_pred": align_pred,
            "intent_logits": align_pred[:, intent_sl],
            "stance_pred": align_pred[:, stance_sl].clamp(0.0, 1.0),
            "d_gamma_in": dg_in,
            "d_beta_in": db_in,
            "d_gamma_out": dg_out,
            "d_beta_out": db_out,
        }
        return (dg_in, db_in, dg_out, db_out), aux

    def forward(
        self,
        h_t: Tensor,
        staleness_ms: Tensor,
        has_latent: Optional[Tensor] = None,
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """Return ``(align_pred [B, COND_DIM], aux)`` where ``aux`` also carries the four FiLM deltas."""
        _deltas, aux = self.forward_deltas(h_t, staleness_ms, has_latent)
        return aux["align_pred"], aux


def bridge_losses(
    bridge_out: tuple[Tensor, Mapping[str, Tensor]],
    cond_symbolic: Tensor,
    intent_idx: Optional[Tensor] = None,
    stance: Optional[Tensor] = None,
    has_latent: Optional[Tensor] = None,
) -> dict[str, Tensor]:
    """Symbolic alignment losses computed over frames with ``has_latent > 0`` (safe zero when all masked)."""
    align_pred, aux = bridge_out
    if has_latent is not None:
        m = (has_latent.reshape(-1) > 0.5)
        if not bool(m.any()):
            z = align_pred.sum() * 0.0
            return {"cond_mse": z, "align": z}
        align_pred = align_pred[m]
        cond_symbolic = cond_symbolic[m]
        intent_logits = aux["intent_logits"][m]
        stance_pred = aux["stance_pred"][m]
        if intent_idx is not None:
            intent_idx = intent_idx[m]
        if stance is not None:
            stance = stance[m]
    else:
        intent_logits = aux["intent_logits"]
        stance_pred = aux["stance_pred"]

    cond_mse = nn.functional.mse_loss(align_pred, cond_symbolic)
    out: dict[str, Tensor] = {"cond_mse": cond_mse}
    total = cond_mse
    if stance is not None:
        out["stance_mse"] = nn.functional.mse_loss(align_pred[:, COND_LAYOUT["stance"]], stance)
        total = total + 0.5 * out["stance_mse"]
    out["align"] = total
    return out


# --------------------------------------------------------------------------
# Final-layer hidden-state extraction (offline helper)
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
# Reflex crisis detection (pure egocentric: System1Observation only, never World)
# --------------------------------------------------------------------------
CRISIS_ATTACK_WINDOW_TICKS = 18
CRISIS_HAZARD_MARGIN_M = 2.5


def is_crisis_reflex_obs(obs: Any) -> tuple[bool, int]:
    """``(True, onset_tick)`` when an NPC's own observation demands an immediate motor reflex, else ``(False, -1)``.

    Reads only :class:`System1Observation` fields (the epistemic wall is preserved):

    * a believed attack at most ``18`` ticks old (onset = the attack tick),
    * a direct-visual ``attacked`` percept this tick,
    * an active ``SalienceTier.SURVIVAL`` activity,
    * an uncontained believed hazard within ``radius + 2.5`` m of ``self_pos``.
    """
    tick = int(obs.tick)
    beliefs = obs.beliefs
    att = getattr(beliefs, "attacked", None)
    if att is not None and 0 <= tick - int(att.tick) <= CRISIS_ATTACK_WINDOW_TICKS:
        return True, int(att.tick)
    for p in obs.percepts:
        if p.channel is SensoryChannel.DIRECT_VISUAL and p.payload.get("kind") == "attacked":
            return True, tick
    if obs.activity.tier >= SalienceTier.SURVIVAL:
        return True, tick
    hazards = getattr(beliefs, "hazards", None)
    if hazards:
        sx, sy = obs.self_pos
        for hz in hazards.values():
            if not hz.contained and math.hypot(hz.position[0] - sx, hz.position[1] - sy) <= hz.radius + CRISIS_HAZARD_MARGIN_M:
                return True, tick
    return False, -1


# --------------------------------------------------------------------------
# Bridged System 1 (additive residual FiLM deltas with exact V1 zero-init & Tier-2 fallback)
# --------------------------------------------------------------------------
@dataclass
class _LatentSlot:
    h: Tensor
    z_h: Tensor
    tick: int
    release_tick: int
    alpha: float = 0.0
    z_h_np: Optional[np.ndarray] = None


class _BridgeNumpy:
    """Frozen float32 NumPy copy of an ``eval()`` :class:`LatentFiLMBridge` (no dropout) for the 30 Hz hot path."""

    def __init__(self, bridge: LatentFiLMBridge) -> None:
        sd = {k: v.detach().to("cpu", torch.float32).numpy().copy() for k, v in bridge.state_dict().items()}
        bn = bridge.bottleneck
        self.s2_dim, self.s1_hidden, self.pe_dim = bridge.s2_dim, bridge.s1_hidden, bridge.pe_dim
        self.h_norm = (sd["h_norm.weight"], sd["h_norm.bias"], float(bridge.h_norm.eps))
        self.h_proj_T = np.ascontiguousarray(sd["h_proj.weight"].T)
        self.h_proj_b = sd["h_proj.bias"]
        self.b_norm = (sd["b_norm.weight"], sd["b_norm.bias"], float(bridge.b_norm.eps))
        w_mix = sd["mix_proj.weight"]
        self.mix_z_T = np.ascontiguousarray(w_mix[:, :bn].T)
        self.mix_pe_T = np.ascontiguousarray(w_mix[:, bn:].T)
        self.mix_b = sd["mix_proj.bias"]
        self.m_norm = (sd["m_norm.weight"], sd["m_norm.bias"], float(bridge.m_norm.eps))
        self.delta_T = np.ascontiguousarray(sd["delta_head.weight"].T)
        self.delta_b = sd["delta_head.bias"]
        self.zero_head = not (np.any(self.delta_T) or np.any(self.delta_b))
        k = torch.arange(self.pe_dim // 2, dtype=torch.float32)
        self.pe_w = (0.5 * math.pi * torch.pow(2.0, k)).numpy().reshape(1, -1)
        self.pe_max = np.float32(STALENESS_MAX_MS)

    @staticmethod
    def _layer_norm(x: np.ndarray, p: tuple[np.ndarray, np.ndarray, float]) -> np.ndarray:
        mu = x.mean(axis=-1, keepdims=True)
        xc = x - mu
        var = (xc * xc).mean(axis=-1, keepdims=True)
        return xc / np.sqrt(var + np.float32(p[2])) * p[0] + p[1]

    @staticmethod
    def _silu(x: np.ndarray) -> np.ndarray:
        return x / (np.float32(1.0) + np.exp(-np.clip(x, -60.0, 60.0)))

    def encode_h(self, h: np.ndarray) -> np.ndarray:
        x = self._layer_norm(np.asarray(h, dtype=np.float32).reshape(-1, self.s2_dim), self.h_norm)
        return self._silu(self._layer_norm(x @ self.h_proj_T + self.h_proj_b, self.b_norm))

    def staleness_pe(self, staleness_ms: np.ndarray) -> np.ndarray:
        s = np.nan_to_num(np.asarray(staleness_ms, dtype=np.float32).reshape(-1, 1), nan=self.pe_max,
                          posinf=self.pe_max)
        s = np.clip(s, np.float32(0.0), self.pe_max) / self.pe_max
        ang = s * self.pe_w
        out = np.empty((s.shape[0], self.pe_dim), dtype=np.float32)
        out[:, 0::2] = np.sin(ang)
        out[:, 1::2] = np.cos(ang)
        return out

    def deltas_from_zh(self, z_h: np.ndarray, staleness_ms: np.ndarray) -> np.ndarray:
        """``(m, bottleneck) -> (m, 4 * s1_hidden)`` packed ``(dg_in, db_in, dg_out, db_out)`` deltas."""
        if self.zero_head:
            return np.zeros((z_h.shape[0], 4 * self.s1_hidden), dtype=np.float32)
        x = z_h @ self.mix_z_T + self.staleness_pe(staleness_ms) @ self.mix_pe_T + self.mix_b
        return self._silu(self._layer_norm(x, self.m_norm)) @ self.delta_T + self.delta_b


class BridgedSystem1Wrapper(TorchSystem1Policy):
    """:class:`TorchSystem1Policy` applying additive residual FiLM deltas from :class:`LatentFiLMBridge`.

    * Supports latency-accurate ``release_tick`` so newly decided System-2 latents are held until the exact
      tick the corresponding :class:`IntentPacket` is released from ``SharedIntentBus``.
    * For NPCs without an active latent (Tier-2 background crowd or pre-S2 ticks), ``has_latent = 0`` -> exact
      ``0.0`` FiLM deltas -> bit-for-bit fallback to ``s1_gru_v2``.
    * At training step 0 (zero-initialized ``delta_head``), all four FiLM deltas are exact ``0.0`` -> bit-for-bit
      identical to V1 (``max_abs_diff == 0.0``).
    * **Reflex crisis-override gate** (``crisis_override=True``): when an NPC's own observation shows a reflex
      crisis (:func:`is_crisis_reflex_obs`) and its active latent was decided before the crisis onset, that stale
      pre-crisis ``h_t`` gets FiLM weight ``0.0`` immediately (pending stale latents are pruned), so S1's
      unbridged interrupt / dodge reflex is never suppressed by calm-conversation deltas.  A fresh post-crisis
      ``h_t`` ramps back in from ``alpha = 0``.
    * ``backend="onnx"``: a 4-input :class:`~npc_bench.s1_models.BridgedGRUExportWrapper` ORT session plus a pure
      NumPy bridge delta path (no torch tensors on the 30 Hz hot path).
    """

    def __init__(self, model: Any = None, checkpoint: Any = None, *, bridge: Optional[LatentFiLMBridge] = None,
                 max_alpha: float = 1.0, ramp: float = 0.25, stale_tau_ms: float = 2000.0,
                 crisis_override: bool = True, bridge_np: Optional[_BridgeNumpy] = None, **kw: Any) -> None:
        super().__init__(model, checkpoint, **kw)
        if bridge is None:
            raise ValueError("BridgedSystem1Wrapper needs a LatentFiLMBridge")
        if bridge.cond_dim != COND_DIM:
            raise ValueError(f"bridge cond_dim {bridge.cond_dim} != COND_DIM {COND_DIM}")
        self._bridge_device = self.device if self.device is not None else torch.device("cpu")
        self.bridge = bridge.to(self._bridge_device).eval()
        if self.backend == "onnx":
            if len(self._ort_in_names) < 4:
                raise ValueError("backend='onnx' needs a bridged ONNX export with inputs (obs, cond, state, "
                                 "film_deltas); see npc_bench.s1_models.export_bridged_gru_onnx")
            if self._hidden_dim != bridge.s1_hidden:
                raise ValueError(f"ONNX hidden {self._hidden_dim} != bridge s1_hidden {bridge.s1_hidden}")
        self._bridge_np = bridge_np if bridge_np is not None else _BridgeNumpy(self.bridge)
        self.max_alpha, self.ramp, self.stale_tau_ms = float(max_alpha), float(ramp), float(stale_tau_ms)
        self.crisis_override = bool(crisis_override)
        self.latents: dict[str, _LatentSlot] = {}
        self.pending_latents: dict[str, list[_LatentSlot]] = {}
        self._crisis_onset_tick: dict[str, int] = {}
        self.crisis_log: list[dict[str, Any]] = []
        self.blend_log: list[dict[str, float]] = []
        self._active_film_deltas: Optional[tuple[Tensor, Tensor, Tensor, Tensor]] = None
        self._delta_full_buf: Optional[Tensor] = None
        self._delta_buf_n: int = 0
        self._np_delta_buf: Optional[np.ndarray] = None
        self._np_zero_buf: Optional[np.ndarray] = None
        if not kw.get("name"):
            self.name = self.name + "+Bridge"

    # ------------------------------------------------------------------ factory
    @classmethod
    def factory(cls, checkpoint: Any, bridge_ckpt: Any, *, backend: str = "torch",  # type: ignore[override]
                onnx_path: Any = None, device: str = "cpu", **kwargs: Any) -> Any:
        """Load the S1 model (or ORT session) and the bridge once; ``lambda seed: BridgedSystem1Wrapper(...)``."""
        from pathlib import Path

        from .s1_policy_wrapper import _build_ort_session
        kw = dict(kwargs)
        backend = str(backend).lower()
        bridge = bridge_ckpt if isinstance(bridge_ckpt, LatentFiLMBridge) else load_bridge(bridge_ckpt, "cpu")[0]
        payload: dict[str, Any] = {}
        model: Any = None
        if backend == "onnx":
            if onnx_path is None:
                raise ValueError("factory(..., backend='onnx') requires onnx_path (a bridged ONNX export)")
            if checkpoint is not None:
                payload = torch.load(Path(checkpoint), map_location="cpu", weights_only=False)
            kw["ort_session"] = _build_ort_session(onnx_path, num_threads=int(kw.get("ort_threads", 1)))
        else:
            from .s1_models import load_checkpoint
            if checkpoint is None:
                raise ValueError("factory() requires a System-1 checkpoint")
            model, payload = load_checkpoint(checkpoint, map_location=device)
            bridge = bridge.to(device)
        if kw.get("interrupt_threshold") is None:
            th = payload.get("extra", {}).get("interrupt_threshold")
            if th is None:
                th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
            kw["interrupt_threshold"] = float(th)
        if kw.get("misc_loss") is None:
            kw["misc_loss"] = str(payload.get("extra", {}).get("misc_loss", "ce" if payload else "mse"))
        bridge.eval()
        bnp = _BridgeNumpy(bridge)
        return lambda seed: cls(model, None, bridge=bridge, seed=seed, backend=backend, device=device,
                                bridge_np=bnp, **kw)

    def refresh_bridge_cache(self) -> None:
        """Re-snapshot the NumPy bridge weights (call after mutating ``self.bridge`` in place)."""
        self._bridge_np = _BridgeNumpy(self.bridge.eval())

    # ------------------------------------------------------------------ latents
    def push_latent(self, npc_id: str, h_t: Tensor | np.ndarray, tick: int,
                    release_tick: Optional[int] = None) -> None:
        """System 2 hands over a fresh ``h_t`` decided at ``tick`` (released at ``release_tick``)."""
        if self.backend == "onnx":
            h_np = (h_t.detach().cpu().numpy() if isinstance(h_t, Tensor) else np.asarray(h_t))
            h_np = h_np.astype(np.float32, copy=False).reshape(-1)
            if h_np.shape[0] != self.bridge.s2_dim:
                raise ValueError(f"h_t has {h_np.shape[0]} dims, bridge expects {self.bridge.s2_dim}")
            z_np = self._bridge_np.encode_h(h_np)[0]
            h = torch.from_numpy(h_np)
            z_h = torch.from_numpy(z_np)
        else:
            h = torch.as_tensor(np.asarray(h_t) if not isinstance(h_t, Tensor) else h_t, dtype=torch.float32)
            h = h.reshape(-1).to(self._bridge_device)
            if h.shape[0] != self.bridge.s2_dim:
                raise ValueError(f"h_t has {h.shape[0]} dims, bridge expects {self.bridge.s2_dim}")
            with torch.inference_mode():
                z_h = self.bridge.encode_h(h.unsqueeze(0)).squeeze(0)
            z_np = z_h.detach().to("cpu", torch.float32).numpy()
        rt = int(tick if release_tick is None else release_tick)
        prev = self.latents.get(npc_id)
        slot = _LatentSlot(h, z_h, int(tick), rt, prev.alpha if prev is not None else 0.0, z_np)
        if rt <= int(tick):
            self.latents[npc_id] = slot
        else:
            q = self.pending_latents.setdefault(npc_id, [])
            q.append(slot)

    def _release_pending(self, ids: Sequence[str], ticks: Sequence[int]) -> None:
        if not self.pending_latents:
            return
        for nid, tk in zip(ids, ticks):
            q = self.pending_latents.get(nid)
            if not q:
                continue
            released: Optional[_LatentSlot] = None
            keep: list[_LatentSlot] = []
            for slot in q:
                if tk >= slot.release_tick:
                    released = slot
                else:
                    keep.append(slot)
            if released is not None:
                prev = self.latents.get(nid)
                released.alpha = prev.alpha if prev is not None else 0.0
                self.latents[nid] = released
            if keep:
                self.pending_latents[nid] = keep
            else:
                self.pending_latents.pop(nid, None)

    def clear_latent(self, npc_id: str) -> None:
        self.latents.pop(npc_id, None)
        self.pending_latents.pop(npc_id, None)
        self._crisis_onset_tick.pop(npc_id, None)

    def reset(self) -> None:
        super().reset()
        self.latents.clear()
        self.pending_latents.clear()
        self._crisis_onset_tick.clear()
        self.crisis_log.clear()
        self.blend_log.clear()
        self._active_film_deltas = None

    # ------------------------------------------------------------ crisis gate
    def _crisis_gate(self, observations: Sequence[Any]) -> set[str]:
        """Track crisis onsets (rising edges) and return the NPC ids whose active latent is stale pre-crisis.

        Only NPCs holding an active / pending latent (or an open onset) are inspected: everyone else already
        runs with exact-zero deltas.  Stale pending latents (``slot.tick < onset``) are pruned."""
        gated: set[str] = set()
        onsets = self._crisis_onset_tick
        for o in observations:
            nid = o.npc_id
            if nid not in self.latents and nid not in self.pending_latents and nid not in onsets:
                continue
            reflex, reflex_tick = is_crisis_reflex_obs(o)
            if reflex or o.activity.tier >= SalienceTier.CRISIS_SOCIAL:
                onset = onsets.get(nid)
                if onset is None:
                    onset = reflex_tick if reflex else int(o.tick)
                    onsets[nid] = onset
            else:
                onsets.pop(nid, None)
                continue
            if not reflex:
                continue
            q = self.pending_latents.get(nid)
            if q:
                keep = [s for s in q if s.tick >= onset]
                if keep:
                    self.pending_latents[nid] = keep
                else:
                    self.pending_latents.pop(nid, None)
            slot = self.latents.get(nid)
            if slot is not None and slot.tick < onset:
                slot.alpha = 0.0
                gated.add(nid)
                if len(self.crisis_log) < 4096:
                    self.crisis_log.append({"npc": nid, "tick": int(o.tick), "onset": int(onset),
                                            "latent_tick": int(slot.tick)})
        return gated

    def _active_weights(self, ids: Sequence[str], ticks: Sequence[int], observations: Optional[Sequence[Any]]
                        ) -> tuple[list[int], list[_LatentSlot], list[float], list[float]]:
        """Release due latents, apply the crisis gate, advance ramps; return ``(rows, slots, stale_ms, weights)``
        for rows with a non-zero blend weight."""
        self._release_pending(ids, ticks)
        gated: set[str] = set()
        if observations is not None and self.crisis_override and (self.latents or self.pending_latents
                                                                  or self._crisis_onset_tick):
            gated = self._crisis_gate(observations)
        rows: list[int] = []
        slots: list[_LatentSlot] = []
        stale_vals: list[float] = []
        weights: list[float] = []
        latents = self.latents
        for k, nid in enumerate(ids):
            s = latents.get(nid)
            if s is None:
                continue
            if nid in gated:
                self.blend_log.append({"tick": float(ticks[k]), "alpha": 0.0})
                continue
            st_ms = max(0.0, (ticks[k] - s.tick) * TICK_MS)
            s.alpha = min(self.max_alpha, s.alpha + self.ramp * (self.max_alpha - s.alpha) + 1e-6)
            a = s.alpha * math.exp(-st_ms / self.stale_tau_ms)
            self.blend_log.append({"tick": float(ticks[k]), "alpha": a})
            rows.append(k)
            slots.append(s)
            stale_vals.append(st_ms)
            weights.append(a)
        if len(self.blend_log) > 4096:
            del self.blend_log[:2048]
        return rows, slots, stale_vals, weights

    # ------------------------------------------------------------ delta paths
    @torch.inference_mode()
    def compute_film_deltas(
        self,
        ids: Sequence[str],
        ticks: Sequence[int],
        observations: Optional[Sequence[Any]] = None,
    ) -> Optional[tuple[Tensor, Tensor, Tensor, Tensor]]:
        """PyTorch path: ``(dg_in, db_in, dg_out, db_out)`` each ``(N, H)``, or ``None`` when every row is zero."""
        rows, slots, stale_vals, w_list = self._active_weights(ids, ticks, observations)
        if not rows:
            return None
        dev = self._bridge_device
        n = len(ids)
        H = self.bridge.s1_hidden
        zh_batch = torch.stack([s.z_h.to(dev) for s in slots])
        stale_t = torch.tensor(stale_vals, dtype=torch.float32, device=dev)
        dg_i, db_i, dg_o, db_o = self.bridge.forward_deltas_from_zh(zh_batch, stale_t, None)
        weights = torch.tensor(w_list, dtype=dg_i.dtype, device=dev).unsqueeze(1)

        if self._delta_full_buf is None or self._delta_buf_n != n:
            self._delta_full_buf = torch.zeros((4, n, H), dtype=dg_i.dtype, device=dev)
            self._delta_buf_n = n
        else:
            self._delta_full_buf.zero_()
        buf = self._delta_full_buf
        if len(rows) == n:
            buf[0].copy_(dg_i * weights)
            buf[1].copy_(db_i * weights)
            buf[2].copy_(dg_o * weights)
            buf[3].copy_(db_o * weights)
        else:
            buf[0, rows] = dg_i * weights
            buf[1, rows] = db_i * weights
            buf[2, rows] = dg_o * weights
            buf[3, rows] = db_o * weights
        return (buf[0], buf[1], buf[2], buf[3])

    def _compute_film_deltas_np(self, ids: Sequence[str], ticks: Sequence[int],
                                observations: Optional[Sequence[Any]] = None) -> Optional[np.ndarray]:
        """Pure-NumPy path: packed ``(N, 4 * H)`` float32 deltas (only active rows computed), or ``None`` when
        every row is exactly zero (Tier-2 crowd / no latent / crisis-gated)."""
        rows, slots, stale_vals, w_list = self._active_weights(ids, ticks, observations)
        if not rows:
            return None
        n = len(ids)
        bnp = self._bridge_np
        if self._np_delta_buf is None or self._np_delta_buf.shape[0] != n:
            self._np_delta_buf = np.zeros((n, 4 * bnp.s1_hidden), dtype=np.float32)
        else:
            self._np_delta_buf.fill(0.0)
        if bnp.zero_head:
            return self._np_delta_buf
        zh = np.stack([s.z_h_np if s.z_h_np is not None else s.z_h.detach().cpu().numpy() for s in slots])
        d = bnp.deltas_from_zh(zh, np.asarray(stale_vals, dtype=np.float32))
        d *= np.asarray(w_list, dtype=np.float32).reshape(-1, 1)
        if len(rows) == n:
            self._np_delta_buf[:] = d
        else:
            self._np_delta_buf[rows] = d
        return self._np_delta_buf

    def _zero_deltas_np(self, n: int) -> np.ndarray:
        if self._np_zero_buf is None or self._np_zero_buf.shape[0] != n:
            self._np_zero_buf = np.zeros((n, 4 * self._bridge_np.s1_hidden), dtype=np.float32)
        return self._np_zero_buf

    # ------------------------------------------------------------------ step
    def _step_batch_impl(self, observations: Sequence[Any]) -> list[Any]:
        if not observations:
            return []
        if self.backend == "onnx":
            return self._step_batch_onnx(observations)
        if not self.latents and not self.pending_latents:
            return super()._step_batch_impl(observations)
        ids = tuple(o.npc_id for o in observations)
        ticks = [int(o.tick) for o in observations]
        with torch.inference_mode():
            deltas = self.compute_film_deltas(ids, ticks, observations)
            if deltas is None or getattr(self.model, "arch", None) != "gru":
                return super()._step_batch_impl(observations)
            self._ensure_roster(ids)
            obs_t, cond_t = self._encode(observations)
            state = self._h_buf if self.recurrent else None
            chunk, logit, new_state = self.model.step(obs_t, cond_t, state, film_deltas=deltas)
            if new_state is not None:
                self._h_buf = new_state
            chunk_np = chunk.detach().cpu().numpy()
            probs = torch.sigmoid(logit.detach()).cpu().numpy()
        return self._decode_actions(observations, chunk_np, probs)

    def _step_batch_onnx(self, observations: Sequence[Any]) -> list[Any]:
        ids = tuple(o.npc_id for o in observations)
        self._ensure_roster(ids)
        n = len(observations)
        enc = self.encoder.encode_batch(observations)
        deltas: Optional[np.ndarray] = None
        if self.latents or self.pending_latents:
            deltas = self._compute_film_deltas_np(ids, [int(o.tick) for o in observations], observations)
        if deltas is None:
            deltas = self._zero_deltas_np(n)
        names = self._ort_in_names
        res = self.ort_session.run(self._ort_out_names, {names[0]: enc.obs, names[1]: enc.cond,
                                                         names[2]: self._h_buf, names[3]: deltas})
        self._h_buf = res[2]
        probs = 1.0 / (1.0 + np.exp(-np.clip(res[1], -40.0, 40.0)))
        return self._decode_actions(observations, res[0], probs)


def save_bridge(bridge: LatentFiLMBridge, path: Any, *, stage: str, metrics: Optional[Mapping[str, Any]] = None,
                extra: Optional[Mapping[str, Any]] = None) -> Any:
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": BRIDGE_FORMAT, "stage": stage, "config": bridge.config(),
                "params": bridge.count_params(),
                "state_dict": {k: v.detach().cpu() for k, v in bridge.state_dict().items()},
                "metrics": dict(metrics or {}), "extra": dict(extra or {}),
                "intent_vocab": list(INTENT_VOCAB), "stance_keys": list(STANCE_KEYS)}, p)
    return p


def load_bridge(path: Any, map_location: str = "cpu") -> tuple[LatentFiLMBridge, dict[str, Any]]:
    payload = torch.load(path, map_location=map_location, weights_only=False)
    fmt = payload.get("format")
    if fmt not in (BRIDGE_FORMAT, LEGACY_BRIDGE_FORMAT):
        raise ValueError(f"{path}: not a {BRIDGE_FORMAT} checkpoint")
    b = LatentFiLMBridge(**payload["config"])
    b.load_state_dict(payload["state_dict"])
    return b.eval(), payload


__all__ = ["BRIDGE_FORMAT", "BridgedSystem1Wrapper", "LatentFiLMBridge", "arp_staleness_pe", "bridge_losses",
           "extract_intent_hidden_state", "find_decoder_layers", "find_intent_span_end", "is_crisis_reflex_obs",
           "load_bridge", "save_bridge"]

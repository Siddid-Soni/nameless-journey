"""Swappable 5-style + dynamic-affect activation steering bank for the local System-2 brain.

A :class:`PersonaBank` stores, per target decoder layer of one specific backbone:

* ``style_vectors[style][layer]``: unit-norm ``[H]`` contrast directions ``normalize(mu_style - mu_global)`` for the
  five canon speech styles (``terse_blunt``, ``warm_colloquial``, ``dry_sarcastic``, ``nervous_rambler``,
  ``formal_procedural``);
* ``affect_vectors[key][layer]``: unit-norm ``impatience_stress`` (high-friction minus calm rows) and
  ``warmth_trust`` (duty-bound / warm minus self-interested / cold rows) directions;
* optional ``base_lived[layer]`` ("lived-in NPC voice" minus neutral English) with ``base_alpha`` (default 0);
* optional swappable rank-``r`` MLP ``down_proj`` additive deltas ``style_lowrank[style][layer] = (A [H, r],
  B [r, intermediate])`` so ``down_proj(x) += scale * (x @ B.T) @ A.T``;
* ``vector_norms``: the natural (pre-normalisation) magnitude of every contrast so ``alpha = 1`` reproduces one
  typical train-set style / affect offset;
* ``calibration``: the neutral-English KL sweep, recommended safe alphas and train-world provenance.

:class:`PersonaBankController` attaches lightweight forward hooks (decoder-layer outputs for residual vectors,
``layer.mlp.down_proj`` for the low-rank deltas) ONLY on ``bank.target_layers``.  Base weights are never mutated,
so it works on bf16 / fp16 / bitsandbytes 4-bit models alike.  Hooks read persistent per-layer delta buffers that
:meth:`PersonaBankController.set_context` updates *in place*: a ``torch.compile``-d decode step therefore sees the
same tensors (shape / dtype / device guards stay valid) and switching style or affect never triggers a recompile;
the only guarded Python state is the active / inactive flag (at most two graph variants).

:func:`parse_l3_persona_context` is a pure-Python regex helper; this module imports ``torch`` lazily so that helper
stays usable from the torch-free core test environment.  The pure-Python core never imports this module at top
level (``LocalSystem2Brain`` imports it lazily inside its HF backend).
"""
from __future__ import annotations

import contextlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterator, Mapping, Optional, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from torch import Tensor, nn

PERSONA_BANK_FORMAT = "npc-bench-persona-bank-v1"
CANON_STYLES: tuple[str, ...] = ("terse_blunt", "warm_colloquial", "dry_sarcastic", "nervous_rambler",
                                 "formal_procedural")
AFFECT_KEYS: tuple[str, ...] = ("impatience_stress", "warmth_trust")
PERSONA_MODES: tuple[str, ...] = ("residual", "lowrank", "both")
L3_TAG = "[L3_PRIVATE_TAIL]"

#: Row-grouping thresholds shared by the bank builder and the runtime affect coefficient.
HIGH_FRICTION_PATIENCE = 0.7
HIGH_FRICTION_STRESS = 0.35

_STYLE_RE = re.compile(r"^[ \t]*speech_style:[ \t]*([A-Za-z_]+)", re.M)
_STATE_RE = re.compile(r"internal_state:[ \t]*stress=[ \t]*(-?\d+(?:\.\d+)?)[ \t]*,[ \t]*patience=[ \t]*(-?\d+(?:\.\d+)?)")
_LEAN_RE = re.compile(r"leaning:[^\n]*\((duty-bound|self-interested)\)")
_MEMORY_RE = re.compile(r"^[ \t]*player_memory:[ \t]*([^\n]*)", re.M)
_HOSTILE_MEMORY = ("hostile", "grudge", "threat", "robbed", "shoved", "attacked", "cheated")


# --------------------------------------------------------------------------
# Pure-Python L3 parsing
# --------------------------------------------------------------------------
def _l3_block(user_text: str) -> str:
    idx = user_text.rfind(L3_TAG)
    return user_text[idx:] if idx >= 0 else user_text


def parse_l3_persona_context(user_text: str) -> dict[str, Any]:
    """Persona context from a user message's L3 block (pure regex, no torch).

    Returns ``{"speech_style": Optional[str], "stress": float, "patience": float, "polarity": int,
    "hostile_memory": bool}``: ``speech_style`` is one of :data:`CANON_STYLES` or ``None``; ``stress`` defaults
    to ``0.0``, ``patience`` to ``1.0``; ``polarity`` is ``+1`` for ``(duty-bound)`` leaning and ``-1`` for
    ``(self-interested)`` (``+1`` when absent).
    """
    block = _l3_block(str(user_text or ""))
    style: Optional[str] = None
    m = _STYLE_RE.search(block)
    if m and m.group(1) in CANON_STYLES:
        style = m.group(1)
    stress, patience = 0.0, 1.0
    m = _STATE_RE.search(block)
    if m:
        stress, patience = float(m.group(1)), float(m.group(2))
    polarity = 1
    m = _LEAN_RE.search(block)
    if m and m.group(1) == "self-interested":
        polarity = -1
    mem = _MEMORY_RE.search(block)
    hostile = bool(mem and any(w in mem.group(1).lower() for w in _HOSTILE_MEMORY))
    return {"speech_style": style, "stress": stress, "patience": patience, "polarity": polarity,
            "hostile_memory": hostile}


def friction_coefficient(stress: float, patience: float) -> float:
    """Continuous ``[0, 1]`` impatience/stress intensity (0.5 exactly at the builder's high-friction thresholds)."""
    a = float(stress) / (2.0 * HIGH_FRICTION_STRESS)
    b = (1.0 - float(patience)) / (2.0 * (1.0 - HIGH_FRICTION_PATIENCE))
    return max(0.0, min(1.0, max(a, b)))


def is_high_friction(ctx: Mapping[str, Any]) -> bool:
    return (float(ctx.get("patience", 1.0)) < HIGH_FRICTION_PATIENCE
            or float(ctx.get("stress", 0.0)) > HIGH_FRICTION_STRESS or bool(ctx.get("hostile_memory")))


def is_calm(ctx: Mapping[str, Any]) -> bool:
    return (float(ctx.get("patience", 1.0)) >= 0.85 and float(ctx.get("stress", 0.0)) <= 0.15
            and not ctx.get("hostile_memory"))


# --------------------------------------------------------------------------
# Bank
# --------------------------------------------------------------------------
def _unit(v: "Tensor") -> "Tensor":
    import torch
    v = v.detach().float().cpu().reshape(-1)
    n = float(torch.linalg.vector_norm(v))
    if n <= 1e-12:
        return torch.zeros_like(v)
    return v if abs(n - 1.0) < 1e-6 else v / n      # idempotent: save -> load is bit-exact


@dataclass
class PersonaBank:
    model_name: str
    hidden_size: int
    target_layers: list[int]
    base_lived: dict[int, "Tensor"] = field(default_factory=dict)
    base_alpha: float = 0.0
    style_vectors: dict[str, dict[int, "Tensor"]] = field(default_factory=dict)
    affect_vectors: dict[str, dict[int, "Tensor"]] = field(default_factory=dict)
    style_lowrank: dict[str, dict[int, tuple["Tensor", "Tensor"]]] = field(default_factory=dict)
    vector_norms: dict[str, dict[int, float]] = field(default_factory=dict)
    calibration: dict[str, Any] = field(default_factory=dict)
    format: str = PERSONA_BANK_FORMAT

    def __post_init__(self) -> None:
        self.target_layers = sorted(int(x) for x in self.target_layers)
        self.base_lived = {int(k): _unit(v) for k, v in self.base_lived.items()}
        self.style_vectors = {s: {int(k): _unit(v) for k, v in d.items()} for s, d in self.style_vectors.items()}
        self.affect_vectors = {a: {int(k): _unit(v) for k, v in d.items()} for a, d in self.affect_vectors.items()}
        self.style_lowrank = {s: {int(k): (ab[0].detach().float().cpu(), ab[1].detach().float().cpu())
                                  for k, ab in d.items()} for s, d in self.style_lowrank.items()}
        self.vector_norms = {k: {int(l): float(x) for l, x in d.items()} for k, d in self.vector_norms.items()}
        self.validate()

    # ---------------------------------------------------------------- checks
    def validate(self) -> None:
        if self.format != PERSONA_BANK_FORMAT:
            raise ValueError(f"unsupported persona bank format {self.format!r} (want {PERSONA_BANK_FORMAT!r})")
        layers = set(self.target_layers)
        bad_styles = set(self.style_vectors) - set(CANON_STYLES)
        if bad_styles:
            raise ValueError(f"unknown speech styles {sorted(bad_styles)}; expected subset of {CANON_STYLES}")
        bad_aff = set(self.affect_vectors) - set(AFFECT_KEYS)
        if bad_aff:
            raise ValueError(f"unknown affect keys {sorted(bad_aff)}; expected subset of {AFFECT_KEYS}")
        groups = [self.base_lived, *self.style_vectors.values(), *self.affect_vectors.values()]
        for g in groups:
            for l, v in g.items():
                if l not in layers:
                    raise ValueError(f"vector for layer {l} not in target_layers {self.target_layers}")
                if tuple(v.shape) != (self.hidden_size,):
                    raise ValueError(f"vector shape {tuple(v.shape)} != ({self.hidden_size},)")
        for s, d in self.style_lowrank.items():
            if s not in CANON_STYLES:
                raise ValueError(f"unknown low-rank style {s!r}")
            for l, (a, b) in d.items():
                if l not in layers:
                    raise ValueError(f"low-rank delta for layer {l} not in target_layers")
                if a.dim() != 2 or b.dim() != 2 or a.shape[0] != self.hidden_size or a.shape[1] != b.shape[0]:
                    raise ValueError(f"low-rank shapes A{tuple(a.shape)} B{tuple(b.shape)} invalid for H={self.hidden_size}")

    @property
    def rank(self) -> int:
        for d in self.style_lowrank.values():
            for a, _b in d.values():
                return int(a.shape[1])
        return 0

    def norm(self, key: str, layer: int) -> float:
        return float(self.vector_norms.get(key, {}).get(int(layer), 1.0))

    # ------------------------------------------------------------- deltas
    def residual_delta(self, speech_style: Optional[str], *, friction: float = 0.0, warmth: float = 0.0,
                       style_alpha: float = 1.0, affect_alpha: float = 1.0,
                       base_alpha: Optional[float] = None) -> dict[int, "Tensor"]:
        """Per-layer float32 residual deltas ``base + style + affect`` (scaled by the natural contrast norms)."""
        import torch
        b_alpha = self.base_alpha if base_alpha is None else float(base_alpha)
        out: dict[int, Tensor] = {}
        for l in self.target_layers:
            d = torch.zeros(self.hidden_size, dtype=torch.float32)
            if b_alpha != 0.0 and l in self.base_lived:
                d += b_alpha * self.norm("base", l) * self.base_lived[l]
            if speech_style is not None and style_alpha != 0.0 and l in self.style_vectors.get(speech_style, {}):
                d += float(style_alpha) * self.norm(f"style:{speech_style}", l) * self.style_vectors[speech_style][l]
            if affect_alpha != 0.0:
                for key, coef in (("impatience_stress", friction), ("warmth_trust", warmth)):
                    if coef != 0.0 and l in self.affect_vectors.get(key, {}):
                        d += float(affect_alpha) * float(coef) * self.norm(f"affect:{key}", l) * self.affect_vectors[key][l]
            out[l] = d
        return out

    # ---------------------------------------------------------------- io
    def to_payload(self) -> dict[str, Any]:
        return {
            "format": self.format,
            "model_name": self.model_name,
            "hidden_size": int(self.hidden_size),
            "target_layers": list(self.target_layers),
            "base_lived": dict(self.base_lived),
            "base_alpha": float(self.base_alpha),
            "style_vectors": {s: dict(d) for s, d in self.style_vectors.items()},
            "affect_vectors": {a: dict(d) for a, d in self.affect_vectors.items()},
            "style_lowrank": {s: {l: (a.contiguous(), b.contiguous()) for l, (a, b) in d.items()}
                              for s, d in self.style_lowrank.items()},
            "vector_norms": {k: dict(d) for k, d in self.vector_norms.items()},
            "calibration": dict(self.calibration),
        }

    def save(self, path: str | Path) -> Path:
        import torch
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.to_payload(), str(p))
        return p

    @classmethod
    def load(cls, path: str | Path, map_location: Any = "cpu") -> "PersonaBank":
        import torch
        try:
            payload = torch.load(str(path), map_location=map_location, weights_only=True)
        except TypeError:  # pragma: no cover - very old torch
            payload = torch.load(str(path), map_location=map_location)
        if not isinstance(payload, Mapping) or payload.get("format") != PERSONA_BANK_FORMAT:
            raise ValueError(f"{path} is not a {PERSONA_BANK_FORMAT} file")
        return cls(
            model_name=str(payload["model_name"]),
            hidden_size=int(payload["hidden_size"]),
            target_layers=[int(x) for x in payload["target_layers"]],
            base_lived=dict(payload.get("base_lived") or {}),
            base_alpha=float(payload.get("base_alpha", 0.0)),
            style_vectors={s: dict(d) for s, d in (payload.get("style_vectors") or {}).items()},
            affect_vectors={a: dict(d) for a, d in (payload.get("affect_vectors") or {}).items()},
            style_lowrank={s: {int(l): (ab[0], ab[1]) for l, ab in d.items()}
                           for s, d in (payload.get("style_lowrank") or {}).items()},
            vector_norms={k: dict(d) for k, d in (payload.get("vector_norms") or {}).items()},
            calibration=dict(payload.get("calibration") or {}),
            format=str(payload["format"]),
        )


# --------------------------------------------------------------------------
# Controller (forward hooks)
# --------------------------------------------------------------------------
def _compute_dtype_device(module: "nn.Module") -> tuple[Any, Any]:
    """dtype / device of a module's activations (first floating parameter; 4-bit packed weights are skipped)."""
    import torch
    for p in module.parameters():
        if p.is_floating_point():
            return p.dtype, p.device
    for p in module.parameters():
        return torch.float32, p.device
    return torch.float32, torch.device("cpu")


class PersonaBankController:
    """Applies a :class:`PersonaBank` to a live model through forward hooks on ``bank.target_layers`` only.

    Zero-cost no-op while inactive (no style, zero affect and zero base alpha): each hook returns immediately.
    """

    def __init__(self, bank: PersonaBank, *, mode: str = "residual") -> None:
        if mode not in PERSONA_MODES:
            raise ValueError(f"persona mode must be one of {PERSONA_MODES}, got {mode!r}")
        self.bank = bank
        self.mode = mode
        self.model: Any = None
        self.layer_path: Optional[str] = None
        self._handles: list[Any] = []
        self._lr_registered = False
        self._res_active = False
        self._batch_res_active = False
        self._lr_active = False
        self._res_buf: dict[int, Any] = {}
        self._batch_res_buf: dict[int, Any] = {}
        self._batch_size: int = 0
        self._lr_A: dict[int, Any] = {}
        self._lr_B: dict[int, Any] = {}
        self._lr_scale: Any = None
        self.context: dict[str, Any] = {}

    # ------------------------------------------------------------- attach
    @property
    def attached(self) -> bool:
        return self.model is not None

    @property
    def active(self) -> bool:
        return self._res_active or self._batch_res_active or self._lr_active

    def attach(self, model: "nn.Module") -> "PersonaBankController":
        import torch
        from .bridge import find_decoder_layers

        if self.model is not None:
            raise RuntimeError("controller already attached; call detach() first")
        path, layers = find_decoder_layers(model)
        n = len(layers)
        bad = [l for l in self.bank.target_layers if not 0 <= l < n]
        if bad:
            raise ValueError(f"persona bank target layers {bad} out of range for a {n}-layer decoder ({path})")
        self.model = model
        self.layer_path = path
        for l in self.bank.target_layers:
            layer = layers[l]
            dtype, device = _compute_dtype_device(layer)
            self._res_buf[l] = torch.zeros(self.bank.hidden_size, dtype=dtype, device=device)
            self._handles.append(layer.register_forward_hook(self._make_residual_hook(l)))
        if self.mode in ("lowrank", "both"):
            self._register_lowrank(layers)
        return self

    def _register_lowrank(self, layers: Any) -> None:
        import torch
        if self._lr_registered or not self.bank.style_lowrank:
            return
        rank = self.bank.rank
        for l in self.bank.target_layers:
            down = getattr(getattr(layers[l], "mlp", None), "down_proj", None)
            if down is None:
                raise ValueError(f"layer {l} has no mlp.down_proj for low-rank persona deltas")
            inter = next((ab[1].shape[1] for d in self.bank.style_lowrank.values() for ll, ab in d.items() if ll == l),
                         None)
            if inter is None:
                continue
            dtype, device = _compute_dtype_device(layers[l])
            self._lr_A[l] = torch.zeros(self.bank.hidden_size, rank, dtype=dtype, device=device)
            self._lr_B[l] = torch.zeros(rank, int(inter), dtype=dtype, device=device)
            if self._lr_scale is None:
                self._lr_scale = torch.zeros((), dtype=torch.float32, device=device)
            self._handles.append(down.register_forward_hook(self._make_lowrank_hook(l)))
        self._lr_registered = True

    def detach(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()
        self._res_buf.clear()
        self._batch_res_buf.clear()
        self._batch_size = 0
        self._lr_A.clear()
        self._lr_B.clear()
        self._lr_scale = None
        self._lr_registered = False
        self._res_active = self._batch_res_active = self._lr_active = False
        self.model = None
        self.layer_path = None

    # -------------------------------------------------------------- hooks
    def _make_residual_hook(self, idx: int) -> Any:
        ctrl = self

        def hook(_module: Any, _args: Any, output: Any) -> Any:
            if not ctrl._res_active and not ctrl._batch_res_active:
                return None
            if isinstance(output, tuple):
                h = output[0]
            elif hasattr(output, "dtype") and hasattr(output, "shape"):
                h = output
            elif hasattr(output, "last_hidden_state"):
                h = output.last_hidden_state
            else:
                return None

            if ctrl._batch_res_active:
                bdelta = ctrl._batch_res_buf.get(idx)
                if bdelta is not None and h.dim() >= 2 and h.shape[0] == bdelta.shape[0]:
                    d = bdelta if h.dim() == 3 else bdelta.squeeze(1)
                    h_new = h + d.to(dtype=h.dtype, device=h.device)
                elif ctrl._res_active:
                    h_new = h + ctrl._res_buf[idx].to(dtype=h.dtype, device=h.device)
                else:
                    return None
            else:
                h_new = h + ctrl._res_buf[idx].to(dtype=h.dtype, device=h.device)

            if isinstance(output, tuple):
                return (h_new,) + tuple(output[1:])
            if hasattr(output, "last_hidden_state"):
                output.last_hidden_state = h_new
                return output
            return h_new

        return hook

    def _make_lowrank_hook(self, idx: int) -> Any:
        ctrl = self

        def hook(_module: Any, args: Any, output: Any) -> Any:
            if not ctrl._lr_active:
                return None
            x = args[0]
            a = ctrl._lr_A[idx].to(dtype=x.dtype, device=x.device)
            b = ctrl._lr_B[idx].to(dtype=x.dtype, device=x.device)
            scale = ctrl._lr_scale.to(dtype=x.dtype, device=x.device)
            delta = scale * ((x @ b.T) @ a.T)
            return output + delta.to(dtype=output.dtype)

        return hook

    # ------------------------------------------------------------ context
    def set_context(self, speech_style: Optional[str], *, stress: float = 0.0, patience: float = 1.0,
                    polarity: int = 1, style_alpha: float = 1.0, affect_alpha: float = 1.0,
                    mode: str = "residual") -> bool:
        """Activate steering for one generation call; returns whether any hook is now active."""
        if mode not in PERSONA_MODES:
            raise ValueError(f"persona mode must be one of {PERSONA_MODES}, got {mode!r}")
        if self.model is None:
            raise RuntimeError("attach(model) before set_context()")
        style = speech_style if speech_style in CANON_STYLES else None
        friction = friction_coefficient(stress, patience)
        warmth = float((polarity > 0) - (polarity < 0))
        affect_scale = float(affect_alpha) * (abs(friction) + abs(warmth))
        self.context = {"speech_style": style, "stress": float(stress), "patience": float(patience),
                        "polarity": int(polarity), "friction": friction, "warmth": warmth,
                        "style_alpha": float(style_alpha), "affect_alpha": float(affect_alpha), "mode": mode}
        use_res = mode in ("residual", "both")
        use_lr = mode in ("lowrank", "both")
        style_on = style is not None and float(style_alpha) != 0.0
        res_on = use_res and (style_on or affect_scale != 0.0 or self.bank.base_alpha != 0.0)
        if res_on:
            deltas = self.bank.residual_delta(style if use_res else None, friction=friction, warmth=warmth,
                                              style_alpha=style_alpha, affect_alpha=affect_alpha)
            res_on = any(float(d.abs().max()) > 0.0 for d in deltas.values())
            for l, d in deltas.items():
                self._res_buf[l].copy_(d)
        lr_on = False
        if use_lr and style_on and style in self.bank.style_lowrank:
            if not self._lr_registered:
                from .bridge import find_decoder_layers
                self._register_lowrank(find_decoder_layers(self.model)[1])
            factors = self.bank.style_lowrank[style]
            for l in self._lr_A:
                if l in factors:
                    self._lr_A[l].copy_(factors[l][0])
                    self._lr_B[l].copy_(factors[l][1])
                else:
                    self._lr_A[l].zero_()
                    self._lr_B[l].zero_()
            if self._lr_scale is not None and self._lr_A:
                self._lr_scale.fill_(float(style_alpha))
                lr_on = True
        self._batch_res_active = False
        self._res_active = bool(res_on)
        self._lr_active = bool(lr_on)
        return self.active

    def set_batch_context(
        self,
        contexts: Sequence[Optional[Mapping[str, Any]]],
        *,
        style_alpha: float = 0.0,
        affect_alpha: float = 0.0,
        mode: str = "residual",
    ) -> None:
        """Activate per-lane residual steering ``[B, 1, H]`` for a batched decode call.

        Persistent batch buffers are updated in-place when ``B`` matches the previous call and
        reallocated only when ``B`` changes. ``None`` lanes receive an exact zero row.
        """
        import torch

        if mode not in PERSONA_MODES:
            raise ValueError(f"persona mode must be one of {PERSONA_MODES}, got {mode!r}")
        if self.model is None:
            raise RuntimeError("attach(model) before set_batch_context()")
        self._res_active = False
        self._lr_active = False
        bsz = len(contexts)
        use_res = mode in ("residual", "both")
        parsed_ctxs: list[Optional[dict[str, Any]]] = []
        if bsz == 0 or not use_res:
            self._batch_res_active = False
            self._batch_size = bsz
            self.context = {
                "batch_size": bsz,
                "style_alpha": float(style_alpha),
                "affect_alpha": float(affect_alpha),
                "mode": mode,
                "contexts": parsed_ctxs,
            }
            return

        with torch.inference_mode(False), torch.no_grad():
            per_layer_rows: dict[int, list[Any]] = {l: [] for l in self.bank.target_layers}
            zero_row = torch.zeros(self.bank.hidden_size, dtype=torch.float32)
            any_nonzero = False
            for ctx in contexts:
                if ctx is None:
                    parsed_ctxs.append(None)
                    for l in self.bank.target_layers:
                        per_layer_rows[l].append(zero_row)
                    continue
                raw_style = ctx.get("speech_style")
                style = raw_style if raw_style in CANON_STYLES else None
                stress = float(ctx.get("stress", 0.0))
                patience = float(ctx.get("patience", 1.0))
                polarity = int(ctx.get("polarity", 1))
                friction = friction_coefficient(stress, patience)
                warmth = float((polarity > 0) - (polarity < 0))
                parsed_ctxs.append({
                    "speech_style": style,
                    "stress": stress,
                    "patience": patience,
                    "polarity": polarity,
                    "friction": friction,
                    "warmth": warmth,
                    "style_alpha": float(style_alpha),
                    "affect_alpha": float(affect_alpha),
                    "mode": mode,
                })
                deltas = self.bank.residual_delta(
                    style,
                    friction=friction,
                    warmth=warmth,
                    style_alpha=style_alpha,
                    affect_alpha=affect_alpha,
                )
                for l in self.bank.target_layers:
                    d = deltas[l]
                    if not any_nonzero and float(d.abs().max()) > 0.0:
                        any_nonzero = True
                    per_layer_rows[l].append(d)

            for l in self.bank.target_layers:
                stacked = torch.stack(per_layer_rows[l], dim=0).unsqueeze(1)  # [B, 1, H]
                buf = self._batch_res_buf.get(l)
                if buf is None or buf.shape[0] != bsz:
                    ref = self._res_buf[l]
                    buf = torch.empty((bsz, 1, self.bank.hidden_size), dtype=ref.dtype, device=ref.device)
                    self._batch_res_buf[l] = buf
                buf.copy_(stacked)

        self._batch_size = bsz
        self._batch_res_active = bool(any_nonzero)
        self.context = {
            "batch_size": bsz,
            "style_alpha": float(style_alpha),
            "affect_alpha": float(affect_alpha),
            "mode": mode,
            "contexts": parsed_ctxs,
        }

    def clear(self) -> None:
        """Deactivate all hooks and zero persistent buffers (tensor guards stay valid for torch.compile)."""
        if self._res_buf or self._batch_res_buf:
            import torch
            with torch.inference_mode(False), torch.no_grad():
                for buf in self._res_buf.values():
                    buf.zero_()
                for buf in self._batch_res_buf.values():
                    buf.zero_()
        self._res_active = False
        self._batch_res_active = False
        self._lr_active = False
        self.context = {}

    @contextlib.contextmanager
    def suspended(self) -> Iterator[None]:
        prev = (self._res_active, self._batch_res_active, self._lr_active)
        self._res_active = self._batch_res_active = self._lr_active = False
        try:
            yield
        finally:
            self._res_active, self._batch_res_active, self._lr_active = prev


def middle_layers(n_layers: int, lo: float = 0.45, hi: float = 0.70) -> list[int]:
    """Default ``--layers auto`` selection: decoder layers ``int(lo * N) .. int(hi * N)`` (inclusive)."""
    a, b = int(lo * n_layers), int(hi * n_layers)
    b = min(max(a, b), n_layers - 1)
    return list(range(a, b + 1))


def kl_and_ppl(base_logits: "Tensor", steered_logits: "Tensor", target_ids: "Tensor") -> dict[str, float]:
    """Mean per-token ``KL(P_base || P_steered)`` and next-token perplexities (``[T, V]`` logits, ``[T]`` targets)."""
    import torch
    lp_b = torch.log_softmax(base_logits.float(), dim=-1)
    lp_s = torch.log_softmax(steered_logits.float(), dim=-1)
    kl = (lp_b.exp() * (lp_b - lp_s)).sum(-1).mean()
    nll_b = -lp_b.gather(-1, target_ids.reshape(-1, 1)).mean()
    nll_s = -lp_s.gather(-1, target_ids.reshape(-1, 1)).mean()
    ppl_b, ppl_s = math.exp(float(nll_b)), math.exp(float(nll_s))
    return {"kl": float(kl), "ppl_base": ppl_b, "ppl_steered": ppl_s, "ppl_delta": ppl_s - ppl_b}


__all__ = ["AFFECT_KEYS", "CANON_STYLES", "HIGH_FRICTION_PATIENCE", "HIGH_FRICTION_STRESS", "PERSONA_BANK_FORMAT",
           "PERSONA_MODES", "PersonaBank", "PersonaBankController", "friction_coefficient", "is_calm",
           "is_high_friction", "kl_and_ppl", "middle_layers", "parse_l3_persona_context"]

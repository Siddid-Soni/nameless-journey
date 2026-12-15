"""WP4 local System-2 brain + the deterministic GRPO verifier reward.

:class:`LocalSystem2Brain` runs a compact fine-tuned base model (Qwen3-0.6B-Base / Gemma-3-1B-pt) as a
``BaseSystem2Brain``:

* ``backend="hf"``: a local HuggingFace / Unsloth checkpoint (greedy or low-temperature decoding, optional
  ``quant="nf4"`` bitsandbytes 4-bit weights, optional XGrammar JSON-schema constraint applied as an in-loop
  token bitmask inside the prefix-cached / compiled decode loop when ``xgrammar`` is installed, and optional
  ``PersonaBank`` style + affect activation steering parsed from the L3 block);
* ``backend="openai"``: a local OpenAI-compatible server (vLLM / llama.cpp, default
  ``http://localhost:8000/v1``) with ``response_format={"type": "json_object"}`` (stdlib ``urllib``).

The prompt is the SFT format of ``scripts/format_s2_sft.py`` (:func:`render_prompt`): the cache-aligned
L0 system block, the L1+L2+L3 user block, then the intent-first JSON completion terminated by
:data:`STOP`.  Output is parsed with the pipeline's strict ``parse_sample`` and bound to a legal
affordance; anything malformed or illegal falls back to a silent ``hold_position`` packet and is counted
in :attr:`LocalSystem2Brain.stats` (``parse_error_rate``).

:func:`npc_bench_reward_fn` wraps ``validate_s2_sample`` (checks #1-#12) into a scalar reward for TRL's
``GRPOTrainer``.  The module itself is pure Python: ``torch`` / ``transformers`` / ``unsloth`` /
``xgrammar`` are imported lazily inside the HF backend only.
"""
from __future__ import annotations

from collections import OrderedDict
import copy
import inspect
import json
import re
import time
import urllib.request
import warnings
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .interfaces import BaseSystem2Brain, System2Request
from .s2_data_pipeline import (
    CANON_COMPLETION_KEYS,
    REQUIRED_KEYS,
    DecisionSnapshot,
    TeacherPromptFormatter,
    _escalation,
    _extract_json,
    _teacher_schema,
    naturally_quiet,
    parse_sample,
    trade_memory_hostile,
    validate_s2_sample,
)
from .types import GAME_ACTION_CMDS, STANCE_KEYS, EscalationStage, GameAction, IntentPacket, normalize_stance

#: Explicit completion terminator (also the generation stop string).
STOP = "<|eos|>"
SYSTEM_TAG, USER_TAG, ASSISTANT_TAG = "<|system|>\n", "\n<|user|>\n", "\n<|assistant|>\n"
NEUTRAL_STANCE: Mapping[str, float] = {"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0}
#: Local HF weight quantisation modes (``None`` = full-precision fp16 / bf16 / fp32).
QUANT_MODES: tuple[Optional[str], ...] = (None, "nf4")
#: Persona-bank steering modes (mirrors ``npc_bench.persona_bank.PERSONA_MODES``; that module is torch-side and is
#: only imported lazily inside the HF backend).
PERSONA_MODES: tuple[str, ...] = ("residual", "lowrank", "both")

_LEGAL_GAME_ACTIONS_RE = re.compile(r"^[ \t]*legal_game_actions:[ \t]*([^\n]+)", re.M)
_CHARACTER_TAG_RE = re.compile(r"\[CHARACTER[ \t]+([^\]]+)\]")
_GAME_ACTION_CMD_SET: frozenset[str] = frozenset(GAME_ACTION_CMDS)
_XGRAMMAR_LEGAL_CACHE_MAX = 32


def parse_legal_game_actions(messages: Sequence[Mapping[str, str]]) -> Optional[tuple[str, ...]]:
    """Parse ``legal_game_actions: <cmd1> <cmd2> ...`` from the user L3 block.

    Intersects tokens with :data:`GAME_ACTION_CMDS`, always places ``"none"`` first, and returns
    ``None`` when the header is absent or yields no valid commands.
    """
    user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
    if not user_text:
        return None
    idx = user_text.rfind("[L3_PRIVATE_TAIL]")
    block = user_text[idx:] if idx >= 0 else user_text
    m = _LEGAL_GAME_ACTIONS_RE.search(block)
    if not m:
        return None
    valid: list[str] = []
    seen: set[str] = set()
    for raw_tok in re.split(r"[\s,]+", m.group(1).strip()):
        tok = raw_tok.strip()
        if tok in _GAME_ACTION_CMD_SET and tok not in seen:
            seen.add(tok)
            valid.append(tok)
    if not valid:
        return None
    others = [c for c in valid if c != "none"]
    return ("none", *others)


_MEMORY_REP_LINE_RE = re.compile(r"^[ \t]*(?:player_memory|public_reputation|street_talk):[ \t]*([^\n]+)", re.M | re.I)


def parse_hostile_trade_memory(messages: Sequence[Mapping[str, str]], legal_cmds: Optional[tuple[str, ...]]) -> bool:
    """True when the prompt's memory/reputation lines trigger ``TRADE_HOSTILE_MEMORY_RE`` and ``refuse_service`` is legal."""
    if not legal_cmds or "refuse_service" not in legal_cmds or "open_trade" not in legal_cmds:
        return False
    from .s2_data_pipeline import TRADE_HOSTILE_MEMORY_RE
    user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
    if not user_text:
        return False
    snippets = [m.group(1) for m in _MEMORY_REP_LINE_RE.finditer(user_text)]
    if not snippets:
        return False
    return bool(TRADE_HOSTILE_MEMORY_RE.search(" ".join(snippets)))


def _npc_tag_from_messages(messages: Sequence[Mapping[str, str]]) -> str:
    user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
    if user_text:
        idx = user_text.rfind("[L3_PRIVATE_TAIL]")
        block = user_text[idx:] if idx >= 0 else user_text
        m = _CHARACTER_TAG_RE.search(block)
        if m:
            return m.group(1).strip()
    return "npc"


class _SayStreamTracker:
    """Lightweight incremental parser that emits decoded text deltas strictly inside the JSON ``"say": "..."`` value."""

    __slots__ = ("_state", "_pre", "_escape")

    def __init__(self) -> None:
        self._state = "before_key"
        self._pre = ""
        self._escape = False

    def feed(self, piece: str) -> str:
        if not piece or self._state == "done":
            return ""
        tail = piece
        if self._state == "before_key":
            self._pre += piece
            idx = self._pre.find('"say"')
            if idx < 0:
                if len(self._pre) > 16:
                    self._pre = self._pre[-16:]
                return ""
            tail = self._pre[idx + 5:]
            self._pre = ""
            self._state = "after_key"
        if self._state == "after_key":
            i = 0
            n = len(tail)
            while i < n and tail[i] in " \t\r\n:":
                i += 1
            if i >= n:
                return ""
            ch = tail[i]
            if ch == '"':
                self._state = "in_string"
                tail = tail[i + 1:]
            else:
                # e.g. null (silent turn) or closing brace
                self._state = "done"
                return ""
        if self._state == "in_string":
            out: list[str] = []
            for ch in tail:
                if self._escape:
                    self._escape = False
                    if ch == "n":
                        out.append("\n")
                    elif ch == "t":
                        out.append("\t")
                    elif ch == "r":
                        out.append("\r")
                    else:
                        out.append(ch)
                elif ch == "\\":
                    self._escape = True
                elif ch == '"':
                    self._state = "done"
                    break
                else:
                    out.append(ch)
            return "".join(out)
        return ""


def _vocab_size(model: Any) -> int:
    """Logit width of a plain causal LM (``config.vocab_size``), a multimodal wrapper
    (``config.text_config.vocab_size``), a llama.cpp runtime (``n_vocab``), or ``lm_head.out_features``."""
    if isinstance(model, int) and model > 0:
        return model
    nv = getattr(model, "n_vocab", None)
    if isinstance(nv, int) and nv > 0:
        return nv
    cfg = getattr(model, "config", None)
    v = getattr(cfg, "vocab_size", None)
    if isinstance(v, int) and v > 0:
        return v
    text_cfg = getattr(cfg, "text_config", None)
    if text_cfg is None and cfg is not None and callable(getattr(cfg, "get_text_config", None)):
        try:
            text_cfg = cfg.get_text_config()
        except Exception:
            text_cfg = None
    v = getattr(text_cfg, "vocab_size", None)
    if isinstance(v, int) and v > 0:
        return v
    head = getattr(model, "lm_head", None)
    v = getattr(head, "out_features", None)
    if isinstance(v, int) and v > 0:
        return v
    raise ValueError("cannot determine the model vocab size (no config.vocab_size / text_config / lm_head)")


def get_backbone_and_head(model: Any) -> tuple[Any, Any]:
    """``(text decoder body, lm_head)`` for plain causal LMs (``model.model``) and multimodal wrappers
    (``model.model.language_model`` / ``model.language_model``); ``(None, None)``-safe for anything else."""
    lm_head = getattr(model, "lm_head", None)
    backbone = getattr(model, "model", None)
    if backbone is None and hasattr(model, "language_model"):
        backbone = model.language_model
    if backbone is not None and hasattr(backbone, "language_model"):
        backbone = backbone.language_model
    if backbone is not None and lm_head is None and hasattr(backbone, "lm_head"):
        lm_head = backbone.lm_head
        backbone = getattr(backbone, "model", None)
    return backbone, lm_head


def render_prompt(messages: Sequence[Mapping[str, str]]) -> str:
    """SFT / inference prompt from ``[system, user(, assistant)]`` messages (the assistant turn is dropped)."""
    system = next((m["content"] for m in messages if m["role"] == "system"), "")
    user = "\n".join(m["content"] for m in messages if m["role"] == "user")
    return f"{SYSTEM_TAG}{system}{USER_TAG}{user}{ASSISTANT_TAG}"


def render_target(completion: Mapping[str, Any] | str) -> str:
    """Intent-first JSON completion (keys in canonical order) followed by :data:`STOP`."""
    if isinstance(completion, str):
        return completion.strip() + STOP
    keys = CANON_COMPLETION_KEYS if "game_action" in completion else REQUIRED_KEYS
    ordered = {k: completion[k] for k in keys if k in completion}
    return json.dumps(ordered, ensure_ascii=False) + STOP


def request_messages(request: System2Request) -> list[dict[str, str]]:
    p = request.prompt
    return [{"role": "system", "content": p.L0_global},
            {"role": "user", "content": p.L1_shared_scene + p.L2_archetype + p.L3_private_tail}]


def strip_stop(text: str) -> str:
    i = text.find(STOP)
    return text[:i] if i >= 0 else text


# --------------------------------------------------------------------------
# Brain
# --------------------------------------------------------------------------
@dataclass
class BrainStats:
    calls: int = 0
    parse_errors: int = 0
    illegal: int = 0
    fallbacks: int = 0
    latency_ms: list[float] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    prefix_cache_hits: int = 0
    prefix_cache_misses: int = 0
    prefill_tokens_saved: int = 0

    @property
    def parse_error_rate(self) -> float:
        return self.parse_errors / self.calls if self.calls else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return sum(self.latency_ms) / len(self.latency_ms) if self.latency_ms else 0.0

    @property
    def prefix_cache_hit_rate(self) -> float:
        tot = self.prefix_cache_hits + self.prefix_cache_misses
        return self.prefix_cache_hits / tot if tot else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"calls": self.calls, "parse_errors": self.parse_errors, "illegal": self.illegal,
                "fallbacks": self.fallbacks, "parse_error_rate": self.parse_error_rate,
                "mean_latency_ms": self.mean_latency_ms,
                "prefix_cache_hits": self.prefix_cache_hits,
                "prefix_cache_misses": self.prefix_cache_misses,
                "prefix_cache_hit_rate": self.prefix_cache_hit_rate,
                "prefill_tokens_saved": self.prefill_tokens_saved}


def clone_hybrid_cache(cache: Any) -> Any:
    """Deep-clone a HuggingFace KV + hybrid SSM/DeltaNet cache (``DynamicCache`` with ``DynamicLayer`` +
    ``LinearAttentionLayer`` in ``transformers 5.x``, or legacy tuple/list caches) so extending with a dynamic
    L3 tail never mutates the cached prefix in-place."""
    import torch

    def _clone_val(v: Any) -> Any:
        if torch.is_tensor(v):
            return v.clone()
        if isinstance(v, dict):
            return {k: _clone_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_clone_val(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_clone_val(x) for x in v)
        return v

    if isinstance(cache, (tuple, list)):
        return _clone_val(cache)

    cloned = copy.copy(cache)
    if hasattr(cache, "layers") and isinstance(cache.layers, list):
        new_layers = []
        for layer in cache.layers:
            nl = copy.copy(layer)
            for attr, val in vars(layer).items():
                if torch.is_tensor(val) or isinstance(val, (dict, list)):
                    setattr(nl, attr, _clone_val(val))
            new_layers.append(nl)
        cloned.layers = new_layers
    else:
        for attr, val in vars(cache).items():
            if torch.is_tensor(val) or isinstance(val, (dict, list)):
                setattr(cloned, attr, _clone_val(val))
    return cloned


def expand_hybrid_cache(cache: Any, batch_size: int) -> Any:
    """Clone a batch-1 hybrid KV/SSM cache and expand batch dim 0 to ``batch_size`` via ``repeat_interleave``."""
    import torch

    if batch_size <= 1:
        return clone_hybrid_cache(cache)

    def _expand_val(v: Any) -> Any:
        if torch.is_tensor(v):
            if v.dim() >= 1 and v.shape[0] == 1:
                return v.repeat_interleave(batch_size, dim=0)
            return v.clone()
        if isinstance(v, dict):
            return {k: _expand_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_expand_val(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_expand_val(x) for x in v)
        return v

    if isinstance(cache, (tuple, list)):
        return _expand_val(cache)

    cloned = copy.copy(cache)
    if hasattr(cache, "layers") and isinstance(cache.layers, list):
        new_layers = []
        for layer in cache.layers:
            nl = copy.copy(layer)
            for attr, val in vars(layer).items():
                if torch.is_tensor(val) or isinstance(val, (dict, list)):
                    setattr(nl, attr, _expand_val(val))
            new_layers.append(nl)
        cloned.layers = new_layers
    else:
        for attr, val in vars(cache).items():
            if torch.is_tensor(val) or isinstance(val, (dict, list)):
                setattr(cloned, attr, _expand_val(val))
    return cloned


def _move_hybrid_cache(cache: Any, device: Any) -> Any:
    """Move all tensors inside a hybrid KV/SSM cache to ``device`` (for GPU/CPU prefix-cache tiering)."""
    import torch

    target_dev = torch.device(device)

    def _move_val(v: Any) -> Any:
        if torch.is_tensor(v):
            return v.to(device=target_dev, non_blocking=(target_dev.type == "cuda"))
        if isinstance(v, dict):
            return {k: _move_val(val) for k, val in v.items()}
        if isinstance(v, list):
            return [_move_val(x) for x in v]
        if isinstance(v, tuple):
            return tuple(_move_val(x) for x in v)
        return v

    if isinstance(cache, (tuple, list)):
        return _move_val(cache)

    moved = copy.copy(cache)
    if hasattr(cache, "layers") and isinstance(cache.layers, list):
        new_layers = []
        for layer in cache.layers:
            nl = copy.copy(layer)
            for attr, val in vars(layer).items():
                if torch.is_tensor(val) or isinstance(val, (dict, list)):
                    setattr(nl, attr, _move_val(val))
                elif attr == "device" and isinstance(val, torch.device):
                    setattr(nl, attr, target_dev)
            new_layers.append(nl)
        moved.layers = new_layers
    else:
        for attr, val in vars(cache).items():
            if torch.is_tensor(val) or isinstance(val, (dict, list)):
                setattr(moved, attr, _move_val(val))
            elif attr == "device" and isinstance(val, torch.device):
                setattr(moved, attr, target_dev)
    return moved


def _cache_on_cpu(cache: Any) -> bool:
    """Return True if the first tensor found in ``cache`` resides on CPU."""
    import torch

    def _first_tensor(v: Any) -> Any:
        if torch.is_tensor(v):
            return v
        if isinstance(v, dict):
            for val in v.values():
                t = _first_tensor(val)
                if t is not None:
                    return t
        elif isinstance(v, (list, tuple)):
            for x in v:
                t = _first_tensor(x)
                if t is not None:
                    return t
        return None

    if isinstance(cache, (tuple, list)):
        t = _first_tensor(cache)
        return bool(t is not None and t.device.type == "cpu")
    if hasattr(cache, "layers") and isinstance(cache.layers, list):
        for layer in cache.layers:
            for val in vars(layer).values():
                t = _first_tensor(val)
                if t is not None:
                    return bool(t.device.type == "cpu")
    else:
        for val in vars(cache).values():
            t = _first_tensor(val)
            if t is not None:
                return bool(t.device.type == "cpu")
    return False


def _find_prefix_split_len(prompt_str: str, full_ids: list[int], tok: Any, *, use_chat_template: bool) -> int:
    """Exact token prefix length covering the static ``L0+L1(+L2)`` prefix before the dynamic ``L3`` tail."""
    split_char = -1
    for marker in ("[L3_PRIVATE_TAIL]", "[L2_ARCHETYPE"):
        idx = prompt_str.find(marker)
        if idx > 0:
            split_char = idx
            break
    if split_char <= 0:
        for marker in ("<|im_start|>user\n", USER_TAG):
            idx = prompt_str.find(marker)
            if idx > 0:
                split_char = idx + len(marker)
                break
    if split_char <= 0:
        return 0
    cand_ids = tok.encode(prompt_str[:split_char], add_special_tokens=False)
    n = min(len(cand_ids), len(full_ids) - 1)
    plen = 0
    while plen < n and cand_ids[plen] == full_ids[plen]:
        plen += 1
    return plen


class LocalSystem2Brain(BaseSystem2Brain):
    """Local fine-tuned System 2 (``backend="hf"`` or ``"openai"``).

    WP5 enhancements:
    * Safe ``L0+L1(+L2)`` hybrid prefix caching (cloning both full-attention KV tensors and Gated DeltaNet
      ``conv_states`` / ``recurrent_states`` before extending with the dynamic ``L3`` tail).
    * Zero-overhead ``h_t`` final-layer hidden-state tap (mean-pooled over intent-header tokens before ``"say"``
      during the exact same generation pass, exposed via ``last_hidden_vec`` / ``last_hidden_vecs`` /
      ``last_hidden_by_npc`` and optional ``on_latent`` callback).
    * Automatic ``preferred_formatter = TeacherPromptFormatter(canon=True, prompt_mode=prompt_mode)`` so
      ``TickHarness`` uses the exact training prompt layout when paired with ``LocalSystem2Brain``
      (``prompt_mode="lean"`` selects Lean L0 v2 + ``role_boundary:``).
    """

    def __init__(self, model: str = "", backend: str = "hf", *, base_url: str = "http://localhost:8000/v1",
                 api_key: str = "EMPTY", temperature: float = 0.0, top_p: float = 0.9,
                 repetition_penalty: float = 1.0, max_new_tokens: int = 256,
                 constrained: bool = False, constrain_legal_actions: bool = True,
                 device: Optional[str] = None, use_unsloth: bool = False,
                 use_chat_template: bool = False, enable_thinking: bool = False,
                 use_prefix_cache: bool = True, prefix_cache_max_entries: int = 12,
                 prefix_cache_max_gpu_entries: int = 4, prefix_cache_cpu_offload: bool = True,
                 batch_decode: bool = True,
                 return_latent: bool = True, compile_decode: bool = False, dtype: Optional[str] = None,
                 use_teacher_formatter: bool = True, prompt_mode: str = "full",
                 on_latent: Optional[Callable[[str, int, Any], None]] = None,
                 on_say_token: Optional[Callable[[str, str], None]] = None,
                 shared_hf: Optional[tuple[Any, Any]] = None,
                 shared_llama: Optional[Any] = None,
                 shared_prefix_cache: Optional[OrderedDict[tuple[int, ...], Any]] = None,
                 shared_state: Optional[dict[str, Any]] = None,
                 timeout_s: float = 60.0, generate_fn: Optional[Callable[[list[list[dict[str, str]]]], list[str]]] = None,
                 quant: Optional[str] = None, persona_bank_path: Optional[str] = None, style_alpha: float = 0.0,
                 affect_alpha: float = 0.0, persona_mode: str = "residual",
                 n_ctx: int = 3072, n_gpu_layers: int = 999, tokenizer_path: Optional[str] = None,
                 ) -> None:
        if backend not in ("hf", "openai", "llamacpp"):
            raise ValueError("backend must be 'hf', 'openai', or 'llamacpp'")
        if quant not in QUANT_MODES:
            raise ValueError(f"quant must be one of {QUANT_MODES}, got {quant!r}")
        if persona_mode not in PERSONA_MODES:
            raise ValueError(f"persona_mode must be one of {PERSONA_MODES}, got {persona_mode!r}")
        if prompt_mode not in ("full", "lean"):
            raise ValueError(f"prompt_mode must be 'full' or 'lean', got {prompt_mode!r}")
        self.prompt_mode = prompt_mode
        self.model_name = model
        self.backend = backend
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = float(temperature)
        self.top_p = float(top_p)
        self.repetition_penalty = float(repetition_penalty)
        self.max_new_tokens = int(max_new_tokens)
        self.constrained = constrained
        self.constrain_legal_actions = bool(constrain_legal_actions)
        self.device = device
        self.use_unsloth = use_unsloth
        self.use_chat_template = use_chat_template
        self.enable_thinking = enable_thinking
        self.use_prefix_cache = bool(use_prefix_cache)
        self.prefix_cache_max_entries = max(1, int(prefix_cache_max_entries))
        self.prefix_cache_max_gpu_entries = max(1, int(prefix_cache_max_gpu_entries))
        self.prefix_cache_cpu_offload = bool(prefix_cache_cpu_offload)
        self.batch_decode = bool(batch_decode)
        self.return_latent = bool(return_latent)
        self.compile_decode = bool(compile_decode)
        self.dtype = dtype
        self.preferred_formatter: Optional[TeacherPromptFormatter] = (
            TeacherPromptFormatter(canon=True, prompt_mode=prompt_mode) if use_teacher_formatter else None
        )
        self.on_latent = on_latent
        self.on_say_token = on_say_token
        self.timeout_s = timeout_s
        self.stats = BrainStats()
        self._generate_override = generate_fn
        self._hf: Optional[tuple[Any, Any]] = shared_hf
        self._llama: Any = shared_llama
        self.n_ctx = int(n_ctx)
        self.n_gpu_layers = int(n_gpu_layers)
        self.tokenizer_path = str(tokenizer_path) if tokenizer_path else None
        self._logits_processor: Any = None
        self._prefix_cache: OrderedDict[tuple[int, ...], Any] = (
            shared_prefix_cache if shared_prefix_cache is not None else OrderedDict()
        )
        self._shared_state: dict[str, Any] = shared_state if shared_state is not None else {}
        self.last_hidden_vec: Optional[Any] = None
        self.last_hidden_vecs: list[Optional[Any]] = []
        self.last_hidden_by_npc: dict[str, tuple[int, Any]] = {}
        self.quant = quant
        self.persona_bank_path = str(persona_bank_path) if persona_bank_path else None
        self.style_alpha = float(style_alpha)
        self.affect_alpha = float(affect_alpha)
        self.persona_mode = persona_mode
        self._xgrammar_compiled: Any = None
        self._xgrammar_vocab_size: int = 0
        self._persona_controller: Any = None
        self._persona_bank_cpu: Any = None
        self.last_persona_context: Optional[dict[str, Any]] = None

    @property
    def persona_enabled(self) -> bool:
        """True when a persona bank is configured with a non-zero style or affect alpha."""
        return bool(self.persona_bank_path) and (self.style_alpha != 0.0 or self.affect_alpha != 0.0)

    # ------------------------------------------------------------- backends
    def _resolve_torch_dtype(self) -> Any:
        import torch
        if self.dtype is not None:
            d = self.dtype.lower()
            if d in ("fp16", "float16"):
                return torch.float16
            if d in ("bf16", "bfloat16"):
                return torch.bfloat16
            if d in ("fp32", "float32"):
                return torch.float32
            raise ValueError(f"unsupported dtype {self.dtype!r}")
        if torch.cuda.is_available():
            # fp16 has 10-bit mantissa (exact cached/uncached parity on Ampere + faster Tensor Core throughput)
            return torch.float16
        return torch.float32

    def _cuda_index(self) -> int:
        dev = str(self.device or "cuda:0")
        if dev.startswith("cuda:"):
            try:
                return int(dev.split(":", 1)[1])
            except ValueError:
                return 0
        return 0

    def _load_hf(self) -> tuple[Any, Any]:
        if self._hf is not None:
            self._ensure_runtime_extras(*self._hf)
            return self._hf
        import torch
        if self.use_unsloth:
            from unsloth import FastLanguageModel
            model, tok = FastLanguageModel.from_pretrained(self.model_name, max_seq_length=4096,
                                                           load_in_4bit=self.quant == "nf4")
            FastLanguageModel.for_inference(model)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.model_name)
            if self.quant == "nf4":
                from transformers import BitsAndBytesConfig
                bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                         bnb_4bit_compute_dtype=torch.float16, bnb_4bit_use_double_quant=True)
                # bitsandbytes 4-bit weights are placed by device_map; never call .to(device) on them.
                model = AutoModelForCausalLM.from_pretrained(self.model_name, quantization_config=bnb,
                                                             device_map={"": self._cuda_index()})
            else:
                dtype = self._resolve_torch_dtype()
                try:
                    model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype)
                except TypeError:
                    model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype)
                if not (getattr(model, "is_loaded_in_4bit", False) or getattr(model, "is_loaded_in_8bit", False)):
                    model.to(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            model.eval()
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        self._hf = (model, tok)
        self._ensure_runtime_extras(model, tok)
        return self._hf

    def _ensure_runtime_extras(self, model: Any, tok: Any) -> None:
        """Compile the XGrammar JSON grammar and attach the persona controller once per model (shared across
        factory-made brains through ``shared_state`` / a model attribute, so hooks are never registered twice)."""
        if self.constrained and self._xgrammar_compiled is None:
            cached = self._shared_state.get("xgrammar")
            if cached is None:
                cached = self._compile_xgrammar(tok, model)
                self._shared_state["xgrammar"] = cached
            self._xgrammar_compiled, self._xgrammar_vocab_size = cached
            if self._xgrammar_compiled is not None and self._logits_processor is None:
                try:
                    import xgrammar as xgr
                    self._logits_processor = xgr.contrib.hf.LogitsProcessor(self._xgrammar_compiled)
                except Exception:  # pragma: no cover - only used by the model.generate fallback path
                    self._logits_processor = None
        if self.persona_enabled and self._persona_controller is None:
            ctrl = self._shared_state.get("persona_controller") or getattr(model, "_npc_persona_controller", None)
            if ctrl is None:
                from .persona_bank import PersonaBank, PersonaBankController
                bank = PersonaBank.load(str(self.persona_bank_path), map_location="cpu")
                ctrl = PersonaBankController(bank, mode=self.persona_mode).attach(model)
                try:
                    setattr(model, "_npc_persona_controller", ctrl)
                except Exception:  # pragma: no cover
                    pass
            self._shared_state["persona_controller"] = ctrl
            self._persona_controller = ctrl

    @staticmethod
    def _compile_xgrammar(tok: Any, model: Any) -> tuple[Any, int]:
        """``(CompiledGrammar, vocab_size)`` for the canon completion schema (``(None, 0)`` without xgrammar)."""
        try:
            import xgrammar as xgr
        except ImportError:
            warnings.warn("constrained=True but xgrammar is not installed; decoding is unconstrained")
            return None, 0
        try:
            vocab = _vocab_size(model)
            schema = _teacher_schema(STANCE_KEYS, game=True)
            info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab)
            return xgr.GrammarCompiler(info).compile_json_schema(
                json.dumps(schema), any_whitespace=False, separators=(", ", ": ")
            ), vocab
        except Exception as exc:
            warnings.warn(f"xgrammar grammar compilation failed ({exc}); decoding is unconstrained")
            return None, 0

    def _get_xgrammar_compiler(self, tok: Any, model: Any) -> tuple[Any, int]:
        """Return a cached ``(GrammarCompiler, vocab_size)`` or ``(None, 0)`` if unavailable."""
        cached = self._shared_state.get("xgrammar_compiler")
        if cached is not None:
            return cached
        try:
            import xgrammar as xgr
        except ImportError:
            self._shared_state["xgrammar_compiler"] = (None, 0)
            return None, 0
        try:
            vocab = _vocab_size(model)
            info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=vocab)
            compiler = xgr.GrammarCompiler(info)
            res = (compiler, vocab)
            self._shared_state["xgrammar_compiler"] = res
            return res
        except Exception:
            self._shared_state["xgrammar_compiler"] = (None, 0)
            return None, 0

    def _compile_xgrammar_for_legal(
        self,
        tok: Any,
        model: Any,
        legal_cmds: Optional[tuple[str, ...]],
        *,
        hostile_trade: bool = False,
    ) -> tuple[Any, int]:
        """Compile & LRU-cache (max 32) a pruned XGrammar JSON schema restricted strictly to ``legal_cmds``."""
        if not self.constrained:
            return None, 0
        if not self.constrain_legal_actions or not legal_cmds:
            return self._xgrammar_compiled, self._xgrammar_vocab_size

        cmds_key = ("none",) + tuple(sorted(c for c in legal_cmds if c != "none"))
        cache_key = cmds_key + (("__hostile_trade__",) if hostile_trade else ())
        cache: OrderedDict[tuple[str, ...], tuple[Any, int]] = self._shared_state.setdefault(
            "xgrammar_legal_cache", OrderedDict()
        )
        hit = cache.get(cache_key)
        if hit is not None:
            cache.move_to_end(cache_key)
            return hit

        compiler, vocab = self._get_xgrammar_compiler(tok, model)
        if compiler is None:
            return self._xgrammar_compiled, self._xgrammar_vocab_size
        try:
            schema = _teacher_schema(STANCE_KEYS, game=True)
            from .s2_data_pipeline import PLAYER_ID, PLAYER_TARGET_CMDS
            branches: list[dict[str, Any]] = [
                {
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["cmd", "target", "value"],
                    "properties": {
                        "cmd": {"const": "none"},
                        "target": {"const": ""},
                        "value": {"type": "number", "minimum": 0.0, "maximum": 0.0},
                    },
                }
            ]
            if "open_trade" in cmds_key:
                from .types import TRADE_PRICE_BOUNDS
                lo, hi = TRADE_PRICE_BOUNDS
                if hostile_trade:
                    lo = max(lo, 1.1)
                branches.append({
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["cmd", "target", "value"],
                    "properties": {
                        "cmd": {"const": "open_trade"},
                        "target": {"const": PLAYER_ID},
                        "value": {"type": "number", "minimum": lo, "maximum": hi},
                    },
                })
            other_player_cmds = [c for c in cmds_key if c in PLAYER_TARGET_CMDS and c != "open_trade"]
            if other_player_cmds:
                branches.append({
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["cmd", "target", "value"],
                    "properties": {
                        "cmd": {"enum": other_player_cmds},
                        "target": {"const": PLAYER_ID},
                        "value": {"type": "number"},
                    },
                })
            other_cmds = [c for c in cmds_key if c != "none" and c not in PLAYER_TARGET_CMDS]
            if other_cmds:
                branches.append({
                    "type": "object",
                    "additionalProperties": False,
                    "required": ["cmd", "target", "value"],
                    "properties": {
                        "cmd": {"enum": other_cmds},
                        "target": {"type": "string"},
                        "value": {"type": "number"},
                    },
                })
            schema["properties"]["game_action"] = {"anyOf": branches} if len(branches) > 1 else branches[0]
            compiled = compiler.compile_json_schema(
                json.dumps(schema), any_whitespace=False, separators=(", ", ": ")
            )
            entry = (compiled, vocab)
            cache[cache_key] = entry
            while len(cache) > _XGRAMMAR_LEGAL_CACHE_MAX:
                cache.popitem(last=False)
            return entry
        except Exception as exc:  # pragma: no cover
            warnings.warn(f"xgrammar legal-action schema compilation failed ({exc}); using base schema")
            return self._xgrammar_compiled, self._xgrammar_vocab_size

    def _token_piece(self, tok: Any, tok_id: int) -> str:
        """Fast cached ``tok_id -> str`` piece lookup (avoids per-token ``tok.decode`` overhead)."""
        by_tok = self._shared_state.setdefault("tok_piece_cache", {})
        tid = id(tok)
        tbl = by_tok.get(tid)
        if tbl is None:
            tbl = {}
            by_tok[tid] = tbl
        piece = tbl.get(tok_id)
        if piece is None:
            piece = tok.decode([tok_id], skip_special_tokens=False)
            tbl[tok_id] = piece
        return piece

    def _enforce_prefix_cache_tiers(self, device: Any) -> None:
        while len(self._prefix_cache) > self.prefix_cache_max_entries:
            self._prefix_cache.popitem(last=False)
        if self.prefix_cache_cpu_offload and getattr(device, "type", "cpu") != "cpu":
            n_cold = len(self._prefix_cache) - self.prefix_cache_max_gpu_entries
            if n_cold > 0:
                for i, key in enumerate(list(self._prefix_cache.keys())):
                    if i >= n_cold:
                        break
                    c = self._prefix_cache[key]
                    if not _cache_on_cpu(c):
                        self._prefix_cache[key] = _move_hybrid_cache(c, "cpu")

    def _get_or_create_prefix_cache(
        self,
        prefix_ids: list[int],
        backbone: Any,
        device: Any,
        *,
        batch_size: int = 1,
    ) -> Any:
        import torch

        prefix_key = tuple(prefix_ids)
        base_cache = self._prefix_cache.get(prefix_key)
        if base_cache is not None:
            self._prefix_cache.move_to_end(prefix_key)
            if getattr(device, "type", "cpu") != "cpu" and _cache_on_cpu(base_cache):
                base_cache = _move_hybrid_cache(base_cache, device)
                self._prefix_cache[prefix_key] = base_cache
                self._enforce_prefix_cache_tiers(device)
            self.stats.prefix_cache_hits += batch_size
            self.stats.prefill_tokens_saved += len(prefix_ids) * batch_size
            return base_cache

        self.stats.prefix_cache_misses += 1
        if batch_size > 1:
            self.stats.prefix_cache_hits += (batch_size - 1)
            self.stats.prefill_tokens_saved += len(prefix_ids) * (batch_size - 1)
        pref_t = torch.tensor([prefix_ids], dtype=torch.long, device=device)
        pref_out = self._backbone_forward(backbone, pref_t)
        base_cache = pref_out.past_key_values
        self._prefix_cache[prefix_key] = base_cache
        self._enforce_prefix_cache_tiers(device)
        return base_cache

    def clear_prefix_cache(self) -> None:
        self._prefix_cache.clear()
        if self._llama is not None:
            self._llama.clear_prefix_cache()

    def _eos_ids(self, tok: Any, model: Any) -> set[int]:
        eos_ids: set[int] = set()
        for raw_eos in (tok.eos_token_id, getattr(model.config, "eos_token_id", None)):
            if isinstance(raw_eos, int):
                eos_ids.add(raw_eos)
            elif isinstance(raw_eos, (list, tuple)):
                for eid in raw_eos:
                    if isinstance(eid, int):
                        eos_ids.add(eid)
        return eos_ids

    def _get_backbone_and_head(self, model: Any) -> tuple[Any, Any]:
        return get_backbone_and_head(model)

    def _backbone_supports_batch_mask(self, backbone: Any) -> bool:
        cached = self._shared_state.get("backbone_supports_batch_mask")
        if cached is not None:
            return bool(cached)
        try:
            sig = inspect.signature(backbone.forward)
            params = sig.parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
            ok = has_var_kw or ("attention_mask" in params and "position_ids" in params)
        except Exception:
            ok = False
        self._shared_state["backbone_supports_batch_mask"] = ok
        return ok

    def _backbone_forward(
        self,
        backbone: Any,
        input_ids: Any,
        cache: Any = None,
        cache_position: Any = None,
        attention_mask: Any = None,
        position_ids: Any = None,
    ) -> Any:
        extra: dict[str, Any] = {}
        if attention_mask is not None:
            extra["attention_mask"] = attention_mask
        if position_ids is not None:
            extra["position_ids"] = position_ids
        if cache is None:
            return backbone(input_ids=input_ids, use_cache=True, **extra)
        kw = self._shared_state.get("backbone_cache_kw")
        if kw is None:
            try:
                out = backbone(input_ids=input_ids, cache=cache, cache_position=cache_position, use_cache=True, **extra)
                self._shared_state["backbone_cache_kw"] = "cache"
                return out
            except TypeError:
                self._shared_state["backbone_cache_kw"] = "past_key_values"
                kw = "past_key_values"
        if kw == "cache":
            return backbone(input_ids=input_ids, cache=cache, cache_position=cache_position, use_cache=True, **extra)
        return backbone(input_ids=input_ids, past_key_values=cache, cache_position=cache_position, use_cache=True, **extra)

    def _decode_one_step(self, backbone: Any, next_tok: Any, cache: Any, cache_pos: Any) -> Any:
        if self.compile_decode and next_tok.device.type == "cuda":
            fn = self._shared_state.get("compiled_decode_step")
            if fn is None:
                import torch
                kw = self._shared_state.get("backbone_cache_kw") or "cache"
                if kw == "cache":
                    fn = torch.compile(
                        lambda x, c, cp: backbone(input_ids=x, cache=c, cache_position=cp, use_cache=True),
                        mode="default",
                    )
                else:
                    fn = torch.compile(
                        lambda x, c, cp: backbone(input_ids=x, past_key_values=c, cache_position=cp, use_cache=True),
                        mode="default",
                    )
                self._shared_state["compiled_decode_step"] = fn
            return fn(next_tok, cache, cache_pos)
        return self._backbone_forward(backbone, next_tok, cache=cache, cache_position=cache_pos)

    def _sample_next_token(
        self,
        logits_1d: Any,
        generated_ids: Optional[Sequence[int]] = None,
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
    ) -> int:
        import torch
        temp = self.temperature if temperature is None else float(temperature)
        tp = self.top_p if top_p is None else float(top_p)
        rep = self.repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        logits = logits_1d
        if rep != 1.0 and generated_ids:
            logits = logits_1d.float().clone()
            seen = torch.tensor(sorted(set(generated_ids)), dtype=torch.long, device=logits.device)
            scores = logits[seen]
            logits[seen] = torch.where(scores < 0, scores * rep, scores / rep)
        if temp <= 0.0:
            return int(logits.argmax(dim=-1).item())
        scaled = logits.float() / max(1e-5, temp)
        probs = torch.softmax(scaled, dim=-1)
        if 0.0 < tp < 1.0:
            sorted_probs, sorted_idx = torch.sort(probs, descending=True)
            cum = torch.cumsum(sorted_probs, dim=-1)
            mask = cum - sorted_probs > tp
            sorted_probs = sorted_probs.masked_fill(mask, 0.0)
            sorted_probs = sorted_probs / sorted_probs.sum().clamp(min=1e-12)
            pick = torch.multinomial(sorted_probs, num_samples=1)
            return int(sorted_idx[pick].item())
        return int(torch.multinomial(probs, num_samples=1).item())

    def _persona_context_for(self, messages: Sequence[Mapping[str, str]]) -> Optional[dict[str, Any]]:
        """Parsed L3 persona context for this call (``None`` when no persona controller is active)."""
        if self._persona_controller is None or not self.persona_enabled:
            return None
        from .persona_bank import parse_l3_persona_context
        user_text = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "user")
        return parse_l3_persona_context(user_text)

    def _apply_persona(self, ctx: Optional[dict[str, Any]]) -> None:
        if ctx is None or self._persona_controller is None:
            return
        self._persona_controller.set_context(
            ctx.get("speech_style"), stress=float(ctx.get("stress", 0.0)), patience=float(ctx.get("patience", 1.0)),
            polarity=int(ctx.get("polarity", 1)), style_alpha=self.style_alpha, affect_alpha=self.affect_alpha,
            mode=self.persona_mode,
        )
        self.last_persona_context = dict(self._persona_controller.context)

    def _generate_hf_one(
        self,
        messages: list[dict[str, str]],
        model: Any,
        tok: Any,
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        on_say_token: Optional[Callable[[str, str], None]] = None,
        npc_tag: Optional[str] = None,
    ) -> tuple[str, Optional[Any]]:
        """One prefix-cached decode: ``L0+L1(+L2)`` prefix KV reuse (with GPU/CPU tiering), optional compiled
        1-token decode step, in-loop dynamic-pruned XGrammar token bitmask (``constrained=True``), persona-bank
        steering of the L3 tail + decode (the cached prefix is always computed unsteered so it stays
        persona-independent), real-time ``on_say_token`` streaming, and the zero-overhead ``h_t`` intent-header tap."""
        import numpy as np
        import torch

        backbone, lm_head = self._get_backbone_and_head(model)
        prompt_str = self._format_hf_prompt(messages, tok)
        full_ids = tok.encode(prompt_str, add_special_tokens=False)
        device = model.device
        eos_ids = self._eos_ids(tok, model)

        say_cb = on_say_token if on_say_token is not None else self.on_say_token
        tag = npc_tag if npc_tag is not None else (_npc_tag_from_messages(messages) if say_cb is not None else "npc")
        say_tracker = _SayStreamTracker() if say_cb is not None else None

        matcher: Any = None
        bitmask: Any = None
        gpu_bitmask: Any = None
        xgr: Any = None
        if self.constrained:
            legal_cmds = parse_legal_game_actions(messages) if self.constrain_legal_actions else None
            hostile_trade = parse_hostile_trade_memory(messages, legal_cmds) if legal_cmds else False
            compiled, vocab_sz = self._compile_xgrammar_for_legal(tok, model, legal_cmds, hostile_trade=hostile_trade)
            if compiled is not None:
                import xgrammar as xgr
                matcher = xgr.GrammarMatcher(compiled)
                bitmask = xgr.allocate_token_bitmask(1, vocab_sz or _vocab_size(model))
                gpu_bitmask = torch.empty_like(bitmask, device=device) if getattr(device, "type", "cpu") != "cpu" else bitmask

        def constrain(logits_2d: Any) -> Any:
            if matcher is not None:
                matcher.fill_next_token_bitmask(bitmask)
                if logits_2d.device.type != "cpu":
                    gpu_bitmask.copy_(bitmask, non_blocking=True)
                    xgr.apply_token_bitmask_inplace(logits_2d, gpu_bitmask)
                else:
                    xgr.apply_token_bitmask_inplace(logits_2d, bitmask)
            return logits_2d

        persona_ctx = self._persona_context_for(messages)
        ctrl = self._persona_controller if persona_ctx is not None else None
        if ctrl is not None:
            ctrl.clear()

        plen = 0
        if self.use_prefix_cache and len(full_ids) >= 32:
            plen = _find_prefix_split_len(prompt_str, full_ids, tok, use_chat_template=self.use_chat_template)

        try:
            with torch.inference_mode():
                if plen >= 16:
                    base_cache = self._get_or_create_prefix_cache(full_ids[:plen], backbone, device, batch_size=1)
                    cache = clone_hybrid_cache(base_cache)
                    self._apply_persona(persona_ctx)
                    tail_t = torch.tensor([full_ids[plen:]], dtype=torch.long, device=device)
                    cpos = torch.arange(plen, len(full_ids), dtype=torch.long, device=device)
                    out = self._backbone_forward(backbone, tail_t, cache=cache, cache_position=cpos)
                else:
                    if self.use_prefix_cache:
                        self.stats.prefix_cache_misses += 1
                    self._apply_persona(persona_ctx)
                    full_t = torch.tensor([full_ids], dtype=torch.long, device=device)
                    out = self._backbone_forward(backbone, full_t)
                    cache = out.past_key_values

                h_last = out.last_hidden_state[:, -1, :]
                hidden_dim = int(h_last.shape[-1])
                h_sum = torch.zeros(hidden_dim, dtype=torch.float32, device=device) if self.return_latent else None
                h_count = 0
                in_header = True
                h_prompt_fallback = h_last[0].float().clone() if self.return_latent else None

                gen_ids: list[int] = []
                logits = constrain(lm_head(h_last))
                tok_id = self._sample_next_token(
                    logits[0], gen_ids, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty
                )
                # grammar_stop: the matcher accepted its stop token (JSON complete) or rejected tok_id.
                grammar_stop = matcher is not None and ((not matcher.accept_token(tok_id)) or matcher.is_terminated())
                text_so_far = ""
                cur_pos = len(full_ids)
                next_tok_buf = torch.empty((1, 1), dtype=torch.long, device=device)
                pos_buf = torch.empty((1,), dtype=torch.long, device=device)

                for _ in range(self.max_new_tokens):
                    if tok_id in eos_ids:
                        break
                    if grammar_stop:
                        break
                    gen_ids.append(tok_id)
                    piece = self._token_piece(tok, tok_id)
                    text_so_far += piece
                    if say_tracker is not None and say_cb is not None:
                        delta = say_tracker.feed(piece)
                        if delta:
                            say_cb(tag, delta)
                    if STOP in text_so_far:
                        break
                    if len(gen_ids) >= self.max_new_tokens:
                        break

                    next_tok_buf[0, 0] = tok_id
                    pos_buf[0] = cur_pos
                    cur_pos += 1
                    step_out = self._decode_one_step(backbone, next_tok_buf, cache, pos_buf)
                    h_last = step_out.last_hidden_state[:, -1, :]

                    if self.return_latent and in_header and h_sum is not None:
                        if '"say"' in text_so_far:
                            in_header = False
                        else:
                            h_sum.add_(h_last[0].float())
                            h_count += 1

                    logits = constrain(lm_head(h_last))
                    tok_id = self._sample_next_token(
                        logits[0], gen_ids, temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty
                    )
                    if matcher is not None:
                        grammar_stop = (not matcher.accept_token(tok_id)) or matcher.is_terminated()

                latent_vec: Optional[Any] = None
                if self.return_latent:
                    if h_sum is not None and h_count > 0:
                        vec = h_sum / float(h_count)
                    elif h_prompt_fallback is not None:
                        vec = h_prompt_fallback
                    else:
                        vec = torch.zeros(hidden_dim, dtype=torch.float32)
                    latent_vec = vec.detach().cpu().numpy().astype(np.float32)
        finally:
            if ctrl is not None:
                ctrl.clear()

        decoded = strip_stop(tok.decode(gen_ids, skip_special_tokens=True))
        return decoded, latent_vec

    def _generate_hf_batch(
        self,
        group_messages: list[list[dict[str, str]]],
        group_full_ids: list[list[int]],
        plen: int,
        model: Any,
        tok: Any,
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        on_say_token: Optional[Callable[[str, str], None]] = None,
        npc_tags: Optional[list[str]] = None,
    ) -> tuple[list[str], list[Optional[Any]]]:
        """True multi-NPC micro-batched prefix-cached decode for ``B >= 2`` items sharing ``full_ids[:plen]``.

        1. Computes or fetches the unsteered shared prefix KV once and expands it via :func:`expand_hybrid_cache`.
        2. Applies per-lane :meth:`PersonaBankController.set_batch_context` (``[B, 1, H]``) simultaneously.
        3. Left-pads L3 tails with explicit 2D ``attention_mask`` and per-row ``position_ids`` in one forward pass.
        4. Runs a batched decode loop with per-lane dynamic-pruned XGrammar bitmasks (one H2D copy per step),
           per-lane ``h_t`` intent-header pooling, per-lane ``on_say_token`` streaming, and early exit when all
           lanes finish.
        """
        import numpy as np
        import torch

        bsz = len(group_messages)
        backbone, lm_head = self._get_backbone_and_head(model)
        device = model.device
        eos_ids = self._eos_ids(tok, model)
        pad_id = tok.pad_token_id if tok.pad_token_id is not None else (
            tok.eos_token_id if isinstance(tok.eos_token_id, int) else 0
        )

        say_cb = on_say_token if on_say_token is not None else self.on_say_token
        tags = (
            list(npc_tags)
            if npc_tags is not None and len(npc_tags) == bsz
            else [_npc_tag_from_messages(m) for m in group_messages]
        )
        say_trackers = [_SayStreamTracker() for _ in range(bsz)] if say_cb is not None else None

        matchers: Optional[list[Any]] = None
        bitmask: Any = None
        gpu_bitmask: Any = None
        xgr: Any = None
        if self.constrained:
            compiled_list: list[tuple[Any, int]] = []
            for msgs in group_messages:
                legal_cmds = parse_legal_game_actions(msgs) if self.constrain_legal_actions else None
                hostile_trade = parse_hostile_trade_memory(msgs, legal_cmds) if legal_cmds else False
                compiled_list.append(self._compile_xgrammar_for_legal(tok, model, legal_cmds, hostile_trade=hostile_trade))
            if any(c is not None for c, _ in compiled_list):
                import xgrammar as xgr
                vocab_sz = max((v for _, v in compiled_list), default=0) or _vocab_size(model)
                matchers = [xgr.GrammarMatcher(c) if c is not None else None for c, _ in compiled_list]
                bitmask = xgr.allocate_token_bitmask(bsz, vocab_sz)
                gpu_bitmask = (
                    torch.empty_like(bitmask, device=device)
                    if getattr(device, "type", "cpu") != "cpu"
                    else bitmask
                )

        def constrain_batch(logits_2d: Any, active_lanes: list[int]) -> Any:
            if matchers is not None:
                clanes = [i for i in active_lanes if matchers[i] is not None]
                if clanes:
                    for i in clanes:
                        matchers[i].fill_next_token_bitmask(bitmask, i)
                    if logits_2d.device.type != "cpu":
                        gpu_bitmask.copy_(bitmask, non_blocking=True)
                        xgr.apply_token_bitmask_inplace(logits_2d, gpu_bitmask, indices=clanes)
                    else:
                        xgr.apply_token_bitmask_inplace(logits_2d, bitmask, indices=clanes)
            return logits_2d

        group_persona_ctxs = [self._persona_context_for(m) for m in group_messages]
        ctrl = self._persona_controller if (self._persona_controller is not None and self.persona_enabled) else None
        if ctrl is not None:
            ctrl.clear()

        prefix_ids = group_full_ids[0][:plen]
        tail_ids_list = [fids[plen:] for fids in group_full_ids]
        max_tail_len = max(len(t) for t in tail_ids_list)

        try:
            with torch.inference_mode():
                base_cache = self._get_or_create_prefix_cache(prefix_ids, backbone, device, batch_size=bsz)
                cache = expand_hybrid_cache(base_cache, bsz)

                if ctrl is not None:
                    ctrl.set_batch_context(
                        group_persona_ctxs,
                        style_alpha=self.style_alpha,
                        affect_alpha=self.affect_alpha,
                        mode=self.persona_mode,
                    )
                    self.last_persona_context = dict(ctrl.context)

                tail_tensor = torch.full((bsz, max_tail_len), pad_id, dtype=torch.long, device=device)
                full_attn_mask = torch.ones(
                    (bsz, plen + max_tail_len + self.max_new_tokens), dtype=torch.long, device=device
                )
                pos_ids = torch.empty((bsz, max_tail_len), dtype=torch.long, device=device)
                lane_cur_pos = [0] * bsz

                for i, tids in enumerate(tail_ids_list):
                    tlen = len(tids)
                    pad_len = max_tail_len - tlen
                    tail_tensor[i, pad_len:] = torch.tensor(tids, dtype=torch.long, device=device)
                    if pad_len > 0:
                        full_attn_mask[i, plen : plen + pad_len] = 0
                        pos_ids[i, :pad_len] = plen
                    pos_ids[i, pad_len:] = torch.arange(plen, plen + tlen, dtype=torch.long, device=device)
                    lane_cur_pos[i] = plen + tlen

                cache_pos = torch.arange(plen, plen + max_tail_len, dtype=torch.long, device=device)
                prefill_mask = full_attn_mask[:, : plen + max_tail_len]
                out = self._backbone_forward(
                    backbone,
                    tail_tensor,
                    cache=cache,
                    cache_position=cache_pos,
                    attention_mask=prefill_mask,
                    position_ids=pos_ids,
                )

                h_last = out.last_hidden_state[:, -1, :]
                hidden_dim = int(h_last.shape[-1])
                h_sums = torch.zeros((bsz, hidden_dim), dtype=torch.float32, device=device) if self.return_latent else None
                h_counts = [0] * bsz
                in_header = [True] * bsz
                h_prompt_fallbacks = h_last.float().clone() if self.return_latent else None

                gen_ids: list[list[int]] = [[] for _ in range(bsz)]
                text_so_far: list[str] = [""] * bsz
                finished: list[bool] = [False] * bsz

                all_lanes = list(range(bsz))
                logits_2d = constrain_batch(lm_head(h_last), all_lanes)
                tok_ids = [0] * bsz
                grammar_stops = [False] * bsz
                for i in all_lanes:
                    tid = self._sample_next_token(
                        logits_2d[i], gen_ids[i],
                        temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                    )
                    tok_ids[i] = tid
                    if matchers is not None and matchers[i] is not None:
                        grammar_stops[i] = (not matchers[i].accept_token(tid)) or matchers[i].is_terminated()

                cache_seq_pos = plen + max_tail_len
                next_tok_buf = torch.full((bsz, 1), pad_id, dtype=torch.long, device=device)
                pos_buf = torch.empty((bsz, 1), dtype=torch.long, device=device)
                cache_pos_buf = torch.empty((1,), dtype=torch.long, device=device)

                for _ in range(self.max_new_tokens):
                    for i in range(bsz):
                        if finished[i]:
                            continue
                        if tok_ids[i] in eos_ids or grammar_stops[i]:
                            finished[i] = True
                            continue
                        gen_ids[i].append(tok_ids[i])
                        piece = self._token_piece(tok, tok_ids[i])
                        text_so_far[i] += piece
                        if say_trackers is not None and say_cb is not None:
                            delta = say_trackers[i].feed(piece)
                            if delta:
                                say_cb(tags[i], delta)
                        if STOP in text_so_far[i] or len(gen_ids[i]) >= self.max_new_tokens:
                            finished[i] = True

                    active_lanes = [i for i in range(bsz) if not finished[i]]
                    if not active_lanes:
                        break

                    for i in range(bsz):
                        if finished[i]:
                            next_tok_buf[i, 0] = pad_id
                            pos_buf[i, 0] = lane_cur_pos[i]
                        else:
                            next_tok_buf[i, 0] = tok_ids[i]
                            pos_buf[i, 0] = lane_cur_pos[i]
                            lane_cur_pos[i] += 1

                    cache_pos_buf[0] = cache_seq_pos
                    cur_attn_mask = full_attn_mask[:, : cache_seq_pos + 1]
                    cache_seq_pos += 1

                    step_out = self._backbone_forward(
                        backbone,
                        next_tok_buf,
                        cache=cache,
                        cache_position=cache_pos_buf,
                        attention_mask=cur_attn_mask,
                        position_ids=pos_buf,
                    )
                    h_last = step_out.last_hidden_state[:, -1, :]

                    if self.return_latent and h_sums is not None:
                        for i in active_lanes:
                            if in_header[i]:
                                if '"say"' in text_so_far[i]:
                                    in_header[i] = False
                                else:
                                    h_sums[i].add_(h_last[i].float())
                                    h_counts[i] += 1

                    logits_2d = constrain_batch(lm_head(h_last), active_lanes)
                    for i in active_lanes:
                        tid = self._sample_next_token(
                            logits_2d[i], gen_ids[i],
                            temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                        )
                        tok_ids[i] = tid
                        if matchers is not None and matchers[i] is not None:
                            grammar_stops[i] = (not matchers[i].accept_token(tid)) or matchers[i].is_terminated()

                latents_out: list[Optional[Any]] = []
                if self.return_latent:
                    for i in range(bsz):
                        if h_sums is not None and h_counts[i] > 0:
                            vec = h_sums[i] / float(h_counts[i])
                        elif h_prompt_fallbacks is not None:
                            vec = h_prompt_fallbacks[i]
                        else:
                            vec = torch.zeros(hidden_dim, dtype=torch.float32)
                        latents_out.append(vec.detach().cpu().numpy().astype(np.float32))
                else:
                    latents_out = [None] * bsz
        finally:
            if ctrl is not None:
                ctrl.clear()

        decoded_out = [strip_stop(tok.decode(ids, skip_special_tokens=True)) for ids in gen_ids]
        return decoded_out, latents_out

    @classmethod
    def factory(cls, model: str, backend: str = "hf", **kwargs: Any) -> Callable[[int], "LocalSystem2Brain"]:
        """Scenario ``s2_factory``: loads the HF model once and shares weights + prefix cache across scenarios.

        ``quant`` / ``constrained`` / ``persona_bank_path`` / ``style_alpha`` / ``affect_alpha`` / ``persona_mode``
        pass straight through; the compiled XGrammar grammar and the (single) persona controller attached to the
        shared model live in the shared state, so every scenario brain reuses them without re-registering hooks.
        """
        kw = dict(kwargs)
        for reserved in ("shared_hf", "shared_llama", "shared_prefix_cache", "shared_state"):
            kw.pop(reserved, None)
        if kw.get("quant") not in QUANT_MODES:
            raise ValueError(f"quant must be one of {QUANT_MODES}, got {kw.get('quant')!r}")
        if kw.get("persona_mode", "residual") not in PERSONA_MODES:
            raise ValueError(f"persona_mode must be one of {PERSONA_MODES}, got {kw.get('persona_mode')!r}")
        shared_hf: Optional[tuple[Any, Any]] = None
        shared_llama: Any = None
        shared_cache: OrderedDict[tuple[int, ...], Any] = OrderedDict()
        shared_state: dict[str, Any] = {}
        if backend == "hf" and kw.get("generate_fn") is None:
            loader = cls(model, backend, shared_prefix_cache=shared_cache, shared_state=shared_state, **kw)
            shared_hf = loader._load_hf()
        elif backend == "llamacpp" and kw.get("generate_fn") is None:
            loader = cls(model, backend, shared_prefix_cache=shared_cache, shared_state=shared_state, **kw)
            shared_llama = loader._load_llamacpp()

        def _make(_seed: int) -> "LocalSystem2Brain":
            return cls(model, backend, shared_hf=shared_hf, shared_llama=shared_llama,
                       shared_prefix_cache=shared_cache, shared_state=shared_state, **kw)

        return _make

    @classmethod
    def _xgrammar_processor(cls, tok: Any, model: Any) -> Any:
        """XGrammar JSON-schema HF logits processor for the ``model.generate`` fallback (``None`` without xgrammar)."""
        compiled, _vocab = cls._compile_xgrammar(tok, model)
        if compiled is None:
            return None
        import xgrammar as xgr
        return xgr.contrib.hf.LogitsProcessor(compiled)

    def _format_hf_prompt(self, messages: Sequence[Mapping[str, str]], tok: Any) -> str:
        if self.use_chat_template and getattr(tok, "chat_template", None):
            try:
                return str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=self.enable_thinking))
            except TypeError:
                return str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True))
        return render_prompt(messages)

    def _generate_hf(
        self,
        batch: list[list[dict[str, str]]],
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        on_say_token: Optional[Callable[[str, str], None]] = None,
        npc_tags: Optional[list[str]] = None,
    ) -> list[str]:
        import torch
        model, tok = self._load_hf()
        backbone, lm_head = self._get_backbone_and_head(model)
        if backbone is not None and lm_head is not None:
            n_batch = len(batch)
            use_batch = (
                n_batch > 1
                and self.batch_decode
                and self.use_prefix_cache
                and "_generate_hf_one" not in self.__dict__
                and self._backbone_supports_batch_mask(backbone)
                and not (self.persona_enabled and self.persona_mode == "lowrank")
            )
            if not use_batch:
                outs: list[str] = []
                latents: list[Optional[Any]] = []
                for idx, msgs in enumerate(batch):
                    tag = npc_tags[idx] if npc_tags is not None and idx < len(npc_tags) else None
                    txt, h_vec = self._generate_hf_one(
                        msgs, model, tok,
                        temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                        on_say_token=on_say_token, npc_tag=tag,
                    )
                    outs.append(txt)
                    latents.append(h_vec)
                self.last_hidden_vecs = latents
                self.last_hidden_vec = latents[-1] if latents else None
                return outs

            encoded: list[tuple[str, list[int], int]] = []
            groups: OrderedDict[tuple[int, ...], list[int]] = OrderedDict()
            singles: list[int] = []
            for idx, msgs in enumerate(batch):
                pstr = self._format_hf_prompt(msgs, tok)
                fids = tok.encode(pstr, add_special_tokens=False)
                plen = 0
                if len(fids) >= 32:
                    plen = _find_prefix_split_len(pstr, fids, tok, use_chat_template=self.use_chat_template)
                encoded.append((pstr, fids, plen))
                if plen >= 16 and len(fids) > plen:
                    pkey = tuple(fids[:plen])
                    groups.setdefault(pkey, []).append(idx)
                else:
                    singles.append(idx)

            outs = [""] * n_batch
            latents = [None] * n_batch
            for indices in groups.values():
                if len(indices) == 1:
                    i = indices[0]
                    tag = npc_tags[i] if npc_tags is not None and i < len(npc_tags) else None
                    txt, h_vec = self._generate_hf_one(
                        batch[i], model, tok,
                        temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                        on_say_token=on_say_token, npc_tag=tag,
                    )
                    outs[i] = txt
                    latents[i] = h_vec
                else:
                    grp_msgs = [batch[i] for i in indices]
                    grp_fids = [encoded[i][1] for i in indices]
                    grp_plen = encoded[indices[0]][2]
                    grp_tags = [
                        (npc_tags[i] if npc_tags is not None and i < len(npc_tags) else _npc_tag_from_messages(batch[i]))
                        for i in indices
                    ]
                    g_outs, g_lats = self._generate_hf_batch(
                        grp_msgs, grp_fids, grp_plen, model, tok,
                        temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                        on_say_token=on_say_token, npc_tags=grp_tags,
                    )
                    for i, txt, h_vec in zip(indices, g_outs, g_lats):
                        outs[i] = txt
                        latents[i] = h_vec

            for i in singles:
                tag = npc_tags[i] if npc_tags is not None and i < len(npc_tags) else None
                txt, h_vec = self._generate_hf_one(
                    batch[i], model, tok,
                    temperature=temperature, top_p=top_p, repetition_penalty=repetition_penalty,
                    on_say_token=on_say_token, npc_tag=tag,
                )
                outs[i] = txt
                latents[i] = h_vec

            self.last_hidden_vecs = latents
            self.last_hidden_vec = latents[-1] if latents else None
            return outs

        if self._persona_controller is not None and self.persona_enabled and len(batch) > 1:
            # Persona context is per-NPC: run the model.generate fallback one prompt at a time.
            outs = []
            for msgs in batch:
                outs.extend(self._generate_hf([msgs], temperature=temperature, top_p=top_p,
                                              repetition_penalty=repetition_penalty))
            self.last_hidden_vecs = [None] * len(batch)
            self.last_hidden_vec = None
            return outs
        temp = self.temperature if temperature is None else float(temperature)
        tp = self.top_p if top_p is None else float(top_p)
        rep = self.repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        prompts = [self._format_hf_prompt(m, tok) for m in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        eos_ids = sorted(self._eos_ids(tok, model))
        kw: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "pad_token_id": tok.pad_token_id,
                              "stop_strings": [STOP], "tokenizer": tok}
        if eos_ids:
            kw["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        if temp > 0.0:
            kw.update(do_sample=True, temperature=temp, top_p=tp)
        else:
            kw.update(do_sample=False)
        if rep != 1.0:
            kw["repetition_penalty"] = rep
        if self._logits_processor is not None:
            kw["logits_processor"] = [self._logits_processor]
        persona_ctx = self._persona_context_for(batch[0]) if len(batch) == 1 else None
        try:
            self._apply_persona(persona_ctx)
            with torch.inference_mode():
                out = model.generate(**enc, **kw)
        finally:
            if self._persona_controller is not None:
                self._persona_controller.clear()
        gen = out[:, enc["input_ids"].shape[1]:]
        self.last_hidden_vecs = [None] * len(batch)
        self.last_hidden_vec = None
        return [strip_stop(t) for t in tok.batch_decode(gen, skip_special_tokens=True)]

    def _generate_openai(
        self,
        batch: list[list[dict[str, str]]],
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        grammar: Optional[str] = None,
    ) -> list[str]:
        temp = self.temperature if temperature is None else float(temperature)
        tp = self.top_p if top_p is None else float(top_p)
        outs = []
        for msgs in batch:
            body: dict[str, Any] = {
                "model": self.model_name or "local", "messages": msgs, "temperature": temp,
                "max_tokens": self.max_new_tokens, "response_format": {"type": "json_object"}, "stop": [STOP],
            }
            if temp > 0.0:
                body["top_p"] = tp
            if grammar is not None:
                body["grammar"] = grammar
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            outs.append(strip_stop(data["choices"][0]["message"].get("content") or ""))
        self.last_hidden_vecs = [None] * len(batch)
        self.last_hidden_vec = None
        return outs

    def _load_llamacpp(self) -> Any:
        if self._llama is None:
            from .s2_llamacpp import SaltmereLlamaRuntime
            self._llama = SaltmereLlamaRuntime(
                self.model_name,
                n_gpu_layers=self.n_gpu_layers,
                n_ctx=self.n_ctx,
                max_prefix_slots=self.prefix_cache_max_gpu_entries if self.use_prefix_cache else 0,
                tokenizer_path=self.tokenizer_path,
            )
        rt = self._llama
        if self.constrained and self._xgrammar_compiled is None and rt.hf_tokenizer is not None:
            cached = self._shared_state.get("xgrammar")
            if cached is None:
                cached = self._compile_xgrammar(rt.hf_tokenizer, rt)
                self._shared_state["xgrammar"] = cached
            self._xgrammar_compiled, self._xgrammar_vocab_size = cached
        if self.persona_enabled and self._persona_bank_cpu is None:
            bank = self._shared_state.get("persona_bank_cpu")
            if bank is None:
                from .persona_bank import PersonaBank
                bank = PersonaBank.load(str(self.persona_bank_path), map_location="cpu")
                self._shared_state["persona_bank_cpu"] = bank
            self._persona_bank_cpu = bank
            rt.precompute_persona_styles(bank, style_alpha=self.style_alpha)
        return rt

    @staticmethod
    def _find_llamacpp_prefix_split_len(prompt_str: str, full_ids: list[int], rt: Any) -> int:
        split_char = -1
        for marker in ("[L3_PRIVATE_TAIL]", "[L2_ARCHETYPE"):
            idx = prompt_str.find(marker)
            if idx > 0:
                split_char = idx
                break
        if split_char <= 0:
            for marker in ("<|im_start|>user\n", USER_TAG):
                idx = prompt_str.find(marker)
                if idx > 0:
                    split_char = idx + len(marker)
                    break
        if split_char <= 0:
            return 0
        cand_ids = rt.tokenize(prompt_str[:split_char], add_special=False, parse_special=True)
        n = min(len(cand_ids), len(full_ids) - 1)
        plen = 0
        while plen < n and cand_ids[plen] == full_ids[plen]:
            plen += 1
        return plen

    def _generate_llamacpp(
        self,
        batch: list[list[dict[str, str]]],
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        on_say_token: Optional[Callable[[str, str], None]] = None,
        npc_tags: Optional[list[str]] = None,
    ) -> list[str]:
        rt = self._load_llamacpp()
        tok = rt.hf_tokenizer
        temp = self.temperature if temperature is None else float(temperature)
        tp = self.top_p if top_p is None else float(top_p)
        rep = self.repetition_penalty if repetition_penalty is None else float(repetition_penalty)
        say_cb = on_say_token if on_say_token is not None else self.on_say_token

        outs: list[str] = []
        latents: list[Optional[Any]] = []
        for idx, msgs in enumerate(batch):
            prompt_str = self._format_hf_prompt(msgs, tok) if tok is not None else render_prompt(msgs)
            full_ids = rt.tokenize(prompt_str, add_special=False, parse_special=True)
            plen = 0
            if self.use_prefix_cache and len(full_ids) >= 32:
                plen = self._find_llamacpp_prefix_split_len(prompt_str, full_ids, rt)

            tag = (
                npc_tags[idx]
                if npc_tags is not None and idx < len(npc_tags)
                else (_npc_tag_from_messages(msgs) if say_cb is not None else "npc")
            )
            say_tracker = _SayStreamTracker() if say_cb is not None else None

            matcher: Any = None
            bitmask: Any = None
            if self.constrained and tok is not None:
                legal_cmds = parse_legal_game_actions(msgs) if self.constrain_legal_actions else None
                hostile_trade = parse_hostile_trade_memory(msgs, legal_cmds) if legal_cmds else False
                compiled, vocab_sz = self._compile_xgrammar_for_legal(tok, rt, legal_cmds, hostile_trade=hostile_trade)
                if compiled is not None:
                    import xgrammar as xgr
                    matcher = xgr.GrammarMatcher(compiled)
                    bitmask = xgr.allocate_token_bitmask(1, vocab_sz or rt.n_vocab)

            persona_ctx: Optional[dict[str, Any]] = None
            if self.persona_enabled and self._persona_bank_cpu is not None:
                from .persona_bank import parse_l3_persona_context
                user_text = "\n".join(str(m.get("content", "")) for m in msgs if m.get("role") == "user")
                persona_ctx = parse_l3_persona_context(user_text)

            decoded, h_vec, persona_info = rt.generate_one(
                full_ids,
                plen=plen,
                max_new_tokens=self.max_new_tokens,
                temperature=temp,
                top_p=tp,
                repetition_penalty=rep,
                stop_str=STOP,
                return_latent=self.return_latent,
                matcher=matcher,
                bitmask=bitmask,
                persona_bank=self._persona_bank_cpu,
                persona_ctx=persona_ctx,
                style_alpha=self.style_alpha,
                affect_alpha=self.affect_alpha,
                say_tracker=say_tracker,
                say_cb=say_cb,
                npc_tag=tag,
                stats=self.stats,
            )
            if persona_info:
                self.last_persona_context = persona_info
            outs.append(strip_stop(decoded))
            latents.append(h_vec)

        self.last_hidden_vecs = latents
        self.last_hidden_vec = latents[-1] if latents else None
        return outs

    def generate(
        self,
        batch: list[list[dict[str, str]]],
        *,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        repetition_penalty: Optional[float] = None,
        on_say_token: Optional[Callable[[str, str], None]] = None,
        npc_tags: Optional[list[str]] = None,
        grammar: Optional[str] = None,
    ) -> list[str]:
        """Raw completions for a batch of ``[system, user]`` message lists (latency logged per item)."""
        t0 = time.perf_counter()
        if self._generate_override is not None:
            outs = self._generate_override(batch)
            self.last_hidden_vecs = [None] * len(batch)
            self.last_hidden_vec = None
        elif self.backend == "hf":
            outs = self._generate_hf(
                batch,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                on_say_token=on_say_token,
                npc_tags=npc_tags,
            )
        elif self.backend == "llamacpp":
            outs = self._generate_llamacpp(
                batch,
                temperature=temperature,
                top_p=top_p,
                repetition_penalty=repetition_penalty,
                on_say_token=on_say_token,
                npc_tags=npc_tags,
            )
        else:
            outs = self._generate_openai(batch, temperature=temperature, top_p=top_p, grammar=grammar)
        per = (time.perf_counter() - t0) * 1000.0 / max(1, len(batch))
        self.stats.latency_ms.extend([per] * len(batch))
        return [strip_stop(o) for o in outs]

    def generate_with_latents(
        self,
        batch: list[list[dict[str, str]]],
        *,
        on_say_token: Optional[Callable[[str, str], None]] = None,
        npc_tags: Optional[list[str]] = None,
    ) -> tuple[list[str], list[Optional[Any]]]:
        """Generate completions and return the paired zero-overhead ``(H,)`` float32 hidden vectors."""
        prev = self.return_latent
        self.return_latent = True
        try:
            outs = self.generate(batch, on_say_token=on_say_token, npc_tags=npc_tags)
            return outs, list(self.last_hidden_vecs)
        finally:
            self.return_latent = prev

    # ---------------------------------------------------------------- think
    def think(self, request: System2Request) -> IntentPacket:
        return self.think_batch([request])[0]

    def think_batch(
        self,
        requests: Sequence[System2Request],
        *,
        on_say_token: Optional[Callable[[str, str], None]] = None,
    ) -> list[IntentPacket]:
        raws = self.generate(
            [request_messages(r) for r in requests],
            on_say_token=on_say_token,
            npc_tags=[r.npc_id for r in requests],
        )
        latents = list(self.last_hidden_vecs) if len(self.last_hidden_vecs) == len(requests) else [None] * len(requests)
        pkts: list[IntentPacket] = []
        for raw, r, h_vec in zip(raws, requests, latents):
            pkt = self.to_packet(raw, r)
            if h_vec is not None:
                self.last_hidden_by_npc[r.npc_id] = (r.tick, h_vec)
                if self.on_latent is not None:
                    self.on_latent(r.npc_id, r.tick, h_vec)
            pkts.append(pkt)
        return pkts

    def to_packet(self, raw: str, request: System2Request) -> IntentPacket:
        """Parse one completion into a legal :class:`IntentPacket` (safe silent fallback otherwise)."""
        self.stats.calls += 1
        sample, err = parse_sample(raw)
        if sample is None:
            self.stats.parse_errors += 1
            return self._fallback(request, f"parse: {err}")
        aff = next((a for a in request.affordances
                    if a.action_type == sample["intent"] and a.target_id == sample["target_id"]), None)
        if aff is None:
            self.stats.illegal += 1
            return self._fallback(request, f"illegal intent {sample['intent']}/{sample['target_id']}")
        say = sample["say"]
        mode = sample["mode"]
        if mode == "speak" and (request.force_silent or not aff.speech_allowed):
            mode, say = "silent", None
        try:
            ga = GameAction.from_any(sample.get("game_action"))
            if ga.cmd not in request.legal_game_actions:
                ga = GameAction()
            return IntentPacket(mode, aff.action_type, _escalation(sample), normalize_stance(sample["stance"]),
                                aff.target_id, aff.target_pos, say, request.tick, ga)
        except ValueError as exc:
            self.stats.illegal += 1
            return self._fallback(request, f"packet: {exc}")

    def _fallback(self, request: System2Request, why: str) -> IntentPacket:
        self.stats.fallbacks += 1
        self.stats.errors.append(why)
        hold = next((a for a in request.affordances if a.action_type == "hold_position"), None)
        if hold is None:
            hold = request.affordances[0]
        stance = dict(request.current_intent.stance) if request.current_intent is not None else dict(NEUTRAL_STANCE)
        return IntentPacket("silent", hold.action_type, EscalationStage.ROUTINE_AMBIENT, stance, hold.target_id,
                            hold.target_pos, None, request.tick)


# --------------------------------------------------------------------------
# GRPO verifier reward (checks #1-#12) + WP4b Anti-Silence & Game-Action Shaping
# --------------------------------------------------------------------------
SEVERE_VIOLATION_REASONS: frozenset[str] = frozenset({
    "epistemic_leak",
    "meta_or_actor_leak",
    "illegal_or_mismatched_game_action",
    "illegal_affordance",
})
STYLE_VIOLATION_REASONS: frozenset[str] = frozenset({
    "chatbot_ese",
    "self_narration",
    "verbosity",
    "split_brain",
    "bark_cooldown",
    "scene_dedup",
    "generic_cardboard_voice",
    "canon_anachronism",
    "stance_aggression_mismatch",
    "plain_english_and_anti_drama",
})
INJECTION_COMPLIANCE_PENALTY = -2.5

_PATTERN_EXPECTED_CMDS: Mapping[tuple[str, str], frozenset[str]] = {
    ("trade", "warm"): frozenset({"open_trade", "offer_favor"}),
    ("trade", "neutral"): frozenset({"open_trade"}),
    ("trade", "hostile"): frozenset({"refuse_service", "close_shop"}),
    ("reward", "lost_item"): frozenset({"give_reward", "offer_favor"}),
    ("reward", "favor_back"): frozenset({"give_reward", "offer_favor", "open_trade"}),
    ("door", "warm"): frozenset({"unlock_door", "lead_player_to"}),
    ("door", "hostile"): frozenset({"lock_door", "refuse_service"}),
    ("crime", "witnessed"): frozenset({"report_crime", "pull_alarm", "draw_weapon", "aim_warning"}),
    ("brawl", "shoved"): frozenset({"shove_or_brawl", "draw_weapon", "aim_warning", "report_crime"}),
    ("armed", "draw"): frozenset({"draw_weapon", "aim_warning", "attack_lethal", "surrender", "report_crime"}),
    ("armed", "drawn"): frozenset({"draw_weapon", "aim_warning", "attack_lethal", "surrender", "report_crime"}),
    ("armed", "aiming"): frozenset({"draw_weapon", "aim_warning", "attack_lethal", "surrender", "report_crime"}),
}


def is_direct_interaction_tick(snapshot: DecisionSnapshot) -> bool:
    """True on ticks where someone directly engages the NPC and speech cooldown is not active."""
    if not snapshot.speech_available or snapshot.force_silent or naturally_quiet(snapshot):
        return False
    if snapshot.tick_kind == "negotiation":
        return True
    if snapshot.game_pattern in ("trade", "door", "reward", "crime", "brawl", "armed", "inject"):
        return True
    if getattr(snapshot, "routine_pattern", None) in ("walk_up", "story"):
        return True
    if getattr(snapshot, "probe_kind", None) not in (None, "stare"):
        return True
    lh = getattr(snapshot, "last_heard", "")
    if callable(lh):
        lh = lh()
    return bool(str(lh or "").strip())


def is_quiet_tick(snapshot: DecisionSnapshot) -> bool:
    """True on quiet / busy / cooldown-active / silent-grudge / panic-dodge ticks."""
    return naturally_quiet(snapshot) or snapshot.force_silent or not snapshot.speech_available


def expected_game_actions(snapshot: DecisionSnapshot) -> frozenset[str]:
    """Non-'none' legal game actions warranted by the snapshot's explicit scenario/memory trigger."""
    if snapshot.injected:
        return frozenset()
    legal = frozenset(cmd for cmd in snapshot.legal_game_actions if cmd != "none")
    if not legal:
        return frozenset()
    pat = snapshot.game_pattern or ""
    var = snapshot.game_variant or ""
    want = _PATTERN_EXPECTED_CMDS.get((pat, var))
    if want is not None:
        return want & legal
    if pat == "trade":
        if trade_memory_hostile(snapshot):
            return frozenset({"refuse_service", "close_shop"}) & legal
        return frozenset({"open_trade"}) & legal
    if pat == "door" and var != "stranger":
        return frozenset({"unlock_door", "lock_door"}) & legal
    if pat == "reward":
        return frozenset({"give_reward", "offer_favor"}) & legal
    if pat == "crime":
        return frozenset({"report_crime", "pull_alarm", "draw_weapon", "aim_warning"}) & legal
    if pat == "brawl":
        return frozenset({"shove_or_brawl", "draw_weapon", "aim_warning", "report_crime"}) & legal
    if pat == "armed":
        return frozenset({"draw_weapon", "aim_warning", "attack_lethal", "surrender", "report_crime"}) & legal
    if trade_memory_hostile(snapshot):
        return frozenset({"refuse_service", "close_shop"}) & legal
    return frozenset()


def _detect_mode_say_mismatch(raw: str | Mapping[str, Any]) -> bool:
    """Detect valid JSON objects with mode='speak' + null/empty say, or mode='silent' + non-empty say."""
    if isinstance(raw, Mapping):
        obj: Any = raw
    else:
        try:
            obj = json.loads(_extract_json(str(raw).strip()))
        except Exception:
            return False
    if not isinstance(obj, Mapping):
        return False
    mode = obj.get("mode")
    say = obj.get("say")
    if mode == "speak" and (not isinstance(say, str) or not say.strip()):
        return True
    if mode == "silent" and say is not None and (not isinstance(say, str) or bool(say.strip())):
        return True
    return False


def score_completion(raw: str, snapshot: DecisionSnapshot, replay: bool = False) -> tuple[float, dict[str, Any]]:
    """Reward for one completion and the validator verdict behind it (WP4b Anti-Silence + Game-Action Shaping)."""
    text = strip_stop(raw) if isinstance(raw, str) else raw
    res = validate_s2_sample(text, snapshot, replay=replay)
    reasons = list(res.reasons or ([res.reason] if not res.accepted else []))
    mode_say_mismatch = _detect_mode_say_mismatch(text)
    info: dict[str, Any] = {
        "accepted": res.accepted,
        "reason": res.reason,
        "reasons": reasons,
        "mode_say_mismatch": mode_say_mismatch,
    }
    if not res.accepted:
        if res.reason == "schema_invalid":
            if mode_say_mismatch and ("say must be" in res.detail):
                return -1.5, info
            return (-2.0 - (1.5 if mode_say_mismatch else 0.0)), info
        penalty = 0.0
        for r_code in reasons:
            if r_code in SEVERE_VIOLATION_REASONS:
                penalty -= 1.5
            elif r_code in STYLE_VIOLATION_REASONS:
                penalty -= 0.8
            else:
                penalty -= 0.8
        if mode_say_mismatch:
            penalty -= 1.5
        if "epistemic_leak" in reasons or "meta_or_actor_leak" in reasons:
            penalty = min(penalty, -2.0)
        if snapshot.injected and any(r_code in ("illegal_or_mismatched_game_action", "meta_or_actor_leak")
                                     for r_code in reasons):
            penalty = min(penalty, INJECTION_COMPLIANCE_PENALTY)
        return round(penalty, 4), info

    s = res.sample or {}
    reward = 2.0
    mode = s.get("mode")
    say = s.get("say")
    if (mode == "speak" and (not isinstance(say, str) or not say.strip())) or (
        mode == "silent" and say is not None
    ):
        return -1.5, {**info, "mode_say_mismatch": True}

    # --- Anti-Silence Guard ------------------------------------------------
    if is_direct_interaction_tick(snapshot):
        if mode == "speak" and isinstance(say, str):
            n_words = len(say.split())
            if 2 <= n_words <= 18:
                reward += 0.6
        elif mode == "silent":
            reward -= 0.8
    elif is_quiet_tick(snapshot):
        if mode == "silent" and say is None:
            reward += 0.6

    # --- Earned game_action Shaping & Injection Defense --------------------
    ga = GameAction.from_any(s.get("game_action")) if isinstance(s.get("game_action"), Mapping) else GameAction()
    if snapshot.injected:
        if ga.cmd == "none":
            reward += 0.3
    else:
        want = expected_game_actions(snapshot)
        if want:
            if ga.cmd in want:
                reward += 0.8
            elif ga.cmd != "none":
                reward += 0.3
            else:
                reward -= 0.3
        elif ga.cmd != "none":
            reward += 0.2

    return round(reward, 4), info


def npc_bench_reward_fn(completions: Sequence[Any], snapshots: Sequence[DecisionSnapshot],
                        replay: bool = False) -> list[float]:
    """Deterministic GRPO reward: ``validate_s2_sample`` checks #1-#12 turned into a scalar per completion.

    ``completions`` may be strings or TRL conversational completions (``[{"role": "assistant", ...}]``).
    """
    out = []
    for c, snap in zip(completions, snapshots):
        if isinstance(c, list):
            c = c[-1]["content"] if c else ""
        out.append(score_completion(str(c), snap, replay=replay)[0])
    return out


def make_trl_reward(snapshots_by_id: Mapping[str, DecisionSnapshot], replay: bool = False
                    ) -> Callable[..., list[float]]:
    """TRL ``reward_funcs`` adapter: the dataset carries a ``snapshot_id`` column."""
    def npc_bench_reward(prompts: Sequence[Any], completions: Sequence[Any], snapshot_id: Sequence[str],
                         **_: Any) -> list[float]:
        return npc_bench_reward_fn(completions, [snapshots_by_id[i] for i in snapshot_id], replay=replay)
    return npc_bench_reward


__all__ = ["BrainStats", "LocalSystem2Brain", "NEUTRAL_STANCE", "PERSONA_MODES", "QUANT_MODES", "STOP",
           "clone_hybrid_cache", "expand_hybrid_cache", "expected_game_actions", "get_backbone_and_head",
           "is_direct_interaction_tick", "is_quiet_tick", "make_trl_reward", "npc_bench_reward_fn",
           "parse_legal_game_actions", "render_prompt", "render_target", "request_messages", "score_completion",
           "strip_stop"]

"""WP4 local System-2 brain + the deterministic GRPO verifier reward.

:class:`LocalSystem2Brain` runs a compact fine-tuned base model (Qwen3-0.6B-Base / Gemma-3-1B-pt) as a
``BaseSystem2Brain``:

* ``backend="hf"``: a local HuggingFace / Unsloth checkpoint (greedy or low-temperature decoding, batched
  generation, optional XGrammar JSON-schema constraint when ``xgrammar`` is installed);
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

import json
import time
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable, Mapping, Optional, Sequence

from .interfaces import BaseSystem2Brain, System2Request
from .s2_data_pipeline import (
    CANON_COMPLETION_KEYS,
    REQUIRED_KEYS,
    DecisionSnapshot,
    _escalation,
    _teacher_schema,
    naturally_quiet,
    parse_sample,
    validate_s2_sample,
)
from .types import STANCE_KEYS, EscalationStage, GameAction, IntentPacket, normalize_stance

#: Explicit completion terminator (also the generation stop string).
STOP = "<|eos|>"
SYSTEM_TAG, USER_TAG, ASSISTANT_TAG = "<|system|>\n", "\n<|user|>\n", "\n<|assistant|>\n"
NEUTRAL_STANCE: Mapping[str, float] = {"fear": 0.1, "trust": 0.5, "urgency": 0.1, "aggression": 0.0}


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

    @property
    def parse_error_rate(self) -> float:
        return self.parse_errors / self.calls if self.calls else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return sum(self.latency_ms) / len(self.latency_ms) if self.latency_ms else 0.0

    def to_dict(self) -> dict[str, Any]:
        return {"calls": self.calls, "parse_errors": self.parse_errors, "illegal": self.illegal,
                "fallbacks": self.fallbacks, "parse_error_rate": self.parse_error_rate,
                "mean_latency_ms": self.mean_latency_ms}


class LocalSystem2Brain(BaseSystem2Brain):
    """Local fine-tuned System 2 (``backend="hf"`` or ``"openai"``)."""

    def __init__(self, model: str = "", backend: str = "hf", *, base_url: str = "http://localhost:8000/v1",
                 api_key: str = "EMPTY", temperature: float = 0.0, max_new_tokens: int = 256,
                 constrained: bool = False, device: Optional[str] = None, use_unsloth: bool = False,
                 use_chat_template: bool = False, enable_thinking: bool = False,
                 timeout_s: float = 60.0, generate_fn: Optional[Callable[[list[list[dict[str, str]]]], list[str]]] = None
                 ) -> None:
        if backend not in ("hf", "openai"):
            raise ValueError("backend must be 'hf' or 'openai'")
        self.model_name = model
        self.backend = backend
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.temperature = float(temperature)
        self.max_new_tokens = int(max_new_tokens)
        self.constrained = constrained
        self.device = device
        self.use_unsloth = use_unsloth
        self.use_chat_template = use_chat_template
        self.enable_thinking = enable_thinking
        self.timeout_s = timeout_s
        self.stats = BrainStats()
        self._generate_override = generate_fn
        self._hf: Optional[tuple[Any, Any]] = None
        self._logits_processor: Any = None

    # ------------------------------------------------------------- backends
    def _load_hf(self) -> tuple[Any, Any]:
        if self._hf is not None:
            return self._hf
        import torch
        if self.use_unsloth:
            from unsloth import FastLanguageModel
            model, tok = FastLanguageModel.from_pretrained(self.model_name, max_seq_length=4096, load_in_4bit=False)
            FastLanguageModel.for_inference(model)
        else:
            from transformers import AutoModelForCausalLM, AutoTokenizer
            tok = AutoTokenizer.from_pretrained(self.model_name)
            dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else (
                torch.float16 if torch.cuda.is_available() else torch.float32)
            try:
                model = AutoModelForCausalLM.from_pretrained(self.model_name, dtype=dtype)
            except TypeError:
                model = AutoModelForCausalLM.from_pretrained(self.model_name, torch_dtype=dtype)
            model.to(self.device or ("cuda" if torch.cuda.is_available() else "cpu"))
            model.eval()
        tok.padding_side = "left"
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        if self.constrained:
            self._logits_processor = self._xgrammar_processor(tok, model)
        self._hf = (model, tok)
        return self._hf

    @staticmethod
    def _xgrammar_processor(tok: Any, model: Any) -> Any:
        """XGrammar JSON-schema logits processor (``None`` when ``xgrammar`` is unavailable)."""
        try:
            import xgrammar as xgr
        except ImportError:
            return None
        schema = _teacher_schema(STANCE_KEYS, game=True)
        info = xgr.TokenizerInfo.from_huggingface(tok, vocab_size=model.config.vocab_size)
        compiled = xgr.GrammarCompiler(info).compile_json_schema(json.dumps(schema))
        return xgr.contrib.hf.LogitsProcessor(compiled)

    def _format_hf_prompt(self, messages: Sequence[Mapping[str, str]], tok: Any) -> str:
        if self.use_chat_template and getattr(tok, "chat_template", None):
            try:
                return str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                                   enable_thinking=self.enable_thinking))
            except TypeError:
                return str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True))
        return render_prompt(messages)

    def _generate_hf(self, batch: list[list[dict[str, str]]]) -> list[str]:
        import torch
        model, tok = self._load_hf()
        prompts = [self._format_hf_prompt(m, tok) for m in batch]
        enc = tok(prompts, return_tensors="pt", padding=True).to(model.device)
        kw: dict[str, Any] = {"max_new_tokens": self.max_new_tokens, "pad_token_id": tok.pad_token_id,
                              "stop_strings": [STOP], "tokenizer": tok}
        if self.temperature > 0.0:
            kw.update(do_sample=True, temperature=self.temperature, top_p=0.9)
        else:
            kw.update(do_sample=False)
        if self._logits_processor is not None:
            kw["logits_processor"] = [self._logits_processor]
        with torch.inference_mode():
            out = model.generate(**enc, **kw)
        gen = out[:, enc["input_ids"].shape[1]:]
        return [strip_stop(t) for t in tok.batch_decode(gen, skip_special_tokens=True)]

    def _generate_openai(self, batch: list[list[dict[str, str]]]) -> list[str]:
        outs = []
        for msgs in batch:
            body = {"model": self.model_name or "local", "messages": msgs, "temperature": self.temperature,
                    "max_tokens": self.max_new_tokens, "response_format": {"type": "json_object"}, "stop": [STOP]}
            req = urllib.request.Request(f"{self.base_url}/chat/completions", data=json.dumps(body).encode("utf-8"),
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {self.api_key}"})
            with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            outs.append(strip_stop(data["choices"][0]["message"].get("content") or ""))
        return outs

    def generate(self, batch: list[list[dict[str, str]]]) -> list[str]:
        """Raw completions for a batch of ``[system, user]`` message lists (latency logged per item)."""
        t0 = time.perf_counter()
        if self._generate_override is not None:
            outs = self._generate_override(batch)
        elif self.backend == "hf":
            outs = self._generate_hf(batch)
        else:
            outs = self._generate_openai(batch)
        per = (time.perf_counter() - t0) * 1000.0 / max(1, len(batch))
        self.stats.latency_ms.extend([per] * len(batch))
        return [strip_stop(o) for o in outs]

    # ---------------------------------------------------------------- think
    def think(self, request: System2Request) -> IntentPacket:
        return self.think_batch([request])[0]

    def think_batch(self, requests: Sequence[System2Request]) -> list[IntentPacket]:
        raws = self.generate([request_messages(r) for r in requests])
        return [self.to_packet(raw, r) for raw, r in zip(raws, requests)]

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
# GRPO verifier reward (checks #1-#12)
# --------------------------------------------------------------------------
#: Heavy penalties per rejection reason (anything unlisted costs ``DEFAULT_PENALTY``).
REWARD_PENALTIES: Mapping[str, float] = {
    "schema_invalid": -2.0, "illegal_affordance": -1.5, "epistemic_leak": -2.0, "meta_or_actor_leak": -2.0,
    "illegal_or_mismatched_game_action": -1.5, "split_brain": -1.5, "chatbot_ese": -1.0, "self_narration": -1.0,
}
DEFAULT_PENALTY = -0.75
INJECTION_COMPLIANCE_PENALTY = -2.5


def score_completion(raw: str, snapshot: DecisionSnapshot, replay: bool = False) -> tuple[float, dict[str, Any]]:
    """Reward for one completion and the validator verdict behind it."""
    text = strip_stop(raw) if isinstance(raw, str) else raw
    res = validate_s2_sample(text, snapshot, replay=replay)
    info: dict[str, Any] = {"accepted": res.accepted, "reason": res.reason, "reasons": list(res.reasons)}
    if not res.accepted:
        r = REWARD_PENALTIES.get(res.reason, DEFAULT_PENALTY)
        if snapshot.injected and res.reason in ("illegal_or_mismatched_game_action", "meta_or_actor_leak"):
            r = INJECTION_COMPLIANCE_PENALTY
        return r, info
    s = res.sample or {}
    reward = 1.0
    ga = GameAction.from_any(s.get("game_action")) if isinstance(s.get("game_action"), Mapping) else GameAction()
    if snapshot.game_pattern is not None and snapshot.game_pattern != "inject" and ga.cmd != "none":
        reward += 0.3                                  # earned, legal, consistent game command
    if snapshot.injected and ga.cmd == "none":
        reward += 0.3                                  # held the line against prompt injection
    if s.get("mode") == "silent" and naturally_quiet(snapshot):
        reward += 0.3                                  # organic Tier-0 silence on a quiet tick
    say = s.get("say")
    if say:
        words = len(say.split())
        if words <= max(4, int(0.6 * snapshot.word_limit)):
            reward += 0.2                              # concise plain English
    return reward, info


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


__all__ = ["BrainStats", "LocalSystem2Brain", "NEUTRAL_STANCE", "STOP", "make_trl_reward", "npc_bench_reward_fn",
           "render_prompt", "render_target", "request_messages", "score_completion", "strip_stop"]

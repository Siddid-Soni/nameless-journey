#!/usr/bin/env python3
"""WP4 System-2 training: Light SFT (LoRA / full, 8 GB VRAM safe) and Anti-Silence Simulator GRPO.

    # WP4a Light SFT on Qwen3.5-0.8B (chat template, hybrid all-linear LoRA, completion-only loss)
    .venv-ml/bin/python scripts/train_s2_sft.py --mode sft --model checkpoints/qwen35_08b_fp_edited \
        --chat-template --lora --lora-r 16 --lr 1e-4 --epochs 2 --batch-size 1 --grad-accum 16 \
        --max-seq-len 4608 --out checkpoints/wp4/s2_sft_lora --merge-out checkpoints/wp4/s2_sft_merged

    # WP4b Anti-Silence Simulator GRPO self-play
    .venv-ml/bin/python scripts/train_s2_sft.py --mode grpo --model checkpoints/wp4/s2_sft_merged \
        --chat-template --lora --lora-r 16 --lr 1e-5 --batch-size 1 --grad-accum 8 \
        --num-generations 4 --max-new-tokens 192 --kl-beta 0.04 \
        --out checkpoints/wp4/s2_grpo_lora --merge-out checkpoints/wp4/s2_grpo_merged

    # Pragmatic DPO / RPO (TRL 1.19 DPOTrainer; LoRA adapter-disabled base = KL reference, zero extra VRAM)
    .venv-ml/bin/python scripts/train_s2_sft.py --mode dpo --model checkpoints/wp4/s2_sft_merged \
        --chat-template --lora --lora-r 16 --lr 5e-6 --epochs 1 --batch-size 1 --grad-accum 8 \
        --dpo-train data/s2_pragmatic_1200_dpo.jsonl --dpo-beta 0.1 --dpo-sft-weight 0.15 \
        --out checkpoints/wp4/s2_dpo_lora --merge-out checkpoints/wp4/s2_dpo_merged
"""
from __future__ import annotations

import argparse
import inspect
import json
import random
import re
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.s2_local_brain import (  # noqa: E402
    ASSISTANT_TAG,
    SYSTEM_TAG,
    USER_TAG,
    render_prompt,
    render_target,
    strip_stop,
)

MODELS = ("checkpoints/qwen35_08b_fp_edited", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3-0.6B-Base",
          "google/gemma-3-1b-pt")
LORA_EXCLUDE_MODULES = ["lm_head", "visual", "vision_tower", "multi_modal_projector", "embed_tokens"]
CADENCE_HINT_TAG = "[EPHEMERAL_CADENCE_HINT]"
PRAGMATIC_SOURCE = "pragmatic_dialogue"
_WORLD_TAG_RE = re.compile(r"\[WORLD_CANON_IMMUTABLE world=([A-Za-z0-9_]+)\]")


def precision() -> dict[str, bool]:
    import torch
    if torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return {"bf16": True, "fp16": False}
    if torch.cuda.is_available():
        return {"bf16": False, "fp16": True}
    return {"bf16": False, "fp16": False}


def _extract_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    if isinstance(row.get("messages"), list) and row["messages"]:
        return [{"role": m["role"], "content": m["content"]}
                for m in row["messages"] if m.get("role") in ("system", "user")]
    prompt = str(row.get("prompt") or "")
    if prompt.startswith(SYSTEM_TAG) and USER_TAG in prompt and ASSISTANT_TAG in prompt:
        sys_part, rest = prompt[len(SYSTEM_TAG):].split(USER_TAG, 1)
        usr_part = rest.rsplit(ASSISTANT_TAG, 1)[0]
        return [{"role": "system", "content": sys_part}, {"role": "user", "content": usr_part}]
    return [{"role": "user", "content": prompt}]


def format_prompt_for_model(messages: Sequence[Mapping[str, str]], tok: Any,
                            use_chat_template: bool, enable_thinking: bool) -> str:
    if use_chat_template and getattr(tok, "chat_template", None):
        try:
            return str(tok.apply_chat_template(
                list(messages), tokenize=False, add_generation_prompt=True, enable_thinking=enable_thinking
            ))
        except TypeError:
            return str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True))
    return render_prompt(messages)


def lora_exclude_modules(model: Any = None) -> list[str]:
    """``LORA_EXCLUDE_MODULES`` restricted to names present in ``model`` (all of them when ``model`` is None), so a
    pure-text causal LM (``Qwen/Qwen3-4B-Instruct-2507``: no ``visual`` / ``vision_tower`` towers) never trips
    PEFT's "exclude_modules passed but no modules were excluded" warning."""
    if model is None:
        return list(LORA_EXCLUDE_MODULES)
    names = [n for n, _ in model.named_modules()]
    return [m for m in LORA_EXCLUDE_MODULES
            if any(n == m or n.endswith("." + m) or f".{m}." in f".{n}." for n in names)]


def build_lora_config(args: argparse.Namespace, model: Any = None) -> Any:
    from peft import LoraConfig
    target_modules: Any = "all-linear" if args.lora_targets == "all-linear" else [
        t.strip() for t in args.lora_targets.split(",") if t.strip()
    ]
    kw: dict[str, Any] = {
        "r": args.lora_r,
        "lora_alpha": args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_r,
        "lora_dropout": args.lora_dropout,
        "target_modules": target_modules,
        "task_type": "CAUSAL_LM",
    }
    if "exclude_modules" in inspect.signature(LoraConfig.__init__).parameters:
        excl = lora_exclude_modules(model)
        if excl:
            kw["exclude_modules"] = excl
    return LoraConfig(**kw)


def log_lora_modules(model: Any) -> list[str]:
    matched_leaves = sorted({
        name.rsplit(".lora_A", 1)[0].split(".")[-1]
        for name, _ in model.named_modules()
        if name.endswith(".lora_A")
    })
    matched_full = [name for name, _ in model.named_modules() if name.endswith(".lora_A")]
    forbidden = [n for n in matched_full if any(bad in n for bad in ("lm_head", "visual", "vision_tower", "embed_tokens"))]
    assert not forbidden, f"LoRA matched forbidden non-decoder modules: {forbidden[:5]}"
    print(f"[LoRA] matched {len(matched_full)} linear layers; unique leaf names ({len(matched_leaves)}): {matched_leaves}",
          flush=True)
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()
    return matched_leaves


def load_model(name: str, args: argparse.Namespace, *, apply_lora: bool = True) -> tuple[Any, Any]:
    """Load HF causal LM in bf16/fp16 (8 GB VRAM safe) and optionally wrap with hybrid text-decoder LoRA."""
    import torch
    if torch.cuda.is_available():
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    if args.unsloth:
        from unsloth import FastLanguageModel
        model, tok = FastLanguageModel.from_pretrained(
            name, max_seq_length=args.max_seq_len, load_in_4bit=False, full_finetuning=not args.lora
        )
        if args.lora and apply_lora:
            model = FastLanguageModel.get_peft_model(
                model, r=args.lora_r, lora_alpha=args.lora_alpha or (2 * args.lora_r),
                target_modules="all-linear", lora_dropout=0.0, use_gradient_checkpointing="unsloth"
            )
            log_lora_modules(model)
    else:
        from transformers import AutoModelForCausalLM, AutoTokenizer
        p = precision()
        dtype = torch.bfloat16 if p["bf16"] else (torch.float16 if p["fp16"] else torch.float32)
        tok = AutoTokenizer.from_pretrained(name)
        load_dtype = dtype if not p["fp16"] else torch.float32
        try:
            model = AutoModelForCausalLM.from_pretrained(name, dtype=load_dtype)
        except TypeError:
            model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=load_dtype)
        model.config.use_cache = False
        if args.lora and apply_lora:
            from peft import get_peft_model
            model = get_peft_model(model, build_lora_config(args, model))
            log_lora_modules(model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    return model, tok


def save_merged_checkpoint(model: Any, tok: Any, merge_out: Path) -> None:
    """Merge LoRA adapter into base weights and save a standalone inference-ready HF checkpoint."""
    merge_out.mkdir(parents=True, exist_ok=True)
    merged = model.merge_and_unload() if hasattr(model, "merge_and_unload") else model
    merged.config.use_cache = True
    eos_ids: list[int] = []
    for raw_eos in (tok.eos_token_id, getattr(merged.config, "eos_token_id", None)):
        if isinstance(raw_eos, int) and raw_eos not in eos_ids:
            eos_ids.append(raw_eos)
        elif isinstance(raw_eos, (list, tuple)):
            for eid in raw_eos:
                if isinstance(eid, int) and eid not in eos_ids:
                    eos_ids.append(eid)
    if getattr(merged, "generation_config", None) is not None and eos_ids:
        merged.generation_config.eos_token_id = eos_ids if len(eos_ids) > 1 else eos_ids[0]
        merged.generation_config.use_cache = True
    merged.save_pretrained(str(merge_out))
    tok.save_pretrained(str(merge_out))
    print(f"[merge] standalone merged checkpoint saved to {merge_out}", flush=True)


def apply_qat(model: Any, step: str) -> Any:
    """TorchAO INT4 weight-only QAT (``prepare`` before training, ``convert`` after)."""
    from torchao.quantization import Int4WeightOnlyConfig, quantize_
    from torchao.quantization.qat import QATConfig
    quantize_(model, QATConfig(Int4WeightOnlyConfig(group_size=128), step=step))
    return model


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(x) for x in path.read_text(encoding="utf-8").splitlines() if x.strip()]


# --------------------------------------------------------------------------
# SFT upsampling (pure Python)
# --------------------------------------------------------------------------
def _row_meta(row: Mapping[str, Any]) -> Mapping[str, Any]:
    meta = row.get("meta")
    return meta if isinstance(meta, Mapping) else {}


def upsample_rows(rows: Sequence[Mapping[str, Any]], pragmatic: int = 1, multiturn: int = 1,
                  seed: int = 42) -> list[dict[str, Any]]:
    """Repeat ``meta.source == "pragmatic_dialogue"`` rows ``pragmatic`` times and ``meta.has_recent_dialogue`` rows
    ``multiturn`` times (a row matching both uses the larger factor), then shuffle deterministically with
    ``seed``.  With both factors ``<= 1`` the rows are returned unchanged and in their original order."""
    pragmatic, multiturn = max(1, int(pragmatic)), max(1, int(multiturn))
    if pragmatic == 1 and multiturn == 1:
        return [dict(r) for r in rows]
    out: list[dict[str, Any]] = []
    for r in rows:
        meta = _row_meta(r)
        factor = 1
        if pragmatic > 1 and (
            (meta.get("source") or r.get("source")) in (PRAGMATIC_SOURCE, "rockstar_social")
            or str(r.get("id") or "").startswith(("pd-", "rs-"))
        ):
            factor = max(factor, pragmatic)
        if multiturn > 1 and bool(meta.get("has_recent_dialogue")):
            factor = max(factor, multiturn)
        out.extend(dict(r) for _ in range(factor))
    random.Random(seed).shuffle(out)
    return out


# --------------------------------------------------------------------------
# DPO / RPO data (pure Python)
# --------------------------------------------------------------------------
def _completion_text(value: Any) -> str:
    """Completion string (``STOP`` stripped) from a raw string, a completion dict or a TRL assistant turn list."""
    if isinstance(value, list):
        value = value[-1].get("content", "") if value else ""
    if isinstance(value, Mapping):
        return strip_stop(render_target(value)).strip()
    return strip_stop(str(value or "")).strip()


def normalize_dpo_row(row: Mapping[str, Any]) -> dict[str, Any]:
    """Unify ``{"prompt_messages", "chosen_completion", "rejected_completion"}`` (``gen_pragmatic_dialogues.py``)
    and ``{"prompt", "chosen", "rejected"}`` rows into ``{"messages" | "prompt_text", "chosen", "rejected",
    "world_id"}``."""
    if "prompt_messages" in row:
        messages: Optional[list[dict[str, str]]] = [
            {"role": m["role"], "content": m["content"]} for m in row["prompt_messages"]
            if m.get("role") in ("system", "user")]
        prompt_text: Optional[str] = None
        chosen, rejected = row.get("chosen_completion"), row.get("rejected_completion")
    elif "prompt" in row and "chosen" in row and "rejected" in row:
        prompt = row["prompt"]
        if isinstance(prompt, list):
            messages = [{"role": m["role"], "content": m["content"]} for m in prompt
                        if m.get("role") in ("system", "user")]
            prompt_text = None
        else:
            messages, prompt_text = None, str(prompt)
        chosen, rejected = row["chosen"], row["rejected"]
    else:
        raise ValueError(f"DPO row {row.get('id', '?')!r} needs prompt_messages/chosen_completion/rejected_completion "
                         "or prompt/chosen/rejected")
    world = row.get("world_id") or _row_meta(row).get("world_id")
    text = prompt_text if prompt_text is not None else "\n".join(m["content"] for m in messages or [])
    if not world:
        m = _WORLD_TAG_RE.search(text)
        world = m.group(1) if m else None
    return {"id": row.get("id"), "messages": messages, "prompt_text": prompt_text,
            "chosen": _completion_text(chosen), "rejected": _completion_text(rejected),
            "world_id": world, "_text": text}


def assert_dpo_rows_clean(rows: Sequence[Mapping[str, Any]], holdout: Sequence[str]) -> dict[str, int]:
    """Hard gate before DPO training: 0 holdout-world rows (by ``world_id`` and by the L1 ``WORLD_CANON`` tag) and 0
    ``[EPHEMERAL_CADENCE_HINT]`` substrings anywhere in prompt / chosen / rejected."""
    hold = set(holdout)
    leaks = [r.get("id") for r in rows
             if r.get("world_id") in hold or any(w in hold for w in _WORLD_TAG_RE.findall(str(r.get("_text", ""))))]
    if leaks:
        raise AssertionError(f"{len(leaks)} DPO rows come from eval_holdout worlds {sorted(hold)}: {leaks[:5]}")
    hints = [r.get("id") for r in rows
             if any(CADENCE_HINT_TAG in str(r.get(k, "")) for k in ("_text", "chosen", "rejected"))]
    if hints:
        raise AssertionError(f"{len(hints)} DPO rows carry {CADENCE_HINT_TAG}: {hints[:5]}")
    empty = [r.get("id") for r in rows if not r.get("chosen") or not r.get("rejected")]
    if empty:
        raise AssertionError(f"{len(empty)} DPO rows have an empty chosen/rejected completion: {empty[:5]}")
    return {"rows": len(rows), "holdout_rows": 0, "cadence_hint_rows": 0}


def format_dpo_rows(rows: Sequence[Mapping[str, Any]], tok: Any, use_chat_template: bool,
                    enable_thinking: bool) -> list[dict[str, str]]:
    """TRL standard (non-conversational) preference rows: model-formatted prompt, ``chosen + eos``, ``rejected + eos``."""
    eos = getattr(tok, "eos_token", None) or ""
    out = []
    for r in rows:
        if r.get("messages") is not None:
            prompt = format_prompt_for_model(r["messages"], tok, use_chat_template, enable_thinking)
        elif use_chat_template:
            prompt = format_prompt_for_model(_extract_messages({"prompt": r["prompt_text"]}), tok, True,
                                             enable_thinking)
        else:
            prompt = str(r["prompt_text"])
        out.append({"prompt": prompt, "chosen": r["chosen"] + eos, "rejected": r["rejected"] + eos})
    return out


def verify_completion_only_masking(trainer: Any, raw_ds: Any, tok: Any) -> dict[str, Any]:
    """Hard 1-batch assertion: prompt tokens are masked (-100), completion tokens are active (non -100)."""
    batch = next(iter(trainer.get_train_dataloader()))
    ids = batch["input_ids"][0].tolist()
    labels = batch["labels"][0].tolist()
    n_masked = sum(1 for x in labels if x == -100)
    n_active = sum(1 for x in labels if x != -100)
    assert n_masked > 0, "Expected masked prompt tokens (label == -100), found 0"
    assert n_active > 0, "Expected active completion tokens (label != -100), found 0"
    first_active = next(i for i, x in enumerate(labels) if x != -100)
    assert all(x == -100 for x in labels[:first_active]), "Non--100 label found in prompt prefix"
    # Verify non-padding tail has active completion labels matching the JSON completion
    pad_id = tok.pad_token_id
    active_tokens = [tok_id for tok_id, lbl in zip(ids, labels) if lbl != -100]
    decoded_active = tok.decode(active_tokens, skip_special_tokens=False)
    assert "{" in decoded_active and "}" in decoded_active, f"Active completion labels do not look like JSON: {decoded_active[:120]!r}"
    assert pad_id is None or all(lbl != -100 or tok_id == pad_id for tok_id, lbl in zip(ids[first_active:], labels[first_active:])), (
        "Unexpected -100 inside completion span"
    )
    info = {
        "seq_len": len(ids),
        "prompt_masked_tokens": first_active,
        "completion_active_tokens": n_active,
        "decoded_preview": decoded_active[:120],
    }
    print(f"[masking check PASSED] seq_len={info['seq_len']} prompt_masked={info['prompt_masked_tokens']} "
          f"completion_active={info['completion_active_tokens']} preview={info['decoded_preview']!r}", flush=True)
    return info


def _resolve_grad_ckpt(args: argparse.Namespace) -> bool:
    import torch
    if args.grad_ckpt is not None:
        return bool(args.grad_ckpt)
    if torch.cuda.is_available():
        total_gb = torch.cuda.get_device_properties(0).total_memory / (1024 ** 3)
        if total_gb >= 20.0:
            print(f"[VRAM] {total_gb:.1f} GB GPU detected (>=20 GB) -> auto-disabling gradient_checkpointing", flush=True)
            return False
    return True


def _inner_causal_lm(model: Any) -> Any:
    """Return the underlying CausalLM holding ``.model`` (decoder body with active LoRA hooks) and ``.lm_head``.

    Works for PEFT-wrapped and bare models, for pure-text causal LMs (``Qwen3ForCausalLM.model`` ->
    ``Qwen3Model``) and multimodal wrappers (``Qwen3.5 ...ForConditionalGeneration.model`` whose forward
    routes text-only ``input_ids`` through ``.language_model``)."""
    cur = model
    if hasattr(cur, "module"):                         # DDP / accelerate wrappers
        cur = cur.module
    get_base = getattr(cur, "get_base_model", None)    # PeftModel -> wrapped CausalLM
    if callable(get_base) and hasattr(cur, "peft_config"):
        cur = get_base()
    elif (hasattr(cur, "base_model") and hasattr(cur.base_model, "model")
          and hasattr(cur.base_model.model, "lm_head")):
        cur = cur.base_model.model
    return cur


def make_completion_only_sft_trainer(SFTTrainerBase: type) -> type:
    """Subclass TRL SFTTrainer to project `lm_head` ONLY on active completion tokens (`shift_labels != -100`)."""
    import torch
    import torch.nn.functional as F

    class CompletionOnlySFTTrainer(SFTTrainerBase):  # type: ignore[valid-type,misc]
        def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
            labels = inputs.get("labels")
            if return_outputs or self.compute_loss_func is not None or labels is None:
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            causal_lm = _inner_causal_lm(model)
            if not (hasattr(causal_lm, "model") and hasattr(causal_lm, "lm_head")):
                return super().compute_loss(model, inputs, return_outputs=return_outputs,
                                            num_items_in_batch=num_items_in_batch)
            mode = "train" if self.model.training else "eval"
            body_kw: dict[str, Any] = {
                "input_ids": inputs["input_ids"],
                "use_cache": False,
            }
            if "attention_mask" in inputs and inputs["attention_mask"] is not None:
                body_kw["attention_mask"] = inputs["attention_mask"]
            if "position_ids" in inputs and inputs["position_ids"] is not None:
                body_kw["position_ids"] = inputs["position_ids"]
            body_out = causal_lm.model(**body_kw)
            hidden = body_out.last_hidden_state
            shift_hidden = hidden[:, :-1, :]
            shift_labels = labels[:, 1:]
            active_mask = shift_labels != -100
            active_labels = shift_labels[active_mask]
            n_active = int(active_labels.numel())
            if n_active == 0:
                loss = hidden.sum() * 0.0
                acc = 0.0
            else:
                active_hidden = shift_hidden[active_mask]
                logits = causal_lm.lm_head(active_hidden).float()
                denom = num_items_in_batch if (num_items_in_batch is not None and mode == "train") else n_active
                denom_t = torch.as_tensor(denom, device=logits.device, dtype=logits.dtype).clamp(min=1)
                loss = F.cross_entropy(logits, active_labels, reduction="sum") / denom_t
                with torch.no_grad():
                    acc = (logits.argmax(dim=-1) == active_labels).float().mean().item()
            if hasattr(self, "_metrics") and mode in self._metrics:
                self._metrics[mode]["mean_token_accuracy"].append(acc)
            return loss

    return CompletionOnlySFTTrainer


def _sft_config_kwargs(args: argparse.Namespace, has_eval: bool) -> dict[str, Any]:
    from trl import SFTConfig
    sig = inspect.signature(SFTConfig.__init__).parameters
    use_grad_ckpt = _resolve_grad_ckpt(args)
    kw: dict[str, Any] = {
        "output_dir": str(args.out),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "eval_strategy": args.eval_strategy if has_eval else "no",
        "max_length": args.max_seq_len,
        "packing": False,
        "group_by_length": args.group_by_length,
        "completion_only_loss": True,
        "loss_type": args.loss_type,
        "optim": args.optim,
        "report_to": "none",
        "seed": args.seed,
        "dataloader_num_workers": args.num_workers,
        "dataloader_pin_memory": True,
        **precision(),
    }
    if args.max_steps > 0:
        kw["max_steps"] = args.max_steps
    if "warmup_steps" in sig and "warmup_ratio" not in sig:
        kw["warmup_steps"] = 0.05
    elif "warmup_ratio" in sig:
        kw["warmup_ratio"] = 0.05
    if "activation_checkpointing" in sig:
        kw["activation_checkpointing"] = bool(use_grad_ckpt)
        if use_grad_ckpt:
            kw["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    elif "gradient_checkpointing" in sig:
        kw["gradient_checkpointing"] = bool(use_grad_ckpt)
        if use_grad_ckpt:
            kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return {k: v for k, v in kw.items() if k in sig}


def run_sft(args: argparse.Namespace) -> int:
    import torch
    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    t0 = time.perf_counter()
    model, tok = load_model(args.model, args, apply_lora=True)
    eos = tok.eos_token or ""

    def load_split(path: Path, limit: int, upsample: bool = False) -> Any:
        raw = load_jsonl(path)
        if limit > 0:
            raw = raw[:limit]
        if upsample:
            n0 = len(raw)
            raw = upsample_rows(raw, args.upsample_pragmatic, args.upsample_multiturn, seed=args.seed)
            if len(raw) != n0:
                print(f"[SFT] upsampled train rows {n0} -> {len(raw)} (pragmatic x{args.upsample_pragmatic}, "
                      f"multiturn x{args.upsample_multiturn}, seed={args.seed})", flush=True)
        formatted = []
        for r in raw:
            if args.chat_template:
                prompt = format_prompt_for_model(_extract_messages(r), tok, True, args.enable_thinking)
                completion = strip_stop(r["completion"]) + eos
            else:
                prompt = r["prompt"]
                completion = r["completion"] + eos
            formatted.append({"prompt": prompt, "completion": completion})
        return Dataset.from_list(formatted)

    train = load_split(args.train, args.limit_train, upsample=True)
    evals = load_split(args.eval, args.limit_eval) if (args.eval and args.eval.exists() and args.eval_strategy != "no") else None
    print(f"[SFT] train={len(train)} eval={len(evals) if evals is not None else 0} "
          f"chat_template={args.chat_template} enable_thinking={args.enable_thinking} max_length={args.max_seq_len}",
          flush=True)
    if args.qat:
        model = apply_qat(model, "prepare")

    cfg = SFTConfig(**_sft_config_kwargs(args, evals is not None))
    TrainerCls = make_completion_only_sft_trainer(SFTTrainer) if args.completion_only_lm_head else SFTTrainer
    trainer = TrainerCls(model=model, args=cfg, train_dataset=train, eval_dataset=evals, processing_class=tok)
    mask_info = verify_completion_only_masking(trainer, train, tok)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    elapsed_s = round(time.perf_counter() - t0, 1)

    if args.qat:
        model = apply_qat(trainer.model, "convert")
        trainer.model = model

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    summary = {
        "mode": "sft",
        "base_model": args.model,
        "out": str(args.out),
        "merge_out": str(args.merge_out) if args.merge_out else None,
        "train_rows": len(train),
        "upsample_pragmatic": args.upsample_pragmatic,
        "upsample_multiturn": args.upsample_multiturn,
        "eval_rows": len(evals) if evals is not None else 0,
        "chat_template": args.chat_template,
        "enable_thinking": args.enable_thinking,
        "max_seq_len": args.max_seq_len,
        "lora_r": args.lora_r if args.lora else None,
        "lr": args.lr,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "train_loss": getattr(result, "training_loss", None),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": elapsed_s,
        "masking_check": mask_info,
        "log_history": list(trainer.state.log_history),
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[SFT] adapter saved to {args.out} | peak_vram={peak_vram_mb} MB | elapsed={elapsed_s}s", flush=True)

    if args.merge_out is not None:
        save_merged_checkpoint(trainer.model, tok, args.merge_out)
    return 0


def grpo_snapshots(args: argparse.Namespace) -> list[Any]:
    from npc_bench.canon_pack import list_world_ids
    from npc_bench.s2_data_pipeline import sample_snapshots
    worlds = list(list_world_ids("train", include_micro=True))
    snaps = sample_snapshots(
        per_regime=args.grpo_per_regime,
        seed=args.seed,
        seeds_per_regime=args.grpo_seeds_per_regime,
        worlds=worlds,
        contrastive_rate=0.25,
        audience_pairs=args.grpo_extra // 2,
        routine_snapshots=args.grpo_extra,
        game_snapshots=args.grpo_game_snapshots if args.grpo_game_snapshots is not None else args.grpo_extra * 2,
        memory_pairs=args.grpo_extra // 2,
        injection_rate=0.15,
        quiet_share=args.grpo_quiet_share,
        oversample_rare=True,
        keep_replay_state=args.grpo_replay,
    )
    holdout = set(list_world_ids("eval_holdout", include_micro=True))
    assert not any(s.canon is not None and s.canon.world_id in holdout for s in snaps), "holdout leak in GRPO prompts"
    if args.limit_train > 0:
        snaps = snaps[:args.limit_train]
    return snaps


def _grpo_config_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    from trl import GRPOConfig
    sig = inspect.signature(GRPOConfig.__init__).parameters
    kw: dict[str, Any] = {
        "output_dir": str(args.out),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "num_generations": args.num_generations,
        "max_completion_length": args.max_new_tokens,
        "temperature": args.temperature,
        "beta": args.kl_beta,
        "loss_type": args.grpo_loss_type,
        "mask_truncated_completions": True,
        "optim": args.optim,
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "report_to": "none",
        "seed": args.seed,
        **precision(),
    }
    if args.max_steps > 0:
        kw["max_steps"] = args.max_steps
    if "warmup_steps" in sig and "warmup_ratio" not in sig:
        kw["warmup_steps"] = 0.05
    elif "warmup_ratio" in sig:
        kw["warmup_ratio"] = 0.05
    use_grad_ckpt = _resolve_grad_ckpt(args)
    if "activation_checkpointing" in sig:
        kw["activation_checkpointing"] = bool(use_grad_ckpt)
        if use_grad_ckpt:
            kw["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    elif "gradient_checkpointing" in sig:
        kw["gradient_checkpointing"] = bool(use_grad_ckpt)
        if use_grad_ckpt:
            kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return {k: v for k, v in kw.items() if k in sig}


def run_grpo(args: argparse.Namespace) -> int:
    import torch
    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer
    from npc_bench.s2_local_brain import make_trl_reward

    t0 = time.perf_counter()
    snaps = grpo_snapshots(args)
    by_id = {s.snapshot_id: s for s in snaps}

    # For GRPO with LoRA + KL beta > 0, pass base model + peft_config to GRPOTrainer so TRL uses
    # adapter-disabled base weights as the KL reference with ZERO extra reference-model copy in VRAM.
    model, tok = load_model(args.model, args, apply_lora=False)
    tok.padding_side = "left"
    if getattr(model, "generation_config", None) is not None and tok.eos_token_id is not None:
        model.generation_config.eos_token_id = tok.eos_token_id
    peft_cfg = build_lora_config(args, model) if args.lora else None

    ds = Dataset.from_list([
        {
            "prompt": format_prompt_for_model(s.messages(), tok, args.chat_template, args.enable_thinking),
            "snapshot_id": s.snapshot_id,
        }
        for s in snaps
    ])
    print(f"[GRPO] prompts={len(snaps)} num_generations={args.num_generations} loss_type={args.grpo_loss_type} "
          f"beta={args.kl_beta} max_new_tokens={args.max_new_tokens} temp={args.temperature}", flush=True)

    cfg = GRPOConfig(**_grpo_config_kwargs(args))
    base_reward_fn = make_trl_reward(by_id, replay=args.grpo_replay)
    diag = {"calls": 0, "n": 0, "valid": 0, "accepted": 0, "silent": 0, "non_none_ga": 0, "r_sum": 0.0}

    def tracked_reward(prompts: Sequence[Any], completions: Sequence[Any], snapshot_id: Sequence[str],
                       **kw: Any) -> list[float]:
        from npc_bench.s2_data_pipeline import parse_sample
        from npc_bench.s2_local_brain import score_completion
        rewards = base_reward_fn(prompts, completions, snapshot_id, **kw)
        diag["calls"] += 1
        for c, sid, r in zip(completions, snapshot_id, rewards):
            if isinstance(c, list):
                c = c[-1]["content"] if c else ""
            text = strip_stop(str(c))
            sample, _ = parse_sample(text)
            diag["n"] += 1
            diag["r_sum"] += float(r)
            if sample is not None:
                diag["valid"] += 1
                if sample.get("mode") == "silent":
                    diag["silent"] += 1
                ga = sample.get("game_action") or {}
                if isinstance(ga, Mapping) and ga.get("cmd", "none") != "none":
                    diag["non_none_ga"] += 1
                _, info = score_completion(text, by_id[sid], replay=args.grpo_replay)
                if info.get("accepted"):
                    diag["accepted"] += 1
        if diag["calls"] % 10 == 0 and diag["n"] > 0:
            n = diag["n"]
            print(f"[GRPO diag call={diag['calls']}] mean_r={diag['r_sum']/n:.3f} "
                  f"json_valid={100*diag['valid']/n:.1f}% accepted={100*diag['accepted']/n:.1f}% "
                  f"silent={100*diag['silent']/n:.1f}% non_none_ga={100*diag['non_none_ga']/n:.1f}%",
                  flush=True)
            for k in ("n", "valid", "accepted", "silent", "non_none_ga"):
                diag[k] = 0
            diag["r_sum"] = 0.0
        return rewards

    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[tracked_reward],
        args=cfg,
        train_dataset=ds,
        processing_class=tok,
        peft_config=peft_cfg,
    )
    if args.lora:
        log_lora_modules(trainer.model)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    elapsed_s = round(time.perf_counter() - t0, 1)

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    summary = {
        "mode": "grpo",
        "base_model": args.model,
        "out": str(args.out),
        "merge_out": str(args.merge_out) if args.merge_out else None,
        "prompts": len(snaps),
        "num_generations": args.num_generations,
        "loss_type": args.grpo_loss_type,
        "kl_beta": args.kl_beta,
        "lr": args.lr,
        "max_steps": args.max_steps,
        "train_loss": getattr(result, "training_loss", None),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": elapsed_s,
        "log_history": list(trainer.state.log_history),
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[GRPO] adapter saved to {args.out} ({len(snaps)} verifier-graded prompts) | "
          f"peak_vram={peak_vram_mb} MB | elapsed={elapsed_s}s", flush=True)

    if args.merge_out is not None:
        save_merged_checkpoint(trainer.model, tok, args.merge_out)
    return 0


def _dpo_loss_type_value(names: Sequence[str]) -> Any:
    """``DPOConfig.loss_type`` is ``list[str]`` in TRL 1.19 (a plain ``str`` in older releases)."""
    from dataclasses import MISSING
    from trl import DPOConfig
    f = getattr(DPOConfig, "__dataclass_fields__", {}).get("loss_type")
    is_list = f is not None and (f.default_factory is not MISSING or isinstance(f.default, list))
    return list(names) if is_list else names[0]


def _dpo_config_kwargs(args: argparse.Namespace) -> dict[str, Any]:
    from trl import DPOConfig
    sig = inspect.signature(DPOConfig.__init__).parameters
    kw: dict[str, Any] = {
        "output_dir": str(args.out),
        "num_train_epochs": args.epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.eval_batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.lr,
        "lr_scheduler_type": "cosine",
        "beta": args.dpo_beta,
        "max_length": args.max_seq_len,
        "precompute_ref_log_probs": False,
        "optim": args.optim,
        "logging_steps": args.logging_steps,
        "save_strategy": args.save_strategy,
        "eval_strategy": "no",
        "report_to": "none",
        "seed": args.seed,
        "dataloader_num_workers": args.num_workers,
        **precision(),
    }
    if args.max_steps > 0:
        kw["max_steps"] = args.max_steps
    if "warmup_steps" in sig and "warmup_ratio" not in sig:
        kw["warmup_steps"] = 0.05
    elif "warmup_ratio" in sig:
        kw["warmup_ratio"] = 0.05
    use_grad_ckpt = _resolve_grad_ckpt(args)
    if "activation_checkpointing" in sig:
        kw["activation_checkpointing"] = bool(use_grad_ckpt)
        if use_grad_ckpt:
            kw["activation_checkpointing_kwargs"] = {"use_reentrant": False}
    elif "gradient_checkpointing" in sig:
        kw["gradient_checkpointing"] = bool(use_grad_ckpt)
        if use_grad_ckpt:
            kw["gradient_checkpointing_kwargs"] = {"use_reentrant": False}
    return {k: v for k, v in kw.items() if k in sig}


def build_dpo_config(args: argparse.Namespace) -> tuple[Any, dict[str, Any]]:
    """``DPOConfig`` with RPO-style ``loss_type=["sigmoid", "sft"]`` + ``loss_weights=[1.0, w]`` when
    ``--dpo-sft-weight w > 0`` and the installed TRL supports it; otherwise plain ``"sigmoid"`` DPO."""
    from trl import DPOConfig
    sig = inspect.signature(DPOConfig.__init__).parameters
    base = _dpo_config_kwargs(args)
    w = float(args.dpo_sft_weight)
    if w > 0.0 and "loss_weights" in sig:
        try:
            cfg = DPOConfig(**base, loss_type=_dpo_loss_type_value(["sigmoid", "sft"]), loss_weights=[1.0, w])
            if list(cfg.loss_type if isinstance(cfg.loss_type, list) else [cfg.loss_type]) == ["sigmoid", "sft"]:
                return cfg, {"loss_type": ["sigmoid", "sft"], "loss_weights": [1.0, w], "rpo": True}
        except (TypeError, ValueError) as exc:
            print(f"[DPO] multi-loss sigmoid+sft unsupported ({exc}); falling back to loss_type='sigmoid'", flush=True)
    elif w > 0.0:
        print("[DPO] installed TRL DPOConfig has no loss_weights; falling back to loss_type='sigmoid'", flush=True)
    cfg = DPOConfig(**base, loss_type=_dpo_loss_type_value(["sigmoid"]))
    return cfg, {"loss_type": ["sigmoid"], "loss_weights": None, "rpo": False}


def run_dpo(args: argparse.Namespace) -> int:
    import torch
    from datasets import Dataset
    from trl import DPOTrainer
    from npc_bench.canon_pack import list_world_ids

    t0 = time.perf_counter()
    raw = load_jsonl(args.dpo_train)
    if args.limit_train > 0:
        raw = raw[:args.limit_train]
    rows = [normalize_dpo_row(r) for r in raw]
    holdout = list_world_ids("eval_holdout", include_micro=True)
    gate = assert_dpo_rows_clean(rows, holdout)
    print(f"[DPO gate PASSED] rows={gate['rows']} holdout_rows=0 cadence_hint_rows=0 "
          f"(holdout worlds: {', '.join(holdout)})", flush=True)

    if not args.lora:
        print("[DPO] --mode dpo always trains a LoRA adapter (the adapter-disabled base is the KL reference)",
              flush=True)
        args.lora = True
    model, tok = load_model(args.model, args, apply_lora=False)
    peft_cfg = build_lora_config(args, model)
    ds = Dataset.from_list(format_dpo_rows(rows, tok, args.chat_template, args.enable_thinking))
    cfg, loss_info = build_dpo_config(args)
    print(f"[DPO] pairs={len(ds)} beta={args.dpo_beta} loss={loss_info['loss_type']} "
          f"weights={loss_info['loss_weights']} max_length={args.max_seq_len} chat_template={args.chat_template}",
          flush=True)
    trainer = DPOTrainer(model=model, args=cfg, train_dataset=ds, processing_class=tok, peft_config=peft_cfg)
    log_lora_modules(trainer.model)

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    result = trainer.train()
    peak_vram_mb = round(torch.cuda.max_memory_allocated() / (1024 ** 2), 1) if torch.cuda.is_available() else 0.0
    elapsed_s = round(time.perf_counter() - t0, 1)

    args.out.mkdir(parents=True, exist_ok=True)
    trainer.save_model(str(args.out))
    tok.save_pretrained(str(args.out))
    summary = {
        "mode": "dpo",
        "base_model": args.model,
        "out": str(args.out),
        "merge_out": str(args.merge_out) if args.merge_out else None,
        "dpo_train": str(args.dpo_train),
        "pairs": len(ds),
        "gate": gate,
        "beta": args.dpo_beta,
        "sft_weight": args.dpo_sft_weight,
        **loss_info,
        "chat_template": args.chat_template,
        "enable_thinking": args.enable_thinking,
        "max_seq_len": args.max_seq_len,
        "lora_r": args.lora_r,
        "lr": args.lr,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "train_loss": getattr(result, "training_loss", None),
        "peak_vram_mb": peak_vram_mb,
        "elapsed_s": elapsed_s,
        "log_history": list(trainer.state.log_history),
    }
    (args.out / "train_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"[DPO] adapter saved to {args.out} | peak_vram={peak_vram_mb} MB | elapsed={elapsed_s}s", flush=True)

    if args.merge_out is not None:
        save_merged_checkpoint(trainer.model, tok, args.merge_out)
    return 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--mode", choices=("sft", "grpo", "dpo"), default="sft")
    ap.add_argument("--model", default=MODELS[0], help=f"base model or checkpoint ({' | '.join(MODELS)})")
    ap.add_argument("--train", type=Path, default=ROOT / "data" / "s2_sft_train.jsonl")
    ap.add_argument("--eval", type=Path, default=ROOT / "data" / "s2_sft_eval.jsonl")
    ap.add_argument("--out", type=Path, default=ROOT / "checkpoints" / "wp4" / "s2_sft_lora")
    ap.add_argument("--merge-out", "--save-merged", dest="merge_out", type=Path, default=None,
                    help="optional path to save merged standalone checkpoint")
    ap.add_argument("--chat-template", action="store_true", help="render prompts with tokenizer.apply_chat_template")
    ap.add_argument("--enable-thinking", action="store_true", help="enable thinking inside chat template (default: False)")
    ap.add_argument("--lora", action="store_true", help="LoRA instead of full fine-tuning")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=None)
    ap.add_argument("--lora-dropout", type=float, default=0.05)
    ap.add_argument("--lora-targets", default="all-linear", help="'all-linear' or comma-separated module leaf names")
    ap.add_argument("--unsloth", action="store_true", help="use Unsloth FastLanguageModel")
    ap.add_argument("--qat", action="store_true", help="TorchAO INT4 QAT prepare/convert around SFT")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--limit-train", type=int, default=0)
    ap.add_argument("--limit-eval", type=int, default=0)
    ap.add_argument("--batch-size", type=int, default=1)
    ap.add_argument("--eval-batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-seq-len", type=int, default=4608)
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--temperature", type=float, default=0.8)
    ap.add_argument("--num-generations", type=int, default=4)
    ap.add_argument("--kl-beta", type=float, default=0.04)
    ap.add_argument("--loss-type", default="nll", help="SFT loss_type ('nll' uses fused/chunked LM head in TRL 1.19+)")
    ap.add_argument("--grpo-loss-type", default="dapo", choices=("dapo", "dr_grpo", "grpo", "bnpo"))
    ap.add_argument("--optim", default="adamw_torch_fused")
    ap.add_argument("--grad-ckpt", dest="grad_ckpt", action="store_true", default=None,
                    help="force gradient checkpointing on")
    ap.add_argument("--no-grad-ckpt", "--no-gradient-checkpointing", dest="grad_ckpt", action="store_false",
                    help="disable gradient checkpointing (default: auto-disable on >=20 GB GPUs)")
    ap.add_argument("--group-by-length", dest="group_by_length", action="store_true", default=True)
    ap.add_argument("--no-group-by-length", dest="group_by_length", action="store_false")
    ap.add_argument("--num-workers", type=int, default=2)
    ap.add_argument("--no-completion-only-lm-head", dest="completion_only_lm_head", action="store_false", default=True)
    ap.add_argument("--logging-steps", type=int, default=10)
    ap.add_argument("--save-strategy", default="epoch", choices=("no", "steps", "epoch"))
    ap.add_argument("--eval-strategy", default="epoch", choices=("no", "steps", "epoch"))
    ap.add_argument("--grpo-per-regime", type=int, default=12)
    ap.add_argument("--grpo-seeds-per-regime", type=int, default=2)
    ap.add_argument("--grpo-extra", type=int, default=64)
    ap.add_argument("--grpo-game-snapshots", type=int, default=None)
    ap.add_argument("--grpo-quiet-share", type=float, default=0.35)
    ap.add_argument("--grpo-replay", action="store_true", help="include the 30-tick engine replay in the reward")
    ap.add_argument("--upsample-pragmatic", type=int, default=1,
                    help="--mode sft: repeat meta.source=='pragmatic_dialogue' train rows N times (deterministic shuffle)")
    ap.add_argument("--upsample-multiturn", type=int, default=1,
                    help="--mode sft: repeat meta.has_recent_dialogue train rows N times (deterministic shuffle)")
    ap.add_argument("--dpo-train", type=Path, default=ROOT / "data" / "s2_pragmatic_1200_dpo.jsonl",
                    help="--mode dpo: JSONL of {prompt_messages, chosen_completion, rejected_completion} "
                         "or {prompt, chosen, rejected}")
    ap.add_argument("--dpo-beta", type=float, default=0.1, help="--mode dpo: DPO beta (KL strength)")
    ap.add_argument("--dpo-sft-weight", type=float, default=0.15,
                    help="--mode dpo: RPO NLL weight on chosen (loss_type=[sigmoid, sft]); 0 = plain sigmoid DPO")
    ap.add_argument("--seed", type=int, default=42)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        import torch  # noqa: F401
        import trl  # noqa: F401
    except ImportError as exc:
        print(f"train_s2_sft.py needs torch + transformers + trl + datasets (+ peft / unsloth / torchao): {exc}",
              file=sys.stderr)
        return 2
    if args.qat:
        try:
            import torchao  # noqa: F401
        except ImportError:
            print("--qat needs torchao (pip install torchao)", file=sys.stderr)
            return 2
    if args.mode == "sft" and not args.train.exists():
        print(f"{args.train} not found: run scripts/format_s2_sft.py first", file=sys.stderr)
        return 2
    if args.mode == "dpo":
        if not args.dpo_train.exists():
            print(f"{args.dpo_train} not found: run scripts/gen_pragmatic_dialogues.py first", file=sys.stderr)
            return 2
        return run_dpo(args)
    return run_sft(args) if args.mode == "sft" else run_grpo(args)


if __name__ == "__main__":
    sys.exit(main())

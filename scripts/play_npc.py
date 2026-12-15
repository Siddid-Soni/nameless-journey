#!/usr/bin/env python3
"""Live interactive NPC sandbox (WP5 sprint, Part 3).

Type free-form text to the NPC, or a command:

    /stare [text]      walk up close and stare (optionally say something)
    /shove [text]      shove the NPC
    /weapon [text]     draw a weapon
    /bribe <amt> [text]
    /beat <rain|dusk_curfew|police_cordon|...>   shift the world beat
    /memory <hostile|warm|debt|favor|odd|none>   seed what the NPC remembers about you
    /quit              export the HTML5 replay and exit

Each turn runs the live npc-bench engine (30 ticks of physics after the NPC decides), with System 1 =
``TorchSystem1Policy`` (``--s1-ckpt``) or ``HumanPriorSystem1``, and System 2 = mock teacher, an OpenAI-compatible
endpoint (``--s2-backend openai``: vLLM / OpenCode Go) or a local HF checkpoint (``--s2-backend hf``).  Every
NPC decision is graded live by ``validate_s2_sample`` (checks #1-#12).

    python scripts/play_npc.py --world corner_laundromat --npc auto --s2-backend mock \\
        --export-replay results/live_session.html
"""
from __future__ import annotations

import os
import warnings

# Silence noisy Triton / Transformers startup spam before any ML imports happen.
os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
warnings.filterwarnings("ignore", message=r".*past_key_values.*")
warnings.filterwarnings("ignore", message=r".*causal_conv1d.*")
warnings.filterwarnings("ignore", message=r".*TRITON_DEFAULT_FP_FUSION.*")
warnings.filterwarnings("ignore", message=r".*torch_dtype.*")

import argparse
import logging
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from npc_bench.canon_pack import get_world  # noqa: E402
from npc_bench.human_priors import HumanPriorSystem1  # noqa: E402
from npc_bench.open_play import (  # noqa: E402
    OpenDialogueSession, TurnResult, inject_l3_context, parse_player_input,
)
from npc_bench.s2_data_pipeline import (  # noqa: E402
    DecisionSnapshot, MockTeacher, ValidationResult, _rejection, new_teacher_stats, parse_sample, to_packet,
    validate_s2_sample,
)

RETRY_NOTE = (
    "[RETRY_NOTE: do not repeat your earlier line or opening phrase; "
    "directly answer what they just said in a fresh way]"
)
RETRYABLE_REASONS: frozenset[str] = frozenset({"scene_dedup", "bark_cooldown", "meta_or_actor_leak"})


def suppress_ml_warnings() -> None:
    """Suppress noisy HF / Triton / causal_conv1d console logs during interactive chat."""
    os.environ.setdefault("TRITON_DEFAULT_FP_FUSION", "1")
    warnings.filterwarnings("ignore", message=r".*past_key_values.*")
    warnings.filterwarnings("ignore", message=r".*causal_conv1d.*")
    warnings.filterwarnings("ignore", message=r".*TRITON_DEFAULT_FP_FUSION.*")
    warnings.filterwarnings("ignore", message=r".*torch_dtype.*")
    try:
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
    except Exception:
        pass
    for logger_name in (
        "transformers",
        "transformers.models",
        "transformers.modeling_utils",
        "transformers.generation",
    ):
        logging.getLogger(logger_name).setLevel(logging.ERROR)


class LocalBrainTeacher:
    """Adapts :class:`LocalSystem2Brain` (hf / openai backends) to the pipeline ``Teacher`` protocol."""

    def __init__(self, brain: Any, name: str) -> None:
        self.brain = brain
        self.name = name
        self.model = getattr(brain, "model_name", name)
        self.stats = new_teacher_stats()
        self.turn_latencies_ms: list[float] = []
        self.parse_errors: int = 0
        self.latent_sink: Optional[Callable[[str, int, Any], None]] = None
        self.last_latent_norm: Optional[float] = None

    def generate(
        self,
        snapshot: DecisionSnapshot,
        n: int,
        *,
        temperature: Optional[float] = None,
    ) -> list[str]:
        import time
        import numpy as np
        outs: list[str] = []
        for _ in range(max(1, n)):
            t0 = time.perf_counter()
            if temperature is not None:
                raw = self.brain.generate([snapshot.messages()], temperature=temperature)[0]
            else:
                raw = self.brain.generate([snapshot.messages()])[0]
            self.turn_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            sample, _err = parse_sample(raw)
            if sample is None:
                self.parse_errors += 1
            h_vec = getattr(self.brain, "last_hidden_vec", None)
            if h_vec is not None:
                self.last_latent_norm = float(np.linalg.norm(h_vec))
                if self.latent_sink is not None:
                    self.latent_sink(snapshot.npc_id, int(snapshot.tick), h_vec)
            outs.append(raw)
        return outs


def _is_retryable_rejection(rej: dict[str, Any]) -> bool:
    reasons = set(rej.get("reasons") or [])
    if rej.get("reason"):
        reasons.add(str(rej["reason"]))
    if reasons & RETRYABLE_REASONS:
        return True
    return rej.get("category") in (5, 10, 12)


def _is_soft_dedup_rejection(rej: dict[str, Any]) -> bool:
    reasons = [str(r) for r in (rej.get("reasons") or ([rej.get("reason")] if rej.get("reason") else []))]
    if not reasons:
        return False
    detail = str(rej.get("detail") or "").lower()
    for r in reasons:
        if r == "scene_dedup":
            continue
        if r == "meta_or_actor_leak" and ("same opening filler" in detail or "same closing catchphrase" in detail):
            continue
        return False
    return True


def _call_teacher_generate(teacher: Any, snap: DecisionSnapshot, n: int, temp_override: Optional[float]) -> list[str]:
    if temp_override is not None and isinstance(teacher, LocalBrainTeacher):
        return teacher.generate(snap, n, temperature=temp_override)
    brain = getattr(teacher, "brain", None)
    if temp_override is not None and brain is not None and hasattr(brain, "temperature"):
        prev = brain.temperature
        brain.temperature = temp_override
        try:
            return teacher.generate(snap, n)
        finally:
            brain.temperature = prev
    return teacher.generate(snap, n)


def run_live_turn(
    sess: OpenDialogueSession,
    teacher: Any,
    player_text: str,
    player_action: str = "none",
    amount: int = 0,
    *,
    candidates: int = 1,
    replay: bool = True,
    max_retries: int = 2,
    base_temperature: Optional[float] = None,
    retry_temp_step: float = 0.15,
    max_temperature: float = 0.95,
    allow_soft_dedup_fallback: bool = True,
) -> TurnResult:
    """Execute one live chat turn with up to ``max_retries`` L3-only retries on Check #5/#10 failures."""
    sess.apply_player(player_text, player_action, amount)
    brain_temp = getattr(getattr(teacher, "brain", None), "temperature", 0.65)
    t0 = float(brain_temp if base_temperature is None else base_temperature)
    state: dict[str, Any] = {"attempts": 1}

    def decide(snap: DecisionSnapshot) -> tuple[list[ValidationResult], list[dict[str, Any]], Optional[Any]]:
        all_rejections: list[dict[str, Any]] = []
        soft_fallback: Optional[tuple[dict[str, Any], str]] = None

        for attempt in range(max(0, int(max_retries)) + 1):
            state["attempts"] = attempt + 1
            if attempt == 0:
                outbound = snap
                temp_override = None
            else:
                outbound = inject_l3_context(snap, RETRY_NOTE)
                temp_override = min(float(max_temperature), t0 + float(retry_temp_step) * attempt)

            raws = _call_teacher_generate(teacher, outbound, candidates, temp_override)
            accepted: list[ValidationResult] = []
            attempt_rej: list[dict[str, Any]] = []
            for idx, raw in enumerate(raws):
                vr = validate_s2_sample(raw, snap, replay=replay, scene_ledger=sess.ledger)
                if vr.accepted:
                    accepted.append(vr)
                else:
                    rdict = _rejection(snap, idx, vr, raw, teacher)
                    rdict["attempt"] = attempt + 1
                    attempt_rej.append(rdict)
                    if allow_soft_dedup_fallback and _is_soft_dedup_rejection(rdict) and vr.sample is not None:
                        pkt_ok, _ = to_packet(vr.sample, snap)
                        if pkt_ok is not None:
                            soft_fallback = (vr.sample, f"{vr.reason}: {vr.detail}")
            if accepted:
                return accepted, all_rejections, teacher
            all_rejections.extend(attempt_rej)
            if not any(_is_retryable_rejection(r) for r in attempt_rej):
                break

        if allow_soft_dedup_fallback and soft_fallback is not None:
            sample, detail = soft_fallback
            vr = ValidationResult(True, "soft_dedup_fallback", ["soft_dedup_fallback"], detail, sample)
            return [vr], all_rejections, teacher
        return [], all_rejections, teacher

    res = sess.npc_turn(decide, player_text, player_action)
    res.attempts = int(state["attempts"])
    return res


def make_s2(args: argparse.Namespace) -> Any:
    if args.s2_backend == "mock":
        return MockTeacher(args.seed)
    suppress_ml_warnings()
    from npc_bench.s2_local_brain import LocalSystem2Brain
    if args.s2_backend == "openai":
        key = os.environ.get(args.api_key_env, "EMPTY")
        brain = LocalSystem2Brain(
            args.s2_model,
            "openai",
            base_url=args.s2_base_url,
            api_key=key,
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            prompt_mode=args.prompt_mode,
        )
    else:
        brain = LocalSystem2Brain(
            args.s2_model,
            "hf",
            temperature=args.temperature,
            top_p=args.top_p,
            repetition_penalty=args.repetition_penalty,
            use_chat_template=not args.no_chat_template,
            enable_thinking=args.enable_thinking,
            use_prefix_cache=not args.no_prefix_cache,
            compile_decode=not args.no_compile,
            return_latent=True,
            prompt_mode=args.prompt_mode,
            quant=None if args.quant == "none" else args.quant,
            constrained=args.constrained,
            persona_bank_path=args.persona_bank,
            style_alpha=args.style_alpha,
            affect_alpha=args.affect_alpha,
            persona_mode=args.persona_mode,
        )
        brain._load_hf()
    return LocalBrainTeacher(brain, f"{args.s2_backend}:{args.s2_model}")


def make_s1_factory(args: argparse.Namespace) -> Callable[[int], Any]:
    ckpt_spec = args.s1_ckpt
    bridge_spec = getattr(args, "bridge", None)
    if bridge_spec:
        suppress_ml_warnings()
        try:
            from npc_bench.bridge import BridgedSystem1Wrapper, load_bridge
            from npc_bench.s1_models import load_checkpoint
        except ImportError as exc:
            print(f"[warn] --bridge needs torch ({exc}); using HumanPriorSystem1")
            return lambda seed: HumanPriorSystem1(seed)
        s1_path = ckpt_spec or "checkpoints/wp5/s1_v2_bridged.pt"
        bridged_onnx = getattr(args, "s1_bridged_onnx", None)
        if bridged_onnx:
            try:
                import onnxruntime  # noqa: F401
            except ImportError as exc:
                print(f"[warn] --s1-bridged-onnx needs onnxruntime ({exc}); using the Torch bridged S1")
            else:
                meta = None if str(s1_path).endswith(".onnx") or not Path(s1_path).exists() else s1_path
                return BridgedSystem1Wrapper.factory(meta, bridge_spec, backend="onnx", onnx_path=bridged_onnx)
        model, payload = load_checkpoint(s1_path, map_location="cpu")
        bridge, _bp = load_bridge(bridge_spec, map_location="cpu")
        th = payload.get("extra", {}).get("interrupt_threshold")
        if th is None:
            th = payload.get("metrics", {}).get("calibrated_threshold", 0.5)
        misc_loss = str(payload.get("extra", {}).get("misc_loss", "ce"))
        return lambda seed: BridgedSystem1Wrapper(
            model, bridge=bridge, seed=seed, interrupt_threshold=float(th), misc_loss=misc_loss, device="cpu",
        )
    if ckpt_spec:
        spec_str = str(ckpt_spec)
        if spec_str.endswith(".onnx") or ".onnx:" in spec_str:
            try:
                from npc_bench.s1_policy_wrapper import OnnxSystem1Policy
            except ImportError as exc:
                print(f"[warn] --s1-ckpt onnx needs onnxruntime ({exc}); using HumanPriorSystem1")
            else:
                if ":" in spec_str:
                    onnx_p, meta_p = spec_str.split(":", 1)
                    meta_path: Optional[Path] = Path(meta_p)
                else:
                    onnx_p = spec_str
                    sib = Path(onnx_p).with_name("s1_gru_v2.pt")
                    meta_path = sib if sib.exists() else None
                return OnnxSystem1Policy.factory(Path(onnx_p), meta_path)
        else:
            suppress_ml_warnings()
            try:
                from npc_bench.s1_policy_wrapper import TorchSystem1Policy
            except ImportError as exc:                 # torch missing: say so, fall back to the human prior
                print(f"[warn] --s1-ckpt needs torch ({exc}); using HumanPriorSystem1")
            else:
                return TorchSystem1Policy.factory(ckpt_spec)
    return lambda seed: HumanPriorSystem1(seed)


def resolve_card(world_id: str, npc: str) -> Optional[str]:
    if npc in ("", "auto"):
        return None
    w = get_world(world_id)
    for c in w.roster:
        if npc.lower() in (c.card_id.lower(), c.name.lower()) or c.name.lower().startswith(npc.lower()):
            return c.card_id
    raise SystemExit(f"no NPC {npc!r} in {world_id}; choose from: " + ", ".join(f"{c.card_id} ({c.name})"
                                                                              for c in w.roster))


def format_turn(res: TurnResult, sess: OpenDialogueSession, *, clean: bool = False, debug: bool = False) -> list[str]:
    lines: list[str] = []
    if res.snapshot is None:
        lines.append("  [ACTION] (no new decision this turn; the NPC keeps doing what it was doing)")
    else:
        sample = res.accepted.sample if res.accepted is not None else None
        if sample is None and res.rejections:
            lines.append(f"  [CHECKS] {res.check_status}")
            r = res.rejections[0]
            say = r.get("say")
            lines.append(f"  [REJECTED] intent={r.get('intent')} say={say!r}")
        if sample is not None:
            ga = sample.get("game_action") or {}
            st = sample.get("stance") or {}
            stance = " ".join(f"{k}={float(v):.2f}" for k, v in st.items())
            cmd = ga.get("cmd", "none") if isinstance(ga, dict) else "none"
            say_text = sample.get("say") if sample.get("mode") == "speak" and sample.get("say") else "(silent)"
            if clean:
                lines.append(f"  [SAY] {say_text}")
                if cmd != "none":
                    lines.append(f"  [ACTION] {sample.get('intent')} -> {sample.get('target_id')} | "
                                 f"game_action={cmd}({ga.get('target', '')})")
            else:
                lines.append(f"  [THOUGHT] {sample.get('reasoning', '')}")
                lines.append(f"  [ACTION] {sample.get('intent')} -> {sample.get('target_id')} | game_action={cmd}"
                             + (f"({ga.get('target', '')})" if cmd != "none" else "") + f" | stance {stance}")
                lines.append(f"  [SAY] {say_text}")
                if debug or not res.soft_fallback:
                    lines.append(f"  [CHECKS] {res.check_status} (#1-#12)")
            if debug and res.rejections:
                for r in res.rejections:
                    lines.append(f"  [DEBUG-RETRY] attempt={r.get('attempt', '?')} check=#{r.get('category')} "
                                 f"{r.get('reason')}: {str(r.get('detail') or '')[:90]} | say={r.get('say')!r}")
    b, a = res.meters_before, res.meters_after
    moved = " ".join(f"{k} {b.get(k, 0):.2f}->{a.get(k, 0):.2f}" for k in ("stress", "patience"))
    mem = sess.player_memory()
    lines.append(f"  [METERS] {moved} | player_memory: {'; '.join(mem[:2]) if mem else '(none)'}")
    return lines


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--world", default="corner_laundromat")
    ap.add_argument("--npc", default="auto", help="card id / name, or auto")
    ap.add_argument("--memory", default="none")
    ap.add_argument("--s2-backend", choices=("mock", "openai", "hf"), default="mock")
    ap.add_argument("--s2-model", default="")
    ap.add_argument("--s2-base-url", default="http://localhost:8000/v1")
    ap.add_argument("--api-key-env", default="OPENAI_API_KEY")
    ap.add_argument("--temperature", type=float, default=0.65,
                    help="live chat sampling temperature (default: 0.65; pass 0.0 for greedy debugging)")
    ap.add_argument("--top-p", type=float, default=0.90, help="nucleus sampling top-p (default: 0.90)")
    ap.add_argument("--repetition-penalty", type=float, default=1.12,
                    help="repetition penalty on generated tokens (default: 1.12)")
    ap.add_argument("--max-retries", type=int, default=2,
                    help="automatic L3-only retries on Check #5/#10 failures (default: 2)")
    ap.add_argument("--s1-ckpt", "--s1-checkpoint", dest="s1_ckpt", default=None,
                    help="path to WP3/WP5 System-1 .pt or .onnx (optionally model.onnx:meta.pt)")
    ap.add_argument("--bridge", default=None,
                    help="optional WP5 V2 LatentFiLMBridge checkpoint (e.g. checkpoints/wp5/bridge_s3a.pt)")
    ap.add_argument("--s1-bridged-onnx", default=None,
                    help="with --bridge: 4-input bridged S1 ONNX export -> ONNX-accelerated BridgedSystem1Wrapper "
                         "(--s1-ckpt .pt then only supplies interrupt_threshold / misc_loss metadata)")
    ap.add_argument("--no-chat-template", action="store_true", help="disable tokenizer chat template on HF backend")
    ap.add_argument("--enable-thinking", action="store_true", help="enable Qwen3.5 thinking tags (off by default)")
    ap.add_argument("--no-prefix-cache", action="store_true", help="disable L0+L1+L2 prefix caching on HF backend")
    ap.add_argument("--no-compile", action="store_true",
                    help="disable torch.compile 1-token decode speedup on HF backend (compiled is default)")
    ap.add_argument("--compile-decode", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("--quant", choices=("none", "nf4"), default="none",
                    help="HF backend weight quantisation: none (fp16/bf16) or nf4 (bitsandbytes 4-bit)")
    ap.add_argument("--constrained", action="store_true",
                    help="HF backend: XGrammar JSON-schema token bitmask inside the cached/compiled decode loop")
    ap.add_argument("--persona-bank", default=None,
                    help="HF backend: PersonaBank .pt from scripts/build_persona_bank.py (style + affect steering)")
    ap.add_argument("--style-alpha", type=float, default=0.0, help="persona-bank speech_style steering strength")
    ap.add_argument("--affect-alpha", type=float, default=0.0,
                    help="persona-bank stress/patience + warmth steering strength")
    ap.add_argument("--persona-mode", choices=("residual", "lowrank", "both"), default="residual",
                    help="persona-bank steering: residual vectors, rank-r down_proj deltas, or both")
    ap.add_argument("--clean", action="store_true", help="minimal conversation-first display")
    ap.add_argument("--debug", action="store_true", help="show retry diagnostics and soft-dedup warnings")
    ap.add_argument("--candidates", type=int, default=1, help="S2 samples per attempt (first one passing #1-#12 wins)")
    ap.add_argument("--ticks-per-turn", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--prompt-mode", choices=("full", "lean"), default="full",
                    help="S2 prompt layout: full WP2.7 L0 rule book or Lean L0 v2 + role_boundary (default: full)")
    ap.add_argument("--no-replay-check", action="store_true", help="skip the 30-tick split-brain replay check")
    ap.add_argument("--script-turns", nargs="*", default=None,
                    help="non-interactive: play these inputs in order (then /quit)")
    ap.add_argument("--export-replay", type=Path, default=Path("results/live_session.html"))
    args = ap.parse_args(argv)

    teacher = make_s2(args)
    if args.s2_backend == "mock" and args.candidates == 1:
        args.candidates = 3                       # the mock emits [clean, adversarial..., silent]
    sess = OpenDialogueSession(args.world, seed=args.seed, card_id=resolve_card(args.world, args.npc),
                               memory=args.memory, s1_factory=make_s1_factory(args), archetype="live",
                               ticks_per_turn=args.ticks_per_turn, record=True, prompt_mode=args.prompt_mode)
    if hasattr(sess.h.s1, "push_latent") and hasattr(teacher, "latent_sink"):
        teacher.latent_sink = lambda nid, tk, hv: sess.h.s1.push_latent(nid, hv, tk)
    card = sess.card
    s1_name = getattr(sess.h.s1, "name", type(sess.h.s1).__name__)
    print(f"== npc-bench live sandbox | world {args.world} | NPC {card.name} ({card.role_title}, {sess.focal}) | "
          f"S1 {s1_name} | S2 {getattr(teacher, 'name', args.s2_backend)} ==")
    print("Type to talk; /stare /shove /weapon /bribe <amt> /beat <beat> /memory <preset> /quit")
    scripted = list(args.script_turns) if args.script_turns is not None else None
    n_pass = n_turns = 0
    while True:
        if scripted is not None:
            line = scripted.pop(0) if scripted else "/quit"
            print(f"you> {line}")
        else:
            try:
                line = input("you> ")
            except EOFError:
                line = "/quit"
        text, action, amount, control = parse_player_input(line)
        if control is not None:
            kind, val = control
            if kind == "quit":
                break
            try:
                (sess.set_beat if kind == "beat" else sess.set_memory)(val)
                print(f"  [WORLD] {kind} -> {val}")
            except ValueError as exc:
                print(f"  [error] {exc}")
            continue
        if not text and action == "none":
            continue
        lat_before = len(getattr(teacher, "turn_latencies_ms", []))
        res = run_live_turn(
            sess,
            teacher,
            text,
            action,
            amount,
            candidates=args.candidates,
            replay=not args.no_replay_check,
            max_retries=args.max_retries,
            base_temperature=args.temperature,
        )
        n_turns += 1
        n_pass += int(res.strict_passed)
        for ln in format_turn(res, sess, clean=args.clean, debug=args.debug):
            print(ln)
        lats = getattr(teacher, "turn_latencies_ms", None)
        if lats and len(lats) > lat_before:
            turn_ms = sum(lats[lat_before:])
            bstats = getattr(getattr(teacher, "brain", None), "stats", None)
            cache_info = (f" | prefix_cache hits={bstats.prefix_cache_hits}/{bstats.prefix_cache_hits + bstats.prefix_cache_misses}"
                          if bstats is not None else "")
            retry_info = f" | attempts={res.attempts}" if res.attempts > 1 else ""
            lnorm = getattr(teacher, "last_latent_norm", None)
            bridge_info = (f" | bridge h_t_norm={lnorm:.1f}" if (args.bridge and lnorm is not None) else "")
            print(f"  [LATENCY] s2={turn_ms:.1f} ms{retry_info}{cache_info}{bridge_info}")
    rec = sess.recorder
    assert rec is not None
    from npc_bench.viz import export_replay_html
    trace = rec.to_trace(sess.h)
    out = export_replay_html(trace, args.export_replay)
    parse_errs = getattr(teacher, "parse_errors", 0)
    lats = getattr(teacher, "turn_latencies_ms", None)
    lat_str = f", mean_s2={sum(lats) / len(lats):.1f} ms, parse_errors={parse_errs}" if lats else ""
    print(f"session: {n_turns} turns, {n_pass} passed checks #1-#12{lat_str} | replay -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

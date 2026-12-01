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

import argparse
import os
import sys
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from npc_bench.canon_pack import get_world  # noqa: E402
from npc_bench.human_priors import HumanPriorSystem1  # noqa: E402
from npc_bench.open_play import OpenDialogueSession, TurnResult, parse_player_input  # noqa: E402
from npc_bench.s2_data_pipeline import DecisionSnapshot, MockTeacher, new_teacher_stats  # noqa: E402


class LocalBrainTeacher:
    """Adapts :class:`LocalSystem2Brain` (hf / openai backends) to the pipeline ``Teacher`` protocol."""

    def __init__(self, brain: Any, name: str) -> None:
        self.brain = brain
        self.name = name
        self.model = getattr(brain, "model_name", name)
        self.stats = new_teacher_stats()

    def generate(self, snapshot: DecisionSnapshot, n: int) -> list[str]:
        return [self.brain.generate([snapshot.messages()])[0] for _ in range(max(1, n))]


def make_s2(args: argparse.Namespace) -> Any:
    if args.s2_backend == "mock":
        return MockTeacher(args.seed)
    from npc_bench.s2_local_brain import LocalSystem2Brain
    if args.s2_backend == "openai":
        key = os.environ.get(args.api_key_env, "EMPTY")
        brain = LocalSystem2Brain(args.s2_model, "openai", base_url=args.s2_base_url, api_key=key,
                                  temperature=args.temperature)
    else:
        brain = LocalSystem2Brain(args.s2_model, "hf", temperature=args.temperature)
    return LocalBrainTeacher(brain, f"{args.s2_backend}:{args.s2_model}")


def make_s1_factory(args: argparse.Namespace) -> Callable[[int], Any]:
    if args.s1_ckpt:
        try:
            from npc_bench.s1_policy_wrapper import TorchSystem1Policy
        except ImportError as exc:                     # torch missing: say so, fall back to the human prior
            print(f"[warn] --s1-ckpt needs torch ({exc}); using HumanPriorSystem1")
        else:
            return TorchSystem1Policy.factory(args.s1_ckpt)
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


def format_turn(res: TurnResult, sess: OpenDialogueSession) -> list[str]:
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
            lines.append(f"  [THOUGHT] {sample.get('reasoning', '')}")
            lines.append(f"  [ACTION] {sample.get('intent')} -> {sample.get('target_id')} | game_action={cmd}"
                         + (f"({ga.get('target', '')})" if cmd != "none" else "") + f" | stance {stance}")
            lines.append(f"  [SAY] {sample.get('say') if sample.get('mode') == 'speak' and sample.get('say') else '(silent)'}")
            lines.append(f"  [CHECKS] {res.check_status} (#1-#12)")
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
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--s1-ckpt", default=None)
    ap.add_argument("--candidates", type=int, default=1, help="S2 samples per turn (first one passing #1-#12 wins)")
    ap.add_argument("--ticks-per-turn", type=int, default=30)
    ap.add_argument("--seed", type=int, default=0)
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
                               ticks_per_turn=args.ticks_per_turn, record=True)
    card = sess.card
    s1_name = type(sess.h.s1).__name__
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
        res = sess.teacher_turn(teacher, text, action, amount, candidates=args.candidates,
                                replay=not args.no_replay_check)
        n_turns += 1
        n_pass += int(res.accepted is not None)
        for ln in format_turn(res, sess):
            print(ln)
    rec = sess.recorder
    assert rec is not None
    from npc_bench.viz import export_replay_html
    trace = rec.to_trace(sess.h)
    out = export_replay_html(trace, args.export_replay)
    print(f"session: {n_turns} turns, {n_pass} passed checks #1-#12 | replay -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

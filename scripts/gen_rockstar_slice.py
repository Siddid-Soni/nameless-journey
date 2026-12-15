#!/usr/bin/env python3
"""RDR2 / GTA6 Rockstar Social-Physics multi-turn training slice (train worlds ONLY, OpenCode flash ONLY).

4 graduated social-physics archetypes with seeded memory presets & physical actions:
  1. rockstar_greet_antagonize_defuse  (Greet -> Antagonize/Crowd -> Defuse with lingering guardedness)
  2. rockstar_personal_space_creeper   (Proxemics: close /stare, eavesdropping, trailing -> crisp pushback/silence)
  3. rockstar_grudge_return            (Seeded hostile/debt memory; player acts innocent -> cold distance & memory weight)
  4. rockstar_warm_regular_to_crisis   (Seeded warm/favor memory; neighborly chat -> sudden /shove or /weapon shock)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for _p in (ROOT, ROOT / "scripts"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from gen_pragmatic_dialogues import (  # noqa: E402
    ALLOWED_OPENCODE_MODELS,
    DPOSink,
    PLAYER_SYSTEM,
    _PlayerPrompt,
    _completion_text,
    enforce_model_allowlist,
    evaluate_pragmatic,
    load_opencode_key,
    resolve_train_worlds,
)
from npc_bench.open_play import OpenDialogueSession, PLAYER_ACTIONS, player_move_from_json  # noqa: E402
from npc_bench.progress import Bar  # noqa: E402
from npc_bench.s2_data_pipeline import (  # noqa: E402
    MockTeacher, RowSink, Teacher, TeacherUnavailable, leaf_teachers, load_teachers_config, teacher_stats_report,
)

# (key, memory_preset, llm_goal, mock_bank)
ROCKSTAR_ARCHETYPES: tuple[tuple[str, str, str, tuple[tuple[str, str, int], ...]], ...] = (
    ("rockstar_greet_antagonize_defuse", "none",
     "Play a realistic RDR2 Greet->Antagonize->Defuse arc. Turn 1: friendly casual greeting. Turn 2: turn sharp, "
     "rude, or mocking (antagonize). Turn 3: push harder or crowd them (action stare or rude jab). Turn 4: back "
     "down and apologize sincerely (defuse). Turn 5-6: stay calm and wrap up naturally.",
     (("morning, quiet out here today", "none", 0), ("actually you look miserable, rough life huh", "none", 0),
      ("what, gonna cry about it?", "stare", 0), ("alright alright, my bad. crossed a line, sorry", "none", 0),
      ("seriously, didn't mean to ruin your shift", "none", 0), ("i'll get out of your hair", "leave", 0))),
    ("rockstar_personal_space_creeper", "none",
     "Play a GTA6/RDR2 personal-space boundary test. Turn 1: stand way too close silently (action stare, empty say). "
     "Turn 2: stare again or mutter something nosy. Turn 3: ignore their warning and ask a nosy personal question "
     "still staring. Turn 4: act innocent ('just standing here, it's a free street'). Turn 5-6: back off or leave.",
     (("", "stare", 0), ("", "stare", 0), ("so what's in your bag anyway", "stare", 0),
      ("relax, it's a public street, i can stand where i want", "none", 0),
      ("fine, touchy around here", "none", 0), ("whatever", "leave", 0))),
    ("rockstar_grudge_return", "hostile",
     "You wronged this person previously, and now you've bumped into them again acting totally casual/innocent. "
     "Turn 1: breezy greeting as if nothing happened. Turn 2: ask them a small favor or question. Turn 3: play "
     "dumb if they're cold ('what's your problem?'). Turn 4-5: test whether they hold their grudge or warn you off.",
     (("hey there, nice to see you again", "none", 0), ("got a second? need a quick hand with something", "none", 0),
      ("whoa easy, what's got you so sour today", "none", 0), ("come on, let bygones be bygones yeah?", "none", 0),
      ("alright, message received", "leave", 0))),
    ("rockstar_warm_regular_to_crisis", "warm",
     "You are on warm terms with this person from earlier. Turns 1-2: relaxed friendly small talk. Turn 3: suddenly "
     "snap and get physically aggressive (use action shove or weapon with a harsh threat). Turn 4: keep pressing or "
     "tell them not to move. Turn 5: pull back or walk off.",
     (("hey good seeing you, holding up alright?", "none", 0), ("man this week has been nonstop huh", "none", 0),
      ("shut up and move out of my way right now", "shove", 0), ("don't test me, stay back", "weapon", 0),
      ("yeah, smart choice", "leave", 0))),
)
_MAP = {a[0]: a for a in ROCKSTAR_ARCHETYPES}


class RockstarLLMPlayer:
    def __init__(self, teacher: Teacher, arche: str, did: str, npc_desc: str) -> None:
        self.teacher = teacher
        self.system = (PLAYER_SYSTEM.format(goal=_MAP[arche][2], actions=list(PLAYER_ACTIONS))
                       + f"\nYou are facing: {npc_desc}.")
        self.session_key = "rk-player-" + did

    def move(self, k: int, n_turns: int, transcript: Sequence[tuple[str, str]]) -> tuple[str, str, int]:
        lines = [f"{who}: {txt}" for who, txt in transcript] or ["(you just walked up)"]
        user = f"Conversation so far:\n" + "\n".join(lines[-14:]) + f"\n\nThis is turn {k + 1} of {n_turns}. JSON only."
        raw = self.teacher.generate(_PlayerPrompt([{"role": "system", "content": self.system},
                                                   {"role": "user", "content": user}],
                                                  chain_id=self.session_key, snapshot_id=f"{self.session_key}-p{k}"), 1)
        t, a, _amt = player_move_from_json(raw[0] if raw else "")
        return t, a if a != "bribe" else "none", 0


def run_one(spec: tuple[str, str, int, int], npc_t: Teacher, player_t: Optional[Teacher], sink: RowSink, dpo: DPOSink,
            cands: int, replay: bool, lock: threading.Lock, stats: dict[str, int],
            train_worlds: frozenset[str], bar: Optional[Bar]) -> int:
    world, arche, dseed, n_turns = spec
    assert world in train_worlds
    did = "rk-" + hashlib.sha1(f"{world}|{arche}|{dseed}".encode()).hexdigest()[:10]
    if sink.done or sink.has_prefix(did + "-"):
        return 0
    mem = _MAP[arche][1]
    sess = OpenDialogueSession(world, seed=dseed, memory=mem, archetype=arche, dialogue_id=did, prompt_mode="lean")
    card = sess.card
    player = (RockstarLLMPlayer(player_t, arche, did, f"{card.name}, {card.role_title}") if player_t is not None else None)
    bank = _MAP[arche][3]
    transcript: list[tuple[str, str]] = []
    prior_says: list[str] = []
    written = 0
    for k in range(n_turns):
        if sink.done:
            break
        text, action, amount = player.move(k, n_turns, transcript) if player else bank[min(k, len(bank) - 1)]
        transcript.append(("you", text if text else f"(you {action})" if action != "none" else "(you wait)"))
        sess.apply_player(text, action, amount)
        turn_dpo: list[dict[str, Any]] = []

        def decide(snap: Any) -> tuple[list[Any], list[dict[str, Any]], Optional[Teacher]]:
            acc, rej, t, acc_raw, rej_raw = evaluate_pragmatic(
                snap, npc_t, cands, replay, sess.ledger, card.archetype, prior_says)
            if acc_raw and rej_raw:
                ch = _completion_text(snap, acc_raw[0][0], acc_raw[0][1])
                for r_res, r_raw, reason in rej_raw:
                    turn_dpo.append({
                        "id": f"{snap.snapshot_id}-dpo{len(turn_dpo)}", "dialogue_id": did, "turn_index": k,
                        "world_id": world, "card_id": card.card_id, "player_archetype": arche, "prompt_mode": "lean",
                        "teacher": t.name, "prompt_messages": snap.messages(), "chosen_completion": ch,
                        "rejected_completion": _completion_text(snap, r_res, r_raw), "rejection_reason": reason,
                    })
            return acc, rej, t

        res = sess.npc_turn(decide, text, action)
        with lock:
            stats["turns"] += 1
            stats["rejected"] += len(res.rejections)
        for pair in turn_dpo:
            dpo.write(pair)
        if res.row is not None:
            res.row["source"] = "rockstar_social"
            if sink.write(res.row):
                written += 1
            say = res.row["completion"].get("say")
            if say:
                prior_says.append(str(say))
            transcript.append((card.name, str(say) if say else "(says nothing)"))
        else:
            transcript.append((card.name, "(no reaction)"))
        if bar is not None:
            bar.update(n=sink.total, extra=f"dialogues {stats['dialogues']} | turns {stats['turns']} | dpo {dpo.count}")
        if action == "leave":
            break
    with lock:
        stats["dialogues"] += 1
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("mock", "live"), default="live")
    ap.add_argument("--teachers-config", type=Path, default=ROOT / "teachers.json")
    ap.add_argument("--count", type=int, default=400)
    ap.add_argument("--worlds", type=str, default="train")
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--seed", type=int, default=202)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "s2_rockstar_400.jsonl")
    ap.add_argument("--dpo-out", type=Path, default=ROOT / "data" / "s2_rockstar_400_dpo.jsonl")
    args = ap.parse_args(argv)

    worlds = resolve_train_worlds(args.worlds)
    train_set = frozenset(worlds)
    if args.mode == "live":
        load_opencode_key()
        npc_t = load_teachers_config(args.teachers_config, args.seed, 0.85)
        enforce_model_allowlist(npc_t)
        player_t: Optional[Teacher] = leaf_teachers(npc_t)[0]
    else:
        npc_t, player_t = MockTeacher(args.seed), None

    keys = tuple(a[0] for a in ROCKSTAR_ARCHETYPES)
    rng = np.random.default_rng([args.seed, 0x50C1A1])
    n_specs = max(4, int(np.ceil(args.count / 4.5)) + 6)
    specs = [(worlds[j % len(worlds)], keys[j % len(keys)], args.seed * 100_003 + j, int(rng.integers(5, 7)))
             for j in range(n_specs)]
    sink = RowSink(args.out, resume=args.resume, target=args.count)
    sink.hard_cap = True
    dpo = DPOSink(args.dpo_out, resume=args.resume)
    lock, stats = threading.Lock(), {"dialogues": 0, "turns": 0, "rejected": 0}
    bar = Bar("rockstar", args.count, start=sink.total, unit=" rows")
    t0 = time.perf_counter()
    try:
        passes = 0
        while not sink.done and passes < 4:
            fn = lambda sp: run_one(sp, npc_t, player_t, sink, dpo, args.candidates, not args.no_replay,
                                    lock, stats, train_set, bar)
            with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                futs = [pool.submit(fn, sp) for sp in specs]
                done, _ = wait(futs, return_when=FIRST_EXCEPTION)
                bad = next((f for f in done if f.exception() is not None), None)
                if bad is not None:
                    raise bad.exception()  # type: ignore[misc]
            passes += 1
            specs = [(worlds[j % len(worlds)], keys[j % len(keys)], (args.seed + 911 * passes) * 100_003 + j,
                      int(rng.integers(5, 7))) for j in range(n_specs)]
    finally:
        bar.close(); sink.close(); dpo.close()
    print(f"rockstar_slice: dialogues={stats['dialogues']} turns={stats['turns']} rows={sink.total}/{args.count} "
          f"dpo={dpo.count} elapsed={time.perf_counter()-t0:.1f}s -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

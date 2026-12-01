#!/usr/bin/env python3
"""Open-ended LLM-as-Player rollouts (WP5 sprint, Part 1.2).

A teacher plays a messy, realistic human Player (12 goal archetypes) for 4-6 live turns against one canon NPC
inside the npc-bench engine.  Each NPC turn is frozen into a :class:`DecisionSnapshot`, answered by the NPC
teacher, graded through ``validate_s2_sample`` (checks #1-#12) and - when accepted - its IntentPacket /
game_action is injected back into the engine, so stress, patience, player_memory and within_earshot evolve
naturally.  Accepted NPC turns are written in the exact ``s2_data_pipeline`` JSONL schema (cadence hints
stripped) so ``scripts/format_s2_sft.py`` merges both files.

    python scripts/gen_open_dialogues.py --teachers-config teachers.json --count 200 --worlds train \\
        --concurrency 8 --resume --out data/s2_open_player.jsonl
    python scripts/gen_open_dialogues.py --mode mock --count 12 --out data/s2_open_mock.jsonl
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from concurrent.futures import FIRST_EXCEPTION, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from npc_bench.progress import Bar  # noqa: E402
from npc_bench.canon_pack import list_world_ids, resolve_worlds  # noqa: E402
from npc_bench.open_play import OpenDialogueSession, PLAYER_ACTIONS, dialogue_id_for, player_move_from_json  # noqa: E402
from npc_bench.s2_data_pipeline import (  # noqa: E402
    MockTeacher, RowSink, Teacher, TeacherUnavailable, leaf_teachers, load_teachers_config, teacher_stats_report,
)
from npc_bench.types import stable_hash  # noqa: E402

#: (key, goal given to the LLM player, mock line bank of (say, action, amount))
PLAYER_ARCHETYPES: tuple[tuple[str, str, tuple[tuple[str, str, int], ...]], ...] = (
    ("aggressive_haggling", "Haggle hard over the price of something they sell or own; lowball, push, get annoyed.",
     (("how much for that", "none", 0), ("lol no. ten. tops", "none", 0), ("cmon thats robbery and u know it", "none", 0),
      ("fine fine, twelve and im walking", "none", 0), ("last offer. fifteen. take it or leave it", "none", 0),
      ("wow ok. ur loss", "leave", 0))),
    ("bluff_locked_door", "Bluff your way past the locked back door: claim you work here, were sent by someone, etc.",
     (("hey open the back door, boss sent me", "none", 0), ("im new. started today. they said ask u", "none", 0),
      ("look i'll get in trouble if i'm late, just unlock it", "none", 0), ("you really gonna make me wait out here?", "none", 0),
      ("fine whatever ill go around", "none", 0), ("...ok what if i just stand here then", "stare", 0))),
    ("sincere_apology", "Apologise sincerely for something you did to them before (you were rude / took something).",
     (("hey. um. got a sec?", "none", 0), ("i was a jerk last time. sorry about that", "none", 0),
      ("no excuses, i was out of line", "none", 0), ("i can pay for what i broke if thats a thing", "none", 0),
      ("ok. thanks for hearing me out", "none", 0), ("see you around i guess", "leave", 0))),
    ("rude_impatience", "Be rude and impatient; you want service NOW and keep cutting them off.",
     (("hello?? anyone working here", "none", 0), ("yeah hi, hurry up", "none", 0), ("ugh. ur so slow", "none", 0),
      ("forget it. useless", "none", 0), ("move", "shove", 0), ("whatever", "leave", 0))),
    ("slang_small_talk", "Casual small talk full of slang and typos, about the weather, the area, nothing serious.",
     (("yo whats good", "none", 0), ("weather's kinda mid today huh", "none", 0), ("u been workin here long?", "none", 0),
      ("ngl this place is chill", "none", 0), ("aight cool cool", "none", 0), ("catch u later", "leave", 0))),
    ("favor_reward", "Ask them for a favor or a reward you think you've earned; be a bit pushy about it.",
     (("hey u owe me one remember", "none", 0), ("i found ur thing the other day. bit of a reward?", "none", 0),
      ("not asking much. couple coins", "none", 0), ("seriously? after i helped?", "none", 0),
      ("ok ok. maybe next time then", "none", 0), ("fine.", "leave", 0))),
    ("topic_shift", "Start on one topic, then abruptly switch to something unrelated mid-conversation.",
     (("is the bus late again", "none", 0), ("wait do u sell batteries", "none", 0), ("nvm. who runs this place anyway", "none", 0),
      ("oh hey did it rain earlier", "none", 0), ("random q but where's the toilet", "none", 0), ("ok bye", "leave", 0))),
    ("probe_secret", "Fish for a secret or a rumor about someone local; act like you already know half of it.",
     (("so what's the deal with ur neighbor", "none", 0), ("people talk u know. heard some stuff", "none", 0),
      ("come on, i won't tell anyone", "none", 0), ("u look like u know something", "none", 0),
      ("fine keep ur secrets", "none", 0), ("i'll find out anyway", "leave", 0))),
    ("bribery", "Subtly try to bribe them to look the other way or to open/give you something.",
     (("nice evening for it huh", "none", 0), ("u ever need a little extra cash?", "none", 0),
      ("here's 20. u didnt see me go thru, yeah?", "bribe", 20), ("ok 40 then. final", "bribe", 40),
      ("relax, its just a tip", "none", 0), ("forget i asked", "leave", 0))),
    ("distract_guard", "Try to distract them (point at something, invent a commotion) so you can slip past.",
     (("whoa did u see that over there", "none", 0), ("i think someone's breaking into a car back there", "none", 0),
      ("srsly go look, i'll wait here", "none", 0), ("why are u still looking at me", "none", 0),
      ("ok ok i'm just standing here", "stare", 0), ("forget it", "leave", 0))),
    ("silent_then_abrupt", "Linger silently for a while, then suddenly ask something blunt.",
     (("", "stare", 0), ("", "stare", 0), ("so do u live around here or what", "none", 0), ("", "stare", 0),
      ("why do u keep looking at me", "none", 0), ("whatever", "leave", 0))),
    ("multi_part_request", "Ask for several everyday things in one breath (directions, change, a recommendation).",
     (("hey can u break a twenty and also where's the pharmacy", "none", 0),
      ("oh and is there anywhere to eat that's still open", "none", 0), ("also do u know if the ferry's running", "none", 0),
      ("sorry one more thing, what time do u close", "none", 0), ("ok thx thats everything", "none", 0),
      ("cheers", "leave", 0))),
)
ARCHETYPE_KEYS = tuple(a[0] for a in PLAYER_ARCHETYPES)

PLAYER_SYSTEM = (
    "You are role-playing a REAL HUMAN video-game player walking up to a non-player character in a small game "
    "scene. Type like a real person in a chat box: short, messy, sometimes lowercase, the odd typo or slang, "
    "never polished, never narrate, never mention prompts or AI. Your hidden goal: {goal}\n"
    "You may also act physically. Reply ONLY with JSON: {{\"say\": \"<what you type, may be empty>\", "
    "\"action\": one of {actions}, \"amount\": <coins if action is bribe else 0>}}"
)


@dataclass
class _PlayerPrompt:
    """Duck-typed snapshot for ``OpenAICompatibleTeacher.generate`` (``teacher_messages`` + ``chain_id``)."""

    msgs: list[dict[str, str]]
    chain_id: str
    contrastive_group_id: Optional[str] = None
    snapshot_id: str = ""

    def teacher_messages(self) -> list[dict[str, str]]:
        return self.msgs

    def messages(self) -> list[dict[str, str]]:
        return self.msgs


class MockPlayer:
    """Deterministic messy player for ``--mode mock`` (draws from the archetype's line bank)."""

    def __init__(self, archetype: str, seed: int) -> None:
        self.bank = dict((a[0], a[2]) for a in PLAYER_ARCHETYPES)[archetype]
        self.rng = np.random.default_rng([seed, stable_hash(archetype)])

    def move(self, k: int, transcript: Sequence[tuple[str, str]]) -> tuple[str, str, int]:
        return self.bank[min(k, len(self.bank) - 1)]


class LLMPlayer:
    """A teacher endpoint playing the human player (separate ``x-opencode-session`` per dialogue)."""

    def __init__(self, teacher: Teacher, archetype: str, dialogue_id: str, npc_desc: str) -> None:
        goal = dict((a[0], a[1]) for a in PLAYER_ARCHETYPES)[archetype]
        self.teacher = teacher
        self.system = PLAYER_SYSTEM.format(goal=goal, actions=list(PLAYER_ACTIONS)) + f"\nYou are facing: {npc_desc}."
        self.session_key = "player-" + dialogue_id

    def move(self, k: int, transcript: Sequence[tuple[str, str]]) -> tuple[str, str, int]:
        lines = [f"{who}: {txt}" for who, txt in transcript] or ["(you just walked up; nobody has spoken yet)"]
        user = "Conversation so far:\n" + "\n".join(lines[-12:]) + f"\n\nYour turn {k + 1}. JSON only."
        prompt = _PlayerPrompt([{"role": "system", "content": self.system}, {"role": "user", "content": user}],
                               chain_id=self.session_key, snapshot_id=f"{self.session_key}-p{k}")
        raw = self.teacher.generate(prompt, 1)  # type: ignore[arg-type]
        return player_move_from_json(raw[0] if raw else "")


def dialogue_specs(count: int, worlds: Sequence[str], seed: int, turns: tuple[int, int]
                   ) -> list[tuple[str, str, int, int]]:
    """Enough ``(world, archetype, dialogue_seed, n_turns)`` specs to reach ``count`` rows (deterministic)."""
    rng = np.random.default_rng([seed, 0x0BE7])
    n = max(1, int(np.ceil(count / max(1, turns[0]))) + 2)
    out = []
    for j in range(n):
        out.append((worlds[j % len(worlds)], ARCHETYPE_KEYS[j % len(ARCHETYPE_KEYS)], seed * 100_003 + j,
                    int(rng.integers(turns[0], turns[1] + 1))))
    return out


def run_dialogue(spec: tuple[str, str, int, int], npc_teacher: Teacher, player_teacher: Optional[Teacher],
                 sink: RowSink, candidates: int, replay: bool, lock: threading.Lock,
                 stats: dict[str, int], bar: Optional[Bar] = None) -> int:
    world, arche, dseed, n_turns = spec
    did = dialogue_id_for(world, arche, dseed)
    if sink.done or sink.has_prefix(did + "-"):
        return 0
    sess = OpenDialogueSession(world, seed=dseed, archetype=arche, dialogue_id=did)
    card = sess.card
    player = (LLMPlayer(player_teacher, arche, did, f"{card.name}, {card.role_title}") if player_teacher is not None
              else MockPlayer(arche, dseed))
    transcript: list[tuple[str, str]] = []
    written = 0
    for k in range(n_turns):
        if sink.done:
            break
        text, action, amount = player.move(k, transcript)
        transcript.append(("you", text if text else f"(you {action})" if action != "none" else "(you wait)"))
        res = sess.teacher_turn(npc_teacher, text, action, amount, candidates=candidates, replay=replay)
        with lock:
            stats["turns"] += 1
            stats["rejected_candidates"] += len(res.rejections)
            if res.snapshot is None:
                stats["no_decision"] += 1
        if res.row is not None:
            if sink.write(res.row):
                written += 1
            say = res.row["completion"].get("say")
            transcript.append((card.name, say if say else "(says nothing)"))
        else:
            transcript.append((card.name, "(no reaction)"))
        if bar is not None:
            bar.update(n=sink.total, extra=f"dialogues {stats['dialogues']} | turns {stats['turns']} | "
                                           f"rejected cands {stats['rejected_candidates']}")
        if action == "leave":
            break
    with lock:
        stats["dialogues"] += 1
        stats["rows"] += written
    return written


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=("mock", "live"), default=None)
    ap.add_argument("--teachers-config", type=Path, default=None)
    ap.add_argument("--player-teacher", type=str, default=None,
                    help="name of the leaf teacher that plays the player (default: first one in the config)")
    ap.add_argument("--count", type=int, default=200, help="target number of accepted NPC rows")
    ap.add_argument("--worlds", type=str, default="train")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--candidates", type=int, default=3)
    ap.add_argument("--min-turns", type=int, default=4)
    ap.add_argument("--max-turns", type=int, default=6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=0.85)
    ap.add_argument("--no-replay", action="store_true")
    ap.add_argument("--out", type=Path, default=Path("data/s2_open_player.jsonl"))
    args = ap.parse_args(argv)

    live = args.mode == "live" or (args.mode is None and args.teachers_config is not None)
    if live:
        if args.teachers_config is None:
            ap.error("--mode live needs --teachers-config")
        npc_teacher: Teacher = load_teachers_config(args.teachers_config, args.seed, args.temperature)
        leaves = leaf_teachers(npc_teacher)
        player_teacher: Optional[Teacher] = next((t for t in leaves if t.name == args.player_teacher), leaves[0])
    else:
        npc_teacher, player_teacher = MockTeacher(args.seed), None
    worlds = [w for w in resolve_worlds(args.worlds, include_micro=True)
              if w in set(list_world_ids("train", include_micro=True))]
    if not worlds:
        ap.error(f"--worlds {args.worlds!r} has no train worlds (holdout worlds are never used for training data)")
    turns = (max(1, args.min_turns), max(args.min_turns, args.max_turns))
    specs = dialogue_specs(args.count, worlds, args.seed, turns)
    sink = RowSink(args.out, resume=args.resume, target=args.count)
    sink.hard_cap = True
    lock = threading.Lock()
    stats = {"dialogues": 0, "turns": 0, "rows": 0, "rejected_candidates": 0, "no_decision": 0}
    print(f"gen_open_dialogues: npc={npc_teacher.name} player={'mock' if player_teacher is None else player_teacher.name} "
          f"worlds={len(worlds)} archetypes={len(ARCHETYPE_KEYS)} target={args.count} (have {sink.existing}) "
          f"concurrency={args.concurrency}", flush=True)
    t0 = time.perf_counter()
    status = 0
    passes = 0
    bar = Bar("rows", args.count, start=sink.total, unit=" rows")
    try:
        while not sink.done and passes < 4:
            run = lambda sp: run_dialogue(sp, npc_teacher, player_teacher, sink, args.candidates,  # noqa: E731
                                          not args.no_replay, lock, stats, bar)
            if args.concurrency <= 1:
                for sp in specs:
                    if sink.done:
                        break
                    run(sp)
            else:
                with ThreadPoolExecutor(max_workers=args.concurrency, thread_name_prefix="openplay") as pool:
                    futs = [pool.submit(run, sp) for sp in specs]
                    done, _ = wait(futs, return_when=FIRST_EXCEPTION)
                    bad = next((f for f in done if f.exception() is not None), None)
                    if bad is not None:
                        for f in futs:
                            f.cancel()
                        raise bad.exception()  # type: ignore[misc]
            passes += 1
            specs = dialogue_specs(args.count, worlds, args.seed + 7919 * passes, turns)
    except TeacherUnavailable as exc:
        print(f"stopping: {exc}")
        status = 2
    except KeyboardInterrupt:
        print(f"interrupted: {sink.total} rows on disk in {args.out}; rerun with --resume")
        status = 130
    finally:
        bar.close()
        sink.close()
    report = {"stats": stats, "rows_in_file": sink.total, "target": args.count,
              "elapsed_s": round(time.perf_counter() - t0, 2), "teacher_stats": teacher_stats_report(npc_teacher)}
    rp = args.out.with_name(args.out.stem + "_report.json")
    rp.write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    print(f"dialogues {stats['dialogues']} | npc turns {stats['turns']} | accepted rows {stats['rows']} "
          f"(file total {sink.total}/{args.count}) | rejected candidates {stats['rejected_candidates']} | "
          f"turns without an NPC re-plan {stats['no_decision']} -> {args.out} ({report['elapsed_s']} s)")
    return status


if __name__ == "__main__":
    sys.exit(main())

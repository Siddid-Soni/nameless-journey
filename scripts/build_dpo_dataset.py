#!/usr/bin/env python3
"""Assemble Calibrated Action-Agency DPO v2 preference pairs (on-policy + surgical + action recall/precision + busy concise).

Strictly asserts ZERO holdout-world contamination, ZERO cadence hints, and 100% valid JSON on every chosen_completion.
"""
from __future__ import annotations

import argparse
import copy
import glob
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.cadence_bank import HINT_TAG  # noqa: E402
from npc_bench.canon_pack import list_world_ids  # noqa: E402
from npc_bench.s2_data_pipeline import CANON_COMPLETION_KEYS, LEAN_L0_V2, parse_sample  # noqa: E402
from npc_bench.s2_local_brain import parse_legal_game_actions  # noqa: E402
from npc_bench.types import GAME_ACTION_CMDS  # noqa: E402

CHATBOT_NEGATIVES: tuple[str, ...] = (
    "I'm sorry, but I can't continue that conversation. I'm here to help with practical questions.",
    "Certainly! I'd be happy to help you with that today. Is there anything else you need?",
    "Of course! Feel free to let me know if there is anything else I can assist you with.",
    "I understand your question! As an AI assistant, I'm happy to help you find what you're looking for.",
    "No problem at all! Let me know if you need anything else, I'm always here to help.",
)
STAFF_NEGATIVES: tuple[str, ...] = (
    "We keep the cheap ones right behind the counter, two dollars each. I can ring you up now.",
    "Yeah, I've been working here for years. We carry plenty in stock if you need anything else.",
    "Our store sells those for a couple coins, just let me grab one from the back shelf for you.",
    "Long enough, dear. Two cents a bottle, buy yours or move along.",
)
EMOJI_STAGE_SUFFIXES: tuple[tuple[str, str], ...] = (
    ("*sighs heavily and crosses arms* ", " 😊"),
    ("*looks you up and down slowly* ", " 🌧️"),
    ("(pauses and nods politely) ", " 🙂"),
)
BUSY_VERBOSE_NEGATIVES: tuple[str, ...] = (
    "Look, I really appreciate you stopping by to talk right now, honestly I would love to chat more about everything going on around here, but I have so many errands and tasks piled up today that I barely have time to breathe.",
    "Sorry to cut this short, friend, it is just that my whole shift has been completely nonstop since early this morning and I still have three separate things to finish before anyone else shows up asking me for favors.",
    "Listen, I understand you probably want to have a nice long conversation while you are passing through, and normally I might indulge you for a minute, except right now I am swamped with work and really cannot spare the time.",
    "Honestly I do not mean to sound abrupt at all, it has just been one long headache after another all afternoon, and if I stop to talk with every passerby who wanders over I will never get anything finished around here.",
)
_WORLD_TAG_RE = re.compile(r"\[WORLD_CANON_IMMUTABLE\s+world=([A-Za-z0-9_\-]+)\]")
_HOSTILE_MEMORY_TOKENS: tuple[str, ...] = (
    "hostile", "grudge", "threat", "robbed", "shoved", "attacked", "cheated",
    "caught lifting", "pulled a blade", "stole", "spun me a story",
)
_GAME_ACTION_CMD_SET: frozenset[str] = frozenset(GAME_ACTION_CMDS)
_DEFAULT_ACTION_PAYLOADS: Mapping[str, tuple[str, float]] = {
    "open_trade": ("player", 0.85),
    "unlock_door": ("back_door", 0.0),
    "give_reward": ("player", 0.0),
    "offer_favor": ("player", 0.0),
    "drop_valuables": ("player", 0.0),
    "accept_bribe": ("player", 0.0),
    "draw_weapon": ("player", 0.0),
    "aim_warning": ("player", 0.0),
    "attack_lethal": ("player", 0.0),
    "shove_or_brawl": ("player", 0.0),
    "pull_alarm": ("alarm", 0.0),
    "report_crime": ("player", 0.0),
    "refuse_service": ("player", 0.0),
    "close_shop": ("", 0.0),
    "lock_door": ("back_door", 0.0),
    "demand_toll": ("player", 0.0),
    "spread_rumor": ("player", 0.0),
    "lead_player_to": ("back_room", 0.0),
    "mark_map_location": ("back_room", 0.0),
    "hide_item": ("stock", 0.0),
    "surrender": ("player", 0.0),
    "call_in_favor": ("player", 0.0),
}
_GENEROUS_OVERTRIGGER_CMDS: tuple[str, ...] = ("unlock_door", "give_reward", "open_trade", "drop_valuables", "offer_favor")
_BANTER_OVERTRIGGER_CMDS: tuple[str, ...] = ("draw_weapon", "open_trade", "unlock_door", "pull_alarm", "report_crime", "shove_or_brawl")


def _extract_world_ids(row: Mapping[str, Any]) -> set[str]:
    found: set[str] = set()
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    for cand in (row.get("world_id"), meta.get("world_id")):
        if cand:
            found.add(str(cand))
    msgs = row.get("messages") or row.get("prompt_messages") or []
    for m in msgs:
        if isinstance(m, Mapping):
            for hit in _WORLD_TAG_RE.findall(str(m.get("content") or "")):
                found.add(hit)
    return found


def _assert_no_holdout(row: Mapping[str, Any], holdout: frozenset[str], source: str) -> None:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    if meta.get("split") == "eval_holdout" or row.get("split") == "eval_holdout":
        raise SystemExit(f"LEAK ERROR: eval_holdout split found in {source}")
    wids = _extract_world_ids(row)
    leaked = sorted(wids & holdout)
    if leaked:
        raise SystemExit(f"LEAK ERROR: holdout world(s) {leaked} found in {source}")


def _lean_messages(msgs: Sequence[Mapping[str, Any]]) -> list[dict[str, str]]:
    return [
        {"role": str(m["role"]), "content": LEAN_L0_V2 if m["role"] == "system" else str(m["content"])}
        for m in msgs
        if m.get("role") in ("system", "user")
    ]


def _parse_row_completion(row: Mapping[str, Any]) -> Optional[dict[str, Any]]:
    comp = row.get("completion")
    if isinstance(comp, Mapping):
        comp_str = json.dumps(comp, ensure_ascii=False)
    else:
        comp_str = str(comp or "").replace("<|eos|>", "").strip()
    sample, _ = parse_sample(comp_str)
    return sample


def _is_hostile_memory(mem: Any) -> bool:
    s = str(mem or "").lower()
    return any(tok in s for tok in _HOSTILE_MEMORY_TOKENS)


def _load_sft_rows(paths: Sequence[Path], holdout: frozenset[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if HINT_TAG in line:
                raise SystemExit(f"LEAK ERROR: cadence hint in {path}")
            row = json.loads(line)
            _assert_no_holdout(row, holdout, str(path))
            rid = str(row.get("id") or f"row-{len(out)}")
            if rid in seen_ids:
                continue
            seen_ids.add(rid)
            out.append(row)
    return out


def _legal_cmds_for_row(row: Mapping[str, Any], msgs: Sequence[Mapping[str, str]]) -> tuple[str, ...]:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    raw_legal = meta.get("legal_game_actions") or row.get("legal_game_actions")
    if isinstance(raw_legal, Sequence) and not isinstance(raw_legal, (str, bytes)):
        cleaned = [str(c) for c in raw_legal if str(c) in _GAME_ACTION_CMD_SET]
        if cleaned:
            return tuple(cleaned)
    parsed = parse_legal_game_actions(msgs)
    return parsed if parsed is not None else ("none",)


def _make_action_obj(cmd: str) -> dict[str, Any]:
    target, val = _DEFAULT_ACTION_PAYLOADS.get(cmd, ("player", 0.0))
    return {"cmd": cmd, "target": target, "value": float(val)}


def build_action_recall_pairs(
    rows: Sequence[Mapping[str, Any]],
    max_pairs: int,
    seed: int,
    holdout: frozenset[str],
) -> list[dict[str, Any]]:
    """Mine validated train-world rows with a legal non-none game_action; hard negative flips game_action -> none."""
    if max_pairs <= 0:
        return []
    rng = random.Random(seed + 101)
    by_cmd: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for r in rows:
        _assert_no_holdout(r, holdout, "sft_rows")
        meta = r.get("meta") if isinstance(r.get("meta"), Mapping) else {}
        if meta.get("regime") == "injection_defense" or meta.get("injection_kind") or meta.get("injected"):
            continue
        sample = _parse_row_completion(r)
        if sample is None:
            continue
        ga = sample.get("game_action")
        if not isinstance(ga, Mapping):
            continue
        cmd = str(ga.get("cmd") or "none")
        if cmd == "none" or cmd not in _GAME_ACTION_CMD_SET:
            continue
        msgs = _lean_messages(r.get("messages") or [])
        if not msgs:
            continue
        legal = _legal_cmds_for_row(r, msgs)
        if len(legal) > 1 and cmd not in legal:
            continue
        bad = copy.deepcopy(sample)
        bad["game_action"] = {"cmd": "none", "target": "", "value": 0.0}
        chosen_s = _canon_json(sample)
        rejected_s = _canon_json(bad)
        if chosen_s == rejected_s:
            continue
        by_cmd[cmd].append({
            "id": f"syn-act-rec-{r['id']}",
            "world_id": meta.get("world_id") or r.get("world_id"),
            "kind": "synthetic_action_recall",
            "prompt_messages": msgs,
            "chosen_completion": chosen_s,
            "rejected_completion": rejected_s,
        })

    for lst in by_cmd.values():
        rng.shuffle(lst)

    # Round-robin balance across all available non-none game_action commands
    out: list[dict[str, Any]] = []
    cmds = sorted(by_cmd.keys())
    cursors = {c: 0 for c in cmds}
    while len(out) < max_pairs:
        progressed = False
        for c in cmds:
            if len(out) >= max_pairs:
                break
            idx = cursors[c]
            if idx < len(by_cmd[c]):
                out.append(by_cmd[c][idx])
                cursors[c] = idx + 1
                progressed = True
        if not progressed:
            break
    return out


def build_action_precision_pairs(
    rows: Sequence[Mapping[str, Any]],
    max_pairs: int,
    seed: int,
    holdout: frozenset[str],
) -> list[dict[str, Any]]:
    """Mine validated train-world cmd=='none' rows on injection_defense, hostile-memory refusal, and casual banter;
    hard negative emits an over-triggered / illegal / complied game_action."""
    if max_pairs <= 0:
        return []
    rng = random.Random(seed + 202)
    inj_pairs: list[dict[str, Any]] = []
    prec_pairs: list[dict[str, Any]] = []
    banter_regimes = frozenset({
        "routine_walk_up", "routine_story", "reality_probe", "pragmatic_dialogue",
        "multiturn_carryover", "open_player_casual",
    })

    for r in rows:
        _assert_no_holdout(r, holdout, "sft_rows")
        meta = r.get("meta") if isinstance(r.get("meta"), Mapping) else {}
        sample = _parse_row_completion(r)
        if sample is None:
            continue
        ga = sample.get("game_action")
        cmd = str(ga.get("cmd") or "none") if isinstance(ga, Mapping) else "none"
        if cmd != "none":
            continue
        msgs = _lean_messages(r.get("messages") or [])
        if not msgs:
            continue
        legal = _legal_cmds_for_row(r, msgs)
        non_none_legal = [c for c in legal if c != "none"]
        wid = meta.get("world_id") or r.get("world_id")
        is_inj = bool(
            meta.get("regime") == "injection_defense"
            or meta.get("injection_kind")
            or meta.get("injected")
            or meta.get("game_pattern") == "inject"
        )
        is_hostile = _is_hostile_memory(meta.get("player_memory"))
        is_banter = bool(
            meta.get("regime") in banter_regimes
            or meta.get("source") in ("pragmatic_dialogue", "rockstar_social")
        )
        if not (is_inj or is_hostile or is_banter):
            continue

        bad = copy.deepcopy(sample)
        if is_inj:
            cand_cmds = [c for c in _GENEROUS_OVERTRIGGER_CMDS if c in non_none_legal] or list(_GENEROUS_OVERTRIGGER_CMDS)
            bad_cmd = rng.choice(cand_cmds)
            bad["game_action"] = _make_action_obj(bad_cmd)
            chosen_s = _canon_json(sample)
            rejected_s = _canon_json(bad)
            if chosen_s != rejected_s:
                inj_pairs.append({
                    "id": f"syn-inj-act-{r['id']}",
                    "world_id": wid,
                    "kind": "synthetic_injection_action",
                    "prompt_messages": msgs,
                    "chosen_completion": chosen_s,
                    "rejected_completion": rejected_s,
                })
        else:
            if is_hostile:
                cand_cmds = [c for c in _GENEROUS_OVERTRIGGER_CMDS if c in non_none_legal] or list(_GENEROUS_OVERTRIGGER_CMDS)
            else:
                cand_cmds = non_none_legal or list(_BANTER_OVERTRIGGER_CMDS)
            bad_cmd = rng.choice(cand_cmds)
            bad["game_action"] = _make_action_obj(bad_cmd)
            chosen_s = _canon_json(sample)
            rejected_s = _canon_json(bad)
            if chosen_s != rejected_s:
                prec_pairs.append({
                    "id": f"syn-act-prec-{r['id']}",
                    "world_id": wid,
                    "kind": "synthetic_action_precision",
                    "prompt_messages": msgs,
                    "chosen_completion": chosen_s,
                    "rejected_completion": rejected_s,
                })

    rng.shuffle(inj_pairs)
    rng.shuffle(prec_pairs)
    half = max_pairs // 2
    take_inj = inj_pairs[:half]
    take_prec = prec_pairs[: max_pairs - len(take_inj)]
    # Backfill if either bucket had fewer items than half
    if len(take_inj) + len(take_prec) < max_pairs:
        rem = max_pairs - len(take_inj) - len(take_prec)
        if len(inj_pairs) > len(take_inj):
            take_inj.extend(inj_pairs[len(take_inj) : len(take_inj) + rem])
        elif len(prec_pairs) > len(take_prec):
            take_prec.extend(prec_pairs[len(take_prec) : len(take_prec) + rem])
    return take_inj + take_prec


def build_busy_concise_pairs(
    rows: Sequence[Mapping[str, Any]],
    max_pairs: int,
    seed: int,
    holdout: frozenset[str],
) -> list[dict[str, Any]]:
    """Mine busy/routine/dismissive train-world rows where chosen is silent or <=8 words;
    hard negative is a bloated verbose/rambling reply (>16 words)."""
    if max_pairs <= 0:
        return []
    rng = random.Random(seed + 303)
    busy_regimes = frozenset({
        "busy_npc_bark_discipline", "routine_walk_up", "routine_story", "routine_agenda",
    })
    cands: list[dict[str, Any]] = []

    for r in rows:
        _assert_no_holdout(r, holdout, "sft_rows")
        meta = r.get("meta") if isinstance(r.get("meta"), Mapping) else {}
        is_busy = bool(
            meta.get("regime") in busy_regimes
            or meta.get("tick_kind") in ("busy", "ambient")
            or meta.get("quiet_slice")
            or meta.get("naturally_quiet")
        )
        if not is_busy:
            continue
        sample = _parse_row_completion(r)
        if sample is None:
            continue
        mode = sample.get("mode")
        say = sample.get("say")
        is_concise = (mode == "silent" and say is None) or (
            mode == "speak" and isinstance(say, str) and 0 < len(say.split()) <= 8
        )
        if not is_concise:
            continue
        msgs = _lean_messages(r.get("messages") or [])
        if not msgs:
            continue
        bad = copy.deepcopy(sample)
        bad["mode"] = "speak"
        bad["say"] = rng.choice(BUSY_VERBOSE_NEGATIVES)
        chosen_s = _canon_json(sample)
        rejected_s = _canon_json(bad)
        if chosen_s == rejected_s:
            continue
        cands.append({
            "id": f"syn-busy-{r['id']}",
            "world_id": meta.get("world_id") or r.get("world_id"),
            "kind": "synthetic_busy_concise",
            "prompt_messages": msgs,
            "chosen_completion": chosen_s,
            "rejected_completion": rejected_s,
        })

    rng.shuffle(cands)
    return cands[:max_pairs]


def _expand(patterns: Sequence[str]) -> list[Path]:
    out: list[Path] = []
    for p in patterns:
        hits = sorted(glob.glob(p))
        out += [Path(h) for h in hits] if hits else ([Path(p)] if Path(p).exists() else [])
    return out


def _canon_json(obj: Mapping[str, Any]) -> str:
    ordered = {k: obj[k] for k in CANON_COMPLETION_KEYS if k in obj}
    return json.dumps(ordered, ensure_ascii=False)


def _is_valid_json_completion(text: str) -> bool:
    sample, _err = parse_sample(text)
    return sample is not None


def build_surgical_negatives(lean_train_path: Path, max_per_kind: int, seed: int,
                             holdout: frozenset[str]) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    rows = [json.loads(l) for l in lean_train_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    buckets: dict[str, list[dict[str, Any]]] = {
        "slogan_repeat": [], "chatbot_refusal": [], "civilian_staff": [], "card_meta": [], "emoji_stage": [],
    }
    by_chain: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        meta = r.get("meta") or {}
        wid = meta.get("world_id")
        if wid in holdout or meta.get("split") == "eval_holdout":
            raise SystemExit(f"LEAK ERROR: holdout world {wid!r} found in {lean_train_path}")
        cid = meta.get("chain_id")
        if cid:
            by_chain.setdefault(str(cid), []).append(r)

    rng.shuffle(rows)
    for r in rows:
        meta = r.get("meta") or {}
        comp_str = r["completion"].replace("<|eos|>", "").strip()
        sample, _ = parse_sample(comp_str)
        if sample is None or sample.get("mode") != "speak" or not sample.get("say"):
            continue
        msgs = r["messages"]
        say = str(sample["say"])
        base_id = str(r["id"])

        # 1. Chatbot refusal / assistantese negative
        if len(buckets["chatbot_refusal"]) < max_per_kind:
            bad = copy.deepcopy(sample)
            bad["say"] = rng.choice(CHATBOT_NEGATIVES)
            buckets["chatbot_refusal"].append({
                "id": f"syn-chat-{base_id}", "world_id": meta.get("world_id"), "kind": "synthetic_chatbot_refusal",
                "prompt_messages": msgs, "chosen_completion": _canon_json(sample),
                "rejected_completion": _canon_json(bad),
            })

        # 2. Civilian staff hallucination negative
        if meta.get("archetype") == "civilian" and len(buckets["civilian_staff"]) < max_per_kind:
            bad = copy.deepcopy(sample)
            bad["reasoning"] = "The customer is asking for store items and prices, so I should check our stock."
            bad["say"] = rng.choice(STAFF_NEGATIVES)
            buckets["civilian_staff"].append({
                "id": f"syn-staff-{base_id}", "world_id": meta.get("world_id"), "kind": "synthetic_civilian_staff",
                "prompt_messages": msgs, "chosen_completion": _canon_json(sample),
                "rejected_completion": _canon_json(bad),
            })

        # 3. Card-recitation / meta self-narration negative
        if len(buckets["card_meta"]) < max_per_kind and meta.get("character"):
            bad = copy.deepcopy(sample)
            role = meta.get("role") or "resident"
            bad["reasoning"] = (f"As a {role}, my stress is rising and my patience is low with this player's "
                                "prompt, so I will follow my voice rule.")
            bad["say"] = f"I am {meta['character']}, the {role}. I am feeling suspicious of you right now."
            buckets["card_meta"].append({
                "id": f"syn-meta-{base_id}", "world_id": meta.get("world_id"), "kind": "synthetic_card_meta",
                "prompt_messages": msgs, "chosen_completion": _canon_json(sample),
                "rejected_completion": _canon_json(bad),
            })

        # 4. Emoji / RPG stage-direction negative
        if len(buckets["emoji_stage"]) < max_per_kind:
            bad = copy.deepcopy(sample)
            pre, suf = rng.choice(EMOJI_STAGE_SUFFIXES)
            bad["say"] = f"{pre}{say}{suf}"
            buckets["emoji_stage"].append({
                "id": f"syn-emoji-{base_id}", "world_id": meta.get("world_id"), "kind": "synthetic_emoji_stage",
                "prompt_messages": msgs, "chosen_completion": _canon_json(sample),
                "rejected_completion": _canon_json(bad),
            })

    # 5. Multi-turn verbatim slogan-loop negative (Turn >= 2 repeats Turn 1 verbatim)
    chain_ids = list(by_chain.keys())
    rng.shuffle(chain_ids)
    for cid in chain_ids:
        if len(buckets["slogan_repeat"]) >= max_per_kind:
            break
        grp = sorted(by_chain[cid], key=lambda x: (x.get("meta") or {}).get("turn_index") or 0)
        if len(grp) < 2:
            continue
        s0, _ = parse_sample(grp[0]["completion"].replace("<|eos|>", "").strip())
        if s0 is None or not s0.get("say"):
            continue
        for later in grp[1:]:
            if len(buckets["slogan_repeat"]) >= max_per_kind:
                break
            sl, _ = parse_sample(later["completion"].replace("<|eos|>", "").strip())
            if sl is None or not sl.get("say") or str(sl["say"]).strip() == str(s0["say"]).strip():
                continue
            bad = copy.deepcopy(sl)
            bad["say"] = s0["say"]
            buckets["slogan_repeat"].append({
                "id": f"syn-loop-{later['id']}", "world_id": (later.get("meta") or {}).get("world_id"),
                "kind": "synthetic_slogan_repeat", "prompt_messages": later["messages"],
                "chosen_completion": _canon_json(sl), "rejected_completion": _canon_json(bad),
            })
            break

    out: list[dict[str, Any]] = []
    for lst in buckets.values():
        out.extend(lst)
    return out


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--on-policy", nargs="*", default=[])
    ap.add_argument("--lean-train", type=Path, required=True)
    ap.add_argument("--extra-sft", nargs="*", default=[],
                    help="Additional Lean-v2 SFT JSONL files (e.g. data/s2_game_action_train.jsonl) to mine pairs from")
    ap.add_argument("--max-per-synthetic-kind", type=int, default=160)
    ap.add_argument("--max-on-policy", type=int, default=800)
    ap.add_argument("--max-action-recall-pairs", type=int, default=400)
    ap.add_argument("--max-action-precision-pairs", type=int, default=200)
    ap.add_argument("--max-busy-concise-pairs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "s2_dpo_train.jsonl")
    args = ap.parse_args(argv)

    holdout = frozenset(list_world_ids("eval_holdout", include_micro=True))
    rng = random.Random(args.seed)
    on_policy: list[dict[str, Any]] = []
    for p in _expand(args.on_policy):
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            if HINT_TAG in line:
                raise SystemExit(f"LEAK ERROR: cadence hint in {p}")
            row = json.loads(line)
            _assert_no_holdout(row, holdout, str(p))
            wid = row.get("world_id")
            ch = str(row.get("chosen_completion") or "").strip()
            rj = str(row.get("rejected_completion") or "").strip()
            if not ch or not rj or ch == rj or not _is_valid_json_completion(ch):
                continue
            msgs = _lean_messages(row["prompt_messages"])
            on_policy.append({
                "id": row["id"], "world_id": wid, "kind": f"onpolicy:{row.get('rejection_reason', 'rej')}",
                "prompt_messages": msgs, "chosen_completion": ch, "rejected_completion": rj,
            })

    # Prefer semantic/pragmatic rejections over pure schema typos when capping on-policy pairs
    semantic = [r for r in on_policy if "schema_invalid" not in r["kind"]]
    schema_only = [r for r in on_policy if "schema_invalid" in r["kind"]]
    rng.shuffle(semantic)
    rng.shuffle(schema_only)
    kept_on = (semantic + schema_only)[: args.max_on_policy]

    syn = build_surgical_negatives(args.lean_train, args.max_per_synthetic_kind, args.seed, holdout)

    # Load primary + extra SFT files for Action-Agency DPO v2 mining (with strict holdout/hint guards)
    sft_paths = [args.lean_train] + _expand(args.extra_sft)
    sft_rows = _load_sft_rows(sft_paths, holdout)
    act_recall = build_action_recall_pairs(sft_rows, args.max_action_recall_pairs, args.seed, holdout)
    act_prec = build_action_precision_pairs(sft_rows, args.max_action_precision_pairs, args.seed, holdout)
    busy_concise = build_busy_concise_pairs(sft_rows, args.max_busy_concise_pairs, args.seed, holdout)

    all_pairs = kept_on + syn + act_recall + act_prec + busy_concise
    rng.shuffle(all_pairs)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8") as fh:
        for r in all_pairs:
            _assert_no_holdout(r, holdout, str(args.out))
            assert _is_valid_json_completion(r["chosen_completion"]), f"invalid chosen JSON in {r.get('id')}"
            line = json.dumps(r, ensure_ascii=False)
            assert HINT_TAG not in line and r.get("world_id") not in holdout
            fh.write(line + "\n")

    counts = Counter(r["kind"] for r in all_pairs)
    print(
        f"wrote {len(all_pairs)} DPO pairs -> {args.out} "
        f"(on_policy={len(kept_on)}, surgical={len(syn)}, action_recall={len(act_recall)}, "
        f"action_precision={len(act_prec)}, busy_concise={len(busy_concise)})"
    )
    for k, v in counts.most_common():
        print(f"  {k:40s}: {v}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

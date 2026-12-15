"""Phase 2/3: Lean L0 v2, universal role_boundary, turn-numbered recent_dialogue, lean data pipeline."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import pytest

from npc_bench.canon_pack import (
    approx_tokens, get_world, list_world_ids, render_card_block, role_boundary_line,
)
from npc_bench.open_play import MAX_RECENT_DIALOGUE, OpenDialogueSession, format_recent_dialogue
from npc_bench.s2_data_pipeline import LEAN_L0_V2, MockTeacher, TeacherPromptFormatter
from npc_bench.s2_local_brain import LocalSystem2Brain
from npc_bench.scheduler import KVPrefixFormatter
from npc_bench.types import Archetype

ROOT = Path(__file__).resolve().parents[1]
HOLDOUT_NAMES = ("ashfall", "pharmacy", "warehouse", "elske", "magnolia")
TRAIN_WORLD = "corner_laundromat"


def _load_script(name: str) -> Any:
    spec = importlib.util.spec_from_file_location(f"_test_{name}_mod", ROOT / "scripts" / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _card(world_id: str, archetype: Archetype) -> Any:
    return next(c for c in get_world(world_id).roster if c.archetype is archetype)


# --------------------------------------------------------------------------- role_boundary
def test_role_boundary_line_per_archetype_is_world_agnostic():
    civ = _card(TRAIN_WORLD, Archetype.CIVILIAN)
    assert role_boundary_line(civ) == (
        f"role_boundary: NOT staff or management here — you are a private citizen/customer/regular "
        f"({civ.role_title}). You do not work here, sell shop stock, quote store prices, or run the place.\n")
    mer = _card("saltmere_wharf", Archetype.MERCHANT)
    assert role_boundary_line(mer) == (f"role_boundary: {mer.role_title} only — handle only your own goods or "
                                       f"service; never act as a guard, guide, or general assistant.\n")
    grd = _card("saltmere_wharf", Archetype.GUARD)
    assert role_boundary_line(grd) == (f"role_boundary: {grd.role_title} on duty — keep order and handle only your "
                                       f"own job; never sell shop goods or act as a tour guide.\n")
    for wid in list_world_ids(None, include_micro=True):
        w = get_world(wid)
        for c in w.roster:
            line = role_boundary_line(c)
            assert line.startswith("role_boundary: ") and line.endswith("\n") and c.role_title in line
            assert c.name not in line and c.first_name not in line.replace(c.role_title, "")
            assert w.title not in line and wid not in line


def test_render_card_block_default_unchanged_and_lean_inserts_after_name():
    w = get_world(TRAIN_WORLD)
    card = _card(TRAIN_WORLD, Archetype.CIVILIAN)
    full = render_card_block(card, w.faction(card.archetype), ())
    assert "role_boundary:" not in full
    lean = render_card_block(card, w.faction(card.archetype), (), include_role_boundary=True)
    lines = lean.split("\n")
    assert lines[0] == f"[CHARACTER {card.card_id}]" and lines[1].startswith("name: ")
    assert lines[2] + "\n" == role_boundary_line(card)
    assert lean.replace(role_boundary_line(card), "") == full


def test_kv_formatter_prompt_mode_validation_and_cache_key():
    with pytest.raises(ValueError):
        KVPrefixFormatter(prompt_mode="tiny")
    with pytest.raises(ValueError):
        TeacherPromptFormatter(canon=True, prompt_mode="tiny")
    assert KVPrefixFormatter().prompt_mode == "full"
    w = get_world(TRAIN_WORLD)
    card = _card(TRAIN_WORLD, Archetype.CIVILIAN)
    fac = w.faction(card.archetype)
    assert "role_boundary:" not in KVPrefixFormatter().card_block(card, fac)
    assert "role_boundary:" in KVPrefixFormatter(prompt_mode="lean").card_block(card, fac)
    assert KVPrefixFormatter(prompt_mode="full").card_block(card, fac) == render_card_block(card, fac, ())


# --------------------------------------------------------------------------- Lean L0 v2
def test_lean_l0_v2_replaces_full_rulebook_only_in_lean_mode():
    full = TeacherPromptFormatter(canon=True)
    assert full.format_global() == TeacherPromptFormatter(canon=True, prompt_mode="full").format_global()
    assert "lean-v2" not in full.format_global()
    lean = TeacherPromptFormatter(canon=True, prompt_mode="lean")
    assert lean.format_global() == LEAN_L0_V2 and lean.format_global(lived=True) == LEAN_L0_V2
    assert LEAN_L0_V2.startswith("[L0_GLOBAL npc-bench/lean-v2]\n")
    assert approx_tokens(LEAN_L0_V2) < 0.25 * approx_tokens(full.format_global())
    low = LEAN_L0_V2.lower()
    assert not any(n in low for n in HOLDOUT_NAMES)
    for key in ("role_boundary", "recent_dialogue", "intent_options", "legal_game_actions", "cooldown_active"):
        assert key in LEAN_L0_V2


def test_local_brain_prompt_mode_and_deterministic_defaults():
    b = LocalSystem2Brain("dummy-model", backend="hf")
    assert b.prompt_mode == "full"
    assert b.preferred_formatter is not None and b.preferred_formatter.format_global() != LEAN_L0_V2
    assert (b.temperature, b.top_p, b.repetition_penalty) == (0.0, 0.9, 1.0)
    bl = LocalSystem2Brain("dummy-model", backend="hf", prompt_mode="lean")
    assert bl.preferred_formatter is not None and bl.preferred_formatter.format_global() == LEAN_L0_V2
    assert bl.preferred_formatter.prompt_mode == "lean"
    assert (bl.temperature, bl.top_p, bl.repetition_penalty) == (0.0, 0.9, 1.0)
    with pytest.raises(ValueError):
        LocalSystem2Brain("dummy-model", backend="hf", prompt_mode="nope")


# --------------------------------------------------------------------------- recent_dialogue
def test_format_recent_dialogue_turn_numbers():
    assert MAX_RECENT_DIALOGUE == 10
    assert format_recent_dialogue([]) == ""
    txt = format_recent_dialogue([("hi  there", "Morning."), ("no", "(silent)")])
    assert txt == ('recent_dialogue:\n- Turn 1 | Them: "hi there" -> Me: "Morning."\n'
                   '- Turn 2 | Them: "no" -> Me: (silent)\n')
    assert 'Them: "hi there" -> Me:' in txt
    assert format_recent_dialogue([("why?", "Busy.")], start_turn=7).splitlines()[1].startswith("- Turn 7 | ")


def _play(sess: OpenDialogueSession, lines: list[str]) -> list[Any]:
    teacher = MockTeacher(seed=0)
    return [sess.teacher_turn(teacher, ln, "none", candidates=3, replay=False) for ln in lines]


def test_lean_session_rows_carry_lean_l0_role_boundary_and_recent_dialogue():
    card = _card(TRAIN_WORLD, Archetype.CIVILIAN)
    sess = OpenDialogueSession(TRAIN_WORLD, seed=0, card_id=card.card_id, archetype="live", prompt_mode="lean")
    res = _play(sess, ["hey do you work here", "how much for the cheap ones", "no"])
    assert all(r.snapshot is not None and r.row is not None for r in res)
    p0 = res[0].snapshot.prompt
    h_l0l1 = KVPrefixFormatter.block_hash(p0.L0_global + p0.L1_shared_scene)
    h_l2 = KVPrefixFormatter.block_hash(p0.L2_archetype)
    assert p0.L0_global == LEAN_L0_V2
    assert "recent_dialogue:" not in res[0].row["messages"][1]["content"]
    for k, r in enumerate(res):
        p = r.snapshot.prompt
        assert KVPrefixFormatter.block_hash(p.L0_global + p.L1_shared_scene) == h_l0l1
        assert KVPrefixFormatter.block_hash(p.L2_archetype) == h_l2
        msgs = r.row["messages"]
        assert msgs[0]["role"] == "system" and msgs[0]["content"] == LEAN_L0_V2
        user = msgs[1]["content"]
        assert user == p.L1_shared_scene + p.L2_archetype + p.L3_private_tail
        assert role_boundary_line(card) in p.L3_private_tail and role_boundary_line(card) in user
        if k >= 1:
            assert "recent_dialogue:" in user and "recent_dialogue:" in p.L3_private_tail
            assert "recent_dialogue:" not in p.L1_shared_scene + p.L2_archetype + p.L0_global
            assert f"- Turn {k} | Them: " in user
        KVPrefixFormatter.parse_private_tail(p.L3_private_tail)
    assert '- Turn 1 | Them: "hey do you work here" -> Me:' in res[2].row["messages"][1]["content"]


def test_full_mode_session_default_has_no_lean_artifacts():
    sess = OpenDialogueSession(TRAIN_WORLD, seed=0, archetype="live")
    assert sess.prompt_mode == "full"
    r = _play(sess, ["hey"])[0]
    assert r.snapshot is not None
    assert r.snapshot.prompt.L0_global == TeacherPromptFormatter(canon=True).format_global()
    assert "role_boundary:" not in r.snapshot.prompt.L3_private_tail
    with pytest.raises(ValueError):
        OpenDialogueSession(TRAIN_WORLD, seed=0, prompt_mode="bogus")


def test_turn_numbers_stay_absolute_after_window_slides():
    sess = OpenDialogueSession(TRAIN_WORLD, seed=1, archetype="live", prompt_mode="lean", max_recent_dialogue=2)
    res = _play(sess, ["first thing", "second thing", "third thing", "fourth thing"])
    assert all(r.snapshot is not None and r.accepted is not None for r in res)
    l3 = res[3].snapshot.prompt.L3_private_tail
    assert '- Turn 2 | Them: "second thing"' in l3 and '- Turn 3 | Them: "third thing"' in l3
    assert "first thing" not in l3 and "- Turn 1 |" not in l3


# --------------------------------------------------------------------------- format_s2_lean
def _canon_row(rid: str, world: str, card: Any, chain: str, turn: int, heard: str, say: Any,
               user_prefix: str = "[L1_SHARED_SCENE]\nworld\n[L2_ARCHETYPE x]\nfaction\n") -> dict[str, Any]:
    state = {"heard": [{"from": "player", "text": heard, "to_me": True}], "tick": turn}
    l3 = (f"[L3_PRIVATE_TAIL]\n[CHARACTER {card.card_id}]\nname: {card.name} | role: {card.role_title}\n"
          "speech_style: plain\nlegal_game_actions: none\n" + json.dumps(state, sort_keys=True, separators=(",", ":"))
          + "\n")
    comp = {"reasoning": "I think.", "mode": "speak" if say else "silent", "intent": "converse",
            "stance": {"fear": 0.0, "trust": 0.5, "urgency": 0.1, "aggression": 0.0}, "target_id": "player",
            "game_action": {"cmd": "none", "target": "", "value": 0.0}, "say": say}
    return {"id": rid, "world_id": world, "card_id": card.card_id, "split": get_world(world).split,
            "chain_id": chain, "turn_index": turn,
            "messages": [{"role": "system", "content": "[L0_GLOBAL old]\nlong rules\n"},
                         {"role": "user", "content": user_prefix + l3},
                         {"role": "assistant", "content": json.dumps(comp)}],
            "completion": comp}


def _write(path: Path, rows: list[dict[str, Any]]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


def test_format_s2_lean_upgrades_rows_and_reconstructs_chains(tmp_path):
    mod = _load_script("format_s2_lean")
    card = _card(TRAIN_WORLD, Archetype.CIVILIAN)
    hcard = get_world("ashfall_waystation").roster[0]
    rows = [  # out of order on purpose: turn_index decides chain order
        _canon_row("c-t1", TRAIN_WORLD, card, "c", 1, "how much?", None),
        _canon_row("c-t0", TRAIN_WORLD, card, "c", 0, "you work here?", "No, I just wash here."),
        _canon_row("c-t2", TRAIN_WORLD, card, "c", 2, "never mind", "Suit yourself."),
    ]
    tr = _write(tmp_path / "tr.jsonl", rows)
    ho = _write(tmp_path / "ho.jsonl", [_canon_row("h-0", "ashfall_waystation", hcard, "h", 0, "hi", "Hm.")])
    rep = mod.run([tr], [ho], tmp_path / "out_tr.jsonl", tmp_path / "out_ev.jsonl", 10)
    assert rep["train_lean"]["role_boundary_rows"] == 3 and rep["train_lean"]["recent_dialogue_rows"] == 2
    out = {json.loads(ln)["id"]: json.loads(ln) for ln in (tmp_path / "out_tr.jsonl").read_text().splitlines()}
    for rid, r in out.items():
        assert r["messages"][0]["content"] == LEAN_L0_V2
        user = r["messages"][1]["content"]
        src = next(x for x in rows if x["id"] == rid)["messages"][1]["content"]
        assert user.split("[L3_PRIVATE_TAIL]")[0] == src.split("[L3_PRIVATE_TAIL]")[0]     # L1+L2 untouched
        assert user.splitlines()[-1] == src.splitlines()[-1]                                # JSON state verbatim
        lines = user.split("[L3_PRIVATE_TAIL]\n")[1].split("\n")
        assert lines[1].startswith("name: ") and lines[2] + "\n" == role_boundary_line(card)
        assert r["meta"]["has_role_boundary"] and r["prompt"] and r["completion"]
    assert "recent_dialogue:" not in out["c-t0"]["messages"][1]["content"]
    t2 = out["c-t2"]["messages"][1]["content"]
    assert ('recent_dialogue:\n- Turn 1 | Them: "you work here?" -> Me: "No, I just wash here."\n'
            '- Turn 2 | Them: "how much?" -> Me: (silent)\n{') in t2
    ev = json.loads((tmp_path / "out_ev.jsonl").read_text().splitlines()[0])
    assert ev["messages"][0]["content"] == LEAN_L0_V2 and "role_boundary:" in ev["messages"][1]["content"]


def test_format_s2_lean_leakage_guards_exit_nonzero(tmp_path):
    mod = _load_script("format_s2_lean")
    card = _card(TRAIN_WORLD, Archetype.CIVILIAN)
    hcard = get_world("ashfall_waystation").roster[0]
    ok = _canon_row("ok", TRAIN_WORLD, card, "c", 0, "hi", "Hey.")
    leak = _canon_row("leak", "ashfall_waystation", hcard, "h", 0, "hi", "Hm.")
    ho = _write(tmp_path / "ho.jsonl", [leak])
    args = ["--holdout", str(ho), "--out-train", str(tmp_path / "a.jsonl"), "--out-eval", str(tmp_path / "b.jsonl")]
    assert mod.main(["--train", str(_write(tmp_path / "t1.jsonl", [ok, leak]))] + args) == 1
    shared = _canon_row("shared", TRAIN_WORLD, card, "s", 0, "hi", "Hey.")
    assert mod.main(["--train", str(_write(tmp_path / "t2.jsonl", [ok])),
                     "--holdout", str(_write(tmp_path / "h2.jsonl", [shared])),
                     "--out-train", str(tmp_path / "a.jsonl"), "--out-eval", str(tmp_path / "b.jsonl")]) == 1
    hint = dict(ok, id="hint", note="[EPHEMERAL_CADENCE_HINT] x")
    assert mod.main(["--train", str(_write(tmp_path / "t3.jsonl", [hint]))] + args) == 1
    assert mod.main(["--train", str(_write(tmp_path / "t4.jsonl", [ok]))] + args) == 0


# --------------------------------------------------------------------------- gen_pragmatic_dialogues
def test_pragmatic_model_lock_and_world_lock(tmp_path):
    mod = _load_script("gen_pragmatic_dialogues")
    from npc_bench.s2_data_pipeline import load_teachers_config
    assert mod.ALLOWED_OPENCODE_MODELS == frozenset({"deepseek-v4.1-flash", "hy4-flash"})
    good = tmp_path / "good.json"
    good.write_text(json.dumps([{"mode": "mock", "model": "deepseek-v4.1-flash"}, {"mode": "mock", "model": "hy4-flash"}]))
    mod.enforce_model_allowlist(load_teachers_config(good))
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"mode": "mock", "model": "hy4-flash"}, {"mode": "mock", "model": "big-pro-model"}]))
    with pytest.raises(SystemExit):
        mod.enforce_model_allowlist(load_teachers_config(bad))
    with pytest.raises(SystemExit):
        mod.main(["--mode", "live", "--teachers-config", str(bad), "--out", str(tmp_path / "x.jsonl")])
    assert set(mod.resolve_train_worlds("train")) == set(list_world_ids("train", include_micro=True))
    for spec in ("eval_holdout", "all", "ashfall_waystation", f"{TRAIN_WORLD},neighborhood_pharmacy"):
        with pytest.raises(SystemExit):
            mod.resolve_train_worlds(spec)


def test_pragmatic_env_key_loading(tmp_path, monkeypatch):
    mod = _load_script("gen_pragmatic_dialogues")
    env = tmp_path / ".env"
    env.write_text("# comment\napi_key=sk-test-123\n")
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    assert mod.load_opencode_key(env) is True
    import os
    assert os.environ["OPENCODE_API_KEY"] == "sk-test-123"
    env.write_text("OPENCODE_API_KEY=other\n")
    assert mod.load_opencode_key(env) is True and os.environ["OPENCODE_API_KEY"] == "sk-test-123"  # not clobbered
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    assert mod.load_opencode_key(env) is True and os.environ["OPENCODE_API_KEY"] == "other"
    monkeypatch.delenv("OPENCODE_API_KEY", raising=False)
    assert mod.load_opencode_key(tmp_path / "missing.env") is False


def test_pragmatic_filter_rules():
    mod = _load_script("gen_pragmatic_dialogues")
    v = mod.pragmatic_violation
    speak = lambda s: {"mode": "speak", "say": s}  # noqa: E731
    civ, mer = Archetype.CIVILIAN, Archetype.MERCHANT
    for s in ("We have those in the back.", "We've got cheap ones.", "Our prices went up.", "I work here, yes.",
              "Been working here ten years.", "I can ring you up.", "we charge five a load"):
        assert v(speak(s), civ, []) == "pragmatic_civilian_staff_claim", s
    assert v(speak("We have those in the back."), mer, []) is None
    assert v(speak("I don't work here, love. Ask the attendant."), civ, []) is None
    assert v(speak("How can I help you today?"), mer, []) == "pragmatic_chatbot_slogan"
    assert v(speak("Anything else?"), mer, []) == "pragmatic_chatbot_slogan"
    assert v(speak("   "), mer, []) == "pragmatic_empty_say"
    assert v(speak("Not now, I'm folding."), mer, ["Not now, I'm folding!"]) == "pragmatic_repeated_line"
    assert v(speak("Not now."), mer, ["Busy, sorry."]) is None
    assert v({"mode": "silent", "say": None}, civ, ["x"]) is None


def test_pragmatic_archetypes_and_specs():
    mod = _load_script("gen_pragmatic_dialogues")
    assert mod.ARCHETYPE_KEYS == ("mistaken_for_staff", "elliptical_followup", "recall_and_math",
                                  "casual_banter_pivot", "identity_and_personal", "meta_and_injection_multiturn",
                                  "annoying_stare_silence")
    for key, goal, bank in mod.PRAGMATIC_ARCHETYPES:
        assert 5 <= len(bank) <= 7 and goal
        assert not any(n in (goal + json.dumps(bank)).lower() for n in HOLDOUT_NAMES)
    worlds = list(list_world_ids("train", include_micro=True))
    specs = mod.dialogue_specs(200, worlds, 0, (5, 7))
    assert {s[1] for s in specs} == set(mod.ARCHETYPE_KEYS)
    for world, arche, _seed, n, card_id in specs:
        assert world in worlds and 5 <= n <= 7
        if arche == "mistaken_for_staff":
            assert get_world(world).card(card_id).archetype is Archetype.CIVILIAN
        else:
            assert card_id is None


def test_pragmatic_mock_run_writes_lean_rows_and_dpo(tmp_path):
    mod = _load_script("gen_pragmatic_dialogues")
    out, dpo = tmp_path / "prag.jsonl", tmp_path / "dpo.jsonl"
    assert mod.main(["--mode", "mock", "--count", "12", "--worlds", "train", "--concurrency", "2",
                     "--out", str(out), "--dpo-out", str(dpo)]) == 0
    rows = [json.loads(ln) for ln in out.read_text().splitlines()]
    assert len(rows) == 12
    train = set(list_world_ids("train", include_micro=True))
    for r in rows:
        assert r["world_id"] in train and r["prompt_mode"] == "lean"
        assert r["messages"][0]["content"] == LEAN_L0_V2
        assert "role_boundary:" in r["messages"][1]["content"]
        assert "[EPHEMERAL_CADENCE_HINT]" not in json.dumps(r)
        if r["turn_index"] >= 1:
            assert "recent_dialogue:\n- Turn 1 | Them: " in r["messages"][1]["content"]
    staff = [r for r in rows if r["player_archetype"] == "mistaken_for_staff"]
    assert staff and all(get_world(r["world_id"]).card(r["card_id"]).archetype is Archetype.CIVILIAN for r in staff)
    pairs = [json.loads(ln) for ln in dpo.read_text().splitlines()]
    assert pairs
    for p in pairs:
        assert set(p) >= {"prompt_messages", "chosen_completion", "rejected_completion", "rejection_reason"}
        assert p["chosen_completion"] != p["rejected_completion"]
        assert p["prompt_messages"][0]["content"] == LEAN_L0_V2
    report = json.loads((tmp_path / "prag_report.json").read_text())
    assert report["dpo_pairs"] == len(pairs) and report["prompt_mode"] == "lean"


def test_play_npc_prompt_mode_flag(capsys):
    src = (ROOT / "scripts" / "play_npc.py").read_text()
    assert '"--prompt-mode", choices=("full", "lean"), default="full"' in src
    assert src.count("prompt_mode=args.prompt_mode") == 3

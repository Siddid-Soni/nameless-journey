"""WP2.7 - Plain-English data factory, everyday micro-worlds & live OpenCode Go pipeline."""
from __future__ import annotations

import collections
import http.server
import json
import re
import threading
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable, Optional

import numpy as np
import pytest

from npc_bench.cadence_bank import (
    BUILTIN_BANK,
    HINT_END_TAG,
    HINT_INSTRUCTION,
    HINT_TAG,
    MOODS,
    hint_copy,
    infer_mood_from_snapshot,
    is_clean_line,
    load_cadence_bank,
    render_hint_block,
    sample_cadence_hints,
    strip_cadence_hints,
)
from npc_bench.canon_pack import (
    ALL_WORLDS,
    HOLDOUT_WORLDS,
    MICRO_HOLDOUT_WORLDS,
    MICRO_TRAIN_WORLDS,
    MICRO_WORLDS,
    SPEECH_STYLES,
    TRAIN_WORLDS,
    WORLDS,
    approx_tokens,
    assign_canon_cast,
    forbidden_terms_for,
    get_world,
    list_world_ids,
    name_registry,
    norm_term,
    pick_world,
    render_faction_block,
    render_world_block,
    resolve_worlds,
)
from npc_bench.obs_encoder import COND_DIM, OBS_DIM
from npc_bench.s2_data_pipeline import (
    CATEGORY_NAMES,
    REASON_CATEGORY,
    MockTeacher,
    OpenAICompatibleTeacher,
    RowSink,
    TeacherPromptFormatter,
    cadence_hints_for,
    load_teachers_config,
    parse_sample,
    plain_english_and_anti_drama,
    run_chain,
    run_pipeline,
    sample_snapshots,
    validate_s2_sample,
)
from npc_bench.s2_data_pipeline import main as pipeline_main
from npc_bench.scenarios import LivingNeighborhoodRoutine
from npc_bench.scheduler import PLAIN_ENGLISH_RULES, KVPrefixFormatter
from npc_bench.types import Archetype

ROOT = Path(__file__).resolve().parents[1]
WP2_L0_SHA256 = "79fd974aed81bacf4119a7a63239f11c3d20452a24eb07c57f07e7fb8bdd6b89"
TRAIN_MICRO = ("corner_laundromat", "rainy_bus_stop", "late_night_diner", "clinic_waiting_room", "hardware_store",
               "ferry_terminal", "park_bench_plaza", "apartment_lobby")
HOLDOUT_MICRO = ("neighborhood_pharmacy", "night_shift_warehouse")
ALL_HOLDOUT = {"ashfall_waystation", *HOLDOUT_MICRO}


def _word_re(term: str) -> re.Pattern[str]:
    return re.compile(r"(?<![a-z0-9])" + re.escape(term) + r"(?![a-z0-9])")


# ==========================================================================
# 1. contracts
# ==========================================================================
def test_contracts_and_wp2_l0_are_unchanged() -> None:
    assert OBS_DIM == 111 and COND_DIM == 55
    fmt = KVPrefixFormatter()
    assert KVPrefixFormatter.block_hash(fmt.format_global()) == WP2_L0_SHA256
    assert PLAIN_ENGLISH_RULES not in fmt.format_global()
    assert PLAIN_ENGLISH_RULES in fmt.format_global(lived=True)
    assert PLAIN_ENGLISH_RULES in TeacherPromptFormatter(canon=True).format_global()
    assert PLAIN_ENGLISH_RULES not in TeacherPromptFormatter(canon=False).format_global()
    assert len(PLAIN_ENGLISH_RULES.strip().splitlines()) == 2
    assert "everyday spoken English" in PLAIN_ENGLISH_RULES and "movie-script" in PLAIN_ENGLISH_RULES
    assert not re.search(r"\d\.\d", PLAIN_ENGLISH_RULES)               # KV leak-check safe
    assert REASON_CATEGORY["plain_english_and_anti_drama"] == 12 and len(CATEGORY_NAMES) == 12


# ==========================================================================
# 2. registry & holdout isolation
# ==========================================================================
def test_registry_keeps_full_worlds_and_adds_ten_micro_worlds() -> None:
    assert len(WORLDS) == 6 and set(MICRO_WORLDS) == set(TRAIN_MICRO) | set(HOLDOUT_MICRO)
    assert MICRO_TRAIN_WORLDS == TRAIN_MICRO and MICRO_HOLDOUT_WORLDS == HOLDOUT_MICRO
    assert all(w.tier == "full" for w in WORLDS.values()) and all(w.tier == "micro" for w in MICRO_WORLDS.values())
    assert list_world_ids("train") == TRAIN_WORLDS and len(TRAIN_WORLDS) == 5
    assert list_world_ids("eval_holdout") == HOLDOUT_WORLDS == ("ashfall_waystation",)
    train = list_world_ids("train", include_micro=True)
    assert len(train) == 13 and train[:5] == TRAIN_WORLDS and set(train[5:]) == set(TRAIN_MICRO)
    assert not set(train) & ALL_HOLDOUT
    assert set(list_world_ids("eval_holdout", include_micro=True)) == ALL_HOLDOUT
    assert resolve_worlds("train", include_micro=True) == train and resolve_worlds("train") == TRAIN_WORLDS
    assert resolve_worlds("full_train", include_micro=True) == TRAIN_WORLDS
    assert resolve_worlds("micro_train") == TRAIN_MICRO
    assert set(resolve_worlds("holdout", include_micro=True)) == ALL_HOLDOUT
    assert len(resolve_worlds("all", include_micro=True)) == 16 and len(resolve_worlds("all")) == 6
    assert resolve_worlds("corner_laundromat,saltmere_wharf") == ("corner_laundromat", "saltmere_wharf")
    with pytest.raises(ValueError):
        resolve_worlds("corner_launderette")
    assert get_world("rainy_bus_stop").title.startswith("Rainy Bus Stop")


def test_random_world_draws_never_touch_holdout() -> None:
    drawn = {pick_world("random", np.random.default_rng(s), "train", include_micro=True).world_id for s in range(300)}
    assert drawn == set(TRAIN_WORLDS) | set(TRAIN_MICRO)
    cast = {assign_canon_cast("random", [], np.random.default_rng(s), include_micro=True).world_id
            for s in range(200)}
    assert cast <= set(TRAIN_WORLDS) | set(TRAIN_MICRO) and cast & set(TRAIN_MICRO)
    held = {pick_world("random", np.random.default_rng(s), "eval_holdout", include_micro=True).world_id
            for s in range(60)}
    assert held == ALL_HOLDOUT
    # default (WP2.5-WP2.6b behaviour): full worlds only
    assert {pick_world("random", np.random.default_rng(s)).world_id for s in range(80)} == set(TRAIN_WORLDS)


def test_names_unique_across_all_sixteen_worlds() -> None:
    firsts = [c.first_name for w in ALL_WORLDS.values() for c in w.roster]
    assert len(firsts) == len(set(firsts))
    spare = [n.split()[0] for w in ALL_WORLDS.values() for n in w.spare_names]
    assert not set(spare) & set(firsts) and len(spare) == len(set(spare))
    reg = name_registry(include_micro=True)
    for wid, w in MICRO_WORLDS.items():
        for c in w.roster:
            assert reg[c.name] == wid and reg[c.first_name] == wid
    assert "Marguerite" not in name_registry()                       # default registry: full worlds only


# ==========================================================================
# 3. micro-world canon
# ==========================================================================
@pytest.mark.parametrize("world_id", list(MICRO_WORLDS))
def test_micro_world_is_grounded_and_complete(world_id: str) -> None:
    w = MICRO_WORLDS[world_id]
    assert w.split == ("eval_holdout" if world_id in HOLDOUT_MICRO else "train")
    assert 8 <= len(w.roster) <= 12
    assert len({c.card_id for c in w.roster}) == len(w.roster) and len({c.name for c in w.roster}) == len(w.roster)
    assert len(w.local_taboos_or_laws) == 3 and len(w.public_facts) == 3 and w.active_tension
    assert set(w.factions) == {Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN}
    for arch in (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN):
        assert len(w.cards_of(arch)) >= 2
    for term in ("chits", "scrip", "warden", "neuro-chip", "airlock"):
        assert term in w.forbidden_out_of_canon_terms
    assert 150 <= approx_tokens(render_world_block(w)) <= 280
    for f in w.factions.values():
        assert 30 <= approx_tokens(render_faction_block(f)) <= 130 and f.jargon_terms
    # mundane everyday friction, not crime-noir
    assert not re.search(r"\b(murder|smuggl|cartel|gang|corpse|heist)\w*", (w.setting_summary + w.active_tension).lower())
    ids = {c.card_id for c in w.roster}
    styles = collections.Counter(c.speech_style for c in w.roster)
    assert set(styles) == set(SPEECH_STYLES)
    assert sum(c.stake_kind == "mundane" for c in w.roster) / len(w.roster) >= 0.55
    assert {c.polarity for c in w.roster} == {-1, 1}
    for c in w.roster:
        assert 2 <= len(c.voice_rules) <= 3 and c.personal_stake.strip() and c.role_title
        assert 1 <= len(c.ties) <= 3
        for t in c.ties:
            assert t.target_card_id in ids and t.target_card_id != c.card_id and t.note
        assert 2 <= len(c.routine) <= 3, c.card_id
        assert 0.0 <= c.pace <= 1.0 and 0.0 <= c.linger <= 1.0
        assert (c.persona.pace, c.persona.linger) == (c.pace, c.linger)
        for st in c.routine:
            assert any(sp.activity_type == st.activity_type and sp.allows(c.archetype.value) for sp in w.activity_spots)
    assert float(np.std([c.pace for c in w.roster])) > 0.1 and float(np.std([c.linger for c in w.roster])) > 0.1
    # layout: sheltered and exposed spots, every beat has a note
    assert len(w.activity_spots) >= 8
    assert {sp.sheltered for sp in w.activity_spots} == {True, False}
    assert set(w.beat_notes) == {"rain", "dusk_curfew", "police_cordon", "strike_march"} == set(w.beat_words)
    # zero forbidden-term collisions anywhere in the world's own text
    forb = forbidden_terms_for(world_id)
    assert {"neuro chip", "airlock", "chits", "curfew bell", "harbor guild"} <= set(forb)
    texts = [w.canon_text(), *w.beat_notes.values(), *w.beat_words.values(), *w.spot_nouns.values(),
             *w.slots.values(), *(c.name for c in w.roster), *(st.purpose for c in w.roster for st in c.routine)]
    for t in texts:
        low = norm_term(t)
        assert not [f for f in forb if _word_re(f).search(low)], t
    # micro-worlds share one modern reality: other everyday worlds' words are not out-of-canon
    assert "boardwalk" not in forb and "dryer four" not in forb


@pytest.mark.parametrize("world_id", list(MICRO_WORLDS))
def test_kv_prefix_identical_across_npcs_in_micro_worlds(world_id: str) -> None:
    w = MICRO_WORLDS[world_id]
    sc = LivingNeighborhoodRoutine(world_id=world_id, canon_split=w.split, crowd=16, audit=False)
    h = sc.setup()
    h.run(40)
    h.world.set_world_beat("rain", w.beat_notes["rain"])
    h.run(10)
    assert h.canon is not None and h.canon.world_id == world_id and len(h.agents) == 16
    blocks = {nid: h.format_blocks(a) for nid, a in h.agents.items()}
    fmt = KVPrefixFormatter
    assert len({fmt.block_hash(b.L0_global) for b in blocks.values()}) == 1
    assert len({fmt.block_hash(b.L1_shared_scene) for b in blocks.values()}) == 1
    for arch in (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN):
        assert len({fmt.block_hash(blocks[n].L2_archetype) for n, a in h.agents.items() if a.archetype is arch}) <= 1
    assert len({fmt.block_hash(b.L3_private_tail) for b in blocks.values()}) == 16
    any_b = next(iter(blocks.values()))
    assert PLAIN_ENGLISH_RULES in any_b.L0_global and f"world={world_id}" in any_b.L1_shared_scene
    for nid, b in blocks.items():
        prefix = b.L0_global + b.L1_shared_scene + b.L2_archetype
        assert h.canon.card(nid).name not in prefix
        st = h.routines.state(nid)
        assert st is None or not st.purpose or st.purpose not in prefix
    assert h.kv_audit.leak_violations == 0 and h.kv_audit.l0_l1_match_rate == 1.0


def test_training_snapshots_with_micro_worlds_never_draw_holdout() -> None:
    worlds = resolve_worlds("train", include_micro=True)
    snaps = sample_snapshots(per_regime=1, regimes=["deception_persuasion", "busy_npc_bark_discipline"],
                             worlds=worlds, seeds_per_regime=2, routine_snapshots=6, routine_pairs=1,
                             game_snapshots=3, keep_replay_state=False)
    assert snaps and all(s.canon is not None and s.canon.split == "train" for s in snaps)
    assert not {s.canon.world_id for s in snaps} & ALL_HOLDOUT           # type: ignore[union-attr]
    assert {s.canon.world_id for s in snaps} & set(TRAIN_MICRO)          # type: ignore[union-attr]
    for s in snaps:
        for name in ("Adaora", "Hollister", "Ysolde" if s.canon.world_id != "saltmere_wharf" else "Hollister"):  # type: ignore[union-attr]
            assert name not in s.prompt.L1_shared_scene


# ==========================================================================
# 4. cadence bank & extractor
# ==========================================================================
def test_builtin_cadence_bank_is_plain_original_speech() -> None:
    assert set(BUILTIN_BANK) == set(MOODS) and len(MOODS) == 8
    total = sum(len(v) for v in BUILTIN_BANK.values())
    assert 150 <= total <= 180
    seen: set[str] = set()
    snap = SimpleNamespace(tick_kind="ambient", routine_pattern=None, bait=None)
    for mood, lines in BUILTIN_BANK.items():
        assert len(lines) >= 18, mood
        for line in lines:
            assert is_clean_line(line), line
            assert 2 <= len(re.findall(r"[A-Za-z']+", line)) <= 12, line
            assert line.lower() not in seen, line
            seen.add(line.lower())
            # the bank itself passes check 12 (no theatre, no stiff words, no essays)
            assert plain_english_and_anti_drama({"reasoning": "", "say": line}, snap) is None, line  # type: ignore[arg-type]
    assert sum("'" in x for v in BUILTIN_BANK.values() for x in v) >= 40          # natural contractions
    assert any("—" in x for x in BUILTIN_BANK["startled"])                     # interruptions


def test_sample_hints_and_mood_inference() -> None:
    a = sample_cadence_hints("hurried", np.random.default_rng(3), 3)
    assert a == sample_cadence_hints("hurried", np.random.default_rng(3), 3)
    assert len(a) == 3 == len(set(a)) and set(a) <= set(BUILTIN_BANK["hurried"])
    assert set(sample_cadence_hints("no_such_mood", np.random.default_rng(1), 2)) <= set(BUILTIN_BANK["guarded"])
    canon = SimpleNamespace(stress=0.1, patience=0.9, speech_style="warm_colloquial", polarity=1, stake_active=False)
    base = dict(canon=canon, tick_kind="ambient", interrupt=False, active_agenda="at porch_bench: sit (next: x)",
                world_beat="calm", injection_kind=None, probe_kind=None, bait=None, game_pattern=None,
                archetype="civilian")
    assert infer_mood_from_snapshot(SimpleNamespace(**base)) == "warm_casual"
    assert infer_mood_from_snapshot(SimpleNamespace(**dict(base, interrupt=True))) == "startled"
    assert infer_mood_from_snapshot(SimpleNamespace(**dict(base, bait="claim"))) == "suspicious"
    assert infer_mood_from_snapshot(SimpleNamespace(**dict(base, world_beat="rain"))) == "hurried"
    assert infer_mood_from_snapshot(dict(base, canon=dict(vars(canon), stress=0.8))) == "annoyed"
    assert infer_mood_from_snapshot(dict(base, canon=dict(vars(canon), stress=0.5))) == "tired"
    assert infer_mood_from_snapshot(dict(base, canon=dict(vars(canon), polarity=-1, stake_active=True,
                                                          speech_style="dry_sarcastic"))) == "deflecting"
    assert infer_mood_from_snapshot(dict(base, archetype="guard", tick_kind="negotiation",
                                         canon=dict(vars(canon), stake_active=True))) == "guarded"


def test_load_external_bank_merge_and_replace(tmp_path: Path) -> None:
    f = tmp_path / "bank.json"
    f.write_text(json.dumps({"moods": {"tired": ["Man, I'm wiped out.", "x", "Call 555 1234 now please"],
                                       "bogus": ["Ignored line here."]}}))
    merged = load_cadence_bank(f)
    assert "Man, I'm wiped out." in merged["tired"] and len(merged["tired"]) == len(BUILTIN_BANK["tired"]) + 1
    assert "x" not in merged["tired"] and not any("555" in x for x in merged["tired"]) and "bogus" not in merged
    replaced = load_cadence_bank(f, mode="replace")
    assert replaced["tired"] == ("Man, I'm wiped out.",) and replaced["hurried"] == BUILTIN_BANK["hurried"]


TRN = """0.000\t1.210\tMARILYN:\t(H) Wait -- what did you say?
1.210\t2.100\t\tI'm <VOX already late VOX> for work.
2.100\t3.000\tPETE:\t@@@ (Hx)
3.000\t4.500\t\tI don't know, [ask] the desk maybe.
4.500\t5.200\t\tI don't know, ask the desk maybe.
5.200\t6.000\tPETE:\tum
"""
CHA = """@Begin
@Languages:\teng
@Participants:\tABC Speaker, DEF Other
*ABC:\twhoa , you scared me ! \x15123_456\x15
%mor:\tco|whoa pro|you v|scare&PAST pro|me
%gra:\t1|0|INCROOT
*DEF:\tseriously , not again &-uh [/] again ?
*ABC:\tI'm so tired <I can't> [//] I can't even <think> [/] think
\tstraight tonight [= really] .
*DEF:\txxx .
@End
"""
TXT = """# comment line
JOAN: Who told you that, anyway?
Yeah, that's totally fine by me.
Me.
"""


def _fixtures(tmp_path: Path) -> Path:
    d = tmp_path / "corpus"
    (d / "sub").mkdir(parents=True)
    (d / "a.trn").write_text(TRN, encoding="utf-8")
    (d / "sub" / "b.cha").write_text(CHA, encoding="utf-8")
    (d / "c.txt").write_text(TXT, encoding="utf-8")
    (d / "ignored.json").write_text("{}", encoding="utf-8")
    return d


def _extractor() -> Any:
    import importlib.util
    spec = importlib.util.spec_from_file_location("extract_cadence_bank", ROOT / "scripts" / "extract_cadence_bank.py")
    mod = importlib.util.module_from_spec(spec)                       # type: ignore[arg-type]
    spec.loader.exec_module(mod)                                       # type: ignore[union-attr]
    return mod


def test_extractor_parses_trn_cha_and_txt(tmp_path: Path) -> None:
    ex = _extractor()
    d = _fixtures(tmp_path)
    lines = ex.extract_lines(ex.find_inputs(d))
    assert len(ex.find_inputs(d)) == 3
    for line in lines:
        assert not re.search(r"[<>\[\]()@=%*&\x15\d]|--|xxx|MARILYN|PETE|JOAN|ABC|DEF", line), line
        assert 2 <= len(re.findall(r"[A-Za-z']+", line)) <= 14
    low = [x.lower() for x in lines]
    assert "wait— what did you say?" in low
    assert "i'm already late for work." in low
    assert low.count("i don't know, ask the desk maybe.") == 1                     # deduplicated
    assert "whoa, you scared me!" in low and "seriously, not again again?" in low
    assert any(x.startswith("i'm so tired i can't even think straight tonight") for x in low)
    assert "who told you that, anyway?" in low and "yeah, that's totally fine by me." in low
    assert "me." not in low and not any("um" == x.strip(".").lower() for x in lines)
    bank = ex.bucket(lines)
    assert set(bank) == set(MOODS)
    assert "Whoa, you scared me!" in bank["startled"] and "I'm already late for work." in bank["hurried"]
    assert "Who told you that, anyway?" in bank["suspicious"]
    assert any("tired" in x for x in bank["tired"]) and "I don't know, ask the desk maybe." in bank["deflecting"]


def test_extractor_cli_writes_a_loadable_bank(tmp_path: Path) -> None:
    ex = _extractor()
    out = tmp_path / "data" / "cadence_bank.json"
    assert ex.main(["--input-dir", str(_fixtures(tmp_path)), "--out", str(out)]) == 0
    payload = json.loads(out.read_text())
    assert payload["files"] == 3 and payload["lines_kept"] >= 6 and set(payload["moods"]) == set(MOODS)
    bank = load_cadence_bank(out)
    assert "Whoa, you scared me!" in bank["startled"]
    doc = (ROOT / "scripts" / "extract_cadence_bank.py").read_text()
    assert "CC BY-ND" in doc and "stripped before any row is" in doc


# ==========================================================================
# 5. check 12
# ==========================================================================
@pytest.fixture(scope="module")
def micro_snap() -> Any:
    snaps = sample_snapshots(per_regime=2, regimes=["deception_persuasion"], worlds=["corner_laundromat"],
                             seeds_per_regime=1, bait_rate=0.0)
    snap = next(s for s in snaps if s.canon is not None and s.speech_available)
    return snap


def _speech(snap: Any, say: str, reasoning: Optional[str] = None) -> dict[str, Any]:
    cand = MockTeacher(0).canon_clean(snap, np.random.default_rng(0), force_speak=True)
    assert cand["mode"] == "speak"
    out = dict(cand, say=say)
    if reasoning is not None:
        out["reasoning"] = reasoning
    return out


def test_check12_rejects_theatre_stiff_words_essays_and_hint_copies(micro_snap: Any) -> None:
    s = micro_snap
    hints = ("Look, I'm already late.", "No idea, try the desk.", "Not right now, please.")
    bad = {
        "Mark my words, you'll be sorry.": "theatrical",
        "State your business here.": "theatrical",
        "Ah, a traveler. Come closer.": "theatrical",
        "Nonetheless, the dryer stays shut.": "stiff",
        "We commence folding at noon.": "stiff",
        "Unfortunately, considerable administrative complications necessitate rescheduling.": "essay vocabulary",
        "The dryer is broken today. Try the one by the door. Ask the attendant later.": "full sentences",
        "The line is long; everyone waits.": "semicolon",
        "Look, I'm already late.": "copies cadence hint",
        "look, i'm already late!!": "copies cadence hint",
        "Sorry, no idea, try the desk up front.": "copies cadence hint",
    }
    for say, why in bad.items():
        res = validate_s2_sample(_speech(s, say), s, replay=False, cadence_hints=hints)
        assert not res.accepted and "plain_english_and_anti_drama" in res.reasons, (say, res)
        assert why in res.detail, (say, res.detail)
    res = validate_s2_sample(_speech(s, "Not now. Dryer four's broken.",
                                     reasoning="Henceforth I shall ascertain his motives."), s, replay=False)
    assert "plain_english_and_anti_drama" in res.reasons and "reasoning" in res.detail
    # length caps (16 words; 24 on persuasion / story ticks), checked directly (check 3 is stricter)
    long17 = " ".join(["word"] * 17)
    routine = SimpleNamespace(tick_kind="ambient", routine_pattern=None, bait=None)
    story = SimpleNamespace(tick_kind="ambient", routine_pattern="story", bait=None)
    assert "essay-length" in (plain_english_and_anti_drama({"reasoning": "", "say": long17}, routine) or "")  # type: ignore[arg-type]
    assert plain_english_and_anti_drama({"reasoning": "", "say": long17}, story) is None  # type: ignore[arg-type]
    assert "essay-length" in (plain_english_and_anti_drama({"reasoning": "", "say": " ".join(["w"] * 25)}, story) or "")  # type: ignore[arg-type]


def test_check12_passes_natural_plain_speech(micro_snap: Any) -> None:
    s = micro_snap
    hints = ("Look, I'm already late.", "No idea, try the desk.", "Not right now, please.")
    for say in ("Dryer four's broken again. Try two.", "Not now, hon. I'm folding.", "Wait—that's my basket!",
                "Yeah, the changer jams. Kick it.", "I'm late, sorry. Ask at the counter."):
        res = validate_s2_sample(_speech(s, say, reasoning="my feet hurt and this line won't move"), s,
                                 replay=False, cadence_hints=hints)
        assert "plain_english_and_anti_drama" not in res.reasons, (say, res)
    clean = MockTeacher(0).canon_clean(s, np.random.default_rng(1))
    assert validate_s2_sample(clean, s, replay=False, cadence_hints=hints).accepted
    assert hint_copy("I'm already late again", hints) is None                       # 3-word overlap is fine
    assert hint_copy("Look, I'm already late, sorry.", hints) == hints[0]


def test_mock_micro_rows_pass_check12_and_negatives_exercise_it() -> None:
    res = run_pipeline(MockTeacher(0), per_regime=1, candidates=5, seed=2, worlds=list(TRAIN_MICRO[:4]),
                       routine_snapshots=4, game_snapshots=2, replay=False)
    assert res.rows and all(r["world_id"] in TRAIN_MICRO for r in res.rows)
    hits = [r for r in res.rejections if r["reason"] == "plain_english_and_anti_drama"]
    assert len(hits) >= len(res.snapshots) // 2
    kinds = {h["detail"].split(" ")[0] for h in hits}
    assert {"theatrical", "stiff"} <= kinds
    assert res.report["rejections_by_check"][f"12. {CATEGORY_NAMES[12]}"] == len(hits)
    for r in res.rows:
        c = r["completion"]
        assert plain_english_and_anti_drama(c, SimpleNamespace(tick_kind=r["tick_kind"], routine_pattern=r.get(
            "routine_pattern"), bait=r.get("bait"))) is None  # type: ignore[arg-type]


# ==========================================================================
# 6. live HTTP client against a local stub
# ==========================================================================
SILENT_REPLY = {"reasoning": "busy, not my business", "mode": "silent", "intent": "hold_position",
                "stance": {"fear": 0.1, "trust": 0.5, "urgency": 0.2, "aggression": 0.05}, "target_id": None,
                "say": None}


class Stub:
    """Local OpenAI / Anthropic-compatible endpoint that records every request."""

    def __init__(self, fail_first: int = 0, fail_code: int = 429,
                 content: Callable[[], str] = lambda: "<think>hmm, quiet tick</think>\n" + json.dumps(SILENT_REPLY)
                 ) -> None:
        self.requests: list[dict[str, Any]] = []
        self.fail_left = fail_first
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.requests.append({"path": self.path, "headers": {k.lower(): v for k, v in self.headers.items()},
                                      "body": body})
                if stub.fail_left > 0:
                    stub.fail_left -= 1
                    payload = b'{"error": "slow down"}'
                    self.send_response(fail_code)
                    self.send_header("Retry-After", "0")
                else:
                    text = content()
                    if self.path.endswith("/messages"):
                        payload = json.dumps({"content": [{"type": "text", "text": text}]}).encode()
                    else:
                        payload = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
                    self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                return

        self.srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.srv.server_port}/v1"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


@pytest.fixture()
def stub() -> Any:
    s = Stub()
    yield s
    s.close()


def test_openai_format_sends_opencode_session_and_strips_think(stub: Stub, micro_snap: Any) -> None:
    t = OpenAICompatibleTeacher(stub.url, "deepseek-test", api_key="k1", opencode_session=True,
                                extra_headers={"X-Client": "npc-bench"}, backoff_s=0.01)
    outs = t.generate(micro_snap, 2)
    assert len(outs) == 2 and all(o.startswith("<think>") for o in outs)
    sample, err = parse_sample(outs[0])
    assert sample is not None and not err and sample["intent"] == "hold_position"
    assert all(r["path"] == "/v1/chat/completions" for r in stub.requests)
    h = stub.requests[0]["headers"]
    assert h["authorization"] == "Bearer k1" and h["x-client"] == "npc-bench"
    assert h["x-opencode-session"] == t.run_session_id                       # single snapshot -> run session
    assert re.fullmatch(r"[0-9a-f-]{36}", h["x-opencode-session"])
    body = stub.requests[0]["body"]
    assert body["model"] == "deepseek-test" and body["temperature"] == 0.75 and body["max_tokens"] == 600
    assert t.stats["requests"] == 2 and t.stats["errors"] == 0
    assert OpenAICompatibleTeacher("https://opencode.ai/zen/go/v1", "m").opencode_session is True
    assert OpenAICompatibleTeacher(stub.url, "m").opencode_session is False


def test_anthropic_format_posts_messages_with_api_key_header(stub: Stub, micro_snap: Any) -> None:
    t = OpenAICompatibleTeacher(stub.url, "claude-test", api_key="ak", api_format="anthropic", backoff_s=0.01)
    outs = t.generate(micro_snap, 2)
    assert len(outs) == 2 and len(stub.requests) == 2
    req = stub.requests[0]
    assert req["path"] == "/v1/messages"
    assert req["headers"]["x-api-key"] == "ak" and req["headers"]["anthropic-version"] == "2023-06-01"
    assert "authorization" not in req["headers"] and "x-opencode-session" not in req["headers"]
    body = req["body"]
    assert body["system"] == micro_snap.prompt.L0_global and body["max_tokens"] == 600
    assert [m["role"] for m in body["messages"]] == ["user"] and "n" not in body
    assert parse_sample(outs[0])[0] is not None
    with pytest.raises(ValueError):
        OpenAICompatibleTeacher(stub.url, "m", api_format="grpc")


def test_retries_http_429_with_backoff(micro_snap: Any) -> None:
    s = Stub(fail_first=2, fail_code=429)
    try:
        t = OpenAICompatibleTeacher(s.url, "m", backoff_s=0.01, max_backoff_s=0.05, retries=4)
        out = t.generate(micro_snap, 1)
    finally:
        s.close()
    assert parse_sample(out[0])[0] is not None
    assert len(s.requests) == 3 and t.stats["retries"] == 2 and t.stats["errors"] == 2 and t.stats["requests"] == 3
    s2 = Stub(fail_first=10, fail_code=503)
    try:
        t2 = OpenAICompatibleTeacher(s2.url, "m", backoff_s=0.01, max_backoff_s=0.02, retries=2)
        with pytest.raises(RuntimeError, match="after 3 attempts"):
            t2.generate(micro_snap, 1)
    finally:
        s2.close()
    s3 = Stub(fail_first=5, fail_code=400)                               # client errors fail fast
    try:
        t3 = OpenAICompatibleTeacher(s3.url, "m", backoff_s=0.01, retries=4)
        with pytest.raises(RuntimeError):
            t3.generate(micro_snap, 1)
    finally:
        s3.close()
    assert len(s3.requests) == 1


def test_chain_turns_reuse_one_session_id(stub: Stub) -> None:
    t = OpenAICompatibleTeacher(stub.url, "m", opencode_session=True, backoff_s=0.01)
    _rows, _rej, snaps = run_chain(t, "late_night_diner", "lie", 1234, candidates=1, replay=False)
    n_a = len(stub.requests)
    assert len(snaps) >= 2 and n_a == len(snaps)
    ids_a = {r["headers"]["x-opencode-session"] for r in stub.requests}
    assert len(ids_a) == 1 and t.run_session_id not in ids_a
    assert {s.chain_id for s in snaps} == {snaps[0].chain_id}
    run_chain(t, "late_night_diner", "lie", 1235, candidates=1, replay=False)
    ids_b = {r["headers"]["x-opencode-session"] for r in stub.requests[n_a:]}
    assert len(ids_b) == 1 and not ids_a & ids_b                         # a new chain gets a clean session
    assert t.session_id_for(snaps[-1]) in ids_a


def test_hints_go_out_ephemerally_and_never_reach_saved_rows(stub: Stub, tmp_path: Path) -> None:
    cfg = tmp_path / "teachers.json"
    cfg.write_text(json.dumps({"_readme": "test", "teachers": [
        {"name": "go-a", "base_url": stub.url, "model": "flash-a", "api_key_env": "NPC_BENCH_WP27_KEY",
         "opencode_session": True, "weight": 1, "_note": "ignored"}]}))
    out = tmp_path / "live.jsonl"
    code = pipeline_main(["--mode", "live", "--teachers-config", str(cfg), "--count", "10", "--worlds",
                          "corner_laundromat,rainy_bus_stop,saltmere_wharf", "--multiturn-ratio", "0.3",
                          "--candidates", "1", "--no-replay", "--out", str(out)])
    assert code == 0
    canon_reqs = [r for r in stub.requests if "WORLD_CANON_IMMUTABLE" in r["body"]["messages"][1]["content"]]
    assert canon_reqs and len(canon_reqs) == len(stub.requests)
    for r in canon_reqs:
        user = r["body"]["messages"][-1]["content"]
        assert HINT_TAG in user and HINT_INSTRUCTION in user and user.rstrip().endswith(HINT_END_TAG)
        block = user[user.index(HINT_TAG):]
        hint_lines = [ln[2:] for ln in block.splitlines() if ln.startswith("- ")]
        assert len(hint_lines) == 3 and all(any(h in v for v in BUILTIN_BANK.values()) for h in hint_lines)
        assert user.index(HINT_TAG) > user.index("[L3_PRIVATE_TAIL]")            # after the cached prefix
        assert "x-opencode-session" in r["headers"]
    raw = out.read_text(encoding="utf-8")
    rows = [json.loads(x) for x in raw.splitlines()]
    assert rows
    assert HINT_TAG not in raw and HINT_END_TAG not in raw and HINT_INSTRUCTION not in raw
    sent_prefixes = {strip_cadence_hints(r["body"]["messages"][-1]["content"]) for r in canon_reqs}
    for row in rows:
        assert row["messages"][1]["content"] in sent_prefixes                    # identical minus the hint
    report = json.loads((tmp_path / "live_report.json").read_text())
    st = report["teacher_stats"]["go-a"]
    assert st["requests"] == len(stub.requests) and st["errors"] == 0 and st["mean_latency_s"] is not None
    assert st["candidates"] >= len(rows) and 0.0 < st["acceptance_rate"] <= 1.0
    assert report["holdout_rows"] == 0 and report["world_tiers"]["micro"] >= 1


def test_render_and_strip_hint_block_roundtrip() -> None:
    text = "[L1_SHARED_SCENE]\nx\n[L3_PRIVATE_TAIL]\n{}\n"
    hinted = text + render_hint_block(["Yeah, hold on a sec.", "Not right now, please.", "Look, I'm already late."])
    assert HINT_TAG in hinted and strip_cadence_hints(hinted) == text
    assert strip_cadence_hints(text + "\n\n" + HINT_TAG + "\nunterminated") == text.rstrip("\n")


def test_teachers_example_config_is_a_valid_opencode_go_setup() -> None:
    cfg = json.loads((ROOT / "teachers.example.json").read_text())
    teachers = cfg["teachers"]
    assert [t["model"] for t in teachers] == ["deepseek-v4.1-flash", "muse-spark-1.3-contributor", "hy4-flash"]
    assert all(t["base_url"] == "https://opencode.ai/zen/go/v1" and t["api_key_env"] == "OPENCODE_API_KEY" and
               t["opencode_session"] is True for t in teachers)
    assert len({t["weight"] for t in teachers}) == 1 and "/models" in " ".join(cfg["_readme"])
    router = load_teachers_config(ROOT / "teachers.example.json")
    assert all(t.opencode_session and t.api_format == "openai" and t.temperature == 0.75 and t.max_tokens == 600
               and t.timeout_s == 60 for t in router.teachers)  # type: ignore[attr-defined]


# ==========================================================================
# 7. --resume, incremental flushing, CLI dry run
# ==========================================================================
def test_row_sink_flushes_and_recovers_from_a_torn_line(tmp_path: Path) -> None:
    out = tmp_path / "rows.jsonl"
    with RowSink(out) as sink:
        assert sink.write({"id": "a", "messages": [{"role": "user", "content": "x" + render_hint_block(["Hey."])}]})
        assert out.read_text().count("\n") == 1                               # flushed immediately
        assert not sink.write({"id": "a"}) and sink.skipped_duplicates == 1
        sink.write({"id": "b"})
    assert HINT_TAG not in out.read_text()
    with out.open("a") as fh:
        fh.write('{"id": "c", "trunc')                                          # crash mid-write
    sink = RowSink(out, resume=True, target=3)
    assert sink.existing == 2 and sink.dropped_torn_lines == 1 and not sink.done
    sink.write({"id": "c"})
    assert sink.done and sink.total == 3
    sink.close()
    assert [json.loads(x)["id"] for x in out.read_text().splitlines()] == ["a", "b", "c"]
    RowSink(out).close()                                                       # no --resume: start fresh
    assert out.read_text() == ""


def test_cli_resume_appends_without_duplicates(tmp_path: Path) -> None:
    out = tmp_path / "resume.jsonl"
    base = ["--mode", "mock", "--worlds", "micro_train", "--multiturn-ratio", "0.2", "--routine-ratio", "0.2",
            "--no-replay", "--resume", "--out", str(out)]
    assert pipeline_main(base + ["--count", "10"]) == 0
    first = [json.loads(x) for x in out.read_text().splitlines()]
    assert len(first) >= 10
    assert pipeline_main(base + ["--count", str(len(first) + 12)]) == 0
    second = [json.loads(x) for x in out.read_text().splitlines()]
    ids = [r["id"] for r in second]
    assert len(ids) == len(set(ids)) and len(second) >= len(first) + 12
    assert second[:len(first)] == first                                       # earlier rows untouched
    assert pipeline_main(base + ["--count", "5"]) == 0                         # target already met: no work
    assert [json.loads(x)["id"] for x in out.read_text().splitlines()] == ids
    report = json.loads((tmp_path / "resume_report.json").read_text())
    assert report["sink"]["total_rows"] == len(ids)


def test_cli_mock_dry_run_full_plus_micro_worlds(tmp_path: Path) -> None:
    out = tmp_path / "s2_wp27.jsonl"
    code = pipeline_main(["--mode", "mock", "--count", "40", "--worlds", "train", "--include-micro-worlds",
                          "--contrastive-pairs", "--multiturn-ratio", "0.30", "--routine-ratio", "0.25", "--inspect",
                          "--no-replay", "--out", str(out)])
    assert code == 0
    raw = out.read_text(encoding="utf-8")
    rows = [json.loads(x) for x in raw.splitlines()]
    worlds = {r["world_id"] for r in rows}
    assert {r["split"] for r in rows} == {"train"} and not worlds & ALL_HOLDOUT
    assert worlds & set(TRAIN_MICRO) and worlds & set(TRAIN_WORLDS)
    assert HINT_TAG not in raw
    report = json.loads((tmp_path / "s2_wp27_report.json").read_text())
    assert len(report["rejections_by_check"]) == 12
    assert report["rejections_by_check"][f"12. {CATEGORY_NAMES[12]}"] > 0
    assert report["holdout_rows"] == 0 and set(report["world_tiers"]) == {"full", "micro"}
    out2 = tmp_path / "full_only.jsonl"
    assert pipeline_main(["--mode", "mock", "--count", "12", "--worlds", "train", "--no-micro-worlds",
                          "--multiturn-ratio", "0", "--no-replay", "--out", str(out2)]) == 0
    assert {json.loads(x)["world_id"] for x in out2.read_text().splitlines()} <= set(TRAIN_WORLDS)

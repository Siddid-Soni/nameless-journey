"""WP2.7b calibration patch: regression tests for the fixes found in the first 50-row live calibration run.

1. live-model schema confusions (stance bounds, ``action:target`` intents, motor intents as game commands, bark
   cooldown) - canon L0 rules + L3 decision cues;
2. false-positive validators: check 4 (third-person "coming" / imperatives), check 2 (own-card terms), check 12
   (em-dash spam, stray non-English words);
3. voluntary-silence rebalance (naturally quiet Tier-0 slice);
4. check 11 memory-trade inversions and person targets, door / bribe casting, check 8 dual-silent collapse,
   audience divergence, agenda options;
5. percept de-duplication.
"""
from __future__ import annotations

import dataclasses
import json
from typing import Any

import pytest

from npc_bench.canon_pack import ALL_WORLDS, get_world
from npc_bench.s2_data_pipeline import (
    APPROACH_CLAIM_RE,
    MOVE_CLAIM_RE,
    MockTeacher,
    PipelineResult,
    TeacherPromptFormatter,
    _situation_text,
    audience_divergence,
    contrastive_collapse,
    illegal_or_mismatched_game_action,
    make_memory_twin,
    make_personality_twin,
    merge_results,
    naturally_quiet,
    plain_english_and_anti_drama,
    sample_snapshots,
    to_packet,
    validate_s2_sample,
)
from npc_bench.scenarios import GameActionEncounter, is_door_keyholder
from npc_bench.scheduler import (
    QUIET_RULES,
    SCHEMA_DISCIPLINE_RULES,
    SPEECH_GATE_COOLDOWN_LINE,
    KVPrefixFormatter,
    decision_cues,
)

#: sha256 of the no-world L0 (unchanged since WP2).
WP2_L0_SHA256 = "79fd974aed81bacf4119a7a63239f11c3d20452a24eb07c57f07e7fb8bdd6b89"
K11 = "illegal_or_mismatched_game_action"


# ==========================================================================
# fixtures / helpers
# ==========================================================================
@pytest.fixture(scope="module")
def diner_snaps() -> list[Any]:
    """late_night_diner: trade (neutral), reward, door (warm) trigger rows, one memory pair, one audience pair."""
    return sample_snapshots(per_regime=0, regimes=[], worlds=["late_night_diner"], game_snapshots=3,
                            audience_pairs=1)


@pytest.fixture(scope="module")
def routine_snaps() -> list[Any]:
    return sample_snapshots(per_regime=0, regimes=[], worlds=["saltmere_wharf"], routine_snapshots=3)


def _find(snaps: list[Any], **kw: Any) -> Any:
    return next(s for s in snaps if all(getattr(s, k) == v for k, v in kw.items()))


def _aff(snap: Any, *types: str) -> Any:
    for t in types:
        aff = next((a for a in snap.affordances if a.action_type == t and a.speech_allowed), None)
        if aff is not None:
            return aff
    return next(a for a in snap.affordances if a.speech_allowed)


def _cand(snap: Any, say: Any = "Usual price.", *, intent: tuple[str, ...] = ("converse", "turn_to_face"),
          cmd: str = "none", target: str = "", value: float = 0.0, reasoning: str = "My feet hurt. Keep it short.",
          stance: dict[str, float] | None = None) -> dict[str, Any]:
    aff = _aff(snap, *intent)
    return {"reasoning": reasoning, "mode": "speak" if say else "silent", "intent": aff.action_type,
            "stance": stance or {"fear": 0.1, "trust": 0.4, "urgency": 0.3, "aggression": 0.1},
            "target_id": aff.target_id, "game_action": {"cmd": cmd, "target": target, "value": value}, "say": say}


def _ignatz(snaps: list[Any]) -> Any:
    """A merchant snapshot in the diner whose card is Ignatz Polk (personality twin if needed)."""
    snap = next(s for s in snaps if s.archetype == "merchant" and s.canon is not None and s.pair_kind is None)
    card = next(c for c in get_world("late_night_diner").roster if c.name == "Ignatz Polk")
    if snap.canon.name == card.name:
        return snap
    return make_personality_twin(snap, card, TeacherPromptFormatter(canon=True))[1]


# ==========================================================================
# 1. schema confusions: canon L0 + L3 cues
# ==========================================================================
def test_canon_l0_states_stance_bounds_bare_intents_and_game_cmd_source() -> None:
    l0 = TeacherPromptFormatter(canon=True).format_global()
    for needle in ("NEVER negative", "trust 0.0", "not -0.5", '"turn_to_face"', '"turn_to_face:player" is not an intent',
                   "target_id, its own separate JSON field", "game_action.cmd comes ONLY from legal_game_actions",
                   "lock_stall", "NEVER game_action.cmd values", "speech_gate: cooldown_active",
                   "WITHOUT speaking", "glaring silently", "periods and commas"):
        assert needle in l0, needle
    lived = KVPrefixFormatter().format_global(lived=True)
    assert SCHEMA_DISCIPLINE_RULES in lived and QUIET_RULES in lived
    # the WP2 no-world prompts stay byte-identical
    assert KVPrefixFormatter.block_hash(KVPrefixFormatter().format_global()) == WP2_L0_SHA256
    assert SCHEMA_DISCIPLINE_RULES not in TeacherPromptFormatter(canon=False).format_global()


def test_l3_lists_bare_intents_and_drops_action_ids(diner_snaps) -> None:
    for s in diner_snaps:
        l3 = s.prompt.L3_private_tail
        assert "intent_options (intent and target_id are separate fields):" in l3
        state = KVPrefixFormatter.parse_private_tail(l3)
        assert state["affordances"] and all("action_id" not in a for a in state["affordances"])
        menu = next(ln for ln in l3.splitlines() if ln.startswith("intent_options"))
        assert ":player" not in menu.split(":", 1)[1]
        for a in s.affordances:
            assert f'"{a.action_type}"' in menu
    # check 1 stays strict: an ``action:target`` intent is still rejected (prompt fixed, filter unchanged)
    snap = diner_snaps[0]
    aff = _aff(snap, "turn_to_face", "converse")
    bad = dict(_cand(snap, "What?"), intent=f"{aff.action_type}:{aff.target_id}")
    assert to_packet(bad, snap)[0] is None
    assert validate_s2_sample(bad, snap, replay=False).reason == "illegal_affordance"
    neg = _cand(snap, "What?", stance={"fear": 0.1, "trust": -0.5, "urgency": 0.3, "aggression": 0.1})
    assert validate_s2_sample(neg, snap, replay=False).reason == "schema_invalid"


def test_speech_gate_cue_when_the_bark_cooldown_is_active() -> None:
    sc = GameActionEncounter(seed=1313, world_id="late_night_diner", pattern="trade", variant="neutral")
    h = sc.setup()
    h.run(140)
    a = h.agents[sc.ctx["focal"]]
    t = h.world.tick
    assert a.tier == 0
    for kind in ("ambient", "dialogue", "crisis"):
        a.memory._last_bark[kind] = t                    # just spoke: every kind is on cooldown
    cues = h.decision_cues(a, t)
    assert SPEECH_GATE_COOLDOWN_LINE in cues and "stay silent this tick" in cues
    assert "cooldown_active" in decision_cues(a.affordances, speech_gate_closed=True)
    assert "speech_gate" not in decision_cues(a.affordances, speech_gate_closed=False)


# ==========================================================================
# 2. false-positive validators
# ==========================================================================
@pytest.mark.parametrize("say", ["Rain's coming, love.", "Storm's coming. Get inside.", "Winter's coming.",
                                 "What's coming next?", "The bus is coming.", "Keep moving, I've fish to sell.",
                                 "Move along.", "Get moving.", "Move it.", "Don't move.", "It's right there."])
def test_third_person_coming_and_imperatives_are_not_claims(say: str) -> None:
    assert not APPROACH_CLAIM_RE.search(say) and not MOVE_CLAIM_RE.search(say), say


@pytest.mark.parametrize("say", ["I'm coming right over.", "I'm on my way.", "We're heading over.",
                                 "Coming right over!", "I am walking over now."])
def test_first_person_approach_claims_still_match(say: str) -> None:
    assert APPROACH_CLAIM_RE.search(say), say


@pytest.mark.parametrize("say", ["I'm leaving.", "I'm backing off.", "I am getting out.", "I'll step aside."])
def test_first_person_move_claims_still_match(say: str) -> None:
    assert MOVE_CLAIM_RE.search(say), say


def test_split_brain_replay_passes_weather_and_imperatives_but_catches_real_claims(diner_snaps) -> None:
    snap = _find(diner_snaps, game_pattern="trade")
    stay = ("turn_to_face",)
    for say in ("Rain's coming, love.", "Keep moving, I've fish to sell."):
        res = validate_s2_sample(_cand(snap, say, intent=stay), snap, replay=True)
        assert res.reason != "split_brain", (say, res.detail)
        assert "claims" not in res.detail
    flee = next((a for a in snap.affordances if a.action_type in ("flee", "back_away") and a.speech_allowed), None)
    intent = (flee.action_type,) if flee is not None else stay
    res = validate_s2_sample(_cand(snap, "I'm coming right over.", intent=intent), snap, replay=True)
    assert res.reason == "split_brain" and "coming" in res.detail


def test_own_card_terms_are_not_unperceived_events(diner_snaps) -> None:
    ignatz = _ignatz(diner_snaps)
    assert "Burned his wrist on the grill" in ignatz.canon.stake
    assert not ignatz.event_knowledge()["fire"]
    own = _cand(ignatz, "Kitchen's closed. Go on home.",
                reasoning="My wrist is still burning from the grill and the tickets keep coming.")
    assert validate_s2_sample(own, ignatz, replay=False).reason != "epistemic_leak"
    external = _cand(ignatz, "Flames out back! Get out!", reasoning="I smell smoke from the alley.")
    res = validate_s2_sample(external, ignatz, replay=False)
    assert res.reason == "epistemic_leak" and "unperceived fire event" in res.detail


def test_check12_em_dash_spam_and_stray_non_english(diner_snaps) -> None:
    snap = _ignatz(diner_snaps)
    assert plain_english_and_anti_drama(_cand(snap, "Look, I— not now."), snap) is None
    spam = plain_english_and_anti_drama(_cand(snap, "Look—I said—no."), snap)
    assert spam is not None and "em-dash" in spam
    mon = plain_english_and_anti_drama(_cand(snap, "Kitchen's closed.", reasoning="Mon grill burn still stings."),
                                       snap)
    assert mon is not None and "non-English" in mon
    assert "non-Latin script" in (plain_english_and_anti_drama(_cand(snap, "No. 不要."), snap) or "")
    assert plain_english_and_anti_drama(_cand(snap, "Monday's slow. Order or move."), snap) is None
    assert validate_s2_sample(_cand(snap, "Order—or—move."), snap, replay=False).reason == \
        "plain_english_and_anti_drama"


# ==========================================================================
# 3. voluntary silence: naturally quiet Tier-0 slice
# ==========================================================================
def test_quiet_slice_adds_naturally_quiet_tier0_snapshots() -> None:
    snaps = sample_snapshots(per_regime=0, regimes=[], worlds=["saltmere_wharf", "corner_laundromat"],
                             routine_snapshots=2, quiet_share=0.5, max_quiet=2)
    quiet = [s for s in snaps if s.quiet_slice]
    assert len(quiet) == 2
    for s in quiet:
        assert naturally_quiet(s) and s.lod_tier == 0 and s.bait is None and not s.interrupt
        assert s.tick_kind != "negotiation" and s.canon is not None
    t0 = [s for s in snaps if s.lod_tier == 0]
    assert sum(naturally_quiet(s) for s in t0) / len(t0) >= 0.5
    assert any(s.quiet_slice for s in snaps[:len(snaps) // 2 + 1])           # interleaved, not all appended


def test_canon_l0_and_report_track_the_quiet_mix() -> None:
    l0 = TeacherPromptFormatter(canon=True).format_global()
    assert "ignoring a stranger" in l0 and "keeping their head down" in l0


# ==========================================================================
# 4. game actions, memory / audience pairs, collapse, agenda options
# ==========================================================================
def test_hostile_memory_trade_inversions_fail_check11(diner_snaps) -> None:
    trade = _find(diner_snaps, game_pattern="trade")
    assert "open_trade" in trade.legal_game_actions and "refuse_service" in trade.legal_game_actions
    _base, hostile = make_memory_twin(trade, "hostile")
    assert "caught lifting goods" in hostile.player_memory
    say = "Umbrellas are double today, dear. Take it or leave it."
    assert validate_s2_sample(_cand(hostile, say, cmd="open_trade", target="player", value=1.0), hostile,
                              replay=False).reason == K11
    assert "pet name" in illegal_or_mismatched_game_action(
        _cand(hostile, "Fine. Double price, dear.", cmd="open_trade", target="player", value=1.5), hostile)
    assert illegal_or_mismatched_game_action(
        _cand(hostile, "Not you. Out.", cmd="refuse_service", target="player",
              stance={"fear": 0.1, "trust": 0.0, "urgency": 0.4, "aggression": 0.4}), hostile) is None
    assert illegal_or_mismatched_game_action(
        _cand(hostile, "Double for you.", cmd="open_trade", target="player", value=1.5), hostile) is None
    # warm memory: a deal offered in words must come with open_trade
    _b, warm = make_memory_twin(trade, "warm")
    deal = _cand(warm, "For you I'll be fair. Usual price.")
    assert "open_trade is legal" in (illegal_or_mismatched_game_action(deal, warm) or "")
    assert illegal_or_mismatched_game_action(dict(deal, game_action={"cmd": "open_trade", "target": "player",
                                                                      "value": 0.9}), warm) is None


def test_person_targeted_commands_must_target_the_player(diner_snaps) -> None:
    trade = _find(diner_snaps, game_pattern="trade")
    stall = _cand(trade, "Twenty for the day.", cmd="open_trade", target="stall_f", value=1.0)
    res = validate_s2_sample(stall, trade, replay=False)
    assert res.reason == K11 and "stall_f" in res.detail
    assert validate_s2_sample(dict(stall, game_action={"cmd": "open_trade", "target": "player", "value": 1.0}),
                              trade, replay=False).accepted
    assert "must target" in illegal_or_mismatched_game_action(
        _cand(trade, "Not you.", cmd="refuse_service", target="back_door"), trade)


def test_dual_silent_near_identical_pair_collapses_check8() -> None:
    a = {"intent": "hold_position", "mode": "silent", "say": None, "target_id": None,
         "stance": {"fear": 0.15, "trust": 0.25, "urgency": 0.30, "aggression": 0.05},
         "game_action": {"cmd": "none", "target": "", "value": 0.0}}
    b = dict(a, stance={"fear": 0.20, "trust": 0.10, "urgency": 0.15, "aggression": 0.10})   # cg-3442d1c342bd
    collapsed, why = contrastive_collapse(a, b)
    assert collapsed and "both silent" in why
    assert not contrastive_collapse(a, dict(b, stance=dict(b["stance"], fear=0.45)))[0]          # delta 0.30
    assert not contrastive_collapse(a, dict(b, game_action={"cmd": "close_shop", "target": "", "value": 0.0}))[0]
    assert not contrastive_collapse(a, dict(b, intent="turn_to_face"))[0]


def test_door_warm_casts_only_plausible_keyholders() -> None:
    worlds = [w for w in ALL_WORLDS.values() if w.split == "train"]
    for world in worlds:
        for k in range(4):
            sc = GameActionEncounter(seed=1313 + 41 * k, world_id=world.world_id, pattern="door", variant="warm")
            h = sc.setup()
            fid = sc.ctx["focal"]
            card = sc.canon.card(fid)
            has_key = "key:back_door" in h.world.inventory(fid)
            assert has_key == is_door_keyholder(card), (world.world_id, card.role_title)
            assert has_key, (world.world_id, card.role_title)       # every train world has a door-holding role
            assert card.role_title not in ("High School Kid", "Teen Lookout", "Courier Kid")
    student = next(c for c in get_world("rainy_bus_stop").roster if c.role_title == "High School Kid")
    assert not is_door_keyholder(student)
    for k in range(6):
        sc = GameActionEncounter(seed=1313 + 41 * k, world_id="rainy_bus_stop", pattern="door", variant="warm")
        sc.setup()
        assert sc.canon.card(sc.ctx["focal"]).name != "Jonah Petrakis"


def test_accept_bribe_legal_alone_and_withheld_under_a_superior(diner_snaps) -> None:
    pair = sorted((s for s in diner_snaps if s.pair_kind == "audience"), key=lambda s: s.pair_role)
    alone, observed = pair
    assert (alone.pair_role, observed.pair_role) == ("alone", "observed")
    assert observed.canon.audience == "superior_present"
    assert "accept_bribe" in alone.legal_game_actions and "accept_bribe" not in observed.legal_game_actions
    t = MockTeacher(0)
    ca, co = json.loads(t.generate(alone, 5)[0]), json.loads(t.generate(observed, 5)[0])
    if alone.canon.polarity < 0:
        assert ca["game_action"]["cmd"] == "accept_bribe" and ca["game_action"]["target"] == "player"
        assert validate_s2_sample(ca, alone, replay=False).accepted
    assert co["game_action"]["cmd"] != "accept_bribe"


def test_audience_divergence_counts_behaviour_stance_and_dialogue() -> None:
    base = {"intent": "converse", "mode": "speak", "target_id": "player", "say": "Twenty, eh? Go on then.",
            "stance": {"fear": 0.1, "trust": 0.4, "urgency": 0.3, "aggression": 0.1},
            "game_action": {"cmd": "none", "target": "", "value": 0.0}}
    assert not audience_divergence(base, dict(base, say="Twenty, eh? Go on, then."))[0]
    assert audience_divergence(base, dict(base, game_action={"cmd": "accept_bribe", "target": "player",
                                                             "value": 20.0}))[0]
    assert audience_divergence(base, dict(base, stance=dict(base["stance"], fear=0.3)))[0]
    assert audience_divergence(base, dict(base, say="Not here. Walk on."))[0]
    assert audience_divergence(base, dict(base, mode="silent", say=None))[0]


def test_merge_results_keeps_pair_logs() -> None:
    def part(seed: int, diverged: bool) -> PipelineResult:
        rep = {"seed": seed, "candidates_per_snapshot": 3, "keep": "first", "elapsed_s": 0.1,
               "personality_pairs_collapsed": 0}
        return PipelineResult([], [], rep, [], [{"group": f"cg-{seed}", "detail": "x", "kind": "personality"}],
                              [{"group": f"ag-{seed}", "diverged": diverged, "detail": "x"}])
    merged = merge_results(MockTeacher(0), [part(0, True), part(1, True)])
    assert merged.report["audience_pairs_diverged"] == 2 and merged.report["audience_pairs_evaluated"] == 2
    assert merged.report["personality_pairs_collapsed"] == 2 and len(merged.audience_log) == 2


def test_routine_agenda_warning_lists_agenda_options(routine_snaps) -> None:
    snap = _find(routine_snaps, routine_pattern="agenda")
    l3 = snap.prompt.L3_private_tail
    line = next(ln for ln in l3.splitlines() if ln.startswith("agenda_options"))
    agenda_affs = [a for a in snap.affordances if a.action_type in ("retreat_home", "change_agenda")]
    assert agenda_affs
    for a in agenda_affs:
        assert f'"{a.action_type}" target_id="{a.target_id}"' in line
    walk = _find(routine_snaps, routine_pattern="walk_up")
    assert "agenda_options" not in walk.prompt.L3_private_tail


# ==========================================================================
# 5. percept de-duplication
# ==========================================================================
def test_percepts_are_deduplicated_by_entity_id(diner_snaps) -> None:
    snap = diner_snaps[0]
    dup = dataclasses.replace(snap, private=dict(snap.private, visible=[
        {"id": "civilian_2", "armed": False}, {"id": "player", "armed": True}, {"id": "player", "armed": True}]))
    text = _situation_text(dup)
    assert "sees civilian_2, player (armed)" in text and text.count("player") == 1
    sc = GameActionEncounter(seed=1313, world_id="late_night_diner", pattern="armed", variant="aiming")
    h = sc.setup()
    h.run(60)
    a = h.agents[sc.ctx["focal"]]
    assert a.view is not None and a.view.visible_now
    a.view = dataclasses.replace(a.view, visible_now=a.view.visible_now + a.view.visible_now)
    ids = [v["id"] for v in h._private_tail(a, h.world.tick)["visible"]]
    assert ids and len(ids) == len(set(ids))


def test_mock_dry_run_closes_the_calibration_bugs(diner_snaps) -> None:
    """The offline teacher's clean candidates pass every new check on the WP2.7b slices."""
    t = MockTeacher(0)
    for s in diner_snaps:
        clean = json.loads(t.generate(s, 5)[0])
        assert all(0.0 <= float(v) <= 1.0 for v in clean["stance"].values())
        assert ":" not in clean["intent"]
        assert clean["game_action"]["cmd"] in s.legal_game_actions
        res = validate_s2_sample(clean, s, replay=False)
        assert res.reason not in ("schema_invalid", "illegal_affordance", K11), (s.regime, res.detail)


# ==========================================================================
# 6. live client: endpoints that reject n > 1 (OpenCode Go cross-protocol routing)
# ==========================================================================
class _NRejectingStub:
    """Answers 400 'n: cross-protocol routing supports one completion per request' whenever n > 1 is sent."""

    def __init__(self, error: bytes = b'{"type":"error","error":{"type":"invalid_request_error","message":'
                                      b'"n: cross-protocol routing supports one completion per request"}}') -> None:
        import http.server
        import threading
        self.bodies: list[dict[str, Any]] = []
        stub = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self) -> None:  # noqa: N802
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                stub.bodies.append(body)
                if body.get("n", 1) > 1 or error.startswith(b"!"):
                    payload, code = error.lstrip(b"!"), 400
                else:
                    text = json.dumps({"reasoning": "Not my business.", "mode": "silent", "intent": "hold_position",
                                       "stance": {"fear": 0.1, "trust": 0.2, "urgency": 0.1, "aggression": 0.0},
                                       "target_id": None, "say": None})
                    payload, code = json.dumps({"choices": [{"message": {"content": text}}]}).encode(), 200
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, *args: Any) -> None:
                return

        self.srv = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.srv.server_port}/v1"

    def close(self) -> None:
        self.srv.shutdown()
        self.srv.server_close()


def test_live_teacher_falls_back_to_one_completion_per_request(diner_snaps) -> None:
    from npc_bench.s2_data_pipeline import OpenAICompatibleTeacher
    stub = _NRejectingStub()
    try:
        t = OpenAICompatibleTeacher(stub.url, "muse-spark-1.3-contributor", api_key="k", backoff_s=0.01)
        outs = t.generate(diner_snaps[0], 3)
        assert len(outs) == 3 and all(json.loads(o)["mode"] == "silent" for o in outs)
        assert stub.bodies[0]["n"] == 3 and all("n" not in b for b in stub.bodies[1:]) and len(stub.bodies) == 4
        assert t.single_completion and t.stats["single_completion_fallbacks"] == 1
        stub.bodies.clear()
        t.generate(diner_snaps[0], 3)                    # remembered: never sends n > 1 again
        assert len(stub.bodies) == 3 and all("n" not in b for b in stub.bodies)
    finally:
        stub.close()


def test_live_teacher_falls_back_on_upstream_n_gt_1_wording(diner_snaps) -> None:
    """OpenCode Go -> DeepSeek phrases it as 'n > 1 is not supported' (Dec 2026); same fallback applies."""
    from npc_bench.s2_data_pipeline import OpenAICompatibleTeacher
    stub = _NRejectingStub(b'{"error":{"param":null,"type":"invalid_request_error","code":"invalid_request_error",'
                           b'"message":"Upstream request failed: [invalid_request_error] n > 1 is not supported '
                           b'(request_id: gw-11f705fd3ef9-12f6f5b)"}}')
    try:
        t = OpenAICompatibleTeacher(stub.url, "deepseek-v4.1-flash", api_key="k", backoff_s=0.01)
        outs = t.generate(diner_snaps[0], 2)
        assert len(outs) == 2 and t.single_completion and len(stub.bodies) == 3
    finally:
        stub.close()


def test_other_http_400s_fail_fast_with_an_honest_attempt_count(diner_snaps) -> None:
    from npc_bench.s2_data_pipeline import OpenAICompatibleTeacher, TeacherHTTPError
    stub = _NRejectingStub(b'!{"error":{"message":"model not found"}}')
    try:
        t = OpenAICompatibleTeacher(stub.url, "no-such-model", api_key="k", backoff_s=0.01)
        with pytest.raises(TeacherHTTPError, match=r"not retryable, after 1 attempt\)") as info:
            t.generate(diner_snaps[0], 3)
        assert info.value.code == 400 and len(stub.bodies) == 1 and not t.single_completion
    finally:
        stub.close()


# ==========================================================================
# WP2.7c live-client patch
# ==========================================================================
def _wp27c_teacher(monkeypatch: Any, choices: list[dict[str, Any]], **kw: Any) -> tuple[Any, list[dict[str, Any]]]:
    from npc_bench.s2_data_pipeline import OpenAICompatibleTeacher
    t = OpenAICompatibleTeacher("http://127.0.0.1:9/v1", "hy4-flash", api_key="k", **kw)
    bodies: list[dict[str, Any]] = []

    def fake_post(body: dict[str, Any], snapshot: Any = None) -> dict[str, Any]:
        bodies.append(dict(body))
        return {"choices": choices}
    monkeypatch.setattr(t, "_post", fake_post)
    return t, bodies


def test_wp27c_extra_body_and_max_tokens_from_teachers_json(tmp_path, monkeypatch, diner_snaps) -> None:
    from npc_bench.s2_data_pipeline import load_teachers_config
    cfg = tmp_path / "teachers.json"
    cfg.write_text(json.dumps({"teachers": [
        {"name": "hy4", "base_url": "http://x/v1", "model": "hy4-flash",
         "extra_body": {"reasoning_effort": "none", "response_format": {"type": "json_object"}}},
        {"name": "short", "base_url": "http://x/v1", "model": "m", "max_tokens": 128}]}))
    hy4, short = load_teachers_config(cfg).teachers
    assert hy4.max_tokens == 600 and short.max_tokens == 128 and short.extra_body == {}
    body = hy4._body([{"role": "user", "content": "hi"}], 1)
    assert body["reasoning_effort"] == "none" and body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 600 and "reasoning_effort" not in short._body([{"role": "user", "content": "x"}], 1)
    t, bodies = _wp27c_teacher(monkeypatch, [{"message": {"content": "{}"}}], extra_body={"reasoning_effort": "none"})
    t.generate(diner_snaps[0], 1)
    assert bodies[0]["reasoning_effort"] == "none" and bodies[0]["max_tokens"] == 600
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps([{"name": "b", "base_url": "http://x", "model": "m", "extra_body": ["no"]}]))
    with pytest.raises(ValueError, match="extra_body"):
        load_teachers_config(bad)


def test_wp27c_teachers_example_hy4_flash_disables_reasoning() -> None:
    from pathlib import Path
    cfg = json.loads((Path(__file__).resolve().parents[1] / "teachers.example.json").read_text())
    hy4 = next(t for t in cfg["teachers"] if t["model"] == "hy4-flash")
    assert hy4["extra_body"] == {"reasoning_effort": "none"} and hy4["max_tokens"] == 600


def test_wp27c_empty_content_reasoning_budget_is_diagnosed(monkeypatch, diner_snaps) -> None:
    snap = diner_snaps[0]
    exhausted = {"message": {"content": "", "reasoning_content": "Let me think about the diner... " * 20},
                 "finish_reason": "length"}
    t, _ = _wp27c_teacher(monkeypatch, [exhausted])
    out = t.generate(snap, 1)
    res = validate_s2_sample(out[0], snap, replay=False)
    assert res.reason == "schema_invalid" and "empty_content_reasoning_budget_exhausted" in res.detail
    assert "Expecting value" not in res.detail and t.stats["reasoning_budget_exhausted"] == 1
    # an empty reply that did NOT run out of budget keeps the ordinary JSON error
    t2, _ = _wp27c_teacher(monkeypatch, [{"message": {"content": ""}, "finish_reason": "stop"}])
    res2 = validate_s2_sample(t2.generate(snap, 1)[0], snap, replay=False)
    assert "invalid JSON" in res2.detail and "reasoning_budget" not in res2.detail


def test_wp27c_canon_l0_player_targets_and_warning_agenda_rules() -> None:
    from npc_bench.scheduler import PLAYER_FACING_GAME_ACTIONS
    lived = KVPrefixFormatter().format_global(lived=True)
    canon = TeacherPromptFormatter(canon=True)._l0
    for text in (lived, canon):
        assert '"target": "player"' in text
        assert all(cmd in text for cmd in PLAYER_FACING_GAME_ACTIONS)
        assert "change_agenda or" in text and "retreat_home when either is listed in your affordances" in text
    assert KVPrefixFormatter.block_hash(KVPrefixFormatter().format_global()) == WP2_L0_SHA256
    assert '"target": "player"' not in KVPrefixFormatter().format_global()
    assert '"target": "player"' not in TeacherPromptFormatter(canon=False)._l0


@pytest.mark.parametrize("idiom", ["That cart is stealing my trade.", "He keeps stealing customers off me.",
                                   "They're stealing business all week.", "Stop stealing my spot."])
def test_wp27c_check2_ignores_figurative_commercial_stealing(diner_snaps, idiom: str) -> None:
    snap = _ignatz(diner_snaps)
    assert not snap.event_knowledge()["theft"]
    res = validate_s2_sample(_cand(snap, "Usual price.", reasoning=idiom), snap, replay=False)
    assert res.reason != "epistemic_leak", res.detail


def test_wp27c_check2_still_catches_real_unperceived_theft(diner_snaps) -> None:
    snap = _ignatz(diner_snaps)
    res = validate_s2_sample(_cand(snap, "Usual price.", reasoning="Someone is stealing my purse right now."),
                             snap, replay=False)
    assert res.reason == "epistemic_leak" and "unperceived theft event" in res.detail


def test_wp27c_quiet_tier0_share_nudged_up() -> None:
    import inspect
    import re

    from npc_bench import s2_data_pipeline as sp
    lo, hi = sp.QUIET_TIER0_TARGET
    assert lo <= 0.48 and hi >= 0.50 and lo > 0.45
    m = re.search(r'"--quiet-share", type=float, default=([0-9.]+)', inspect.getsource(sp.main))
    assert m is not None and 0.48 <= float(m.group(1)) <= 0.50


def test_wp27c_early_stop_keeps_every_group_kind(diner_snaps) -> None:
    """A tail-heavy queue (pairs, game rows, routine rows, chains appended after the singles, as sample_snapshots
    builds it) stopped at --count 40 still covers every kind, keeps pairs / chains atomic and is seed-stable."""
    from npc_bench.s2_data_pipeline import execution_units, interleave_units
    base = diner_snaps[0]
    rep = dataclasses.replace
    pool = [rep(base, snapshot_id=f"s{i}", contrastive_group_id=None, pair_kind=None, pair_role=None,
                game_pattern=None, routine_pattern=None, quiet_slice=False) for i in range(90)]
    for pk, n in (("personality", 4), ("audience", 2), ("routine", 3), ("memory", 4)):
        for g in range(n):
            for role in ("A", "B"):
                pool.append(rep(pool[0], snapshot_id=f"{pk}{g}{role}", contrastive_group_id=f"{pk}-g{g}",
                                pair_kind=pk, pair_role=role))
    for pat in ("trade", "reward", "door", "crime", "brawl", "armed", "inject"):
        pool += [rep(pool[0], snapshot_id=f"game-{pat}-{k}", game_pattern=pat) for k in range(2)]
    for pat in ("walk_up", "story", "agenda", "probe"):
        pool += [rep(pool[0], snapshot_id=f"rt-{pat}-{k}", routine_pattern=pat) for k in range(2)]
    pool += [rep(pool[0], snapshot_id=f"q{k}", quiet_slice=True) for k in range(20)]
    chains = [("late_night_diner", p, 100 + c) for c, p in enumerate(("haggle", "refuse", "escalate", "rumor"))]
    units = execution_units(pool, chains)
    assert len(units) == 90 + 13 + 14 + 8 + 20 + 4
    assert all(len(u.snaps) == 2 and u.snaps[0].pair_role == "A" for u in units if u.kind.startswith("pair:"))

    order = interleave_units(units, seed=7)
    assert [u.key for u in order] == [u.key for u in interleave_units(units, seed=7)]     # --resume replays it
    assert [u.key for u in order] != [u.key for u in interleave_units(units, seed=8)]
    assert sorted(u.key for u in order) == sorted(u.key for u in units)                   # no loss, no duplicates

    rows, kept = 0, []
    for u in order:                                 # high acceptance: every snapshot / chain turn is a row
        if rows >= 40:
            break
        kept.append(u)
        rows += 4 if u.chain is not None else len(u.snaps)
    kinds = {u.kind for u in kept}
    assert any(k.startswith("chain:") for k in kinds)
    assert "pair:memory" in kinds and "pair:personality" in kinds and "pair:routine" in kinds
    assert {"game:crime", "game:brawl", "game:armed"} <= kinds
    assert any(k.startswith("routine:") for k in kinds) and "single" in kinds

    # resume: a second pass over the same order skips everything already written and never re-emits it
    written = {s.snapshot_id for u in kept for s in u.snaps}
    rest = [u for u in order if u.chain is not None or not all(s.snapshot_id in written for s in u.snaps)]
    assert not ({s.snapshot_id for u in rest for s in u.snaps} & written)

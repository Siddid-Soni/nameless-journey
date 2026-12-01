"""WP2.5: multi-world canons, named dossiers & ties, canon-aware contrastive System-2 data, viz, run_bench."""
from __future__ import annotations

import dataclasses
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from npc_bench.canon_pack import (
    SALTMERE,
    TRAIN_WORLDS,
    WORLDS,
    CanonBinding,
    apply_canon_cast,
    approx_tokens,
    assign_canon_cast,
    forbidden_terms_for,
    name_registry,
    render_faction_block,
    render_world_block,
)
from npc_bench.human_priors import HumanPriorSystem1
from npc_bench.interfaces import System1Observation, contains_world_state
from npc_bench.obs_encoder import EgocentricObsEncoder
from npc_bench.reference_agents import ReferenceSystem1, ReferenceSystem2
from npc_bench.s2_data_pipeline import (
    MockTeacher,
    canon_anachronisms,
    contrastive_collapse,
    generic_cardboard,
    parse_sample,
    run_pipeline,
    sample_snapshots,
    validate_s2_sample,
)
from npc_bench.scenarios import ALL_SCENARIOS, MarketPanic25NPCs, NamedTieCrisis, profile
from npc_bench.scheduler import KVPrefixFormatter, TickHarness
from npc_bench.types import Archetype, HabitSpec, PersonaVector, TRAIT_NAMES
from npc_bench.viz import ReplayRecorder, export_replay_html, render_replay_html
from npc_bench.world import World


def _cand(aff: Any, say: str | None, mode: str = "speak", reasoning: str = "watching", **stance: float) -> str:
    st = {"fear": 0.1, "trust": 0.5, "urgency": 0.3, "aggression": 0.1}
    st.update(stance)
    return json.dumps({"reasoning": reasoning, "mode": mode, "intent": aff.action_type, "stance": st,
                       "target_id": aff.target_id, "say": say})


def _speakable(s: Any) -> Any:
    return next(a for a in s.affordances if a.speech_allowed)


# ==========================================================================
# 1. canon definitions
# ==========================================================================
@pytest.mark.parametrize("world_id", list(WORLDS))
def test_world_canon_definitions_are_complete(world_id: str) -> None:
    w = WORLDS[world_id]
    assert len(w.roster) >= 20 and len({c.card_id for c in w.roster}) == len(w.roster)
    assert len({c.name for c in w.roster}) == len(w.roster)
    assert 3 <= len(w.setting_summary.split(". ")) + 1 <= 6
    assert len(w.local_taboos_or_laws) == 3 and 3 <= len(w.public_facts) <= 4
    assert w.active_tension and w.forbidden_out_of_canon_terms
    assert set(w.factions) == {Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN}
    for f in w.factions.values():
        assert f.faction_name and f.public_duty and f.attitude_toward_strangers and f.rival_faction and f.jargon_terms
    ids = {c.card_id for c in w.roster}
    for c in w.roster:
        assert 2 <= len(c.voice_rules) <= 3 and all(r.strip() for r in c.voice_rules)
        assert c.personal_stake.strip() and c.role_title and c.polarity in (-1, 1)
        for name in TRAIT_NAMES:
            assert 0.0 <= getattr(c.persona, name) <= 1.0
        assert 1 <= len(c.ties) <= 3
        for t in c.ties:
            assert t.target_card_id in ids and t.target_card_id != c.card_id
            assert -1.0 <= t.trust <= 1.0 and 0.0 <= t.fear <= 1.0 and 0.0 <= t.grudge <= 1.0 and t.note
    # enough of every archetype to cast the full 25-NPC Scenario-6 market without duplicates
    assert len(w.cards_of(Archetype.GUARD)) >= 5 and len(w.cards_of(Archetype.MERCHANT)) >= 6
    assert len(w.cards_of(Archetype.CIVILIAN)) >= 14


def test_four_train_worlds_and_names_unique_across_worlds() -> None:
    assert set(TRAIT_NAMES) == {"bravery", "irritability", "curiosity", "caution", "loyalty"}
    assert set(TRAIN_WORLDS) == {"saltmere_wharf", "sector9_relay", "redrock_basin", "ring4_quarantine",
                                 "bayview_promenade"}          # WP2.6 5th train world
    assert sum(len(WORLDS[w].roster) for w in TRAIN_WORLDS) >= 80
    firsts = [c.first_name for w in WORLDS.values() for c in w.roster]
    assert len(firsts) == len(set(firsts))


def test_forbidden_terms_capture_cross_world_anachronisms() -> None:
    sw = forbidden_terms_for("saltmere_wharf")
    assert "neuro chip" in sw and "bio tag" in sw and "curfew bell" not in sw and "harbor guild" not in sw
    r4 = forbidden_terms_for("ring4_quarantine")
    assert "harbor guild" in r4 and "bio tag" not in r4
    s9 = forbidden_terms_for("sector9_relay")
    assert "neuro chip" not in s9 and "blasting caps" in s9


def test_prompt_block_token_budgets() -> None:
    for w in WORLDS.values():
        assert 180 <= approx_tokens(render_world_block(w)) <= 340, w.world_id
        for f in w.factions.values():
            assert 40 <= approx_tokens(render_faction_block(f)) <= 130


# ==========================================================================
# 2. KV prefix invariance with full canon
# ==========================================================================
@pytest.fixture(scope="module", params=list(TRAIN_WORLDS))
def canon_market(request: pytest.FixtureRequest) -> tuple[MarketPanic25NPCs, TickHarness]:
    sc = MarketPanic25NPCs(world_id=request.param)
    h = sc.setup()
    h.run(75)          # past the theft: public beats exist in SCENE_STATE_DELTA
    return sc, h


def test_kv_prefix_hashes_identical_across_25_npcs_with_canon(canon_market) -> None:
    sc, h = canon_market
    assert len(h.agents) == 25 and h.canon is not None
    cards = [h.canon.card(n) for n in h.agents]
    assert len({c.card_id for c in cards}) == 25          # zero duplicate cards
    blocks = {nid: h.format_blocks(a) for nid, a in h.agents.items()}
    fmt = KVPrefixFormatter
    assert len({fmt.block_hash(b.L0_global) for b in blocks.values()}) == 1
    assert len({fmt.block_hash(b.L1_shared_scene) for b in blocks.values()}) == 1
    for arch in (Archetype.GUARD, Archetype.MERCHANT, Archetype.CIVILIAN):
        l2 = {fmt.block_hash(blocks[n].L2_archetype) for n, a in h.agents.items() if a.archetype is arch}
        assert len(l2) == 1
    assert len({fmt.block_hash(b.L3_private_tail) for b in blocks.values()}) == 25
    any_block = next(iter(blocks.values()))
    assert "[WORLD_CANON_IMMUTABLE" in any_block.L1_shared_scene and "[FACTION_CANON" in any_block.L2_archetype
    # names, stakes and coordinates never appear above L3
    for nid, b in blocks.items():
        card = h.canon.card(nid)
        prefix = b.L0_global + b.L1_shared_scene + b.L2_archetype
        assert card.name not in prefix and card.personal_stake not in prefix and nid not in prefix
        assert card.name in b.L3_private_tail and card.personal_stake in b.L3_private_tail
    # the harness' own per-tick audit agrees
    assert h.kv_audit.l0_l1_match_rate == 1.0 and h.kv_audit.l2_match_rate == 1.0
    assert h.kv_audit.leak_violations == 0


def test_l3_lists_only_co_present_ties(canon_market) -> None:
    _sc, h = canon_market
    for nid, a in h.agents.items():
        l3 = h.format_blocks(a).L3_private_tail
        line = next(x for x in l3.splitlines() if x.startswith("ties here:"))
        card = h.canon.card(nid)
        present = {p.card.card_id for p in h.canon.present_ties(nid)}
        for t in card.ties:
            partner = WORLDS[h.canon.world_id].card(t.target_card_id)
            assert (partner.name in line) == (t.target_card_id in present)


def test_no_canon_keeps_legacy_prompt_blocks_byte_identical() -> None:
    a = ALL_SCENARIOS[0]()
    h = a.setup()
    h.run(10)
    b = h.format_blocks(h.agents["guard"])
    assert b.L1_shared_scene.startswith("[L1_SHARED_SCENE]\nscene: gatehouse_yard\n")
    assert "WORLD_CANON" not in b.L1_shared_scene and "FACTION_CANON" not in b.L2_archetype
    assert b.L3_private_tail.startswith("[L3_PRIVATE_TAIL]\n{")
    legacy = KVPrefixFormatter().format(h.scene_context(), Archetype.GUARD, h._private_tail(h.agents["guard"], 10))
    assert legacy == b


# ==========================================================================
# 3. casting + numeric seeding
# ==========================================================================
def test_assign_canon_cast_is_deterministic_and_mints_variants() -> None:
    specs = [(f"civilian_{i:02d}", Archetype.CIVILIAN) for i in range(18)] + [("guard_0", Archetype.GUARD)]
    a = assign_canon_cast("saltmere_wharf", specs, np.random.default_rng(3))
    b = assign_canon_cast("saltmere_wharf", specs, np.random.default_rng(3))
    assert {k: v.card_id for k, v in a.cards.items()} == {k: v.card_id for k, v in b.cards.items()}
    variants = [c for c in a.cards.values() if c.variant_of]
    assert len(variants) == 4 and all(not c.ties and c.name in SALTMERE.spare_names for c in variants)
    assert len({c.name for c in a.cards.values()}) == len(a.cards)
    r1 = assign_canon_cast("random", specs, np.random.default_rng(1))
    assert r1.world_id in TRAIN_WORLDS


def _pair_run(partner_card: str) -> tuple[TickHarness, list[float]]:
    w = World(21, scene_id="pair")
    h = TickHarness(w, HumanPriorSystem1(5), ReferenceSystem2(6), seed=21)
    h.add_npc(profile("civilian_1", Archetype.CIVILIAN, (8.5, 10.0), 0.0,
                      habits=[HabitSpec("wander", 0.5, (8.5, 10.0), None, 2.5)]))
    h.add_npc(profile("civilian_2", Archetype.CIVILIAN, (11.0, 10.0), math.pi,
                      habits=[HabitSpec("rest", 0.7, (11.0, 10.0), math.pi)]))
    w.add_body("player", Archetype.PLAYER, (1.0, 1.0), 0.0, scripted=True)
    binding = assign_canon_cast("saltmere_wharf", [], np.random.default_rng(0),
                                fixed={"civilian_1": "sw_c_una", "civilian_2": partner_card})
    apply_canon_cast(h, binding)
    h.finalize()
    d = []
    for _ in range(600):
        h.step()
        d.append(w.distance("civilian_1", "civilian_2"))
    return h, d


def test_opposing_cards_seed_numeric_memory_and_persona_and_change_spacing() -> None:
    h_ally, d_ally = _pair_run("sw_c_fiach")    # Una -> Fiach: kin (trust 0.9)
    h_rival, d_rival = _pair_run("sw_c_magda")  # Una -> Magda: rival (grudge 0.4)
    m_ally = h_ally.agents["civilian_1"].memory.modifiers("civilian_2")
    m_rival = h_rival.agents["civilian_1"].memory.modifiers("civilian_2")
    assert m_ally.trust > 0.8 and m_rival.grudge >= 0.39 and m_rival.trust < 0
    assert m_rival.preferred_buffer_dist > m_ally.preferred_buffer_dist + 0.5
    assert h_ally.agents["civilian_2"].profile.persona != h_rival.agents["civilian_2"].profile.persona
    assert np.mean(d_rival[200:]) > np.mean(d_ally[200:]) + 0.3
    assert min(d_rival[200:]) > min(d_ally[200:])


def _strings(obj: Any, depth: int = 0, seen: set[int] | None = None) -> list[str]:
    seen = seen if seen is not None else set()
    if isinstance(obj, str):
        return [obj]
    if depth > 6 or id(obj) in seen or isinstance(obj, (int, float, bool, type(None))):
        return []
    seen.add(id(obj))
    out: list[str] = []
    if isinstance(obj, dict) or hasattr(obj, "items") and callable(obj.items):
        for k, v in obj.items():
            out += _strings(k, depth + 1, seen) + _strings(v, depth + 1, seen)
    elif isinstance(obj, (list, tuple, set, frozenset)):
        for v in obj:
            out += _strings(v, depth + 1, seen)
    elif dataclasses.is_dataclass(obj):
        for f in dataclasses.fields(obj):
            out += _strings(getattr(obj, f.name), depth + 1, seen)
    return out


def test_system1_never_receives_lore_text(canon_market) -> None:
    _sc, h = canon_market
    texts = []
    for nid in h.agents:
        card = h.canon.card(nid)
        texts += [card.name, card.personal_stake, card.role_title, *card.voice_rules]
    for a in h.agents.values():
        obs = h._s1_observation(a, h.world.tick)
        assert isinstance(obs, System1Observation) and not contains_world_state(obs)
        blob = "\n".join(_strings(dataclasses.replace(obs, spatial=None)))
        assert not any(t in blob for t in texts)


# ==========================================================================
# 4. epistemic wall
# ==========================================================================
def _wall_run(with_ties: bool) -> tuple[np.ndarray, TickHarness]:
    w = World(17, scene_id="tie_wall")
    w.add_obstacle("long_wall", 9.6, 0.5, 10.0, 19.5)
    enc_rows: list[np.ndarray] = []
    h = TickHarness(w, ReferenceSystem1(4), ReferenceSystem2(5), seed=17)
    h.add_npc(profile("guard_1", Archetype.GUARD, (5.0, 10.0), math.pi,
                      habits=[HabitSpec("stand_guard", 0.8, (5.0, 10.0), math.pi)]))
    h.add_npc(profile("civilian_2", Archetype.CIVILIAN, (16.0, 6.0), 0.0,
                      habits=[HabitSpec("rest", 0.7, (16.0, 6.0), 0.0)]))
    w.add_body("player", Archetype.PLAYER, (3.0, 10.0), 0.0, scripted=True)
    binding = assign_canon_cast("saltmere_wharf", [], np.random.default_rng(0),
                                fixed={"guard_1": "sw_g_ysolde", "civilian_2": "sw_c_teodric"})
    if not with_ties:
        binding = CanonBinding(binding.world, {k: dataclasses.replace(v, ties=()) for k, v in binding.cards.items()})
    apply_canon_cast(h, binding)
    h.finalize()
    enc = EgocentricObsEncoder()
    for _ in range(90):
        h.step()
        enc_rows.append(enc.encode(h._s1_observation(h.agents["guard_1"], h.world.tick)).obs)
    return np.stack(enc_rows), h


def test_named_ties_never_reveal_hidden_partner_location() -> None:
    obs_tie, h = _wall_run(True)
    obs_none, _ = _wall_run(False)
    g = h.agents["guard_1"]
    assert h.canon.present_ties("guard_1")[0].npc_id == "civilian_2"     # Ysolde's brother is in the scene...
    assert not g.beliefs.knows_about("civilian_2")                          # ...but she has never perceived him
    assert "civilian_2" not in g.view.entities and "civilian_2" not in g.view.lkps
    assert np.array_equal(obs_tie, obs_none)                                # ties add no S1 signal while unseen
    l3 = h.format_blocks(g).L3_private_tail
    assert "Teodric Marr = civilian_2" in l3
    pos = h.world.bodies["civilian_2"].pos
    assert f"{pos[0]:.2f}" not in l3 and f"{round(pos[0], 2)}" not in l3.split("ties here:")[1]
    private = KVPrefixFormatter.parse_private_tail(l3)
    assert all(v["id"] != "civilian_2" for v in private["visible"])


def test_tie_attack_only_registers_when_perceived() -> None:
    seen = NamedTieCrisis(world_id="saltmere_wharf", variant="ally").run()
    assert seen.passed and seen.metrics["tie_events"] >= 1 and seen.metrics["grudge_to_attacker"] >= 0.4
    rival = NamedTieCrisis(world_id="saltmere_wharf", variant="rival").run()
    assert rival.passed and rival.metrics["grudge_to_attacker"] < 0.4

    class Blind(NamedTieCrisis):
        def build(self) -> TickHarness:
            h = super().build()
            obs_id = self.ctx["observer"]
            h.world.bodies[obs_id].facing = math.pi        # looking away, far wall: cannot see the attacker
            return h

    sc = Blind(world_id="saltmere_wharf", variant="ally")
    h = sc.setup()
    obs = h.agents[sc.ctx["observer"]]
    obs.profile = dataclasses.replace(obs.profile, habits=(HabitSpec("stand_guard", 0.95, obs.profile.home_pos,
                                                                     math.pi),))
    h.world.bodies[sc.ctx["observer"]].fov_deg = 60.0
    h.run(sc.duration_ticks)
    assert h.world.attack_log, "the attack on the partner did happen"
    assert not obs.memory.tie_events          # heard a thud, never saw who hit whom: no named-tie knowledge
    assert obs.memory.relationship("hostile").grudge < 0.4

    # unit level: the world strips attacker/target from attack sounds whose source is unseen
    from npc_bench.mind_state import BehavioralMemoryGraph, PrivateBeliefStore, SceneBarkLedger
    from npc_bench.types import PerceptEvent, SensoryChannel
    mem = BehavioralMemoryGraph("me", np.random.default_rng(0), SceneBarkLedger())
    mem.seed_tie("pal", "ally", 0.8, 0.0, 0.0)
    view = PrivateBeliefStore("me", Archetype.CIVILIAN, np.random.default_rng(0)).view(5)
    unseen = PerceptEvent(5, SensoryChannel.AUDIO_LOUD, None, (1.0, 1.0), 1.0, {"kind": "attack", "distance": 3.0})
    mem.observe([unseen], view, 5)
    assert not mem.tie_events
    seen_p = PerceptEvent(6, SensoryChannel.AUDIO_LOUD, "thug", (1.0, 1.0), 1.0,
                          {"kind": "attack", "attacker": "thug", "target": "pal", "distance": 3.0})
    mem.observe([seen_p], view, 6)
    assert mem.tie_events and mem.tie_events[0]["tie"] == "ally" and mem.relationship("thug").grudge >= 0.5


# ==========================================================================
# 5. System-2 canon checks
# ==========================================================================
@pytest.fixture(scope="module")
def canon_snaps():
    return sample_snapshots(per_regime=2, seed=0, regimes=["deception_persuasion", "named_tie_crisis",
                                                          "busy_npc_bark_discipline"],
                            worlds=["saltmere_wharf", "sector9_relay"], contrastive_rate=0.5)


def test_canon_snapshots_carry_world_and_card(canon_snaps) -> None:
    assert len(canon_snaps) >= 6
    for s in canon_snaps:
        assert s.canon is not None and s.canon.world_id in ("saltmere_wharf", "sector9_relay")
        assert "[CHARACTER " in s.prompt.L3_private_tail and s.canon.name in s.prompt.L3_private_tail
        assert s.prompt.L0_global.startswith("[L0_GLOBAL npc-bench/wp25-teacher]")
        assert "aggression" in s.prompt.L0_global and "C6 within_earshot" in s.prompt.L0_global


def test_rejects_canon_anachronisms(canon_snaps) -> None:
    s = next(x for x in canon_snaps if x.canon.world_id == "saltmere_wharf" and not x.interrupt)
    aff = _speakable(s)
    for line in ("Show me your neuro-chip.", "Badge scan, now.", "Kwame sent me."):
        r = validate_s2_sample(_cand(aff, line), s, replay=False)
        assert r.reason == "canon_anachronism", (line, r)
    r = validate_s2_sample(_cand(aff, "Captain Brexley wants a word."), s, replay=False)
    assert r.reason == "canon_anachronism" and "invented name" in r.detail
    r = validate_s2_sample(_cand(aff, None, mode="silent", reasoning="the drone saw it"), s, replay=False)
    assert r.reason == "canon_anachronism"
    own = s.canon.name.split()[0]
    assert not canon_anachronisms(f"{own} says no. Mind the curfew bell.", s.canon)


def test_rejects_generic_cardboard_voice(canon_snaps) -> None:
    s = next(x for x in canon_snaps if (x.canon.stake_active or x.tick_kind == "negotiation") and not x.interrupt)
    aff = _speakable(s)
    for line in ("Morning.", "Hello there.", "Stay back!"):
        r = validate_s2_sample(_cand(aff, line), s, replay=False)
        assert r.reason == "generic_cardboard_voice", (line, r)
    assert generic_cardboard("Please remain calm. For your safety, step back.", s) is not None
    assert generic_cardboard("Not on my quay. Back to the ration line.", s) is None


def test_contrastive_collapse_check_and_pipeline_rejection() -> None:
    a = {"intent": "warn", "mode": "speak", "say": "Back off. Now.", "stance": {"fear": .1, "trust": .3, "urgency": .6,
                                                                                 "aggression": .5}}
    b = dict(a, say="Back off, now!")
    assert contrastive_collapse(a, b)[0]
    assert not contrastive_collapse(a, dict(b, intent="hold_position"))[0]
    assert not contrastive_collapse(a, dict(b, say="Quick, then. I saw nothing."))[0]
    assert not contrastive_collapse(a, dict(b, stance=dict(a["stance"], trust=0.8)))[0]
    res = run_pipeline(MockTeacher(0, collapse_rate=1.0), per_regime=1, candidates=4, seed=0,
                       regimes=["deception_persuasion"], worlds=["sector9_relay"], contrastive_rate=1.0, replay=False)
    assert res.report["personality_pairs"] == 1 and res.report["personality_pairs_collapsed"] == 1
    assert any(r["reason"] == "contrastive_collapse" for r in res.rejections)
    ok = run_pipeline(MockTeacher(0), per_regime=1, candidates=4, seed=0, regimes=["deception_persuasion"],
                      worlds=["sector9_relay"], contrastive_rate=1.0, replay=False)
    assert ok.report["personality_pairs_collapsed"] == 0
    pair = [r for r in ok.rows if r.get("pair_kind") == "personality"]
    assert len(pair) == 2 and pair[0]["contrastive_group_id"] == pair[1]["contrastive_group_id"]
    assert pair[0]["polarity"] == -pair[1]["polarity"] and pair[0]["card_id"] != pair[1]["card_id"]


def test_personality_twin_holds_frame_and_swaps_only_card(canon_snaps) -> None:
    groups: dict[str, list] = {}
    for s in canon_snaps:
        if s.pair_kind == "personality":
            groups.setdefault(s.contrastive_group_id, []).append(s)
    assert groups
    for a, b in (g for g in groups.values() if len(g) == 2):
        assert a.prompt.L0_global == b.prompt.L0_global and a.prompt.L1_shared_scene == b.prompt.L1_shared_scene
        assert a.prompt.L2_archetype == b.prompt.L2_archetype and a.prompt.L3_private_tail != b.prompt.L3_private_tail
        assert a.beliefs is b.beliefs and a.affordances == b.affordances and a.replay_state is b.replay_state
        assert a.canon.card_id != b.canon.card_id and a.canon.polarity == -b.canon.polarity
        ja, jb = (KVPrefixFormatter.parse_private_tail(x.prompt.L3_private_tail) for x in (a, b))
        for k in set(ja) | set(jb):
            if k not in ("relationships", "tie_events"):
                assert ja.get(k) == jb.get(k), k


def test_split_silence_accounting_and_canon_rows(tmp_path: Path) -> None:
    res = run_pipeline(MockTeacher(1), per_regime=2, candidates=5, seed=1,
                       regimes=["ambush_mid_sentence", "busy_npc_bark_discipline", "market_panic_25_npcs"],
                       worlds=["redrock_basin", "ring4_quarantine"], contrastive_rate=0.25)
    rep = res.report
    rows = res.rows
    vol = [r for r in rows if r["speech_available"]]
    assert rep["voluntary_tier0_rows"] == len(vol) and rep["forced_or_unavailable_rows"] == len(rows) - len(vol)
    assert rep["overall_silent_ratio"] == pytest.approx(sum(r["completion"]["mode"] == "silent" for r in rows)
                                                        / len(rows))
    assert rep["voluntary_tier0_silent_ratio"] == pytest.approx(
        sum(r["completion"]["mode"] == "silent" for r in vol) / max(1, len(vol)))
    assert rep["silent_ratio"] == rep["overall_silent_ratio"]
    assert all(r["lod_tier"] == 0 and not r["force_silent"] for r in vol)
    assert rep["voluntary_target"] == [0.30, 0.45]
    snaps = {s.snapshot_id: s for s in res.snapshots}
    for r in rows:
        assert r["world_id"] in ("redrock_basin", "ring4_quarantine") and r["character"] and r["teacher_model"]
        sample, err = parse_sample(r["messages"][-1]["content"])
        assert sample is not None and "aggression" in sample["stance"], err
        assert validate_s2_sample(sample, snaps[r["id"]]).accepted, r["id"]


# ==========================================================================
# 6. viz + run_bench
# ==========================================================================
def test_viz_renders_canon_names_ties_and_world_title(canon_market, tmp_path: Path) -> None:
    sc = MarketPanic25NPCs(world_id="ring4_quarantine")
    rec = ReplayRecorder("canon market")
    sc.run(attach=rec.attach)
    trace = rec.to_trace(sc.harness)
    assert trace["meta"]["world"]["title"] == WORLDS["ring4_quarantine"].title
    named = [e for e in trace["entities"] if e["npc"]]
    assert all(e.get("name") and e.get("tag") for e in named)
    assert trace["ties"] and {t["kind"] for t in trace["ties"]} <= {"ally", "rival"}
    html = export_replay_html(trace, tmp_path / "canon.html").read_text(encoding="utf-8")
    assert 'id="tTies"' in html and "named ties" in html and "ally tie" in html and "rival tie" in html
    low = html.lower()
    assert "http://" not in low and "https://" not in low and "src=" not in low and "<link" not in low
    m = re.search(r'<script id="trace" type="application/json">(.*?)</script>', html, re.S)
    data = json.loads(m.group(1))
    assert data["entities"][0].get("name") and data["meta"]["world"]["id"] == "ring4_quarantine"
    legacy = render_replay_html({k: v for k, v in trace.items() if k != "ties"})
    assert '"ties":[]' in legacy


def test_run_bench_world_flag_exports_canon_replays(tmp_path: Path) -> None:
    import run_bench

    code = run_bench.main(["--no-stress", "--replay", "--world", "saltmere_wharf", "--replay-dir",
                           str(tmp_path / "rp"), "--output", str(tmp_path / "score.json")])
    assert code == 0
    files = sorted(p.name for p in (tmp_path / "rp").glob("*.html"))
    assert len(files) == 9 and all(f.endswith("__saltmere_wharf.html") for f in files)   # WP2.6: + Scenario 8
    report = json.loads((tmp_path / "score.json").read_text())
    assert report["all_passed"] and report["canon"]["world"] == "saltmere_wharf"
    assert len(report["canon"]["scenarios"]) == 7
    html = (tmp_path / "rp" / files[0]).read_text(encoding="utf-8")
    assert "Saltmere Wharf - Grain Curfew" in html


def test_registry_covers_every_roster_name() -> None:
    reg = name_registry()
    for w in WORLDS.values():
        for c in w.roster:
            assert reg[c.name] == w.world_id and reg[c.first_name] == w.world_id


def test_persona_vector_traits_seeded_from_card(canon_market) -> None:
    _sc, h = canon_market
    for nid, a in h.agents.items():
        assert a.profile.persona == h.canon.card(nid).persona
        assert isinstance(a.profile.persona, PersonaVector)

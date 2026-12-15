"""Focused unit tests for live multi-turn chat harness fixes (open_play + play_npc)."""
from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

from npc_bench.open_play import OpenDialogueSession
from npc_bench.s2_data_pipeline import DecisionSnapshot, MockTeacher, new_teacher_stats
from npc_bench.s2_local_brain import LocalSystem2Brain
from npc_bench.scheduler import KVPrefixFormatter

ROOT = Path(__file__).resolve().parents[1]


def _load_play_npc():
    spec = importlib.util.spec_from_file_location("_test_play_npc_mod", ROOT / "scripts" / "play_npc.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _make_valid_json(snap: DecisionSnapshot, say: str, reasoning: str = "I answer them plainly.") -> str:
    aff = next(
        (a for a in snap.affordances if a.speech_allowed and a.action_type in ("converse", "greet", "hold_position")),
        next((a for a in snap.affordances if a.speech_allowed), snap.affordances[0]),
    )
    return json.dumps({
        "reasoning": reasoning,
        "mode": "speak",
        "intent": aff.action_type,
        "stance": {"fear": 0.1, "trust": 0.45, "urgency": 0.15, "aggression": 0.1},
        "target_id": aff.target_id,
        "game_action": {"cmd": "none", "target": "", "value": 0.0},
        "say": say,
    })


def test_recent_dialogue_strictly_in_l3_and_prefix_hash_stable():
    """Rolling dialogue history must live strictly in L3, keeping L0+L1(+L2) prefix hashes identical."""
    sess = OpenDialogueSession("ashfall_waystation", seed=0, card_id="af_m_sabeth", archetype="live")
    teacher = MockTeacher(seed=0)

    r0 = sess.teacher_turn(teacher, "who are you", "none", candidates=3, replay=False)
    assert r0.snapshot is not None and r0.accepted is not None
    p0 = r0.snapshot.prompt
    assert "recent_dialogue:" not in p0.L3_private_tail
    h0_l0l1 = KVPrefixFormatter.block_hash(p0.L0_global + p0.L1_shared_scene)
    h0_l2 = KVPrefixFormatter.block_hash(p0.L2_archetype)

    r1 = sess.teacher_turn(teacher, "how much is it", "none", candidates=3, replay=False)
    assert r1.snapshot is not None and r1.accepted is not None
    p1 = r1.snapshot.prompt
    assert KVPrefixFormatter.block_hash(p1.L0_global + p1.L1_shared_scene) == h0_l0l1
    assert KVPrefixFormatter.block_hash(p1.L2_archetype) == h0_l2
    assert "recent_dialogue:" not in p1.L0_global
    assert "recent_dialogue:" not in p1.L1_shared_scene
    assert "recent_dialogue:" not in p1.L2_archetype
    assert "recent_dialogue:" in p1.L3_private_tail
    assert 'Them: "who are you" -> Me:' in p1.L3_private_tail
    # L3 JSON state line must remain intact and parseable at the tail.
    parsed = KVPrefixFormatter.parse_private_tail(p1.L3_private_tail)
    assert "heard" in parsed and "affordances" in parsed


def test_patience_and_session_familiarity_update_across_turns():
    """Multi-turn play must update session familiarity in player_memory and drain patience on friction."""
    sess = OpenDialogueSession("ashfall_waystation", seed=0, card_id="af_m_sabeth", archetype="live")
    teacher = MockTeacher(seed=1)

    assert sess.player_memory() == []
    r0 = sess.teacher_turn(teacher, "who are you", "none", candidates=3, replay=False)
    assert r0.accepted is not None
    assert r0.meters_after["patience"] == 1.0
    assert any("talked 1 turn" in m for m in sess.player_memory())

    # Terse refusal/stalling should drain patience
    r1 = sess.teacher_turn(teacher, "no", "none", candidates=3, replay=False)
    assert r1.meters_after["patience"] < 1.0
    assert any("talked 2 turns" in m for m in sess.player_memory())
    # Session familiarity replaces in-place instead of duplicating entries
    assert sum("met earlier this scene" in m for m in sess.player_memory()) == 1

    # Repeating an earlier question drains patience further
    p_before_repeat = r1.meters_after["patience"]
    r2 = sess.teacher_turn(teacher, "who are you", "none", candidates=3, replay=False)
    assert r2.meters_after["patience"] < p_before_repeat
    assert any("talked 3 turns" in m for m in sess.player_memory())

    # Personal prying also drains patience
    p_before_personal = r2.meters_after["patience"]
    r3 = sess.teacher_turn(teacher, "how old are you", "none", candidates=3, replay=False)
    assert r3.meters_after["patience"] < p_before_personal
    assert any("talked 4 turns" in m for m in sess.player_memory())


def test_play_npc_retry_recovers_from_scene_dedup_and_discards_hint():
    """Check #5 scene_dedup triggers an L3-only retry with bumped temperature and discards [RETRY_NOTE] afterwards."""
    play = _load_play_npc()
    sess = OpenDialogueSession("ashfall_waystation", seed=0, card_id="af_m_sabeth", archetype="live")

    class _StubBrain:
        def __init__(self) -> None:
            self.temperature = 0.65

    class _DedupStubTeacher:
        name = "dedup-stub"
        model = "stub"

        def __init__(self) -> None:
            self.brain = _StubBrain()
            self.stats = new_teacher_stats()
            self.calls: list[tuple[float, str, str]] = []
            self._count = 0

        def generate(self, snap: DecisionSnapshot, n: int) -> list[str]:
            self._count += 1
            prefix_hash = KVPrefixFormatter.block_hash(snap.prompt.L0_global + snap.prompt.L1_shared_scene)
            self.calls.append((float(self.brain.temperature), snap.prompt.L3_private_tail, prefix_hash))
            if self._count in (1, 2):
                # Turn 1 commits this line; Turn 2 attempt 1 repeats it verbatim -> Check #5 scene_dedup!
                return [_make_valid_json(snap, "I run the mule barn at the ridge gate.")]
            if self._count == 3:
                # Turn 2 retry 1 answers freshly -> passes #1-#12!
                return [_make_valid_json(snap, "Pack beasts that haul flour up the pass.")]
            return [_make_valid_json(snap, "Two silver if you need one led out.")]

    teacher = _DedupStubTeacher()
    r0 = play.run_live_turn(sess, teacher, "who are you", replay=False, max_retries=2, base_temperature=0.65)
    assert r0.strict_passed and r0.attempts == 1

    r1 = play.run_live_turn(sess, teacher, "what is a mule", replay=False, max_retries=2, base_temperature=0.65)
    assert r1.strict_passed and not r1.soft_fallback
    assert r1.attempts == 2
    assert r1.accepted is not None and r1.accepted.sample is not None
    assert r1.accepted.sample["say"] == "Pack beasts that haul flour up the pass."
    # Verify retry bumped temperature by +0.15, added [RETRY_NOTE strictly in L3, and preserved L0+L1 hash
    t_att1, l3_att1, h_att1 = teacher.calls[1]
    t_att2, l3_att2, h_att2 = teacher.calls[2]
    assert abs(t_att1 - 0.65) < 1e-6
    assert abs(t_att2 - 0.80) < 1e-6
    assert "[RETRY_NOTE:" not in l3_att1
    assert "[RETRY_NOTE:" in l3_att2
    assert h_att1 == h_att2 == teacher.calls[0][2]

    # Turn 3 must NOT carry the discarded [RETRY_NOTE] from Turn 2
    r2 = play.run_live_turn(sess, teacher, "how much is it", replay=False, max_retries=2, base_temperature=0.65)
    assert r2.strict_passed and r2.attempts == 1
    assert "[RETRY_NOTE:" not in teacher.calls[3][1]


def test_play_npc_soft_dedup_fallback_avoids_dead_rejected_turn():
    """If all 3 attempts fail only soft dedup, keep the conversation moving while flagging soft_fallback."""
    play = _load_play_npc()
    sess = OpenDialogueSession("ashfall_waystation", seed=0, card_id="af_m_sabeth", archetype="live")

    class _AlwaysSameTeacher:
        name = "same-stub"
        model = "stub"

        def __init__(self) -> None:
            self.stats = new_teacher_stats()

        def generate(self, snap: DecisionSnapshot, n: int) -> list[str]:
            return [_make_valid_json(snap, "I keep the pack mules ready at the gate.")]

    teacher = _AlwaysSameTeacher()
    r0 = play.run_live_turn(sess, teacher, "who are you", replay=False, max_retries=2, base_temperature=0.65)
    assert r0.strict_passed and r0.attempts == 1

    r1 = play.run_live_turn(sess, teacher, "no", replay=False, max_retries=2, base_temperature=0.65)
    assert r1.attempts == 3
    assert r1.accepted is not None          # never drops to a dead [REJECTED] turn
    assert r1.soft_fallback is True
    assert r1.strict_passed is False        # strict #1-#12 pass metric remains honest


def test_local_brain_deterministic_defaults_preserved():
    """Guardrail: deterministic eval defaults (T=0.0, rep_pen=1.0) must remain unchanged in LocalSystem2Brain."""
    b = LocalSystem2Brain("dummy-model", backend="hf")
    assert b.temperature == 0.0
    assert b.top_p == 0.9
    assert b.repetition_penalty == 1.0

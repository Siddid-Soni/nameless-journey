"""Tests for canonical WP2.7 RPG & System 1 v3 shared contract and Rust parity fixture."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from npc_bench.obs_encoder import COND_DIM, OBS_DIM
from npc_bench.s1_v3_contract import (
    ACTION_DIM_V3,
    ACTIVITY_KIND_VOCAB,
    BASE_OBS_V3_DIM,
    COND_OFFSET_IN_OBS,
    COND_V3_DIM,
    COND_V3_LAYOUT,
    CONTRACT_VERSION,
    L3_RPG_TAIL_LINES,
    OBS_V3_DIM,
    OBS_V3_LAYOUT,
    OFF_ACTIVITY_KIND,
    OFF_CROWD_DENSITY,
    OFF_PLAYER_LOOKING,
    OFF_TARGET_VEC,
    OFF_ZONE_DANGER,
    ONNX_V2_INITIALIZERS,
    ONNX_V3_EXTRA_INITIALIZERS,
    RPG_GAME_ACTION_CMDS,
    S1_V3_ACTIONS,
    S1_V3_GATES,
    verify_parity_fixture,
)
from npc_bench.types import GAME_ACTION_CMDS

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_v2_backwards_compat_preserved() -> None:
    assert OBS_DIM == 111
    assert COND_DIM == 55
    assert len(GAME_ACTION_CMDS) == 23


def test_v3_contract_dimensions_and_vocabs() -> None:
    assert CONTRACT_VERSION == "s1-v3-rpg-1"
    assert OBS_V3_DIM == 125
    assert BASE_OBS_V3_DIM == 56
    assert COND_OFFSET_IN_OBS == 56
    assert COND_V3_DIM == 69
    assert ACTION_DIM_V3 == 20
    assert OBS_V3_DIM - COND_OFFSET_IN_OBS == COND_V3_DIM
    assert len(RPG_GAME_ACTION_CMDS) == 28
    assert len(set(RPG_GAME_ACTION_CMDS)) == 28
    assert len(S1_V3_ACTIONS) == 16
    assert len(set(S1_V3_ACTIONS)) == 16
    assert len(ACTIVITY_KIND_VOCAB) == 5
    assert S1_V3_GATES == ("beta_interrupt", "beta_initiate")
    assert L3_RPG_TAIL_LINES == (
        "player_motion",
        "player_appearance",
        "active_context",
        "recent_action_result",
    )
    assert OBS_V3_LAYOUT["activity_kind"] == slice(OFF_ACTIVITY_KIND, OFF_ACTIVITY_KIND + 5)
    assert COND_V3_LAYOUT["activity_kind"] == slice(55, 60)
    assert COND_V3_LAYOUT["time_of_day"] == slice(67, 69)


def test_contract_json_and_parity_fixture_lock() -> None:
    contract_p = REPO_ROOT / "contracts" / "s1_v3_rpg_contract.json"
    fixture_p = REPO_ROOT / "contracts" / "s1_v3_parity_fixture.json"
    assert contract_p.is_file()
    assert fixture_p.is_file()

    c = json.loads(contract_p.read_text(encoding="utf-8"))
    assert c["contract"] == CONTRACT_VERSION
    assert c["game_action"]["cmds"] == list(RPG_GAME_ACTION_CMDS)
    assert c["kv_prefix"]["l3_feedback_lines"] == list(L3_RPG_TAIL_LINES)
    assert c["s1"]["OBS_DIM_V3"] == OBS_V3_DIM
    assert c["s1"]["COND_DIM_V3"] == COND_V3_DIM
    assert c["s1"]["versions"]["v3"]["action_dim"] == ACTION_DIM_V3
    assert c["s1"]["actions_v3"]["names"] == list(S1_V3_ACTIONS)
    assert c["s1"]["activity_kinds"] == list(ACTIVITY_KIND_VOCAB)
    assert c["s1"]["onnx"]["initializers_v2"] == list(ONNX_V2_INITIALIZERS)
    assert c["s1"]["onnx"]["initializers_v3_extra"] == list(ONNX_V3_EXTRA_INITIALIZERS)

    res = verify_parity_fixture(fixture_p, tol=1e-5)
    assert res["passed"] is True
    assert res["checked"] >= 3
    assert res["max_abs_diff"] < 1e-5

    # Verify semantic highlights in Claude's Rust snapshots
    fix = json.loads(fixture_p.read_text(encoding="utf-8"))
    by_name = {snap["name"]: snap for snap in fix["snapshots"]}
    # Guard evening patrol: player looking at her, patrol activity_kind
    g = np.asarray(by_name["guard_evening_patrol"]["obs_v3"], dtype=np.float32)
    assert g[OFF_PLAYER_LOOKING] == 1.0
    assert g[OFF_ACTIVITY_KIND + ACTIVITY_KIND_VOCAB.index("patrol")] == 1.0
    assert g[OFF_CROWD_DENSITY] > 0.0
    # Civilian stale intent dawn: v2 target_vec valid == 0.0, v3 fallback valid == 1.0
    civ_v2 = np.asarray(by_name["civilian_stale_intent_dawn"]["obs_v2"], dtype=np.float32)
    civ_v3 = np.asarray(by_name["civilian_stale_intent_dawn"]["obs_v3"], dtype=np.float32)
    assert civ_v2[OFF_TARGET_VEC + 3] == 0.0
    assert civ_v3[OFF_TARGET_VEC + 3] == 1.0
    assert civ_v3[OFF_ACTIVITY_KIND + ACTIVITY_KIND_VOCAB.index("sleep")] == 1.0
    assert civ_v3[OFF_ZONE_DANGER] > 0.8

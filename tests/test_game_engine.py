"""Engine + stdio NDJSON bridge tests for SALTMERE: CURFEW BELL (no sockets, no HTTP, no web stack).

* Direct engine tests: physics / navigation / collision / outbound coalescing.
* In-process bridge tests: ``game.backend.bridge.serve`` driven over real OS pipes from a background
  thread, so engine internals (recent_dialogue, beliefs, door locks) can be asserted alongside the wire.
* Subprocess bridge tests: ``python game/backend/bridge.py --backend fast-mock`` spawned exactly the way
  the Bevy client spawns it, exercising the hermetic stdout protocol stream end to end.

Runs in both ``.venv`` and ``.venv-ml``: ``python -m pytest -q tests/test_game_engine.py``.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import select
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Callable, Optional

import pytest

from game.backend.bridge import coalesce_outbound, drain_coalesced, serve
from game.backend.engine import SaltmereGameEngine
from game.backend.navigation import box_signed_distance
from game.backend.world_builder import CAST_ORDER
from npc_bench.interfaces import BaseSystem1Policy
from npc_bench.types import DT, MotorAction

REPO_ROOT = Path(__file__).resolve().parents[1]
BRIDGE_SCRIPT = REPO_ROOT / "game" / "backend" / "bridge.py"


def _run(coro):
    return asyncio.run(coro)


# ======================================================================================================
# NDJSON pipe peer (plays the role of the Bevy client)
# ======================================================================================================
class NdjsonPeer:
    def __init__(self, write_fd: int, read_fd: int) -> None:
        self.write_fd = write_fd
        self.read_fd = read_fd
        self._buf = b""
        self.closed_write = False

    def send(self, msg: dict[str, Any]) -> None:
        data = (json.dumps(msg) + "\n").encode("utf-8")
        while data:
            n = os.write(self.write_fd, data)
            data = data[n:]

    def close_write(self) -> None:
        if not self.closed_write:
            os.close(self.write_fd)
            self.closed_write = True

    def recv(self, timeout: float = 4.0) -> Optional[dict[str, Any]]:
        """Next message, or ``None`` on EOF.  Raises ``TimeoutError`` if nothing arrives in time."""
        deadline = time.monotonic() + timeout
        while b"\n" not in self._buf:
            rem = deadline - time.monotonic()
            if rem <= 0:
                raise TimeoutError("no NDJSON line within timeout")
            r, _, _ = select.select([self.read_fd], [], [], rem)
            if not r:
                continue
            chunk = os.read(self.read_fd, 65536)
            if not chunk:
                if self._buf.strip():
                    raise AssertionError(f"truncated protocol line at EOF: {self._buf[:200]!r}")
                return None
            self._buf += chunk
        line, self._buf = self._buf.split(b"\n", 1)
        return json.loads(line.decode("utf-8"))    # every protocol line MUST be pure JSON

    def recv_until(self, predicate: Callable[[dict[str, Any]], bool], *, timeout: float = 4.0) -> list[dict[str, Any]]:
        seen: list[dict[str, Any]] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.recv(timeout=max(0.05, deadline - time.monotonic()))
            if msg is None:
                break
            seen.append(msg)
            if predicate(msg):
                return seen
        raise AssertionError(f"Timed out waiting for predicate; saw types={[m.get('type') for m in seen[-15:]]}")

    def drain_until_eof(self, timeout: float = 6.0) -> list[dict[str, Any]]:
        out: list[dict[str, Any]] = []
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            msg = self.recv(timeout=max(0.05, deadline - time.monotonic()))
            if msg is None:
                return out
            out.append(msg)
        raise AssertionError("protocol stream did not reach EOF")


def _is_state(m: dict[str, Any]) -> bool:
    return m.get("type") == "state"


# ======================================================================================================
# Fixtures
# ======================================================================================================
@pytest.fixture(scope="module")
def inproc_bridge():
    """``serve()`` on a real engine in a background thread, wired to the test via two OS pipes."""
    engine = SaltmereGameEngine(backend="fast-mock", seed=42)
    cmd_r, cmd_w = os.pipe()        # test -> bridge stdin
    out_r, out_w = os.pipe()        # bridge protocol -> test
    out_file = os.fdopen(out_w, "w", buffering=1, encoding="utf-8")
    result: dict[str, Any] = {}

    def run() -> None:
        async def main() -> None:
            await engine.start()
            try:
                result["reason"] = await serve(engine, in_fd=cmd_r, out=out_file)
            finally:
                await engine.stop()
        try:
            asyncio.run(main())
        except BaseException as exc:  # pragma: no cover - surfaced by the teardown assert
            result["error"] = exc
        finally:
            out_file.close()

    th = threading.Thread(target=run, name="inproc-bridge", daemon=True)
    th.start()
    peer = NdjsonPeer(cmd_w, out_r)
    assert peer.recv(timeout=8.0)["type"] == "world_meta"
    yield {"engine": engine, "peer": peer}

    peer.close_write()                       # EOF -> serve() returns "eof"
    peer.drain_until_eof()
    th.join(timeout=6.0)
    assert not th.is_alive(), "bridge thread did not stop on stdin EOF"
    assert "error" not in result, result.get("error")
    assert result.get("reason") == "eof"
    for fd in (cmd_r, out_r):
        try:
            os.close(fd)
        except OSError:
            pass


def _spawn_bridge(*extra: str) -> tuple[subprocess.Popen, NdjsonPeer]:
    proc = subprocess.Popen(
        [sys.executable, str(BRIDGE_SCRIPT), "--backend", "fast-mock", "--seed", "42", *extra],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        cwd=str(REPO_ROOT),
        bufsize=0,
    )
    assert proc.stdin is not None and proc.stdout is not None
    return proc, NdjsonPeer(proc.stdin.fileno(), proc.stdout.fileno())


def _finish(proc: subprocess.Popen, peer: NdjsonPeer) -> tuple[int, str]:
    proc.stdin.close()                       # the Bevy window closed -> clean EOF
    peer.closed_write = True
    peer.drain_until_eof(timeout=8.0)
    try:
        code = proc.wait(timeout=8.0)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        raise
    err = proc.stderr.read().decode("utf-8", errors="replace") if proc.stderr else ""
    return code, err


@pytest.fixture(scope="module")
def bridge_proc():
    proc, peer = _spawn_bridge("--debug-commands")
    first = peer.recv(timeout=60.0)
    yield {"proc": proc, "peer": peer, "first": first}
    if proc.poll() is None:
        code, err = _finish(proc, peer)
        assert code == 0, err[-2000:]


# ======================================================================================================
# Subprocess stdio NDJSON bridge (exactly how the Bevy client runs the engine)
# ======================================================================================================
def test_bridge_world_meta_colliders_state_timestamps_and_move_seq(bridge_proc) -> None:
    peer: NdjsonPeer = bridge_proc["peer"]
    first = bridge_proc["first"]
    assert first["type"] == "world_meta"
    assert isinstance(first["journal"], list)
    colliders = first["layout"]["colliders"]
    by_id = {c["id"]: c for c in colliders}
    for cid in ("tavern_main", "grain_shed_west", "wenna_stall", "hesk_stall", "crates_mid",
                "harbor_water_west", "shed_gate"):
        assert cid in by_id, cid
    for c in colliders:
        assert set(c) >= {"id", "min_x", "min_y", "max_x", "max_y", "kind", "blocks_movement"}
        assert c["min_x"] < c["max_x"] and c["min_y"] < c["max_y"]
    assert by_id["harbor_water_west"]["kind"] == "water" and by_id["harbor_water_west"]["blocks_movement"]

    # Handshake order: world_meta, then an immediate state frame, then telemetry.
    second = peer.recv()
    assert second["type"] == "state"
    third = peer.recv()
    assert third["type"] == "telemetry"

    peer.send({"type": "move", "dx": 0.0, "dy": 0.0, "sprint": False, "seq": 4242})
    msgs = peer.recv_until(lambda m: _is_state(m) and m["player"].get("seq") == 4242)
    ts: list[float] = []
    ticks: list[int] = []
    for _ in range(8):
        more = peer.recv_until(_is_state)
        ts.append(float(more[-1]["server_ts_ms"]))
        ticks.append(int(more[-1]["tick"]))
    assert all(b > a for a, b in zip(ts, ts[1:])), ts                # strictly monotonic engine clock
    assert all(b >= a for a, b in zip(ticks, ticks[1:])), ticks
    assert msgs[-1]["player"]["seq"] == 4242
    for npc in msgs[-1]["npcs"]:                                    # field names stay backwards-compatible
        assert {"memory_summary", "last_thought", "rel", "lkp", "personal_space_r", "pos", "vel",
                "body_yaw", "head_yaw", "speaking", "speech_text", "lod_tier"} <= set(npc)

    tele = peer.recv_until(lambda m: m.get("type") == "telemetry", timeout=3.0)
    assert tele[-1]["sim_hz"] > 0.0
    assert tele[-1]["backend"] == "fast-mock"


def test_bridge_streams_30hz_state_with_valid_canon_npcs(bridge_proc) -> None:
    peer: NdjsonPeer = bridge_proc["peer"]
    state = peer.recv_until(_is_state)[-1]
    assert state["beat"] in ("calm", "rain", "dusk_curfew", "strike_march")
    assert len(state["npcs"]) == 16
    assert {n["id"] for n in state["npcs"]} == set(CAST_ORDER)
    names = {n["name"] for n in state["npcs"]}
    assert {"Ysolde Marr", "Osric Fenn", "Hesk Aldane", "Brannoc Tull"} <= names
    for npc in state["npcs"]:
        assert 0.0 <= npc["pos"][0] <= 20.0
        assert 0.0 <= npc["pos"][1] <= 20.0
        assert npc["lod_tier"] in (0, 1, 2)

    # Ticks advance at real-time 30 Hz cadence.
    t0, w0 = state["tick"], time.monotonic()
    later = peer.recv_until(lambda m: _is_state(m) and m["tick"] >= t0 + 30, timeout=3.0)[-1]
    rate = (later["tick"] - t0) / (time.monotonic() - w0)
    assert 15.0 <= rate <= 45.0, f"sim rate {rate:.1f} Hz"


def test_bridge_chat_streams_async_speech(bridge_proc) -> None:
    peer: NdjsonPeer = bridge_proc["peer"]
    peer.send({"type": "debug_place", "bodies": {"player": [9.9, 10.3]}})   # right beside Hesk's stall
    peer.send({"type": "chat", "target_npc_id": "sw_m_hesk",
               "text": "Good evening Hesk, got any news from the ration line?"})
    speech = peer.recv_until(lambda m: m.get("type") == "speech" and m.get("npc_id") == "sw_m_hesk")[-1]
    assert speech["name"] == "Hesk Aldane"
    assert isinstance(speech["text"], str) and len(speech["text"]) > 3


@pytest.mark.parametrize("kind,target", [
    ("stare", "sw_c_una"), ("shove", "sw_c_eamon"), ("weapon", "sw_c_aldo"), ("bribe", "sw_g_corwen"),
])
def test_bridge_physical_actions_trigger_interrupt_and_grudge(bridge_proc, kind: str, target: str) -> None:
    peer: NdjsonPeer = bridge_proc["peer"]
    peer.send({"type": "reset_world"})
    peer.recv_until(lambda m: m.get("type") == "world_meta")
    before = peer.recv_until(_is_state)[-1]
    npc0 = next(n for n in before["npcs"] if n["id"] == target)
    tx, ty = npc0["pos"]
    peer.send({"type": "debug_place", "bodies": {"player": [tx + 0.6, ty]}})
    time.sleep(0.1)
    peer.send({"type": "action", "kind": kind, "target_npc_id": target})

    seen = peer.recv_until(lambda m: m.get("type") in ("interrupt", "door_state", "speech")
                           and m.get("npc_id", target) == target, timeout=4.0)
    types = {m.get("type") for m in seen}
    if kind in ("shove", "weapon"):
        assert "interrupt" in types, f"{kind}: expected instant S1 [INTERRUPT], saw {types}"
        if kind == "shove":
            def _alarm(m: dict[str, Any]) -> bool:
                return m.get("type") == "acoustic_ring" and m.get("kind") == "alarm"
            if not any(_alarm(m) for m in seen):
                peer.recv_until(_alarm, timeout=2.0)

    if kind in ("shove", "weapon", "stare"):
        def _hostile(m: dict[str, Any]) -> bool:
            if not _is_state(m):
                return False
            n = next(x for x in m["npcs"] if x["id"] == target)
            r0 = npc0["rel"]
            return n["rel"]["grudge"] > r0["grudge"] or n["rel"]["fear"] > r0["fear"] or n["rel"]["trust"] < r0["trust"]
        peer.recv_until(_hostile, timeout=4.0)


def test_bridge_merchant_trade_and_buy_item(bridge_proc) -> None:
    peer: NdjsonPeer = bridge_proc["peer"]
    peer.send({"type": "reset_world"})
    peer.recv_until(lambda m: m.get("type") == "world_meta")
    state = peer.recv_until(_is_state)[-1]
    wenna = next(n for n in state["npcs"] if n["id"] == "sw_m_wenna")
    wx, wy = wenna["pos"]
    peer.send({"type": "debug_place", "bodies": {"player": [wx + 0.5, wy - 0.6]}})
    time.sleep(0.1)
    peer.send({"type": "chat", "target_npc_id": "sw_m_wenna",
               "text": "I'd like to buy some smoked herring, what are your wares?"})
    trade = peer.recv_until(lambda m: m.get("type") == "trade_open" and m.get("npc_id") == "sw_m_wenna")[-1]
    assert len(trade["wares"]) >= 1
    chosen = trade["wares"][0]
    silver_before = peer.recv_until(_is_state)[-1]["player"]["silver"]
    peer.send({"type": "buy_item", "npc_id": "sw_m_wenna", "item_id": chosen["id"]})
    after = peer.recv_until(lambda m: _is_state(m) and m["player"]["silver"] == silver_before - chosen["price"],
                            timeout=3.0)[-1]
    assert chosen["name"] in after["player"]["inventory"]


def test_bridge_shift_beat_changes_world_beat(bridge_proc) -> None:
    peer: NdjsonPeer = bridge_proc["peer"]
    peer.send({"type": "shift_beat", "beat": "rain"})
    assert peer.recv_until(lambda m: _is_state(m) and m.get("beat") == "rain")[-1]["beat"] == "rain"
    peer.send({"type": "shift_beat", "beat": "dusk_curfew"})
    assert peer.recv_until(lambda m: _is_state(m) and m.get("beat") == "dusk_curfew")[-1]["beat"] == "dusk_curfew"


def test_bridge_ignores_garbage_and_debug_commands_are_opt_in() -> None:
    proc, peer = _spawn_bridge()                     # no --debug-commands
    try:
        assert peer.recv(timeout=60.0)["type"] == "world_meta"
        os.write(peer.write_fd, b"this is not json\n[1,2,3]\n\n")
        peer.send({"type": "debug_place", "bodies": {"player": [1.0, 1.0]}})
        peer.send({"type": "move", "dx": 0.0, "dy": 0.0, "sprint": False, "seq": 7})
        st = peer.recv_until(lambda m: _is_state(m) and m["player"].get("seq") == 7)[-1]
        assert math.dist((st["player"]["x"], st["player"]["y"]), (1.0, 1.0)) > 1.0
        assert proc.poll() is None, "garbage input must never crash the engine"
    finally:
        code, err = _finish(proc, peer)
    assert code == 0, err[-2000:]


def test_bridge_clean_eof_exit_and_hermetic_stdout() -> None:
    proc, peer = _spawn_bridge()
    first = peer.recv(timeout=60.0)
    assert first["type"] == "world_meta"
    peer.recv_until(_is_state)
    t0 = time.monotonic()
    code, err = _finish(proc, peer)                  # every line drained above parsed as pure JSON
    assert code == 0, err[-2000:]
    assert time.monotonic() - t0 < 5.0
    assert "stopping (eof)" in err and "engine stopped" in err
    assert "engine up" in err                        # logs went to stderr, never the protocol stream


def test_bridge_sigterm_stops_cleanly() -> None:
    import signal as _signal

    proc, peer = _spawn_bridge()
    assert peer.recv(timeout=60.0)["type"] == "world_meta"
    proc.send_signal(_signal.SIGTERM)
    peer.drain_until_eof(timeout=8.0)
    assert proc.wait(timeout=8.0) == 0
    err = proc.stderr.read().decode("utf-8", errors="replace")
    assert "stopping (signal)" in err and "engine stopped" in err
    proc.stdin.close()


# ======================================================================================================
# In-process bridge (engine internals asserted alongside the NDJSON wire)
# ======================================================================================================
def test_health_reports_16_canon_saltmere_npcs(inproc_bridge) -> None:
    engine: SaltmereGameEngine = inproc_bridge["engine"]
    peer: NdjsonPeer = inproc_bridge["peer"]
    tele = peer.recv_until(lambda m: m.get("type") == "telemetry" and m.get("sim_hz", 0) > 0, timeout=4.0)[-1]
    assert tele["backend"] == "fast-mock"
    health = engine.health_payload()
    assert health["status"] == "ok"
    assert health["world"] == "saltmere_wharf"
    assert health["npcs"] == 16
    assert health["backend"] == "fast-mock"
    assert isinstance(health["s1_ms"], (int, float))
    assert health["sim_hz"] > 0.0


def test_chat_triggers_async_reply_and_updates_recent_dialogue(inproc_bridge) -> None:
    engine: SaltmereGameEngine = inproc_bridge["engine"]
    peer: NdjsonPeer = inproc_bridge["peer"]
    peer.recv_until(_is_state)
    peer.send({"type": "chat", "target_npc_id": "sw_m_hesk",
               "text": "Good evening Hesk, got any news from the ration line?"})
    speech = peer.recv_until(lambda m: m.get("type") == "speech" and m.get("npc_id") == "sw_m_hesk")[-1]
    assert speech["name"] == "Hesk Aldane"
    assert isinstance(speech["text"], str) and len(speech["text"]) > 3
    hist = engine.s2_worker.recent_dialogue["sw_m_hesk"]          # rolling L3 history recorded the exchange
    assert len(hist) >= 1
    assert "ration line" in hist[-1][0].lower()


def test_shove_triggers_instant_s1_interrupt_and_zero_telepathy_acoustic_ring(inproc_bridge) -> None:
    engine: SaltmereGameEngine = inproc_bridge["engine"]
    peer: NdjsonPeer = inproc_bridge["peer"]
    # Player + Una on the far west shore, Corwen at the far NE corner (~21 m: outside every hearing radius).
    w = engine.built.world
    w.bodies["sw_c_una"].x, w.bodies["sw_c_una"].y = 3.2, 5.2
    w.bodies["player"].x, w.bodies["player"].y = 3.2, 4.5
    w.bodies["sw_g_corwen"].x, w.bodies["sw_g_corwen"].y = 19.2, 18.8
    corwen_before = len(engine.built.harness.agents["sw_g_corwen"].beliefs.view(w.tick).recent_crimes())
    peer.recv_until(_is_state)
    peer.send({"type": "action", "kind": "shove", "target_npc_id": "sw_c_una"})

    got_interrupt = got_ring = False
    deadline = time.monotonic() + 3.0
    while time.monotonic() < deadline and not (got_interrupt and got_ring):
        msg = peer.recv(timeout=1.5)
        assert msg is not None
        if msg.get("type") == "interrupt" and msg.get("npc_id") == "sw_c_una":
            got_interrupt = True
        if msg.get("type") == "acoustic_ring" and msg.get("kind") == "alarm":
            got_ring = True
    assert got_interrupt, "Expected instant S1 crisis-override [INTERRUPT] event on shove"
    assert got_ring, "Expected acoustic alarm ring on shove"

    time.sleep(0.2)
    corwen_after = len(engine.built.harness.agents["sw_g_corwen"].beliefs.view(w.tick).recent_crimes())
    assert corwen_after == corwen_before, "Out-of-earshot NPC must never learn via telepathy"
    una = engine.built.harness.agents["sw_c_una"].memory.relationship("player")
    assert una.grudge > 0.0 or una.fear > 0.0


def test_trade_buy_item_and_unlock_shed_gate(inproc_bridge) -> None:
    engine: SaltmereGameEngine = inproc_bridge["engine"]
    peer: NdjsonPeer = inproc_bridge["peer"]
    peer.send({"type": "reset_world"})                         # clears grudges, silver back to 24
    peer.recv_until(lambda m: m.get("type") == "world_meta")

    w = engine.built.world
    wx, wy = w.bodies["sw_m_wenna"].pos
    w.bodies["player"].x, w.bodies["player"].y = wx + 0.5, wy - 0.6
    time.sleep(0.1)
    peer.send({"type": "chat", "target_npc_id": "sw_m_wenna",
               "text": "I'd like to buy some smoked herring, what are your wares?"})
    trade = peer.recv_until(lambda m: m.get("type") == "trade_open" and m.get("npc_id") == "sw_m_wenna")[-1]
    assert len(trade["wares"]) >= 1
    chosen = trade["wares"][0]
    silver_before = engine.player_silver
    peer.send({"type": "buy_item", "npc_id": "sw_m_wenna", "item_id": chosen["id"]})
    after = peer.recv_until(lambda m: _is_state(m) and m["player"]["silver"] == silver_before - chosen["price"],
                            timeout=3.0)
    assert chosen["name"] in after[-1]["player"]["inventory"]

    # Kael next to Corwen Hale (Gate Watchman, holds key:shed_gate); Ysolde moved out of earshot.
    w.bodies["sw_g_ysolde"].x, w.bodies["sw_g_ysolde"].y = 2.0, 5.0
    cx, cy = w.bodies["sw_g_corwen"].pos
    w.bodies["player"].x, w.bodies["player"].y = cx - 0.4, cy - 0.6
    time.sleep(0.15)
    assert w.obstacles["shed_gate"].metadata.get("locked") is True
    peer.send({"type": "action", "kind": "bribe", "target_npc_id": "sw_g_corwen"})
    door = peer.recv_until(lambda m: m.get("type") == "door_state" and m.get("door_id") == "shed_gate"
                           and m.get("is_open") is True)
    assert door[-1]["locked"] is False
    assert w.obstacles["shed_gate"].metadata.get("locked") is False


# ======================================================================================================
# Physics, navigation & coalescing (direct engine, no bridge)
# ======================================================================================================
def _blocking_boxes(engine: SaltmereGameEngine) -> list[tuple[str, tuple[float, float, float, float]]]:
    return [(o.obstacle_id, o.box) for o in engine.built.world.obstacles.values() if o.blocks_movement]


def _walk_player(engine: SaltmereGameEngine, dx: float, dy: float, *, sprint: bool = False) -> None:
    engine.player_move_cmd = (dx, dy, sprint)
    engine.player_last_move_ts = time.monotonic()


def test_180_tick_wharf_has_no_obstacle_penetration_overlap_or_teleport() -> None:
    engine = SaltmereGameEngine(backend="fast-mock", seed=42)
    w = engine.built.world
    boxes = _blocking_boxes(engine)
    assert any(bid == "shed_gate" for bid, _ in boxes), "locked shed_gate must be a solid collider"
    ids = list(CAST_ORDER)
    prev = {nid: w.bodies[nid].pos for nid in ids}
    overlap_run: dict[tuple[str, str], int] = {}
    min_clear = math.inf
    worst_clear: Any = None
    min_pair = math.inf
    max_disp_ratio = 0.0
    max_stuck_overlap = 0

    for k in range(180):
        # Kael strolls east then north through the busy ration plaza so NPC<->player avoidance is exercised.
        _walk_player(engine, 1.0, 0.0) if k < 90 else _walk_player(engine, 0.0, 1.0)
        engine._step_once()
        for nid in ids:
            b = w.bodies[nid]
            for bid, box in boxes:
                c = box_signed_distance(b.pos, box) - b.radius
                if c < min_clear:
                    min_clear, worst_clear = c, (k, nid, bid)
            disp = math.hypot(b.x - prev[nid][0], b.y - prev[nid][1])
            max_disp_ratio = max(max_disp_ratio, disp / (b.max_speed * DT + 0.08))
            prev[nid] = b.pos
        for i, a in enumerate(ids):
            for c in ids[i + 1:]:
                d = math.dist(w.bodies[a].pos, w.bodies[c].pos)
                min_pair = min(min_pair, d)
                run = overlap_run.get((a, c), 0) + 1 if d < 0.45 else 0
                overlap_run[(a, c)] = run
                max_stuck_overlap = max(max_stuck_overlap, run)

    assert min_clear >= -0.03, f"NPC penetrated an obstacle: clearance {min_clear:.3f} at {worst_clear}"
    assert max_stuck_overlap == 0, f"NPC pair overlapped < 0.45 m for {max_stuck_overlap} ticks (min {min_pair:.3f})"
    assert max_disp_ratio <= 1.0, f"per-tick displacement exceeded max_speed*DT+0.08 (ratio {max_disp_ratio:.2f})"
    # The assist layer actually ran on top of S1 (never replaced it).
    assert engine.nav_s1.inner is engine.s1
    assert engine.built.harness.s1 is engine.nav_s1


class _StraightLineS1(BaseSystem1Policy):
    """Naive test S1: walks dead-straight at its goal (through stalls / other people)."""

    def __init__(self, goals: dict[str, tuple[float, float]], speed: float = 1.4) -> None:
        super().__init__()
        self.goals = goals
        self.speed = speed

    def step(self, obs):  # type: ignore[override]
        g = self.goals.get(obs.npc_id)
        if g is None:
            return MotorAction(0.0, 0.0, obs.self_facing)
        dx, dy = g[0] - obs.self_pos[0], g[1] - obs.self_pos[1]
        d = math.hypot(dx, dy)
        if d < 0.15:
            return MotorAction(0.0, 0.0, obs.self_facing)
        s = self.speed * min(1.0, d / 0.6)
        return MotorAction(dx / d * s, dy / d * s, math.atan2(dy, dx))


def _scripted_engine(goals: dict[str, tuple[float, float]], starts: dict[str, tuple[float, float]]) -> SaltmereGameEngine:
    engine = SaltmereGameEngine(backend="fast-mock", seed=42)
    w = engine.built.world
    k = 0
    for nid in CAST_ORDER:                                   # park the rest of the cast on the open south quay
        if nid not in starts:
            w.bodies[nid].x, w.bodies[nid].y = 1.0 + (k % 8) * 0.9, 3.0 + (k // 8) * 0.9
            k += 1
    w.bodies["player"].x, w.bodies["player"].y = 19.0, 5.0
    for nid, p in starts.items():
        w.bodies[nid].x, w.bodies[nid].y = p
        w.bodies[nid].vx = w.bodies[nid].vy = 0.0
    engine.s1.inner = _StraightLineS1(goals)
    return engine


def test_nav_assist_routes_around_stall_and_passes_head_on_without_contact() -> None:
    # (1) S1 walks straight at a point behind Hesk's stall: nav routes around it, never grinding the stall.
    engine = _scripted_engine({"sw_m_hesk": (9.9, 13.4)}, {"sw_m_hesk": (9.9, 10.9)})
    w = engine.built.world
    stall = w.obstacles["hesk_stall"].box
    min_clear = math.inf
    for _ in range(150):
        engine._step_once()
        min_clear = min(min_clear, box_signed_distance(w.bodies["sw_m_hesk"].pos, stall) - w.bodies["sw_m_hesk"].radius)
    assert math.dist(w.bodies["sw_m_hesk"].pos, (9.9, 13.4)) < 0.3
    assert min_clear > 0.05, f"grazed the stall (clearance {min_clear:.3f})"
    assert engine.nav_s1.stats["routed"] > 0

    # (2) Two NPCs walking head-on swap places: right-hand pass-by, no deadlock, never body contact.
    goals = {"sw_c_aldo": (13.0, 8.0), "sw_c_eamon": (7.0, 8.0)}
    engine = _scripted_engine(goals, {"sw_c_aldo": (7.0, 8.0), "sw_c_eamon": (13.0, 8.0)})
    w = engine.built.world
    min_pair = math.inf
    for _ in range(240):
        engine._step_once()
        min_pair = min(min_pair, math.dist(w.bodies["sw_c_aldo"].pos, w.bodies["sw_c_eamon"].pos))
    for nid, g in goals.items():
        assert math.dist(w.bodies[nid].pos, g) < 0.3, f"{nid} deadlocked at {w.bodies[nid].pos}"
    radii = w.bodies["sw_c_aldo"].radius + w.bodies["sw_c_eamon"].radius
    assert min_pair > radii + 0.05, f"head-on pair touched (min dist {min_pair:.3f})"


def test_nav_assist_preserves_s1_crisis_reflex_and_misc_action() -> None:
    engine = SaltmereGameEngine(backend="fast-mock", seed=42)
    nav = engine.nav_s1

    class _DodgeS1(BaseSystem1Policy):
        def step(self, o):  # type: ignore[override]
            return MotorAction(-3.1, 0.4, 2.0, misc_action="dodge")

    engine.s1.inner = _DodgeS1()
    captured: list[Any] = []
    orig = nav.step_batch

    def spy(observations):
        out = orig(observations)
        captured.append((observations, out))
        return out

    nav.step_batch = spy  # type: ignore[method-assign]
    engine.built.harness.step()
    observations, out = captured[-1]
    boxes = _blocking_boxes(engine)
    for o, act in zip(observations, out):
        assert act.misc_action == "dodge"
        b = engine.built.world.bodies[o.npc_id]
        if all(box_signed_distance(b.pos, box) >= 0.55 for _, box in boxes):
            # Dodge ticks bypass routing / separation / smoothing: S1's command passes through verbatim.
            assert (act.vx, act.vy, act.facing_rad) == (-3.1, 0.4, 2.0)


def test_shed_gate_blocks_movement_while_locked_and_is_passable_when_unlocked() -> None:
    engine = SaltmereGameEngine(backend="fast-mock", seed=42)
    w = engine.built.world
    gate = w.obstacles["shed_gate"]
    assert gate.metadata.get("locked") is True
    assert gate.blocks_movement is True
    col = next(c for c in engine.built.layout_meta["colliders"] if c["id"] == "shed_gate")
    assert col["blocks_movement"] is True

    # Clear the doorway approach of NPCs (Corwen guards it) so only the gate itself can stop Kael.
    for k, nid in enumerate(CAST_ORDER):
        w.bodies[nid].x, w.bodies[nid].y = 1.0 + (k % 8) * 0.9, 3.0 + (k // 8) * 0.9
    inside = (15.9, 15.6)
    assert engine.nav_grid.find_path((15.9, 12.4), inside) == []          # no route through a shut gate
    pb = w.bodies["player"]
    pb.x, pb.y = 15.9, 12.4
    for _ in range(75):
        _walk_player(engine, 0.0, 1.0)
        engine._step_once()
        assert pb.y + pb.radius <= gate.min_y + 0.03, f"Kael clipped into the locked gate (y={pb.y:.3f})"

    # Unlock + swing open (as a keyholder would): physics + nav rebuild immediately.
    w.set_door_locked("shed_gate", False, actor_id="sw_g_corwen")
    w.set_door("shed_gate", True, actor_id="sw_g_corwen")
    _walk_player(engine, 0.0, 1.0)
    engine._step_once()
    assert gate.blocks_movement is False
    assert col["blocks_movement"] is False
    assert engine.nav_grid.find_path((15.9, 12.4), inside), "open gate must be routable"
    for _ in range(75):
        _walk_player(engine, 0.0, 1.0)
        engine._step_once()
    assert pb.y > 14.6, f"Kael could not walk through the open gate (y={pb.y:.3f})"
    frame = engine.build_state_frame()
    assert frame["doors"][0]["is_open"] is True and frame["doors"][0]["locked"] is False


def test_activity_spots_and_spawns_clear_of_solid_obstacles() -> None:
    engine = SaltmereGameEngine(backend="fast-mock", seed=42)
    w = engine.built.world
    boxes = _blocking_boxes(engine)
    for sp in w.activity_spots:
        for slot in range(sp.capacity):
            p = w.slot_position(sp, slot)
            clear = min(box_signed_distance(p, b) for _, b in boxes)
            assert clear >= 0.42 - 1e-6, f"{sp.spot_id} slot {slot} at {p} only {clear:.2f} m from geometry"
    layout_spots = {s["spot_id"]: (s["x"], s["y"]) for s in engine.built.layout_meta["activity_spots"]}
    for sp in w.activity_spots:
        assert layout_spots[sp.spot_id] == tuple(sp.pos)


def test_coalesce_outbound_keeps_newest_state_and_every_discrete_event() -> None:
    discrete = [
        "speech", "speech_token", "interrupt", "trade_open", "door_state", "stall_state", "acoustic_ring",
        "journal_entry", "toast", "camera_shake", "telemetry", "world_meta",
    ]
    batch: list[dict[str, Any]] = []
    for i, kind in enumerate(discrete):
        batch.append({"type": "state", "tick": i})
        batch.append({"type": kind, "seq": i})
    batch.append({"type": "state", "tick": 999})
    batch.append({"type": "toast", "seq": 1000})
    out = coalesce_outbound(batch)
    states = [m for m in out if m["type"] == "state"]
    assert states == [{"type": "state", "tick": 999}]
    events = [m for m in out if m["type"] != "state"]
    assert events == [m for m in batch if m["type"] != "state"]          # nothing dropped, order preserved
    assert out.index(states[0]) == len(out) - 2                        # newest state keeps its slot

    async def run() -> None:
        q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        for m in batch:
            q.put_nowait(m)
        drained = await drain_coalesced(q)
        assert drained == out
        assert q.empty()
        q.put_nowait({"type": "speech", "seq": 1})
        assert await drain_coalesced(q) == [{"type": "speech", "seq": 1}]

    _run(run())


# ======================================================================================================
# Multi-seed end-to-end smoothness properties (client-synced Kael + 16-NPC crowd)
# ======================================================================================================
SMOOTHNESS_SEEDS = [1, 7, 19, 42, 99, 137]
SMOOTHNESS_TICKS = 180
PLAYER_R = 0.30


def _clear_of_geometry(boxes: list[tuple[str, Any]], p: tuple[float, float], margin: float) -> bool:
    if not (0.4 + margin <= p[0] <= 19.6 - margin and 2.25 + margin <= p[1] <= 19.6 - margin):
        return False
    return all(box_signed_distance(p, b) >= PLAYER_R + margin for _, b in boxes)


class _ClientKael:
    """Plays the Bevy client: walks a seeded open-space route and sends ``move`` with x/y/yaw/seq."""

    def __init__(self, engine: SaltmereGameEngine, seed: int) -> None:
        import random

        self.engine = engine
        self.rng = random.Random(seed)
        pb = engine.built.world.bodies["player"]
        self.x, self.y = pb.x, pb.y
        self.heading = self.rng.uniform(0.0, math.tau)
        self.seq = 0
        self.boxes = _blocking_boxes(engine)

    async def send(self, x: float, y: float, *, dx: float, dy: float, sprint: bool, yaw: float) -> dict[str, Any]:
        self.seq += 1
        msg = {"type": "move", "dx": dx, "dy": dy, "sprint": sprint, "seq": self.seq, "x": x, "y": y, "yaw": yaw}
        await self.engine.handle_client_message(msg)
        return msg

    async def advance(self, k: int) -> list[tuple[float, float]]:
        """One client tick of open-space motion; 0, 1 or 2 sends (30 Hz send/tick aliasing)."""
        sprint = (k // 30) % 2 == 1
        stopped = k % 45 >= 40                                  # periodic stop phases
        speed = 0.0 if stopped else (4.2 if sprint else 2.85)
        sends = 2 if k % 7 == 3 else (0 if k % 11 == 5 else 1)
        sent: list[tuple[float, float]] = []
        for _ in range(sends):
            step = speed * DT / max(sends, 1)
            for _attempt in range(24):
                nx = self.x + math.cos(self.heading) * step
                ny = self.y + math.sin(self.heading) * step
                if _clear_of_geometry(self.boxes, (nx, ny), 0.08):
                    break
                self.heading = self.rng.uniform(0.0, math.tau)
            else:
                nx, ny = self.x, self.y
            self.x, self.y = nx, ny
            dx, dy = (0.0, 0.0) if stopped else (math.cos(self.heading), math.sin(self.heading))
            await self.send(nx, ny, dx=dx, dy=dy, sprint=sprint and not stopped, yaw=self.heading)
            sent.append((nx, ny))
        return sent


@pytest.mark.parametrize("seed", SMOOTHNESS_SEEDS)
def test_client_synced_kael_has_zero_server_drag_and_illegal_coords_are_pushed_out(seed: int) -> None:
    engine = SaltmereGameEngine(backend="fast-mock", seed=seed)
    w = engine.built.world
    pb = w.bodies["player"]
    kael = _ClientKael(engine, seed)
    boxes = kael.boxes

    async def scenario() -> None:
        worst_drift = 0.0
        moving_speeds: list[float] = []
        for k in range(SMOOTHNESS_TICKS):
            await kael.advance(k)
            engine._step_once()
            # Zero server drag / rubberbanding: Kael sits exactly where the client put him.
            drift = math.dist(pb.pos, (kael.x, kael.y))
            worst_drift = max(worst_drift, drift)
            frame = engine.build_state_frame()["player"]
            assert frame["seq"] == kael.seq
            assert math.dist((frame["x"], frame["y"]), (kael.x, kael.y)) < 0.02
            # NPC perception sees Kael's true speed & facing (never the 8 m/s^2-dragged body).
            speed = math.hypot(pb.vx, pb.vy)
            assert speed <= 4.2 + 1e-6
            if 4 < k % 45 < 38:
                moving_speeds.append(speed)
            assert abs(math.remainder(pb.facing - kael.heading, math.tau)) < 1e-6   # facing == client yaw
        assert worst_drift < 0.02, f"server dragged client-synced Kael by {worst_drift:.4f} m"
        moving_speeds.sort()
        assert moving_speeds[len(moving_speeds) // 2] > 2.5, "NPCs must perceive Kael's real walking speed"
        assert sum(s > 1.5 for s in moving_speeds) >= 0.8 * len(moving_speeds)

        # Illegal coordinates: inside solids, through the shut gate, into the harbour, far teleports.
        gate = w.obstacles["shed_gate"]
        assert gate.blocks_movement
        probes = [
            ((9.9, 11.0), (9.9, 12.15)),                  # into Hesk's stall
            ((15.9, 13.0), (15.9, 13.75)),                # through the locked shed_gate
            ((15.9, 13.0), (15.9, 14.2)),                 # tunnelling past the gate (0.85 m clamp + sweep)
            ((6.0, 2.9), (6.0, 1.0)),                     # into the harbour (south shoreline)
            ((10.0, 9.5), (19.0, 19.0)),                  # wild teleport across the wharf
            ((4.0, 14.9), (4.0, 16.4)),                   # into the tavern wall
            ((0.9, 7.0), (-3.0, 7.0)),                    # out of world bounds
        ]
        for start, target in probes:
            pb.x, pb.y = start                                                    # test setup: stand at the probe
            await kael.send(*start, dx=0.0, dy=0.0, sprint=False, yaw=0.0)
            engine._step_once()
            assert math.dist(pb.pos, start) < 0.02, (start, pb.pos)
            before = pb.pos
            await kael.send(*target, dx=0.0, dy=1.0, sprint=False, yaw=1.57)
            for _ in range(2):
                engine._step_once()
                assert math.dist(pb.pos, before) <= 0.85 + 1e-6, f"teleport accepted: {before} -> {pb.pos}"
                for bid, b in boxes:
                    assert box_signed_distance(pb.pos, b) >= PLAYER_R - 1e-6, f"Kael inside {bid} at {pb.pos}"
                assert 0.4 - 1e-9 <= pb.x <= 19.6 + 1e-9 and 0.4 - 1e-9 <= pb.y <= 19.6 + 1e-9
                if not (15.45 <= pb.x <= 18.35):
                    assert pb.y >= 2.25 - 1e-9
                if target == (15.9, 14.2) or target == (15.9, 13.75):
                    assert pb.y + PLAYER_R <= gate.min_y + 1e-6, "tunnelled through the locked gate"
        assert engine.client_sync_corrections >= len(probes)

        # Backwards compatibility: a legacy move (no x/y) falls back to server-integrated dx/dy.
        legacy_start = pb.pos
        await engine.handle_client_message({"type": "move", "dx": 1.0, "dy": 0.0, "sprint": False, "seq": 999})
        assert engine._client_player_pos is None
        for _ in range(10):
            engine._step_once()
        assert pb.x > legacy_start[0] + 0.3 and engine.build_state_frame()["player"]["seq"] == 999

    _run(scenario())


@pytest.mark.parametrize("seed", SMOOTHNESS_SEEDS)
def test_multi_seed_npc_crowd_has_no_penetration_overlap_teleport_or_oscillation(seed: int) -> None:
    engine = SaltmereGameEngine(backend="fast-mock", seed=seed)
    w = engine.built.world
    kael = _ClientKael(engine, seed)
    boxes = kael.boxes
    ids = list(CAST_ORDER)
    assert len(ids) == 16
    prev = {nid: w.bodies[nid].pos for nid in ids}
    prev_d: dict[str, tuple[float, float]] = {}
    prev_turn: dict[str, float] = {}
    min_clear, worst_clear = math.inf, None
    min_pair, worst_pair = math.inf, None
    max_disp_excess, worst_disp = -math.inf, None
    reversals = zigzags = moving_pairs = 0

    async def scenario() -> None:
        nonlocal min_clear, worst_clear, min_pair, worst_pair, max_disp_excess, worst_disp
        nonlocal reversals, zigzags, moving_pairs
        for k in range(SMOOTHNESS_TICKS):
            await kael.advance(k)                       # client-synced Kael wanders through the crowd
            engine._step_once()
            for nid in ids:
                b = w.bodies[nid]
                for bid, box in boxes:
                    c = box_signed_distance(b.pos, box) - b.radius
                    if c < min_clear:
                        min_clear, worst_clear = c, (k, nid, bid)
                d = (b.x - prev[nid][0], b.y - prev[nid][1])
                dl = math.hypot(*d)
                excess = dl - (b.max_speed * DT + 0.05)
                if excess > max_disp_excess:
                    max_disp_excess, worst_disp = excess, (k, nid, dl)
                pd = prev_d.get(nid)
                if pd is not None and dl > 0.3 * DT and math.hypot(*pd) > 0.3 * DT:
                    moving_pairs += 1
                    pl = math.hypot(*pd)
                    if d[0] * pd[0] + d[1] * pd[1] < -0.5 * dl * pl:          # > 120 deg flip in one tick
                        reversals += 1
                    turn = math.atan2(pd[0] * d[1] - pd[1] * d[0], pd[0] * d[0] + pd[1] * d[1])
                    pt = prev_turn.get(nid)
                    if pt is not None and abs(turn) > 0.35 and abs(pt) > 0.35 and turn * pt < 0:
                        zigzags += 1                                         # left-right-left wobble
                    prev_turn[nid] = turn
                else:
                    prev_turn.pop(nid, None)
                prev_d[nid] = d
                prev[nid] = b.pos
            for i, a in enumerate(ids):
                for c in ids[i + 1:]:
                    dd = math.dist(w.bodies[a].pos, w.bodies[c].pos)
                    if dd < min_pair:
                        min_pair, worst_pair = dd, (k, a, c)

    _run(scenario())
    assert min_clear >= -0.01, f"NPC penetrated an obstacle: clearance {min_clear:.3f} at {worst_clear}"
    assert min_pair >= 0.45, f"severe NPC overlap {min_pair:.3f} m at {worst_pair}"
    assert max_disp_excess <= 0.0, f"single-tick teleport {worst_disp} (> max_speed*DT + 0.05)"
    assert moving_pairs > 500, "crowd barely moved; property is vacuous"
    assert reversals / moving_pairs <= 0.01, f"direction reversal rate {reversals}/{moving_pairs}"
    assert zigzags / moving_pairs <= 0.02, f"oscillation (zig-zag) rate {zigzags}/{moving_pairs}"

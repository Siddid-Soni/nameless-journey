"""Zero-port stdio NDJSON bridge for SALTMERE: CURFEW BELL.

The native Bevy client spawns this script as a child process and talks to it over plain pipes:

* **stdout** carries the protocol: one compact JSON object per line (``world_meta``, ``state``,
  ``speech``, ``telemetry``, ...), exactly the messages the engine broadcasts.
* **stdin** carries client commands: one JSON object per line (``move``, ``chat``, ``action``, ``attack``,
  ``dodge``, ``block``, ``use_item``, ``equip``, ``pickup``, ``interact_world``, ``give_item``, ``respawn``, ``social``, ``surrender``, ...).
  Gameplay events (``combat_event``, ``story_branch``, ``loot_drop``, ``pickup_taken``, ``item_gained``,
  ``interactable_state``) are discrete messages and are never coalesced away.
  EOF on stdin (the Bevy window closed, or the client died) stops the engine cleanly.
* **stderr** is the engine log.  Before anything heavy is imported, fd 1 is redirected onto fd 2,
  so every stray ``print``, ``tqdm`` bar, ``transformers`` warning or C/C++ ``printf`` lands in the
  log and can never corrupt the protocol stream (which lives on a private duplicate of the original
  stdout fd).

Usage::

    python game/backend/bridge.py [--backend live|fast-mock] [--seed 42] [--model PATH]
                                  [--persona-bank PATH] [--style-alpha 0.5] [--no-compile-decode]

No sockets, no HTTP, no third-party dependencies beyond the engine itself.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import queue
import signal
import sys
import threading
import traceback
from pathlib import Path
from typing import Any, Callable, Optional, TextIO

REPO_ROOT = Path(__file__).resolve().parents[2]


def _log(msg: str) -> None:
    print(f"[saltmere-bridge] {msg}", file=sys.stderr, flush=True)


# ==============================================================================================
# Outbound coalescing (pure, unit-tested)
# ==============================================================================================
def coalesce_outbound(batch: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep only the NEWEST ``state`` frame of a backlog; every discrete event survives, in order.

    ``state`` frames are full snapshots, so stale ones are pure rubber-band fuel for the client.  Speech,
    tokens, interrupts, trades, doors, stalls, rings, journal, toasts, shakes, telemetry and world_meta are
    discrete and are never dropped.  The surviving state frame stays at its original position relative to
    the events around it.
    """
    last_state = -1
    for i, m in enumerate(batch):
        if m.get("type") == "state":
            last_state = i
    if last_state < 0:
        return list(batch)
    return [m for i, m in enumerate(batch) if i == last_state or m.get("type") != "state"]


async def drain_coalesced(q: "asyncio.Queue[dict[str, Any]]") -> list[dict[str, Any]]:
    """Wait for at least one outbound message, then drain everything queued and coalesce it."""
    batch = [await q.get()]
    while True:
        try:
            batch.append(q.get_nowait())
        except asyncio.QueueEmpty:
            break
    return coalesce_outbound(batch)


def encode_line(msg: dict[str, Any]) -> str:
    return json.dumps(msg, separators=(",", ":")) + "\n"


# ==============================================================================================
# Pipe I/O threads (never block the 30 Hz sim loop)
# ==============================================================================================
class _StdinLineReader(threading.Thread):
    """Reads raw bytes from ``in_fd`` and hands complete lines to the event loop.

    Uses ``os.read`` on the bare fd (no buffered-IO lock), so the daemon thread can be abandoned at
    interpreter exit without risking a finalization deadlock.  ``None`` signals EOF.
    """

    def __init__(self, in_fd: int, loop: asyncio.AbstractEventLoop, sink: "asyncio.Queue[Optional[str]]") -> None:
        super().__init__(name="saltmere-bridge-stdin", daemon=True)
        self.in_fd = in_fd
        self.loop = loop
        self.sink = sink

    def _emit(self, item: Optional[str]) -> bool:
        try:
            self.loop.call_soon_threadsafe(self.sink.put_nowait, item)
            return True
        except RuntimeError:  # loop already closed
            return False

    def run(self) -> None:
        buf = b""
        while True:
            try:
                chunk = os.read(self.in_fd, 65536)
            except InterruptedError:
                continue
            except OSError:
                chunk = b""
            if not chunk:
                if buf.strip():
                    self._emit(buf.decode("utf-8", errors="replace"))
                self._emit(None)
                return
            buf += chunk
            while True:
                nl = buf.find(b"\n")
                if nl < 0:
                    break
                line, buf = buf[:nl], buf[nl + 1:]
                if not self._emit(line.decode("utf-8", errors="replace")):
                    return


class _ProtocolWriter(threading.Thread):
    """Owns the protocol stream.  Batches are coalesced again here, so if the client ever stops
    reading (pipe full), only the newest ``state`` frame of the backlog is written once it resumes."""

    def __init__(self, out: TextIO, on_broken: Callable[[], None]) -> None:
        super().__init__(name="saltmere-bridge-stdout", daemon=True)
        self.out = out
        self.on_broken = on_broken
        self.q: "queue.SimpleQueue[Optional[list[dict[str, Any]]]]" = queue.SimpleQueue()
        self.broken = False

    def submit(self, batch: list[dict[str, Any]]) -> None:
        self.q.put(batch)

    def close(self) -> None:
        self.q.put(None)

    def run(self) -> None:
        while True:
            first = self.q.get()
            if first is None:
                return
            pending = list(first)
            stop = False
            while True:
                try:
                    more = self.q.get_nowait()
                except queue.Empty:
                    break
                if more is None:
                    stop = True
                    break
                pending.extend(more)
            try:
                self.out.write("".join(encode_line(m) for m in coalesce_outbound(pending)))
                self.out.flush()
            except (BrokenPipeError, ConnectionResetError, ValueError, OSError) as exc:
                self.broken = True
                _log(f"protocol pipe closed ({type(exc).__name__}); stopping")
                self.on_broken()
                return
            if stop:
                return


# ==============================================================================================
# Bridge session
# ==============================================================================================
def _debug_place(eng: Any, data: dict[str, Any]) -> None:
    """Test-only (``--debug-commands``): teleport bodies, e.g. ``{"bodies": {"player": [x, y]}}``."""
    bodies = data.get("bodies") or {}
    w = eng.built.world
    combat = getattr(eng, "combat", None)
    for bid, pos in bodies.items():
        if bid in w.bodies and isinstance(pos, (list, tuple)) and len(pos) == 2:
            b = w.bodies[bid]
            b.x, b.y = float(pos[0]), float(pos[1])
            b.vx = b.vy = 0.0
            st = combat.npcs.get(bid) if combat is not None else None
            if st is not None and st.anchor is not None:
                st.anchor = (b.x, b.y)            # rooted (staggered / downed) NPCs stay where they were put
            if bid == "player" and getattr(eng, "_client_player_pos", None) is not None:
                eng._client_player_pos = (b.x, b.y, b.facing)


async def serve(eng: Any, *, in_fd: int, out: TextIO, allow_debug: bool = False,
                stop_event: Optional[asyncio.Event] = None) -> str:
    """Stream ``eng`` over NDJSON until stdin EOF, a broken output pipe, or ``stop_event``.

    The engine must already be started.  Returns the stop reason (``"eof"``, ``"broken_pipe"`` or
    ``"signal"``).
    """
    loop = asyncio.get_running_loop()
    stop_event = stop_event or asyncio.Event()
    broken = asyncio.Event()
    inbox: "asyncio.Queue[Optional[str]]" = asyncio.Queue()
    writer = _ProtocolWriter(out, lambda: loop.call_soon_threadsafe(broken.set))
    q = eng.subscribe()
    try:
        writer.start()
        writer.submit([
            {"type": "world_meta", "layout": eng.built.layout_meta, "journal": eng.journal},
            eng.build_state_frame(),
            eng.build_telemetry_event(),
        ])
        _StdinLineReader(in_fd, loop, inbox).start()

        async def sender() -> str:
            while not broken.is_set():
                writer.submit(await drain_coalesced(q))
            return "broken_pipe"

        async def reader() -> str:
            while True:
                line = await inbox.get()
                if line is None:
                    return "eof"
                line = line.strip()
                if not line:
                    continue
                try:
                    data = json.loads(line)
                except json.JSONDecodeError:
                    _log(f"ignoring non-JSON command: {line[:120]!r}")
                    continue
                if not isinstance(data, dict):
                    continue
                if data.get("type") == "debug_place":
                    if allow_debug:
                        _debug_place(eng, data)
                    continue
                try:
                    await eng.handle_client_message(data)
                except Exception:  # a bad command must never take the whole engine down
                    _log(f"command {data.get('type')!r} failed:\n{traceback.format_exc()}")

        async def wait_flag(ev: asyncio.Event, reason: str) -> str:
            await ev.wait()
            return reason

        async def watch_sim() -> str:
            sim_task = getattr(eng, "_sim_task", None)
            if sim_task is None:
                await asyncio.Future()
                return "never"
            try:
                await sim_task
            except asyncio.CancelledError:
                return "sim_cancelled"
            except Exception:
                _log(f"FATAL: simulation loop crashed:\n{traceback.format_exc()}")
                return "sim_crashed"
            return "sim_stopped"

        tasks = {
            asyncio.create_task(sender(), name="bridge-sender"),
            asyncio.create_task(reader(), name="bridge-reader"),
            asyncio.create_task(wait_flag(broken, "broken_pipe"), name="bridge-broken"),
            asyncio.create_task(wait_flag(stop_event, "signal"), name="bridge-signal"),
            asyncio.create_task(watch_sim(), name="bridge-sim-watch"),
        }
        done, pending = await asyncio.wait(tasks, return_when=asyncio.FIRST_COMPLETED)
        for p in pending:
            p.cancel()
        await asyncio.gather(*pending, return_exceptions=True)
        reason = "eof"
        for d in done:
            exc = d.exception()
            if exc is not None:
                raise exc
            reason = d.result()
        return reason
    finally:
        eng.unsubscribe(q)
        writer.close()
        await asyncio.to_thread(writer.join, 2.0)


# ==============================================================================================
# CLI entry point
# ==============================================================================================
def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="SALTMERE: CURFEW BELL — stdio NDJSON neural NPC engine bridge")
    p.add_argument("--backend", choices=("live", "fast-mock"), default="live")
    p.add_argument("--model", default=None, help="Optional System-2 checkpoint override (.gguf for llama.cpp or HF dir)")
    p.add_argument("--persona-bank", default=None, help="Optional PersonaBank .pt override")
    p.add_argument("--style-alpha", type=float, default=0.5)
    p.add_argument("--compile-decode", dest="compile_decode", action="store_true", default=False)
    p.add_argument("--no-compile-decode", dest="compile_decode", action="store_false")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--debug-commands", action="store_true",
                   help="Accept test-only commands (debug_place). Never enabled by the game client.")
    return p.parse_args(argv)


async def _amain(args: argparse.Namespace, proto_out: TextIO) -> int:
    from game.backend.engine import SaltmereGameEngine

    eng = SaltmereGameEngine(
        backend=args.backend,
        model_path=args.model,
        persona_bank_path=args.persona_bank,
        style_alpha=args.style_alpha,
        compile_decode=args.compile_decode,
        repo_root=REPO_ROOT,
        seed=args.seed,
    )
    loop = asyncio.get_running_loop()
    stop_event = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, stop_event.set)
        except (NotImplementedError, RuntimeError):
            pass
    started = False
    try:
        await eng.start()
        started = True
        _log(f"engine up: S1={eng.s1.backend_label} | S2={eng.s2_worker.load_status} | "
             f"NPCs={len(eng.built.cards_by_npc)} | backend={args.backend}")
        reason = await serve(eng, in_fd=0, out=proto_out, allow_debug=args.debug_commands, stop_event=stop_event)
        _log(f"stopping ({reason})")
        return 0
    finally:
        if started:
            await eng.stop()
        _log("engine stopped")


def main(argv: Optional[list[str]] = None) -> int:
    # --- Hermetic stdout isolation: MUST happen before torch / onnxruntime / the engine import. ---
    sys.stdout.flush()
    proto_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    proto_out = os.fdopen(proto_fd, "w", buffering=1, encoding="utf-8")

    # Running as `python game/backend/bridge.py` puts game/backend first on sys.path; drop it so sibling
    # module names can never shadow top-level imports, and make the repo root importable instead.
    here = str(Path(__file__).resolve().parent)
    sys.path[:] = [p for p in sys.path if not p or str(Path(p).resolve()) != here]
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    args = parse_args(argv)
    try:
        code = asyncio.run(_amain(args, proto_out))
    except KeyboardInterrupt:
        code = 0
    try:
        proto_out.close()
    except (BrokenPipeError, OSError, ValueError):
        pass
    return code


if __name__ == "__main__":
    code = main()
    try:
        sys.stderr.flush()
    except OSError:
        pass
    os._exit(code)

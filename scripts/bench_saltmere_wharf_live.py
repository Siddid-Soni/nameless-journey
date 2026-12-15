#!/usr/bin/env python3
"""End-to-end 5-turn live Saltmere Wharf benchmark (Hesk + Wenna + walk-past bump check).

Runs the real SaltmereGameEngine (30 Hz async sim loop, BridgedSystem1Wrapper + s1_v3_bridged.onnx,
PersonaBank residual steering, XGrammar legal-action decoding, live speech_token streaming) and reports:
  - Per-turn decode latency & TTFT (time to first streamed "say" token)
  - NPC position drift during direct player chat (target: 0.000 m)
  - 2560-d h_t latent pushes into BridgedSystem1Wrapper
  - JSON validity & legal game_action adherence
  - Walk-past collision/bump stability check
  - Live GPU VRAM (NVML) & sim loop Hz
"""
from __future__ import annotations

import argparse
import asyncio
import math
import sys
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from game.backend.engine import SaltmereGameEngine, _nvml_process_vram_mb


async def run_wharf_session(model_path: str | None) -> dict[str, Any]:
    eng = SaltmereGameEngine(
        backend="live",
        model_path=model_path,
        repo_root=ROOT,
        seed=42,
    )
    q = eng.subscribe()
    await eng.start()
    try:
        # Let sim settle a few ticks
        await asyncio.sleep(0.25)
        w = eng.built.world
        pb = w.bodies["player"]

        # Track push_latent calls into s1
        latent_pushes: list[tuple[str, int, tuple[int, ...]]] = []
        orig_push = eng.s1.push_latent

        def _spy_push(npc_id: str, h_t: Any, tick: int) -> None:
            if h_t is not None:
                latent_pushes.append((npc_id, int(tick), tuple(getattr(h_t, "shape", ()))))
            orig_push(npc_id, h_t, tick)

        eng.s1.push_latent = _spy_push  # type: ignore[method-assign]

        turns = [
            ("sw_m_hesk", "Got any cheap rope or lantern oil before curfew?"),
            ("sw_m_hesk", "Show me your wares, I have silver ready."),
            ("sw_m_hesk", "Who owns that iron bonded shed by the pier?"),
            ("sw_m_wenna", "Evening Wenna — any hot barley loaf left before the bell?"),
            ("sw_m_wenna", "Have you heard anything about my brother Teodric on the quay?"),
        ]

        turn_results: list[dict[str, Any]] = []
        for idx, (nid, text) in enumerate(turns, 1):
            nb = w.bodies[nid]
            # Place player cleanly in front of NPC
            pb.x, pb.y = nb.x - 1.6, nb.y
            pb.vx = pb.vy = 0.0
            start_pos = (nb.x, nb.y)

            # Drain old messages
            while not q.empty():
                q.get_nowait()

            # Simulate brief typing heartbeat then send chat
            await eng.handle_client_message({"type": "typing", "target_npc_id": nid, "active": True})
            await asyncio.sleep(0.05)

            t_send = time.perf_counter()
            await eng.handle_client_message({"type": "chat", "text": text, "target_npc_id": nid})
            await eng.handle_client_message({"type": "typing", "target_npc_id": nid, "active": False})

            first_tok_ms: float | None = None
            streamed_parts: list[str] = []
            speech_msg: dict[str, Any] | None = None
            max_drift = 0.0
            deadline = t_send + 15.0

            while time.perf_counter() < deadline:
                cur_nb = w.bodies[nid]
                drift = math.hypot(cur_nb.x - start_pos[0], cur_nb.y - start_pos[1])
                if drift > max_drift:
                    max_drift = drift
                try:
                    msg = await asyncio.wait_for(q.get(), timeout=0.05)
                except asyncio.TimeoutError:
                    continue
                mtype = msg.get("type")
                if mtype == "speech_token" and msg.get("npc_id") == nid:
                    if first_tok_ms is None:
                        first_tok_ms = (time.perf_counter() - t_send) * 1000.0
                    streamed_parts.append(str(msg.get("delta", "")))
                elif mtype == "speech" and msg.get("npc_id") == nid:
                    speech_msg = msg
                    break

            total_ms = (time.perf_counter() - t_send) * 1000.0
            say_text = str((speech_msg or {}).get("text", ""))
            game_action = (speech_msg or {}).get("game_action")
            turn_results.append({
                "turn": idx,
                "npc_id": nid,
                "total_ms": round(total_ms, 1),
                "ttft_ms": round(first_tok_ms, 1) if first_tok_ms is not None else None,
                "drift_m": round(max_drift, 4),
                "stream_tokens": len(streamed_parts),
                "say": say_text,
                "game_action": game_action,
            })
            print(
                f"  Turn {idx} [{nid:10s}]: total={total_ms:6.1f}ms | ttft={first_tok_ms or -1:6.1f}ms | "
                f"drift={max_drift:.4f}m | stream_chunks={len(streamed_parts):2d} | say={say_text[:80]!r}",
                flush=True,
            )

        # Walk-past bump check near Wenna: stride smoothly past at 1.4m lateral clearance
        wenna = w.bodies["sw_m_wenna"]
        pb.x, pb.y = wenna.x - 3.0, wenna.y + 1.4
        bumps = 0
        while not q.empty():
            q.get_nowait()
        for _ in range(25):
            await eng.handle_client_message({"type": "move", "dx": 1.0, "dy": 0.0, "sprint": False})
            await asyncio.sleep(1.0 / 30.0)
            while not q.empty():
                m = q.get_nowait()
                if m.get("type") == "toast" and "bump" in str(m.get("text", "")).lower():
                    bumps += 1
        await eng.handle_client_message({"type": "move", "dx": 0.0, "dy": 0.0, "sprint": False})

        vram_mb = _nvml_process_vram_mb()
        tel = eng.build_telemetry_event()
        brain = eng.s2_worker.live_brain
        bstats = brain.stats.to_dict() if brain is not None else {}
        return {
            "s2_status": eng.s2_worker.load_status,
            "s1_backend": eng.s1.backend_label,
            "vram_mb": vram_mb,
            "sim_hz": tel.get("sim_hz"),
            "turns": turn_results,
            "mean_ms": round(sum(r["total_ms"] for r in turn_results) / len(turn_results), 1),
            "warm_mean_ms": round(sum(r["total_ms"] for r in turn_results[1:]) / max(1, len(turn_results) - 1), 1),
            "max_drift_m": max(r["drift_m"] for r in turn_results),
            "latent_pushes": len(latent_pushes),
            "latent_shapes": sorted({str(s) for _, _, s in latent_pushes}),
            "walk_past_bumps": bumps,
            "brain_stats": bstats,
        }
    finally:
        eng.unsubscribe(q)
        await eng.stop()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default=None, help="Optional explicit model path (.gguf or HF NF4 dir)")
    args = ap.parse_args()
    res = asyncio.run(run_wharf_session(args.model))
    print("\n=== SUMMARY ===")
    for k in ("s2_status", "s1_backend", "vram_mb", "sim_hz", "mean_ms", "warm_mean_ms",
              "max_drift_m", "latent_pushes", "latent_shapes", "walk_past_bumps", "brain_stats"):
        print(f"  {k}: {res[k]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

#!/usr/bin/env python3
"""WP5 Paired (h_t, S1 Expert) Bridge Dataset Collector.

Rolls out randomized multi-NPC episodes (disjoint seeds >= 60000, ``world_split="train"`` ONLY — zero holdout
worlds) driven by ``HumanPriorSystem1`` (expert motor/reflex targets) and local ``s2_grpo_merged`` (real ``hidden_size``-dim
``h_t`` tapped zero-overhead with prefix caching + ``TeacherPromptFormatter(canon=True)``).

Each NPC's latent vector ``h_t`` is delayed by its exact ``SharedIntentBus`` latency and held across subsequent
30 Hz frames with incrementing ``staleness_ms`` until the next System-2 release.  Tier-2 crowd NPCs and pre-S2
ticks receive ``has_latent = 0.0`` and ``h_idx = -1``.

Saves compact lossless ``float32`` ``h_bank (M, s2_dim)`` (1024 for Qwen3.5-0.8B, 2560 for Qwen3.5-4B) +
``h_idx (N,)`` alongside full WP2/WP3 arrays:
``obs (N, 111)``, ``cond (N, 55)``, ``has_latent (N,)``, ``staleness_ms (N,)``, ``action_chunks (N, 16, 14)``,
``chunk_mask (N, 16)``, ``interrupt_label (N,)``, ``intent_idx (N,)``, ``stance (N, 4)``,
``episode_ids (N,)``, ``npc_ids (N,)``, ``ticks (N,)``.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.canon_pack import list_world_ids  # noqa: E402
from npc_bench.data_gen import (  # noqa: E402
    ARCH_INDEX,
    CHUNK_LEN,
    _chunks,
    build_episode,
    build_routine_episode,
    is_routine_episode,
)
from npc_bench.human_priors import HumanPriorSystem1  # noqa: E402
from npc_bench.interfaces import BaseSystem1Policy, System1Observation  # noqa: E402
from npc_bench.obs_encoder import ACTION_DIM, COND_DIM, COND_LAYOUT, OBS_DIM, EgocentricObsEncoder  # noqa: E402
from npc_bench.s2_data_pipeline import TeacherPromptFormatter  # noqa: E402
from npc_bench.s2_local_brain import BrainStats, LocalSystem2Brain  # noqa: E402
from npc_bench.types import MS_PER_TICK, MotorAction  # noqa: E402

HOLDOUT_WORLDS = frozenset(list_world_ids("eval_holdout", include_micro=True))


@dataclass
class _BusLatent:
    h_idx: int
    issued_tick: int
    release_tick: int


class BridgeRecordingSystem1(BaseSystem1Policy):
    """Wraps HumanPriorSystem1; records obs, cond, active released h_idx, staleness_ms, and expert actions."""

    def __init__(self, inner: BaseSystem1Policy) -> None:
        super().__init__()
        self.inner = inner
        self.encoder = EgocentricObsEncoder()
        self.active: dict[str, _BusLatent] = {}
        self.pending: dict[str, list[_BusLatent]] = {}
        self.rows: list[tuple[str, int, float, float, int, float, MotorAction]] = []
        self.obs_rows: list[np.ndarray] = []
        self.cond_rows: list[np.ndarray] = []

    def queue_latent(self, npc_id: str, h_idx: int, issued_tick: int, release_tick: int) -> None:
        slot = _BusLatent(int(h_idx), int(issued_tick), int(release_tick))
        if slot.release_tick <= slot.issued_tick:
            self.active[npc_id] = slot
        else:
            self.pending.setdefault(npc_id, []).append(slot)

    def _release_to(self, npc_id: str, tick: int) -> None:
        q = self.pending.get(npc_id)
        if not q:
            return
        released: Optional[_BusLatent] = None
        keep: list[_BusLatent] = []
        for slot in q:
            if tick >= slot.release_tick:
                released = slot
            else:
                keep.append(slot)
        if released is not None:
            self.active[npc_id] = released
        if keep:
            self.pending[npc_id] = keep
        else:
            self.pending.pop(npc_id, None)

    def step(self, obs: System1Observation) -> MotorAction:
        return self._step_batch_impl([obs])[0]

    def _step_batch_impl(self, observations: Sequence[System1Observation]) -> list[MotorAction]:
        enc = self.encoder.encode_batch(observations)
        actions = self.inner.step_batch(observations)
        for o, a, row, crow in zip(observations, actions, enc.obs, enc.cond):
            self._release_to(o.npc_id, int(o.tick))
            slot = self.active.get(o.npc_id)
            if slot is not None:
                h_idx = slot.h_idx
                has_lat = 1.0
                lat_stale = max(0.0, (int(o.tick) - slot.issued_tick) * MS_PER_TICK)
            else:
                h_idx = -1
                has_lat = 0.0
                st = o.intent_staleness_ms
                lat_stale = st if math.isfinite(st) else -1.0
            self.rows.append((o.npc_id, int(o.tick), float(o.self_facing), float(lat_stale), h_idx, has_lat, a))
            self.obs_rows.append(row)
            self.cond_rows.append(crow)
        return actions


PROMPT_MODES: tuple[str, ...] = ("full", "lean")
QUANT_CHOICES: tuple[str, ...] = ("none", "nf4")
PERSONA_MODE_CHOICES: tuple[str, ...] = ("residual", "lowrank", "both")


def _quant_arg(quant: Optional[str]) -> Optional[str]:
    """CLI ``none`` -> ``None`` (full precision); ``nf4`` passes through."""
    return None if quant in (None, "", "none") else str(quant)


def make_s2_factory(s2_model: str, *, max_new_tokens: int = 192, compile_decode: bool = False,
                    prompt_mode: str = "full", quant: Optional[str] = None, constrained: bool = False,
                    persona_bank: Optional[str] = None, style_alpha: float = 0.0, affect_alpha: float = 0.0,
                    persona_mode: str = "residual") -> Any:
    """Shared-weights ``LocalSystem2Brain`` factory (Lean L0 v2 / NF4 / XGrammar / PersonaBank aware)."""
    return LocalSystem2Brain.factory(
        s2_model,
        "hf",
        temperature=0.0,
        max_new_tokens=max_new_tokens,
        use_chat_template=True,
        enable_thinking=False,
        use_prefix_cache=True,
        return_latent=True,
        compile_decode=compile_decode,
        use_teacher_formatter=True,
        prompt_mode=prompt_mode,
        quant=_quant_arg(quant),
        constrained=bool(constrained),
        persona_bank_path=persona_bank,
        style_alpha=float(style_alpha),
        affect_alpha=float(affect_alpha),
        persona_mode=persona_mode,
    )


def _s2_hidden_size(s2_model: str) -> int:
    """Best-effort S2 backbone width (``hidden_size``) from the HF config only; 1024 when unknown."""
    try:
        from transformers import AutoConfig
        cfg = AutoConfig.from_pretrained(s2_model)
        cfg = getattr(cfg, "text_config", None) or cfg
        return int(cfg.hidden_size)
    except Exception:  # noqa: BLE001 - offline / stub factories
        return 1024


def _merge_stats(dst: BrainStats, src: BrainStats) -> None:
    dst.calls += src.calls
    dst.parse_errors += src.parse_errors
    dst.illegal += src.illegal
    dst.fallbacks += src.fallbacks
    dst.latency_ms.extend(src.latency_ms)
    dst.prefix_cache_hits += src.prefix_cache_hits
    dst.prefix_cache_misses += src.prefix_cache_misses
    dst.prefill_tokens_saved += src.prefill_tokens_saved


def collect(
    out_path: Path,
    *,
    s2_model: str,
    episodes: int,
    seed: int,
    ticks: int = 120,
    min_npcs: int = 6,
    max_npcs: int = 14,
    routine_ratio: float = 0.25,
    world_split: str = "train",
    compile_decode: bool = True,
    max_new_tokens: int = 192,
    s2_factory: Optional[Any] = None,
    prompt_mode: str = "full",
    quant: Optional[str] = None,
    constrained: bool = False,
    persona_bank: Optional[str] = None,
    style_alpha: float = 0.0,
    affect_alpha: float = 0.0,
    persona_mode: str = "residual",
) -> dict[str, Any]:
    if seed < 60000:
        raise ValueError(f"seed={seed} < 60000: WP5 bridge data MUST use disjoint seeds >= 60000")
    if world_split != "train":
        raise ValueError(f"world_split={world_split!r} != 'train': holdout worlds are strictly forbidden")

    if prompt_mode not in PROMPT_MODES:
        raise ValueError(f"prompt_mode must be one of {PROMPT_MODES}, got {prompt_mode!r}")
    if s2_factory is None:
        s2_factory = make_s2_factory(
            s2_model, max_new_tokens=max_new_tokens, compile_decode=compile_decode, prompt_mode=prompt_mode,
            quant=quant, constrained=constrained, persona_bank=persona_bank, style_alpha=style_alpha,
            affect_alpha=affect_alpha, persona_mode=persona_mode,
        )

    h_bank_list: list[np.ndarray] = []
    agg_s2 = BrainStats()
    worlds_seen: set[str] = set()
    arrays_by_ep: list[dict[str, np.ndarray]] = []
    t_start = time.perf_counter()
    total_frames = 0
    total_lat_frames = 0

    for ep_i in range(episodes):
        t_ep = time.perf_counter()
        routine = is_routine_episode(ep_i, seed, routine_ratio)
        builder = build_routine_episode if routine else build_episode
        h, _director, spec = builder(
            ep_i, seed, ticks, min_npcs, max_npcs, kv_audit_every=max(60, ticks),
            canon_mix=True, world_split="train",
        )
        if spec.world_id in HOLDOUT_WORLDS:
            raise RuntimeError(f"Holdout world leakage detected: {spec.world_id}")
        if spec.world_id:
            worlds_seen.add(spec.world_id)

        # Swap in real LocalSystem2Brain + TeacherPromptFormatter + BridgeRecordingSystem1
        s2_brain = s2_factory(seed + ep_i)
        h.s2 = s2_brain
        h.formatter = TeacherPromptFormatter(canon=True, prompt_mode=prompt_mode)
        inner_s1 = h.s1 if isinstance(h.s1, HumanPriorSystem1) else HumanPriorSystem1(seed + ep_i)
        rec = BridgeRecordingSystem1(inner_s1)
        h.s1 = rec

        def _on_latent(npc_id: str, tick: int, h_vec: Any, harness: Any = h, recorder: BridgeRecordingSystem1 = rec) -> None:
            hid = len(h_bank_list)
            h_bank_list.append(np.asarray(h_vec, dtype=np.float32).reshape(-1))
            lat_t = int(harness.agents[npc_id].bus.latency_ticks)
            recorder.queue_latent(npc_id, hid, tick, tick + lat_t)

        s2_brain.on_latent = _on_latent
        h.run(ticks)
        _merge_stats(agg_s2, s2_brain.stats)

        # Assemble per-NPC contiguous trajectories (identical chunk construction to data_gen.py)
        by_npc: dict[str, list[int]] = {}
        for idx, r in enumerate(rec.rows):
            by_npc.setdefault(r[0], []).append(idx)

        ep_obs, ep_cond, ep_chunks, ep_mask, ep_int = [], [], [], [], []
        ep_hidx, ep_has, ep_stale, ep_ep, ep_nid, ep_arch, ep_tick = [], [], [], [], [], [], []
        for npc_num, nid in enumerate(sorted(by_npc)):
            idxs = by_npc[nid]
            sub_rows = [rec.rows[j] for j in idxs]
            actions = [r[6] for r in sub_rows]
            facings = [r[2] for r in sub_rows]
            chunks, mask = _chunks(actions, facings)
            n_t = len(idxs)
            ep_obs.append(np.stack([rec.obs_rows[j] for j in idxs], axis=0))
            ep_cond.append(np.stack([rec.cond_rows[j] for j in idxs], axis=0))
            ep_chunks.append(chunks)
            ep_mask.append(mask)
            ep_int.append(np.array([1.0 if a.interrupt_triggered is not None else 0.0 for a in actions], dtype=np.float32))
            ep_hidx.append(np.array([r[4] for r in sub_rows], dtype=np.int32))
            ep_has.append(np.array([r[5] for r in sub_rows], dtype=np.float32))
            ep_stale.append(np.array([r[3] for r in sub_rows], dtype=np.float32))
            ep_ep.append(np.full(n_t, ep_i, dtype=np.int32))
            ep_nid.append(np.full(n_t, npc_num, dtype=np.int32))
            ep_arch.append(np.full(n_t, ARCH_INDEX[h.agents[nid].archetype], dtype=np.int32))
            ep_tick.append(np.array([r[1] for r in sub_rows], dtype=np.int32))

        ep_cond_arr = np.concatenate(ep_cond, axis=0).astype(np.float32)
        ep_has_arr = np.concatenate(ep_has, axis=0).astype(np.float32)
        ep_dict = {
            "obs": np.concatenate(ep_obs, axis=0).astype(np.float32),
            "cond": ep_cond_arr,
            "action_chunks": np.concatenate(ep_chunks, axis=0).astype(np.float32),
            "chunk_mask": np.concatenate(ep_mask, axis=0).astype(np.float32),
            "interrupt_label": np.concatenate(ep_int, axis=0).astype(np.float32),
            "h_idx": np.concatenate(ep_hidx, axis=0).astype(np.int32),
            "has_latent": ep_has_arr,
            "staleness_ms": np.concatenate(ep_stale, axis=0).astype(np.float32),
            "intent_idx": ep_cond_arr[:, COND_LAYOUT["intent"]].argmax(axis=-1).astype(np.int64),
            "stance": ep_cond_arr[:, COND_LAYOUT["stance"]].astype(np.float32),
            "episode_ids": np.concatenate(ep_ep, axis=0).astype(np.int32),
            "npc_ids": np.concatenate(ep_nid, axis=0).astype(np.int32),
            "archetype_ids": np.concatenate(ep_arch, axis=0).astype(np.int32),
            "ticks": np.concatenate(ep_tick, axis=0).astype(np.int32),
        }
        arrays_by_ep.append(ep_dict)
        n_f = int(ep_cond_arr.shape[0])
        n_lat = int((ep_has_arr > 0.5).sum())
        total_frames += n_f
        total_lat_frames += n_lat

        if (ep_i + 1) % 5 == 0 or ep_i == 0 or ep_i == episodes - 1:
            elapsed = time.perf_counter() - t_start
            eta_s = (elapsed / (ep_i + 1)) * (episodes - ep_i - 1)
            print(
                f"  [ep {ep_i + 1:3d}/{episodes}] kind={'rout' if routine else 'cris'} world={spec.world_id} "
                f"frames={total_frames:7d} (has_lat={100*total_lat_frames/max(1,total_frames):.1f}%) "
                f"h_bank={len(h_bank_list):4d} s2_ms={agg_s2.mean_latency_ms:.0f}ms "
                f"hit={agg_s2.prefix_cache_hit_rate*100:.0f}% ep={time.perf_counter()-t_ep:.1f}s eta={eta_s/60:.1f}m",
                flush=True,
            )

    merged = {k: np.concatenate([d[k] for d in arrays_by_ep], axis=0) for k in arrays_by_ep[0]}
    if h_bank_list:
        h_bank = np.stack(h_bank_list, axis=0).astype(np.float32)
    else:  # no S2 latent at all: keep the backbone width so train_bridge still infers the right s2_dim
        h_bank = np.zeros((1, _s2_hidden_size(s2_model)), dtype=np.float32)
    merged["h_bank"] = h_bank

    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **merged)
    audit = {
        "out": str(out_path),
        "seed": seed,
        "world_split": world_split,
        "episodes": episodes,
        "ticks": ticks,
        "min_npcs": min_npcs,
        "max_npcs": max_npcs,
        "routine_ratio": routine_ratio,
        "prompt_mode": prompt_mode,
        "quant": quant or "none",
        "constrained": bool(constrained),
        "persona_bank": persona_bank,
        "style_alpha": style_alpha,
        "affect_alpha": affect_alpha,
        "persona_mode": persona_mode,
        "frames": int(total_frames),
        "has_latent_frames": int(total_lat_frames),
        "has_latent_ratio": round(total_lat_frames / max(1, total_frames), 4),
        "h_bank_vectors": int(h_bank.shape[0]),
        "h_dim": int(h_bank.shape[1]),
        "worlds_seen": sorted(worlds_seen),
        "holdout_leakage": sorted(worlds_seen & HOLDOUT_WORLDS),
        "s2_stats": agg_s2.to_dict(),
        "elapsed_s": round(time.perf_counter() - t_start, 2),
    }
    audit_path = out_path.with_suffix(".audit.json")
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Saved {out_path} ({total_frames} frames, {h_bank.shape[0]} real h_t vectors, {audit['elapsed_s']:.1f}s)", flush=True)
    return audit


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--s2-model", default="checkpoints/wp4/s2_grpo_merged")
    ap.add_argument("--out-train", type=Path, default=ROOT / "data" / "wp5_bridge_train.npz")
    ap.add_argument("--out-val", type=Path, default=ROOT / "data" / "wp5_bridge_val.npz")
    ap.add_argument("--train-episodes", type=int, default=90)
    ap.add_argument("--val-episodes", type=int, default=16)
    ap.add_argument("--train-seed", type=int, default=60000)
    ap.add_argument("--val-seed", type=int, default=70000)
    ap.add_argument("--ticks", type=int, default=120)
    ap.add_argument("--min-npcs", type=int, default=6)
    ap.add_argument("--max-npcs", type=int, default=14)
    ap.add_argument("--routine-ratio", type=float, default=0.25)
    ap.add_argument("--compile-decode", action="store_true")
    ap.add_argument("--max-new-tokens", type=int, default=192)
    ap.add_argument("--prompt-mode", choices=PROMPT_MODES, default="full",
                    help="System-2 prompt layout: full L0 (default) or Lean L0 v2 (role_boundary)")
    ap.add_argument("--quant", choices=QUANT_CHOICES, default="none", help="S2 weight quantisation (nf4 = 4-bit)")
    ap.add_argument("--constrained", action="store_true", help="XGrammar JSON-schema constrained S2 decoding")
    ap.add_argument("--persona-bank", default=None, help="PersonaBank .pt for activation steering")
    ap.add_argument("--style-alpha", type=float, default=0.0)
    ap.add_argument("--affect-alpha", type=float, default=0.0)
    ap.add_argument("--persona-mode", choices=PERSONA_MODE_CHOICES, default="residual")
    args = ap.parse_args(argv)

    s2_kw = dict(prompt_mode=args.prompt_mode, quant=args.quant, constrained=args.constrained,
                 persona_bank=args.persona_bank, style_alpha=args.style_alpha, affect_alpha=args.affect_alpha,
                 persona_mode=args.persona_mode)
    s2_factory = make_s2_factory(args.s2_model, max_new_tokens=args.max_new_tokens,
                                 compile_decode=args.compile_decode, **s2_kw)
    print(f"=== Collecting WP5 Bridge Train Dataset ({args.train_episodes} eps, seed={args.train_seed}) ===", flush=True)
    tr_audit = collect(
        args.out_train, s2_model=args.s2_model, episodes=args.train_episodes, seed=args.train_seed,
        ticks=args.ticks, min_npcs=args.min_npcs, max_npcs=args.max_npcs, routine_ratio=args.routine_ratio,
        compile_decode=args.compile_decode, max_new_tokens=args.max_new_tokens, s2_factory=s2_factory,
        **s2_kw,
    )
    val_audit = None
    if args.val_episodes > 0:
        print(f"\n=== Collecting WP5 Bridge Val Dataset ({args.val_episodes} eps, seed={args.val_seed}) ===", flush=True)
        val_audit = collect(
            args.out_val, s2_model=args.s2_model, episodes=args.val_episodes, seed=args.val_seed,
            ticks=args.ticks, min_npcs=args.min_npcs, max_npcs=args.max_npcs, routine_ratio=args.routine_ratio,
            compile_decode=args.compile_decode, max_new_tokens=args.max_new_tokens, s2_factory=s2_factory,
        **s2_kw,
        )
    print(json.dumps({"train": tr_audit, "val": val_audit}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

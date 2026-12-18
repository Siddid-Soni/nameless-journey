#!/usr/bin/env python3
"""One-time offline exporter: converts PyTorch checkpoints & Saltmere canon pack into
zero-Python binary/JSON runtime assets under ``game/assets/runtime/``.

Run once whenever checkpoints or canon pack change:
    .venv-ml/bin/python scripts/export_rust_assets.py
"""
from __future__ import annotations

import json
import struct
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch

from npc_bench.canon_pack import get_world
from npc_bench.persona_bank import AFFECT_KEYS, CANON_STYLES, PersonaBank


OUT_DIR = REPO_ROOT / "game" / "assets" / "runtime"


def _write_f32(f, t: torch.Tensor) -> None:
    arr = np.ascontiguousarray(t.detach().cpu().float().numpy(), dtype="<f4")
    f.write(arr.tobytes())


def export_s1(src: Path, dst: Path) -> None:
    payload = torch.load(src, map_location="cpu", weights_only=False)
    dims = payload["dims"]
    cfg = payload["config"]
    sd = payload["state_dict"]
    extra = payload.get("extra") or {}
    metrics = payload.get("metrics") or {}
    threshold = float(
        extra.get("interrupt_threshold")
        or metrics.get("calibrated_threshold")
        or 0.98
    )
    interrupt_width = int(sd["interrupt.net.0.weight"].shape[0])

    keys = [
        "obs_mean",
        "obs_std",
        "cond_mean",
        "cond_std",
        "inp.0.weight",
        "inp.0.bias",
        "film_in.proj.weight",
        "film_in.proj.bias",
        "cell.weight_ih",
        "cell.weight_hh",
        "cell.bias_ih",
        "cell.bias_hh",
        "film_out.proj.weight",
        "film_out.proj.bias",
        "step_head.weight",
        "step_head.bias",
        "chunk_head.weight",
        "chunk_head.bias",
        "interrupt.net.0.weight",
        "interrupt.net.0.bias",
        "interrupt.net.2.weight",
        "interrupt.net.2.bias",
    ]

    with dst.open("wb") as f:
        f.write(b"SMRS1V01")
        f.write(
            struct.pack(
                "<6If",
                int(dims["obs_dim"]),
                int(dims["cond_dim"]),
                int(dims["action_dim"]),
                int(dims["chunk_len"]),
                int(cfg["hidden"]),
                interrupt_width,
                threshold,
            )
        )
        for k in keys:
            _write_f32(f, sd[k])
    print(f"[export] S1 GRU+FiLM -> {dst} ({dst.stat().st_size:,} bytes, thr={threshold})")


def export_bridge(src: Path, dst: Path) -> None:
    payload = torch.load(src, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    sd = payload["state_dict"]

    keys = [
        "h_norm.weight",
        "h_norm.bias",
        "h_proj.weight",
        "h_proj.bias",
        "b_norm.weight",
        "b_norm.bias",
        "mix_proj.weight",
        "mix_proj.bias",
        "m_norm.weight",
        "m_norm.bias",
        "delta_head.weight",
        "delta_head.bias",
    ]
    with dst.open("wb") as f:
        f.write(b"SMRBRV01")
        f.write(
            struct.pack(
                "<6I",
                int(cfg["s2_dim"]),
                int(cfg["cond_dim"]),
                int(cfg["s1_hidden"]),
                int(cfg["bottleneck"]),
                int(cfg["mix_dim"]),
                int(cfg["pe_dim"]),
            )
        )
        for k in keys:
            _write_f32(f, sd[k])
    print(f"[export] LatentBridge -> {dst} ({dst.stat().st_size:,} bytes)")


def export_persona_bank(src: Path, dst: Path) -> None:
    bank = PersonaBank.load(src, map_location="cpu")
    styles = [s for s in CANON_STYLES if s in bank.style_vectors]
    affects = [a for a in AFFECT_KEYS if a in bank.affect_vectors]
    has_base = bool(bank.base_lived)

    meta = {
        "model_name": bank.model_name,
        "hidden_size": int(bank.hidden_size),
        "target_layers": [int(l) for l in bank.target_layers],
        "base_alpha": float(bank.base_alpha),
        "has_base_lived": has_base,
        "styles": styles,
        "affects": affects,
        "vector_norms": {
            k: {str(l): float(v) for l, v in d.items()}
            for k, d in bank.vector_norms.items()
        },
    }
    meta_bytes = json.dumps(meta, separators=(",", ":")).encode("utf-8")

    with dst.open("wb") as f:
        f.write(b"SMRPBV01")
        f.write(struct.pack("<I", len(meta_bytes)))
        f.write(meta_bytes)
        if has_base:
            for l in bank.target_layers:
                vec = bank.base_lived.get(l, torch.zeros(bank.hidden_size))
                _write_f32(f, vec)
        for s in styles:
            for l in bank.target_layers:
                vec = bank.style_vectors[s].get(l, torch.zeros(bank.hidden_size))
                _write_f32(f, vec)
        for a in affects:
            for l in bank.target_layers:
                vec = bank.affect_vectors[a].get(l, torch.zeros(bank.hidden_size))
                _write_f32(f, vec)
    print(f"[export] PersonaBank -> {dst} ({dst.stat().st_size:,} bytes)")


def export_canon(dst: Path) -> None:
    w = get_world("saltmere_wharf")

    def ser_persona(p) -> dict:
        return {
            "bravery": float(p.bravery),
            "vigilance": float(p.vigilance),
            "sociability": float(p.sociability),
            "talkativeness": float(p.talkativeness),
            "irritability": float(p.irritability),
            "curiosity": float(p.curiosity),
            "caution": float(p.caution),
            "loyalty": float(p.loyalty),
            "pace": float(p.pace),
            "linger": float(p.linger),
        }

    def ser_routine(r) -> dict:
        return {
            "activity_type": r.activity_type,
            "purpose": r.purpose,
            "dwell_s": float(r.dwell_s),
            "retreat_on_beats": list(r.retreat_on_beats),
        }

    def ser_tie(t) -> dict:
        return {
            "target_card_id": t.target_card_id,
            "relation_type": t.relation_type,
            "trust": float(t.trust),
            "fear": float(t.fear),
            "grudge": float(t.grudge),
            "note": t.note,
        }

    def ser_card(c) -> dict:
        return {
            "card_id": c.card_id,
            "name": c.name,
            "role_title": c.role_title,
            "archetype": c.archetype.value,
            "voice_rules": list(c.voice_rules),
            "personal_stake": c.personal_stake,
            "persona": ser_persona(c.persona),
            "ties": [ser_tie(t) for t in c.ties],
            "polarity": int(c.polarity),
            "disposition": c.disposition,
            "speech_style": c.speech_style,
            "stake_kind": c.stake_kind,
            "rank": int(c.rank),
            "tic": c.tic,
            "variant_of": c.variant_of,
            "routine": [ser_routine(r) for r in c.routine],
            "pace": float(c.pace),
            "linger": float(c.linger),
        }

    def ser_spot(sp) -> dict:
        return {
            "spot_id": sp.spot_id,
            "activity_type": sp.activity_type,
            "pos": [float(sp.pos[0]), float(sp.pos[1])],
            "capacity": int(sp.capacity),
            "sheltered": bool(sp.sheltered),
            "social_density": float(sp.social_density),
            "allowed_roles": [a.value if hasattr(a, "value") else str(a) for a in sp.allowed_roles],
        }

    data = {
        "world_id": w.world_id,
        "title": w.title,
        "split": w.split,
        "setting_summary": w.setting_summary,
        "active_tension": w.active_tension,
        "local_taboos_or_laws": list(w.local_taboos_or_laws),
        "public_facts": list(w.public_facts),
        "forbidden_out_of_canon_terms": list(w.forbidden_out_of_canon_terms),
        "signature_terms": list(w.signature_terms),
        "factions": {
            arch.value: {
                "faction_name": fc.faction_name,
                "short_tag": fc.short_tag,
                "public_duty": fc.public_duty,
                "attitude_toward_strangers": fc.attitude_toward_strangers,
                "rival_faction": fc.rival_faction,
                "jargon_terms": list(fc.jargon_terms),
            }
            for arch, fc in w.factions.items()
        },
        "roster": [ser_card(c) for c in w.roster],
        "spare_names": list(w.spare_names),
        "slots": dict(w.slots),
        "activity_spots": [ser_spot(sp) for sp in w.activity_spots],
        "beat_notes": dict(w.beat_notes),
        "beat_words": dict(w.beat_words),
        "spot_nouns": dict(w.spot_nouns),
        "tier": w.tier,
    }
    dst.write_text(json.dumps(data, indent=2), encoding="utf-8")
    print(f"[export] WorldCanon(saltmere_wharf) -> {dst} ({dst.stat().st_size:,} bytes, {len(w.roster)} cards)")


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    export_s1(
        REPO_ROOT / "checkpoints" / "exp_bridge_v3" / "s1_v3_bridged.pt",
        OUT_DIR / "s1_v3_bridged.bin",
    )
    export_bridge(
        REPO_ROOT / "checkpoints" / "exp_bridge_v3" / "bridge_v3_s3b.pt",
        OUT_DIR / "bridge_v3_s3b.bin",
    )
    export_persona_bank(
        REPO_ROOT / "checkpoints" / "exp_qwen3_4b_v4_cal" / "persona_bank_v4.pt",
        OUT_DIR / "persona_bank_v4.bin",
    )
    export_canon(OUT_DIR / "(game/content/*.json)")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Verify numerical parity between PyTorch HF NF4 and llama.cpp Q4_K_M:
  1. Tokenizer exact match on 10 Saltmere prompts
  2. Unsteered & PersonaBank-steered hidden-state cosine similarity (target > 0.98)
  3. PersonaBank cvec layer-indexing proof (il_start=16..25 vs 17..26 delta-h & delta-logits alignment)
  4. LatentFiLMBridge (bridge_v3_s3b.pt) output delta parity (HF h_t vs GGUF h_t)
  5. Constrained JSON decode + streaming + KV prefix cache + tok/s benchmark
"""
from __future__ import annotations

import gc
import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.bridge import LatentFiLMBridge, _BridgeNumpy
from npc_bench.persona_bank import CANON_STYLES, PersonaBank
from npc_bench.s2_data_pipeline import TeacherPromptFormatter, parse_sample
from npc_bench.s2_llamacpp import SaltmereLlamaRuntime, build_cvec_buffer
from npc_bench.s2_local_brain import LocalSystem2Brain, request_messages

NF4_PATH = ROOT / "checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_nf4"
GGUF_PATH = ROOT / "checkpoints/exp_qwen3_4b_v4_cal/s2_dpo_v4_cal_q4km.gguf"
BANK_PATH = ROOT / "checkpoints/exp_qwen3_4b_v4_cal/persona_bank_v4.pt"
BRIDGE_PATH = ROOT / "checkpoints/exp_bridge_v3/bridge_v3_s3b.pt"


def cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    a = np.asarray(a, dtype=np.float64).reshape(-1)
    b = np.asarray(b, dtype=np.float64).reshape(-1)
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-12 or nb < 1e-12:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def collect_saltmere_requests(n: int = 10) -> list[tuple[str, str, Any, list[dict[str, str]]]]:
    from game.backend.engine import SaltmereGameEngine

    eng = SaltmereGameEngine(backend="fast-mock", repo_root=ROOT, seed=42)
    h = eng.built.harness
    w = eng.built.world
    for _ in range(2):
        h.step()
    utterances = [
        "Got any cheap grain or herring before curfew?",
        "Who owns that iron bonded shed by the pier?",
        "Step aside, watchman, I have courier business.",
        "I heard smugglers use the eastern pier after dusk.",
        "Can you mark the tavern on my harbor map?",
        "Here's four silver if you look the other way.",
        "Why is everyone in the ration line so edgy tonight?",
        "Show me your wares — I need rope and lamp oil.",
        "My brother Teodric vanished near the quay last week.",
        "Easy now, I'm not looking for trouble on the wharf.",
    ]
    nids = list(eng.built.cards_by_npc.keys())
    out = []
    pb = w.bodies["player"]
    for i in range(n):
        nid = nids[i % len(nids)]
        card = eng.built.cards_by_npc[nid]
        nb = w.bodies[nid]
        pb.x, pb.y = nb.x - 1.5, nb.y
        h.say("player", utterances[i % len(utterances)], {"salience": 0.85}, addressed_to=nid)
        with eng.s2_proxy.suppress(nid):
            h.step()
        a = h.agents[nid]
        req = eng._build_s2_request(a, force_tier0=True)
        msgs = request_messages(req)
        out.append((nid, card.speech_style, req, msgs))
    return out


def main() -> int:
    print("=== Collecting 10 Saltmere prompts ===", flush=True)
    items = collect_saltmere_requests(10)
    for i, (nid, style, _req, _msgs) in enumerate(items):
        print(f"  [{i}] {nid:16s} style={style}")

    # ------------------------------------------------------------------
    # Phase 1: HF NF4 reference (single forward + greedy constrained decode)
    # ------------------------------------------------------------------
    print("\n=== Phase 1: PyTorch HF NF4 Reference ===", flush=True)
    hf_brain = LocalSystem2Brain(
        str(NF4_PATH),
        backend="hf",
        temperature=0.0,
        max_new_tokens=160,
        constrained=True,
        constrain_legal_actions=True,
        use_chat_template=True,
        enable_thinking=False,
        use_prefix_cache=True,
        return_latent=True,
        prompt_mode="lean",
        quant=None,
        persona_bank_path=str(BANK_PATH),
        style_alpha=0.5,
        affect_alpha=0.0,
        persona_mode="residual",
    )
    model, tok = hf_brain._load_hf()
    backbone, lm_head = hf_brain._get_backbone_and_head(model)
    ctrl = hf_brain._persona_controller

    prompt_strs = [hf_brain._format_hf_prompt(msgs, tok) for _, _, _, msgs in items]
    hf_token_ids = [tok.encode(p, add_special_tokens=False) for p in prompt_strs]

    # Single-forward prompt-end hidden state & logits: unsteered vs steered (style_alpha=0.5)
    hf_h_base: list[np.ndarray] = []
    hf_logits_base: list[np.ndarray] = []
    hf_h_steered: list[np.ndarray] = []
    hf_logits_steered: list[np.ndarray] = []

    with torch.inference_mode():
        for i, ((nid, style, _req, _msgs), fids) in enumerate(zip(items, hf_token_ids)):
            t_in = torch.tensor([fids], dtype=torch.long, device=model.device)
            ctrl.clear()
            out_b = backbone(input_ids=t_in, use_cache=False)
            hb = out_b.last_hidden_state[0, -1, :].float()
            lb = lm_head(hb.to(out_b.last_hidden_state.dtype)).float()
            hf_h_base.append(hb.cpu().numpy())
            hf_logits_base.append(lb.cpu().numpy())

            ctrl.set_context(style, style_alpha=0.5, affect_alpha=0.0, mode="residual")
            out_s = backbone(input_ids=t_in, use_cache=False)
            hs = out_s.last_hidden_state[0, -1, :].float()
            ls = lm_head(hs.to(out_s.last_hidden_state.dtype)).float()
            hf_h_steered.append(hs.cpu().numpy())
            hf_logits_steered.append(ls.cpu().numpy())
            ctrl.clear()

    # Full greedy constrained decode (with PersonaBank + prefix cache) on all 10 prompts
    t0 = time.perf_counter()
    hf_outs: list[str] = []
    hf_hts: list[np.ndarray] = []
    hf_times_ms: list[float] = []
    for nid, style, _req, msgs in items:
        ts = time.perf_counter()
        raw = hf_brain.generate([msgs], npc_tags=[nid])[0]
        hf_times_ms.append((time.perf_counter() - ts) * 1000.0)
        hf_outs.append(raw)
        hf_hts.append(np.asarray(hf_brain.last_hidden_vec, dtype=np.float32))
    hf_total_s = time.perf_counter() - t0
    print(f"HF NF4 10-prompt greedy decode: total={hf_total_s:.2f}s, mean={np.mean(hf_times_ms):.0f}ms, "
          f"prefix_hits={hf_brain.stats.prefix_cache_hits}/{hf_brain.stats.prefix_cache_hits + hf_brain.stats.prefix_cache_misses}", flush=True)

    # Free HF model VRAM completely before loading llama.cpp
    del model, backbone, lm_head, ctrl, hf_brain
    gc.collect()
    torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # Phase 2: llama.cpp Q4_K_M parity
    # ------------------------------------------------------------------
    print("\n=== Phase 2: llama.cpp Q4_K_M Verification ===", flush=True)
    ll_brain = LocalSystem2Brain(
        str(GGUF_PATH),
        backend="llamacpp",
        temperature=0.0,
        max_new_tokens=160,
        constrained=True,
        constrain_legal_actions=True,
        use_chat_template=True,
        enable_thinking=False,
        use_prefix_cache=True,
        return_latent=True,
        prompt_mode="lean",
        persona_bank_path=str(BANK_PATH),
        style_alpha=0.5,
        affect_alpha=0.0,
        persona_mode="residual",
    )
    rt: SaltmereLlamaRuntime = ll_brain._load_llamacpp()
    bank: PersonaBank = ll_brain._persona_bank_cpu

    # 2a. Tokenizer exact match check
    tok_exact = 0
    for i, (pstr, hf_ids) in enumerate(zip(prompt_strs, hf_token_ids)):
        ll_ids = rt.tokenize(pstr, add_special=False, parse_special=True)
        if ll_ids == hf_ids:
            tok_exact += 1
        else:
            print(f"  [WARN] prompt {i} token mismatch: len(hf)={len(hf_ids)} vs len(ll)={len(ll_ids)}")
    print(f"Tokenizer exact match: {tok_exact}/{len(items)}")

    # 2b. Single-forward prompt-end hidden-state + PersonaBank cvec indexing check
    base_cos: list[float] = []
    steered_cos: list[float] = []
    delta_h_cos_16_25: list[float] = []
    delta_l_cos_16_25: list[float] = []
    delta_h_cos_17_26: list[float] = []
    delta_l_cos_17_26: list[float] = []

    for i, ((nid, style, _req, _msgs), fids) in enumerate(zip(items, hf_token_ids)):
        # Unsteered
        rt.clear_prefix_cache()
        rt.clear_persona()
        rt.eval_tokens(fids, pos_start=0, seq_id=0, want_output=True)
        hb_ll = rt.copy_embd()
        lb_ll = rt.copy_logits()
        base_cos.append(cos_sim(hf_h_base[i], hb_ll))

        # Steered (0-based il_start=16, il_end=25)
        rt.clear_prefix_cache()
        rt.apply_persona(bank, {"speech_style": style}, style_alpha=0.5, affect_alpha=0.0)
        rt.eval_tokens(fids, pos_start=0, seq_id=0, want_output=True)
        hs_ll = rt.copy_embd()
        ls_ll = rt.copy_logits()
        steered_cos.append(cos_sim(hf_h_steered[i], hs_ll))
        delta_h_cos_16_25.append(cos_sim(hf_h_steered[i] - hf_h_base[i], hs_ll - hb_ll))
        delta_l_cos_16_25.append(cos_sim(hf_logits_steered[i] - hf_logits_base[i], ls_ll - lb_ll))

        # Control test: shifted 1-based il_start=17, il_end=26 (to prove 16..25 is strictly better!)
        if i < 3:
            buf_orig, _, _ = build_cvec_buffer(bank, rt.n_layer, style, style_alpha=0.5, affect_alpha=0.0)
            buf_shift = np.zeros((rt.n_layer - 1, rt.n_embd), dtype=np.float32)
            # shift layers 16..25 -> 17..26
            orig_2d = buf_orig.reshape(rt.n_layer - 1, rt.n_embd)
            for l in range(16, 26):
                buf_shift[l] = orig_2d[l - 1]
            buf_shift_flat = np.ascontiguousarray(buf_shift.reshape(-1))
            import ctypes
            rt.clear_prefix_cache()
            rt._lib.sl_set_cvec(
                rt._handle,
                buf_shift_flat.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
                buf_shift_flat.size,
                17,
                26,
            )
            rt._cvec_active = True
            rt.eval_tokens(fids, pos_start=0, seq_id=0, want_output=True)
            hs_17 = rt.copy_embd()
            ls_17 = rt.copy_logits()
            delta_h_cos_17_26.append(cos_sim(hf_h_steered[i] - hf_h_base[i], hs_17 - hb_ll))
            delta_l_cos_17_26.append(cos_sim(hf_logits_steered[i] - hf_logits_base[i], ls_17 - lb_ll))
            rt.clear_persona()

    print(f"Prompt-end h_last cosine sim (unsteered, n=10): mean={np.mean(base_cos):.5f}, min={np.min(base_cos):.5f}")
    print(f"Prompt-end h_last cosine sim (steered,   n=10): mean={np.mean(steered_cos):.5f}, min={np.min(steered_cos):.5f}")
    print(f"PersonaBank delta_h cos [16..25] (n=10): mean={np.mean(delta_h_cos_16_25):.5f} vs shifted [17..26] (n=3): mean={np.mean(delta_h_cos_17_26):.5f}")
    print(f"PersonaBank delta_logits cos [16..25]:   mean={np.mean(delta_l_cos_16_25):.5f} vs shifted [17..26]:       mean={np.mean(delta_l_cos_17_26):.5f}")

    # 2c. Full greedy constrained decode (with PersonaBank + prefix cache + live say stream)
    rt.clear_prefix_cache()
    ll_outs: list[str] = []
    ll_hts: list[np.ndarray] = []
    ll_times_ms: list[float] = []
    ll_tok_counts: list[int] = []
    stream_ok = 0
    json_ok = 0

    t0 = time.perf_counter()
    for nid, style, _req, msgs in items:
        streamed: list[str] = []
        ts = time.perf_counter()
        raw = ll_brain.generate([msgs], npc_tags=[nid], on_say_token=lambda _t, d: streamed.append(d))[0]
        dt_ms = (time.perf_counter() - ts) * 1000.0
        ll_times_ms.append(dt_ms)
        ll_outs.append(raw)
        ll_hts.append(np.asarray(ll_brain.last_hidden_vec, dtype=np.float32))
        ll_tok_counts.append(len(rt.tokenize(raw, add_special=False, parse_special=False)))
        parsed, err = parse_sample(raw)
        if parsed is not None:
            json_ok += 1
            if parsed.get("mode") == "speak" and parsed.get("say"):
                if "".join(streamed) == parsed["say"]:
                    stream_ok += 1
                else:
                    print(f"  [WARN] stream mismatch for {nid}: streamed={''.join(streamed)!r} vs parsed={parsed['say']!r}")
            else:
                stream_ok += 1
        else:
            print(f"  [WARN] JSON parse failed for {nid}: {err} | raw={raw[:120]!r}")
    ll_total_s = time.perf_counter() - t0
    total_gen_toks = sum(ll_tok_counts)
    print(f"\nllama.cpp Q4_K_M 10-prompt greedy decode:")
    print(f"  total={ll_total_s:.2f}s, mean={np.mean(ll_times_ms):.0f}ms, p50={np.median(ll_times_ms):.0f}ms, "
          f"effective={total_gen_toks / ll_total_s:.1f} tok/s (incl prefill+grammar+h_t)")
    print(f"  JSON valid={json_ok}/{len(items)}, live say stream exact={stream_ok}/{len(items)}")
    print(f"  prefix_hits={ll_brain.stats.prefix_cache_hits}/{ll_brain.stats.prefix_cache_hits + ll_brain.stats.prefix_cache_misses}, "
          f"tokens_saved={ll_brain.stats.prefill_tokens_saved}")
    print(f"  speedup vs HF NF4: {hf_total_s / ll_total_s:.2f}x")

    # 2d. Decode-pooled h_t parity + LatentFiLMBridge delta parity
    ht_cos = [cos_sim(a, b) for a, b in zip(hf_hts, ll_hts)]
    print(f"\nDecode-pooled h_t cosine sim (HF vs GGUF, n=10): mean={np.mean(ht_cos):.5f}, min={np.min(ht_cos):.5f}")

    ckpt = torch.load(str(BRIDGE_PATH), map_location="cpu", weights_only=False)
    cfg = ckpt.get("bridge_config") or ckpt.get("config") or {}
    bridge = LatentFiLMBridge(**{k: v for k, v in cfg.items() if k in (
        "s2_dim", "cond_dim", "s1_hidden", "bottleneck", "mix_dim", "pe_dim", "dropout", "n_intents", "stance_dim"
    )})
    bridge.load_state_dict(ckpt.get("bridge_state_dict") or ckpt["state_dict"])
    bridge.eval()
    bnp = _BridgeNumpy(bridge)

    br_cos: list[float] = []
    br_l2: list[float] = []
    for hb, hl in zip(hf_hts, ll_hts):
        zh_hf = bnp.encode_h(hb)
        zh_ll = bnp.encode_h(hl)
        d_hf = bnp.deltas_from_zh(zh_hf, np.array([150.0], dtype=np.float32))
        d_ll = bnp.deltas_from_zh(zh_ll, np.array([150.0], dtype=np.float32))
        br_cos.append(cos_sim(d_hf, d_ll))
        br_l2.append(float(np.linalg.norm(d_hf - d_ll) / max(1e-6, float(np.linalg.norm(d_hf)))))
    print(f"LatentFiLMBridge FiLM-delta cosine sim (HF h_t vs GGUF h_t): mean={np.mean(br_cos):.5f}, min={np.min(br_cos):.5f}, mean rel L2={np.mean(br_l2):.4f}")

    # Show 3 sample side-by-side outputs
    print("\n=== Sample Outputs (HF NF4 vs llama.cpp Q4_K_M) ===")
    for i in range(3):
        nid, style, _, _ = items[i]
        print(f"[{i}] {nid} ({style}):")
        print(f"  HF:   {hf_outs[i][:160]}")
        print(f"  LLAMA:{ll_outs[i][:160]}")

    rt.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

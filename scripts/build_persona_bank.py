#!/usr/bin/env python3
"""Build a swappable 5-style + dynamic-affect PersonaBank (activation steering) for the local System-2 brain.

    .venv-ml/bin/python scripts/build_persona_bank.py --model checkpoints/wp4/s2_sft_merged --quant none \
        --train-jsonl data/s2_lean_train.jsonl --max-per-style 80 --rank 4 --layers auto \
        --out checkpoints/wp4/persona_bank.pt

From TRAIN-world rows only (hard abort, exit 3, if any row's ``meta.world_id`` is an ``eval_holdout`` world or
missing), it collects mean completion-span hidden activations at the target decoder layers plus mean
``mlp.down_proj`` input activations, then derives:

1. per speech style: ``v_style[l] = normalize(mu_style[l] - mu_global[l])`` (``mu_global`` = mean of the five style
   means) and a ridge-projected rank-``r`` ``down_proj`` delta ``(A, B)`` with ``(A @ B) @ x_mlp ~= delta_h`` and
   neutral-English nullspace damping;
2. ``impatience_stress``: high-friction (``patience < 0.7`` or ``stress > 0.35`` or hostile memory) minus calm rows;
3. ``warmth_trust``: duty-bound (``polarity > 0``) minus self-interested (``polarity < 0``) rows;
4. ``base_lived``: all sampled NPC completions minus neutral English (stored with ``base_alpha = 0``).

A Neutral-English KL preservation check (4 passages: weather, science, everyday, history) sweeps
``alpha in (0, 0.25, 0.5, 0.75, 1, 1.5, 2)`` and records ``KL(P_base || P_steered)`` and the perplexity delta in
``bank.calibration``, recommending the largest alpha whose worst-case KL stays below 0.05.  Writes the compact
``.pt`` bank and a readable ``persona_bank_report.json`` next to it.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from npc_bench.persona_bank import (  # noqa: E402
    AFFECT_KEYS,
    CANON_STYLES,
    PERSONA_BANK_FORMAT,
    is_calm,
    is_high_friction,
    middle_layers,
    parse_l3_persona_context,
)
from npc_bench.s2_local_brain import render_prompt, strip_stop  # noqa: E402

HARD_HOLDOUT_WORLDS: tuple[str, ...] = ("ashfall_waystation", "neighborhood_pharmacy", "night_shift_warehouse")
ALPHA_GRID: tuple[float, ...] = (0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0)
KL_THRESHOLD = 0.05
EXIT_HOLDOUT_LEAK = 3

#: Neutral English for the KL preservation check: zero NPC / world / game terms.
NEUTRAL_KL_PASSAGES: dict[str, str] = {
    "weather": ("A band of light rain is expected to move across the region this afternoon, followed by clearing "
                "skies in the evening. Temperatures will stay mild, and winds should ease overnight."),
    "science": ("Water boils at a lower temperature at high altitude because the air pressure is lower. "
                "Plants use sunlight to turn carbon dioxide and water into sugar, releasing oxygen."),
    "everyday": ("She made a cup of tea, opened the window, and read a few pages of her book before breakfast. "
                 "Later she walked to the library to return two novels and borrow a cookbook."),
    "history": ("The printing press spread quickly across Europe in the fifteenth century, making books cheaper "
                "and helping ideas travel faster. Literacy rates rose steadily over the following centuries."),
}
#: Separate neutral English used only for low-rank nullspace damping and the ``base_lived`` contrast (kept disjoint
#: from the KL passages so the preservation check stays honest).
NEUTRAL_DAMPING_PASSAGES: tuple[str, ...] = (
    "The train left the station on time and arrived a few minutes early.",
    "Mix the flour and butter, then add milk slowly until the dough is smooth.",
    "Most rivers flow toward the sea, carrying sand and small stones along the way.",
    "The museum opens at nine and offers free entry on the first Sunday of each month.",
    "He planted tomatoes along the fence and watered them every morning.",
    "A triangle has three sides, and its angles always add up to one hundred and eighty degrees.",
)


# --------------------------------------------------------------------------
# Pure-Python data handling
# --------------------------------------------------------------------------
def holdout_world_ids() -> set[str]:
    worlds = set(HARD_HOLDOUT_WORLDS)
    try:
        from npc_bench.canon_pack import list_world_ids
        worlds |= set(list_world_ids("eval_holdout", include_micro=True))
    except Exception:  # pragma: no cover - canon pack always importable in-repo
        pass
    return worlds


def row_world_id(row: Mapping[str, Any]) -> Optional[str]:
    meta = row.get("meta") if isinstance(row.get("meta"), Mapping) else {}
    w = meta.get("world_id") or row.get("world_id")
    return str(w) if w else None


def find_holdout_leaks(rows: Sequence[Mapping[str, Any]], holdout: Optional[set[str]] = None) -> dict[str, list[Any]]:
    """Rows whose ``meta.world_id`` is an eval-holdout world, and rows with no world provenance at all."""
    hold = holdout if holdout is not None else holdout_world_ids()
    leaks, missing = [], []
    for i, r in enumerate(rows):
        w = row_world_id(r)
        rid = r.get("id", i)
        if w is None:
            missing.append(rid)
        elif w in hold:
            leaks.append((rid, w))
    return {"holdout": leaks, "missing_world_id": missing}


def row_messages(row: Mapping[str, Any]) -> list[dict[str, str]]:
    msgs = row.get("messages") or row.get("prompt_messages") or []
    return [{"role": m["role"], "content": m["content"]} for m in msgs if m.get("role") in ("system", "user")]


def row_completion(row: Mapping[str, Any]) -> str:
    c = row.get("completion")
    if c is None:
        c = row.get("chosen_completion", "")
    if isinstance(c, Mapping):
        c = json.dumps(c, ensure_ascii=False)
    return strip_stop(str(c or "")).strip()


def row_context(row: Mapping[str, Any]) -> dict[str, Any]:
    user = "\n".join(m["content"] for m in row_messages(row) if m["role"] == "user")
    return parse_l3_persona_context(user)


def select_rows(rows: Sequence[Mapping[str, Any]], max_per_style: int, seed: int = 0
                ) -> dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]]:
    """Up to ``max_per_style`` rows per canon speech style (deterministic sample; rows need an L3 style + completion)."""
    by_style: dict[str, list[tuple[Mapping[str, Any], dict[str, Any]]]] = {s: [] for s in CANON_STYLES}
    for r in rows:
        ctx = row_context(r)
        style = ctx.get("speech_style")
        if style in by_style and row_completion(r):
            by_style[style].append((r, ctx))
    rng = random.Random(seed)
    out = {}
    for s in CANON_STYLES:
        items = list(by_style[s])
        rng.shuffle(items)
        out[s] = items[:max(0, int(max_per_style))]
    return out


def resolve_layers(spec: str, n_layers: int) -> list[int]:
    """``auto`` (middle 45%-70% of the decoder) or a comma list of indices / ``a-b`` ranges."""
    if spec.strip().lower() == "auto":
        return middle_layers(n_layers)
    out: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    bad = [l for l in out if not 0 <= l < n_layers]
    if bad:
        raise ValueError(f"layers {sorted(bad)} out of range for a {n_layers}-layer decoder")
    return sorted(out)


def recommend_alpha(sweep: Sequence[Mapping[str, Any]], threshold: float = KL_THRESHOLD) -> float:
    """Largest alpha whose worst-case (max over styles / passages) KL stays below ``threshold``."""
    best = 0.0
    for row in sorted(sweep, key=lambda r: float(r["alpha"])):
        if float(row["kl_max"]) < threshold:
            best = float(row["alpha"])
        else:
            break
    return best


# --------------------------------------------------------------------------
# Torch side
# --------------------------------------------------------------------------
class ActivationTap:
    """Captures decoder-layer outputs and ``mlp.down_proj`` inputs at ``layers`` for the latest forward."""

    def __init__(self, model: Any, layers: Sequence[int], capture_mlp: bool = True) -> None:
        from npc_bench.bridge import find_decoder_layers
        _path, decoder = find_decoder_layers(model)
        self.layers = list(layers)
        self.hidden: dict[int, Any] = {}
        self.mlp_in: dict[int, Any] = {}
        self._handles = []
        for l in self.layers:
            self._handles.append(decoder[l].register_forward_hook(self._hidden_hook(l)))
            down = getattr(getattr(decoder[l], "mlp", None), "down_proj", None)
            if capture_mlp and down is not None:
                self._handles.append(down.register_forward_hook(self._mlp_hook(l)))

    def _hidden_hook(self, l: int) -> Any:
        def hook(_m: Any, _a: Any, out: Any) -> None:
            h = out[0] if isinstance(out, tuple) else out
            self.hidden[l] = h.detach()
        return hook

    def _mlp_hook(self, l: int) -> Any:
        def hook(_m: Any, args: Any, _out: Any) -> None:
            self.mlp_in[l] = args[0].detach()
        return hook

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()


def _format_prompt(messages: Sequence[Mapping[str, str]], tok: Any, chat_template: bool, enable_thinking: bool) -> str:
    if chat_template and getattr(tok, "chat_template", None):
        try:
            return str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True,
                                               enable_thinking=enable_thinking))
        except TypeError:
            return str(tok.apply_chat_template(list(messages), tokenize=False, add_generation_prompt=True))
    return render_prompt(messages)


def _backbone(model: Any) -> tuple[Any, Any]:
    from npc_bench.s2_local_brain import get_backbone_and_head
    return get_backbone_and_head(model)


def _model_device(model: Any) -> Any:
    dev = getattr(model, "device", None)
    if dev is not None:
        return dev
    return next(model.parameters()).device


def span_features(model: Any, tap: ActivationTap, ids: Sequence[int], start: int) -> tuple[dict[int, Any], dict[int, Any]]:
    """Mean float32 hidden / down_proj-input activations over positions ``[start, len(ids))`` (last token if empty)."""
    import torch
    backbone, _head = _backbone(model)
    t = torch.tensor([list(ids)], dtype=torch.long, device=_model_device(model))
    with torch.inference_mode():
        (backbone or model)(input_ids=t, use_cache=False)
    s = min(max(0, int(start)), len(ids) - 1)
    h = {l: v[0, s:].float().mean(0).cpu() for l, v in tap.hidden.items()}
    x = {l: v[0, s:].float().mean(0).cpu() for l, v in tap.mlp_in.items()}
    return h, x


def token_mlp_inputs(model: Any, tap: ActivationTap, ids: Sequence[int]) -> tuple[dict[int, Any], dict[int, Any]]:
    """Per-token float32 hidden ``[T, H]`` and down_proj inputs ``[T, I]`` for one sequence."""
    import torch
    backbone, _head = _backbone(model)
    t = torch.tensor([list(ids)], dtype=torch.long, device=_model_device(model))
    with torch.inference_mode():
        (backbone or model)(input_ids=t, use_cache=False)
    return ({l: v[0].float().cpu() for l, v in tap.hidden.items()},
            {l: v[0].float().cpu() for l, v in tap.mlp_in.items()})


def row_ids(row: Mapping[str, Any], tok: Any, chat_template: bool, enable_thinking: bool,
            max_len: int) -> tuple[list[int], int]:
    """Token ids of ``prompt + completion`` (left-truncated to ``max_len``) and the completion start index."""
    prompt = _format_prompt(row_messages(row), tok, chat_template, enable_thinking)
    p_ids = tok.encode(prompt, add_special_tokens=False)
    c_ids = tok.encode(row_completion(row), add_special_tokens=False)
    ids = p_ids + c_ids
    start = len(p_ids)
    if len(ids) > max_len:
        cut = len(ids) - max_len
        ids = ids[cut:]
        start = max(0, start - cut)
    return ids, start


def solve_lowrank(x_rows: Any, targets: Any, x_neutral: Any, rank: int, ridge: float = 0.1,
                  null_damping: float = 4.0) -> tuple[Any, Any]:
    """Rank-``rank`` ``(A [H, r], B [r, I])`` minimising ``||W X - T||^2 + gamma ||W X_n||^2 + lam ||W||^2``.

    ``x_rows`` ``[N, I]`` (down_proj inputs), ``targets`` ``[N, H]`` (residual deltas), ``x_neutral`` ``[M, I]``
    (neutral-English down_proj inputs mapped to ~0 = nullspace damping).  Solved exactly in the dual
    (``(N + M) x (N + M)`` system), then truncated to ``rank`` through a thin QR + small SVD.
    """
    import torch
    X = x_rows.double().T                                       # [I, N]
    T = targets.double().T                                      # [H, N]
    if x_neutral is not None and x_neutral.numel() > 0 and null_damping > 0:
        Xn = x_neutral.double().T * (float(null_damping) ** 0.5)  # [I, M]
        X = torch.cat([X, Xn], dim=1)
        T = torch.cat([T, torch.zeros(T.shape[0], Xn.shape[1], dtype=T.dtype)], dim=1)
    K = X.T @ X                                                 # [m, m]
    m = K.shape[0]
    lam = float(ridge) * float(torch.trace(K)) / max(1, m) + 1e-8
    M = torch.linalg.solve(K + lam * torch.eye(m, dtype=K.dtype), torch.eye(m, dtype=K.dtype))
    Q, R = torch.linalg.qr(X)                                   # X = Q R, Q [I, m]
    C = T @ M @ R.T                                             # W = C Q^T,  C [H, m]
    U, S, Vh = torch.linalg.svd(C, full_matrices=False)
    r = max(1, min(int(rank), S.shape[0]))
    sq = S[:r].sqrt()
    A = U[:, :r] * sq                                           # [H, r]
    B = (sq[:, None] * Vh[:r]) @ Q.T                            # [r, I]
    return A.float(), B.float()


def style_lowrank_targets(h_rows: Any, mu_global: Any, rank: int) -> Any:
    """Per-row residual offsets ``h_i - mu_global`` projected onto their own top-``rank`` (uncentered) subspace."""
    import torch
    O = (h_rows.double() - mu_global.double()[None, :]).T       # [H, n]
    U, _S, _Vh = torch.linalg.svd(O, full_matrices=False)
    Ur = U[:, :max(1, min(rank, U.shape[1]))]
    return (Ur @ (Ur.T @ O)).T.float()                          # [n, H]


def _contrast(a: Any, b: Any) -> tuple[Any, float]:
    import torch
    d = (a - b).float()
    n = float(torch.linalg.vector_norm(d))
    return (d / n if n > 1e-12 else torch.zeros_like(d)), n


def build_bank(model: Any, tok: Any, rows: Sequence[Mapping[str, Any]], *, model_name: str, layers: Sequence[int],
               max_per_style: int = 80, rank: int = 4, chat_template: bool = False, enable_thinking: bool = False,
               max_len: int = 4608, ridge: float = 0.1, null_damping: float = 4.0, seed: int = 0,
               progress: bool = True) -> tuple[Any, dict[str, Any]]:
    """Collect activations on train rows and assemble a :class:`PersonaBank` (no calibration yet)."""
    import torch
    from npc_bench.persona_bank import PersonaBank

    selected = select_rows(rows, max_per_style, seed=seed)
    missing = [s for s, items in selected.items() if not items]
    if missing:
        raise ValueError(f"no train rows for speech styles {missing}; cannot build a 5-style bank")
    tap = ActivationTap(model, layers, capture_mlp=rank > 0)
    feats: dict[str, list[tuple[dict[int, Any], dict[int, Any], dict[str, Any]]]] = defaultdict(list)
    t0 = time.perf_counter()
    n_done = 0
    n_total = sum(len(v) for v in selected.values())
    try:
        for style in CANON_STYLES:
            for row, ctx in selected[style]:
                ids, start = row_ids(row, tok, chat_template, enable_thinking, max_len)
                h, x = span_features(model, tap, ids, start)
                feats[style].append((h, x, ctx))
                n_done += 1
                if progress and (n_done % 20 == 0 or n_done == n_total):
                    print(f"[persona-bank] activations {n_done}/{n_total} ({time.perf_counter() - t0:.1f}s)",
                          flush=True)
        neutral_h: dict[int, list[Any]] = defaultdict(list)
        neutral_x: dict[int, list[Any]] = defaultdict(list)
        for text in NEUTRAL_DAMPING_PASSAGES:
            ids = tok.encode(text, add_special_tokens=False)
            hh, xx = token_mlp_inputs(model, tap, ids)
            for l in layers:
                neutral_h[l].append(hh[l])
                if l in xx:
                    neutral_x[l].append(xx[l])
    finally:
        tap.remove()

    hidden_size = int(next(iter(feats[CANON_STYLES[0]][0][0].values())).shape[0])
    mu_style = {s: {l: torch.stack([f[0][l] for f in feats[s]]).mean(0) for l in layers} for s in CANON_STYLES}
    mu_global = {l: torch.stack([mu_style[s][l] for s in CANON_STYLES]).mean(0) for l in layers}
    all_feats = [f for s in CANON_STYLES for f in feats[s]]

    style_vectors: dict[str, dict[int, Any]] = {}
    norms: dict[str, dict[int, float]] = {}
    for s in CANON_STYLES:
        style_vectors[s], norms[f"style:{s}"] = {}, {}
        for l in layers:
            style_vectors[s][l], norms[f"style:{s}"][l] = _contrast(mu_style[s][l], mu_global[l])

    groups = {
        "impatience_stress": ([f for f in all_feats if is_high_friction(f[2])], [f for f in all_feats if is_calm(f[2])]),
        "warmth_trust": ([f for f in all_feats if int(f[2].get("polarity", 1)) > 0],
                         [f for f in all_feats if int(f[2].get("polarity", 1)) < 0]),
    }
    affect_vectors: dict[str, dict[int, Any]] = {}
    group_counts: dict[str, dict[str, int]] = {}
    for key in AFFECT_KEYS:
        pos, neg = groups[key]
        group_counts[key] = {"positive": len(pos), "negative": len(neg)}
        if not pos or not neg:
            print(f"[persona-bank] WARNING: {key} has {len(pos)} positive / {len(neg)} negative rows; skipped",
                  flush=True)
            continue
        affect_vectors[key], norms[f"affect:{key}"] = {}, {}
        for l in layers:
            mp = torch.stack([f[0][l] for f in pos]).mean(0)
            mn = torch.stack([f[0][l] for f in neg]).mean(0)
            affect_vectors[key][l], norms[f"affect:{key}"][l] = _contrast(mp, mn)

    base_lived, norms["base"] = {}, {}
    for l in layers:
        mu_npc = torch.stack([f[0][l] for f in all_feats]).mean(0)
        mu_neu = torch.cat(neutral_h[l], dim=0).mean(0)
        base_lived[l], norms["base"][l] = _contrast(mu_npc, mu_neu)

    style_lowrank: dict[str, dict[int, tuple[Any, Any]]] = {}
    lowrank_fit: dict[str, dict[int, float]] = {}
    if rank > 0 and all(neutral_x.get(l) for l in layers):
        for s in CANON_STYLES:
            style_lowrank[s], lowrank_fit[s] = {}, {}
            for l in layers:
                h_rows = torch.stack([f[0][l] for f in feats[s]])
                x_rows = torch.stack([f[1][l] for f in feats[s]])
                targets = style_lowrank_targets(h_rows, mu_global[l], rank)
                x_neu = torch.cat(neutral_x[l], dim=0)
                A, B = solve_lowrank(x_rows, targets, x_neu, rank, ridge=ridge, null_damping=null_damping)
                style_lowrank[s][l] = (A, B)
                pred = (x_rows @ B.T) @ A.T
                denom = float(targets.pow(2).sum()) or 1.0
                lowrank_fit[s][l] = round(1.0 - float((pred - targets).pow(2).sum()) / denom, 4)

    provenance = {
        "train_worlds": sorted({w for w in (row_world_id(f) for s in CANON_STYLES for f, _c in selected[s]) if w}),
        "holdout_worlds_excluded": sorted(holdout_world_ids()),
        "rows_per_style": {s: len(feats[s]) for s in CANON_STYLES},
        "affect_groups": group_counts,
        "neutral_damping_passages": len(NEUTRAL_DAMPING_PASSAGES),
        "rank": rank, "ridge": ridge, "null_damping": null_damping, "max_len": max_len,
        "chat_template": chat_template, "seed": seed, "lowrank_fit_r2": lowrank_fit,
    }
    bank = PersonaBank(model_name=model_name, hidden_size=hidden_size, target_layers=list(layers),
                       base_lived=base_lived, base_alpha=0.0, style_vectors=style_vectors,
                       affect_vectors=affect_vectors, style_lowrank=style_lowrank, vector_norms=norms,
                       calibration={"provenance": provenance})
    return bank, provenance


def _passage_logits(model: Any, ids: Sequence[int]) -> Any:
    import torch
    backbone, head = _backbone(model)
    t = torch.tensor([list(ids)], dtype=torch.long, device=_model_device(model))
    with torch.inference_mode():
        if backbone is not None and head is not None:
            return head(backbone(input_ids=t, use_cache=False).last_hidden_state)[0].float()
        return model(input_ids=t, use_cache=False).logits[0].float()


def neutral_kl_sweep(model: Any, tok: Any, bank: Any, alphas: Sequence[float] = ALPHA_GRID,
                     threshold: float = KL_THRESHOLD) -> dict[str, Any]:
    """Neutral-English KL / PPL preservation sweep for residual style, affect and (if present) low-rank steering."""
    import torch
    from npc_bench.persona_bank import PersonaBankController, kl_and_ppl

    mode = "both" if bank.style_lowrank else "residual"
    ctrl = PersonaBankController(bank, mode=mode).attach(model)
    passages = {k: tok.encode(v, add_special_tokens=False) for k, v in NEUTRAL_KL_PASSAGES.items()}
    try:
        ctrl.clear()
        base = {k: _passage_logits(model, ids) for k, ids in passages.items()}

        def sweep(setter: Any, variants: Sequence[Any]) -> list[dict[str, Any]]:
            out = []
            for alpha in alphas:
                kls, ppl_d, per = [], [], {}
                for v in variants:
                    for k, ids in passages.items():
                        setter(v, float(alpha))
                        steered = _passage_logits(model, ids)
                        ctrl.clear()
                        tgt = torch.tensor(ids[1:], dtype=torch.long, device=steered.device)
                        m = kl_and_ppl(base[k][:-1], steered[:-1], tgt)
                        kls.append(m["kl"])
                        ppl_d.append(m["ppl_delta"])
                        per[f"{v}:{k}"] = {"kl": round(m["kl"], 6), "ppl_delta": round(m["ppl_delta"], 4)}
                out.append({"alpha": float(alpha), "kl_mean": sum(kls) / len(kls), "kl_max": max(kls),
                            "ppl_delta_mean": sum(ppl_d) / len(ppl_d), "ppl_delta_max": max(ppl_d), "detail": per})
            return out

        res_style = sweep(lambda s, a: ctrl.set_context(s, style_alpha=a, affect_alpha=0.0, mode="residual"),
                          CANON_STYLES)
        affect_variants = [("hostile_cold", 0.7, 0.4, -1), ("calm_warm", 0.0, 1.0, 1)]
        aff = sweep(lambda v, a: ctrl.set_context(None, stress=v[1], patience=v[2], polarity=v[3], style_alpha=0.0,
                                                  affect_alpha=a, mode="residual"),
                    [_Named(v) for v in affect_variants]) if bank.affect_vectors else []
        lowrank = sweep(lambda s, a: ctrl.set_context(s, style_alpha=a, affect_alpha=0.0, mode="lowrank"),
                        CANON_STYLES) if bank.style_lowrank else []
        ppl_base = {}
        for k, ids in passages.items():
            tgt = torch.tensor(ids[1:], dtype=torch.long, device=base[k].device)
            ppl_base[k] = round(kl_and_ppl(base[k][:-1], base[k][:-1], tgt)["ppl_base"], 4)
    finally:
        ctrl.detach()
    return {
        "kl_threshold": threshold,
        "alphas": list(alphas),
        "passages": list(NEUTRAL_KL_PASSAGES),
        "ppl_base": ppl_base,
        "residual_style": res_style,
        "affect": aff,
        "lowrank_style": lowrank,
        "recommended_style_alpha": recommend_alpha(res_style, threshold),
        "recommended_affect_alpha": recommend_alpha(aff, threshold) if aff else 0.0,
        "recommended_lowrank_alpha": recommend_alpha(lowrank, threshold) if lowrank else 0.0,
    }


class _Named(tuple):
    """Affect variant ``(name, stress, patience, polarity)`` that prints as its name in sweep detail keys."""

    def __str__(self) -> str:  # pragma: no cover - trivial
        return str(self[0])


def _style_cosines(bank: Any) -> dict[str, float]:
    import torch
    out = {}
    for i, a in enumerate(CANON_STYLES):
        for b in CANON_STYLES[i + 1:]:
            cs = [float(torch.dot(bank.style_vectors[a][l], bank.style_vectors[b][l])) for l in bank.target_layers]
            out[f"{a}|{b}"] = round(sum(cs) / len(cs), 4)
    return out


def write_report(bank: Any, out_pt: Path, args: argparse.Namespace, elapsed_s: float) -> Path:
    report = {
        "format": PERSONA_BANK_FORMAT,
        "bank": str(out_pt),
        "model": bank.model_name,
        "quant": args.quant,
        "hidden_size": bank.hidden_size,
        "target_layers": bank.target_layers,
        "rank": bank.rank,
        "styles": list(bank.style_vectors),
        "affect": list(bank.affect_vectors),
        "vector_norms_mean": {k: round(sum(d.values()) / len(d), 4) for k, d in bank.vector_norms.items() if d},
        "style_cosine_mean": _style_cosines(bank),
        "calibration": bank.calibration,
        "elapsed_s": round(elapsed_s, 1),
    }
    path = out_pt.with_name("persona_bank_report.json")
    path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return path


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0],
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--model", required=True, help="local checkpoint path or HF id")
    ap.add_argument("--quant", choices=("none", "nf4"), default="none")
    ap.add_argument("--train-jsonl", type=Path, required=True, help="train-world rows (e.g. data/s2_lean_train.jsonl)")
    ap.add_argument("--max-per-style", type=int, default=80)
    ap.add_argument("--rank", type=int, default=4, help="low-rank down_proj delta rank (0 disables)")
    ap.add_argument("--layers", default="auto", help="'auto' (middle 45%%-70%% decoder layers) or e.g. '10,12,14-16'")
    ap.add_argument("--out", type=Path, required=True, help="output persona_bank.pt")
    ap.add_argument("--chat-template", action="store_true", help="render prompts with tokenizer.apply_chat_template")
    ap.add_argument("--enable-thinking", action="store_true")
    ap.add_argument("--max-seq-len", type=int, default=4608)
    ap.add_argument("--ridge", type=float, default=0.1, help="low-rank ridge strength (relative to trace)")
    ap.add_argument("--null-damping", type=float, default=4.0, help="neutral-English nullspace damping weight")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    return ap


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = build_parser().parse_args(argv)
    if not args.train_jsonl.exists():
        print(f"{args.train_jsonl} not found", file=sys.stderr)
        return 2
    rows = [json.loads(x) for x in args.train_jsonl.read_text(encoding="utf-8").splitlines() if x.strip()]
    leaks = find_holdout_leaks(rows)
    if leaks["holdout"] or leaks["missing_world_id"]:
        print(f"HOLDOUT LEAKAGE GUARD: {len(leaks['holdout'])} rows from eval_holdout worlds "
              f"{sorted(holdout_world_ids())} (first: {leaks['holdout'][:5]}), {len(leaks['missing_world_id'])} rows "
              f"without meta.world_id (first: {leaks['missing_world_id'][:5]}); refusing to build", file=sys.stderr)
        return EXIT_HOLDOUT_LEAK
    try:
        import torch  # noqa: F401
        from npc_bench.bridge import find_decoder_layers
        from npc_bench.s2_local_brain import LocalSystem2Brain
    except ImportError as exc:
        print(f"build_persona_bank.py needs torch + transformers (.venv-ml): {exc}", file=sys.stderr)
        return 2
    t0 = time.perf_counter()
    brain = LocalSystem2Brain(args.model, "hf", quant=None if args.quant == "none" else args.quant,
                              device=args.device, use_chat_template=args.chat_template)
    model, tok = brain._load_hf()
    _path, decoder = find_decoder_layers(model)
    layers = resolve_layers(args.layers, len(decoder))
    print(f"[persona-bank] model={args.model} quant={args.quant} layers={layers} ({len(decoder)} total) "
          f"rows={len(rows)} max_per_style={args.max_per_style} rank={args.rank}", flush=True)
    bank, prov = build_bank(model, tok, rows, model_name=args.model, layers=layers, max_per_style=args.max_per_style,
                            rank=args.rank, chat_template=args.chat_template, enable_thinking=args.enable_thinking,
                            max_len=args.max_seq_len, ridge=args.ridge, null_damping=args.null_damping,
                            seed=args.seed)
    kl = neutral_kl_sweep(model, tok, bank)
    bank.calibration = {"provenance": prov, "quant": args.quant, "train_jsonl": str(args.train_jsonl), **kl}
    out = bank.save(args.out)
    rep = write_report(bank, out, args, time.perf_counter() - t0)
    print(f"[persona-bank] saved {out} | report {rep} | recommended alphas: style={kl['recommended_style_alpha']} "
          f"affect={kl['recommended_affect_alpha']} lowrank={kl['recommended_lowrank_alpha']} "
          f"(KL < {KL_THRESHOLD})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

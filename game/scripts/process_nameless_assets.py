#!/usr/bin/env python3
"""Deterministic pixel-art post-processor for The Nameless Journey.

Turns raw Nano Banana downloads in ``game/assets/nameless/raw/`` into crisp, exactly-sized PNGs
under ``game/assets/nameless/`` at the paths declared in ``game/content/assets.json``, and
generates deterministic pixel-art VFX sprites for combat feedback.

What it does (no randomness, same input -> same bytes):
  * background removal: border flood-fill + chroma-key removal of interior magenta pockets,
    multi-pass halo despill at raw resolution (respecting intentional purple on dark-magic
    assets via ``preserve_purple``), and smart corner watermark cleanup;
  * slicing: connected-component-aware grid slicing so wide weapons (rapiers, spears) never get
    chopped at grid boundaries or bleed into neighboring cells;
  * downscaling: opaque-only area averaging with crisp alpha thresholding so thin blades stay
    continuous, zero background colour bleeds into edges, and every sprite has uniform body height
    across all humanoid sheets and across idle/walk/action frames;
  * VFX generation: crisp 16-bit pixel-art combat VFX (slash arcs, heavy cleave, parry spark,
    hit spark, dodge dust).

Usage:
    .venv/bin/python game/scripts/process_nameless_assets.py            # process everything
    .venv/bin/python game/scripts/process_nameless_assets.py --only knight tiles
    .venv/bin/python game/scripts/process_nameless_assets.py --check    # report coverage only
"""

from __future__ import annotations

import argparse
import json
import math
from collections import deque
from pathlib import Path

import numpy as np
from PIL import Image

REPO = Path(__file__).resolve().parents[2]
CONTENT = REPO / "game" / "content"
ALPHA_FUZZ = 12
BG_TOLERANCE = 52.0


def load_manifest() -> dict:
    return json.loads((CONTENT / "assets.json").read_text())


def out_root(man: dict) -> Path:
    r = Path(man["root"])
    return r if r.is_absolute() else REPO / r


def rgba(img: Image.Image) -> np.ndarray:
    return np.array(img.convert("RGBA"), dtype=np.uint8)


def dilate_bool(mask: np.ndarray, radius: int) -> np.ndarray:
    """Fast 4-connected Manhattan dilation of a boolean mask by `radius` pixels."""
    out = mask.copy()
    for _ in range(radius):
        nxt = out.copy()
        nxt[1:, :] |= out[:-1, :]
        nxt[:-1, :] |= out[1:, :]
        nxt[:, 1:] |= out[:, :-1]
        nxt[:, :-1] |= out[:, 1:]
        out = nxt
    return out


def remove_background(
    a: np.ndarray,
    key: tuple[int, int, int] | None = (255, 0, 255),
    preserve_purple: bool = False,
) -> np.ndarray:
    """Flood-fill backdrop from border + remove interior key pockets + multi-pass halo despill."""
    h, w = a.shape[:2]
    rgb = a[..., :3].astype(np.int32)
    corners = np.concatenate([
        rgb[:4, :4].reshape(-1, 3),
        rgb[:4, -4:].reshape(-1, 3),
        rgb[-4:, :4].reshape(-1, 3),
        rgb[-4:, -4:].reshape(-1, 3),
    ])
    bg = np.median(corners, axis=0)
    dist = np.sqrt(((rgb - bg) ** 2).sum(-1))
    near_bg = dist < BG_TOLERANCE
    mask = np.zeros((h, w), dtype=bool)
    q: deque[tuple[int, int]] = deque()
    for x in range(w):
        for y in (0, h - 1):
            if near_bg[y, x] and not mask[y, x]:
                mask[y, x] = True
                q.append((y, x))
    for y in range(h):
        for x in (0, w - 1):
            if near_bg[y, x] and not mask[y, x]:
                mask[y, x] = True
                q.append((y, x))
    while q:
        y, x = q.popleft()
        for ny, nx in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
            if 0 <= ny < h and 0 <= nx < w and not mask[ny, nx] and near_bg[ny, nx]:
                mask[ny, nx] = True
                q.append((ny, nx))

    if key is not None:
        k = np.array(key, dtype=np.int32)
        kdist = np.sqrt(((rgb - k) ** 2).sum(-1))
        if preserve_purple:
            # Strict pure-magenta key only, preserving intentional violet/purple artwork.
            mask |= kdist < 65.0
            mask |= (rgb[..., 0] > 215) & (rgb[..., 2] > 215) & (rgb[..., 1] < 80)
        else:
            # Aggressive interior magenta-pocket removal (wheel spokes, railings, loops).
            mask |= kdist < 92.0
            mask |= (rgb[..., 0] > 165) & (rgb[..., 2] > 165) & (rgb[..., 1] < 105)
            mag_excess = (rgb[..., 0] + rgb[..., 2]) * 0.5 - rgb[..., 1]
            mask |= (mag_excess > 72) & (rgb[..., 0] > 125) & (rgb[..., 2] > 125)

    # Generator watermark (pale sparkle in bottom-right corner): only strip if near background,
    # never punch a hole inside solid opaque artwork (like crates).
    wy, wx = int(h * 0.93), int(w * 0.93)
    corner_rgb = rgb[wy:, wx:]
    corner_bg = dilate_bool(mask[wy:, wx:], 18)
    pale = (corner_rgb[..., 0] > 195) & (corner_rgb[..., 2] > 195) & (corner_rgb[..., 1] > 120)
    mask[wy:, wx:] |= pale & corner_bg

    # Multi-pass anti-aliasing / glow halo despill around the background mask at raw resolution.
    if key is not None:
        mag_excess = (rgb[..., 0] + rgb[..., 2]) * 0.5 - rgb[..., 1]
        if preserve_purple:
            halo = dilate_bool(mask, 3) & ~mask
            mask |= halo & (mag_excess > 75) & (rgb[..., 0] > 170) & (rgb[..., 2] > 170)
        else:
            halo = dilate_bool(mask, 6) & ~mask
            # Any pink/magenta-tinted anti-aliasing fringe touching the keyed backdrop.
            pink_fringe = (mag_excess > 34) & (rgb[..., 0] > 95) & (rgb[..., 2] > 95)
            # Soft warm-glow-over-magenta fringe (e.g. lantern glass halo, yellow+magenta -> pink).
            glow_fringe = (rgb[..., 0] > 180) & (rgb[..., 2] > 105) & (rgb[..., 2] > rgb[..., 1] + 12) & (rgb[..., 1] < 185)
            mask |= halo & (pink_fringe | glow_fringe)
            # One extra narrow cleanup pass for remaining 2px rim spill.
            rim = dilate_bool(mask, 2) & ~mask
            mask |= rim & (mag_excess > 24) & (rgb[..., 2] > rgb[..., 1] + 18) & (rgb[..., 0] > 85)

    out = a.copy()
    out[mask, 3] = 0
    out[out[..., 3] < ALPHA_FUZZ, 3] = 0
    out[out[..., 3] == 0, :3] = 0
    return out


def despill_edges_small(a: np.ndarray, preserve_purple: bool = False) -> np.ndarray:
    """Post-downscale 1px edge cleanup: neutralise or drop stray magenta rim pixels."""
    if preserve_purple:
        return a
    out = a.copy()
    opaque = out[..., 3] >= ALPHA_FUZZ
    clear = ~opaque
    border = dilate_bool(clear, 1) & opaque
    rgb = out[..., :3].astype(np.int32)
    mag = (rgb[..., 0] + rgb[..., 2]) * 0.5 - rgb[..., 1]
    bad = border & (mag > 42) & (rgb[..., 0] > 105) & (rgb[..., 2] > 105)
    # Also catch stray isolated purple-pink specks anywhere on border.
    bad |= border & (rgb[..., 2] > rgb[..., 1] + 32) & (rgb[..., 0] > rgb[..., 1] + 22) & (rgb[..., 2] > 110)
    out[bad, 3] = 0
    out[bad, :3] = 0
    return out


def bbox(a: np.ndarray) -> tuple[int, int, int, int] | None:
    ys, xs = np.nonzero(a[..., 3] >= ALPHA_FUZZ)
    if len(xs) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def split_grid(a: np.ndarray, cols: int, rows: int) -> list[np.ndarray]:
    h, w = a.shape[:2]
    cells = []
    for r in range(rows):
        for c in range(cols):
            y0, y1 = round(r * h / rows), round((r + 1) * h / rows)
            x0, x1 = round(c * w / cols), round((c + 1) * w / cols)
            cells.append(a[y0:y1, x0:x1])
    return cells


def split_grid_cc(a: np.ndarray, cols: int, rows: int) -> list[np.ndarray]:
    """Connected-component-aware grid slicer.

    Assigns each connected foreground component in `a` to the grid cell containing its centroid
    (preserving extended weapons like rapiers/spears that cross a cell boundary instead of chopping
    them into the neighboring cell), and strips tiny stray noise specks.
    """
    h, w = a.shape[:2]
    # Downsample mask 4x for fast 8-connected component labeling (~512x512 -> <20ms).
    ds = 4
    sh, sw = (h + ds - 1) // ds, (w + ds - 1) // ds
    padded = np.zeros((sh * ds, sw * ds), dtype=bool)
    padded[:h, :w] = a[..., 3] >= ALPHA_FUZZ
    small_mask = padded.reshape(sh, ds, sw, ds).any(axis=(1, 3))

    labels = np.zeros((sh, sw), dtype=np.int32)
    comps: list[tuple[int, float, float, int, int, int, int]] = []  # (id, cx, cy, x0, y0, x1, y1)
    cid = 0
    for y in range(sh):
        row_m = small_mask[y]
        row_l = labels[y]
        for x in range(sw):
            if not row_m[x] or row_l[x] != 0:
                continue
            cid += 1
            q = deque([(y, x)])
            labels[y, x] = cid
            cnt = 0
            sx = sy = 0
            x0 = x1 = x
            y0 = y1 = y
            while q:
                cy, cx = q.popleft()
                cnt += 1
                sx += cx
                sy += cy
                if cx < x0:
                    x0 = cx
                if cx > x1:
                    x1 = cx
                if cy < y0:
                    y0 = cy
                if cy > y1:
                    y1 = cy
                for dy in (-1, 0, 1):
                    ny = cy + dy
                    if ny < 0 or ny >= sh:
                        continue
                    for dx in (-1, 0, 1):
                        if dy == 0 and dx == 0:
                            continue
                        nx = cx + dx
                        if 0 <= nx < sw and small_mask[ny, nx] and labels[ny, nx] == 0:
                            labels[ny, nx] = cid
                            q.append((ny, nx))
            comps.append((cid, (sx / cnt + 0.5) * ds, (sy / cnt + 0.5) * ds, x0 * ds, y0 * ds, min(w, (x1 + 1) * ds), min(h, (y1 + 1) * ds), cnt))

    # Map each component to the cell containing its centroid.
    cw_f, ch_f = w / cols, h / rows
    by_cell: list[list[tuple]] = [[] for _ in range(rows * cols)]
    for comp in comps:
        _, cx, cy, *_ = comp
        cc = min(cols - 1, max(0, int(cx / cw_f)))
        cr = min(rows - 1, max(0, int(cy / ch_f)))
        by_cell[cr * cols + cc].append(comp)

    # Upsample label map to full resolution for clean masking.
    full_labels = np.repeat(np.repeat(labels, ds, axis=0), ds, axis=1)[:h, :w]

    cells = []
    for idx in range(rows * cols):
        cs = by_cell[idx]
        if not cs:
            cells.append(np.zeros((1, 1, 4), dtype=np.uint8))
            continue
        max_cnt = max(c[7] for c in cs)
        # Keep the main body plus legitimate nearby details (detached weapon sparks / tufts),
        # dropping tiny isolated noise specks (< 0.25% of body area).
        kept = [c for c in cs if c[7] >= max(3, int(max_cnt * 0.0025))]
        x0 = min(c[3] for c in kept)
        y0 = min(c[4] for c in kept)
        x1 = max(c[5] for c in kept)
        y1 = max(c[6] for c in kept)
        sub = a[y0:y1, x0:x1].copy()
        sub_l = full_labels[y0:y1, x0:x1]
        keep_ids = np.array([c[0] for c in kept], dtype=np.int32)
        keep_mask = np.isin(sub_l, keep_ids)
        sub[~keep_mask] = 0
        b = bbox(sub)
        cells.append(sub[b[1] : b[3], b[0] : b[2]] if b else np.zeros((1, 1, 4), dtype=np.uint8))
    return cells


def crisp_resize_rgba(a: np.ndarray, size: tuple[int, int], alpha_thresh: int = 100) -> np.ndarray:
    """Opaque-only area downscale with crisp hard alpha so thin weapons stay unbroken and sharp."""
    tw, th = size
    sh, sw = a.shape[:2]
    if sw == tw and sh == th:
        return a.copy()
    if sw <= tw and sh <= th:
        return np.array(Image.fromarray(a, "RGBA").resize((tw, th), Image.NEAREST), dtype=np.uint8)
    # Premultiply RGB by binary opacity so transparent pixels never bleed dark fringes into RGB.
    op = (a[..., 3] >= ALPHA_FUZZ).astype(np.float32)
    rgb = a[..., :3].astype(np.float32) * op[..., None]
    # Resize coverage + premultiplied RGB using BOX filter (exact area average).
    op_img = Image.fromarray((op * 255.0).astype(np.uint8), "L").resize((tw, th), Image.BOX)
    op_s = np.array(op_img, dtype=np.float32) / 255.0
    out = np.zeros((th, tw, 4), dtype=np.uint8)
    valid = op_s >= (alpha_thresh / 255.0)
    if not np.any(valid):
        # Fallback for ultra-thin 1px crops
        return np.array(Image.fromarray(a, "RGBA").resize((tw, th), Image.NEAREST), dtype=np.uint8)
    for ch in range(3):
        ch_img = Image.fromarray(np.clip(rgb[..., ch], 0, 255).astype(np.uint8), "L").resize((tw, th), Image.BOX)
        ch_s = np.array(ch_img, dtype=np.float32)
        unpre = np.where(valid, ch_s / np.maximum(op_s, 1e-4), 0.0)
        out[..., ch] = np.clip(np.round(unpre), 0, 255).astype(np.uint8)
    out[..., 3] = np.where(valid, 255, 0).astype(np.uint8)
    return out


def nearest(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    return np.array(Image.fromarray(a, "RGBA").resize(size, Image.NEAREST), dtype=np.uint8)


def fit_into(
    sprite: np.ndarray,
    target: tuple[int, int],
    scale: float,
    anchor_bottom: bool,
    preserve_purple: bool = False,
) -> np.ndarray:
    """Scale `sprite` by `scale` and paste into a transparent `target` canvas."""
    tw, th = target
    sh, sw = sprite.shape[:2]
    nw, nh = max(1, round(sw * scale)), max(1, round(sh * scale))
    nw, nh = min(nw, tw), min(nh, th)
    small = crisp_resize_rgba(sprite, (nw, nh))
    small = despill_edges_small(small, preserve_purple=preserve_purple)
    canvas = np.zeros((th, tw, 4), dtype=np.uint8)
    x0 = (tw - nw) // 2
    y0 = th - nh - (1 if th - nh >= 2 else 0) if anchor_bottom else (th - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = small
    canvas[canvas[..., 3] < ALPHA_FUZZ, 3] = 0
    return canvas


def save(a: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(a, "RGBA").save(path, optimize=True)


def entry_for(man: dict, section: str, key: str) -> dict:
    e = man[section][key]
    if "path" not in e:
        raise SystemExit(f"assets.{section}.{key} is an alias; point raw jobs at its alias_of target")
    return e


def process_sheet(man: dict, job: dict, raw: np.ndarray, root: Path) -> list[str]:
    """One 4x4 character sheet -> one cell-grid PNG (uniform body height, feet bottom-centre)."""
    key = job["key"]
    e = entry_for(man, "sprites", key)
    cw, ch = e["cell"]
    cols, rows = e["grid"]
    preserve_purple = bool(job.get("preserve_purple", False))
    a = remove_background(raw, tuple(job.get("key_color", [255, 0, 255])), preserve_purple=preserve_purple)
    crops = split_grid_cc(a, cols, rows)

    # Normalise scale from the median height of idle/walk poses (cols 0..2) so every humanoid
    # stands the same height regardless of weapon width, and wide action frames never shrink.
    idle_walk_h = [crops[r * cols + c].shape[0] for r in range(rows) for c in range(min(3, cols)) if crops[r * cols + c].shape[0] > 4]
    max_h = max(c.shape[0] for c in crops)
    body_h = float(np.median(idle_walk_h)) if idle_walk_h else float(max_h)
    target_h = float(job.get("body_target_h", ch - 6))
    scale = min(target_h / max(body_h, 1.0), (ch - 2) / max(max_h, 1))

    sheet = np.zeros((ch * rows, cw * cols, 4), dtype=np.uint8)
    for i, crop in enumerate(crops):
        r, c = divmod(i, cols)
        # Only shrink an individual frame if it genuinely overflows cell width.
        s_i = min(scale, (cw - 2) / max(crop.shape[1], 1))
        sheet[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw] = fit_into(
            crop,
            (cw, ch),
            s_i,
            anchor_bottom=True,
            preserve_purple=preserve_purple,
        )
    save(sheet, root / e["path"])
    return [f"sprites.{key}"]


def process_grid(man: dict, job: dict, raw: np.ndarray, root: Path) -> list[str]:
    """N x M grid of independent images (tiles / props / portraits / items / vfx)."""
    section = job["section"]
    cols, rows = job["grid"]
    keys = job["keys"]
    opaque = section == "tiles" or job.get("opaque", False)
    preserve_keys = set(job.get("preserve_purple_keys", []))
    cell_insets = job.get("cell_insets", {})
    ground_props = {"crops", "campfire_ring", "snare_trap", "spring_node"}

    if opaque:
        cells = split_grid(raw, cols, rows)
    else:
        # Remove background per-cell if some keys need preserve_purple (e.g. shadow_fang, wraith_essence).
        raw_cells = split_grid(raw, cols, rows)
        key_col = tuple(job.get("key_color", [255, 0, 255]))
        cells = []
        for key, cell in zip(keys, raw_cells):
            pp = bool(job.get("preserve_purple", False)) or (key in preserve_keys)
            cells.append(remove_background(cell, key_col, preserve_purple=pp))

    done = []
    for key, cell in zip(keys, cells):
        if not key:
            continue
        e = entry_for(man, section, key)
        tw, th = e["size"]
        pp = bool(job.get("preserve_purple", False)) or (key in preserve_keys)
        if opaque:
            h, w = cell.shape[:2]
            inset = float(cell_insets.get(key, job.get("inset", 0.12)))
            ix, iy = int(w * inset), int(h * inset)
            crop = cell[iy : h - iy, ix : w - ix].copy()
            crop[..., 3] = 255
            out = nearest(crop, (tw, th))
        else:
            b = bbox(cell)
            if b is None:
                print(f"  ! {section}.{key}: empty cell, skipped")
                continue
            crop = cell[b[1] : b[3], b[0] : b[2]]
            scale = min(tw / crop.shape[1], th / crop.shape[0])
            anchor_bottom = section == "props" and key not in ground_props
            out = fit_into(crop, (tw, th), scale, anchor_bottom, preserve_purple=pp)
        save(out, root / e["path"])
        done.append(f"{section}.{key}")
    return done


# ---------------------------------------------------------------------------------------------
# Deterministic 16-bit pixel-art combat VFX (no raw sheet needed)
# ---------------------------------------------------------------------------------------------


def _draw_slash_arc(size: int, inner_r: float, outer_r: float, span: float, palette: list[tuple[int, int, int, int]], sparks: int) -> np.ndarray:
    """Curved crescent opening toward +x (matches `world_render.rs` slash angle convention)."""
    a = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size * 0.44, size * 0.50
    for y in range(size):
        for x in range(size):
            dx, dy = (x + 0.5) - cx, (y + 0.5) - cy
            r = math.hypot(dx, dy)
            ang = math.atan2(dy, dx)
            # Arc sits on the -x side so rotating by `yaw + pi` points it forward along `yaw`.
            off = abs(((ang - math.pi + math.pi) % (2.0 * math.pi)) - math.pi)
            if off > span:
                continue
            taper = math.cos((off / span) * (math.pi * 0.5)) ** 0.75
            # Asymmetric crescent: sharp leading edge at outer_r, tapering tail inward.
            half_w = (outer_r - inner_r) * 0.5 * taper
            mid_r = outer_r - half_w
            dist_from_edge = outer_r - r
            if 0.0 <= dist_from_edge <= max(1.0, half_w * 2.0):
                frac = dist_from_edge / max(1.0, half_w * 2.0)
                idx = min(len(palette) - 1, int(frac * len(palette)))
                a[y, x] = palette[idx]
    # Crisp trailing sparks along outer edge.
    for k in range(sparks):
        ang = math.pi + (-0.75 + 1.5 * k / max(1, sparks - 1)) * span
        rr = outer_r + 1.5 + (k % 2) * 2.0
        px, py = int(round(cx + math.cos(ang) * rr)), int(round(cy + math.sin(ang) * rr))
        if 0 <= px < size and 0 <= py < size:
            a[py, px] = palette[0]
    return a


def _draw_starburst(size: int, rays: int, core_r: float, ray_len: float, inner_col: tuple, mid_col: tuple, outer_col: tuple) -> np.ndarray:
    a = np.zeros((size, size, 4), dtype=np.uint8)
    cx, cy = size * 0.5, size * 0.5
    for y in range(size):
        for x in range(size):
            dx, dy = (x + 0.5) - cx, (y + 0.5) - cy
            r = math.hypot(dx, dy)
            if r <= core_r:
                a[y, x] = inner_col if r <= core_r * 0.6 else mid_col
                continue
            ang = math.atan2(dy, dx)
            # Star spike function
            s = abs(math.cos(ang * rays * 0.5)) ** 5
            reach = core_r + ray_len * s
            if r <= reach:
                t = (r - core_r) / max(1.0, reach - core_r)
                a[y, x] = inner_col if t < 0.25 else (mid_col if t < 0.65 else outer_col)
    return a


def _draw_dodge_dust(size: int) -> np.ndarray:
    a = np.zeros((size, size, 4), dtype=np.uint8)
    puffs = [
        (size * 0.50, size * 0.54, size * 0.22, (214, 203, 180, 230)),
        (size * 0.34, size * 0.58, size * 0.16, (194, 180, 155, 215)),
        (size * 0.66, size * 0.56, size * 0.15, (194, 180, 155, 215)),
        (size * 0.46, size * 0.42, size * 0.14, (232, 224, 204, 220)),
        (size * 0.58, size * 0.45, size * 0.12, (172, 158, 134, 200)),
    ]
    for y in range(size):
        for x in range(size):
            for px, py, pr, col in puffs:
                d = math.hypot((x + 0.5) - px, (y + 0.5) - py)
                if d <= pr:
                    # Slight dark rim on outer edge for crisp pixel-art read
                    a[y, x] = (128, 114, 94, 190) if d > pr - 1.3 else col
                    break
    return a


def generate_vfx(man: dict, root: Path) -> list[str]:
    vfx_specs = {
        "slash_arc_1": _draw_slash_arc(
            48, 11.0, 21.0, 1.25,
            [(255, 252, 240, 255), (242, 232, 205, 240), (195, 202, 214, 200), (132, 142, 158, 130)],
            5,
        ),
        "slash_arc_2": _draw_slash_arc(
            48, 10.0, 21.5, 1.32,
            [(255, 248, 224, 255), (246, 218, 156, 240), (212, 182, 132, 195), (146, 126, 98, 125)],
            6,
        ),
        "heavy_cleave": _draw_slash_arc(
            64, 12.0, 29.0, 1.50,
            [(255, 252, 232, 255), (252, 214, 118, 248), (235, 156, 62, 220), (176, 86, 36, 155)],
            9,
        ),
        "parry_spark": _draw_starburst(
            48, 8, 5.5, 16.5,
            (255, 254, 240, 255), (255, 224, 112, 245), (244, 166, 56, 210),
        ),
        "hit_spark": _draw_starburst(
            48, 6, 4.5, 15.0,
            (255, 250, 230, 255), (248, 185, 86, 245), (214, 92, 44, 210),
        ),
        "dodge_dust": _draw_dodge_dust(48),
    }
    done = []
    for key, img in vfx_specs.items():
        if key not in man.get("vfx", {}) or "path" not in man["vfx"][key]:
            continue
        save(img, root / man["vfx"][key]["path"])
        done.append(f"vfx.{key}")
    return done


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", help="raw job names to process (or 'vfx')")
    ap.add_argument("--check", action="store_true", help="only report which manifest PNGs exist")
    args = ap.parse_args()
    man = load_manifest()
    root = out_root(man)
    raw_dir = root / "raw"
    if not args.check:
        jobs = json.loads((raw_dir / "raw_manifest.json").read_text())["jobs"]
        for job in jobs:
            if args.only and job["name"] not in args.only:
                continue
            src = raw_dir / job["raw"]
            if not src.is_file():
                print(f"- {job['name']}: missing raw {src.name}, skipped")
                continue
            raw = rgba(Image.open(src))
            done = process_sheet(man, job, raw, root) if job["kind"] == "sheet" else process_grid(man, job, raw, root)
            print(f"+ {job['name']}: {', '.join(done)}")
        if not args.only or "vfx" in args.only:
            done = generate_vfx(man, root)
            if done:
                print(f"+ vfx: {', '.join(done)}")
    # Coverage report (aliases resolve to their target).
    total = present = 0
    missing = []
    for section in ("sprites", "portraits", "tiles", "props", "items", "vfx"):
        for key, e in man.get(section, {}).items():
            if "path" not in e:
                continue
            total += 1
            if (root / e["path"]).is_file():
                present += 1
            else:
                missing.append(f"{section}.{key}")
    print(f"coverage: {present}/{total} manifest PNGs present (missing ones render as fallbacks)")
    if missing:
        print("missing:", " ".join(missing))


if __name__ == "__main__":
    main()

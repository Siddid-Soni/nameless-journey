#!/usr/bin/env python3
"""Deterministic 16-bit Pixel Art Asset Post-Processor for SALTMERE: CURFEW BELL.

Reads raw Nano Banana sheets from `game/assets/raw/` and generates:
  - Crisp 128x192 (4x4 grid of 32x48 frames) RGBA character sprite sheets
    with exact bottom-center foot anchoring (`anchor = [0.5, 0.96]`).
  - Crisp 64x64 pixel-framed character dialogue portraits.
  - Crisp 48x48 / 64x64 transparent harbor props & tile sample.
  - `game/assets/processed/manifest.json` with paths, frame metadata, and locked palette.

Usage:
    .venv/bin/python game/scripts/process_assets.py
"""

from __future__ import annotations

import json
from collections import deque
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = REPO_ROOT / "game" / "assets" / "raw"
OUT_DIR = REPO_ROOT / "game" / "assets" / "processed"
SPRITES_DIR = OUT_DIR / "sprites"
PORTRAITS_DIR = OUT_DIR / "portraits"
PROPS_DIR = OUT_DIR / "props"
ITEMS_DIR = OUT_DIR / "items"
VFX_DIR = OUT_DIR / "vfx"

OUTLINE_RGB = np.array([0x14, 0x19, 0x26], dtype=np.uint8)  # #141926

LOCKED_PALETTE = {
    "outline": "#141926",
    "water": ["#1E354D", "#2B4F6E", "#7AA3B8"],
    "cobblestone": ["#3D4654", "#5B6675"],
    "pier_wood": ["#5C3E2E", "#8A6043"],
    "lantern_glow": ["#F4A236", "#FFD97D", "#D96B27"],
    "player": {
        "cloak": "#C4503A",
        "scarf": "#EDE2CC",
        "boots": "#24344D",
    },
    "guard": {
        "coat": "#1F3B63",
        "brass": "#D8A84E",
        "sash": "#A63434",
    },
    "merchant": {
        "tunic": "#2B615A",
        "apron": "#C98B3E",
        "linen": "#E8DCC2",
    },
    "docker": {
        "vest": "#7C4338",
        "wool": "#4D6B7A",
        "ochre": "#B88854",
    },
    "townsfolk": {
        "shawl": "#B88854",
        "dress": "#E8DCC2",
        "apron": "#3D4654",
    },
    "clerk": {
        "coat": "#24344D",
        "trim": "#4D6B7A",
        "collar": "#EDE2CC",
    },
}

CHARACTER_SHEETS: List[Tuple[str, str]] = [
    ("player", "player_kael_sheet.png"),
    ("guard", "npc_guard_sheet.png"),
    ("merchant", "npc_merchant_sheet.png"),
    ("docker", "npc_docker_sheet.png"),
    ("townsfolk", "npc_townsfolk_sheet.png"),
    ("clerk", "npc_clerk_sheet.png"),
]

PORTRAIT_NAMES: List[str] = [
    "player",
    "guard",
    "merchant",
    "docker",
    "townsfolk",
    "clerk",
]

STORY_PORTRAIT_NAMES: List[str] = [
    "ysolde",
    "osric",
    "brannoc",
    "liesel",
    "corwen",
    "magda",
]

ITEM_NAMES: List[str] = [
    "barley_loaf",
    "smoked_herring",
    "pickled_eels",
    "tavern_ale",
    "dock_knife",
    "belaying_pin",
    "watch_truncheon",
    "lantern_oil",
    "bonded_grain_sack",
    "cooked_ledger",
    "guild_wharf_pass",
    "shed_key",
]

VFX_SPECS: List[Tuple[str, int, int, List[float], bool]] = [
    ("slash_arc_1", 48, 48, [0.5, 0.5], False),
    ("slash_arc_2", 48, 48, [0.5, 0.5], False),
    ("heavy_cleave", 48, 48, [0.5, 0.5], False),
    ("parry_spark", 48, 48, [0.5, 0.5], False),
    ("hit_spark", 48, 48, [0.5, 0.5], False),
    ("dodge_dust", 48, 48, [0.5, 0.5], False),
    ("coin_pouch", 32, 32, [0.5, 0.85], False),
    ("evidence_chest", 48, 48, [0.5, 0.92], False),
]

# (key, target_w, target_h, anchor, full_bleed)
PROP_SPECS: List[Tuple[str, int, int, List[float], bool]] = [
    ("stall_open", 64, 64, [0.5, 0.94], False),
    ("stall_closed", 64, 64, [0.5, 0.94], False),
    ("lantern", 48, 48, [0.5, 0.94], False),
    ("crates", 48, 48, [0.5, 0.94], False),
    ("gate_closed", 64, 64, [0.5, 0.94], False),
    ("gate_open", 64, 64, [0.5, 0.94], False),
    ("boat", 64, 64, [0.5, 0.85], False),
    ("tile_sample", 64, 64, [0.5, 0.5], True),
]


def detect_native_pixel_block(rgb: np.ndarray) -> Tuple[int, int, int]:
    """Detect whether an upscaled pixel-art image sits on an integer NxN pixel grid.

    Returns (block_size, phase_y, phase_x). If no strong periodicity is found,
    returns (1, 0, 0).
    """
    h, w, _ = rgb.shape
    arr = rgb.astype(np.float32)
    dx = np.abs(arr[:, 1:, :] - arr[:, :-1, :]).mean(axis=(0, 2))
    dy = np.abs(arr[1:, :, :] - arr[:-1, :, :]).mean(axis=(1, 2))

    best = (1, 0, 0)
    best_score = 0.0
    for k in (4, 5, 3, 2, 6):
        if h < k * 32 or w < k * 32:
            continue
        x_means = [float(dx[p::k].mean()) for p in range(k)]
        y_means = [float(dy[p::k].mean()) for p in range(k)]
        px = int(np.argmax(x_means))
        py = int(np.argmax(y_means))
        x_other = [x_means[i] for i in range(k) if i != px]
        y_other = [y_means[i] for i in range(k) if i != py]
        rx = x_means[px] / (float(np.mean(x_other)) + 1e-5)
        ry = y_means[py] / (float(np.mean(y_other)) + 1e-5)
        score = min(rx, ry)
        if score >= 1.85 and score > best_score:
            best_score = score
            # Edge transition is between index (p) and (p+1), so block starts at (p+1) % k
            best = (k, (py + 1) % k, (px + 1) % k)
    return best


def snap_to_native_grid(rgba: np.ndarray) -> Tuple[np.ndarray, int]:
    """Downsample upscaled pixel art cleanly to its native 1x pixel grid using interior medians.

    Sampling the interior pixels of each NxN block eliminates JPEG compression ringing
    along color edges.
    """
    k, py, px = detect_native_pixel_block(rgba[:, :, :3])
    if k <= 1:
        return rgba, 1

    h, w, c = rgba.shape
    nh = (h - py) // k
    nw = (w - px) // k
    cropped = rgba[py : py + nh * k, px : px + nw * k, :]
    blocks = cropped.reshape(nh, k, nw, k, c)

    if k >= 4:
        # Use central (k-2)x(k-2) interior pixels to avoid JPEG ringing at block borders
        core = blocks[:, 1 : k - 1, :, 1 : k - 1, :]
    elif k == 3:
        core = blocks[:, 1:2, :, 1:2, :]
    else:
        core = blocks

    # Median across block interior keeps crisp original palette colors without blending
    flat = core.transpose(0, 2, 1, 3, 4).reshape(nh, nw, -1, c)
    snapped = np.median(flat, axis=2).astype(np.uint8)
    return snapped, k


def detect_background_mode(rgba: np.ndarray) -> Tuple[str, np.ndarray]:
    """Inspect border/corner pixels to determine background removal strategy.

    Returns (mode, bg_rgb) where mode is one of 'alpha', 'magenta', or 'solid'.
    """
    h, w, _ = rgba.shape
    corners = np.array(
        [
            rgba[0, 0],
            rgba[0, w - 1],
            rgba[h - 1, 0],
            rgba[h - 1, w - 1],
            rgba[0, w // 2],
            rgba[h - 1, w // 2],
            rgba[h // 2, 0],
            rgba[h // 2, w - 1],
        ],
        dtype=np.float32,
    )
    if float(np.median(corners[:, 3])) < 128.0:
        return "alpha", np.array([0, 0, 0], dtype=np.uint8)

    bg_rgb = np.median(corners[:, :3], axis=0).astype(np.uint8)
    r, g, b = int(bg_rgb[0]), int(bg_rgb[1]), int(bg_rgb[2])
    if min(r, b) - g >= 60 and r >= 150 and b >= 150:
        return "magenta", bg_rgb
    return "solid", bg_rgb


def _is_bg_candidate(rgb: np.ndarray, mode: str, bg_rgb: np.ndarray, strict: bool = False) -> np.ndarray:
    """Boolean mask of pixels matching the detected background color."""
    r = rgb[:, :, 0].astype(np.int32)
    g = rgb[:, :, 1].astype(np.int32)
    b = rgb[:, :, 2].astype(np.int32)

    if mode == "magenta":
        mag = np.minimum(r, b) - g
        if strict:
            return (mag > 42) & (r > 105) & (b > 105)
        return ((mag > 34) & (r > 100) & (b > 100)) | (
            (np.abs(r - int(bg_rgb[0])) < 55)
            & (np.abs(g - int(bg_rgb[1])) < 55)
            & (np.abs(b - int(bg_rgb[2])) < 55)
        )

    dist = np.sqrt(
        (r - int(bg_rgb[0])) ** 2
        + (g - int(bg_rgb[1])) ** 2
        + (b - int(bg_rgb[2])) ** 2
    )
    return dist < (26.0 if strict else 42.0)


def flood_fill_from_edges(candidate: np.ndarray) -> np.ndarray:
    """4-connected flood fill over `candidate` starting from all image border pixels."""
    h, w = candidate.shape
    visited = np.zeros((h, w), dtype=bool)
    q: deque[Tuple[int, int]] = deque()

    for x in range(w):
        if candidate[0, x] and not visited[0, x]:
            visited[0, x] = True
            q.append((0, x))
        if candidate[h - 1, x] and not visited[h - 1, x]:
            visited[h - 1, x] = True
            q.append((h - 1, x))
    for y in range(h):
        if candidate[y, 0] and not visited[y, 0]:
            visited[y, 0] = True
            q.append((y, 0))
        if candidate[y, w - 1] and not visited[y, w - 1]:
            visited[y, w - 1] = True
            q.append((y, w - 1))

    while q:
        y, x = q.popleft()
        if y > 0 and candidate[y - 1, x] and not visited[y - 1, x]:
            visited[y - 1, x] = True
            q.append((y - 1, x))
        if y + 1 < h and candidate[y + 1, x] and not visited[y + 1, x]:
            visited[y + 1, x] = True
            q.append((y + 1, x))
        if x > 0 and candidate[y, x - 1] and not visited[y, x - 1]:
            visited[y, x - 1] = True
            q.append((y, x - 1))
        if x + 1 < w and candidate[y, x + 1] and not visited[y, x + 1]:
            visited[y, x + 1] = True
            q.append((y, x + 1))

    return visited


def strip_background_and_despill(rgba: np.ndarray) -> np.ndarray:
    """Deterministically remove background, clear enclosed magenta holes, and remove edge halos."""
    out = rgba.copy()
    mode, bg_rgb = detect_background_mode(out)

    # 1. Alpha fuzz cleanup first
    alpha = out[:, :, 3]
    alpha[alpha < 12] = 0
    alpha[alpha > 240] = 255
    out[:, :, 3] = alpha

    if mode != "alpha":
        cand = _is_bg_candidate(out[:, :, :3], mode, bg_rgb, strict=False)
        bg_mask = flood_fill_from_edges(cand)

        if mode == "magenta":
            # Also remove enclosed pure-magenta holes (e.g. between legs, under arms, gate bars)
            strict_mag = _is_bg_candidate(out[:, :, :3], "magenta", bg_rgb, strict=True)
            bg_mask |= strict_mag

        out[bg_mask, 3] = 0
        out[bg_mask, :3] = 0

    # 2. Edge halo & magenta despill pass (around transparent background + any purple-tinted fringe)
    if mode == "magenta":
        for _ in range(3):
            trans = out[:, :, 3] == 0
            adj = np.zeros_like(trans)
            adj[1:, :] |= trans[:-1, :]
            adj[:-1, :] |= trans[1:, :]
            adj[:, 1:] |= trans[:, :-1]
            adj[:, :-1] |= trans[:, 1:]
            rim = adj & (~trans)
            if not np.any(rim):
                break

            r = out[:, :, 0].astype(np.int32)
            g = out[:, :, 1].astype(np.int32)
            b = out[:, :, 2].astype(np.int32)
            mag = np.minimum(r, b) - g

            # Bright pink/magenta fringe -> drop to transparent
            drop = rim & (mag > 18) & ((r + b) > 210)
            out[drop, 3] = 0
            out[drop, :3] = 0

            # Dark purple-tinted outline bleed -> snap cleanly to locked outline #141926
            darken = rim & (~drop) & (mag > 12) & ((r + b) <= 210)
            out[darken, :3] = OUTLINE_RGB

        # Final global safety despill: no valid pixel in the locked Saltmere palette has
        # min(R, B) - G > 24 (even crimson #A63434 has min(R,B)-G == 0).
        fg = out[:, :, 3] > 0
        r = out[:, :, 0].astype(np.int32)
        g = out[:, :, 1].astype(np.int32)
        b = out[:, :, 2].astype(np.int32)
        mag = np.minimum(r, b) - g
        stray_bright = fg & (mag > 28) & ((r + b) > 230)
        out[stray_bright, :] = 0
        stray_dark = fg & (~stray_bright) & (mag > 20)
        if np.any(stray_dark):
            # Neutralize purple tint by lowering R/B excess down to clean outline/neutral tone
            out[stray_dark, :3] = OUTLINE_RGB

    # Final crisp alpha thresholding (zero semi-transparent fuzz)
    out[out[:, :, 3] < 128, :] = 0
    out[out[:, :, 3] >= 128, 3] = 255
    return out


def remove_small_components(rgba: np.ndarray, min_pixels: int = 4) -> np.ndarray:
    """Remove isolated stray dust islands smaller than `min_pixels`."""
    fg = rgba[:, :, 3] > 0
    h, w = fg.shape
    visited = np.zeros((h, w), dtype=bool)
    out = rgba.copy()

    for y in range(h):
        for x in range(w):
            if fg[y, x] and not visited[y, x]:
                comp: List[Tuple[int, int]] = []
                q: deque[Tuple[int, int]] = deque([(y, x)])
                visited[y, x] = True
                while q:
                    cy, cx = q.popleft()
                    comp.append((cy, cx))
                    for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                        if 0 <= ny < h and 0 <= nx < w and fg[ny, nx] and not visited[ny, nx]:
                            visited[ny, nx] = True
                            q.append((ny, nx))
                if len(comp) < min_pixels:
                    for cy, cx in comp:
                        out[cy, cx] = 0
    return out


def find_grid_cuts(fg_mask: np.ndarray, n_cells: int, axis: int) -> List[int]:
    """Find optimal cell boundary cuts along `axis` (0 for rows, 1 for cols).

    Searches within +-12% of each nominal grid split for the lowest-occupancy gutter,
    preferring the center of the widest empty band so adjacent sprites are never clipped.
    """
    length = fg_mask.shape[axis]
    proj = fg_mask.sum(axis=1 - axis)
    cuts = [0]
    for i in range(1, n_cells):
        nominal = int(round(i * length / n_cells))
        radius = max(2, int(round(length * 0.10)))
        lo = max(cuts[-1] + 4, nominal - radius)
        hi = min(length - 4, nominal + radius)
        window = proj[lo : hi + 1]
        min_val = int(window.min())
        candidates = np.where(window == min_val)[0] + lo
        # Choose candidate closest to nominal (or midpoint of zero gutter)
        if min_val == 0:
            cut = int(round(float(np.median(candidates))))
        else:
            idx = int(np.argmin(np.abs(candidates - nominal)))
            cut = int(candidates[idx])
        cuts.append(cut)
    cuts.append(length)
    return cuts


def tight_bbox(rgba: np.ndarray) -> Optional[Tuple[int, int, int, int]]:
    """Return (x0, y0, x1, y1) inclusive-exclusive tight bounding box of non-transparent pixels."""
    ys, xs = np.where(rgba[:, :, 3] > 0)
    if len(ys) == 0:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def process_character_sheet(
    raw_path: Path,
    out_path: Path,
    frame_w: int = 32,
    frame_h: int = 48,
    cols: int = 4,
    rows: int = 4,
) -> Dict[str, object]:
    """Process a 4x4 character sprite sheet into a crisp 128x192 bottom-center anchored PNG."""
    im = Image.open(raw_path).convert("RGBA")
    arr = np.array(im)
    snapped, block_k = snap_to_native_grid(arr)
    clean = strip_background_and_despill(snapped)

    fg = clean[:, :, 3] > 0
    row_cuts = find_grid_cuts(fg, rows, axis=0)
    col_cuts = find_grid_cuts(fg, cols, axis=1)

    # First pass: extract cleaned tight crops for all 16 cells to compute uniform character scale
    crops: List[List[Optional[np.ndarray]]] = [[None] * cols for _ in range(rows)]
    heights: List[int] = []
    min_dust = 4 if block_k >= 2 else 12

    for r in range(rows):
        for c in range(cols):
            cell = clean[row_cuts[r] : row_cuts[r + 1], col_cuts[c] : col_cuts[c + 1]].copy()
            cell = remove_small_components(cell, min_pixels=min_dust)
            bb = tight_bbox(cell)
            if bb is None:
                continue
            x0, y0, x1, y1 = bb
            crop = cell[y0:y1, x0:x1]
            crops[r][c] = crop
            heights.append(crop.shape[0])

    if not heights:
        raise ValueError(f"No foreground sprites found in {raw_path}")

    # Target height: leave 2px top margin and 2px bottom foot margin -> 44px max height
    max_h = frame_h - 4
    canonical_h = float(np.median(heights))
    base_scale = max_h / canonical_h

    sheet = Image.new("RGBA", (frame_w * cols, frame_h * rows), (0, 0, 0, 0))
    frame_stats = []

    for r in range(rows):
        for c in range(cols):
            crop = crops[r][c]
            if crop is None:
                continue
            ch, cw = crop.shape[:2]
            # Keep uniform height across animations, only clamping if frame exceeds frame_w or max_h
            scale = min(base_scale, max_h / ch, (frame_w) / cw)
            new_w = max(1, int(round(cw * scale)))
            new_h = max(1, int(round(ch * scale)))

            crop_img = Image.fromarray(crop, mode="RGBA")
            resized = crop_img.resize((new_w, new_h), resample=Image.Resampling.NEAREST)

            # Bottom-center foot anchoring:
            # Align horizontal center of the feet (bottom 25% of sprite) to frame_w // 2,
            # clamped so the sprite never clips outside [0, frame_w].
            res_arr = np.array(resized)
            foot_band = res_arr[int(new_h * 0.72) :, :, 3] > 0
            _, fxs = np.where(foot_band)
            if len(fxs) > 0:
                foot_cx = 0.5 * (int(fxs.min()) + int(fxs.max()))
            else:
                foot_cx = 0.5 * new_w

            paste_x = int(round((frame_w / 2.0) - foot_cx))
            paste_x = max(0, min(frame_w - new_w, paste_x))
            paste_y = (frame_h - 2) - new_h
            paste_y = max(1, min(frame_h - new_h, paste_y))

            sheet.paste(resized, (c * frame_w + paste_x, r * frame_h + paste_y), resized)
            frame_stats.append((r, c, new_w, new_h))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, format="PNG", optimize=True)
    return {
        "native_block": block_k,
        "frames_processed": len(frame_stats),
        "size": [sheet.width, sheet.height],
    }


def process_portraits_sheet(
    raw_path: Path,
    out_dir: Path,
    names: List[str],
    cols: int = 3,
    rows: int = 2,
    size: int = 64,
) -> Dict[str, object]:
    """Slice a 3x2 portraits sheet into 6 crisp 64x64 pixel-framed PNGs."""
    im = Image.open(raw_path).convert("RGBA")
    arr = mask_gemini_watermark(np.array(im))
    snapped, block_k = snap_to_native_grid(arr)
    mode, bg_rgb = detect_background_mode(snapped)

    h, w, _ = snapped.shape

    if mode == "magenta":
        bg_mask = _is_bg_candidate(snapped[:, :, :3], "magenta", bg_rgb, strict=False)
        fg_mask = ~bg_mask
        row_cuts = find_grid_cuts(fg_mask, rows, axis=0)
        col_cuts = find_grid_cuts(fg_mask, cols, axis=1)
    else:
        row_cuts = [int(round(r * h / rows)) for r in range(rows + 1)]
        col_cuts = [int(round(c * w / cols)) for c in range(cols + 1)]

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= len(names):
                break
            name = names[idx]
            idx += 1

            cell = snapped[row_cuts[r] : row_cuts[r + 1], col_cuts[c] : col_cuts[c + 1]].copy()

            # Trim outer magenta gutter/frame if present
            if mode == "magenta":
                cmag = _is_bg_candidate(cell[:, :, :3], "magenta", bg_rgb, strict=False)
                # Keep rows/cols where at least 25% of pixels are non-magenta
                valid_y = np.where((~cmag).mean(axis=1) > 0.25)[0]
                valid_x = np.where((~cmag).mean(axis=0) > 0.25)[0]
                if len(valid_y) > 4 and len(valid_x) > 4:
                    cell = cell[valid_y[0] : valid_y[-1] + 1, valid_x[0] : valid_x[-1] + 1]

                # Trim 1px magenta rim if any lingers on edges
                for _ in range(2):
                    if cell.shape[0] > 16 and cell.shape[1] > 16:
                        top_m = _is_bg_candidate(cell[:1, :, :3], "magenta", bg_rgb).mean()
                        bot_m = _is_bg_candidate(cell[-1:, :, :3], "magenta", bg_rgb).mean()
                        lef_m = _is_bg_candidate(cell[:, :1, :3], "magenta", bg_rgb).mean()
                        rig_m = _is_bg_candidate(cell[:, -1:, :3], "magenta", bg_rgb).mean()
                        y0 = 1 if top_m > 0.1 else 0
                        y1 = cell.shape[0] - (1 if bot_m > 0.1 else 0)
                        x0 = 1 if lef_m > 0.1 else 0
                        x1 = cell.shape[1] - (1 if rig_m > 0.1 else 0)
                        cell = cell[y0:y1, x0:x1]

                # Replace any stray magenta pixels inside border with deep navy #141926
                rem_mag = _is_bg_candidate(cell[:, :, :3], "magenta", bg_rgb, strict=False)
                cell[rem_mag, :3] = OUTLINE_RGB

            # Center-crop to square
            ch, cw = cell.shape[:2]
            side = min(ch, cw)
            cy0 = (ch - side) // 2
            cx0 = (cw - side) // 2
            sq = cell[cy0 : cy0 + side, cx0 : cx0 + side]
            sq[:, :, 3] = 255

            # Resize interior to (size - 2) x (size - 2) with NEAREST, then add 1px #141926 frame
            inner = size - 2
            sq_img = Image.fromarray(sq, mode="RGBA").resize(
                (inner, inner), resample=Image.Resampling.NEAREST
            )
            framed = Image.new("RGBA", (size, size), (0x14, 0x19, 0x26, 255))
            framed.paste(sq_img, (1, 1))

            out_path = out_dir / f"portrait_{name}.png"
            framed.save(out_path, format="PNG", optimize=True)
            saved.append(str(out_path.name))

    return {"native_block": block_k, "saved": saved}


def mask_gemini_watermark(rgba: np.ndarray) -> np.ndarray:
    """Erase the tiny Gemini sparkle watermark in the extreme bottom-right corner on solid/magenta sheets."""
    out = rgba.copy()
    h, w, _ = out.shape
    mode, bg_rgb = detect_background_mode(out)
    if mode in ("magenta", "solid"):
        # Watermark sits inside the bottom-right ~6% margin where no sprite sits
        mw = max(16, int(w * 0.065))
        mh = max(16, int(h * 0.075))
        patch = out[h - mh :, w - mw :, :]
        # Only mask if the surrounding border of that corner patch is mostly background
        top_edge = _is_bg_candidate(patch[:2, :, :3], mode, bg_rgb, strict=False).mean()
        left_edge = _is_bg_candidate(patch[:, :2, :3], mode, bg_rgb, strict=False).mean()
        if top_edge > 0.75 and left_edge > 0.75:
            out[h - mh :, w - mw :, :3] = bg_rgb
            out[h - mh :, w - mw :, 3] = 255
    return out


def process_icon_grid_sheet(
    raw_path: Path,
    out_dir: Path,
    names: List[str],
    cols: int = 4,
    rows: int = 3,
    size: int = 32,
) -> Dict[str, object]:
    """Slice a cols x rows item icon sheet into crisp centered transparent square PNGs."""
    im = Image.open(raw_path).convert("RGBA")
    arr = mask_gemini_watermark(np.array(im))
    snapped, block_k = snap_to_native_grid(arr)
    clean = strip_background_and_despill(snapped)

    fg = clean[:, :, 3] > 0
    row_cuts = find_grid_cuts(fg, rows, axis=0)
    col_cuts = find_grid_cuts(fg, cols, axis=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    min_dust = 4 if block_k >= 2 else 12

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= len(names):
                break
            key = names[idx]
            idx += 1

            cell = clean[row_cuts[r] : row_cuts[r + 1], col_cuts[c] : col_cuts[c + 1]].copy()
            cell = remove_small_components(cell, min_pixels=min_dust)
            bb = tight_bbox(cell)
            if bb is None:
                raise ValueError(f"Empty item cell ({r},{c}) for {key}")
            x0, y0, x1, y1 = bb
            crop = cell[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]

            pad = 2
            scale = min((size - pad * 2) / cw, (size - pad * 2) / ch)
            new_w = max(1, int(round(cw * scale)))
            new_h = max(1, int(round(ch * scale)))
            resized = Image.fromarray(crop, mode="RGBA").resize(
                (new_w, new_h), resample=Image.Resampling.NEAREST
            )
            canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
            paste_x = (size - new_w) // 2
            paste_y = (size - new_h) // 2
            canvas.paste(resized, (paste_x, paste_y), resized)

            out_path = out_dir / f"{key}.png"
            canvas.save(out_path, format="PNG", optimize=True)
            saved.append(f"{key}.png ({size}x{size})")

    return {"native_block": block_k, "saved": saved}


def process_props_sheet(
    raw_path: Path,
    out_dir: Path,
    specs: List[Tuple[str, int, int, List[float], bool]],
    cols: int = 4,
    rows: int = 2,
) -> Dict[str, object]:
    """Slice a 4x2 harbor props sheet into crisp transparent PNGs."""
    im = Image.open(raw_path).convert("RGBA")
    arr = mask_gemini_watermark(np.array(im))
    snapped, block_k = snap_to_native_grid(arr)
    clean = strip_background_and_despill(snapped)

    fg = clean[:, :, 3] > 0
    row_cuts = find_grid_cuts(fg, rows, axis=0)
    col_cuts = find_grid_cuts(fg, cols, axis=1)

    out_dir.mkdir(parents=True, exist_ok=True)
    saved = []
    min_dust = 4 if block_k >= 2 else 12

    idx = 0
    for r in range(rows):
        for c in range(cols):
            if idx >= len(specs):
                break
            key, tw, th, _anchor, full_bleed = specs[idx]
            idx += 1

            cell = clean[row_cuts[r] : row_cuts[r + 1], col_cuts[c] : col_cuts[c + 1]].copy()
            cell = remove_small_components(cell, min_pixels=min_dust)
            bb = tight_bbox(cell)
            if bb is None:
                raise ValueError(f"Empty prop cell ({r},{c}) for {key}")
            x0, y0, x1, y1 = bb
            crop = cell[y0:y1, x0:x1]
            ch, cw = crop.shape[:2]

            canvas = Image.new("RGBA", (tw, th), (0, 0, 0, 0))
            if full_bleed:
                # Trim 2px inward margin to avoid edge notches, center-crop square, fill 64x64
                inset = 2 if min(ch, cw) > 16 else 0
                inner_crop = crop[inset : ch - inset, inset : cw - inset]
                ih, iw = inner_crop.shape[:2]
                side = min(ih, iw)
                cy0 = (ih - side) // 2
                cx0 = (iw - side) // 2
                sq = inner_crop[cy0 : cy0 + side, cx0 : cx0 + side].copy()
                sq[:, :, 3] = 255
                resized = Image.fromarray(sq, mode="RGBA").resize(
                    (tw, th), resample=Image.Resampling.NEAREST
                )
                canvas.paste(resized, (0, 0), resized)
            else:
                pad = 2
                scale = min((tw - pad * 2) / cw, (th - pad * 2) / ch)
                new_w = max(1, int(round(cw * scale)))
                new_h = max(1, int(round(ch * scale)))
                resized = Image.fromarray(crop, mode="RGBA").resize(
                    (new_w, new_h), resample=Image.Resampling.NEAREST
                )
                paste_x = (tw - new_w) // 2
                if _anchor[1] <= 0.6:
                    paste_y = (th - new_h) // 2
                else:
                    paste_y = (th - pad) - new_h
                canvas.paste(resized, (paste_x, paste_y), resized)

            out_path = out_dir / f"{key}.png"
            canvas.save(out_path, format="PNG", optimize=True)
            saved.append(f"{key}.png ({tw}x{th})")

    return {"native_block": block_k, "saved": saved}


def write_manifest() -> Path:
    """Write `game/assets/processed/manifest.json` describing all processed assets and palette."""
    all_portraits = list(PORTRAIT_NAMES)
    if (RAW_DIR / "story_portraits_sheet.png").exists():
        all_portraits.extend(STORY_PORTRAIT_NAMES)

    manifest = {
        "version": 2,
        "title": "SALTMERE: CURFEW BELL",
        "artStyle": "16-bit SNES/GBA twilight coastal harbor pixel art",
        "palette": LOCKED_PALETTE,
        "sprites": {
            key: {
                "path": f"/assets/processed/sprites/{key}.png",
                "frameWidth": 32,
                "frameHeight": 48,
                "cols": 4,
                "rows": 4,
                "width": 128,
                "height": 192,
                "anchor": [0.5, 0.96],
                "directions": ["down", "left", "right", "up"],
                "poses": ["idle", "walk_1", "walk_2", "action"],
            }
            for key, _ in CHARACTER_SHEETS
        },
        "portraits": {
            name: {
                "path": f"/assets/processed/portraits/portrait_{name}.png",
                "width": 64,
                "height": 64,
            }
            for name in all_portraits
        },
        "props": {
            key: {
                "path": f"/assets/processed/props/{key}.png",
                "width": tw,
                "height": th,
                "anchor": anchor,
            }
            for key, tw, th, anchor, _ in PROP_SPECS
        },
        "items": {
            name: {
                "path": f"/assets/processed/items/{name}.png",
                "width": 32,
                "height": 32,
            }
            for name in ITEM_NAMES
        },
        "vfx": {
            key: {
                "path": f"/assets/processed/vfx/{key}.png",
                "width": tw,
                "height": th,
                "anchor": anchor,
            }
            for key, tw, th, anchor, _ in VFX_SPECS
        },
    }

    manifest_path = OUT_DIR / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest_path


def main() -> None:
    print(f"Processing raw assets from {RAW_DIR} -> {OUT_DIR}")

    for key, filename in CHARACTER_SHEETS:
        raw_path = RAW_DIR / filename
        if not raw_path.exists():
            print(f"  [WARN] Missing raw character sheet: {raw_path}")
            continue
        out_path = SPRITES_DIR / f"{key}.png"
        info = process_character_sheet(raw_path, out_path)
        print(f"  [SPRITE] {key:10s} -> {out_path.name} ({info['size'][0]}x{info['size'][1]}, native_block={info['native_block']}, frames={info['frames_processed']})")

    portraits_raw = RAW_DIR / "portraits_sheet.png"
    if portraits_raw.exists():
        pinfo = process_portraits_sheet(portraits_raw, PORTRAITS_DIR, PORTRAIT_NAMES)
        print(f"  [PORTRAITS] native_block={pinfo['native_block']}, saved={len(pinfo['saved'])} files")
    else:
        print(f"  [WARN] Missing raw portraits sheet: {portraits_raw}")

    props_raw = RAW_DIR / "props_harbor_raw.png"
    if props_raw.exists():
        prinfo = process_props_sheet(props_raw, PROPS_DIR, PROP_SPECS)
        print(f"  [PROPS] native_block={prinfo['native_block']}, saved={len(prinfo['saved'])} files")
    else:
        print(f"  [WARN] Missing raw props sheet: {props_raw}")

    story_portraits_raw = RAW_DIR / "story_portraits_sheet.png"
    if story_portraits_raw.exists():
        spinfo = process_portraits_sheet(story_portraits_raw, PORTRAITS_DIR, STORY_PORTRAIT_NAMES)
        print(f"  [STORY_PORTRAITS] native_block={spinfo['native_block']}, saved={len(spinfo['saved'])} files")
    else:
        print(f"  [WARN] Missing raw story portraits sheet: {story_portraits_raw}")

    items_raw = RAW_DIR / "items_sheet.png"
    if items_raw.exists():
        iinfo = process_icon_grid_sheet(items_raw, ITEMS_DIR, ITEM_NAMES, cols=4, rows=3, size=32)
        print(f"  [ITEMS] native_block={iinfo['native_block']}, saved={len(iinfo['saved'])} files")
    else:
        print(f"  [WARN] Missing raw items sheet: {items_raw}")

    vfx_raw = RAW_DIR / "combat_vfx_sheet.png"
    if vfx_raw.exists():
        vinfo = process_props_sheet(vfx_raw, VFX_DIR, VFX_SPECS, cols=4, rows=2)
        print(f"  [VFX] native_block={vinfo['native_block']}, saved={len(vinfo['saved'])} files")
    else:
        print(f"  [WARN] Missing raw combat VFX sheet: {vfx_raw}")

    mpath = write_manifest()
    print(f"  [MANIFEST] Wrote {mpath}")


if __name__ == "__main__":
    main()

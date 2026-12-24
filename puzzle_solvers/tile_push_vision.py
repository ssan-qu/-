"""Unsupervised shift-invariant NCC grid tile clusterer (pure numpy + Pillow, zero embedded assets).

Extracts a grid of tile patches from a board image, detects empty cells via per-channel
spatial variance, clusters identical tiles using shift-invariant normalized cross-correlation
(NCC), and self-verifies that every icon cluster has an even multiplicity.
"""

from __future__ import annotations

from collections import Counter
import io
from pathlib import Path

try:
    import numpy as np
    from PIL import Image
except ImportError as exc:  # pragma: no cover
    raise ImportError(
        "tile_push_vision requires optional dependencies: pip install numpy pillow"
    ) from exc


def _group_centers(indices: np.ndarray, gap: int = 3) -> list[float]:
    if indices.size == 0:
        return []
    groups: list[list[int]] = [[int(indices[0])]]
    for x in indices[1:]:
        xi = int(x)
        if xi <= groups[-1][-1] + gap:
            groups[-1].append(xi)
        else:
            groups.append([xi])
    return [float(sum(g)) / len(g) for g in groups]


def detect_framed_grid_rect(
    rgb: np.ndarray,
    rows: int = 14,
    cols: int = 10,
) -> tuple[float, float, float, float]:
    """Detect the inner (x0, y0, x1, y1) pixel bounding box of a wooden-framed tile grid."""
    h, w = rgb.shape[:2]
    r = rgb[:, :, 0].astype(np.int16)
    g = rgb[:, :, 1].astype(np.int16)
    b = rgb[:, :, 2].astype(np.int16)

    wood = (r > 110) & (r < 245) & (g > 55) & (g < 195) & (b < 125) & ((r - b) > 45) & ((r - g) > 15)
    wood_rows = np.where(wood.mean(axis=1) > 0.35)[0]
    wood_cols = np.where(wood.mean(axis=0) > 0.35)[0]

    if wood_rows.size >= 2 and wood_cols.size >= 2:
        frame_top, frame_bot = int(wood_rows[0]), int(wood_rows[-1])
        frame_left, frame_right = int(wood_cols[0]), int(wood_cols[-1])
    else:
        cream = (r > 195) & (g > 195) & (b > 145)
        c_rows = np.where(cream.mean(axis=1) > 0.22)[0]
        c_cols = np.where(cream.mean(axis=0) > 0.22)[0]
        c_rows = c_rows[c_rows > int(h * 0.10)]
        if c_rows.size < 20 or c_cols.size < 20:
            raise ValueError(f"Could not locate framed tile grid in {w}x{h} image")
        frame_top = max(0, int(c_rows[0]) - int(h * 0.012))
        frame_bot = min(h - 1, int(c_rows[-1]) + int(h * 0.018))
        frame_left = max(0, int(c_cols[0]) - int(w * 0.017))
        frame_right = min(w - 1, int(c_cols[-1]) + int(w * 0.017))

    fw = frame_right - frame_left
    fh = frame_bot - frame_top
    if fw < 120 or fh < 160:
        raise ValueError(f"Detected board region too small: {fw}x{fh}")

    est_x0 = frame_left + fw * 0.0173
    est_x1 = frame_right - fw * 0.0173
    est_y0 = frame_top + fh * 0.0127
    est_y1 = frame_bot - fh * 0.0186

    gray = 0.299 * r + 0.587 * g + 0.114 * b
    dark = gray < 115
    iy0, iy1 = max(0, int(est_y0 + 4)), min(h, int(est_y1 - 4))
    ix0, ix1 = max(0, int(est_x0 + 4)), min(w, int(est_x1 - 4))
    vc = [x for x in _group_centers(np.where(dark[iy0:iy1, :].mean(axis=0) > 0.50)[0]) if frame_left + 4 <= x <= frame_right - 4]
    hc = [y for y in _group_centers(np.where(dark[:, ix0:ix1].mean(axis=1) > 0.50)[0]) if frame_top + 4 <= y <= frame_bot - 4]

    gx0, gx1, gy0, gy1 = est_x0, est_x1, est_y0, est_y1
    if len(vc) >= cols + 1:
        cand_x0 = min(vc, key=lambda v: abs(v - est_x0))
        cand_x1 = min(vc, key=lambda v: abs(v - est_x1))
        if abs(cand_x0 - est_x0) < fw * 0.04 and abs(cand_x1 - est_x1) < fw * 0.04 and cand_x1 > cand_x0 + fw * 0.85:
            gx0, gx1 = cand_x0, cand_x1
    if len(hc) >= rows:
        cand_y0 = min(hc, key=lambda v: abs(v - est_y0))
        if abs(cand_y0 - est_y0) < fh * 0.04:
            gy0 = cand_y0
            if len(hc) >= rows + 1:
                cand_y1 = min(hc, key=lambda v: abs(v - est_y1))
                if abs(cand_y1 - est_y1) < fh * 0.04:
                    gy1 = cand_y1
    return gx0, gy0, gx1, gy1


def _is_empty_cell(cell_rgb: np.ndarray) -> bool:
    h, w = cell_rgb.shape[:2]
    my, mx = max(2, h // 8), max(2, w // 8)
    inner = cell_rgb[my : h - my, mx : w - mx]
    r = inner[:, :, 0].astype(np.int16)
    g = inner[:, :, 1].astype(np.int16)
    b = inner[:, :, 2].astype(np.int16)
    cream_ratio = float(((r > 200) & (g > 200) & (b > 155)).mean())
    spatial_std = float(inner.astype(np.float32).std(axis=(0, 1)).mean())
    return cream_ratio < 0.04 and spatial_std < 18.0


def compute_shift_invariant_ncc(cores: np.ndarray) -> np.ndarray:
    """Compute pairwise shift-invariant NCC similarity matrix across (M, H, W, 3) patches."""
    m = cores.shape[0]
    if m == 0:
        return np.zeros((0, 0), dtype=np.float32)
    margin = 3
    th = cores.shape[1] - 2 * margin
    tw = cores.shape[2] - 2 * margin

    tmpls = cores[:, margin : margin + th, margin : margin + tw, :].reshape(m, -1)
    tmpls = tmpls - tmpls.mean(axis=1, keepdims=True)
    tmpls_n = tmpls / np.maximum(np.linalg.norm(tmpls, axis=1, keepdims=True), 1e-6)

    best = np.full((m, m), -1.0, dtype=np.float32)
    for dy in range(1, 2 * margin):
        for dx in range(1, 2 * margin):
            shifted = cores[:, dy : dy + th, dx : dx + tw, :].reshape(m, -1)
            shifted = shifted - shifted.mean(axis=1, keepdims=True)
            shifted_n = shifted / np.maximum(np.linalg.norm(shifted, axis=1, keepdims=True), 1e-6)
            np.maximum(best, shifted_n @ tmpls_n.T, out=best)

    best = np.maximum(best, best.T)
    np.fill_diagonal(best, 1.0)
    return best


def _cluster_from_similarity(sim: np.ndarray, threshold: float) -> list[int]:
    n = sim.shape[0]
    parent = list(range(n))

    def find(a: int) -> int:
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for i in range(n):
        row = sim[i]
        for j in range(i + 1, n):
            if row[j] >= threshold:
                ra, rb = find(i), find(j)
                if ra != rb:
                    parent[ra] = rb
    return [find(i) for i in range(n)]


def cluster_grid_image(
    image_source: str | Path | bytes,
    *,
    rows: int = 14,
    cols: int = 10,
    grid_rect: tuple[float, float, float, float] | None = None,
) -> dict:
    """Slice a tile-grid image and cluster non-empty cells into even-multiplicity tile IDs."""
    if isinstance(image_source, (bytes, bytearray)):
        pil_img = Image.open(io.BytesIO(image_source)).convert("RGB")
    else:
        pil_img = Image.open(image_source).convert("RGB")

    rgb = np.asarray(pil_img, dtype=np.uint8)
    img_h, img_w = rgb.shape[:2]
    gx0, gy0, gx1, gy1 = grid_rect if grid_rect is not None else detect_framed_grid_rect(rgb, rows=rows, cols=cols)

    xs = np.linspace(gx0, gx1, cols + 1)
    ys = np.linspace(gy0, gy1, rows + 1)

    non_empty_coords: list[tuple[int, int]] = []
    cores_list: list[np.ndarray] = []

    for r in range(rows):
        for c in range(cols):
            x0, x1 = int(round(xs[c])), int(round(xs[c + 1]))
            y0, y1 = int(round(ys[r])), int(round(ys[r + 1]))
            cell = rgb[max(0, y0) : min(img_h, y1), max(0, x0) : min(img_w, x1)]
            if cell.size == 0 or _is_empty_cell(cell):
                continue

            cx = 0.5 * (xs[c] + xs[c + 1])
            cy = 0.5 * (ys[r] + ys[r + 1])
            half = max(6, int(min(xs[c + 1] - xs[c], ys[r + 1] - ys[r]) * 0.40))
            sy0, sy1 = max(0, int(round(cy)) - half), min(img_h, int(round(cy)) + half)
            sx0, sx1 = max(0, int(round(cx)) - half), min(img_w, int(round(cx)) + half)
            patch = pil_img.crop((sx0, sy0, sx1, sy1)).resize((38, 38), Image.Resampling.BILINEAR)
            cores_list.append(np.asarray(patch, dtype=np.float32))
            non_empty_coords.append((r, c))

    tile_count = len(non_empty_coords)
    if tile_count == 0 or tile_count % 2 != 0:
        raise ValueError(f"Expected a positive even tile count, found {tile_count}")

    sim = compute_shift_invariant_ncc(np.stack(cores_list, axis=0))
    best_choice = None
    for thresh in (0.91, 0.89, 0.87, 0.85, 0.83, 0.80, 0.78, 0.93):
        labels = _cluster_from_similarity(sim, thresh)
        counts = Counter(labels)
        odd = sum(1 for v in counts.values() if v % 2 != 0)
        intra = [float(sim[i, j]) for i in range(tile_count) for j in range(i + 1, tile_count) if labels[i] == labels[j]]
        inter = [float(sim[i, j]) for i in range(tile_count) for j in range(i + 1, tile_count) if labels[i] != labels[j]]
        min_intra = min(intra) if intra else 1.0
        max_inter = max(inter) if inter else 0.0
        key = (odd, -(min_intra - max_inter), abs(thresh - 0.87))
        if best_choice is None or key < best_choice[0]:
            best_choice = (key, thresh, labels, odd, min_intra, max_inter)

    assert best_choice is not None
    _, chosen_thresh, labels, odd_clusters, min_intra, max_inter = best_choice
    if odd_clusters != 0:
        raise ValueError(f"Clustering failed parity self-check: {odd_clusters} odd cluster(s)")

    roots = sorted(set(labels))
    root_to_id = {root: idx + 1 for idx, root in enumerate(roots)}
    grid = [[0 for _ in range(cols)] for _ in range(rows)]
    for idx, (r, c) in enumerate(non_empty_coords):
        grid[r][c] = root_to_id[labels[idx]]

    return {
        "rows": rows,
        "cols": cols,
        "grid": grid,
        "tileCount": tile_count,
        "clusterCount": len(roots),
        "threshold": chosen_thresh,
        "minIntraNcc": round(min_intra, 4),
        "maxInterNcc": round(max_inter, 4),
    }

"""Unit tests for 2D tile-push pair elimination solver, verifier, and optional vision clusterer."""

from __future__ import annotations

import io
import unittest

from puzzle_solvers.tile_push_solver import solve_tile_push
from puzzle_solvers.tile_push_verifier import verify_tile_push

try:
    from PIL import Image, ImageDraw
    from puzzle_solvers.tile_push_vision import cluster_grid_image

    HAS_VISION_DEPS = True
except ImportError:
    HAS_VISION_DEPS = False


def _draw_synthetic_grid_png(grid: list[list[int]]) -> bytes:
    rows, cols = len(grid), len(grid[0])
    w, h = 400, 760
    img = Image.new("RGB", (w, h), (78, 198, 128))
    draw = ImageDraw.Draw(img)
    draw.rectangle([10, 120, 390, 670], fill=(182, 120, 52), outline=(92, 54, 18), width=2)
    gx0, gy0, gx1, gy1 = 20, 130, 380, 654
    draw.rectangle([gx0, gy0, gx1, gy1], fill=(78, 198, 128))

    palette = [
        (220, 50, 50), (50, 120, 230), (240, 170, 30), (160, 60, 210),
        (40, 175, 165), (230, 95, 155), (110, 165, 45), (140, 85, 45),
    ]
    cw, ch = (gx1 - gx0) / cols, (gy1 - gy0) / rows
    for r in range(rows):
        for c in range(cols):
            val = grid[r][c]
            if val == 0:
                continue
            x0, y0 = int(round(gx0 + c * cw)), int(round(gy0 + r * ch))
            x1, y1 = int(round(gx0 + (c + 1) * cw)), int(round(gy0 + (r + 1) * ch))
            draw.rectangle([x0 + 1, y0 + 1, x1 - 1, y1 - 1], fill=(244, 245, 212), outline=(65, 55, 35), width=1)
            col = palette[(val - 1) % len(palette)]
            shape = (val - 1) // len(palette)
            cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
            rad = int(min(cw, ch) * 0.28)
            if shape % 3 == 0:
                draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col, outline=(30, 30, 30), width=1)
            elif shape % 3 == 1:
                draw.rectangle([cx - rad, cy - rad, cx + rad, cy + rad], fill=col, outline=(30, 30, 30), width=1)
            else:
                draw.polygon([(cx, cy - rad), (cx + rad, cy + rad), (cx - rad, cy + rad)], fill=col, outline=(30, 30, 30))

    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


class TilePushTests(unittest.TestCase):
    def test_verifier_perpendicular_push_and_same_axis_rejection(self) -> None:
        grid = [
            [0, 2, 1, 2],
            [0, 1, 0, 0],
            [0, 1, 1, 0],
        ]
        moves = [
            {"kind": 1, "r1": 1, "c1": 1, "r2": 0, "c2": 2, "dr": 0, "dc": 1, "dist": 1},
            {"kind": 0, "r1": 2, "c1": 1, "r2": 2, "c2": 2},
            {"kind": 0, "r1": 0, "c1": 1, "r2": 0, "c2": 3},
        ]
        rep = verify_tile_push(grid, moves)
        self.assertTrue(rep["verified"])
        self.assertEqual(rep["confirmClicks"], 1)
        self.assertEqual(rep["steps"][0]["matchCount"], 2)

        # Pushing along the same axis to match a tile behind it must be rejected
        bad_grid = [[1, 0, 1, 2, 0], [0, 0, 0, 2, 0]]
        bad_moves = [
            {"kind": 1, "r1": 0, "c1": 2, "r2": 0, "c2": 0, "dr": 0, "dc": 1, "dist": 1},
            {"kind": 0, "r1": 0, "c1": 4, "r2": 1, "c2": 3},
        ]
        with self.assertRaises(ValueError):
            verify_tile_push(bad_grid, bad_moves)

    def test_cpp_solver_contiguous_push(self) -> None:
        grid = [
            [0, 1, 0, 0],
            [1, 2, 0, 0],
            [0, 0, 2, 0],
        ]
        res = solve_tile_push(grid, seconds=5.0, workers=1)
        self.assertEqual(res["status"], "solved")
        self.assertTrue(res["verified"])
        self.assertEqual(res["totalSteps"], 2)
        self.assertGreaterEqual(res["pushMoves"], 1)

    @unittest.skipUnless(HAS_VISION_DEPS, "Optional numpy/pillow not installed")
    def test_unsupervised_ncc_clustering_on_synthetic_board(self) -> None:
        grid = [[0 for _ in range(10)] for _ in range(14)]
        layout = [
            (2, 2, 1), (2, 5, 1),
            (3, 2, 2), (4, 2, 2),
            (4, 4, 3), (4, 7, 3),
            (5, 3, 4), (5, 4, 5), (6, 4, 4), (6, 5, 5),
            (7, 1, 6), (7, 8, 6),
            (8, 2, 7), (8, 3, 7),
            (9, 4, 8), (11, 4, 8),
            (9, 6, 9), (9, 7, 10), (10, 7, 9), (10, 8, 10),
            (11, 1, 11), (11, 2, 11),
            (12, 5, 12), (12, 8, 12),
        ]
        for r, c, t in layout:
            grid[r][c] = t
        parsed = cluster_grid_image(_draw_synthetic_grid_png(grid))
        self.assertEqual(parsed["tileCount"], 24)
        self.assertEqual(parsed["clusterCount"], 12)
        res = solve_tile_push(parsed["grid"], seconds=5.0, workers=2)
        self.assertEqual(res["status"], "solved")
        self.assertTrue(res["verified"])
        self.assertEqual(res["totalSteps"], 12)


if __name__ == "__main__":
    unittest.main()

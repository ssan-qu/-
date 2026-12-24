"""Synthetic unit tests for layered 3-match (static, cooldown-constrained, and dynamic XorShift)."""

from __future__ import annotations

from collections import deque
import random
import unittest

from puzzle_solvers.match3_cooldown import optimize_cooldown_order
from puzzle_solvers.match3_solver import solve_layered_match3
from puzzle_solvers.match3_verifier import (
    COOLDOWN_STEPS,
    COOLDOWN_TILE_TYPE,
    COOLDOWN_TRIGGER_THRESHOLD,
    Tile,
    blocker_masks,
    verify_match3,
)


def _tile(i: int, kind: int, x: int = 0, y: int = 0, layer: int = 1, meta_type: int = 0) -> Tile:
    return Tile(id=f"{layer}-{x}-{y}-{i}", type=kind, x=x, y=y, layer=layer, meta_type=meta_type)


def _exhaustive(tiles: list[Tile]) -> bool:
    queue = deque([(tuple(range(len(tiles))), ())])
    seen = set(queue)
    while queue:
        rem, tray = queue.popleft()
        if not rem:
            return not tray
        for i in rem:
            c = tiles[i]
            if any(
                tiles[j].layer > c.layer and abs(tiles[j].x - c.x) < 8 and abs(tiles[j].y - c.y) < 8
                for j in rem
            ):
                continue
            nt = list(tray) + [c.type]
            if nt.count(c.type) == 3:
                nt = [t for t in nt if t != c.type]
            if len(nt) >= 7:
                continue
            st = (tuple(j for j in rem if j != i), tuple(sorted(nt)))
            if st not in seen:
                seen.add(st)
                queue.append(st)
    return False


class Match3SolverTests(unittest.TestCase):
    def test_verifier_rules_and_overlap_boundary(self) -> None:
        types = [1, 2, 3, 4, 5, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5]
        tiles = [_tile(i, t, x=i * 8) for i, t in enumerate(types)]
        res = verify_match3(tiles, list(range(len(tiles))))
        self.assertTrue(res["verified"])
        self.assertEqual(res["peakBeforeElimination"], 7)
        self.assertEqual(res["peakAfterElimination"], 6)

        bad_tiles = [_tile(i, i + 1, x=i * 8) for i in range(7)]
        with self.assertRaises(ValueError):
            verify_match3(bad_tiles, list(range(7)))

        overlap = [_tile(0, 1), _tile(1, 1, x=8, layer=2), _tile(2, 1, y=8, layer=2), _tile(3, 1, x=7, y=7, layer=5)]
        self.assertEqual(blocker_masks(overlap)[0], 1 << 3)

    def test_reverse_beam_matches_exhaustive_on_random_boards(self) -> None:
        rng = random.Random(123)
        for attempt in range(10):
            types = [1, 2, 3, 4] * 3
            rng.shuffle(types)
            coords = rng.sample(
                [(x, y, l) for x in (0, 4, 8) for y in (0, 4, 8) for l in (1, 2, 3)],
                len(types),
            )
            tiles = [_tile(i, t, *pos) for i, (t, pos) in enumerate(zip(types, coords))]
            expected = _exhaustive(tiles)
            res = solve_layered_match3(tiles, seconds=5.0, workers=2)
            if expected:
                self.assertEqual(res["status"], "solved", f"attempt {attempt}")
                self.assertTrue(verify_match3(tiles, res["order"])["verified"])
            else:
                self.assertNotEqual(res["status"], "solved", f"attempt {attempt}")

    def test_cooldown_cap_and_sliding_post_optimizer(self) -> None:
        tiles = []
        cid = 0
        for col in range(12):
            tiles.append(_tile(cid, COOLDOWN_TILE_TYPE, x=col * 8, y=0, layer=1))
            cid += 1
        for col in range(12):
            tiles.append(_tile(cid, (col // 3) + 1, x=col * 8, y=0, layer=2))
            cid += 1
        res = solve_layered_match3(tiles, seconds=5.0, workers=2)
        self.assertEqual(res["status"], "solved")
        rep = verify_match3(tiles, res["order"])
        self.assertTrue(rep["verified"])
        self.assertTrue(rep["cooldown"]["withinThreshold"])
        self.assertLess(rep["cooldown"]["hotPickups"], COOLDOWN_TRIGGER_THRESHOLD)

        # Sliding post-optimizer on a deliberately hot valid order
        opt_tiles = [
            _tile(0, COOLDOWN_TILE_TYPE, x=0, y=0, layer=1),
            _tile(1, COOLDOWN_TILE_TYPE, x=8, y=0, layer=1),
            _tile(2, COOLDOWN_TILE_TYPE, x=16, y=0, layer=1),
            _tile(3, 1, x=0, y=0, layer=2),
            _tile(4, 1, x=8, y=0, layer=2),
            _tile(5, 1, x=16, y=0, layer=2),
            _tile(6, 2, x=0, y=16, layer=1),
            _tile(7, 2, x=8, y=16, layer=1),
            _tile(8, 2, x=16, y=16, layer=1),
            _tile(9, 3, x=0, y=24, layer=1),
            _tile(10, 3, x=8, y=24, layer=1),
            _tile(11, 3, x=16, y=24, layer=1),
            _tile(12, 4, x=0, y=32, layer=1),
            _tile(13, 4, x=8, y=32, layer=1),
            _tile(14, 4, x=16, y=32, layer=1),
            _tile(15, 5, x=0, y=40, layer=1),
            _tile(16, 5, x=8, y=40, layer=1),
            _tile(17, 5, x=16, y=40, layer=1),
        ]
        hot_order = [3, 4, 5, 0, 1, 2, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]
        fixed, info = optimize_cooldown_order(opt_tiles, hot_order)
        after = verify_match3(opt_tiles, fixed)
        self.assertTrue(after["verified"])
        self.assertEqual(after["cooldown"]["hotPickups"], 0)
        self.assertEqual(info["status"], "improved")
        for d in after["cooldown"]["details"]:
            self.assertGreaterEqual(d["cooldown"], COOLDOWN_STEPS)

    def test_dynamic_xorshift_hybrid_solver(self) -> None:
        tiles = [
            _tile(0, 1, x=0, y=0, layer=2, meta_type=0),
            _tile(1, 1, x=8, y=0, layer=2, meta_type=0),
            _tile(2, 1, x=16, y=0, layer=2, meta_type=0),
            _tile(3, 2, x=0, y=8, layer=2, meta_type=0),
            _tile(4, 2, x=8, y=8, layer=2, meta_type=0),
            _tile(5, 2, x=16, y=8, layer=2, meta_type=0),
            _tile(6, 3, x=0, y=16, layer=2, meta_type=0),
            _tile(7, 3, x=8, y=16, layer=2, meta_type=0),
            _tile(8, 3, x=16, y=16, layer=2, meta_type=0),
            _tile(9, 4, x=0, y=0, layer=1, meta_type=2),
            _tile(10, 4, x=8, y=0, layer=1, meta_type=2),
            _tile(11, 4, x=16, y=0, layer=1, meta_type=2),
            _tile(12, 5, x=0, y=8, layer=1, meta_type=2),
            _tile(13, 5, x=8, y=8, layer=1, meta_type=2),
            _tile(14, 5, x=16, y=8, layer=1, meta_type=2),
            _tile(15, 9, x=0, y=16, layer=1, meta_type=2),
            _tile(16, 9, x=8, y=16, layer=1, meta_type=2),
            _tile(17, 9, x=16, y=16, layer=1, meta_type=2),
        ]
        seed = [120996425, 2590960281, 4291917987, 3377028227]
        res = solve_layered_match3(tiles, seconds=5.0, workers=2, dynamic_seed=seed, normal_pool_size=9)
        self.assertEqual(res["status"], "solved")
        self.assertTrue(res["verified"])
        self.assertTrue(res["dynamicMode"])


if __name__ == "__main__":
    unittest.main()

"""Unit tests for rectangular Sum-to-10 (Fruit Box) verifier and C++17 Beam+LNS optimizer."""

from __future__ import annotations

import unittest

from puzzle_solvers.sum10_solver import solve_sum10
from puzzle_solvers.sum10_verifier import verify_sum10


class Sum10Tests(unittest.TestCase):
    def test_verifier_and_empty_cells(self) -> None:
        grid = [
            [1, 0, 2, 7],
            [9, 0, 5, 5],
        ]
        with self.assertRaises(ValueError):
            verify_sum10(grid, [{"r1": 0, "c1": 2, "r2": 0, "c2": 3}])

        rep = verify_sum10(
            grid,
            [
                {"r1": 0, "c1": 0, "r2": 1, "c2": 0},
                {"r1": 1, "c1": 2, "r2": 1, "c2": 3},
            ],
        )
        self.assertTrue(rep["verified"])
        self.assertEqual(rep["clearedTiles"], 4)
        self.assertEqual(rep["remainingTiles"], 2)

    def test_cpp_beam_lns_full_clear(self) -> None:
        grid = [
            [4, 2, 9, 1],
            [3, 1, 8, 2],
            [5, 5, 7, 3],
            [6, 4, 1, 9],
        ]
        res = solve_sum10(grid, seconds=0.5, workers=2)
        self.assertEqual(res["status"], "solved")
        self.assertTrue(res["verified"])
        self.assertEqual(res["clearedTiles"], 16)
        self.assertEqual(res["remainingTiles"], 0)


if __name__ == "__main__":
    unittest.main()

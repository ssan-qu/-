"""Independent forward replay verifier for rectangular Sum-to-10 (Fruit Box) puzzles."""

from __future__ import annotations


def verify_sum10(initial_grid: list[list[int]], moves: list[dict]) -> dict:
    """Independently simulate each rectangular selection, verifying every move sums to 10."""
    rows = len(initial_grid)
    cols = len(initial_grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        raise ValueError("Empty grid")

    grid = [list(row) for row in initial_grid]
    total_tiles = sum(1 for row in grid for v in row if v > 0)
    steps: list[dict] = []
    cleared_total = 0

    for idx, raw in enumerate(moves):
        step_num = idx + 1
        r1, c1 = int(raw["r1"]), int(raw["c1"])
        r2, c2 = int(raw["r2"]), int(raw["c2"])
        if r1 > r2:
            r1, r2 = r2, r1
        if c1 > c2:
            c1, c2 = c2, c1
        if not (0 <= r1 <= r2 < rows and 0 <= c1 <= c2 < cols):
            raise ValueError(f"Step {step_num}: rectangle ({r1},{c1})->({r2},{c2}) out of bounds")

        digits = [grid[r][c] for r in range(r1, r2 + 1) for c in range(c1, c2 + 1) if grid[r][c] > 0]
        if len(digits) < 2 or sum(digits) != 10:
            raise ValueError(f"Step {step_num}: rectangle sum={sum(digits)} != 10 (digits={digits})")

        for r in range(r1, r2 + 1):
            for c in range(c1, c2 + 1):
                grid[r][c] = 0

        cleared_total += len(digits)
        steps.append({
            "step": step_num,
            "r1": r1,
            "c1": c1,
            "r2": r2,
            "c2": c2,
            "cnt": len(digits),
            "digits": digits,
            "cumulativeCleared": cleared_total,
        })

    remaining = sum(1 for row in grid for v in row if v > 0)
    return {
        "verified": True,
        "totalTiles": total_tiles,
        "clearedTiles": cleared_total,
        "remainingTiles": remaining,
        "totalSteps": len(steps),
        "steps": steps,
    }

"""Independent forward replay verifier for 2D tile-push pair elimination puzzles."""

from __future__ import annotations

from collections import Counter


DIRS = ((-1, 0), (1, 0), (0, -1), (0, 1))
DIR_NAMES = {(-1, 0): "UP", (1, 0): "DOWN", (0, -1): "LEFT", (0, 1): "RIGHT"}


def _line_of_sight_clear(grid: list[list[int]], r1: int, c1: int, r2: int, c2: int) -> bool:
    if r1 == r2 and c1 == c2:
        return False
    if r1 == r2:
        lo, hi = (c1, c2) if c1 < c2 else (c2, c1)
        return all(grid[r1][c] == 0 for c in range(lo + 1, hi))
    if c1 == c2:
        lo, hi = (r1, r2) if r1 < r2 else (r2, r1)
        return all(grid[r][c1] == 0 for r in range(lo + 1, hi))
    return False


def _visible_matches(
    grid: list[list[int]],
    r: int,
    c: int,
    tile_type: int,
    dirs: tuple[tuple[int, int], ...] = DIRS,
) -> list[tuple[int, int]]:
    rows = len(grid)
    cols = len(grid[0])
    matches: list[tuple[int, int]] = []
    for dr, dc in dirs:
        cr, cc = r + dr, c + dc
        while 0 <= cr < rows and 0 <= cc < cols:
            v = grid[cr][cc]
            if v != 0:
                if v == tile_type:
                    matches.append((cr, cc))
                break
            cr += dr
            cc += dc
    return matches


def verify_tile_push(initial_grid: list[list[int]], moves: list[dict]) -> dict:
    """Independently simulate every direct pair and perpendicular contiguous-push move."""
    rows = len(initial_grid)
    cols = len(initial_grid[0]) if rows else 0
    if rows == 0 or cols == 0:
        raise ValueError("Empty grid")

    grid = [list(row) for row in initial_grid]
    counts = Counter(v for row in grid for v in row if v > 0)
    if any(cnt % 2 != 0 for cnt in counts.values()):
        raise ValueError("Initial grid has odd tile counts")
    total_tiles = sum(counts.values())

    steps: list[dict] = []
    direct_count = 0
    push_count = 0
    ambiguous_count = 0

    for idx, raw_move in enumerate(moves):
        step_num = idx + 1
        kind = int(raw_move["kind"])
        r1, c1 = int(raw_move["r1"]), int(raw_move["c1"])
        r2, c2 = int(raw_move["r2"]), int(raw_move["c2"])
        if not (0 <= r1 < rows and 0 <= c1 < cols and 0 <= r2 < rows and 0 <= c2 < cols):
            raise ValueError(f"Step {step_num}: coordinates out of range")

        tile_type = grid[r1][c1]
        if tile_type <= 0:
            raise ValueError(f"Step {step_num}: source ({r1},{c1}) is empty")

        if kind == 0:
            if grid[r2][c2] != tile_type:
                raise ValueError(f"Step {step_num}: direct match tile mismatch")
            if not _line_of_sight_clear(grid, r1, c1, r2, c2):
                raise ValueError(f"Step {step_num}: line of sight blocked between ({r1},{c1}) and ({r2},{c2})")
            grid[r1][c1] = 0
            grid[r2][c2] = 0
            direct_count += 1
            steps.append({
                "step": step_num,
                "kind": 0,
                "r1": r1,
                "c1": c1,
                "r2": r2,
                "c2": c2,
                "tileType": tile_type,
                "matchCount": 1,
                "needsConfirmClick": False,
            })
        elif kind == 1:
            dr, dc = int(raw_move["dr"]), int(raw_move["dc"])
            dist = int(raw_move["dist"])
            if (dr, dc) not in DIRS or dist < 1:
                raise ValueError(f"Step {step_num}: invalid push vector ({dr},{dc}) dist={dist}")

            run: list[tuple[int, int, int]] = []
            cr, cc = r1, c1
            while 0 <= cr < rows and 0 <= cc < cols and grid[cr][cc] != 0:
                run.append((cr, cc, grid[cr][cc]))
                cr += dr
                cc += dc
            empty_space = 0
            while 0 <= cr < rows and 0 <= cc < cols and grid[cr][cc] == 0:
                empty_space += 1
                cr += dr
                cc += dc
            if dist > empty_space:
                raise ValueError(f"Step {step_num}: push distance {dist} exceeds empty space {empty_space}")

            shifted = [row[:] for row in grid]
            for rr, cc, _ in run:
                shifted[rr][cc] = 0
            for rr, cc, val in run:
                shifted[rr + dist * dr][cc + dist * dc] = val

            nr, nc = r1 + dist * dr, c1 + dist * dc
            perp_dirs = ((-1, 0), (1, 0)) if dr == 0 else ((0, -1), (0, 1))
            matches = _visible_matches(shifted, nr, nc, tile_type, dirs=perp_dirs)
            if (r2, c2) not in matches:
                raise ValueError(
                    f"Step {step_num}: pushed tile at ({nr},{nc}) cannot see perpendicular target ({r2},{c2})"
                )

            shifted[nr][nc] = 0
            shifted[r2][c2] = 0
            grid = shifted
            match_count = len(matches)
            needs_confirm = match_count > 1
            push_count += 1
            if needs_confirm:
                ambiguous_count += 1

            steps.append({
                "step": step_num,
                "kind": 1,
                "r1": r1,
                "c1": c1,
                "r2": r2,
                "c2": c2,
                "dr": dr,
                "dc": dc,
                "dir": DIR_NAMES[(dr, dc)],
                "dist": dist,
                "nr": nr,
                "nc": nc,
                "tileType": tile_type,
                "matchCount": match_count,
                "needsConfirmClick": needs_confirm,
            })
        else:
            raise ValueError(f"Step {step_num}: unknown move kind {kind}")

    remaining = sum(1 for row in grid for v in row if v != 0)
    if remaining != 0:
        raise ValueError(f"Incomplete solution: {remaining} tiles remain")

    return {
        "verified": True,
        "totalTiles": total_tiles,
        "totalSteps": len(steps),
        "directClicks": direct_count,
        "pushMoves": push_count,
        "confirmClicks": ambiguous_count,
        "steps": steps,
    }

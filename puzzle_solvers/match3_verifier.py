"""Independent forward replay verifier for layered 3-match slot puzzles.

Supports static boards, cooldown-constrained tiles (e.g. type 17), and deterministic
XorShift128Plus dynamic reshuffling tiles (meta_type == 2).
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from .rng import post_normal_shuffle_rng, xorshift_shuffle_inplace


CELL_SIZE = 8
SLOT_CAPACITY = 7
COOLDOWN_TILE_TYPE = 17
COOLDOWN_STEPS = 4
COOLDOWN_TRIGGER_THRESHOLD = 10


@dataclass(frozen=True)
class Tile:
    id: str
    type: int
    x: int
    y: int
    layer: int
    meta_type: int = 0


def blocker_masks(tiles: list[Tile], cell_size: int = CELL_SIZE) -> list[int]:
    """Return bitmask of upper-layer tiles blocking each tile."""
    return [
        sum(
            1 << j
            for j, upper in enumerate(tiles)
            if upper.layer > tile.layer
            and abs(upper.x - tile.x) < cell_size
            and abs(upper.y - tile.y) < cell_size
        )
        for tile in tiles
    ]


def dynamic_tile_order(tiles: list[Tile]) -> list[int]:
    """Canonical ordering of dynamic reshuffle tiles (meta_type == 2)."""
    indices = [i for i, t in enumerate(tiles) if t.meta_type == 2]
    indices.sort(key=lambda i: (tiles[i].layer, tiles[i].y, tiles[i].x, i))
    return indices


def verify_match3(
    tiles: list[Tile],
    order: list[int],
    *,
    seed: list[int] | None = None,
    normal_pool_size: int | None = None,
    cooldown_type: int = COOLDOWN_TILE_TYPE,
    cooldown_steps: int = COOLDOWN_STEPS,
    cooldown_threshold: int = COOLDOWN_TRIGGER_THRESHOLD,
) -> dict:
    """Independently simulate and verify a click sequence from literal coordinates and tray state."""
    remaining = set(range(len(tiles)))
    tray: list[int] = []
    steps: list[dict] = []
    peak = 0
    stable_peak = 0
    triples = 0

    dynamic_indices = dynamic_tile_order(tiles)
    dynamic_mode = bool(dynamic_indices and seed)
    current_types = [t.type for t in tiles]
    rng = None

    if dynamic_mode:
        assert seed is not None
        pool_n = (
            int(normal_pool_size)
            if normal_pool_size is not None
            else sum(1 for t in tiles if t.meta_type == 0)
        )
        rng = post_normal_shuffle_rng(seed, pool_n)
        vals = [tiles[i].type for i in dynamic_indices]
        xorshift_shuffle_inplace(vals, rng)
        for idx, val in zip(dynamic_indices, vals):
            current_types[idx] = val

    cooldown_ids = {i for i, t in enumerate(tiles) if t.type == cooldown_type}
    exposed_at: dict[int, int] = {}
    cooldown_events: list[dict] = []

    def first_blocker(idx: int) -> int | None:
        tile = tiles[idx]
        for j in remaining:
            if j == idx:
                continue
            upper = tiles[j]
            if (
                upper.layer > tile.layer
                and abs(upper.x - tile.x) < CELL_SIZE
                and abs(upper.y - tile.y) < CELL_SIZE
            ):
                return j
        return None

    for step_idx, i in enumerate(order):
        step_num = step_idx + 1
        for ci in cooldown_ids:
            if ci in remaining and ci not in exposed_at and first_blocker(ci) is None:
                exposed_at[ci] = step_idx

        if i not in remaining:
            raise ValueError(f"Step {step_num}: missing or repeated tile index {i}")
        blk = first_blocker(i)
        if blk is not None:
            raise ValueError(f"Step {step_num}: tile {tiles[i].id} is blocked by {tiles[blk].id}")
        if len(tray) >= SLOT_CAPACITY:
            raise ValueError(f"Step {step_num}: slot tray already full")

        eff_type = current_types[i]
        cd_val = None
        if i in cooldown_ids:
            cd_val = step_idx - exposed_at.get(i, step_idx)
            cooldown_events.append({
                "step": step_num,
                "tileIndex": i,
                "cooldown": cd_val,
                "hot": cd_val < cooldown_steps,
            })

        matching = [j for j, kind in enumerate(tray) if kind == eff_type]
        tray.insert(matching[-1] + 1 if matching else len(tray), eff_type)
        peak = max(peak, len(tray))
        eliminated = tray.count(eff_type) == 3
        if eliminated:
            tray = [k for k in tray if k != eff_type]
            triples += 1
        if len(tray) >= SLOT_CAPACITY:
            raise ValueError(f"Step {step_num}: tray overflow ({len(tray)} tiles without elimination)")

        remaining.remove(i)
        stable_peak = max(stable_peak, len(tray))

        if dynamic_mode and eliminated and rng is not None:
            rem_dyn = [di for di in dynamic_indices if di in remaining]
            if rem_dyn:
                vals = [current_types[di] for di in rem_dyn]
                xorshift_shuffle_inplace(vals, rng)
                for di, val in zip(rem_dyn, vals):
                    current_types[di] = val

        steps.append({
            "step": step_num,
            "index": i,
            "id": tiles[i].id,
            "type": eff_type,
            "eliminated": eliminated,
            "traySize": len(tray),
            "cooldown": cd_val,
        })

    if remaining or tray:
        raise ValueError("Incomplete solution: board or tray is not empty")

    hot_count = sum(1 for row in cooldown_events if row["hot"])
    return {
        "verified": True,
        "triples": triples,
        "peakBeforeElimination": peak,
        "peakAfterElimination": stable_peak,
        "dynamicMode": dynamic_mode,
        "cooldown": {
            "total": len(cooldown_ids),
            "hotPickups": hot_count,
            "withinThreshold": hot_count < cooldown_threshold,
            "details": cooldown_events,
        },
        "steps": steps,
    }

"""Topology-aware sliding post-optimizer to defer hot cooldown-tile pickups."""

from __future__ import annotations

from collections import Counter

from .match3_verifier import COOLDOWN_STEPS, COOLDOWN_TILE_TYPE, SLOT_CAPACITY, Tile, blocker_masks


def _is_legal_tray(tiles: list[Tile], order: list[int]) -> bool:
    tray: list[int] = []
    counts: Counter = Counter()
    for idx in order:
        t = tiles[idx].type
        tray.append(t)
        counts[t] += 1
        if counts[t] == 3:
            tray = [x for x in tray if x != t]
            counts[t] = 0
        if len(tray) >= SLOT_CAPACITY:
            return False
    return not tray


def _is_legal_occlusion(order: list[int], blockers: list[int]) -> bool:
    remaining = (1 << len(order)) - 1
    for idx in order:
        if blockers[idx] & remaining:
            return False
        remaining ^= 1 << idx
    return True


def cooldown_stats(
    tiles: list[Tile],
    order: list[int],
    blockers: list[int],
    *,
    cooldown_type: int = COOLDOWN_TILE_TYPE,
    cooldown_steps: int = COOLDOWN_STEPS,
) -> tuple[int, list[tuple[int, int, int]]]:
    remaining = (1 << len(tiles)) - 1
    exposed: dict[int, int] = {}
    cd_ids = [i for i, t in enumerate(tiles) if t.type == cooldown_type]
    rows: list[tuple[int, int, int]] = []
    for step, idx in enumerate(order):
        for ci in cd_ids:
            if ((remaining >> ci) & 1) and ci not in exposed and not (blockers[ci] & remaining):
                exposed[ci] = step
        if tiles[idx].type == cooldown_type:
            rows.append((step, idx, step - exposed.get(idx, step)))
        remaining ^= 1 << idx
    hot = sum(1 for _, _, cd in rows if cd < cooldown_steps)
    return hot, rows


def optimize_cooldown_order(
    tiles: list[Tile],
    order: list[int],
    *,
    cooldown_type: int = COOLDOWN_TILE_TYPE,
    cooldown_steps: int = COOLDOWN_STEPS,
) -> tuple[list[int], dict]:
    """Reduce hot cooldown pickups (< cooldown_steps) via legal triple-block and single-tile slides."""
    if not any(t.type == cooldown_type for t in tiles):
        return order, {"beforeHot": 0, "afterHot": 0, "status": "none"}

    blockers = blocker_masks(tiles)
    children = [
        [j for j, mask in enumerate(blockers) if mask & (1 << i)]
        for i in range(len(tiles))
    ]
    before_hot, _ = cooldown_stats(
        tiles, order, blockers, cooldown_type=cooldown_type, cooldown_steps=cooldown_steps
    )
    if before_hot == 0:
        return order, {"beforeHot": 0, "afterHot": 0, "status": "already_clean"}

    best = list(order)
    best_hot = before_hot

    for _ in range(12):
        improved = False
        hot_now, rows = cooldown_stats(
            tiles, best, blockers, cooldown_type=cooldown_type, cooldown_steps=cooldown_steps
        )
        if hot_now == 0:
            break
        pos_of = {tile_idx: pos for pos, tile_idx in enumerate(best)}

        # Strategy 1: shift an entire triple together to preserve slot tray balance
        for k in range(0, len(rows) - 2, 3):
            grp = rows[k : k + 3]
            if not any(cd < cooldown_steps for _, _, cd in grp):
                continue
            grp_cards = [c for _, c, _ in grp]
            grp_set = set(grp_cards)
            grp_positions = [p for p, _, _ in grp]
            max_pos = len(best) - 1
            for c_idx in grp_cards:
                for ch in children[c_idx]:
                    if ch not in grp_set:
                        max_pos = min(max_pos, pos_of[ch] - 1)
            need = max(cooldown_steps - cd for _, _, cd in grp)
            without = [x for x in best if x not in grp_set]
            base_insert = grp_positions[-1] - 2
            max_insert = min(len(without), max_pos - 2)
            for ins in range(base_insert + need, min(max_insert, base_insert + 30) + 1):
                cand = without[:ins] + grp_cards + without[ins:]
                if not _is_legal_tray(tiles, cand) or not _is_legal_occlusion(cand, blockers):
                    continue
                cand_hot, _ = cooldown_stats(
                    tiles, cand, blockers, cooldown_type=cooldown_type, cooldown_steps=cooldown_steps
                )
                if cand_hot < best_hot:
                    best = cand
                    best_hot = cand_hot
                    improved = True
                    break
            if improved:
                break
        if improved:
            continue

        # Strategy 2: shift individual hot tiles right with slack maximization
        for pos, tile_idx, cd in rows:
            if cd >= cooldown_steps:
                continue
            need = cooldown_steps - cd
            max_pos = len(best) - 1
            for ch in children[tile_idx]:
                max_pos = min(max_pos, pos_of[ch] - 1)
            if max_pos < pos + need:
                continue
            best_cand = None
            best_key = (best_hot, -1)
            for dest in range(pos + need, min(max_pos, pos + 32) + 1):
                cand = best[:pos] + best[pos + 1 : dest + 1] + [tile_idx] + best[dest + 1 :]
                if not _is_legal_tray(tiles, cand) or not _is_legal_occlusion(cand, blockers):
                    continue
                cand_hot, cand_rows = cooldown_stats(
                    tiles, cand, blockers, cooldown_type=cooldown_type, cooldown_steps=cooldown_steps
                )
                min_cd = min((r[2] for r in cand_rows), default=99)
                key = (cand_hot, -min(min_cd, 8))
                if cand_hot < best_hot and (best_cand is None or key < best_key):
                    best_cand = cand
                    best_key = key
            if best_cand is not None:
                best = best_cand
                best_hot = best_key[0]
                improved = True
                break
        if not improved:
            break

    return best, {
        "beforeHot": before_hot,
        "afterHot": best_hot,
        "status": "improved" if best_hot < before_hot else "unchanged",
    }

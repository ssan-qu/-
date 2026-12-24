# tile-puzzle-solvers

**English** | [简体中文](README_zh.md)

High-performance **C++17 + Python** combinatorial optimization solvers, independent replay verifiers, and unsupervised grid clustering algorithms for four classic tile-matching board puzzle families.

> **Scope / 范围说明**: This repository focuses strictly on **combinatorial search algorithms, heuristics, independent verification, and offline grid clustering**. It contains **no** game clients, network interception, protocol parsers, UI automation, or proprietary assets.

---

## Included Solvers & Algorithms

| Puzzle Family | C++17 Engine | Core Strategy | Typical Speed |
| :--- | :--- | :--- | :--- |
| **1. Layered 3-Match Slot Puzzle**<br>（多层遮挡 7 格三消 + 冷却约束） | `cpp/layered_match3_beam.cpp` | Multi-core **Incremental Reverse Beam Search**: parent-precomputed ancestor obstruction + `log1p` LUT + `ctzll` bit-scanning + generation-stamped flat open-addressing hash set + 4-hop cooldown tracking + topology-aware sliding post-optimizer (`match3_cooldown.py`) | ~7–8M nodes/s/core; 220–260 tiles in **1–9s** |
| **2. Dynamic-Reshuffle Layered 3-Match**<br>（三消触发 XorShift128+ 动态换牌） | `cpp/dynamic_match3_hybrid.cpp` | **50/50 Multi-Core Portfolio**: Incremental `O(free)` Forward Beam Search (`free_bits` + `O(1)` buried weight) racing alongside Rapid-Restart Memoized Forward DFS (`~10M nodes/s/core`) with exact `XorShift128Plus` state synchronization | 234-tile dynamic boards in **0.5–8s** |
| **3. 2D Tile-Push Pair Elimination**<br>（10×14 直连 + 垂直轴连续推砖配对） | `cpp/tile_push_dfs.cpp` | **Zobrist-Memoized DFS** with rapid restarts: straight line-of-sight pair matching + contiguous line-push matching strictly along the perpendicular axis, preferring unambiguous `matchCount == 1` moves | 140-tile (10×14) boards in **~10–50ms** |
| **4. Rectangular Sum-to-10 (Fruit Box)**<br>（10×16 矩形框选凑十冲高分） | `cpp/sum10_beam_lns.cpp` | **Two-Stage Beam + Prefix-Rewind LNS**: 2D prefix sums + tight canonical bounding-box pruning; Stage 1 runs high-digit-conserving Beam Search (avoiding early small-digit depletion); Stage 2 runs multi-core Large-Neighborhood Search suffix rollouts | 160-tile (10×16) high-score planning in **< 1s** |
| **5. Unsupervised Grid Tile Clustering**<br>（无图标库平移不变 NCC 网格聚类） | `puzzle_solvers/tile_push_vision.py` | Pure `numpy + Pillow` vectorized shift-invariant NCC similarity matrix + parity (`count % 2 == 0`) self-verification + per-channel spatial variance empty-cell detection | 140 tiles clustered in **~80ms** |

Every solver output is validated by an **independent forward replay verifier** (`*_verifier.py`) that shares **zero** internal state or bit-packing code with the C++ search engine.

---

## Key Algorithmic Design Highlights

### 1. Parent-Precomputed Incremental Reverse Beam (`layered_match3_beam.cpp`)
Standard reverse beam search evaluates each child state by scanning all remaining tiles and intersecting transitive ancestor bitsets (`O(N²)` per child). Because all ~10–25 children of a parent share the same base obstruction counts, precomputing `parent_cost[k]` **once per parent** and incrementally updating only `upper_ancestors_list[i]` (and computing `held_cost` only across the ≤ 6 active slot types) produces the exact same heuristic score **3–4× faster**.

### 2. High-Digit Conservation in Fixed-Sum Rectangular Sum-to-10 (`sum10_beam_lns.cpp`)
In fixed-depth Beam Search for Sum-to-10, every step removes sum `= 10`, so every state at step `k` has the **exact same remaining total sum**. Rewarding `cleared_tiles` greedily inside the beam causes it to burn `1`s and `2`s early (`1+1+2+6`), driving up the average remaining digit and stranding `8`s and `9`s. Inverting the beam's intermediate `cleared` weight (conserving small digits while tracking `9/8/7/6` complement deficits) and following up with Prefix-Rewind LNS yields **+15–25 higher scores** in under 1 second.

### 3. Perpendicular-Only Push Matching (`tile_push_dfs.cpp`)
In contiguous line-push pair puzzles, pushing a tile along its own axis to match a tile already visible along that same axis is redundant (and illegal in standard rules). Restricting push-match checks strictly to the **2 perpendicular directions** from the landing cell guarantees zero redundant drags and cleanly separates direct clicks from push moves.

---

## Quick Start

### Requirements
- **Python 3.10+** (standard library only for all 4 solvers & verifiers)
- **C++17 compiler** (`clang++` or `g++`) — compiled automatically on first run
- Optional (for `tile_push_vision.py` only): `pip install numpy pillow`

### Run Built-In Demo & Unit Tests

```bash
# Run built-in synthetic demos for all solvers (auto-compiles C++17 binaries)
python3 -m puzzle_solvers.cli demo

# Run the full unit test suite (including independent verifier checks)
python3 -m unittest discover -s tests -v
```

### Python API Example

```python
from puzzle_solvers.match3_verifier import Tile
from puzzle_solvers.match3_solver import solve_layered_match3
from puzzle_solvers.tile_push_solver import solve_tile_push
from puzzle_solvers.sum10_solver import solve_sum10

# 1. Layered 3-match
tiles = [Tile(f"t{i}", (i % 4) + 1, x=(i % 4) * 8, y=0, layer=(i // 4) + 1) for i in range(12)]
res = solve_layered_match3(tiles, seconds=5.0)
assert res["status"] == "solved" and res["verified"]

# 2. Tile-push pair elimination
grid = [[0, 1, 0, 0], [1, 2, 0, 0], [0, 0, 2, 0]]
res = solve_tile_push(grid, seconds=5.0)
assert res["status"] == "solved" and res["verified"]

# 3. Rectangular Sum-to-10
board = [[4, 2, 9, 1], [3, 1, 8, 2], [5, 5, 7, 3], [6, 4, 1, 9]]
res = solve_sum10(board, seconds=0.5)
assert res["verified"] and res["clearedTiles"] == 16
```

---

## Project Structure

```text
tile-puzzle-solvers/
├── cpp/
│   ├── layered_match3_beam.cpp     # Incremental reverse beam search + cooldown tracking
│   ├── dynamic_match3_hybrid.cpp   # O(free) dynamic forward beam + memoized DFS
│   ├── tile_push_dfs.cpp           # Zobrist-memoized DFS for line-push pair elimination
│   └── sum10_beam_lns.cpp          # 2D prefix-sum Beam + Prefix-Rewind LNS
├── puzzle_solvers/
│   ├── build.py                    # On-demand C++17 compiler wrapper
│   ├── rng.py                      # XorShift128Plus + reverse Fisher-Yates
│   ├── match3_{solver,verifier,cooldown}.py
│   ├── tile_push_{solver,verifier,vision}.py
│   ├── sum10_{solver,verifier}.py
│   └── cli.py                      # Offline CLI (`demo` & `solve`)
└── tests/
    ├── test_match3.py
    ├── test_tile_push.py
    └── test_sum10.py
```

## License

[MIT](LICENSE) © 2026 isanli-0926

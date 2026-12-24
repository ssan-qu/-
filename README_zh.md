# tile-puzzle-solvers

[English](README.md) | **简体中文**

面向四类经典消除与益智棋盘问题的高性能 **C++17 + Python** 组合优化求解器、独立正向复盘校验器，以及离线无监督网格聚类算法合集。

> **范围说明**：本仓库仅聚焦于**组合搜索算法、启发式评估、独立正确性验证与离线图像聚类思路**，不包含任何游戏客户端、抓包代理、协议解析、UI 自动化点击或第三方版权素材。

---

## 包含的求解器与核心算法

| 棋盘问题类型 | C++17 核心引擎 | 核心策略与数据结构 | 典型性能 |
| :--- | :--- | :--- | :--- |
| **1. 多层遮挡 7 格三消 + 冷却约束** | `cpp/layered_match3_beam.cpp` | 多核**增量逆向束搜索**：父节点预计算遮挡代价 + `log1p` 查表 + `ctzll` 位扫描 + 代际标记扁平开放寻址哈希表 + 4 跳逆向冷却追踪 + 拓扑滑移后优化（`match3_cooldown.py`） | 单核约 700–800 万节点/秒；220–260 牌约 **1–9 秒** |
| **2. 动态洗牌多层三消** | `cpp/dynamic_match3_hybrid.cpp` | **50/50 多核混合策略**：`O(free)` 增量正向束搜索（增量维护 `free_bits` 与 `O(1)` 埋深权重）+ 快速重启记忆化正向 DFS（约 1000 万节点/秒/核），精确同步 `XorShift128Plus` 每次三消后的重排状态 | 234 牌动态盘面约 **0.5–8 秒** |
| **3. 二维推砖配对消除** | `cpp/tile_push_dfs.cpp` | **Zobrist 记忆化快速重启 DFS**：直线无遮挡配对 + 严格垂直轴连续推砖配对，优先选择无歧义单候选走法（`matchCount == 1`） | 140 格（10×14）约 **10–50 毫秒** |
| **4. 矩形框选凑十冲高分（Fruit Box）** | `cpp/sum10_beam_lns.cpp` | **两阶段 Beam + 前缀回退 LNS**：二维前缀和 + 紧致包围盒剪枝；第一阶段执行“保护小数/优先清高数”束搜索，第二阶段多核大邻域搜索（Prefix-Rewind LNS）精调后缀冲分 | 160 格（10×16）高分规划 **< 1 秒** |
| **5. 无监督网格图案聚类** | `puzzle_solvers/tile_push_vision.py` | 纯 `numpy + Pillow` 向量化平移不变归一化相关（NCC）相似度矩阵 + 偶数配对自校验 + 分通道空间方差空格检测（零内置图标素材） | 140 格聚类约 **80 毫秒** |

所有求解器输出均经过**独立正向复盘校验器**（`*_verifier.py`）逐步行棋验证，与 C++ 搜索引擎零共享内部状态或位图编码，确保每条解 100% 合法。

---

## 核心算法设计亮点

### 1. 父节点预计算增量逆向束（`layered_match3_beam.cpp`）
传统逆向束搜索在展开每个子节点时，都需要遍历全盘剩余牌并计算传递遮挡位图交集（每子节点 `O(N²)`）。实际上同一父节点的 10–25 个子节点共享完全相同的基准遮挡计数；改为**每个父节点仅全盘计算一次 `parent_cost[k]`**，展开子节点时只沿 `upper_ancestors_list[i]` 做增量减 1，且仅在当前槽位存在的 ≤ 6 种牌型上统计 `held_cost`，在得分数学上 **100% 等价** 的前提下实现 **3–4× 提速**。

### 2. 定和矩形凑十的“小数保护”启发式（`sum10_beam_lns.cpp`）
在按步数推进的矩形凑十束搜索中，每一步固定消耗总和 `10`，因此第 `k` 步束内所有状态的**剩余数字总和完全相同**。如果在束内贪心奖励当前已消除个数 `cleared`，算法会过早把 `1` 和 `2` 拼进 `1+1+2+6` 消耗掉，导致剩余数字均值飙升、`8` 和 `9` 失去互补搭档而提前死局。通过在搜索中途反转 `cleared` 权重（保留小数、优先配掉 `9/8/7` 并惩罚互补缺口），再衔接前缀回退 LNS 精调，可在 1 秒内稳定提高 **15–25 分**。

### 3. 严格垂直轴推砖判定（`tile_push_dfs.cpp`）
在连续推砖配对问题中，沿同轴推动一块砖去匹配同轴上本来就无遮挡可见的同类砖属于冗余（且不符合常规推砖消除规则）。将推砖后的配对检测严格限定在落点的**两个垂直方向**，既消除了同轴冗余拖动，又清晰区分了直连配对与推砖配对两类动作。

---

## 快速开始

### 环境要求
- **Python 3.10+**（4 套求解器与校验器仅依赖 Python 标准库，零第三方依赖）
- **C++17 编译器**（`clang++` 或 `g++`，首次运行自动编译并缓存）
- 可选（仅使用 `tile_push_vision.py` 时需要）：`pip install numpy pillow`

### 运行内置演示与全部测试

```bash
# 运行内置合成棋盘演示（自动编译全部 4 套 C++17 求解器）
python3 -m puzzle_solvers.cli demo

# 运行完整单元测试套件（含独立复盘校验）
python3 -m unittest discover -s tests -v
```

### Python 调用示例

```python
from puzzle_solvers.match3_verifier import Tile
from puzzle_solvers.match3_solver import solve_layered_match3
from puzzle_solvers.tile_push_solver import solve_tile_push
from puzzle_solvers.sum10_solver import solve_sum10

# 1. 多层遮挡三消
tiles = [Tile(f"t{i}", (i % 4) + 1, x=(i % 4) * 8, y=0, layer=(i // 4) + 1) for i in range(12)]
res = solve_layered_match3(tiles, seconds=5.0)
assert res["status"] == "solved" and res["verified"]

# 2. 二维推砖配对消除
grid = [[0, 1, 0, 0], [1, 2, 0, 0], [0, 0, 2, 0]]
res = solve_tile_push(grid, seconds=5.0)
assert res["status"] == "solved" and res["verified"]

# 3. 矩形框选凑十
board = [[4, 2, 9, 1], [3, 1, 8, 2], [5, 5, 7, 3], [6, 4, 1, 9]]
res = solve_sum10(board, seconds=0.5)
assert res["verified"] and res["clearedTiles"] == 16
```

---

## 目录结构

```text
tile-puzzle-solvers/
├── cpp/
│   ├── layered_match3_beam.cpp     # 增量逆向束搜索 + 冷却追踪
│   ├── dynamic_match3_hybrid.cpp   # O(free) 动态正向束 + 记忆化 DFS
│   ├── tile_push_dfs.cpp           # 推砖配对 Zobrist 记忆化 DFS
│   └── sum10_beam_lns.cpp          # 二维前缀和束搜索 + 前缀回退 LNS
├── puzzle_solvers/
│   ├── build.py                    # 按需自动编译 C++17 封装
│   ├── rng.py                      # XorShift128Plus 与 Fisher-Yates 洗牌
│   ├── match3_{solver,verifier,cooldown}.py
│   ├── tile_push_{solver,verifier,vision}.py
│   ├── sum10_{solver,verifier}.py
│   └── cli.py                      # 离线命令行工具（demo / solve）
└── tests/
    ├── test_match3.py
    ├── test_tile_push.py
    └── test_sum10.py
```

## 开源协议

[MIT](LICENSE) © 2026 isanli-0926

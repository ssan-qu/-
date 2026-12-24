// Fast C++17 Zobrist-memoized DFS solver for 2D tile-push pair elimination puzzles.
// Supports:
//   - Direct straight line-of-sight pair matches (same row/col, all intermediate cells empty)
//   - Contiguous line-push elimination (push contiguous run into consecutive empty cells;
//     pushed source tile matches along the perpendicular axis from its new position)
//   - Exact post-push match count tracking (prefers unambiguous matchCount == 1 moves)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <unordered_set>
#include <vector>

namespace {
constexpr int MaxCells = 256;
constexpr int MaxTypes = 128;
using Clock = std::chrono::steady_clock;

struct Move {
    uint8_t kind = 0;  // 0 = direct click pair, 1 = push (r1,c1) in (dr,dc) by dist matching (r2,c2)
    uint8_t r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    int8_t dr = 0, dc = 0;
    uint8_t dist = 0;
    uint8_t match_count = 1;
    uint8_t tile_type = 0;
};

struct Solver {
    int R = 14;
    int C = 10;
    int N = 140;
    std::array<std::array<uint64_t, MaxTypes>, MaxCells> zob{};
    std::unordered_set<uint64_t> dead;
    std::vector<Move> path;
    std::mt19937_64 rng;
    Clock::time_point deadline;
    uint64_t visited = 0;
    int best_depth = 0;
    int nodes = 0;
    int node_limit = 20000;
    bool timed_out = false;

    Solver(int rows, int cols, double seconds, uint64_t seed)
        : R(rows),
          C(cols),
          N(rows * cols),
          rng(seed ? seed : 42ULL),
          deadline(Clock::now() + std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double>(seconds))) {
        std::mt19937_64 zrng(0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < N; ++i) {
            for (int t = 0; t < MaxTypes; ++t) {
                zob[i][t] = zrng();
            }
        }
    }

    inline uint8_t at(const std::array<uint8_t, MaxCells>& g, int r, int c) const {
        return g[r * C + c];
    }

    uint64_t hash_board(const std::array<uint8_t, MaxCells>& g) const {
        uint64_t h = 0;
        for (int i = 0; i < N; ++i) {
            if (g[i]) h ^= zob[i][g[i]];
        }
        return h;
    }

    void gen_moves(const std::array<uint8_t, MaxCells>& g, std::vector<Move>& out) const {
        out.clear();
        // 1. Direct straight line-of-sight pair clicks (scan right & down to avoid duplicates)
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                uint8_t t = at(g, r, c);
                if (!t) continue;
                for (int c2 = c + 1; c2 < C; ++c2) {
                    uint8_t t2 = at(g, r, c2);
                    if (t2) {
                        if (t2 == t) {
                            out.push_back({0, uint8_t(r), uint8_t(c), uint8_t(r), uint8_t(c2), 0, 0, 0, 1, t});
                        }
                        break;
                    }
                }
                for (int r2 = r + 1; r2 < R; ++r2) {
                    uint8_t t2 = at(g, r2, c);
                    if (t2) {
                        if (t2 == t) {
                            out.push_back({0, uint8_t(r), uint8_t(c), uint8_t(r2), uint8_t(c), 0, 0, 0, 1, t});
                        }
                        break;
                    }
                }
            }
        }

        // 2. Contiguous line-push moves
        static constexpr int DR[4] = {-1, 1, 0, 0};
        static constexpr int DC[4] = {0, 0, -1, 1};
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                uint8_t t = at(g, r, c);
                if (!t) continue;
                for (int d = 0; d < 4; ++d) {
                    int dr = DR[d], dc = DC[d];
                    int L = 0;
                    int cr = r, cc = c;
                    while (cr >= 0 && cr < R && cc >= 0 && cc < C && at(g, cr, cc) != 0) {
                        ++L;
                        cr += dr;
                        cc += dc;
                    }
                    int M = 0;
                    while (cr >= 0 && cr < R && cc >= 0 && cc < C && at(g, cr, cc) == 0) {
                        ++M;
                        cr += dr;
                        cc += dc;
                    }
                    if (M == 0) continue;

                    for (int s = 1; s <= M; ++s) {
                        int nr = r + s * dr;
                        int nc = c + s * dc;

                        // Helper to query cell value on shifted board without copying whole grid
                        auto shifted_at = [&](int qr, int qc) -> uint8_t {
                            if (dr == 0) {
                                if (qr == r) {
                                    int rel = (qc - c) * dc;
                                    if (rel >= 0 && rel < s) return 0;
                                    if (rel >= s && rel < s + L) return at(g, r, c + (rel - s) * dc);
                                }
                            } else {
                                if (qc == c) {
                                    int rel = (qr - r) * dr;
                                    if (rel >= 0 && rel < s) return 0;
                                    if (rel >= s && rel < s + L) return at(g, r + (rel - s) * dr, c);
                                }
                            }
                            return at(g, qr, qc);
                        };

                        // Push moves ONLY match along the 2 PERPENDICULAR directions from (nr, nc).
                        // Same-axis matches are already direct clicks and pushing along the same axis is illegal.
                        int pdirs[2][2] = {
                            {dr == 0 ? -1 : 0, dc == 0 ? -1 : 0},
                            {dr == 0 ? 1 : 0, dc == 0 ? 1 : 0},
                        };
                        std::pair<int, int> matches[2];
                        int mcnt = 0;
                        for (int pi = 0; pi < 2; ++pi) {
                            int mdr = pdirs[pi][0], mdc = pdirs[pi][1];
                            for (int k = 1; ; ++k) {
                                int qr = nr + k * mdr;
                                int qc = nc + k * mdc;
                                if (qr < 0 || qr >= R || qc < 0 || qc >= C) break;
                                uint8_t qt = shifted_at(qr, qc);
                                if (qt) {
                                    if (qt == t) {
                                        matches[mcnt++] = {qr, qc};
                                    }
                                    break;
                                }
                            }
                        }
                        if (mcnt == 0) continue;

                        for (int mi = 0; mi < mcnt; ++mi) {
                            out.push_back({
                                1,
                                uint8_t(r),
                                uint8_t(c),
                                uint8_t(matches[mi].first),
                                uint8_t(matches[mi].second),
                                int8_t(dr),
                                int8_t(dc),
                                uint8_t(s),
                                uint8_t(mcnt),
                                t,
                            });
                        }
                    }
                }
            }
        }
    }

    std::array<uint8_t, MaxCells> apply_move(
        const std::array<uint8_t, MaxCells>& g, const Move& m) const {
        auto nb = g;
        if (m.kind == 0) {
            nb[m.r1 * C + m.c1] = 0;
            nb[m.r2 * C + m.c2] = 0;
            return nb;
        }
        int L = 0;
        int cr = m.r1, cc = m.c1;
        while (cr >= 0 && cr < R && cc >= 0 && cc < C && at(g, cr, cc) != 0) {
            ++L;
            cr += m.dr;
            cc += m.dc;
        }
        for (int k = 0; k < L; ++k) {
            nb[(m.r1 + k * m.dr) * C + (m.c1 + k * m.dc)] = 0;
        }
        for (int k = 1; k < L; ++k) {
            int nr = m.r1 + (k + m.dist) * m.dr;
            int nc = m.c1 + (k + m.dist) * m.dc;
            nb[nr * C + nc] = at(g, m.r1 + k * m.dr, m.c1 + k * m.dc);
        }
        nb[m.r2 * C + m.c2] = 0;
        return nb;
    }

    bool dfs(const std::array<uint8_t, MaxCells>& g, int rem, int depth) {
        if (depth > best_depth) best_depth = depth;
        if (rem == 0) return true;
        if (nodes >= node_limit) return false;
        if ((nodes & 255) == 0 && Clock::now() >= deadline) {
            timed_out = true;
            return false;
        }
        uint64_t h = hash_board(g);
        if (dead.count(h)) return false;
        ++visited;
        ++nodes;

        std::vector<Move> moves;
        gen_moves(g, moves);
        if (moves.empty()) {
            if (dead.size() < 2500000) dead.insert(h);
            return false;
        }

        std::vector<std::pair<int, int>> scored;
        scored.reserve(moves.size());
        for (int i = 0; i < int(moves.size()); ++i) {
            const auto& m = moves[i];
            int sc = 0;
            if (m.kind == 0) {
                sc = 120;
            } else {
                sc = 65 - int(m.dist) * 4 - (m.match_count > 1 ? 28 : 0);
            }
            int dist_edge = std::min({int(m.r1), R - 1 - int(m.r1), int(m.c1), C - 1 - int(m.c1)});
            sc += dist_edge * 8;
            sc += int(rng() % 38);
            scored.push_back({sc, i});
        }
        std::sort(scored.begin(), scored.end(), [](auto a, auto b) { return a.first > b.first; });

        for (auto [sc, idx] : scored) {
            auto nb = apply_move(g, moves[idx]);
            path.push_back(moves[idx]);
            if (dfs(nb, rem - 2, depth + 1)) return true;
            path.pop_back();
            if (nodes >= node_limit || timed_out) return false;
        }
        if (dead.size() < 2500000) dead.insert(h);
        return false;
    }

    const char* solve(const std::array<uint8_t, MaxCells>& start, int rem, uint64_t base_seed) {
        for (int attempt = 0; attempt < 500; ++attempt) {
            if (Clock::now() >= deadline) {
                timed_out = true;
                break;
            }
            nodes = 0;
            node_limit = std::min(180000, 12000 + attempt * 6000);
            path.clear();
            rng.seed(base_seed + uint64_t(attempt + 1) * 7919ULL);
            if (dfs(start, rem, 0)) return "solved";
            if (timed_out) break;
            // If attempt finished without hitting node_limit, entire search space is exhausted
            if (nodes < node_limit) return "unsatisfiable";
        }
        return timed_out ? "timeout" : "search_exhausted";
    }
};
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int rows, cols;
    double seconds;
    uint64_t seed;
    if (!(std::cin >> rows >> cols >> seconds >> seed)
        || rows < 1 || cols < 1 || rows * cols > MaxCells
        || !std::isfinite(seconds) || seconds <= 0) {
        return 2;
    }

    std::array<uint8_t, MaxCells> grid{};
    std::array<int, MaxTypes> counts{};
    int rem = 0;
    for (int i = 0; i < rows * cols; ++i) {
        int v;
        if (!(std::cin >> v) || v < 0 || v >= MaxTypes) return 2;
        grid[i] = uint8_t(v);
        if (v > 0) {
            ++counts[v];
            ++rem;
        }
    }
    for (int t = 1; t < MaxTypes; ++t) {
        if (counts[t] % 2 != 0) return 2;
    }

    Solver solver(rows, cols, seconds, seed);
    const char* status = solver.solve(grid, rem, seed);

    std::cout << "{\"status\":\"" << status << "\",\"visited\":" << solver.visited
              << ",\"bestDepth\":" << solver.best_depth << ",\"moves\":[";
    for (size_t i = 0; i < solver.path.size(); ++i) {
        if (i) std::cout << ',';
        const auto& m = solver.path[i];
        std::cout << "{\"kind\":" << int(m.kind)
                  << ",\"r1\":" << int(m.r1) << ",\"c1\":" << int(m.c1)
                  << ",\"r2\":" << int(m.r2) << ",\"c2\":" << int(m.c2)
                  << ",\"dr\":" << int(m.dr) << ",\"dc\":" << int(m.dc)
                  << ",\"dist\":" << int(m.dist)
                  << ",\"matchCount\":" << int(m.match_count)
                  << ",\"needsConfirmClick\":" << (m.match_count > 1 ? "true" : "false")
                  << ",\"tileType\":" << int(m.tile_type) << "}";
    }
    std::cout << "]}\n";
    return 0;
}

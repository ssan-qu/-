// High-score C++17 optimizer for rectangular Sum-to-10 (Fruit Box) board puzzles.
// Two-stage hybrid optimizer:
//   Stage 1: High-digit-conserving Beam Search (avoids burning 1s/2s early)
//   Stage 2: Prefix-Rewind Large-Neighborhood Search (LNS) refining top beam trajectories
// Returns the highest-score (maximum tiles cleared) rectangle sequence within the time budget.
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
using Clock = std::chrono::steady_clock;

struct Rect {
    uint8_t r1 = 0, c1 = 0, r2 = 0, c2 = 0;
    uint8_t cnt = 0;
    uint8_t max_d = 0;
    uint8_t ones = 0;
    uint8_t nines = 0;
    uint8_t eights = 0;
    uint8_t area = 0;
};

struct Board {
    std::array<uint8_t, MaxCells> g{};
    int rem = 0;
};

struct Solver {
    int R = 16;
    int C = 10;
    int N = 160;
    int variant = 0;
    std::array<std::array<uint64_t, 10>, MaxCells> zob{};
    std::mt19937_64 rng;

    Solver(int rows, int cols, uint64_t seed, int var)
        : R(rows), C(cols), N(rows * cols), variant(var), rng(seed ? seed : 20261224ULL) {
        std::mt19937_64 zrng(0x9e3779b97f4a7c15ULL);
        for (int i = 0; i < N; ++i) {
            for (int d = 0; d < 10; ++d) zob[i][d] = zrng();
        }
    }

    inline uint64_t hash_board(const Board& b) const {
        uint64_t h = 0;
        for (int i = 0; i < N; ++i) {
            if (b.g[i]) h ^= zob[i][b.g[i]];
        }
        return h;
    }

    inline void gen_rects(const Board& b, std::vector<Rect>& out) const {
        out.clear();
        uint16_t ps[33][33]{};
        uint8_t pc[33][33]{};
        for (int r = 0; r < R; ++r) {
            uint16_t rs = 0;
            uint8_t rc = 0;
            for (int c = 0; c < C; ++c) {
                uint8_t v = b.g[r * C + c];
                rs += v;
                rc += (v > 0);
                ps[r + 1][c + 1] = ps[r][c + 1] + rs;
                pc[r + 1][c + 1] = pc[r][c + 1] + rc;
            }
        }
        auto rsum = [&](int r1, int c1, int r2, int c2) -> int {
            return ps[r2 + 1][c2 + 1] - ps[r1][c2 + 1] - ps[r2 + 1][c1] + ps[r1][c1];
        };
        auto rcnt = [&](int r1, int c1, int r2, int c2) -> int {
            return pc[r2 + 1][c2 + 1] - pc[r1][c2 + 1] - pc[r2 + 1][c1] + pc[r1][c1];
        };

        for (int r1 = 0; r1 < R; ++r1) {
            for (int c1 = 0; c1 < C; ++c1) {
                int max_c2 = C - 1;
                for (int r2 = r1; r2 < R; ++r2) {
                    for (int c2 = c1; c2 <= max_c2; ++c2) {
                        int s = rsum(r1, c1, r2, c2);
                        if (s > 10) {
                            max_c2 = c2 - 1;
                            break;
                        }
                        if (s == 10) {
                            // Tight canonical bounding box: every border must contain >= 1 non-zero cell
                            if (!rcnt(r1, c1, r1, c2) || !rcnt(r2, c1, r2, c2)
                                || !rcnt(r1, c1, r2, c1) || !rcnt(r1, c2, r2, c2)) {
                                continue;
                            }
                            uint8_t cnt = uint8_t(rcnt(r1, c1, r2, c2));
                            uint8_t max_d = 0, ones = 0, nines = 0, eights = 0;
                            for (int rr = r1; rr <= r2; ++rr) {
                                for (int cc = c1; cc <= c2; ++cc) {
                                    uint8_t v = b.g[rr * C + cc];
                                    if (!v) continue;
                                    if (v > max_d) max_d = v;
                                    if (v == 1) ++ones;
                                    else if (v == 9) ++nines;
                                    else if (v == 8) ++eights;
                                }
                            }
                            out.push_back({
                                uint8_t(r1), uint8_t(c1), uint8_t(r2), uint8_t(c2),
                                cnt, max_d, ones, nines, eights,
                                uint8_t((r2 - r1 + 1) * (c2 - c1 + 1)),
                            });
                        }
                    }
                    if (max_c2 < c1) break;
                }
            }
        }
    }

    inline void apply_rect(Board& b, const Rect& m) const {
        for (int r = m.r1; r <= m.r2; ++r) {
            for (int c = m.c1; c <= m.c2; ++c) {
                if (b.g[r * C + c]) {
                    b.g[r * C + c] = 0;
                    --b.rem;
                }
            }
        }
    }

    inline float eval_board(const Board& b, int cleared) const {
        int cnt[10]{};
        int adj_pairs = 0;
        for (int r = 0; r < R; ++r) {
            for (int c = 0; c < C; ++c) {
                uint8_t v = b.g[r * C + c];
                ++cnt[v];
                if (!v) continue;
                for (int c2 = c + 1; c2 < C; ++c2) {
                    uint8_t v2 = b.g[r * C + c2];
                    if (v2) {
                        if (v + v2 == 10) ++adj_pairs;
                        break;
                    }
                }
                for (int r2 = r + 1; r2 < R; ++r2) {
                    uint8_t v2 = b.g[r2 * C + c];
                    if (v2) {
                        if (v + v2 == 10) ++adj_pairs;
                        break;
                    }
                }
            }
        }
        int def9 = std::max(0, cnt[9] - cnt[1]);
        int rem1_after9 = std::max(0, cnt[1] - cnt[9]);
        int def8 = std::max(0, cnt[8] - (cnt[2] + rem1_after9 / 2));
        int def7 = std::max(0, cnt[7] - (cnt[3] + cnt[2]));
        int def6 = std::max(0, cnt[6] - (cnt[4] + cnt[3] + cnt[2]));

        // At fixed beam step, remaining sum is fixed, so lower cleared => lower avg remaining digit!
        float w_cl = (variant % 4 == 0) ? -3.0f
                   : (variant % 4 == 1) ? -2.0f
                   : (variant % 4 == 2) ? -1.0f
                   : -3.8f;
        float w_adj = (variant % 3 == 0) ? 2.2f : (variant % 3 == 1) ? 1.6f : 2.8f;
        return w_cl * float(cleared)
             + w_adj * float(adj_pairs)
             + 1.4f * float(cnt[1]) + 0.8f * float(cnt[2])
             - 3.8f * float(cnt[9]) - 2.4f * float(cnt[8]) - 1.1f * float(cnt[7])
             - 12.0f * float(def9) - 7.0f * float(def8) - 3.5f * float(def7) - 1.5f * float(def6);
    }

    inline int score_rollout_move(const Rect& m, int style, int noise) {
        int sc = 0;
        if (style == 0) {
            sc = m.nines * 60 + m.eights * 35 - m.ones * 26 - int(m.cnt) * 18 - int(m.area) * 4;
        } else if (style == 1) {
            sc = -int(m.cnt) * 26 - int(m.area) * 7 + m.nines * 45 + m.eights * 20;
        } else if (style == 2) {
            sc = int(m.cnt) * 18 - int(m.area) * 5 + m.nines * 40;
        } else {
            sc = m.nines * 50 + m.max_d * 10 - m.ones * 20 - int(m.area) * 5;
        }
        if (noise > 0) sc += int(rng() % noise);
        return sc;
    }

    void solve(const Board& start, double seconds, std::vector<Rect>& best_path, int& best_cleared, int& out_iters) {
        auto t0 = Clock::now();
        auto beam_deadline = t0 + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(seconds * 0.55));
        auto final_deadline = t0 + std::chrono::duration_cast<Clock::duration>(
            std::chrono::duration<double>(seconds));

        struct Sol {
            int cleared = 0;
            std::vector<Rect> path;
        };
        std::vector<Sol> elites;
        std::vector<Rect> moves;
        moves.reserve(256);

        auto push_elite = [&](Sol s) {
            elites.push_back(std::move(s));
            std::sort(elites.begin(), elites.end(), [](const Sol& a, const Sol& b) {
                if (a.cleared != b.cleared) return a.cleared > b.cleared;
                return a.path.size() < b.path.size();
            });
            if (elites.size() > 14) elites.resize(14);
        };

        // Stage 1: Beam Search (high-digit conservation)
        {
            struct Node {
                Board b;
                int cleared = 0;
                float score = 0.0f;
                int parent = -1;
            };
            struct PathRec {
                int parent;
                Rect move;
            };
            std::vector<PathRec> hist;
            hist.reserve(60000);
            std::vector<Node> beam{{start, 0, 0.0f, -1}};
            std::vector<Node> next;
            std::unordered_set<uint64_t> seen;
            const int width = (variant % 2 == 0) ? 550 : 320;
            std::uniform_real_distribution<float> jitter(-0.9f, 0.9f);

            int top_cleared = 0;
            int top_idx = -1;
            std::vector<std::pair<int, int>> top_endpoints;

            for (int step = 0; step < 90 && !beam.empty(); ++step) {
                if (Clock::now() >= beam_deadline) break;
                next.clear();
                seen.clear();
                for (const auto& node : beam) {
                    gen_rects(node.b, moves);
                    if (moves.empty()) {
                        top_endpoints.push_back({node.cleared, node.parent});
                        continue;
                    }
                    for (const auto& m : moves) {
                        Board nb = node.b;
                        apply_rect(nb, m);
                        uint64_t h = hash_board(nb);
                        if (!seen.insert(h).second) continue;
                        int nc = node.cleared + m.cnt;
                        float sc = eval_board(nb, nc) + jitter(rng);
                        int p_idx = int(hist.size());
                        hist.push_back({node.parent, m});
                        if (nc > top_cleared) {
                            top_cleared = nc;
                            top_idx = p_idx;
                        }
                        next.push_back({nb, nc, sc, p_idx});
                        if (nc == start.rem) {
                            top_endpoints.push_back({nc, p_idx});
                            break;
                        }
                    }
                    if (top_cleared == start.rem) break;
                }
                if (top_cleared == start.rem) break;
                if (int(next.size()) > width) {
                    std::nth_element(next.begin(), next.begin() + width, next.end(),
                        [](const Node& a, const Node& b) { return a.score > b.score; });
                    next.resize(width);
                }
                beam.swap(next);
            }

            // Collect top trajectories from beam into elite pool
            if (top_idx >= 0) top_endpoints.push_back({top_cleared, top_idx});
            for (const auto& n : beam) {
                if (n.parent >= 0) top_endpoints.push_back({n.cleared, n.parent});
            }
            std::sort(top_endpoints.begin(), top_endpoints.end(),
                [](auto a, auto b) { return a.first > b.first; });
            std::unordered_set<int> used_end;
            for (auto [cl, p_idx] : top_endpoints) {
                if (p_idx < 0 || !used_end.insert(p_idx).second) continue;
                std::vector<Rect> tr;
                for (int p = p_idx; p >= 0; p = hist[p].parent) tr.push_back(hist[p].move);
                std::reverse(tr.begin(), tr.end());
                push_elite({cl, std::move(tr)});
                if (elites.size() >= 10) break;
            }
        }

        // Stage 2: Prefix-Rewind LNS refinement on elite trajectories
        auto rollout_from = [&](Board cur, std::vector<Rect> path, int cleared, int style, int noise, bool rand_first) -> Sol {
            bool first = rand_first;
            while (cur.rem > 0) {
                gen_rects(cur, moves);
                if (moves.empty()) break;
                int chosen_idx = 0;
                if (first && moves.size() > 1) {
                    chosen_idx = int(rng() % moves.size());
                    first = false;
                } else {
                    int best_sc = -1000000000;
                    for (int i = 0; i < int(moves.size()); ++i) {
                        int sc = score_rollout_move(moves[i], style, noise);
                        if (sc > best_sc) {
                            best_sc = sc;
                            chosen_idx = i;
                        }
                    }
                }
                const Rect ch = moves[chosen_idx];
                apply_rect(cur, ch);
                cleared += ch.cnt;
                path.push_back(ch);
            }
            return {cleared, std::move(path)};
        };

        out_iters = 0;
        if (elites.empty()) {
            push_elite(rollout_from(start, {}, 0, 0, 0, false));
            ++out_iters;
        }
        while (Clock::now() < final_deadline && elites[0].cleared < start.rem) {
            const Sol& parent = elites[rng() % std::min<size_t>(elites.size(), 8)];
            int plen = int(parent.path.size());
            int cut = (plen > 2) ? int(rng() % plen) : 0;
            if ((out_iters & 3) != 0 && plen > 12) {
                // Focus 75% of LNS mutations on mid-to-late game where deadlocks form
                int span = std::min(plen, 32);
                cut = std::max(0, plen - 1 - int(rng() % span));
            }

            Board cur = start;
            std::vector<Rect> prefix;
            prefix.reserve(plen + 10);
            int cleared = 0;
            for (int k = 0; k < cut; ++k) {
                apply_rect(cur, parent.path[k]);
                cleared += parent.path[k].cnt;
                prefix.push_back(parent.path[k]);
            }
            int style = (out_iters + variant) % 4;
            int noise = (out_iters % 3 == 0) ? 14 : (28 + (out_iters % 5) * 16);
            Sol cand = rollout_from(cur, std::move(prefix), cleared, style, noise, true);
            ++out_iters;
            if (cand.cleared >= elites.back().cleared) {
                push_elite(std::move(cand));
            }
        }

        if (!elites.empty()) {
            best_cleared = elites[0].cleared;
            best_path = std::move(elites[0].path);
        } else {
            best_cleared = 0;
            best_path.clear();
        }
    }
};
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int rows, cols, variant = 0;
    double seconds;
    uint64_t seed;
    if (!(std::cin >> rows >> cols >> seconds >> seed >> variant)
        || rows < 1 || cols < 1 || rows > 32 || cols > 32 || rows * cols > MaxCells
        || !std::isfinite(seconds) || seconds <= 0) {
        return 2;
    }

    Board start;
    for (int i = 0; i < rows * cols; ++i) {
        int v;
        if (!(std::cin >> v) || v < 0 || v > 9) return 2;
        start.g[i] = uint8_t(v);
        if (v > 0) ++start.rem;
    }

    Solver solver(rows, cols, seed, variant);
    std::vector<Rect> best_path;
    int best_cleared = 0;
    int iters = 0;
    solver.solve(start, seconds, best_path, best_cleared, iters);

    std::cout << "{\"status\":\"solved\",\"totalBuns\":" << start.rem
              << ",\"cleared\":" << best_cleared
              << ",\"lnsIters\":" << iters << ",\"moves\":[";
    for (size_t i = 0; i < best_path.size(); ++i) {
        if (i) std::cout << ',';
        const auto& m = best_path[i];
        std::cout << "{\"r1\":" << int(m.r1) << ",\"c1\":" << int(m.c1)
                  << ",\"r2\":" << int(m.r2) << ",\"c2\":" << int(m.c2)
                  << ",\"cnt\":" << int(m.cnt) << "}";
    }
    std::cout << "]}\n";
    return 0;
}

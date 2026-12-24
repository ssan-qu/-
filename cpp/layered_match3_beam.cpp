// High-performance C++17 reverse beam search solver for layered 3-match slot puzzles.
// Key engineering optimizations:
//  1. Parent-precomputed incremental obstruction evaluation + log1p lookup table + ctzll bit-scanning
//  2. Flat open-addressing hash table with generation stamps (zero per-state heap allocation)
//  3. Exact forward cooldown-tile constraint tracking via 4-hop reverse path inspection
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <random>
#include <vector>

namespace {
constexpr int MaxCards = 500;
constexpr int Words = (MaxCards + 63) / 64;
constexpr int MaxTypes = MaxCards / 3 + 1;
constexpr int LightningCooldown = 4;
using Clock = std::chrono::steady_clock;

struct Bits {
    std::array<uint64_t, Words> words{};
    bool operator==(const Bits& other) const { return words == other.words; }
    void set(int i) { words[i >> 6] |= uint64_t{1} << (i & 63); }
    void clear(int i) { words[i >> 6] &= ~(uint64_t{1} << (i & 63)); }
    bool has(int i) const { return (words[i >> 6] >> (i & 63)) & 1; }
    bool empty(int active_words) const {
        for (int i = 0; i < active_words; ++i) {
            if (words[i]) return false;
        }
        return true;
    }
    bool intersects(const Bits& other, int active_words) const {
        for (int i = 0; i < active_words; ++i) {
            if (words[i] & other.words[i]) return true;
        }
        return false;
    }
    bool is_subset_of(const Bits& other, int active_words) const {
        for (int i = 0; i < active_words; ++i) {
            if (words[i] & ~other.words[i]) return false;
        }
        return true;
    }
    int intersection_size(const Bits& other, int active_words) const {
        int count = 0;
        for (int i = 0; i < active_words; ++i) {
            count += __builtin_popcountll(words[i] & other.words[i]);
        }
        return count;
    }
    void merge(const Bits& other, int active_words) {
        for (int i = 0; i < active_words; ++i) words[i] |= other.words[i];
    }
};

inline uint64_t hash_bits(const Bits& bits, int active_words) {
    uint64_t h = 0x9e3779b97f4a7c15ULL;
    for (int i = 0; i < active_words; ++i) {
        uint64_t w = bits.words[i];
        w = (w ^ (w >> 30)) * 0xbf58476d1ce4e5b9ULL;
        w = (w ^ (w >> 27)) * 0x94d049bb133111ebULL;
        h ^= w ^ (w >> 31);
        h = (h << 13) | (h >> 51);
    }
    return h;
}

// Flat open-addressing hash set with generation stamps (zero per-node malloc, O(1) clear).
struct FlatBitSet {
    std::vector<Bits> keys;
    std::vector<uint32_t> stamps;
    uint32_t mask = 0;
    uint32_t gen = 1;
    size_t count = 0;

    void reset(size_t expected_items) {
        size_t cap = 1024;
        while (cap < expected_items * 2) cap <<= 1;
        if (keys.size() < cap) {
            keys.resize(cap);
            stamps.assign(cap, 0);
            gen = 1;
        } else {
            ++gen;
            if (gen == 0) {
                std::fill(stamps.begin(), stamps.end(), 0);
                gen = 1;
            }
        }
        mask = uint32_t(keys.size() - 1);
        count = 0;
    }

    bool insert(const Bits& key, int active_words) {
        if ((count + 1) * 10 >= keys.size() * 7) {
            grow(active_words);
        }
        uint32_t idx = uint32_t(hash_bits(key, active_words)) & mask;
        while (stamps[idx] == gen) {
            if (keys[idx] == key) return false;
            idx = (idx + 1) & mask;
        }
        stamps[idx] = gen;
        keys[idx] = key;
        ++count;
        return true;
    }

    void grow(int active_words) {
        size_t old_cap = keys.size();
        size_t new_cap = old_cap * 2;
        std::vector<Bits> new_keys(new_cap);
        std::vector<uint32_t> new_stamps(new_cap, 0);
        uint32_t new_mask = uint32_t(new_cap - 1);
        for (size_t i = 0; i < old_cap; ++i) {
            if (stamps[i] != gen) continue;
            uint32_t idx = uint32_t(hash_bits(keys[i], active_words)) & new_mask;
            while (new_stamps[idx] == 1) idx = (idx + 1) & new_mask;
            new_stamps[idx] = 1;
            new_keys[idx] = keys[i];
        }
        keys = std::move(new_keys);
        stamps = std::move(new_stamps);
        mask = new_mask;
        gen = 1;
    }
};

struct Card {
    int type, x, y, layer;
};

struct Path {
    int previous, chosen;
};

struct State {
    Bits remaining;
    std::array<unsigned char, MaxTypes> tray{};
    int occupied = 0;
    float score = 0.0f;
    int path = -1;
    int parent = -1;
    int chosen = -1;
    uint8_t hot_lightning = 0;
};

struct Search {
    std::vector<Card> cards;
    std::vector<Bits> dependencies;        // direct lower cards blocked by i
    std::vector<Bits> upper_blockers;      // direct upper cards blocking i
    std::vector<Bits> ancestors;           // transitive lower dependencies of i
    std::vector<Bits> upper_ancestors_bits; // transitive upper cards k where i in ancestors[k]
    std::vector<std::vector<uint16_t>> upper_ancestors_list;
    std::vector<uint8_t> is_lightning;
    std::vector<uint8_t> has_no_upper;
    std::array<float, MaxCards + 1> log1p_lut{};
    std::array<float, MaxCards + 1> log1p_diff_lut{};
    std::array<int, MaxTypes> type_offset{};
    std::vector<Path> paths;
    FlatBitSet seen;

    // Reusable per-parent scratch buffers (zero heap allocation inside expand)
    std::array<uint16_t, MaxCards> parent_cost{};
    std::array<uint16_t, MaxCards> type_buf{};
    std::array<uint16_t, MaxTypes> type_len{};
    std::array<uint16_t, MaxTypes> parent_zero_cnt{};
    std::array<int16_t, MaxTypes> delta_zero{};
    std::array<int, MaxCards> expandable{};
    std::array<int, MaxTypes> touched_types{};

    Clock::time_point deadline;
    int n = 0;
    int active_words = 1;
    int width = 10000;
    int type_count = 0;
    int lightning_type = -1;
    int max_hot_lightning = 9;
    int best_depth = 0;
    uint64_t visited = 0;
    uint64_t random_seed = 0;
    bool pruned = false;
    bool has_lightning = false;
    std::mt19937_64 rng;
    std::uniform_real_distribution<float> noise{-1.5f, 1.5f};

    Search(std::vector<Card> input, int beam_width, double seconds, uint64_t seed,
           int light_type, int max_hot)
        : cards(std::move(input)),
          dependencies(cards.size()),
          upper_blockers(cards.size()),
          ancestors(cards.size()),
          upper_ancestors_bits(cards.size()),
          upper_ancestors_list(cards.size()),
          is_lightning(cards.size(), 0),
          has_no_upper(cards.size(), 1),
          deadline(Clock::now() + std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double>(seconds))),
          n(int(cards.size())),
          active_words((int(cards.size()) + 63) / 64),
          width(beam_width),
          lightning_type(light_type),
          max_hot_lightning(max_hot),
          random_seed(seed),
          rng(seed) {
        for (int i = 0; i <= MaxCards; ++i) {
            log1p_lut[i] = std::log1pf(float(i));
        }
        for (int i = 1; i <= MaxCards; ++i) {
            log1p_diff_lut[i] = log1p_lut[i - 1] - log1p_lut[i];
        }

        std::array<int, MaxTypes> type_totals{};
        std::vector<int> indices(n);
        for (int i = 0; i < n; ++i) {
            indices[i] = i;
            type_count = std::max(type_count, cards[i].type + 1);
            ++type_totals[cards[i].type];
            if (lightning_type >= 0 && cards[i].type == lightning_type) {
                is_lightning[i] = 1;
                has_lightning = true;
            }
            for (int j = 0; j < n; ++j) {
                if (cards[j].layer < cards[i].layer
                    && std::abs(int64_t(cards[j].x) - cards[i].x) < 8
                    && std::abs(int64_t(cards[j].y) - cards[i].y) < 8) {
                    dependencies[i].set(j);
                    upper_blockers[j].set(i);
                    has_no_upper[j] = 0;
                }
            }
        }
        int running_off = 0;
        for (int t = 0; t < type_count; ++t) {
            type_offset[t] = running_off;
            running_off += type_totals[t];
        }
        std::sort(indices.begin(), indices.end(), [&](int a, int b) {
            return cards[a].layer < cards[b].layer;
        });
        for (int i : indices) {
            ancestors[i] = dependencies[i];
            for (int j = 0; j < n; ++j) {
                if (dependencies[i].has(j)) ancestors[i].merge(ancestors[j], active_words);
            }
        }
        for (int k = 0; k < n; ++k) {
            for (int blk = 0; blk < active_words; ++blk) {
                uint64_t w = ancestors[k].words[blk];
                while (w) {
                    int bit = __builtin_ctzll(w);
                    int i = (blk << 6) | bit;
                    w &= w - 1;
                    upper_ancestors_bits[i].set(k);
                    upper_ancestors_list[i].push_back(uint16_t(k));
                }
            }
        }
    }

    inline int added_hot_lightning(const State& state, int i, int depth) const {
        if (!has_lightning) return 0;
        int added = 0;
        // Case 1: unblocked lightning card clicked within the first 4 forward moves
        if (is_lightning[i] && has_no_upper[i] && (n - 1 - depth) < LightningCooldown) {
            ++added;
        }
        // Case 2: card i is the FIRST upper blocker restored in reverse (= LAST clicked in forward)
        // of a lightning card L that was restored within the previous 4 reverse steps.
        int p = state.path;
        for (int hop = 1; hop <= LightningCooldown && p >= 0; ++hop) {
            int recent = paths[p].chosen;
            if (is_lightning[recent] && dependencies[i].has(recent)) {
                if (upper_blockers[recent].is_subset_of(state.remaining, active_words)) {
                    ++added;
                }
            }
            p = paths[p].previous;
        }
        return added;
    }

    void expand(const State& state, int depth, std::vector<State>& next) {
        // Parent pass (ONCE per beam state instead of once per child):
        // computes exact ancestor counts, obstruction, zero-cost counts, and expandable list.
        std::fill(type_len.begin(), type_len.begin() + type_count, 0);
        std::fill(parent_zero_cnt.begin(), parent_zero_cnt.begin() + type_count, 0);
        float parent_obs = 0.0f;
        int exp_cnt = 0;

        for (int blk = 0; blk < active_words; ++blk) {
            uint64_t w = state.remaining.words[blk];
            while (w) {
                int bit = __builtin_ctzll(w);
                int k = (blk << 6) | bit;
                w &= w - 1;
                int cost = ancestors[k].intersection_size(state.remaining, active_words);
                parent_cost[k] = uint16_t(cost);
                parent_obs += log1p_lut[cost];
                int t = cards[k].type;
                type_buf[type_offset[t] + type_len[t]++] = uint16_t(k);
                if (cost == 0) {
                    expandable[exp_cnt++] = k;
                    ++parent_zero_cnt[t];
                }
            }
        }

        int parent_ready = 0;
        for (int t = 0; t < type_count; ++t) {
            int need = (state.tray[t] == 2) ? 2 : 1;
            if (parent_zero_cnt[t] >= need) ++parent_ready;
        }

        for (int ei = 0; ei < exp_cnt; ++ei) {
            int i = expandable[ei];
            int type = cards[i].type;
            int delta = state.tray[type] ? -1 : 2;
            int new_occupied = state.occupied + delta;
            if (new_occupied > 6) continue;

            int hot_add = added_hot_lightning(state, i, depth);
            int new_hot = int(state.hot_lightning) + hot_add;
            if (has_lightning && new_hot > max_hot_lightning) {
                pruned = true;
                continue;
            }

            Bits next_rem = state.remaining;
            next_rem.clear(i);
            if (!seen.insert(next_rem, active_words)) continue;

            // Incremental O(|upper_ancestors[i]|) obstruction & zero-cost delta
            float child_obs = parent_obs;
            int touched_cnt = 0;
            delta_zero[type] = -1;
            touched_types[touched_cnt++] = type;

            for (uint16_t k : upper_ancestors_list[i]) {
                if (!next_rem.has(k)) continue;
                uint16_t c = parent_cost[k];
                child_obs += log1p_diff_lut[c];
                if (c == 1) {
                    int kt = cards[k].type;
                    if (delta_zero[kt] == 0 && kt != type) {
                        touched_types[touched_cnt++] = kt;
                    }
                    ++delta_zero[kt];
                }
            }

            uint8_t new_tr_type = uint8_t((state.tray[type] + 2) % 3);
            int child_ready = parent_ready;
            for (int ti = 0; ti < touched_cnt; ++ti) {
                int t = touched_types[ti];
                int old_need = (state.tray[t] == 2) ? 2 : 1;
                int new_tr = (t == type) ? int(new_tr_type) : int(state.tray[t]);
                int new_need = (new_tr == 2) ? 2 : 1;
                int old_r = (parent_zero_cnt[t] >= old_need) ? 1 : 0;
                int new_r = (int(parent_zero_cnt[t]) + int(delta_zero[t]) >= new_need) ? 1 : 0;
                child_ready += (new_r - old_r);
                delta_zero[t] = 0;
            }

            // Compute held_cost ONLY over the <= 6 active types in child tray (zero popcounts!)
            int held_cost = 0;
            const Bits& ua_bits = upper_ancestors_bits[i];
            for (int t = 0; t < type_count; ++t) {
                int tr = (t == type) ? int(new_tr_type) : int(state.tray[t]);
                if (tr == 0) continue;
                int b0 = MaxCards + 1, b1 = MaxCards + 1;
                int off = type_offset[t];
                int len = type_len[t];
                for (int idx = 0; idx < len; ++idx) {
                    int k = type_buf[off + idx];
                    if (k == i) continue;
                    int c = int(parent_cost[k]) - (ua_bits.has(k) ? 1 : 0);
                    if (c < b1) {
                        b1 = c;
                        if (b1 < b0) std::swap(b0, b1);
                    }
                }
                held_cost += b0;
                if (tr == 2) held_cost += b1;
            }

            float score = -child_obs - 2.0f * float(held_cost)
                        - 4.0f * float(new_occupied) + 0.5f * float(child_ready);
            if (has_lightning) {
                // Gentle tie-breaker so beam naturally minimizes hot lightning charges
                // without distorting core obstruction/tray heuristics.
                score -= 0.5f * float(new_hot);
                if (new_hot > 6) {
                    score -= 2.5f * float(new_hot - 6);
                }
            }
            if (random_seed != 0) score += noise(rng);

            State child;
            child.remaining = next_rem;
            child.tray = state.tray;
            child.tray[type] = new_tr_type;
            child.occupied = new_occupied;
            child.score = score;
            child.path = -1;
            child.parent = state.path;
            child.chosen = i;
            child.hot_lightning = uint8_t(std::min(255, new_hot));
            next.push_back(child);
            ++visited;
        }
    }

    const char* solve(std::vector<int>& order, int& out_hot) {
        State start;
        for (int i = 0; i < n; ++i) start.remaining.set(i);
        std::vector<State> beam{start};
        std::vector<State> next;
        next.reserve(std::min(width * 6, 400000));
        paths.reserve(size_t(width) * 16);

        for (int depth = 0; depth < n; ++depth) {
            next.clear();
            seen.reset(std::max<size_t>(beam.size() * 6, 1024));
            int check_tick = 0;
            for (const auto& state : beam) {
                if ((++check_tick & 63) == 0 && Clock::now() >= deadline) return "timeout";
                expand(state, depth, next);
            }
            if (next.empty()) return pruned ? "search_exhausted" : "unsatisfiable";
            if (int(next.size()) > width) {
                pruned = true;
                std::nth_element(next.begin(), next.begin() + width, next.end(),
                    [](const State& a, const State& b) { return a.score > b.score; });
                next.resize(width);
            }
            for (auto& state : next) {
                state.path = int(paths.size());
                paths.push_back({state.parent, state.chosen});
            }
            beam.swap(next);
            best_depth = depth + 1;
        }
        auto best_it = std::min_element(beam.begin(), beam.end(),
            [](const State& a, const State& b) {
                if (a.hot_lightning != b.hot_lightning) return a.hot_lightning < b.hot_lightning;
                return a.score > b.score;
            });
        out_hot = best_it->hot_lightning;
        for (int p = best_it->path; p >= 0; p = paths[p].previous) {
            order.push_back(paths[p].chosen);
        }
        return "solved";
    }
};
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int count, width;
    double seconds;
    uint64_t seed;
    int lightning_type = -1;
    int max_hot = 9;
    if (!(std::cin >> count >> width >> seconds >> seed) || count < 1 || count > MaxCards
        || width < 1 || width > 150000 || !std::isfinite(seconds) || seconds <= 0) {
        return 2;
    }
    // Optional trailing header ints on line 1: lightning_type max_hot
    while (std::cin.peek() == ' ' || std::cin.peek() == '\t') std::cin.get();
    if (std::cin.peek() != '\n' && std::cin.peek() != '\r' && std::cin.peek() != EOF) {
        if (!(std::cin >> lightning_type >> max_hot)) return 2;
    }

    std::vector<Card> cards(count);
    std::array<int, MaxTypes> counts{};
    for (auto& card : cards) {
        if (!(std::cin >> card.type >> card.x >> card.y >> card.layer)
            || card.type < 0 || card.type >= MaxTypes) {
            return 2;
        }
        ++counts[card.type];
    }
    for (int amount : counts) {
        if (amount % 3) return 2;
    }

    Search search(std::move(cards), width, seconds, seed, lightning_type, max_hot);
    std::vector<int> order;
    int hot_count = 0;
    const char* status = search.solve(order, hot_count);
    std::cout << "{\"status\":\"" << status << "\",\"visited\":" << search.visited
              << ",\"bestDepth\":" << search.best_depth
              << ",\"hotLightning\":" << hot_count << ",\"order\":[";
    for (size_t i = 0; i < order.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << order[i];
    }
    std::cout << "]}\n";
    return 0;
}

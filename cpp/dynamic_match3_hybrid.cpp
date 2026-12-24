// High-throughput C++17 hybrid solver for layered 3-match puzzles with
// deterministic XorShift128Plus dynamic reshuffling tiles (metaType == 2).
//
// Two cooperating native engines (selected by `engine_mode`):
//   mode 0: Incremental Forward DFS + Flat Memoization + Rapid Diverse Restarts
//   mode 1: Incremental O(free) Forward Beam Search (free_bits + O(1) buried weight)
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
constexpr int MaxSpecial = 48;
constexpr size_t MaxDfsFailed = 2000000;
using Clock = std::chrono::steady_clock;

struct Rng {
    uint32_t s0u = 0, s0l = 0, s1u = 0, s1l = 0;

    inline double random() {
        uint32_t e = s0u, t = s0l, n = s1u, i = s1l;
        uint64_t low_full = uint64_t(i) + uint64_t(t);
        uint32_t low_sum = uint32_t(low_full);
        uint32_t high_sum = uint32_t(uint64_t(n) + uint64_t(e) + (low_full > 0xFFFFFFFFULL ? 1ULL : 0ULL));
        s0u = n;
        s0l = i;
        e ^= (e << 23) | (t >> 9);
        t ^= (t << 23);
        s1u = (e ^ n) ^ (e >> 18) ^ (n >> 5);
        s1l = (t ^ i) ^ ((t >> 18) | ((e & 0x3FFFFU) << 14)) ^ ((i >> 5) | ((n & 0x1FU) << 27));
        return 2.3283064365386963e-10 * double(high_sum) + 2220446049250313e-31 * double(low_sum >> 12);
    }
};

struct Bits {
    std::array<uint64_t, Words> words{};
    bool operator==(const Bits& other) const { return words == other.words; }
    void set(int i) { words[i >> 6] |= uint64_t{1} << (i & 63); }
    void clear(int i) { words[i >> 6] &= ~(uint64_t{1} << (i & 63)); }
    bool has(int i) const { return (words[i >> 6] >> (i & 63)) & 1; }
    bool intersects(const Bits& other, int active_words) const {
        for (int i = 0; i < active_words; ++i) {
            if (words[i] & other.words[i]) return true;
        }
        return false;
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

inline uint64_t mix64(uint64_t w) {
    w = (w ^ (w >> 30)) * 0xbf58476d1ce4e5b9ULL;
    w = (w ^ (w >> 27)) * 0x94d049bb133111ebULL;
    return w ^ (w >> 31);
}

struct StateKey {
    Bits remaining;
    uint64_t dyn_sig = 0;
    bool operator==(const StateKey& other) const {
        return dyn_sig == other.dyn_sig && remaining == other.remaining;
    }
};

inline uint64_t hash_key(const StateKey& key, int active_words) {
    uint64_t h = 0x9e3779b97f4a7c15ULL ^ mix64(key.dyn_sig);
    for (int i = 0; i < active_words; ++i) {
        h ^= mix64(key.remaining.words[i]);
        h = (h << 13) | (h >> 51);
    }
    return h;
}

struct FlatKeySet {
    std::vector<StateKey> keys;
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

    bool contains(const StateKey& key, int active_words) const {
        if (keys.empty()) return false;
        uint32_t idx = uint32_t(hash_key(key, active_words)) & mask;
        while (stamps[idx] == gen) {
            if (keys[idx] == key) return true;
            idx = (idx + 1) & mask;
        }
        return false;
    }

    bool insert(const StateKey& key, int active_words) {
        if (keys.empty()) reset(1024);
        if ((count + 1) * 10 >= keys.size() * 7) {
            grow(active_words);
        }
        uint32_t idx = uint32_t(hash_key(key, active_words)) & mask;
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
        std::vector<StateKey> new_keys(new_cap);
        std::vector<uint32_t> new_stamps(new_cap, 0);
        uint32_t new_mask = uint32_t(new_cap - 1);
        for (size_t i = 0; i < old_cap; ++i) {
            if (stamps[i] != gen) continue;
            uint32_t idx = uint32_t(hash_key(keys[i], active_words)) & new_mask;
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
    int type, x, y, layer, meta_type;
};

struct BoardModel {
    std::vector<Card> cards;
    std::vector<Bits> upper_blockers;
    std::vector<Bits> lower_children_bits;
    std::vector<std::vector<int>> lower_children_list;
    std::vector<int> initial_block_count;
    std::vector<int> descendant_count;
    std::vector<float> peel_weight;
    std::vector<int> special_cards;
    std::vector<int> special_slot;
    int n = 0;
    int active_words = 1;
    int m_special = 0;
    int type_count = 0;
    float total_peel_weight = 0.0f;

    explicit BoardModel(std::vector<Card> input)
        : cards(std::move(input)),
          upper_blockers(cards.size()),
          lower_children_bits(cards.size()),
          lower_children_list(cards.size()),
          initial_block_count(cards.size(), 0),
          descendant_count(cards.size(), 0),
          peel_weight(cards.size(), 0.0f),
          special_slot(cards.size(), -1),
          n(int(cards.size())),
          active_words((int(cards.size()) + 63) / 64) {
        std::vector<int> indices(n);
        for (int i = 0; i < n; ++i) {
            indices[i] = i;
            type_count = std::max(type_count, cards[i].type + 1);
            if (cards[i].meta_type == 2) special_cards.push_back(i);
            for (int j = 0; j < n; ++j) {
                if (cards[j].layer > cards[i].layer
                    && std::abs(int64_t(cards[j].x) - cards[i].x) < 8
                    && std::abs(int64_t(cards[j].y) - cards[i].y) < 8) {
                    upper_blockers[i].set(j);
                    lower_children_bits[j].set(i);
                    lower_children_list[j].push_back(i);
                    ++initial_block_count[i];
                }
            }
        }
        std::sort(special_cards.begin(), special_cards.end(), [&](int a, int b) {
            if (cards[a].layer != cards[b].layer) return cards[a].layer < cards[b].layer;
            if (cards[a].y != cards[b].y) return cards[a].y < cards[b].y;
            if (cards[a].x != cards[b].x) return cards[a].x < cards[b].x;
            return a < b;
        });
        m_special = int(special_cards.size());
        for (int s = 0; s < m_special; ++s) special_slot[special_cards[s]] = s;

        std::vector<Bits> desc(n);
        std::sort(indices.begin(), indices.end(), [&](int a, int b) {
            return cards[a].layer < cards[b].layer;
        });
        for (int i : indices) {
            desc[i] = lower_children_bits[i];
            for (int ch : lower_children_list[i]) desc[i].merge(desc[ch], active_words);
            descendant_count[i] = desc[i].intersection_size(desc[i], active_words);
            // Reward peeling cards that cover many buried cards & sit on high layers
            // Slightly discourage burning bottom blind-box stacks (y >= 60) too early
            float blind_discount = (cards[i].y >= 60) ? 0.35f : 1.0f;
            peel_weight[i] = blind_discount * (std::log1pf(float(descendant_count[i])) * 1.6f + 0.08f * float(cards[i].layer));
            total_peel_weight += peel_weight[i];
        }
    }

    inline uint64_t dynamic_sig(const Bits& rem, const Rng& rng,
                                const std::array<unsigned char, MaxSpecial>& sp) const {
        if (m_special == 0) return 0;
        uint64_t h = (uint64_t(rng.s0u) << 32) | uint64_t(rng.s0l);
        h = mix64(h ^ ((uint64_t(rng.s1u) << 32) | uint64_t(rng.s1l)));
        for (int s = 0; s < m_special; ++s) {
            if (rem.has(special_cards[s])) {
                h = mix64(h ^ (uint64_t(sp[s]) + (uint64_t(s) << 8)));
            }
        }
        return h;
    }

    inline void shuffle_remaining(const Bits& rem, Rng& rng,
                                  std::array<unsigned char, MaxSpecial>& sp) const {
        if (m_special == 0) return;
        int slots[MaxSpecial];
        unsigned char buf[MaxSpecial];
        int cnt = 0;
        for (int s = 0; s < m_special; ++s) {
            if (rem.has(special_cards[s])) {
                slots[cnt] = s;
                buf[cnt] = sp[s];
                ++cnt;
            }
        }
        if (cnt <= 0) return;
        for (int i = cnt - 1; i >= 0; --i) {
            int j = int(rng.random() * double(i + 1));
            std::swap(buf[i], buf[j]);
        }
        for (int i = 0; i < cnt; ++i) sp[slots[i]] = buf[i];
    }

    void init_start_rng(Rng start_rng, int normal_pool_size, Rng& out_rng,
                        std::array<unsigned char, MaxSpecial>& out_sp) const {
        start_rng.random();
        for (int idx = normal_pool_size - 1; idx >= 0; --idx) {
            (void)int(start_rng.random() * double(idx + 1));
        }
        out_rng = start_rng;
        Bits all;
        for (int i = 0; i < n; ++i) all.set(i);
        for (int s = 0; s < m_special; ++s) {
            out_sp[s] = static_cast<unsigned char>(cards[special_cards[s]].type);
        }
        shuffle_remaining(all, out_rng, out_sp);
    }
};

// ---------------------------------------------------------------------------
// Engine 0: Ultra-fast Incremental Dynamic Forward DFS + Rapid Diverse Restarts
// ---------------------------------------------------------------------------

struct DfsMove {
    int card;
    float score;
};

struct DynamicDfsSolver {
    const BoardModel& B;
    Clock::time_point deadline;
    FlatKeySet failed;
    Bits remaining;
    Bits free_bits;
    std::vector<int> block_count;
    std::array<unsigned char, MaxTypes> tray{};
    std::array<int, MaxTypes> type_rem{};
    std::array<unsigned char, MaxSpecial> special_type{};
    Rng rng;
    int occupied = 0;
    int strategy = 0;
    float jitter_amp = 1.0f;
    std::vector<int> path;
    std::vector<float> card_jitter;

    uint64_t total_visited = 0;
    uint64_t pass_nodes = 0;
    uint64_t pass_limit = 30000;
    int best_depth = 0;
    bool aborted = false;
    Clock::time_point pass_deadline;

    DynamicDfsSolver(const BoardModel& model, double seconds)
        : B(model),
          deadline(Clock::now() + std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double>(seconds))),
          block_count(model.n, 0),
          card_jitter(model.n, 0.0f) {
        failed.reset(65536);
        path.reserve(model.n);
    }

    inline int eff_type(int i) const {
        int s = B.special_slot[i];
        return (s >= 0) ? int(special_type[s]) : B.cards[i].type;
    }

    bool dfs(int depth) {
        if (depth > best_depth) best_depth = depth;
        if (depth == B.n) return occupied == 0;

        if (pass_nodes >= pass_limit) {
            aborted = true;
            return false;
        }
        if ((pass_nodes & 511) == 0 && Clock::now() >= pass_deadline) {
            aborted = true;
            return false;
        }
        ++pass_nodes;
        ++total_visited;

        int free_list[MaxCards];
        int free_n = 0;
        int free_of_type[MaxTypes];
        for (int t = 0; t < B.type_count; ++t) free_of_type[t] = 0;

        for (int blk = 0; blk < B.active_words; ++blk) {
            uint64_t w = free_bits.words[blk];
            while (w) {
                int bit = __builtin_ctzll(w);
                int i = (blk << 6) | bit;
                w &= w - 1;
                free_list[free_n++] = i;
                ++free_of_type[eff_type(i)];
            }
        }
        if (free_n == 0) return false;

        bool must_complete = (occupied >= 6);
        DfsMove moves[MaxCards];
        int move_n = 0;
        uint64_t seen_equiv[64];
        int equiv_n = 0;

        for (int idx = 0; idx < free_n; ++idx) {
            int c = free_list[idx];
            int t = eff_type(c);
            int k = tray[t];
            if (must_complete && k != 2) continue;

            if (B.special_slot[c] < 0 && equiv_n < 64) {
                uint64_t sig = uint64_t(t) * 0x9e3779b97f4a7c15ULL;
                for (int b = 0; b < B.active_words; ++b) {
                    sig ^= mix64(B.lower_children_bits[c].words[b] & remaining.words[b]);
                }
                bool dup = false;
                for (int e = 0; e < equiv_n; ++e) if (seen_equiv[e] == sig) { dup = true; break; }
                if (dup) continue;
                seen_equiv[equiv_n++] = sig;
            }

            int sf = free_of_type[t];
            float s = 0.0f;
            if (k == 2) s += 100.0f;
            else if (k == 1 && sf >= 2) s += 60.0f;
            else if (sf >= 3) s += 42.0f;
            else if (k == 1) s += 20.0f;
            else if (sf == 2) s += 10.0f;

            int unlock = 0;
            for (int ch : B.lower_children_list[c]) {
                if (remaining.has(ch) && block_count[ch] == 1) ++unlock;
            }
            float pw = B.peel_weight[c];
            switch (strategy) {
                case 0: s += pw * 4.5f + float(unlock) * 2.5f + float(sf) * 1.5f; break;
                case 1: s += pw * 9.0f + float(unlock) * 4.0f; break;
                case 2: s += float(B.cards[c].layer) * 0.9f + float(unlock) * 3.0f - (B.cards[c].y >= 60 ? 12.0f : 0.0f); break;
                case 3: s -= float(type_rem[t]) * 0.6f - pw * 4.0f; break;
                case 4: s += float(type_rem[t]) * 0.6f + pw * 4.0f; break;
                default: s += pw * 3.0f + float(unlock) * 2.0f; break;
            }
            // Randomized perturbation allows exploring genuinely different early-depth decisions!
            s += card_jitter[c] * jitter_amp;
            moves[move_n++] = {c, s};
        }
        if (move_n == 0) return false;

        std::sort(moves, moves + move_n, [](const DfsMove& a, const DfsMove& b) {
            return a.score > b.score;
        });

        for (int mi = 0; mi < move_n; ++mi) {
            int c = moves[mi].card;
            int t = eff_type(c);
            unsigned char prev_tray = tray[t];
            bool elim = (prev_tray == 2);

            remaining.clear(c);
            free_bits.clear(c);
            for (int ch : B.lower_children_list[c]) {
                if (--block_count[ch] == 0 && remaining.has(ch)) free_bits.set(ch);
            }
            --type_rem[t];

            Rng saved_rng;
            std::array<unsigned char, MaxSpecial> saved_sp;
            if (elim) {
                saved_rng = rng;
                saved_sp = special_type;
                tray[t] = 0;
                occupied -= 2;
                B.shuffle_remaining(remaining, rng, special_type);
            } else {
                tray[t] = static_cast<unsigned char>(prev_tray + 1);
                occupied += 1;
            }
            path.push_back(c);

            StateKey key{remaining, B.dynamic_sig(remaining, rng, special_type)};
            if (!failed.contains(key, B.active_words)) {
                if (dfs(depth + 1)) return true;
                if (!aborted && failed.count < MaxDfsFailed) {
                    failed.insert(key, B.active_words);
                }
            }

            path.pop_back();
            if (elim) {
                rng = saved_rng;
                special_type = saved_sp;
                tray[t] = 2;
                occupied += 2;
            } else {
                tray[t] = prev_tray;
                occupied -= 1;
            }
            ++type_rem[t];
            for (int ch : B.lower_children_list[c]) {
                if (block_count[ch]++ == 0 && remaining.has(ch)) free_bits.clear(ch);
            }
            free_bits.set(c);
            remaining.set(c);

            if (aborted) return false;
        }
        return false;
    }

    const char* solve(Rng start_rng, int normal_pool_size, uint64_t seed, int base_strat,
                      std::vector<int>& order) {
        Rng init_rng;
        std::array<unsigned char, MaxSpecial> init_sp{};
        B.init_start_rng(start_rng, normal_pool_size, init_rng, init_sp);

        std::mt19937_64 prng(seed * 0x9e3779b97f4a7c15ULL + 1337ULL);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);

        int pass = 0;
        const uint64_t budgets[] = {20000, 40000, 80000, 30000, 60000, 150000};
        const float amps[] = {4.0f, 18.0f, 35.0f, 55.0f, 12.0f, 28.0f};

        while (Clock::now() < deadline) {
            strategy = (base_strat + pass) % 6;
            jitter_amp = amps[(pass + base_strat) % 6];
            remaining = Bits{};
            free_bits = Bits{};
            for (int t = 0; t < B.type_count; ++t) {
                tray[t] = 0;
                type_rem[t] = 0;
            }
            for (int i = 0; i < B.n; ++i) {
                remaining.set(i);
                block_count[i] = B.initial_block_count[i];
                if (block_count[i] == 0) free_bits.set(i);
                ++type_rem[B.cards[i].type];
                card_jitter[i] = u01(prng);
            }
            rng = init_rng;
            special_type = init_sp;
            occupied = 0;
            path.clear();

            pass_nodes = 0;
            pass_limit = budgets[pass % 6];
            aborted = false;
            auto now = Clock::now();
            pass_deadline = std::min(deadline, now + std::chrono::milliseconds(1500));

            if (dfs(0)) {
                order = path;
                return "solved";
            }
            if (!aborted) return "unsatisfiable";
            ++pass;
        }
        return "timeout";
    }
};

// ---------------------------------------------------------------------------
// Engine 1: Incremental O(free) Dynamic Forward Beam Search (~15x faster!)
// ---------------------------------------------------------------------------

struct PathNode {
    int previous, chosen;
};

struct BeamState {
    Bits remaining;
    Bits free_bits;
    std::array<unsigned char, MaxTypes> tray{};
    std::array<unsigned char, MaxSpecial> special_type{};
    Rng rng;
    float rem_peel_weight = 0.0f;
    int occupied = 0;
    float score = 0.0f;
    int path = -1;
    int parent = -1;
    int chosen = -1;
};

struct DynamicBeamSolver {
    const BoardModel& B;
    std::vector<PathNode> paths;
    FlatKeySet seen;
    Clock::time_point deadline;
    int width = 10000;
    int variant = 0;
    int best_depth = 0;
    uint64_t visited = 0;
    bool pruned = false;
    std::mt19937_64 prng;
    std::uniform_real_distribution<float> noise{-2.5f, 2.5f};

    DynamicBeamSolver(const BoardModel& model, int beam_width, double seconds, uint64_t seed, int var)
        : B(model),
          deadline(Clock::now() + std::chrono::duration_cast<Clock::duration>(
              std::chrono::duration<double>(seconds))),
          width(beam_width),
          variant(var),
          prng(seed) {}

    // O(free_count) ultra-fast evaluation — zero full-board scans!
    inline void evaluate(BeamState& state) const {
        int free_cnt[MaxTypes];
        int near_cnt[MaxTypes];
        for (int t = 0; t < B.type_count; ++t) {
            free_cnt[t] = 0;
            near_cnt[t] = 0;
        }
        int total_free = 0;
        int blind_free = 0;
        for (int blk = 0; blk < B.active_words; ++blk) {
            uint64_t w = state.free_bits.words[blk];
            while (w) {
                int bit = __builtin_ctzll(w);
                int i = (blk << 6) | bit;
                w &= w - 1;
                ++total_free;
                if (B.cards[i].y >= 60) ++blind_free;
                int s = B.special_slot[i];
                int t = (s >= 0) ? int(state.special_type[s]) : B.cards[i].type;
                ++free_cnt[t];
                // Peek direct children below free cards as 1-step-away candidates
                for (int ch : B.lower_children_list[i]) {
                    if (state.remaining.has(ch)) {
                        int cs = B.special_slot[ch];
                        int ct = (cs >= 0) ? int(state.special_type[cs]) : B.cards[ch].type;
                        ++near_cnt[ct];
                    }
                }
            }
        }

        int completable = 0;
        int near_match = 0;
        int stranded = 0;
        int free_triples = 0;
        int free_pairs = 0;
        for (int t = 0; t < B.type_count; ++t) {
            int tr = state.tray[t];
            if (tr > 0) {
                int need = 3 - tr;
                if (free_cnt[t] >= need) {
                    completable += tr;
                } else if (free_cnt[t] + near_cnt[t] >= need) {
                    near_match += tr;
                } else {
                    stranded += tr;
                }
            } else {
                if (free_cnt[t] >= 3) ++free_triples;
                else if (free_cnt[t] == 2) ++free_pairs;
            }
        }

        float w_peel = (variant == 1) ? 3.2f : (variant == 2) ? 1.5f : 2.3f;
        float w_occ  = (variant == 2) ? 16.0f : 12.0f;
        float w_free = (variant == 1) ? 1.4f : 0.9f;
        state.score = -w_peel * state.rem_peel_weight
                      - w_occ * float(state.occupied)
                      - 6.0f * float(stranded)
                      + w_free * float(total_free)
                      - 0.4f * float(blind_free)
                      + 7.5f * float(completable)
                      + 2.5f * float(near_match)
                      + 3.5f * float(free_triples)
                      + 1.0f * float(free_pairs);
    }

    void expand(const BeamState& state, std::vector<BeamState>& next) {
        uint64_t seen_equiv[64];
        int equiv_n = 0;

        for (int blk = 0; blk < B.active_words; ++blk) {
            uint64_t w = state.free_bits.words[blk];
            while (w) {
                int bit = __builtin_ctzll(w);
                int i = (blk << 6) | bit;
                w &= w - 1;

                int s = B.special_slot[i];
                int t = (s >= 0) ? int(state.special_type[s]) : B.cards[i].type;
                int held = state.tray[t];
                if (state.occupied == 6 && held != 2) continue;

                if (s < 0 && equiv_n < 64) {
                    uint64_t sig = uint64_t(t) * 0x9e3779b97f4a7c15ULL;
                    for (int k = 0; k < B.active_words; ++k) {
                        sig ^= mix64(B.lower_children_bits[i].words[k] & state.remaining.words[k]);
                    }
                    bool dup = false;
                    for (int e = 0; e < equiv_n; ++e) if (seen_equiv[e] == sig) { dup = true; break; }
                    if (dup) continue;
                    seen_equiv[equiv_n++] = sig;
                }

                BeamState child = state;
                child.remaining.clear(i);
                child.free_bits.clear(i);
                child.rem_peel_weight -= B.peel_weight[i];
                // Incrementally update free_bits for direct lower children only (~2 cards)!
                for (int ch : B.lower_children_list[i]) {
                    if (child.remaining.has(ch) && !B.upper_blockers[ch].intersects(child.remaining, B.active_words)) {
                        child.free_bits.set(ch);
                    }
                }

                if (held == 2) {
                    child.tray[t] = 0;
                    child.occupied -= 2;
                    B.shuffle_remaining(child.remaining, child.rng, child.special_type);
                } else {
                    child.tray[t] = static_cast<unsigned char>(held + 1);
                    child.occupied += 1;
                }

                StateKey key{child.remaining, B.dynamic_sig(child.remaining, child.rng, child.special_type)};
                if (!seen.insert(key, B.active_words)) continue;

                child.parent = state.path;
                child.chosen = i;
                evaluate(child);
                child.score += noise(prng);
                next.push_back(child);
                ++visited;
            }
        }
    }

    const char* solve(Rng start_rng, int normal_pool_size, std::vector<int>& order) {
        BeamState start;
        for (int i = 0; i < B.n; ++i) {
            start.remaining.set(i);
            if (B.initial_block_count[i] == 0) start.free_bits.set(i);
        }
        start.rem_peel_weight = B.total_peel_weight;
        B.init_start_rng(start_rng, normal_pool_size, start.rng, start.special_type);

        std::vector<BeamState> beam{start}, next;
        next.reserve(std::min(width * 6, 300000));
        paths.reserve(size_t(width) * 16);

        for (int depth = 0; depth < B.n; ++depth) {
            next.clear();
            seen.reset(std::max<size_t>(beam.size() * 6, 1024));
            int tick = 0;
            for (const auto& st : beam) {
                if ((++tick & 63) == 0 && Clock::now() >= deadline) return "timeout";
                expand(st, next);
            }
            if (next.empty()) return pruned ? "search_exhausted" : "unsatisfiable";
            if (int(next.size()) > width) {
                pruned = true;
                std::nth_element(next.begin(), next.begin() + width, next.end(),
                    [](const BeamState& a, const BeamState& b) { return a.score > b.score; });
                next.resize(width);
            }
            for (auto& st : next) {
                st.path = int(paths.size());
                paths.push_back({st.parent, st.chosen});
            }
            beam.swap(next);
            best_depth = depth + 1;
        }
        std::vector<int> rev;
        rev.reserve(B.n);
        for (int p = beam[0].path; p >= 0; p = paths[p].previous) rev.push_back(paths[p].chosen);
        order.assign(rev.rbegin(), rev.rend());
        return "solved";
    }
};
}  // namespace

int main() {
    std::ios::sync_with_stdio(false);
    std::cin.tie(nullptr);

    int count, width, normal_pool_size, variant, engine_mode;
    double seconds;
    uint64_t seed;
    uint32_t s0u, s0l, s1u, s1l;
    if (!(std::cin >> count >> width >> seconds >> seed >> variant >> engine_mode
          >> normal_pool_size >> s0u >> s0l >> s1u >> s1l)
        || count < 1 || count > MaxCards || width < 1 || width > 100000
        || !std::isfinite(seconds) || seconds <= 0 || normal_pool_size < 0) {
        return 2;
    }

    std::vector<Card> cards(count);
    std::array<int, MaxTypes> counts{};
    int special_cnt = 0;
    for (auto& card : cards) {
        if (!(std::cin >> card.type >> card.x >> card.y >> card.layer >> card.meta_type)
            || card.type < 0 || card.type >= MaxTypes) {
            return 2;
        }
        ++counts[card.type];
        if (card.meta_type == 2) ++special_cnt;
    }
    if (special_cnt > MaxSpecial) return 2;
    for (int amount : counts) if (amount % 3) return 2;

    BoardModel model(std::move(cards));
    Rng init_rng{s0u, s0l, s1u, s1l};
    std::vector<int> order;
    const char* status = "timeout";
    uint64_t visited = 0;
    int best_depth = 0;

    if (engine_mode == 0) {
        DynamicDfsSolver solver(model, seconds);
        status = solver.solve(init_rng, normal_pool_size, seed, variant, order);
        visited = solver.total_visited;
        best_depth = solver.best_depth;
    } else {
        DynamicBeamSolver solver(model, width, seconds, seed, variant);
        status = solver.solve(init_rng, normal_pool_size, order);
        visited = solver.visited;
        best_depth = solver.best_depth;
    }

    std::cout << "{\"status\":\"" << status << "\",\"visited\":" << visited
              << ",\"bestDepth\":" << best_depth << ",\"order\":[";
    for (size_t i = 0; i < order.size(); ++i) {
        if (i) std::cout << ',';
        std::cout << order[i];
    }
    std::cout << "]}\n";
    return 0;
}

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace rdna {

// Keep first-use order for demand. Rank hints by frequency, then best router rank.
struct ExpertRoutes {
    std::array<uint32_t, 256> count{}, rank{};
    std::vector<uint32_t> keys;

    void clear() {
        count.fill(0);
        keys.clear();
    }

    void add(uint32_t layer, uint32_t id, uint32_t r) {
        if (!count[id]++) {
            keys.push_back(layer * 256 + id);
            rank[id] = r;
        } else rank[id] = std::min(rank[id], r);
    }

    void prioritize() {
        std::sort(keys.begin(), keys.end(), [&](uint32_t a, uint32_t b) {
            a %= 256;
            b %= 256;
            if (count[a] != count[b]) return count[a] > count[b];
            return rank[a] != rank[b] ? rank[a] < rank[b] : a < b;
        });
    }
};

// Phase D: Cross-layer lookahead predictor + Coding-Agent routing-trajectory replay.
// Pure hint generator: never alters router outputs; only issues high-precision
// speculative prefetch candidates for layers L+1..L+4.
struct RoutePrefetcher {
    static constexpr uint32_t MAX_EXPERTS = 256;
    static constexpr uint32_t TOP_K = 8;

    struct TransitionEntry {
        uint16_t target_eid = 0;
        uint16_t hits = 0;
        uint16_t total = 0;
    };

    uint32_t layers = 0;
    // Online top-1(layer L) -> most frequent co-occurring expert in layer L+1.
    // Indexed by [layer * 256 + e_l_top1].
    std::vector<TransitionEntry> trans;

    // Routing trajectory ring for coding-agent multi-turn replay (384 B/tok at 48 layers).
    struct TokenRoute {
        uint32_t token_id = 0;
        std::vector<std::array<uint8_t, TOP_K>> by_layer;
    };
    std::vector<TokenRoute> prev_turn;
    std::vector<TokenRoute> cur_turn;
    // Map 2-gram (prev_tok, cur_tok) -> index in prev_turn for O(1) span matching after file edits.
    std::unordered_map<uint64_t, uint32_t> bigram_idx;

    void init(uint32_t num_layers) {
        layers = num_layers;
        reset();
    }

    void reset() {
        trans.assign(size_t(layers) * MAX_EXPERTS, TransitionEntry{});
        prev_turn.clear();
        cur_turn.clear();
        bigram_idx.clear();
    }

    void begin_turn() {
        if (!cur_turn.empty()) {
            prev_turn = std::move(cur_turn);
            cur_turn.clear();
            bigram_idx.clear();
            for (uint32_t i = 1; i < prev_turn.size(); ++i) {
                if (prev_turn[i - 1].by_layer.empty() || prev_turn[i].by_layer.empty()) continue;
                uint64_t bg = (uint64_t(prev_turn[i - 1].token_id) << 32) | prev_turn[i].token_id;
                bigram_idx[bg] = i;
            }
        }
    }

    void record_token_layer(uint32_t token_id, uint32_t step_in_turn, uint32_t layer,
                            const std::array<uint8_t, TOP_K> &eids) {
        if (layer >= layers) return;
        if (step_in_turn >= cur_turn.size()) cur_turn.resize(size_t(step_in_turn) + 1);
        auto &route = cur_turn[step_in_turn];
        if (route.by_layer.empty() || route.token_id != token_id) {
            route.token_id = token_id;
            route.by_layer.assign(layers, {});
        }
        route.by_layer[layer] = eids;

        // Update online cross-layer Markov predictor: layer-1 top1 -> layer top1.
        if (layer > 0) {
            uint8_t prev_top1 = route.by_layer[layer - 1][0];
            uint8_t cur_top1 = eids[0];
            auto &e = trans[size_t(layer - 1) * MAX_EXPERTS + prev_top1];
            if (e.total == 0) {
                e.target_eid = cur_top1;
                e.hits = 1;
                e.total = 1;
            } else {
                if (e.total >= 64) {
                    e.hits >>= 1;
                    e.total >>= 1;
                }
                ++e.total;
                if (e.target_eid == cur_top1) {
                    ++e.hits;
                } else if (e.hits == 0) {
                    e.target_eid = cur_top1;
                    e.hits = 1;
                }
            }
        }
    }

    // Return high-precision prefetch candidate keys (layer * 256 + eid) for future layers.
    void predict(uint32_t prev_tok, uint32_t cur_tok, uint32_t layer, uint8_t cur_top1,
                 std::vector<uint32_t> &out_keys, float min_precision = 0.80f, uint32_t max_hints = 4) const {
        out_keys.clear();
        if (layer >= layers || layer + 1 >= layers) return;

        // 1. Trajectory replay: if (prev_tok, cur_tok) matches a prior turn span, replay L+1..L+2.
        if (!bigram_idx.empty()) {
            uint64_t bg = (uint64_t(prev_tok) << 32) | cur_tok;
            auto it = bigram_idx.find(bg);
            if (it != bigram_idx.end()) {
                const auto &tr = prev_turn[it->second];
                for (uint32_t dl = 1; dl <= 2 && layer + dl < layers && out_keys.size() < max_hints; ++dl) {
                    for (uint32_t r = 0; r < TOP_K && out_keys.size() < max_hints; ++r) {
                        out_keys.push_back((layer + dl) * 256u + tr.by_layer[layer + dl][r]);
                    }
                }
                if (!out_keys.empty()) return;
            }
        }

        // 2. Online cross-layer predictor gated by precision >= min_precision (and >= 4 observations).
        const auto &e = trans[size_t(layer) * MAX_EXPERTS + cur_top1];
        if (e.total >= 4 && float(e.hits) >= min_precision * float(e.total)) {
            out_keys.push_back((layer + 1) * 256u + e.target_eid);
        }
    }
};

} // namespace rdna

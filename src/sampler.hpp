#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace rdna {

struct SamplingParams {
    float temperature = 1;
    uint32_t top_k = 0;
    float top_p = 1, min_p = 0, repeat_penalty = 1;
    float presence_penalty = 0, frequency_penalty = 0;
    size_t repeat_last_n = 64;
    uint64_t seed = 0;
    std::vector<std::string> stop_strings;
    std::vector<uint32_t> stop_token_ids;

    template <class RNG>
    uint32_t sample(std::span<const float> logits, std::span<const uint32_t> recent, RNG &rng,
                    uint32_t draft = UINT32_MAX) const {
        if (logits.empty() || logits.size() > UINT32_MAX) throw std::invalid_argument("Invalid logits count");
        if (temperature <= 0)
            return uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (!std::isfinite(temperature) || !(repeat_penalty > 0) || !std::isfinite(repeat_penalty) ||
            !std::isfinite(presence_penalty) || !std::isfinite(frequency_penalty) ||
            !(top_p >= 0 && top_p <= 1 && min_p >= 0 && min_p <= 1))
            throw std::invalid_argument("Invalid sampling parameters");

        struct Candidate {
            uint32_t id;
            double score;
        };
        std::vector<Candidate> pool;
        pool.reserve(logits.size());
        for (size_t i = 0; i < logits.size(); ++i) pool.push_back({uint32_t(i), logits[i]});
        if ((repeat_penalty != 1 || presence_penalty != 0 || frequency_penalty != 0) && repeat_last_n > 0) {
            std::unordered_map<uint32_t, uint32_t> counts;
            for (auto id : recent.last(std::min(repeat_last_n, recent.size()))) {
                if (id < pool.size()) ++counts[id];
            }
            for (auto [id, count] : counts) {
                auto &s = pool[id].score;
                if (repeat_penalty != 1) s = s < 0 ? s * repeat_penalty : s / repeat_penalty;
                if (frequency_penalty != 0) s -= double(count) * frequency_penalty;
                if (presence_penalty != 0) s -= presence_penalty;
            }
        }
        auto higher = [](Candidate a, Candidate b) {
            return a.score == b.score ? a.id < b.id : a.score > b.score;
        };
        for (auto &c : pool)
            if (std::isnan(c.score)) throw std::invalid_argument("NaN logit");
        if (top_k && top_k < pool.size()) {
            std::partial_sort(pool.begin(), pool.begin() + top_k, pool.end(), higher);
            pool.resize(top_k);
        } else if (top_p < 1) {
            std::sort(pool.begin(), pool.end(), higher);
        }
        double best = std::max_element(pool.begin(), pool.end(), [](Candidate a, Candidate b) {
                          return a.score < b.score;
                      })->score;
        if (!std::isfinite(best)) throw std::invalid_argument("No finite maximum");
        double total = 0;
        for (auto &c : pool) {
            c.score = std::exp((c.score - best) / temperature);
            total += c.score;
        }
        if (top_p < 1) {
            double sum = 0;
            size_t n = 0;
            do {
                sum += pool[n++].score;
            } while (n < pool.size() && sum < total * top_p);
            pool.resize(n);
        }
        // Scores are relative to the most likely token, whose weight is one.
        total = 0;
        for (auto &c : pool)
            if (c.score >= min_p) total += c.score;
        double draw = std::uniform_real_distribution<double>(0, total)(rng);
        // Put the point mass first. On rejection the remaining draw is
        // uniform on [0, total - draft_weight), so no second RNG call is needed.
        if (draft != UINT32_MAX) {
            for (auto &c : pool) {
                if (c.id != draft || c.score < min_p) continue;
                if (draw < c.score) return draft;
                draw -= c.score;
                c.score = 0;
                break;
            }
        }
        uint32_t last = 0;
        for (auto &c : pool) {
            if (c.score < min_p || c.score == 0) continue;
            last = c.id;
            if ((draw -= c.score) < 0) break;
        }
        return last;
    }
};

} // namespace rdna

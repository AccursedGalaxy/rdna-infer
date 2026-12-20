#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <span>
#include <vector>

namespace rdna {

class NgramDrafter {
    using Tokens = std::span<const uint32_t>;
    static constexpr uint32_t shortest = 3, longest = 8;
    uint32_t max_k_, indexed_ = 0;
    size_t slots_ = 0;
    std::vector<uint32_t> ends_;
    float acceptance_ = 0.5f;
    uint32_t cooldown_ = 0;

    // One open-addressed table per length. Zero is empty, other entries
    // point one past a match. Compare tokens on every hash collision.
    uint32_t &slot(Tokens ids, uint32_t end, uint32_t n, uint64_t hash) {
        size_t i = (hash ^ (hash >> 32)) & (slots_ - 1);
        auto *table = ends_.data() + (n - shortest) * slots_;
        while (table[i] && !std::equal(ids.begin() + end - n, ids.begin() + end,
                                       ids.begin() + table[i] - n))
            i = (i + 1) & (slots_ - 1);
        return table[i];
    }

    static uint64_t extend(uint64_t hash, uint32_t id) {
        return (hash ^ id) * 0x9e3779b97f4a7c15ull;
    }

public:
    explicit NgramDrafter(uint32_t max_k = 8) : max_k_(max_k) {}

    void reset() {
        std::fill(ends_.begin(), ends_.end(), 0);
        indexed_ = 0;
        acceptance_ = 0.5f;
        cooldown_ = 0;
    }

    // Call after restoring a branch, even if its length is unchanged.
    void truncate(Tokens prefix) {
        reset();
        update(prefix);
    }

private:
    void update(Tokens ids) {
        if (!max_k_) return;
        if (slots_ < 2 * ids.size()) reserve(ids.size());
        if (ids.size() <= indexed_) reset();
        // Exclude the live suffix, which has no following token yet.
        while (indexed_ + 1 < ids.size()) {
            ++indexed_;
            uint64_t hash = 0;
            for (uint32_t n = 1; n <= std::min(indexed_, longest); ++n) {
                hash = extend(hash, ids[indexed_ - n]);
                if (n >= shortest) slot(ids, indexed_, n, hash) = indexed_;
            }
        }
    }

    void reserve(size_t capacity) {
        slots_ = std::bit_ceil(capacity * 2);
        ends_.assign((longest - shortest + 1) * slots_, 0);
        indexed_ = 0;
    }

public:
    uint32_t min_n() const {
        return acceptance_ < 0.35f ? 5 : acceptance_ < 0.55f ? 4 : 3;
    }

    uint32_t k() const {
        if (acceptance_ < 0.35f) return std::min(max_k_, 2u);
        if (acceptance_ < 0.65f)
            return std::min(max_k_, acceptance_ < 0.45f ? 3u : acceptance_ < 0.55f ? 4u : 5u);
        if (max_k_ <= 6) return max_k_;
        const float ramp = std::min(1.0f, (acceptance_ - 0.65f) / 0.15f);
        return 6 + uint32_t((max_k_ - 6) * ramp + 0.5f);
    }

    void observe(uint32_t accepted, uint32_t drafted) {
        if (!drafted) return;
        acceptance_ += 0.25f * (float(accepted) / drafted - acceptance_);
        cooldown_ = acceptance_ < 0.30f ? 4 : 0;
    }

    Tokens propose(Tokens ids, uint32_t remaining, uint32_t max_context, uint32_t min_match = shortest) {
        if (!max_k_ || !remaining || ids.size() + 1 >= max_context) return {};
        if (cooldown_) {
            --cooldown_;
            return {};
        }
        if (slots_ < 2ull * max_context) reserve(max_context);
        update(ids);
        uint64_t hashes[longest + 1]{};
        const uint32_t length = ids.size();
        const uint32_t top = std::min(length, longest);
        for (uint32_t n = 1; n <= top; ++n)
            hashes[n] = extend(hashes[n - 1], ids[length - n]);
        for (uint32_t n = top; n >= std::max(min_n(), min_match); --n) {
            if (auto end = slot(ids, length, n, hashes[n])) {
                const uint32_t budget = n == longest ? k() : std::min(k(), n);
                return ids.subspan(end, std::min({budget, remaining, max_context - 1 - length, length - end}));
            }
        }
        return {};
    }
};

} // namespace rdna

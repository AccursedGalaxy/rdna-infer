#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>

namespace rdna::expert_cache {

constexpr uint32_t link_stride = 1 + 3 * 256;

// Prefill orders (expert << 8 | local slot) tags from oldest to newest.
// Decode indexes by expert and stores (prev, next, global key) per slot.
inline void to_links(uint32_t *table, uint32_t *links, uint32_t layer, uint32_t count) {
    std::array<uint32_t, 256> order{};
    std::copy_n(table, count, order.begin());
    std::fill_n(table, 256, UINT32_MAX);
    links[0] = order[0] & 255;
    for (uint32_t i = 0; i < count; ++i) {
        const auto slot = order[i] & 255, id = order[i] >> 8;
        if (slot >= count || id > 256) throw std::runtime_error("Invalid expert tag");
        links[3 * slot + 1] = order[(i + count - 1) % count] & 255;
        links[3 * slot + 2] = order[(i + 1) % count] & 255;
        links[3 * slot + 3] = id == 256 ? UINT32_MAX : layer * 256 + id;
        if (id < 256) table[id] = slot;
    }
}

inline void to_tags(uint32_t *table, const uint32_t *links, uint32_t count) {
    auto slot = links[0];
    for (uint32_t i = 0; i < count; ++i) {
        if (slot >= count) throw std::runtime_error("Invalid LRU slot");
        auto key = links[3 * slot + 3];
        table[i] = ((key == UINT32_MAX ? 256 : key % 256) << 8) | slot;
        slot = links[3 * slot + 2];
    }
}

} // namespace rdna::expert_cache

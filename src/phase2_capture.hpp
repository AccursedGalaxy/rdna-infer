#pragma once

#include "engine.hpp"

#include <cstring>

namespace rdna {

// Aligned Phase 2 captures include the seed token in each KV plane.
inline StateSnapshot decode_checkpoint(const std::filesystem::path &dir, std::span<const uint32_t> prompt) {
    if (prompt.empty() || prompt.size() % 4 || prompt.size() > 262144)
        throw std::invalid_argument("Expected a complete four-token index group");
    StateSnapshot snap{uint32_t(prompt.size()), {prompt.begin(), prompt.end()}, {}};
    constexpr size_t recurrent = 32 * 128 * 128;
    constexpr size_t fixed = 9 * 8192 + 30 * (3 * 8192 + recurrent);
    const size_t pooled = prompt.size() / 4 * 128 * 4, plane = prompt.size() * 272;
    snap.state.resize(fixed * 4 + 10 * pooled + 40 * plane);
    auto *dst = snap.state.data();
    auto read = [&](std::string key, size_t bytes, size_t offset = 0) {
        std::ifstream in(dir / (key + ".bin"), std::ios::binary);
        if (!in.seekg(offset).read(reinterpret_cast<char *>(dst), bytes))
            throw std::runtime_error("Missing or short capture tensor " + key);
        dst += bytes;
    };
    read("conv_state_at-1", 9 * 8192 * 4);
    for (int l = 0; l < 40; ++l) {
        if (l % 4 == 3) continue;
        auto suffix = "-" + std::to_string(l);
        read("conv_state_at" + suffix + (l == 1 ? ".2" : ""), 3 * 8192 * 4);
        auto *state = dst;
        read("state_predelta" + suffix, recurrent * 4);
        for (size_t i = 0; i < recurrent; i += 32) {
            uint32_t raw[32], packed[32];
            std::memcpy(raw, state + i * 4, sizeof raw);
            for (size_t j = 0; j < 32; ++j) packed[4 * (j % 8) + j / 8] = raw[j];
            std::memcpy(state + i * 4, packed, sizeof packed);
        }
    }
    for (int l = 3; l < 40; l += 4) read("indexer_k-" + std::to_string(l), pooled);
    for (int l = 3; l < 40; l += 4)
        for (auto key : {"cache_k-", "cache_v-"})
            for (size_t h = 0; h < 2; ++h) read(key + std::to_string(l), plane, h * (plane + 272));
    return snap;
}

} // namespace rdna

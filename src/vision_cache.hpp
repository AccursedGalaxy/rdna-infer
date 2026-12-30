#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <span>
#include <vector>

namespace rdna {

struct ImageSpan {
    uint32_t token_offset = 0; // Start index in the flattened prompt token array.
    uint32_t n_tokens = 0;     // Number of merged visual tokens (grid_w * grid_h).
    uint32_t grid_w = 0;
    uint32_t grid_h = 0;
    std::array<uint8_t, 32> key_hash{};
    const float *embeddings = nullptr; // [n_tokens * embd] when encoded; null before encoding.
};

struct MRopePos {
    uint32_t t = 0, h = 0, w = 0;
};

// Compute Qwen3-VL / Qwen3.5 / Qwen4 3D M-RoPE (t, h, w) coordinates for a prompt.
// Text tokens get (p, p, p); image tokens in an (nx, ny) grid starting at p0 get
// (p0, p0 + i / nx, p0 + i % nx), and subsequent text resumes at p0 + max(nx, ny).
inline std::vector<MRopePos> compute_mrope_positions(size_t total_tokens, std::span<const ImageSpan> images,
                                                     uint32_t *next_pos_out = nullptr) {
    std::vector<MRopePos> out(total_tokens);
    size_t img_idx = 0;
    uint32_t pos = 0;
    for (size_t i = 0; i < total_tokens;) {
        if (img_idx < images.size() && images[img_idx].token_offset == i) {
            const auto &img = images[img_idx++];
            const uint32_t nx = img.grid_w ? img.grid_w : 1u;
            const uint32_t ny = img.grid_h ? img.grid_h : 1u;
            for (uint32_t k = 0; k < img.n_tokens && i + k < total_tokens; ++k) {
                out[i + k] = {pos, pos + (k / nx), pos + (k % nx)};
            }
            i += img.n_tokens;
            pos += std::max(nx, ny);
        } else {
            out[i] = {pos, pos, pos};
            ++i;
            ++pos;
        }
    }
    if (next_pos_out) *next_pos_out = pos;
    return out;
}

// Host-RAM LRU cache for encoded visual embeddings so multi-turn chats skip re-running ViT.
class VisionEmbeddingCache {
public:
    struct Entry {
        std::array<uint8_t, 32> key{};
        uint32_t grid_w = 0, grid_h = 0, n_tokens = 0, embd = 0;
        std::vector<float> data;
        size_t bytes() const { return sizeof(*this) + data.capacity() * sizeof(float); }
    };

    explicit VisionEmbeddingCache(size_t max_bytes = size_t{256} << 20) : limit_(max_bytes) {}

    size_t size() const { return entries_.size(); }
    size_t byte_size() const { return used_; }

    const Entry *find(const std::array<uint8_t, 32> &key) {
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->key == key) {
                entries_.splice(entries_.begin(), entries_, it);
                return &(*it);
            }
        }
        return nullptr;
    }

    const Entry *put(Entry entry) {
        const size_t b = entry.bytes();
        if (!limit_ || b > limit_) return nullptr;
        for (auto it = entries_.begin(); it != entries_.end(); ++it) {
            if (it->key == entry.key) {
                used_ -= it->bytes();
                entries_.erase(it);
                break;
            }
        }
        while (!entries_.empty() && used_ + b > limit_) {
            used_ -= entries_.back().bytes();
            entries_.pop_back();
        }
        entries_.push_front(std::move(entry));
        used_ += entries_.front().bytes();
        return &entries_.front();
    }

private:
    std::list<Entry> entries_;
    size_t limit_, used_ = 0;
};

} // namespace rdna

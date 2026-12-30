#pragma once

#include "image.hpp"
#include "manifest.hpp"
#include "vision_cache.hpp"

#include <functional>
#include <memory>
#include <span>

namespace rdna {

enum class DraftMode { ngram, mtp, hybrid };

struct EngineConfig {
    std::filesystem::path model_dir;
    uint32_t max_context = 32768, prefill_chunk = 512, vram_reserve_mb = 2048;
    bool validation = false;
    bool stable_prefill = true;
    uint32_t spec_max_k = 8;
    std::filesystem::path mtp_dir{};
    bool mtp_ngram = false;
};

struct EngineStats {
    uint64_t prefill_tokens = 0, decode_tokens = 0;
    double prefill_ms = 0, decode_ms = 0;
    uint32_t cached_prefix_tokens = 0;
    uint64_t free_vram_bytes = 0;
    uint32_t cache_slots = 0;
    uint64_t lru_hits = 0, lru_misses = 0;
    uint64_t spec_steps = 0, spec_drafted = 0, spec_accepted = 0;
    double mtp_ms = 0;
    uint64_t l2_hits = 0, l3_reads = 0, expert_read_bytes = 0, expert_dma_bytes = 0;
    uint64_t predicted[2]{}, useful[2]{};
    double nvme_wait_ms = 0;
};

struct StateSnapshot {
    uint32_t pos = 0;
    std::vector<uint32_t> token_history;
    // Engine-private recurrent state, key rings, pooled keys and live KV planes.
    std::vector<std::byte> state;
    // Multimodal metadata for prefix-cache matching and M-RoPE position continuity.
    std::vector<ImageSpan> images{};
    int32_t mrope_delta = 0;

    size_t byte_size() const {
        return sizeof(*this) + token_history.capacity() * sizeof(uint32_t) + state.capacity() +
               images.capacity() * sizeof(ImageSpan);
    }
};

class Engine {
public:
    using CheckCancel = std::function<void()>;
    virtual ~Engine() = default;
    virtual const ModelManifest &manifest() const = 0;
    virtual uint32_t max_context() const = 0;
    virtual uint32_t current_pos() const = 0;

    // Logits remain valid until the next state-changing operation.
    virtual std::span<const float> prefill(std::span<const uint32_t> full_tokens, uint32_t start_pos,
                                           const CheckCancel &check = {}) = 0;
    virtual std::span<const float> prefill_multimodal(std::span<const uint32_t> full_tokens,
                                                      std::span<const ImageSpan> images, uint32_t start_pos,
                                                      const CheckCancel &check = {}) {
        if (images.empty()) return prefill(full_tokens, start_pos, check);
        throw std::runtime_error("Loaded engine does not support multimodal image inputs");
    }
    virtual bool supports_vision() const { return false; }
    virtual std::vector<float> encode_image(const PreparedImage &) {
        throw std::runtime_error("Loaded engine does not support vision encoding");
    }
    virtual std::span<const float> decode(std::span<const uint32_t> full_tokens) = 0;
    virtual bool supports_spec_verify() const { return false; }
    virtual DraftMode draft_mode() const { return DraftMode::ngram; }
    virtual std::span<const uint32_t> draft_mtp(uint32_t, uint32_t) { return {}; }
    // Verify one pending token and its draft. Commit the pending token plus the accepted prefix.
    virtual std::span<const float> verify_draft(std::span<const uint32_t>, uint32_t) { return {}; }
    virtual void commit_verified(uint32_t) {}
    // Lowest vocabulary ID at the maximum of the current logits.
    virtual uint32_t greedy_token() const = 0;
    virtual size_t snapshot_bytes(uint32_t pos) const = 0;
    virtual StateSnapshot snapshot() const = 0;
    virtual void restore(const StateSnapshot &snap) = 0;
    virtual void reset() = 0;
    virtual EngineStats stats() const = 0;
    virtual uint32_t validation_errors() const = 0;
};

std::unique_ptr<Engine> create_engine(const ModelManifest &manifest, const EngineConfig &cfg);

} // namespace rdna

#pragma once

#include "engine.hpp"

namespace rdna {

class VkEngine final : public Engine {
public:
    VkEngine(const ModelManifest &manifest, const EngineConfig &cfg);
    ~VkEngine() override;
    const ModelManifest &manifest() const override;
    uint32_t max_context() const override;
    uint32_t current_pos() const override;
    std::span<const float> prefill(std::span<const uint32_t> full_tokens, uint32_t start_pos,
                                   const CheckCancel &check = {}) override;
    std::span<const float> prefill_multimodal(std::span<const uint32_t> full_tokens,
                                              std::span<const ImageSpan> images, uint32_t start_pos,
                                              const CheckCancel &check = {}) override;
    bool supports_vision() const override;
    std::vector<float> encode_image(const PreparedImage &img) override;
    std::span<const float> decode(std::span<const uint32_t> full_tokens) override;
    bool supports_spec_verify() const override;
    std::span<const float> verify_draft(std::span<const uint32_t> full_tokens, uint32_t draft_count) override;
    void commit_verified(uint32_t accepted_count) override;
    uint32_t greedy_token() const override;
    size_t snapshot_bytes(uint32_t pos) const override;
    StateSnapshot snapshot() const override;
    void restore(const StateSnapshot &snap) override;
    void reset() override;
    EngineStats stats() const override;
    uint32_t validation_errors() const override;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace rdna

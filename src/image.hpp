#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace rdna {

struct ImageRGB {
    uint32_t width = 0, height = 0;
    std::vector<uint8_t> rgb; // Row-major RGB8: width * height * 3 bytes.
};

struct ImageSize {
    uint32_t width = 0, height = 0;
};

struct VisionPreprocConfig {
    uint32_t patch_size = 16;
    uint32_t spatial_merge = 2;
    uint64_t min_pixels = 65536;
    uint64_t max_pixels = 1048576;
    std::array<float, 3> mean = {0.5f, 0.5f, 0.5f};
    std::array<float, 3> std = {0.5f, 0.5f, 0.5f};
};

struct PreparedImage {
    uint32_t width = 0, height = 0;
    uint32_t grid_w = 0, grid_h = 0;   // Merged visual token grid (width / (patch*merge), height / (patch*merge)).
    uint32_t n_patches = 0;            // Raw patch count = 4 * grid_w * grid_h.
    uint32_t n_tokens = 0;             // Merged LLM visual tokens = grid_w * grid_h.
    std::array<uint8_t, 32> key_hash{}; // Content + budget key for embedding & prefix caching.
    // Contiguous [n_patches, 3 * patch_size * patch_size] normalized FP32 patches in (ty, tx, dy, dx) order.
    std::vector<float> patches;
};

// Decode base64 (ignoring ASCII whitespace). Throws std::invalid_argument on malformed input.
std::vector<uint8_t> decode_base64(std::string_view encoded);

// Parse "data:image/<fmt>;base64,<payload>" and return raw image bytes.
std::vector<uint8_t> decode_image_data_uri(std::string_view uri);

// Decode PNG, JPEG, or WebP from raw bytes or file path into RGB8.
ImageRGB decode_image_bytes(std::span<const uint8_t> bytes);
ImageRGB decode_image_file(const std::filesystem::path &path);

// Qwen3-VL / Qwen3.5 / Qwen4 dynamic aspect-preserving resize target (multiple of patch_size * spatial_merge).
ImageSize smart_resize_qwen(uint32_t width, uint32_t height, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels);

// Map OpenAI detail ("low", "auto", "high") onto pixel budgets.
VisionPreprocConfig vision_budget(const VisionPreprocConfig &base, std::string_view detail);

// Separable bicubic RGB8 resize (Catmull-Rom, a = -0.5).
ImageRGB resize_bicubic(const ImageRGB &src, uint32_t dst_w, uint32_t dst_h);

// Compute SHA-256 digest of arbitrary bytes.
std::array<uint8_t, 32> sha256_bytes(std::span<const uint8_t> data);

// Full preprocess: smart_resize -> bicubic -> normalize -> 2x2 merge-ordered patches + cache key.
PreparedImage prepare_qwen_image(const ImageRGB &src, std::span<const uint8_t> raw_bytes,
                                 const VisionPreprocConfig &cfg);

} // namespace rdna

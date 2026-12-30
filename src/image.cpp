#include "image.hpp"

#include <algorithm>
#include <cmath>
#include <csetjmp>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>

#include <jpeglib.h>
#include <png.h>
#ifdef RDNA_HAVE_WEBP
#include <webp/decode.h>
#endif

namespace rdna {
namespace {

constexpr uint32_t max_image_dim = 16384;
constexpr uint64_t max_image_pixels = 64ull << 20;

int b64_val(unsigned char c) {
    if (c >= 'A' && c <= 'Z') return c - 'A';
    if (c >= 'a' && c <= 'z') return c - 'a' + 26;
    if (c >= '0' && c <= '9') return c - '0' + 52;
    if (c == '+') return 62;
    if (c == '/') return 63;
    return -1;
}

uint32_t rotr32(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

ImageRGB decode_png(std::span<const uint8_t> bytes) {
    png_image img{};
    img.version = PNG_IMAGE_VERSION;
    if (!png_image_begin_read_from_memory(&img, bytes.data(), bytes.size()))
        throw std::invalid_argument(std::string("Invalid PNG image: ") + img.message);
    if (!img.width || !img.height || img.width > max_image_dim || img.height > max_image_dim ||
        uint64_t(img.width) * img.height > max_image_pixels) {
        png_image_free(&img);
        throw std::invalid_argument("PNG dimensions out of bounds");
    }
    img.format = PNG_FORMAT_RGB;
    ImageRGB out{img.width, img.height, std::vector<uint8_t>(size_t(img.width) * img.height * 3)};
    if (!png_image_finish_read(&img, nullptr, out.rgb.data(), 0, nullptr)) {
        std::string msg = img.message;
        png_image_free(&img);
        throw std::invalid_argument("Failed decoding PNG: " + msg);
    }
    return out;
}

struct JpegErr {
    jpeg_error_mgr pub;
    jmp_buf env;
    char msg[JMSG_LENGTH_MAX];
};

void jpeg_err_exit(j_common_ptr cinfo) {
    auto *err = reinterpret_cast<JpegErr *>(cinfo->err);
    (*cinfo->err->format_message)(cinfo, err->msg);
    longjmp(err->env, 1);
}

ImageRGB decode_jpeg(std::span<const uint8_t> bytes) {
    jpeg_decompress_struct cinfo{};
    JpegErr jerr{};
    cinfo.err = jpeg_std_error(&jerr.pub);
    jerr.pub.error_exit = jpeg_err_exit;
    if (setjmp(jerr.env)) {
        jpeg_destroy_decompress(&cinfo);
        throw std::invalid_argument(std::string("Invalid JPEG image: ") + jerr.msg);
    }
    jpeg_create_decompress(&cinfo);
    jpeg_mem_src(&cinfo, bytes.data(), static_cast<unsigned long>(bytes.size()));
    jpeg_read_header(&cinfo, TRUE);
    cinfo.out_color_space = JCS_RGB;
    jpeg_start_decompress(&cinfo);
    if (!cinfo.output_width || !cinfo.output_height || cinfo.output_width > max_image_dim ||
        cinfo.output_height > max_image_dim ||
        uint64_t(cinfo.output_width) * cinfo.output_height > max_image_pixels || cinfo.output_components != 3) {
        jpeg_destroy_decompress(&cinfo);
        throw std::invalid_argument("JPEG dimensions or channels unsupported");
    }
    ImageRGB out{cinfo.output_width, cinfo.output_height,
                 std::vector<uint8_t>(size_t(cinfo.output_width) * cinfo.output_height * 3)};
    const size_t stride = size_t(out.width) * 3;
    while (cinfo.output_scanline < cinfo.output_height) {
        JSAMPROW row = out.rgb.data() + size_t(cinfo.output_scanline) * stride;
        jpeg_read_scanlines(&cinfo, &row, 1);
    }
    jpeg_finish_decompress(&cinfo);
    jpeg_destroy_decompress(&cinfo);
    return out;
}

#ifdef RDNA_HAVE_WEBP
ImageRGB decode_webp(std::span<const uint8_t> bytes) {
    int w = 0, h = 0;
    if (!WebPGetInfo(bytes.data(), bytes.size(), &w, &h) || w <= 0 || h <= 0 ||
        uint32_t(w) > max_image_dim || uint32_t(h) > max_image_dim ||
        uint64_t(w) * uint64_t(h) > max_image_pixels)
        throw std::invalid_argument("Invalid WebP image");
    ImageRGB out{uint32_t(w), uint32_t(h), std::vector<uint8_t>(size_t(w) * size_t(h) * 3)};
    if (!WebPDecodeRGBInto(bytes.data(), bytes.size(), out.rgb.data(), out.rgb.size(), w * 3))
        throw std::invalid_argument("Failed decoding WebP image");
    return out;
}
#endif

float cubic_weight(float x) {
    x = std::abs(x);
    constexpr float a = -0.5f;
    if (x <= 1.0f) return ((a + 2.0f) * x - (a + 3.0f)) * x * x + 1.0f;
    if (x < 2.0f) return ((a * x - 5.0f * a) * x + 8.0f * a) * x - 4.0f * a;
    return 0.0f;
}

} // namespace

std::vector<uint8_t> decode_base64(std::string_view encoded) {
    std::vector<uint8_t> out;
    out.reserve((encoded.size() * 3) / 4);
    uint32_t buf = 0;
    int bits = 0;
    int pad = 0;
    for (unsigned char c : encoded) {
        if (c == ' ' || c == '\t' || c == '\r' || c == '\n') continue;
        if (c == '=') {
            ++pad;
            if (pad > 2) throw std::invalid_argument("Invalid base64 padding");
            continue;
        }
        if (pad) throw std::invalid_argument("Trailing characters after base64 padding");
        int v = b64_val(c);
        if (v < 0) throw std::invalid_argument("Invalid base64 character");
        buf = (buf << 6) | uint32_t(v);
        bits += 6;
        if (bits >= 8) {
            bits -= 8;
            out.push_back(uint8_t((buf >> bits) & 0xffu));
        }
    }
    if ((bits == 6) || (pad && (bits + pad * 2) % 8 != 0))
        throw std::invalid_argument("Truncated base64 input");
    return out;
}

std::vector<uint8_t> decode_image_data_uri(std::string_view uri) {
    if (!uri.starts_with("data:")) throw std::invalid_argument("Image URL must be a base64 data URI");
    auto comma = uri.find(',');
    if (comma == uri.npos) throw std::invalid_argument("Malformed image data URI");
    auto meta = uri.substr(5, comma - 5);
    if (!meta.starts_with("image/") || !meta.ends_with(";base64"))
        throw std::invalid_argument("Image data URI must be data:image/<type>;base64,...");
    return decode_base64(uri.substr(comma + 1));
}

ImageRGB decode_image_bytes(std::span<const uint8_t> bytes) {
    if (bytes.size() < 8) throw std::invalid_argument("Image payload too small");
    if (bytes[0] == 0x89 && bytes[1] == 'P' && bytes[2] == 'N' && bytes[3] == 'G')
        return decode_png(bytes);
    if (bytes[0] == 0xff && bytes[1] == 0xd8 && bytes[2] == 0xff)
        return decode_jpeg(bytes);
    if (bytes.size() >= 12 && std::memcmp(bytes.data(), "RIFF", 4) == 0 &&
        std::memcmp(bytes.data() + 8, "WEBP", 4) == 0) {
#ifdef RDNA_HAVE_WEBP
        return decode_webp(bytes);
#else
        throw std::invalid_argument("WebP support not enabled in this build");
#endif
    }
    throw std::invalid_argument("Unsupported image format (expected PNG, JPEG, or WebP)");
}

ImageRGB decode_image_file(const std::filesystem::path &path) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    if (!in) throw std::runtime_error("Cannot open image file: " + path.string());
    auto size = in.tellg();
    if (size <= 0 || size > (64ll << 20)) throw std::invalid_argument("Image file size out of range");
    std::vector<uint8_t> bytes(static_cast<size_t>(size));
    in.seekg(0);
    if (!in.read(reinterpret_cast<char *>(bytes.data()), size))
        throw std::runtime_error("Failed reading image file: " + path.string());
    return decode_image_bytes(bytes);
}

ImageSize smart_resize_qwen(uint32_t width, uint32_t height, uint32_t factor, uint64_t min_pixels, uint64_t max_pixels) {
    if (!width || !height || !factor || !min_pixels || max_pixels < min_pixels)
        throw std::invalid_argument("Invalid smart_resize parameters");
    const double h = double(height), w = double(width), f = double(factor);
    int64_t h_bar = static_cast<int64_t>(std::nearbyint(h / f)) * factor;
    int64_t w_bar = static_cast<int64_t>(std::nearbyint(w / f)) * factor;
    if (h_bar * w_bar > int64_t(max_pixels)) {
        const double beta = std::sqrt((h * w) / double(max_pixels));
        h_bar = static_cast<int64_t>(std::floor(h / beta / f)) * factor;
        w_bar = static_cast<int64_t>(std::floor(w / beta / f)) * factor;
    } else if (h_bar * w_bar < int64_t(min_pixels)) {
        const double beta = std::sqrt(double(min_pixels) / (h * w));
        h_bar = static_cast<int64_t>(std::ceil(h * beta / f)) * factor;
        w_bar = static_cast<int64_t>(std::ceil(w * beta / f)) * factor;
    }
    return {uint32_t(std::max<int64_t>(factor, w_bar)), uint32_t(std::max<int64_t>(factor, h_bar))};
}

VisionPreprocConfig vision_budget(const VisionPreprocConfig &base, std::string_view detail) {
    VisionPreprocConfig out = base;
    const uint64_t px_per_tok = uint64_t(base.patch_size) * base.spatial_merge * base.patch_size * base.spatial_merge;
    if (detail == "low") {
        out.min_pixels = 64 * px_per_tok;
        out.max_pixels = 256 * px_per_tok;
    } else if (detail == "high") {
        out.min_pixels = std::max(base.min_pixels, 1024 * px_per_tok);
        out.max_pixels = std::min(base.max_pixels, 2048 * px_per_tok);
        if (out.min_pixels > out.max_pixels) out.min_pixels = out.max_pixels;
    } else if (detail.empty() || detail == "auto") {
        out.min_pixels = std::max(base.min_pixels, 256 * px_per_tok);
        out.max_pixels = std::min(base.max_pixels, 1024 * px_per_tok);
        if (out.min_pixels > out.max_pixels) out.min_pixels = out.max_pixels;
    } else {
        throw std::invalid_argument("Unsupported image detail level: " + std::string(detail));
    }
    return out;
}

ImageRGB resize_bicubic(const ImageRGB &src, uint32_t dst_w, uint32_t dst_h) {
    if (!src.width || !src.height || src.rgb.size() != size_t(src.width) * src.height * 3)
        throw std::invalid_argument("Invalid source image");
    if (src.width == dst_w && src.height == dst_h) return src;

    // Horizontal pass into FP32 intermediate [src.height, dst_w, 3].
    std::vector<float> tmp(size_t(src.height) * dst_w * 3, 0.0f);
    const float sx = float(src.width) / float(dst_w);
    const float sy = float(src.height) / float(dst_h);
    const float kx = std::max(1.0f, sx);
    const float ky = std::max(1.0f, sy);
    const int rx = static_cast<int>(std::ceil(2.0f * kx));
    const int ry = static_cast<int>(std::ceil(2.0f * ky));

    std::vector<float> weights(size_t(2 * std::max(rx, ry) + 2));
    for (uint32_t x = 0; x < dst_w; ++x) {
        const float center = (float(x) + 0.5f) * sx - 0.5f;
        const int left = static_cast<int>(std::floor(center)) - rx + 1;
        const int right = static_cast<int>(std::floor(center)) + rx;
        float wsum = 0.0f;
        int n = 0;
        for (int ix = left; ix <= right; ++ix) {
            float w = cubic_weight((center - float(ix)) / kx);
            weights[size_t(n++)] = w;
            wsum += w;
        }
        const float inv = wsum != 0.0f ? 1.0f / wsum : 0.0f;
        for (uint32_t y = 0; y < src.height; ++y) {
            float r = 0, g = 0, b = 0;
            const uint8_t *row = src.rgb.data() + size_t(y) * src.width * 3;
            for (int i = 0; i < n; ++i) {
                int clamped = std::clamp(left + i, 0, int(src.width) - 1);
                float w = weights[size_t(i)] * inv;
                r += w * float(row[clamped * 3 + 0]);
                g += w * float(row[clamped * 3 + 1]);
                b += w * float(row[clamped * 3 + 2]);
            }
            float *out = tmp.data() + (size_t(y) * dst_w + x) * 3;
            out[0] = r;
            out[1] = g;
            out[2] = b;
        }
    }

    ImageRGB dst{dst_w, dst_h, std::vector<uint8_t>(size_t(dst_w) * dst_h * 3)};
    for (uint32_t y = 0; y < dst_h; ++y) {
        const float center = (float(y) + 0.5f) * sy - 0.5f;
        const int top = static_cast<int>(std::floor(center)) - ry + 1;
        const int bottom = static_cast<int>(std::floor(center)) + ry;
        float wsum = 0.0f;
        int n = 0;
        for (int iy = top; iy <= bottom; ++iy) {
            float w = cubic_weight((center - float(iy)) / ky);
            weights[size_t(n++)] = w;
            wsum += w;
        }
        const float inv = wsum != 0.0f ? 1.0f / wsum : 0.0f;
        uint8_t *out_row = dst.rgb.data() + size_t(y) * dst_w * 3;
        for (uint32_t x = 0; x < dst_w; ++x) {
            float r = 0, g = 0, b = 0;
            for (int i = 0; i < n; ++i) {
                int clamped = std::clamp(top + i, 0, int(src.height) - 1);
                float w = weights[size_t(i)] * inv;
                const float *px = tmp.data() + (size_t(clamped) * dst_w + x) * 3;
                r += w * px[0];
                g += w * px[1];
                b += w * px[2];
            }
            out_row[x * 3 + 0] = uint8_t(std::clamp(std::lround(r), 0l, 255l));
            out_row[x * 3 + 1] = uint8_t(std::clamp(std::lround(g), 0l, 255l));
            out_row[x * 3 + 2] = uint8_t(std::clamp(std::lround(b), 0l, 255l));
        }
    }
    return dst;
}

std::array<uint8_t, 32> sha256_bytes(std::span<const uint8_t> data) {
    static constexpr uint32_t k[64] = {
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
        0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
        0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
        0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
        0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    };
    uint32_t h[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                     0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};

    auto compress = [&](const uint8_t block[64]) {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(block[i * 4]) << 24) | (uint32_t(block[i * 4 + 1]) << 16) |
                   (uint32_t(block[i * 4 + 2]) << 8) | uint32_t(block[i * 4 + 3]);
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
            uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], b = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = hh + S1 + ch + k[i] + w[i];
            uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            hh = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        h[0] += a; h[1] += b; h[2] += c; h[3] += d;
        h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };

    size_t i = 0;
    for (; i + 64 <= data.size(); i += 64) compress(data.data() + i);
    uint8_t tail[128]{};
    const size_t rem = data.size() - i;
    if (rem) std::memcpy(tail, data.data() + i, rem);
    tail[rem] = 0x80;
    const size_t total_len = rem < 56 ? 64 : 128;
    const uint64_t bit_len = uint64_t(data.size()) * 8;
    for (int b = 0; b < 8; ++b) tail[total_len - 1 - b] = uint8_t((bit_len >> (b * 8)) & 0xffu);
    compress(tail);
    if (total_len == 128) compress(tail + 64);

    std::array<uint8_t, 32> out{};
    for (int j = 0; j < 8; ++j) {
        out[j * 4 + 0] = uint8_t((h[j] >> 24) & 0xffu);
        out[j * 4 + 1] = uint8_t((h[j] >> 16) & 0xffu);
        out[j * 4 + 2] = uint8_t((h[j] >> 8) & 0xffu);
        out[j * 4 + 3] = uint8_t(h[j] & 0xffu);
    }
    return out;
}

PreparedImage prepare_qwen_image(const ImageRGB &src, std::span<const uint8_t> raw_bytes,
                                 const VisionPreprocConfig &cfg) {
    const uint32_t factor = cfg.patch_size * cfg.spatial_merge;
    const auto sz = smart_resize_qwen(src.width, src.height, factor, cfg.min_pixels, cfg.max_pixels);
    const auto resized = resize_bicubic(src, sz.width, sz.height);

    PreparedImage out;
    out.width = sz.width;
    out.height = sz.height;
    out.grid_w = sz.width / factor;
    out.grid_h = sz.height / factor;
    out.n_tokens = out.grid_w * out.grid_h;
    out.n_patches = out.n_tokens * cfg.spatial_merge * cfg.spatial_merge;

    // Hash raw bytes + target dimensions so different detail budgets never alias.
    std::vector<uint8_t> key_buf;
    key_buf.reserve(raw_bytes.size() + 16);
    key_buf.insert(key_buf.end(), raw_bytes.begin(), raw_bytes.end());
    uint32_t dims[4] = {sz.width, sz.height, cfg.patch_size, cfg.spatial_merge};
    const auto *pdims = reinterpret_cast<const uint8_t *>(dims);
    key_buf.insert(key_buf.end(), pdims, pdims + sizeof(dims));
    out.key_hash = sha256_bytes(key_buf);

    const uint32_t p = cfg.patch_size;
    const uint32_t m = cfg.spatial_merge;
    const size_t patch_floats = size_t(3) * p * p;
    out.patches.resize(size_t(out.n_patches) * patch_floats);

    // Pack patches in (ty, tx, dy, dx) order, CHW per patch: [c, py, px].
    size_t patch_idx = 0;
    for (uint32_t ty = 0; ty < out.grid_h; ++ty) {
        for (uint32_t tx = 0; tx < out.grid_w; ++tx) {
            for (uint32_t dy = 0; dy < m; ++dy) {
                for (uint32_t dx = 0; dx < m; ++dx) {
                    const uint32_t y0 = (ty * m + dy) * p;
                    const uint32_t x0 = (tx * m + dx) * p;
                    float *dst = out.patches.data() + patch_idx * patch_floats;
                    for (uint32_t c = 0; c < 3; ++c) {
                        const float inv_std = 1.0f / cfg.std[c];
                        const float mean = cfg.mean[c];
                        float *ch = dst + size_t(c) * p * p;
                        for (uint32_t py = 0; py < p; ++py) {
                            const uint8_t *row = resized.rgb.data() + (size_t(y0 + py) * resized.width + x0) * 3;
                            for (uint32_t px = 0; px < p; ++px)
                                ch[py * p + px] = (float(row[px * 3 + c]) * (1.0f / 255.0f) - mean) * inv_std;
                        }
                    }
                    ++patch_idx;
                }
            }
        }
    }
    return out;
}

} // namespace rdna

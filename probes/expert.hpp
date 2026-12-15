#pragma once

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

using u32 = uint32_t;
constexpr u32 header_size = 8192, input_size = 2048, output_size = 3 * 512 + 2048;
constexpr u32 slot_size = 330 * 4096;
using Output = std::array<float, output_size>;

inline void require(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "%s\n", message);
        std::exit(1);
    }
}

inline void read_file(const std::filesystem::path& path, void* dst, size_t size) {
    std::ifstream f(path, std::ios::binary);
    require(f.read(static_cast<char*>(dst), size) && f.peek() == EOF, "Missing or mis-sized input");
}

struct Plane {
    u32 type, width, rows, offset, block, grid;
    uint8_t digest[32];
};

struct Header {
    char magic[8];
    u32 size, layer, count, stride, elements, planes;
    Plane plane[3];
};
static_assert(sizeof(Header) == 200 && std::endian::native == std::endian::little);

struct Slab {
    Header h;
    std::unique_ptr<uint8_t, decltype(&std::free)> data{nullptr, std::free};
    u32 bytes;

    Slab(const std::filesystem::path& path) {
        std::ifstream file(path, std::ios::binary);
        require(bool(file.read(reinterpret_cast<char*>(&h), sizeof h)), "Cannot read slab header");
        require(!std::memcmp(h.magic, "RDNAMOE1", 8) && h.size == header_size &&
                (h.layer == 0 || h.layer == 37) && h.count == 256 && h.elements == 256 &&
                h.planes == 3, "Unsupported slab");
        u32 offset = 0;
        for (u32 i = 0; i < 3; ++i) {
            const auto& p = h.plane[i];
            const bool down = i == 2;
            require(p.width == (down ? 512u : 2048u) && p.rows == (down ? 2048u : 512u) &&
                    p.type == (h.layer ? 18u : down ? 21u : 16u) &&
                    p.block == (h.layer ? 98u : down ? 110u : 66u) &&
                    p.grid == (p.type == 21 ? 6144u : 4096u) && p.offset == offset,
                    "Bad plane layout");
            offset += p.block * 4096;
        }
        require(offset == h.stride, "Bad expert stride");
        bytes = header_size + h.count * h.stride;
        // The last replay transfer can extend past the last resident expert.
        data.reset(static_cast<uint8_t*>(std::aligned_alloc(4096, bytes + slot_size)));
        require(bool(data), "Cannot allocate host slab");
        read_file(path, data.get(), bytes);
        std::memcpy(data.get() + bytes, data.get() + header_size, slot_size);
    }

    void matvec(u32 id, u32 index, const float* x, float* y) const {
        const auto& p = h.plane[index];
        const auto* base = data.get() + header_size + id * h.stride + p.offset;
        const auto* grid = data.get() + p.grid;
        for (u32 row = 0; row < p.rows; ++row) {
            float lanes[32]{};
            for (u32 b = 0; b < p.width / 256; ++b) {
                const u32 block = row * (p.width / 256) + b;
                _Float16 scale;
                std::memcpy(&scale, base + 2 * block, 2);
                const auto* q = base + 8192 + block * (p.block - 2);
                for (u32 lane = 0; lane < 32; ++lane) {
                    const u32 group = lane / 4;
                    float d = scale;
                    u32 signs;
                    if (p.type == 21) {
                        d *= 1 + 2 * ((q[104 + group / 2] >> (4 * (group % 2))) & 15);
                        signs = q[72 + lane];
                    } else {
                        u32 meta;
                        std::memcpy(&meta, q + (p.type == 16 ? 8 * group + 4 : 64 + 4 * group), 4);
                        d *= (0.5f + (meta >> 28)) * (p.type == 16 ? 0.25f : 0.5f);
                        signs = (meta >> (7 * (lane % 4))) & 127;
                        signs |= (std::popcount(signs) & 1) << 7;
                    }
                    for (u32 j = 0; j < 8; ++j) {
                        u32 k = 2 * lane + j / 4;
                        u32 code = p.type == 16 ? q[group * 8 + lane % 4] : q[k];
                        if (p.type == 21)
                            code |= ((q[64 + group] >> (k % 8)) & 1) << 8;
                        const float magnitude = grid[p.type == 16 ? code * 8 + j : code * 4 + j % 4];
                        const float weight = d * ((signs >> j) & 1 ? -magnitude : magnitude);
                        lanes[lane] += weight * x[b * 256 + lane * 8 + j];
                    }
                }
            }
            for (u32 half = 16; half; half >>= 1)
                for (u32 i = 0; i < half; ++i)
                    lanes[i] += lanes[i + half];
            y[row] = lanes[0];
        }
    }

    Output reference(u32 id, const float* input) const {
        Output y;
        matvec(id, 0, input, y.data());
        matvec(id, 1, input, y.data() + 512);
        for (u32 i = 0; i < 512; ++i)
            y[1024 + i] = y[i] / (1.f + float(std::exp(-double(y[i])))) * y[512 + i];
        matvec(id, 2, y.data() + 1024, y.data() + 1536);
        return y;
    }
};

struct Errors {
    double absolute = 0, relative = 0;
    size_t mismatch = 0, non_finite = 0;

    void compare(const Output& ref, const Output& actual) {
        for (u32 i = 0; i < output_size; ++i) {
            double diff = std::abs(double(ref[i]) - actual[i]);
            absolute = std::max(absolute, diff);
            relative = std::max(relative, diff / std::max(1e-30, std::abs(double(ref[i]))));
            mismatch += std::bit_cast<u32>(ref[i]) != std::bit_cast<u32>(actual[i]);
            non_finite += !std::isfinite(ref[i]) || !std::isfinite(actual[i]);
        }
    }

    void check(const char* label, u32 layer) const {
        std::printf("%s layer=%u max_abs_err=%.9g max_rel_err=%.9g bit_mismatches=%zu non_finite=%zu\n",
                    label, layer, absolute, relative, mismatch, non_finite);
        require(!mismatch && !non_finite, "Expert parity failed");
    }
};

struct Fixture {
    std::array<float, input_size> input;
    std::array<Output, 8> expected;

    Fixture(const Slab& slab, std::filesystem::path path) {
        read_file(path.replace_extension(".bin"), this, sizeof *this);
        Errors errors;
        for (u32 id = 0; id < 8; ++id) {
            Output cpu = slab.reference(id, input.data());
            errors.compare(expected[id], cpu);
            expected[id] = cpu;
        }
        errors.check("gguf_vs_cpu", slab.h.layer);
    }
};

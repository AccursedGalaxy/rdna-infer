#include "vk_expert.hpp"

namespace fs = std::filesystem;

struct Diff {
    size_t count = 0, mismatches = 0, nonfinite = 0;
    u32 max_ulp = 0;
    double absolute = 0, relative = 0;

    static u32 ordered(float x) {
        u32 bits = std::bit_cast<u32>(x);
        return (bits >> 31) ? ~bits : (bits ^ 0x80000000u);
    }

    void add(float ref, float actual) {
        ++count;
        const u32 a = ordered(ref), b = ordered(actual);
        mismatches += a != b;
        if (!std::isfinite(ref) || !std::isfinite(actual)) {
            ++nonfinite;
            return;
        }
        max_ulp = std::max(max_ulp, std::max(a, b) - std::min(a, b));
        double err = std::abs(double(ref) - actual);
        absolute = std::max(absolute, err);
        if (err)
            relative = std::max(relative, ref == 0 ? double(INFINITY) : err / std::abs(double(ref)));
    }

    bool report(u32 layer, const char* name) const {
        std::printf("layer=%u %s n=%zu bit_mismatches=%zu max_ulp=%u max_abs=%.9g max_rel=%.9g non_finite=%zu\n",
                    layer, name, count, mismatches, max_ulp, absolute, relative, nonfinite);
        return count && !mismatches && !nonfinite;
    }
};

template<size_t N, typename T = float>
static std::array<T, N> load(const fs::path& dir, const std::string& key) {
    std::array<T, N> data;
    const auto path = dir / (key + ".bin");
    require(fs::is_regular_file(path), path.c_str());
    read_file(path, data.data(), sizeof data);
    return data;
}

static bool bridge(const fs::path& dir, const Slab& slab) {
    const auto layer = slab.h.layer;
    const auto suffix = "-" + std::to_string(layer);
    auto input = load<input_size>(dir, "hc_mixed" + suffix + ".2");
    auto ids = load<8, u32>(dir, "ffn_moe_topk" + suffix);
    auto gate = load<4096>(dir, "ffn_moe_gate" + suffix);
    auto up = load<4096>(dir, "ffn_moe_up" + suffix);
    auto hidden = load<4096>(dir, "ffn_moe_swiglu" + suffix);
    auto down = load<16384>(dir, "ffn_moe_down" + suffix);
    auto weighted = load<16384>(dir, "ffn_moe_weighted" + suffix);
    auto sum = load<2048>(dir, "ffn_moe_out" + suffix);
    Jobs jobs{};
    jobs.output_base = input_size;
    const auto scaled = "ffn_moe_weights_scaled" + suffix;
    jobs.weights = load<8>(dir, fs::exists(dir / (scaled + ".bin")) ?
                                scaled : "ffn_moe_weights_norm" + suffix);
    std::array<Output, 8> reference;
    for (u32 r = 0; r < 8; ++r) {
        require(ids[r] < slab.h.count && std::isfinite(jobs.weights[r]), "Invalid route");
        jobs.gate[r] = jobs.resident[r] = (header_size + ids[r] * slab.h.stride) / 4;
        reference[r] = slab.reference(ids[r], input.data());
        std::printf("layer=%u rank=%u id=%u weight=%a\n", layer, r, ids[r], jobs.weights[r]);
    }
    Gpu gpu(slab, input, 1, true);
    auto cmd = gpu.dispatch(jobs);
    gpu.run(cmd);
    gpu.run(gpu.download);
    const auto* terms = reinterpret_cast<const float*>(gpu.mapped + 8);
    Diff cpu, g, u, h, d, w, s, isolated;
    for (u32 i = 0; i < input_size; ++i) {
        float total = 0, live = 0;
        for (u32 r = 0; r < 8; ++r) {
            const Output& y = gpu.mapped[r];
            if (i < 512) {
                g.add(gate[512*r+i], y[i]);
                u.add(up[512*r+i], y[512+i]);
                h.add(hidden[512*r+i], y[1024+i]);
                for (u32 j : {i, 512+i, 1024+i})
                    cpu.add(reference[r][j], y[j]);
            }
            const u32 j = input_size*r + i;
            d.add(down[j], y[1536+i]);
            w.add(weighted[j], terms[j]);
            cpu.add(reference[r][1536+i], y[1536+i]);
            float term = reference[r][1536+i] * jobs.weights[r];
            cpu.add(term, terms[j]);
            total = r ? total + term : term;
            live = r ? live + weighted[j] : weighted[j];
        }
        cpu.add(total, terms[16384+i]);
        s.add(sum[i], terms[16384+i]);
        isolated.add(sum[i], live);
    }
    bool ok = cpu.report(layer, "wave32_cpu_vs_gpu");
    ok &= g.report(layer, "gate");
    ok &= u.report(layer, "up");
    ok &= h.report(layer, "swiglu");
    ok &= d.report(layer, "down");
    ok &= w.report(layer, "weighted");
    ok &= s.report(layer, "routed_sum");
    ok &= isolated.report(layer, "live_terms_in_route_order");
    return ok;
}

int main(int argc, char** argv) {
    require(argc == 4, "Usage: vk_expert_bridge verified_dir layer0.slab layer37.slab");
    bool ok = true;
    for (int i = 2; i < argc; ++i) {
        Slab slab(argv[i]);
        require(slab.h.layer == (i == 2 ? 0u : 37u), "Wrong layer");
        ok &= bridge(argv[1], slab);
    }
    return ok ? 0 : 1;
}

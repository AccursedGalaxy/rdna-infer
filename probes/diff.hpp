#pragma once

#include "expert.hpp"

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

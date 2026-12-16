#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <string_view>

namespace rdna::utf8 {

struct Rune {
    char32_t value;
    int width; // Zero for an incomplete prefix, negative for invalid input.
};

inline Rune read(std::string_view s) {
    if (s.empty()) return {0, 0};
    const auto first = static_cast<unsigned char>(s[0]);
    if (first < 0x80) return {first, 1};
    if (first < 0xc2 || first > 0xf4) return {0, -1};
    const int n = first < 0xe0 ? 2 : first < 0xf0 ? 3 : 4;
    char32_t cp = first & (0x7f >> n);
    for (int i = 1; i < n; ++i) {
        if (size_t(i) == s.size()) return {0, 0};
        const auto b = static_cast<unsigned char>(s[i]);
        if ((b & 0xc0) != 0x80 || (i == 1 && ((first == 0xe0 && b < 0xa0) || (first == 0xed && b >= 0xa0) ||
                                              (first == 0xf0 && b < 0x90) || (first == 0xf4 && b >= 0x90))))
            return {0, -1};
        cp = (cp << 6) | (b & 63);
    }
    return {cp, n};
}

inline char32_t take(std::string_view &s) {
    auto [cp, n] = read(s);
    if (n <= 0) throw std::invalid_argument("Invalid UTF-8");
    s.remove_prefix(n);
    return cp;
}

inline void append(std::string &out, char32_t cp) {
    if (cp > 0x10ffff || (cp >= 0xd800 && cp <= 0xdfff))
        throw std::invalid_argument("Invalid Unicode scalar");
    if (cp < 0x80) {
        out += char(cp);
        return;
    }
    if (cp < 0x800)
        out += char(0xc0 | (cp >> 6));
    else {
        if (cp < 0x10000)
            out += char(0xe0 | (cp >> 12));
        else {
            out += char(0xf0 | (cp >> 18));
            out += char(0x80 | ((cp >> 12) & 63));
        }
        out += char(0x80 | ((cp >> 6) & 63));
    }
    out += char(0x80 | (cp & 63));
}

inline bool space(char32_t c) {
    return (c >= 9 && c <= 13) || c == 32 || c == 0x85 || c == 0xa0 || c == 0x1680 ||
           (c >= 0x2000 && c <= 0x200a) || c == 0x2028 || c == 0x2029 || c == 0x202f || c == 0x205f ||
           c == 0x3000;
}

} // namespace rdna::utf8

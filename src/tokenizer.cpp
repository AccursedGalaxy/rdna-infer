#include "tokenizer.hpp"
#include "utf8.hpp"

#include <algorithm>
#include <bit>
#include <fstream>
#include <iterator>
#include <locale>
#include <queue>

namespace rdna {
namespace {

#include "unicode_categories.inc"

enum Category { other, letter, mark, number, space, newline };

Category category(char32_t cp) {
    if (cp == '\n' || cp == '\r') return newline;
    if (utf8::space(cp)) return space;
    if (cp < 128) {
        if ((cp >= 'a' && cp <= 'z') || (cp >= 'A' && cp <= 'Z')) return letter;
        return cp >= '0' && cp <= '9' ? number : other;
    }
    auto end = std::upper_bound(std::begin(boundaries), std::end(boundaries), (cp << 2) | 3);
    return Category(end[-1] & 3);
}

constexpr auto byte_map() {
    std::array<int, 324> inverse{};
    inverse.fill(-1);
    int next = 256;
    for (int i = 0; i < 256; ++i) {
        bool direct = (i >= 33 && i <= 126) || (i >= 161 && i <= 172) || i >= 174;
        inverse[direct ? i : next++] = i;
    }
    return inverse;
}

std::string token_bytes(std::string_view token) {
    constexpr auto inverse = byte_map();
    std::string bytes;
    while (!token.empty()) {
        auto cp = utf8::take(token);
        if (cp >= inverse.size() || inverse[cp] < 0)
            throw std::invalid_argument("Invalid byte-level BPE symbol");
        bytes += char(inverse[cp]);
    }
    return bytes;
}

uint64_t pair_key(uint32_t a, uint32_t b) {
    return (uint64_t(a) << 32) | b;
}

struct Reader {
    std::string_view data;
    std::string_view take(size_t n) {
        if (n > data.size()) throw std::invalid_argument("Truncated tokenizer");
        auto result = data.substr(0, n);
        data.remove_prefix(n);
        return result;
    }
    uint32_t u32() {
        auto b = take(4);
        return uint32_t(uint8_t(b[0])) | (uint32_t(uint8_t(b[1])) << 8) | (uint32_t(uint8_t(b[2])) << 16) |
               (uint32_t(uint8_t(b[3])) << 24);
    }
    std::string_view string() { return take(u32()); }
};

size_t contraction(std::string_view s, bool insensitive) {
    if (s.front() != '\'') return 0;
    for (std::string_view suffix : {"s", "t", "re", "ve", "m", "ll", "d"}) {
        if (s.size() <= suffix.size()) continue;
        size_t i = 0;
        while (i < suffix.size()) {
            char c = s[i + 1];
            if (insensitive && c >= 'A' && c <= 'Z') c += 'a' - 'A';
            if (c != suffix[i]) break;
            ++i;
        }
        if (i == suffix.size()) return i + 1;
    }
    return 0;
}

} // namespace

Tokenizer::Tokenizer(const std::filesystem::path &file) {
    std::ifstream in(file, std::ios::binary);
    if (!in) throw std::runtime_error("Cannot open tokenizer");
    std::string buffer(std::istreambuf_iterator<char>(in), {});
    Reader r{buffer};
    if (r.take(8) != "RDNATOK1" || r.u32() != 1) throw std::invalid_argument("Unsupported tokenizer format");
    pre_ = r.string();
    if (pre_ != "qwen4" && pre_ != "qwen35" && pre_ != "qwen2" && pre_ != "gpt2" && pre_ != "tekken-num3")
        throw std::invalid_argument("Unsupported pre-tokenizer: " + pre_);
    uint32_t count = r.u32(), pairs = r.u32();
    auto id = [&] {
        auto n = std::bit_cast<int32_t>(r.u32());
        if (n < -1 || n >= int64_t(count)) throw std::invalid_argument("Bad special ID");
        return n;
    };
    eos_ = id();
    pad_ = id();
    bos_ = id();
    if (uint64_t(count) * 5 + uint64_t(pairs) * 8 > r.data.size())
        throw std::invalid_argument("Invalid tokenizer counts");
    pieces_.reserve(count);
    normal_.reserve(count);
    bytes_.fill(UINT32_MAX);
    for (uint32_t i = 0; i < count; ++i) {
        auto text = r.string();
        auto type = uint8_t(r.take(1)[0]);
        if (text.empty()) throw std::invalid_argument("Empty BPE token");
        if (type == 1) {
            auto &bytes = pieces_.emplace_back(token_bytes(text));
            if (!normal_.emplace(bytes, i).second) throw std::invalid_argument("Duplicate token");
            if (bytes.size() == 1) bytes_[uint8_t(bytes[0])] = i;
        } else {
            pieces_.emplace_back(text);
            // Qwen3.5 marks thinking and tool delimiters as user-defined tokens.
            if (type == 3 || (pre_ == "qwen35" && type == 4))
                special_[uint8_t(text.front())].push_back(i);
        }
    }
    if (std::find(bytes_.begin(), bytes_.end(), UINT32_MAX) != bytes_.end())
        throw std::invalid_argument("Incomplete byte alphabet");
    for (auto &group : special_)
        std::sort(group.begin(), group.end(),
                  [&](auto a, auto b) { return pieces_[a].size() > pieces_[b].size(); });
    merges_.reserve(pairs);
    for (uint32_t rank = 0; rank < pairs; ++rank) {
        uint32_t left = r.u32(), right = r.u32();
        auto result = normal_.find(pieces_.at(left) + pieces_.at(right));
        if (result == normal_.end() ||
            !merges_.emplace(pair_key(left, right), Merge{rank, result->second}).second)
            throw std::invalid_argument("Invalid BPE merge");
    }
    if (!r.data.empty()) throw std::invalid_argument("Trailing tokenizer data");
}

void Tokenizer::bpe(std::string_view word, std::vector<uint32_t> &out) const {
    if (word.size() == 1) {
        out.push_back(bytes_[uint8_t(word.front())]);
        return;
    }
    if (pre_ == "qwen4" || pre_ == "tekken-num3") {
        auto it = normal_.find(word);
        if (it != normal_.end()) {
            out.push_back(it->second);
            return;
        }
    }

    // Merging keeps the left node. Only the two neighboring pairs can change.
    struct Node {
        uint32_t id;
        size_t prev, next;
    };
    struct Candidate {
        size_t left;
        uint64_t key;
        Merge merge;
        bool operator<(const Candidate &b) const {
            return merge.rank != b.merge.rank ? merge.rank > b.merge.rank : left > b.left;
        }
    };
    std::vector<Node> nodes;
    nodes.reserve(word.size());
    for (size_t i = 0; i < word.size(); ++i) nodes.push_back({bytes_[uint8_t(word[i])], i - 1, i + 1});
    std::priority_queue<Candidate> queue;
    auto offer = [&](size_t i) {
        if (i >= nodes.size() || nodes[i].next >= nodes.size()) return;
        auto key = pair_key(nodes[i].id, nodes[nodes[i].next].id);
        if (auto it = merges_.find(key); it != merges_.end()) queue.push({i, key, it->second});
    };
    for (size_t i = 0; i < nodes.size(); ++i) offer(i);
    while (!queue.empty()) {
        auto [i, key, merge] = queue.top();
        queue.pop();
        auto &a = nodes[i];
        if (a.next >= nodes.size()) continue;
        auto &b = nodes[a.next];
        if (pair_key(a.id, b.id) != key) continue;
        a.id = merge.result;
        a.next = b.next;
        b.next = nodes.size();
        if (a.next < nodes.size()) nodes[a.next].prev = i;
        offer(a.prev);
        offer(i);
    }
    for (size_t i = 0; i < nodes.size(); i = nodes[i].next) out.push_back(nodes[i].id);
}

void Tokenizer::literal(std::string_view text, std::vector<uint32_t> &out) const {
    const bool tekken = pre_ == "tekken-num3";
    const bool extended = pre_ != "gpt2";
    const bool marks = pre_ == "qwen4" || pre_ == "qwen35" || tekken;
    auto kind = [&](std::string_view s) {
        if (s.empty()) return other;
        auto c = category(utf8::take(s));
        return c == mark ? (marks ? letter : other) : c;
    };
    while (!text.empty()) {
        auto rest = text;
        if (size_t n = tekken ? 0 : contraction(text, extended)) {
            rest.remove_prefix(n);
        } else {
            auto first = kind(text);
            utf8::take(rest);
            auto second = kind(rest);
            auto run = [&](Category c) {
                while (!rest.empty() && kind(rest) == c) utf8::take(rest);
            };
            const bool prefix = extended ? first != newline && first != number : text[0] == ' ';
            if (tekken && first == number) {
                size_t digits = 1;
                while (!rest.empty() && kind(rest) == number) {
                    utf8::take(rest);
                    ++digits;
                }
                // Split from the right, including non-ASCII digits.
                while (digits) {
                    auto start = text;
                    size_t take = (digits - 1) % 3 + 1;
                    digits -= take;
                    while (take--) utf8::take(text);
                    bpe(start.substr(0, start.size() - text.size()), out);
                }
                continue;
            } else if (tekken && (first == letter || (prefix && second == letter))) {
                static const std::locale unicode("C.UTF-8");
                if (first == letter) rest = text;
                bool lower = false;
                while (!rest.empty() && kind(rest) == letter) {
                    auto next = rest;
                    wchar_t cp = utf8::take(next);
                    if (lower && std::isupper(cp, unicode)) break;
                    lower |= std::islower(cp, unicode);
                    rest = next;
                }
            } else if (first == letter || (prefix && second == letter)) {
                run(letter);
            } else if (first == number || (!extended && text[0] == ' ' && second == number)) {
                if (!extended) run(number);
            } else if (first == other || (text[0] == ' ' && !rest.empty() && second == other)) {
                run(other);
                if (tekken) {
                    while (!rest.empty() && (kind(rest) == newline || rest.front() == '/')) utf8::take(rest);
                } else if (extended) run(newline);
            } else {
                // Prefer through the last newline, otherwise leave one space before text.
                auto last = text;
                auto after_lf = first == newline ? rest : text;
                while (!rest.empty()) {
                    auto c = kind(rest);
                    if (c != space && c != newline) break;
                    last = rest;
                    utf8::take(rest);
                    if (c == newline) after_lf = rest;
                }
                if (extended && after_lf.size() != text.size())
                    rest = after_lf;
                else if (!rest.empty() && last.size() != text.size())
                    rest = last;
            }
        }
        bpe(text.substr(0, text.size() - rest.size()), out);
        text = rest;
    }
}

std::vector<uint32_t> Tokenizer::encode(std::string_view text, bool allow_special) const {
    std::vector<uint32_t> ids;
    if (allow_special) {
        size_t pos = 0;
        while (pos < text.size()) {
            const auto &group = special_[uint8_t(text[pos])];
            auto match = std::find_if(group.begin(), group.end(),
                                      [&](auto id) { return text.substr(pos).starts_with(pieces_[id]); });
            if (match == group.end()) {
                ++pos;
                continue;
            }
            literal(text.substr(0, pos), ids);
            ids.push_back(*match);
            text.remove_prefix(pos + pieces_[*match].size());
            pos = 0;
        }
    }
    literal(text, ids);
    return ids;
}

std::string Tokenizer::decode(std::span<const uint32_t> ids) const {
    std::string s;
    for (auto id : ids) s += piece(id);
    return s;
}

std::string StreamingDecoder::push(uint32_t id) {
    pending_ += tokenizer_.piece(id);
    std::string out;
    std::string_view rest(pending_);
    while (!rest.empty()) {
        int n = utf8::read(rest).width;
        if (n == 0) break;
        if (n < 0) {
            out += "\ufffd";
            rest.remove_prefix(1);
        } else {
            out.append(rest.substr(0, n));
            rest.remove_prefix(n);
        }
    }
    pending_.erase(0, pending_.size() - rest.size());
    return out;
}

std::string StreamingDecoder::finish() {
    if (pending_.empty()) return {};
    pending_.clear();
    return "\ufffd";
}

} // namespace rdna

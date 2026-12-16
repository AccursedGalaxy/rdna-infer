#pragma once

#include <array>
#include <cstdint>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace rdna {

class Tokenizer {
public:
    explicit Tokenizer(const std::filesystem::path &file);
    std::vector<uint32_t> encode(std::string_view text, bool allow_special = false) const;
    std::string decode(std::span<const uint32_t> ids) const;
    std::string_view piece(uint32_t id) const { return pieces_.at(id); }
    size_t vocab_size() const { return pieces_.size(); }
    const std::string &pre_tokenizer() const { return pre_; }
    int32_t eos_id() const { return eos_; }
    int32_t pad_id() const { return pad_; }
    int32_t bos_id() const { return bos_; }

private:
    struct Hash : std::hash<std::string_view> {
        using is_transparent = void;
    };
    struct Merge {
        uint32_t rank, result;
    };
    std::string pre_;
    int32_t eos_, pad_, bos_;
    std::vector<std::string> pieces_;
    std::unordered_map<std::string, uint32_t, Hash, std::equal_to<>> normal_;
    std::unordered_map<uint64_t, Merge> merges_;
    std::array<uint32_t, 256> bytes_;
    std::array<std::vector<uint32_t>, 256> special_;
    void bpe(std::string_view word, std::vector<uint32_t> &out) const;
    void literal(std::string_view text, std::vector<uint32_t> &out) const;
};

class StreamingDecoder {
    const Tokenizer &tokenizer_;
    std::string pending_;

public:
    explicit StreamingDecoder(const Tokenizer &tokenizer) : tokenizer_(tokenizer) {}
    std::string push(uint32_t id);
    std::string finish();
};

} // namespace rdna

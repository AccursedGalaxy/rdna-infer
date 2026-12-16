#pragma once

#include "json.hpp"

#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>

namespace rdna {

struct ModelManifest {
    uint32_t format_version, context_length, vocab_size;
    std::string name, arch, tokenizer_file, slabs_index, chat_format, tool_format;
    std::optional<std::string> mtp_index;
    int32_t bos_token_id, eos_token_id, pad_token_id;
    bool add_bos_token, add_eos_token;
    std::vector<uint32_t> stop_token_ids;
    json::Value arch_params;

    static ModelManifest load(const std::filesystem::path &directory) {
        std::ifstream in(directory / "manifest.json", std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open manifest.json");
        auto root = json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
        auto str = [&](std::string_view key) { return root.at(key).get<std::string>(); };
        auto positive = [&](std::string_view key) {
            auto n = root.at(key).get<int64_t>();
            if (n <= 0 || !std::in_range<uint32_t>(n)) throw std::invalid_argument("Invalid manifest size");
            return uint32_t(n);
        };
        ModelManifest m{};
        m.format_version = positive("format_version");
        if (m.format_version != 1) throw std::invalid_argument("Unsupported manifest version");
        m.context_length = positive("context_length");
        m.vocab_size = positive("vocab_size");
        m.name = str("name");
        m.arch = str("arch");
        m.tokenizer_file = str("tokenizer_file");
        m.slabs_index = str("slabs_index");
        m.chat_format = str("chat_format");
        m.tool_format = str("tool_format");
        if (root.find("mtp_index")) m.mtp_index = str("mtp_index");
        auto id = [&](const json::Value &value, int min) {
            auto n = value.get<int64_t>();
            if (n < min || n >= m.vocab_size || !std::in_range<int32_t>(n))
                throw std::invalid_argument("Invalid manifest token ID");
            return int32_t(n);
        };
        m.bos_token_id = id(root.at("bos_token_id"), -1);
        m.eos_token_id = id(root.at("eos_token_id"), -1);
        m.pad_token_id = id(root.at("pad_token_id"), -1);
        m.add_bos_token = root.at("add_bos_token").get<bool>();
        m.add_eos_token = root.at("add_eos_token").get<bool>();
        for (auto &v : root.at("stop_token_ids").get<json::Value::Array>())
            m.stop_token_ids.push_back(id(v, 0));
        m.arch_params = root.at("arch_params").get<json::Value::Object>();
        return m;
    }
};

} // namespace rdna

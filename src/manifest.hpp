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

    uint32_t dimension(std::string_view key) const {
        auto value = arch_params.find(key);
        if (!value || !value->is<int64_t>() || !std::in_range<uint32_t>(value->get<int64_t>()))
            throw std::invalid_argument("Missing or invalid model dimension: " + std::string(key));
        return uint32_t(value->get<int64_t>());
    }

    uint32_t decode_layers() const {
        const auto blocks = dimension("block_count");
        const auto next = arch_params.find("nextn_predict_layers") ? dimension("nextn_predict_layers") : 0;
        if (blocks <= next || blocks - next > 64) throw std::invalid_argument("Invalid decode layer count");
        return blocks - next;
    }

    void validate_dimensions() const {
        const auto interval = dimension("full_attention_interval");
        if (!interval || decode_layers() % interval)
            throw std::invalid_argument("full_attention_interval must divide the decode layer count");
        auto bounded = [&](std::string_view key, uint32_t multiple, uint32_t max) {
            auto n = dimension(key);
            if (!n || n > max || n % multiple)
                throw std::invalid_argument("Unsupported model dimension: " + std::string(key));
            return n;
        };
        if (!vocab_size || vocab_size > (256u << 10)) throw std::invalid_argument("Invalid vocabulary size");
        auto width = bounded("embedding_length", 512, 8192);
        if (arch == "qwen4exp" && width != 2048) throw std::invalid_argument("Invalid Qwen4 embedding length");
        bounded("expert_count", 256, 256);
        bounded("expert_used_count", 8, 8);
        bounded("expert_feed_forward_length", 256, 8192);
        bounded("expert_shared_feed_forward_length", 256, 8192);
        bounded("attention.head_count", 4, 32);
        bounded("attention.head_count_kv", 2, 2);
        bounded("attention.key_length", 256, 256);
        bounded("attention.value_length", 256, 256);
        bounded("ssm.conv_kernel", 4, 4);
        bounded("ssm.state_size", 128, 128);
        bounded("ssm.group_count", 16, 16);
        const auto rank = bounded("ssm.time_step_rank", 16, 64);
        if (dimension("ssm.inner_size") != rank * 128)
            throw std::invalid_argument("ssm.inner_size must equal 128 times ssm.time_step_rank");
    }

    static ModelManifest load(const std::filesystem::path &directory) {
        std::ifstream in(directory / "manifest.json", std::ios::binary);
        if (!in) throw std::runtime_error("Cannot open " + (directory / "manifest.json").string() +
            ". Pass the packed model directory. See python3 tools/pack_slab.py --help");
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
        m.validate_dimensions();
        return m;
    }
};

} // namespace rdna

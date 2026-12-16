// One guarded process per schedule. Compare all live state and first-token logits.
#include "engine.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <fstream>
#include <iostream>

namespace fs = std::filesystem;

uint32_t number(std::string_view text) {
    uint32_t n;
    auto end = text.data() + text.size();
    auto parsed = std::from_chars(text.data(), end, n);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !n) throw std::invalid_argument("Invalid number");
    return n;
}

void check_output(const rdna::Engine &engine, std::span<const float> logits) {
    if (engine.validation_errors() || logits.size() != engine.manifest().vocab_size ||
        engine.greedy_token() != std::max_element(logits.begin(), logits.end()) - logits.begin() ||
        !std::ranges::all_of(logits, [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Invalid intermediate output");
}

void check_restore(rdna::Engine &engine, std::span<const uint32_t> prefix, uint32_t next) {
    const auto saved = engine.snapshot();
    if (saved.pos != prefix.size() || !std::ranges::equal(saved.token_history, prefix) || saved.state.empty())
        throw std::runtime_error("Wrong checkpoint");

    // Overwrite every live KV row and exercise the decode-to-prefill cache transition.
    engine.reset();
    auto other = saved.token_history;
    auto change = [&](uint32_t id) { return (id + 1) % engine.manifest().vocab_size; };
    std::ranges::transform(other, other.begin(), change);
    check_output(engine, engine.prefill(other, 0));
    if (engine.snapshot().state == saved.state) throw std::runtime_error("Branch did not change state");
    other.push_back(change(next));
    check_output(engine, engine.decode(other));
    engine.restore(saved);
    try {
        engine.greedy_token();
        throw std::runtime_error("Stale winner after restore");
    } catch (const std::logic_error &) {
    }
    const auto restored = engine.snapshot();
    if (engine.current_pos() != saved.pos || restored.pos != saved.pos ||
        restored.token_history != saved.token_history || restored.state != saved.state)
        throw std::runtime_error("Restored checkpoint differs");
    // Snapshots omit logits. A read without a suffix must reject the stale branch result.
    try {
        engine.prefill(prefix, saved.pos);
    } catch (const std::invalid_argument &) {
        std::cout << "restored_prefix=" << saved.pos << " restored_bytes=" << saved.state.size() << '\n';
        return;
    }
    throw std::runtime_error("Stale logits after restore");
}

int main(int argc, char **argv) try {
    if (argc < 7) throw std::invalid_argument(
        "usage: test_prefill MODEL IDS.bin fast|stable|default CHUNK|default write|check REFERENCE "
        "[[--restore] [--decode] SPLIT ...]\n"
        "--decode consumes tokens from the previous split up to SPLIT one at a time");
    rdna::EngineConfig cfg;
    cfg.model_dir = argv[1];
    cfg.validation = true;
    cfg.vram_reserve_mb = 2560;
    std::string_view mode = argv[3];
    if (mode == "fast" || mode == "stable") cfg.stable_prefill = mode == "stable";
    else if (mode != "default") throw std::invalid_argument("Bad mode");
    if (std::string_view(argv[4]) != "default") cfg.prefill_chunk = number(argv[4]);
    std::cout << "stable=" << cfg.stable_prefill << " chunk=" << cfg.prefill_chunk << '\n';
    bool write = std::string_view(argv[5]) == "write";
    if (!write && std::string_view(argv[5]) != "check") throw std::invalid_argument("Bad action");
    fs::path dir = argv[6];
    if (write ? fs::exists(dir) : !fs::exists(dir / "state.bin")) throw std::invalid_argument("Bad reference");
    auto bytes = fs::file_size(argv[2]);
    if (!bytes || bytes % 4 || bytes / 4 > 16384) throw std::invalid_argument("Expected 1..16384 token IDs");
    std::vector<uint32_t> ids(bytes / 4);
    if (!std::ifstream(argv[2], std::ios::binary).read(reinterpret_cast<char *>(ids.data()), bytes))
        throw std::runtime_error("Short token file");
    cfg.max_context = ids.size() + 1024;
    struct Split {
        uint32_t end;
        bool decode;
    };
    std::vector<Split> cuts;
    uint32_t restore = 0;
    for (int i = 7; i < argc; ++i) {
        bool checkpoint = std::string_view(argv[i]) == "--restore";
        if (checkpoint) {
            if (write || restore || ++i == argc) throw std::invalid_argument("Expected one restore on check");
        }
        bool decode = std::string_view(argv[i]) == "--decode";
        if (decode && (cuts.empty() || ++i == argc))
            throw std::invalid_argument("Decode requires a previous split and an end position");
        auto n = number(argv[i]);
        if (n >= ids.size() || (!cuts.empty() && n <= cuts.back().end)) throw std::invalid_argument("Bad split");
        if (checkpoint) restore = n;
        cuts.push_back({n, decode});
    }

    auto model = rdna::ModelManifest::load(cfg.model_dir);
    auto engine = rdna::create_engine(model, cfg);
    for (auto [n, decode] : cuts) {
        auto prefix = std::span(ids).first(n);
        auto start = engine->current_pos();
        if (decode) {
            for (auto end = start + 1; end <= n; ++end)
                check_output(*engine, engine->decode(prefix.first(end)));
            std::cout << "decode_start=" << start << " decode_end=" << n << '\n';
        } else {
            check_output(*engine, engine->prefill(prefix, start));
        }
        if (n == restore) check_restore(*engine, prefix, ids[n]);
    }
    auto logits = engine->prefill(ids, engine->current_pos());
    check_output(*engine, logits);
    auto snap = engine->snapshot();
    auto invalid = std::ranges::count_if(logits, [](float x) { return !std::isfinite(x); });
    std::cout << "val_errors=" << engine->validation_errors() << " non_finite=" << invalid
              << " winner=" << std::max_element(logits.begin(), logits.end()) - logits.begin() << '\n';
    if (engine->validation_errors() || invalid || snap.token_history != ids || snap.pos != ids.size() ||
        logits.size() != model.vocab_size || snap.state.empty()) return 1;
    if (write && !fs::create_directory(dir)) throw std::runtime_error("Cannot create reference");
    auto verify = [&](std::string name, auto values) {
        auto file = dir / (name + ".bin");
        auto data = std::as_bytes(values);
        if (write) {
            std::ofstream out(file, std::ios::binary);
            out.write(reinterpret_cast<const char *>(data.data()), data.size());
            out.close();
            if (!out) throw std::runtime_error("Reference write failed");
            return true;
        }
        std::vector<std::byte> ref(data.size());
        if (fs::file_size(file) != ref.size() ||
            !std::ifstream(file, std::ios::binary).read(reinterpret_cast<char *>(ref.data()), ref.size()))
            throw std::runtime_error("Wrong reference size");
        auto first = std::mismatch(data.begin(), data.end(), ref.begin()).first;
        std::cout << name << "_bytes=" << data.size() << " equal=" << (first == data.end());
        if (first != data.end()) std::cout << " first_diff_byte=" << first - data.begin();
        std::cout << '\n';
        return first == data.end();
    };
    if (!verify("tokens", std::span(ids))) throw std::runtime_error("Different prompt");
    bool exact = verify("logits", logits);
    exact &= verify("state", std::span(snap.state));
    return exact ? 0 : 1;
} catch (const std::exception &e) {
    std::cerr << e.what() << '\n';
    return 2;
}

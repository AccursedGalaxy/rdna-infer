#include "engine.hpp"
#include "spec_decode.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>

namespace {
using namespace rdna;
using Ids = std::vector<uint32_t>;
using Row = std::span<const float>;
constexpr size_t vocab = 262144;

void check(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

uint64_t read_bytes() {
    std::ifstream in("/proc/self/io");
    uint64_t value;
    std::string key;
    while (in >> key >> value)
        if (key == "read_bytes:")
            return value;
    throw std::runtime_error("Missing read_bytes");
}

bool compare(const char *test, Row got, Row ref) {
    check(got.size() == ref.size(), "Invalid logits length");
    size_t errors = 0, flips = 0;
    float max_abs = 0;
    double xy = 0, xx = 0, yy = 0;
    for (size_t i = 0; i < got.size(); ++i) {
        check(std::isfinite(got[i]) && std::isfinite(ref[i]), "Nonfinite logits");
        errors += std::memcmp(&got[i], &ref[i], 4) != 0;
        max_abs = std::max(max_abs, std::abs(got[i] - ref[i]));
        xy += double(got[i]) * ref[i];
        xx += double(got[i]) * got[i];
        yy += double(ref[i]) * ref[i];
    }
    for (size_t i = 0; i < got.size(); i += vocab) {
        auto best = [](Row x) { return std::ranges::max_element(x) - x.begin(); };
        auto a = best(got.subspan(i, vocab)), b = best(ref.subspan(i, vocab));
        if (a != b)
            ++flips;
        size_t changed = 0;
        for (size_t j = i; j < i + vocab; ++j)
            changed += std::memcmp(&got[j], &ref[j], 4) != 0;
        std::cout << test << " row=" << i / vocab << " winner=" << a << " expected=" << b << " changed=" << changed
                  << '\n';
    }
    std::cout << test << " different=" << errors << " greedy_mismatch=" << flips << " max_abs=" << max_abs
              << " cosine=" << xy / std::sqrt(xx * yy) << std::endl;
    return !errors;
}

int run(const char *root, const char *capture, const char *mtp) {
    EngineConfig cfg;
    cfg.model_dir = root;
    cfg.max_context = 4096;
    cfg.validation = true;
    if (mtp) {
        cfg.mtp_dir = mtp;
        cfg.mtp_ngram = std::getenv("RDNA_TEST_HYBRID") != nullptr;
        cfg.spec_max_k = cfg.mtp_ngram ? 8 : 3;
    }
    cfg.vram_reserve_mb = 2304;
    auto model = ModelManifest::load(root);
    check(model.arch == "nemochonk", "Expected a Nano model");
    std::vector<float> ref(5 * vocab), actual;
    std::ifstream in(capture, std::ios::binary);
    check(in.read(reinterpret_cast<char *>(ref.data()), ref.size() * 4) && in.peek() == EOF, "Invalid reference file");
    auto engine = create_engine(model, cfg);
    Ids ids{1};
    auto append = [&](Row row) {
        check(row.size() == vocab, "Wrong vocabulary");
        actual.insert(actual.end(), row.begin(), row.end());
    };
    append(engine->prefill(ids, 0));
    auto snap = engine->snapshot();
    auto before = read_bytes();
    for (size_t i = 0; i < 4; ++i) {
        auto row = Row(ref).subspan(i * vocab, vocab);
        ids.push_back(std::ranges::max_element(row) - row.begin());
        append(engine->decode(ids));
    }
    auto disk = read_bytes() - before;
    std::cout << "decode_read_bytes=" << disk << std::endl;
    bool ok = compare("reference", actual, ref);
    engine->restore(snap);
    before = read_bytes();
    for (size_t i = 2; i <= ids.size(); ++i) {
        auto row = engine->decode(std::span(ids).first(i));
        check(row.size() == vocab && std::memcmp(row.data(), actual.data() + (i - 1) * vocab, vocab * 4) == 0,
              "Warm replay differs from first decode");
    }
    auto warm = read_bytes() - before;
    std::cout << "warm_decode_read_bytes=" << warm << std::endl;
    const bool streamed = engine->stats().l3_reads != 0;
    ok &= streamed || warm == 0;
    auto result = engine->prefill(ids, 0);
    ok &= compare("split", result, Row(actual).last(vocab));
    engine->restore(snap);
    ok &= compare("prefix", engine->prefill(ids, 1), Row(actual).last(vocab));
    for (uint32_t accepted : {0, 1, 2, 3}) {
        engine->restore(snap);
        auto rows = engine->verify_draft(ids, 3);
        ok &= compare("verify", rows, Row(actual).subspan(vocab));
        engine->commit_verified(accepted);
        check(engine->current_pos() == 2 + accepted, "Bad rollback position");
        auto committed = engine->snapshot();
        if (mtp) {
            auto draft = engine->draft_mtp(42, 3);
            Ids copy(draft.begin(), draft.end());
            engine->restore(committed);
            check(std::ranges::equal(copy, engine->draft_mtp(42, 3)), "Restored draft differs");
            engine->prefill(std::span(ids).first(2 + accepted), 0);
            check(engine->snapshot().state == committed.state, "Committed snapshot differs from serial prefix");
            engine->restore(committed);
        }
        if (accepted < 3)
            ok &= compare("rollback", engine->prefill(ids, 2 + accepted), Row(actual).last(vocab));
    }
    if (mtp) {
        SamplingParams p;
        p.temperature = 0;
        std::mt19937_64 rng(1);
        auto generate = [&](uint32_t k, Ids prompt) {
            auto logits = engine->prefill(prompt, 0);
            decode_tokens(
                *engine, prompt, logits, p, rng, 24, k, true, [] { return std::optional<uint32_t>{}; },
                [](uint32_t) { return false; });
            check(engine->current_pos() == prompt.size(), "Missing committed tail");
            return prompt;
        };
        auto serial = generate(0, {1, 42, 93});
        unsigned repeat = 0;
        for (auto k : {1, 2, 3, 3}) {
            auto prior = engine->stats();
            auto reads = read_bytes();
            check(generate(k, {1, 42, 93}) == serial, "MTP differs from serial greedy");
            auto bytes = read_bytes() - reads;
            auto after = engine->stats();
            check(after.spec_drafted > prior.spec_drafted, "No MTP drafts");
            std::cout << "mtp_k=" << k << " greedy_exact=" << serial.size() - 3
                      << " drafted=" << after.spec_drafted - prior.spec_drafted
                      << " accepted=" << after.spec_accepted - prior.spec_accepted << " read_bytes=" << bytes
                      << std::endl;
            if (++repeat == 4 && !streamed)
                check(!bytes, "Steady-state MTP read storage");
        }
        if (cfg.mtp_ngram) {
            Ids replay = serial;
            replay.insert(replay.end(), serial.begin(), serial.begin() + 8);
            auto plain = generate(0, replay);
            check(generate(8, replay) == plain, "Hybrid differs from serial greedy");
            auto first = std::span(serial).first(10);
            engine->prefill(first.first(1), 0);
            std::vector<float> rows;
            for (size_t i = 2; i <= 10; ++i) {
                auto row = engine->decode(first.first(i));
                rows.insert(rows.end(), row.begin(), row.end());
            }
            for (uint32_t k = 4; k <= 8; ++k) {
                engine->prefill(first.first(1), 0);
                auto got = engine->verify_draft(first.first(k + 2), k);
                ok &= compare("hybrid", got, Row(rows).first((k + 1) * vocab));
                engine->commit_verified(k);
            }
        }
    }
    if (std::getenv("RDNA_NANO_LONG_CHECK")) {
        Ids prompt(512);
        for (size_t i = 0; i < prompt.size(); ++i)
            prompt[i] = ids[i % ids.size()];
        auto whole = engine->prefill(prompt, 0);
        std::vector<float> expected(whole.begin(), whole.end());
        engine->prefill(std::span(prompt).first(509), 0);
        ok &= compare("chunk512", engine->prefill(prompt, 509), expected);
        for (size_t end = 64; end < 512; end += 64)
            engine->prefill(std::span(prompt).first(end), end - 64);
        ok &= compare("chunk64", engine->prefill(prompt, 448), expected);
    }
    std::cout << "val_errors=" << engine->validation_errors() << " non_finite=0\n";
    return ok && !engine->validation_errors() ? 0 : 1;
}
} // namespace

int main(int argc, char **argv) {
    try {
        check(argc == 3 || argc == 4, "Expected a packed Nano directory, five-row FP32 capture and optional MTP pack");
        return run(argv[1], argv[2], argc == 4 ? argv[3] : nullptr);
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}

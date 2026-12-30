#include "chat.hpp"
#include "image.hpp"
#include "phase2_capture.hpp"
#include "prefix_cache.hpp"
#include "spec_decode.hpp"
#include "server.hpp"

#include <bit>
#include <charconv>
#include <csignal>
#include <iostream>
#include <sstream>

namespace {
using namespace rdna;
namespace fs = std::filesystem;
using Tokens = std::vector<uint32_t>;

struct Options {
    EngineConfig config;
    ServerConfig server;
    uint32_t prefix_cache_mb = 2048;
    ChatRequest chat;
    SamplingParams sampling;
    bool interactive = false, raw = false, stats = false, help = false;
    uint32_t max_tokens = 512, steps = 1;
    std::optional<std::string> prompt;
    std::string system;
    std::vector<fs::path> images;
    std::string image_detail = "auto";
    fs::path parity, compare, prefill_reference;
    bool decode_from_checkpoint = false;
};

template <class T> T number(std::string_view text) {
    T value{};
    auto end = text.data() + text.size();
    auto result = std::from_chars(text.data(), end, value);
    if (result.ec != std::errc{} || result.ptr != end || !std::isfinite(value))
        throw std::invalid_argument("Invalid number " + std::string(text));
    return value;
}

Options parse(int argc, char **argv) {
    Options o;
    bool serving = std::string_view(argv[1]) == "serve";
    o.config.model_dir = argv[2];
    auto &s = o.sampling;
    s.temperature = 1.0f;
    s.top_p = 0.95f;
    s.top_k = 20;
    s.seed = std::random_device{}();
    bool steps = false, chunk = false;
    for (int i = 3; i < argc; ++i) {
        std::string arg = argv[i];
        auto next = [&]() {
            if (++i == argc) throw std::invalid_argument("Missing value for " + arg);
            return argv[i];
        };
        if (arg == "--help" || arg == "-h") {
            o.help = true;
            return o;
        }
        if (arg == "--ctx")
            o.config.max_context = number<uint32_t>(next());
        else if (arg == "--chunk") {
            o.config.prefill_chunk = number<uint32_t>(next());
            chunk = true;
        } else if (arg == "--stable-prefill")
            o.config.stable_prefill = true;
        else if (arg == "--legacy-prefill")
            o.config.stable_prefill = false;
        else if (arg == "--vram-reserve-mb")
            o.config.vram_reserve_mb = number<uint32_t>(next());
        else if (arg == "--reasoning-effort")
            o.chat.reasoning_effort = next();
        else if (arg == "--no-think")
            o.chat.enable_thinking = false;
        else if (arg == "--validate")
            o.config.validation = true;
        else if (arg == "--spec-max-k")
            o.config.spec_max_k = number<uint32_t>(next());
        else if (arg == "--mtp" || arg == "--mtp-ngram") {
            o.config.mtp_dir = next();
            o.config.mtp_ngram = arg == "--mtp-ngram";
        } else if (arg == "--no-spec")
            o.config.spec_max_k = 0;
        else if (arg == "--stats")
            o.stats = true;
        else if (serving) {
            if (arg == "--host")
                o.server.host = next();
            else if (arg == "--port")
                o.server.port = number<uint16_t>(next());
            else if (arg == "--api-key")
                o.server.api_key = next();
            else if (arg == "--cors-origin")
                o.server.cors_origin = next();
            else if (arg == "--prefix-cache-mb")
                o.prefix_cache_mb = number<uint32_t>(next());
            else if (arg == "--temp")
                o.server.default_temperature = number<float>(next());
            else if (arg == "--presence-penalty")
                o.server.default_presence_penalty = number<float>(next());
            else if (arg == "--frequency-penalty")
                o.server.default_frequency_penalty = number<float>(next());
            else if (arg == "--no-think-loop-breaker")
                o.server.think_loop_breaker = false;
            else
                throw std::invalid_argument("Unknown serve option " + arg);
        } else if (arg == "-p" || arg == "--prompt")
            o.prompt = next();
        else if (arg == "--system")
            o.system = next();
        else if (arg == "--image")
            o.images.emplace_back(next());
        else if (arg == "--image-detail")
            o.image_detail = next();
        else if (arg == "-i" || arg == "--interactive")
            o.interactive = true;
        else if (arg == "--max-tokens")
            o.max_tokens = number<uint32_t>(next());
        else if (arg == "--temp")
            s.temperature = number<float>(next());
        else if (arg == "--top-p")
            s.top_p = number<float>(next());
        else if (arg == "--top-k")
            s.top_k = number<uint32_t>(next());
        else if (arg == "--min-p")
            s.min_p = number<float>(next());
        else if (arg == "--repeat-penalty")
            s.repeat_penalty = number<float>(next());
        else if (arg == "--presence-penalty")
            s.presence_penalty = number<float>(next());
        else if (arg == "--frequency-penalty")
            s.frequency_penalty = number<float>(next());
        else if (arg == "--repeat-last-n")
            s.repeat_last_n = number<uint32_t>(next());
        else if (arg == "--seed")
            s.seed = number<uint64_t>(next());
        else if (arg == "--raw")
            o.raw = true;
        else if (arg == "--parity-tokens")
            o.parity = next();
        else if (arg == "--compare-ckpt")
            o.compare = next();
        else if (arg == "--compare-prefill")
            o.prefill_reference = next();
        else if (arg == "--decode-from-ckpt")
            o.decode_from_checkpoint = true;
        else if (arg == "--steps") {
            steps = true;
            o.steps = number<uint32_t>(next());
        } else
            throw std::invalid_argument("Unknown option " + arg);
    }
    if (!chunk && !o.config.stable_prefill) o.config.prefill_chunk = 256;
    if (serving) {
        if (o.server.default_temperature < 0 || o.server.default_presence_penalty < -2 ||
            o.server.default_presence_penalty > 2 || o.server.default_frequency_penalty < -2 ||
            o.server.default_frequency_penalty > 2)
            throw std::invalid_argument("Invalid default sampling parameters");
        o.server.default_reasoning_effort = o.chat.reasoning_effort.value_or("high");
        o.server.default_enable_thinking = o.chat.enable_thinking;
        o.server.spec_max_k = o.config.spec_max_k;
        o.server.stats = o.stats;
        return o;
    }
    if (s.temperature < 0 || s.min_p < 0 || s.min_p > 1 || s.top_p < 0 || s.top_p > 1 ||
        s.repeat_penalty <= 0 || s.presence_penalty < -2 || s.presence_penalty > 2 ||
        s.frequency_penalty < -2 || s.frequency_penalty > 2)
        throw std::invalid_argument("Invalid sampling parameters");
    if (o.parity.empty() && (steps || !o.compare.empty() || !o.prefill_reference.empty()))
        throw std::invalid_argument("Parity options require --parity-tokens");
    if (o.decode_from_checkpoint && (o.compare.empty() || !o.steps || !o.prefill_reference.empty()))
        throw std::invalid_argument("--decode-from-ckpt requires --compare-ckpt and decode steps only");
    if (o.parity.empty() && !o.interactive && !o.prompt)
        throw std::invalid_argument("Supply a prompt with -p or use -i");
    return o;
}

void report(const Engine &engine, const EngineStats &before) {
    auto s = engine.stats();
    auto rate = [](uint64_t count, double ms) { return ms > 0 ? 1000 * count / ms : 0; };
    auto p = s.prefill_tokens - before.prefill_tokens, d = s.decode_tokens - before.decode_tokens;
    double pm = s.prefill_ms - before.prefill_ms, dm = s.decode_ms - before.decode_ms;
    std::cerr << "prefill_tokens=" << p << " prefill_ms=" << pm << " prefill_tok_s=" << rate(p, pm)
              << " decode_tokens=" << d << " decode_ms=" << dm << " decode_tok_s=" << rate(d, dm)
              << " cached_prefix_tokens=" << s.cached_prefix_tokens << " cache_slots=" << s.cache_slots
              << " lru_hits=" << s.lru_hits - before.lru_hits
              << " lru_misses=" << s.lru_misses - before.lru_misses
              << " free_vram_mib=" << (s.free_vram_bytes >> 20);
    if (s.l3_reads)
        std::cerr << " l2_hits=" << s.l2_hits - before.l2_hits
                  << " l3_misses=" << s.l3_reads - before.l3_reads
                  << " expert_read_bytes=" << s.expert_read_bytes - before.expert_read_bytes
                  << " expert_dma_bytes=" << s.expert_dma_bytes - before.expert_dma_bytes
                  << " pf_nvme_wait_ms=" << s.nvme_wait_ms - before.nvme_wait_ms
                  << " pf_l1_useful=" << s.useful[0] - before.useful[0] << "/" << s.predicted[0] - before.predicted[0]
                  << " pf_l2_useful=" << s.useful[1] - before.useful[1] << "/" << s.predicted[1] - before.predicted[1];
    if (s.spec_drafted > before.spec_drafted)
        std::cerr << " spec_steps=" << s.spec_steps - before.spec_steps
                  << " spec_drafted=" << s.spec_drafted - before.spec_drafted
                  << " spec_accepted=" << s.spec_accepted - before.spec_accepted
                  << " mtp_ms=" << s.mtp_ms - before.mtp_ms;
    std::cerr << '\n';
}

template <class T> std::vector<T> binary(const fs::path &path, size_t count) {
    if (fs::file_size(path) != count * sizeof(T)) throw std::runtime_error("Wrong size for " + path.string());
    std::vector<T> data(count);
    if (!std::ifstream(path, std::ios::binary).read(reinterpret_cast<char *>(data.data()), count * sizeof(T)))
        throw std::runtime_error("Cannot read " + path.string());
    return data;
}

Tokens read_tokens(const fs::path &path, uint32_t limit, Tokens &boundaries) {
    auto bytes = fs::file_size(path);
    if (bytes > uint64_t(limit + 1) * 32) throw std::length_error("Token file too large");
    if (path.extension() == ".bin") return binary<uint32_t>(path, bytes / 4);
    std::ifstream in(path);
    Tokens ids;
    if (path.extension() == ".json") {
        auto array = json::parse(std::string(std::istreambuf_iterator<char>(in), {}));
        for (auto &v : array.get<json::Value::Array>()) {
            auto id = v.get<int64_t>();
            if (!std::in_range<uint32_t>(id)) throw std::invalid_argument("Invalid token ID");
            ids.push_back(id);
        }
    } else {
        // The probe splits a chunk when the capture switches batch arithmetic.
        std::string line, word;
        int previous = 0;
        while (std::getline(in, line)) {
            std::istringstream row(line);
            auto first = ids.size();
            while (row >> word) ids.push_back(number<uint32_t>(word));
            auto count = ids.size() - first;
            if (!count) continue;
            int mode = count == 1 ? 1 : count <= 8 ? 2 : 3;
            if (previous && previous != mode) boundaries.push_back(first);
            previous = mode;
        }
        if (!in.eof()) throw std::runtime_error("Cannot read token file");
    }
    return ids;
}

bool parity(Engine &engine, const Options &o) {
    Tokens boundaries;
    auto ids = read_tokens(o.parity, engine.max_context(), boundaries);
    bool compare = !o.compare.empty();
    // Swift tokens.bin includes the first generated ID after the prompt.
    if (compare && fs::equivalent(o.parity, o.compare / "tokens.bin") && !ids.empty()) ids.pop_back();
    if (ids.empty() || ids.size() + o.steps > engine.max_context())
        throw std::invalid_argument("Empty prompt or parity run exceeds context");
    Tokens expected;
    if (compare) {
        expected = binary<uint32_t>(o.compare / "tokens.bin", ids.size() + 1);
        if (!std::equal(ids.begin(), ids.end(), expected.begin()))
            throw std::invalid_argument("Capture prompt differs");
        if (o.steps) {
            auto file = o.compare / "greedy.bin";
            size_t count = fs::file_size(file) / 4;
            if (count < o.steps) throw std::invalid_argument("Insufficient reference steps");
            auto greedy = binary<uint32_t>(file, count);
            expected.insert(expected.end(), greedy.begin(), greedy.end());
        }
    }
    std::span<const float> logits;
    if (o.decode_from_checkpoint) {
        engine.restore(decode_checkpoint(o.compare, ids));
        ids.push_back(expected[ids.size()]);
        logits = engine.decode(ids);
    } else {
        for (auto end : boundaries) engine.prefill(std::span(ids).first(end), engine.current_pos());
        logits = engine.prefill(ids, engine.current_pos());
    }
    bool exact = true;
    for (uint32_t i = o.decode_from_checkpoint; i <= o.steps; ++i) {
        auto winner = uint32_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
        if (engine.greedy_token() != winner) throw std::runtime_error("GPU winner differs from logits");
        std::cout << (i ? "decode" : "prefill") << " pos=" << ids.size() << " token=" << winner;
        if (compare || (!i && !o.prefill_reference.empty())) {
            auto name = !i       ? "prompt_logits.bin"
                        : i == 1 ? "logits.bin"
                                 : "logits-" + std::to_string(i - 1) + ".bin";
            auto file = !i && !o.prefill_reference.empty() ? o.prefill_reference : o.compare / name;
            auto ref = binary<float>(file, logits.size());
            auto ordered = [](float x) {
                auto bits = std::bit_cast<uint32_t>(x);
                return bits >> 31 ? ~bits : (bits ^ 0x80000000u);
            };
            uint32_t mismatches = 0, max_ulp = 0, invalid = 0;
            for (size_t j = 0; j < ref.size(); ++j) {
                uint32_t a = ordered(ref[j]), b = ordered(logits[j]);
                mismatches += a != b;
                max_ulp = std::max(max_ulp, std::max(a, b) - std::min(a, b));
                invalid += !std::isfinite(ref[j]) || !std::isfinite(logits[j]);
            }
            auto target = compare ? expected[ids.size()]
                                  : uint32_t(std::max_element(ref.begin(), ref.end()) - ref.begin());
            exact &= !mismatches && !invalid && winner == target;
            std::cout << " expected=" << target << " bit_mismatches=" << mismatches << " max_ulp=" << max_ulp
                      << " non_finite=" << invalid;
        }
        std::cout << '\n';
        if (i == o.steps) break;
        // Keep subsequent comparisons on the captured token sequence even after a mismatch.
        ids.push_back(compare ? expected[ids.size()] : winner);
        logits = engine.decode(ids);
    }
    if (compare || !o.prefill_reference.empty()) std::cout << "exact=" << exact << '\n';
    return exact;
}

static_assert(std::atomic<Server *>::is_always_lock_free && std::atomic<bool>::is_always_lock_free);
std::atomic<Server *> active_server{nullptr};

void stop_server(int) {
    if (auto server = active_server.load()) server->stop();
}

void serve(Engine &engine, const Options &o) {
    const auto &m = engine.manifest();
    Tokenizer tokenizer(o.config.model_dir / m.tokenizer_file);
    if (tokenizer.vocab_size() != m.vocab_size) throw std::invalid_argument("Tokenizer size differs");
    PrefixCache cache(size_t(o.prefix_cache_mb) << 20);
    Server server(engine, tokenizer, cache, o.server);
    auto stats = engine.stats();
    auto host = o.server.host;
    if (host.find(':') != std::string::npos) host = "[" + host + "]";
    if (std::signal(SIGINT, stop_server) == SIG_ERR || std::signal(SIGTERM, stop_server) == SIG_ERR)
        throw std::runtime_error("Cannot install shutdown handlers");
    active_server = &server;
    std::cerr << "Listening on http://" << host << ':' << server.bound_port() << " model=" << m.name
              << " max_context=" << engine.max_context() << " cache_slots=" << stats.cache_slots
              << " free_vram_mib=" << (stats.free_vram_bytes >> 20) << '\n';
    try {
        server.run();
    } catch (...) {
        active_server = nullptr;
        throw;
    }
    active_server = nullptr;
}

void generate(Engine &engine, const Options &o) {
    const auto &m = engine.manifest();
    Tokenizer tokenizer(o.config.model_dir / m.tokenizer_file);
    if (tokenizer.vocab_size() != m.vocab_size) throw std::invalid_argument("Tokenizer size differs");
    std::mt19937_64 rng(o.sampling.seed);
    PrefixCache cache(o.interactive ? size_t{2} << 30 : 0);
    Tokens ids;
    auto append = [&](const Tokens &part) { ids.insert(ids.end(), part.begin(), part.end()); };
    auto prompt = o.prompt;
    bool images_consumed = false;
    do {
        if (!prompt) {
            std::cerr << "> " << std::flush;
            std::string line;
            if (!std::getline(std::cin, line)) break;
            if (line.empty()) continue;
            prompt = std::move(line);
        }
        std::vector<ImageSpan> image_spans;
        std::vector<std::vector<float>> image_embds;
        if (o.raw) {
            if (!o.images.empty()) throw std::invalid_argument("--image cannot be combined with --raw");
            if (ids.empty()) {
                if (m.add_bos_token && m.bos_token_id >= 0) ids.push_back(m.bos_token_id);
                if (!o.system.empty()) append(tokenizer.encode(o.system + "\n"));
            }
            append(tokenizer.encode(*prompt));
        } else {
            std::vector<ChatMessage> messages;
            if (ids.empty() && !o.system.empty()) messages.push_back({"system", o.system});
            ChatMessage user_msg{"user", *prompt};
            if (!images_consumed && !o.images.empty()) {
                if (!engine.supports_vision())
                    throw std::runtime_error("Model bundle has no vision weights (pack mmproj with tools/pack_slab.py --mmproj-only)");
                VisionPreprocConfig vcfg{};
                if (m.vision_params) {
                    const auto &vp = *m.vision_params;
                    if (auto p = vp.find("patch_size"); p && p->is<int64_t>()) vcfg.patch_size = uint32_t(p->get<int64_t>());
                    if (auto p = vp.find("spatial_merge_size"); p && p->is<int64_t>())
                        vcfg.spatial_merge = uint32_t(p->get<int64_t>());
                    if (auto p = vp.find("image_min_pixels"); p && p->is<int64_t>())
                        vcfg.min_pixels = uint64_t(p->get<int64_t>());
                    if (auto p = vp.find("image_max_pixels"); p && p->is<int64_t>())
                        vcfg.max_pixels = uint64_t(p->get<int64_t>());
                }
                vcfg = vision_budget(vcfg, o.image_detail);
                for (const auto &img_path : o.images) {
                    std::ifstream raw_in(img_path, std::ios::binary | std::ios::ate);
                    if (!raw_in) throw std::runtime_error("Cannot open image: " + img_path.string());
                    auto sz = raw_in.tellg();
                    std::vector<uint8_t> raw(static_cast<size_t>(sz));
                    raw_in.seekg(0);
                    raw_in.read(reinterpret_cast<char *>(raw.data()), sz);
                    auto rgb = decode_image_bytes(raw);
                    auto prep = prepare_qwen_image(rgb, raw, vcfg);
                    user_msg.images.push_back(ChatImagePart{0, prep.n_tokens, prep.grid_w, prep.grid_h, prep.key_hash});
                    auto t0 = std::chrono::steady_clock::now();
                    image_embds.push_back(engine.encode_image(prep));
                    if (o.stats) {
                        double vit_ms = std::chrono::duration<double, std::milli>(
                                            std::chrono::steady_clock::now() - t0)
                                            .count();
                        std::cerr << "vision_img=" << prep.width << "x" << prep.height
                                  << " grid=" << prep.grid_w << "x" << prep.grid_h
                                  << " patches=" << prep.n_patches << " vis_tokens=" << prep.n_tokens
                                  << " vit_ms=" << vit_ms << '\n';
                    }
                }
                images_consumed = true;
            }
            messages.push_back(std::move(user_msg));
            auto chat = o.chat;
            if (!m.chat_format.empty()) chat.format = m.chat_format;
            auto turn = tokenize_chat(tokenizer, messages, {}, chat, nullptr, &image_spans);
            for (size_t i = 0; i < image_spans.size(); ++i) image_spans[i].embeddings = image_embds[i].data();
            if (ids.empty())
                ids = std::move(turn);
            else {
                // Preserve the exact generated IDs, including whitespace and thinking tokens.
                const bool nano = m.chat_format == "nemochonk";
                append(tokenizer.encode(nano ? "</s>" : "<|im_end|>\n", true));
                auto start = tokenizer.encode(nano ? "[INST]" : "<|im_start|>user", true);
                auto user = std::search(turn.begin(), turn.end(), start.begin(), start.end());
                if (user == turn.end()) throw std::logic_error("Missing chat turn");
                ids.insert(ids.end(), user, turn.end());
            }
        }
        prompt.reset();
        auto before = engine.stats();
        auto logits = image_spans.empty() ? cache.prefill(engine, ids)
                                          : engine.prefill_multimodal(ids, image_spans, 0);
        StreamingDecoder decoder(tokenizer);
        decode_tokens(engine, ids, logits, o.sampling, rng, o.max_tokens, o.config.spec_max_k, false,
                      [] { return std::optional<uint32_t>{}; },
                      [&](uint32_t id) {
                          std::cout << decoder.push(id) << std::flush;
                          return false;
                      });
        std::cout << decoder.finish() << '\n' << std::flush;
        cache.record_live(std::span(ids).first(engine.current_pos()));
        if (o.stats) report(engine, before);
        if (ids.size() == engine.max_context()) {
            std::cerr << "Context limit reached\n";
            break;
        }
    } while (o.interactive);
}
void usage(std::ostream &out) {
    out << R"(Usage: rdna-infer run <model-dir> (-p TEXT | -i) [options]
       rdna-infer serve <model-dir> [options]

Use the packed directory containing manifest.json. See docs/AGENT_SETUP.md
for packing and optional thermal-guard usage (scripts/safe_gpu_run.sh).

run
  -p, --prompt TEXT   -i, --interactive   --system TEXT   --raw
  --image FILE (repeatable)   --image-detail low|auto|high
  --max-tokens N   --top-p F   --top-k N   --min-p F   --seed N
  --repeat-penalty F   --repeat-last-n N
  --parity-tokens FILE   --steps N   --compare-ckpt DIR
  --compare-prefill FILE   --decode-from-ckpt

serve
  --host HOST   --port PORT   --api-key KEY   --cors-origin ORIGIN
  --prefix-cache-mb N   --no-think-loop-breaker

Both commands
  --ctx N   --chunk N   --vram-reserve-mb N   --stats   --validate
  --temp F   --presence-penalty F   --frequency-penalty F
  --reasoning-effort off|low|high|xhigh   --no-think   (Nano uses low|high|max)
  --spec-max-k N (default 8, 0 disables)   --no-spec
  --mtp DIR (Nano companion pack, up to 3 draft tokens)
  --mtp-ngram DIR (Nano, prefer matching code spans and otherwise draft one token)
  --stable-prefill (default chunk 512)   --legacy-prefill (chunk 256)
  -h, --help
)";
}
} // namespace

int main(int argc, char **argv) {
    const std::string_view command = argc > 1 ? argv[1] : "";
    const bool serving = command == "serve";
    const auto help = [](std::string_view arg) { return arg == "-h" || arg == "--help"; };
    if (help(command) || ((serving || command == "run") && argc > 2 && help(argv[2]))) {
        usage(std::cout);
        return 0;
    }
    if (argc == 1) {
        usage(std::cerr);
        return 2;
    }
    try {
        Options o;
        try {
            if (!serving && command != "run")
                throw std::invalid_argument("Unknown command " + std::string(command));
            if (argc < 3 || !*argv[2] || argv[2][0] == '-')
                throw std::invalid_argument("Expected a packed model directory after " + std::string(command));
            o = parse(argc, argv);
        } catch (const std::invalid_argument &e) {
            std::cerr << "rdna-infer: " << e.what() << ". Try rdna-infer --help\n";
            return 2;
        }
        if (o.help) {
            usage(std::cout);
            return 0;
        }
        auto model = ModelManifest::load(o.config.model_dir);
        if (!model.chat_format.empty()) o.chat.format = model.chat_format;
        o.chat.effort();
        auto engine = create_engine(model, o.config);
        bool ok = true;
        if (serving) {
            serve(*engine, o);
        } else if (!o.parity.empty()) {
            ok = parity(*engine, o);
            if (o.stats) report(*engine, {});
        } else
            generate(*engine, o);
        auto errors = engine->validation_errors();
        if (o.config.validation || !o.parity.empty()) std::cerr << "val_errors=" << errors << '\n';
        return ok && !errors ? 0 : 1;
    } catch (const std::exception &e) {
        std::cerr << "rdna-infer: " << e.what() << '\n';
        return 1;
    }
}

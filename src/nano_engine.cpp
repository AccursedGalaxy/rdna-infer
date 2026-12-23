#include "engine.hpp"
#include "copy_pool.hpp"
#include "io_uring_reader.hpp"
#include "nano_cache.hpp"
#include "vk_compute.hpp"

#include <chrono>
#include <charconv>
#include <ctime>
#include <iostream>
#include <map>
#include <tuple>

namespace rdna {
namespace {

namespace fs = std::filesystem;
using Clock = std::chrono::steady_clock;
using Args = std::array<u32, 12>;
constexpr u32 mib = 1u << 20, stride = 256u << 10, vocab = 262144;
constexpr u32 conv = 16896 * 3, state = conv + 24 * 128 * 64, checkpoint = 32 * state;
constexpr u32 storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
constexpr u32 coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr u32 host = coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
constexpr u32 local = coherent | VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
constexpr auto cs = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
constexpr auto rw = VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT;

double elapsed(Clock::time_point t) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
}

uint64_t remaining(uint64_t a, uint64_t b) {
    return a > b ? a - b : 0;
}

u32 setting(const char *key, u32 fallback, u32 limit) {
    auto str = std::getenv(key);
    if (!str)
        return fallback;
    u32 value;
    auto end = str + std::strlen(str);
    auto result = std::from_chars(str, end, value);
    if (result.ec != std::errc{} || result.ptr != end || value > limit)
        throw std::invalid_argument(std::string("Invalid ") + key);
    return value;
}

using Pages = std::unique_ptr<std::byte, decltype(&std::free)>;
Pages pages(size_t bytes) {
    auto p = static_cast<std::byte *>(std::aligned_alloc(4096, bytes));
    if (!p)
        throw std::bad_alloc();
    return {p, std::free};
}

struct Stream {
    static constexpr uint64_t bytes = NanoStreamCache::stride;
    static constexpr u32 none = NanoStreamCache::absent;
    struct Forecast {
        u32 layer = 40, count = 0;
        std::array<u32, 512> offsets{};
        std::array<u32, 512> horizon{};
        Pages memory{nullptr, std::free};
        IoUringBankReader reader;
    };
    NanoStreamCache cache;
    u32 pins = setting("RDNA_NANO_PINS", 0, 2);
    u32 split = setting("RDNA_NANO_PROTECTED", 60, 100);
    u32 host_split = setting("RDNA_NANO_HOST_PROTECTED", 70, 100);
    u32 ahead = setting("RDNA_NANO_HORIZONS", 0, 2);
    u32 budget = setting("RDNA_NANO_READS", 8, 32);
    u32 gtt_slots{}, ordinal{};
    std::array<u32, 40> pinned{};
    std::vector<Buffer> buffers;
    static constexpr u32 window = 32;
    std::vector<std::byte *> mapped;
    Pages memory{nullptr, std::free}, bounce{nullptr, std::free};
    CopyPool copies;
    std::array<Forecast, 3> forecasts;
    IoUringBankReader reader;
    bool failed = false;
    void close() {
        reader.close_all();
        for (auto &f : forecasts)
            f.reader.close_all();
    }
};

struct Nano final : Engine, Compute {
    struct Tensor {
        u32 at, bytes, type;
    };
    struct Layer {
        Buffer buffer{};
        std::vector<std::byte> ram;
        std::array<Tensor, 2> plane{};
    };
    ModelManifest model;
    EngineConfig config;
    NanoCache cache;
    std::unique_ptr<Stream> stream;
    std::string embedding_hash, projection_hash;
    std::array<Layer, 40> layers;
    std::map<std::string, Tensor> tensors;
    std::map<std::tuple<std::string, u32, u32, u32, u32, u32>, VkPipeline> pipes;
    ExpertPool pool_buffers{};
    Buffer history{}, stage{}, output{};
    std::byte *staging{};
    float *data{}, *logits{};
    std::vector<unsigned char> embeddings;
    std::vector<int8_t> mtp_embeddings;
    std::array<u32, 3> proposals{};
    u32 active{}, h_at{};
    std::vector<u32> tokens;
    EngineStats counters;
    VkSemaphore copied{};
    VkCommandBuffer cmd{};
    std::vector<VkCommandBuffer> submitted;
    u32 n{}, layer{}, pending{}, winner{}, state_at{}, jobs{}, lut{}, out_at{};
    uint64_t reserve{}, transferred{};
    fs::path drm;
    bool valid = false, profile = std::getenv("RDNA_NANO_PROFILE") != nullptr;
    double plan_ms = 0, cpu_ms = 0, decode_cpu_ms = 0;
    VkQueryPool queries{};
    enum Phase { router, gdp_time, attn_time, shared_time, dma_wait, moe_time, phase_count };
    std::array<double, phase_count> times{};
    std::vector<std::pair<Phase, u32>> intervals;
    u32 stamps = 0;
    uint64_t hints{}, matched{};

    void stamp(Phase phase, bool end = false) {
        if (!profile)
            return;
        if (!stamps)
            vkCmdResetQueryPool(cmd, queries, 0, 512);
        if (end)
            intervals.emplace_back(phase, stamps - 1);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, stamps++);
    }

    void report_profile() {
        if (!profile)
            return;
        std::array<uint64_t, 512> ticks;
        VK_CHECK(vkGetQueryPoolResults(device, queries, 0, stamps, sizeof ticks, ticks.data(), 8,
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        for (auto [phase, i] : intervals)
            times[phase] += (ticks[i + 1] - ticks[i]) * timestamp_ns * 1e-6;
        intervals.clear();
        stamps = 0;
        std::cerr << "nano cumulative router_ms=" << times[router] << " gdp_ms=" << times[gdp_time]
                  << " attention_ms=" << times[attn_time] << " shared_ms=" << times[shared_time]
                  << " pf_dma_wait_ms=" << times[dma_wait] << " routed_ms=" << times[moe_time]
                  << " host_plan_ms=" << plan_ms << " cpu_ms=" << cpu_ms << " dec_cpu_ms=" << decode_cpu_ms
                  << " dma_bytes=" << transferred << " l1_hits=" << counters.lru_hits
                  << " l2_hits=" << (stream ? counters.l2_hits : counters.lru_misses)
                  << " l3_misses=" << counters.l3_reads << " pf_nvme_wait_ms=" << counters.nvme_wait_ms
                  << " lookahead_matches=" << matched << "/" << hints << "\n";
    }

    explicit Nano(const ModelManifest &m, const EngineConfig &cfg)
        : Compute(!cfg.validation, true, true), model(m), config(cfg),
          reserve(uint64_t(std::max(cfg.vram_reserve_mb, 2048u)) * mib) {
        if (auto *root = std::getenv("RDNA_GUARDED_DEVICE"); root && *root) {
            drm = root;
        } else {
            VkPhysicalDeviceProperties props{};
            vkGetPhysicalDeviceProperties(physical, &props);
            std::error_code ec;
            for (const auto &card : fs::directory_iterator("/sys/class/drm", ec)) {
                auto file = card.path().filename().string();
                if (!file.starts_with("card") || file.find('-') != file.npos) continue;
                auto dir = card.path() / "device";
                u32 vendor, id;
                if ((std::ifstream(dir / "vendor") >> std::hex >> vendor) &&
                    (std::ifstream(dir / "device") >> std::hex >> id) &&
                    vendor == props.vendorID && id == props.deviceID) {
                    drm = dir;
                    break;
                }
            }
        }
        if (has_mtp() && !config.mtp_ngram)
            config.spec_max_k = std::min(config.spec_max_k, 3u);
    }

    bool has_mtp() const { return !config.mtp_dir.empty() && config.spec_max_k; }
    DraftMode draft_mode() const override {
        if (!has_mtp())
            return DraftMode::ngram;
        return config.mtp_ngram ? DraftMode::hybrid : DraftMode::mtp;
    }
    u32 kv_banks() const { return has_mtp() ? 9 : 8; }

    ~Nano() override {
        vkDeviceWaitIdle(device);
        if (stream) {
            stream->close();
            for (auto &b : stream->buffers)
                release(b);
        }
        vkDestroyQueryPool(device, queries, nullptr);
        for (auto &[key, pipe] : pipes)
            vkDestroyPipeline(device, pipe, nullptr);
        vkDestroySemaphore(device, copied, nullptr);
        for (auto &b : pool_buffers)
            release(b);
        for (auto &l : layers)
            release(l.buffer);
        release(stage);
        release(history);
        release(output);
    }

    uint64_t sensor(const char *file) const {
        uint64_t value;
        if (drm.empty() || !(std::ifstream(drm / file) >> value))
            throw std::runtime_error("Missing GPU memory counters");
        return value;
    }

    uint64_t free_bytes() const { return remaining(sensor("mem_info_vram_total"), sensor("mem_info_vram_used")); }
    void *map(Buffer b) {
        void *ptr;
        VK_CHECK(vkMapMemory(device, b.memory, 0, b.size, 0, &ptr));
        return ptr;
    }
    const Tensor &get(const std::string &key) const {
        auto it = tensors.find(key);
        if (it == tensors.end())
            throw std::runtime_error("Missing Nano tensor " + key);
        return it->second;
    }
    std::string name(const std::string &key) const { return "blk." + std::to_string(layer) + "." + key; }
    u32 weight(const std::string &key, u32 count) const {
        auto &a = get(name(key));
        require(a.type == 0 && a.bytes == count * 4, "Invalid Nano parameter");
        return a.at;
    }
    static u32 plane_bytes(u32 type) {
        switch (type) {
        case 19:
            return 50;
        case 16:
            return 66;
        case 17:
            return 74;
        case 22:
            return 82;
        case 39:
            return 136;
        default:
            throw std::invalid_argument("Unsupported Nano expert type");
        }
    }
    u32 grid(u32 type) {
        auto &g = get(type == 19 ? "IQ1_S" : type == 16 ? "IQ2_XXS" : type == 17 ? "IQ2_XS" : "IQ2_S");
        require(g.bytes == (type == 19   ? 16384u
                            : type == 16 ? 2048u
                            : type == 17 ? 4096u
                                         : 8192u),
                "Invalid Nano grid");
        return g.at;
    }

    static constexpr uint64_t mtp_plane = 816ull * mib;
    uint64_t index_mtp(uint64_t base) {
        auto root = config.mtp_dir;
        auto dense = fs::file_size(root / "mtp_dense.slab");
        const uint64_t skip = stream ? mtp_plane : 0;
        require(dense > skip && dense <= 1024ull * mib && base + dense - skip <= UINT32_MAX,
                "Oversized MTP dense slab");
        std::ifstream index(root / "mtp.tsv");
        std::string key, slab, hash;
        uint64_t at, bytes, count, step, cursor = 0;
        u32 type, seen = 0;
        while (index >> key) {
            require(bool(index >> slab >> at >> bytes >> count >> step >> hash >> type), "Invalid MTP index");
            if (slab == "mtp_dense") {
                require(count == 1 && at == cursor && bytes && !(bytes % 4) && bytes <= dense - cursor &&
                            step <= dense && (type == 0 || type == 8),
                        "Invalid MTP dense tensor");
                if (key == "output.weight") {
                    require(!stream || (at == 0 && bytes == skip && hash == projection_hash), "Incompatible MTP head");
                    key = "blk.40.output.weight";
                } else {
                    require(at >= skip, "MTP head must precede block weights");
                }
                auto address = at < skip ? 0 : base + at - skip;
                require(key.starts_with("blk.40.") &&
                            tensors.emplace(key, Tensor{u32(address), u32(bytes), type}).second,
                        "Invalid MTP name");
                cursor += bytes;
            } else {
                bool emb = slab == "mtp_embedding";
                require(!stream || !emb || hash == embedding_hash, "Incompatible MTP embedding");
                u32 bit = emb ? 1 : slab == "mtp_up" ? 2 : slab == "mtp_down" ? 4 : 0;
                require(bit && !(seen & bit) && !at && count == (emb ? 1u : 512u) && step == mtp_plane / count &&
                            bytes == step && type == (emb ? 8u : 39u) &&
                            key == (emb        ? "token_embd.weight"
                                    : bit == 2 ? "blk.40.ffn_up_exps.weight"
                                               : "blk.40.ffn_down_exps.weight") &&
                            fs::file_size(root / (slab + ".slab")) == mtp_plane,
                        "Invalid MTP plane");
                seen |= bit;
            }
        }
        require(index.eof() && seen == 7 && cursor && dense - cursor < 4096 && get("blk.40.output.weight").type == 8,
                "Incomplete MTP index");
        return dense - skip;
    }

    void init_stream(const std::array<u32, 40> &sizes, uint64_t vram, uint64_t gtt, uint64_t ram) {
        auto &s = *stream;
        constexpr auto bytes = Stream::bytes;
        constexpr auto bank = bytes * 512;
        require(vram >= (s.pins + 1) * bank && gtt >= bank * 2, "Insufficient MXFP4 cache budget");
        const u32 slots = (vram - s.pins * bank) / (3 * bytes);
        require(slots * bytes < UINT32_MAX && slots * 3 >= 512, "Invalid MXFP4 L1 capacity");
        // Leave space for the embedding, read-ahead, snapshots and desktop clients.
        const u32 host_slots = std::min<uint64_t>(14336, remaining(ram, 3584ull * mib + bank) / bytes);
        s.gtt_slots = std::min<u32>(host_slots, (gtt - bank) / bytes);
        s.cache.init(3 * slots, host_slots, s.pins, s.split, s.host_split);
        s.pinned.fill(Stream::none);
        for (u32 j = 0; j < 3; ++j)
            pool_buffers[j] = allocate(bytes * slots, storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                       VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        for (u32 i = 0; i < s.pins; ++i) {
            u32 l = i ? 36 : 37, descriptor = i ? 3 : 7;
            s.pinned[l] = descriptor;
            auto &buf = pool_buffers[descriptor];
            buf = allocate(bank, storage, local);
            read_file(config.model_dir / ("bank" + std::to_string(l) + ".slab"), map(buf), bank);
            vkUnmapMemory(device, buf.memory);
        }
        for (auto &buf : pool_buffers)
            if (!buf.handle)
                buf = allocate(4, storage, local);
        counters.cache_slots = 3 * slots + 512 * s.pins;
        // Imported multi-GiB userptr buffers cause expensive page walks on every submission.
        stage = allocate(bank, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
        staging = static_cast<std::byte *>(map(stage));
        if (host_slots > s.gtt_slots)
            s.memory = pages(bytes * (host_slots - s.gtt_slots));
        s.bounce = pages(2 * Stream::window * bytes);
        for (u32 j = 0; j < s.gtt_slots; j += 512) {
            uint64_t len = bytes * std::min(512u, s.gtt_slots - j);
            s.buffers.push_back(allocate(len, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host));
            s.mapped.push_back(static_cast<std::byte *>(map(s.buffers.back())));
        }
        s.reader.open_banks(config.model_dir, 40, Stream::window, sizes);
        if (s.ahead && s.budget) {
            for (auto &f : s.forecasts) {
                f.memory = pages(bytes * s.budget * s.ahead);
                f.reader.open_banks(config.model_dir, 40, 64, sizes);
            }
        }
        std::cerr << "Nano MXFP4 slots pinned=" << 512 * s.pins << " dynamic=" << slots * 3 << " GTT=" << s.gtt_slots
                  << " RAM=" << host_slots - s.gtt_slots << " protected_pct=" << s.split
                  << " host_protected_pct=" << s.host_split << " horizons=" << s.ahead
                  << " read_budget=" << s.budget << " uring=" << s.reader.using_io_uring() << "\n";
    }

    void init() {
        auto root = config.model_dir;
        auto dense = fs::file_size(root / "dense.slab"), head = fs::file_size(root / "output.slab");
        if (head == mtp_plane)
            stream = std::make_unique<Stream>();
        require(stream ? dense <= 3700ull * mib : dense <= 3000ull * mib && head == 528ull * mib,
                "Expected Nano IQ2 or MXFP4 fixed weights");
        const uint64_t trunk = dense + (stream ? 0 : head);
        const uint64_t emb_size = stream ? mtp_plane : 432ull * mib;
        const u32 rows = std::max(config.prefill_chunk, config.spec_max_k + 1);
        state_at = rows * stride;
        jobs = state_at + (config.spec_max_k + 1) * checkpoint;
        lut = jobs + 12288;
        out_at = lut + 256;
        const uint64_t vector_bytes = 4ull * (out_at + (config.spec_max_k + 1) * vocab);
        const uint64_t kv_bytes = uint64_t(kv_banks()) * max_context() * 320 * 4;
        std::ifstream index(root / model.slabs_index);
        std::string key, slab, hash;
        uint64_t at, bytes, count, step;
        int type;
        std::array<u32, 40> sizes{};
        while (index >> key) {
            require(bool(index >> slab >> at >> bytes >> count >> step >> hash >> type) && bytes && at <= step &&
                        bytes <= step - at && at % 4 == 0 && step <= UINT32_MAX,
                    "Invalid Nano index entry");
            if (slab == "dense" || slab == "output" || slab == "embedding") {
                require(count == 1 && step <= (slab == "dense"    ? dense
                                               : slab == "output" ? head
                                                                  : emb_size),
                        "Invalid fixed Nano tensor");
                if (slab == "output") {
                    require(key == "output.weight" && !at && bytes == head, "Invalid Nano projection");
                    projection_hash = hash;
                    at = stream ? 0 : dense;
                }
                if (slab == "embedding") {
                    require(key == "token_embd.weight" && type == (stream ? 8 : 12) && bytes == emb_size,
                            "Invalid Nano embedding");
                    embedding_hash = hash;
                    continue;
                }
            } else {
                require(slab.starts_with("bank") && count == 512 && step <= NanoStreamCache::stride &&
                            (type == 39) == bool(stream),
                        "Invalid Nano bank");
                auto l = std::stoul(slab.substr(4));
                require(l < 40 && model.nano_moe(l) && (!sizes[l] || sizes[l] == step), "Unexpected Nano expert");
                sizes[l] = step;
            }
            require(tensors.emplace(key, Tensor{u32(at), u32(bytes), u32(type)}).second, "Duplicate tensor");
        }
        require(index.eof() && !embedding_hash.empty() && !projection_hash.empty() &&
                    get("output.weight").type == (stream ? 8u : 13u) && get("hc_head_read.weight").bytes == 12 &&
                    get("output_norm.weight").bytes == 12288,
                "Invalid Nano head");
        for (layer = 0; layer < 40; ++layer)
            if (model.nano_moe(layer)) {
                auto &plane = layers[layer].plane;
                plane = {get(name("ffn_up_exps.weight")), get(name("ffn_down_exps.weight"))};
                u32 cursor = 0;
                for (auto t : plane) {
                    require(t.at == cursor && t.bytes == 12288 * plane_bytes(t.type), "Invalid Nano plane");
                    if (!stream)
                        grid(t.type);
                    cursor += t.bytes;
                }
                require(cursor == sizes[layer] &&
                            fs::file_size(root / ("bank" + std::to_string(layer) + ".slab")) == 512ull * cursor,
                        "Invalid Nano expert stride");
            }
        const uint64_t draft = has_mtp() ? index_mtp(trunk) : 0;
        const uint64_t fixed =
            dense + head + vector_bytes + kv_bytes + reserve + 224ull * mib + draft + (has_mtp() ? 2 * mtp_plane : 0);
        auto gtt = remaining(sensor("mem_info_gtt_total"), sensor("mem_info_gtt_used") + 2048ull * mib);
        uint64_t available = 0;
        std::ifstream mem("/proc/meminfo");
        while (mem >> key && key != "MemAvailable:")
            mem.ignore(256, '\n');
        require(bool(mem >> available), "Missing available memory");
        // Moving one pinned 888 MiB bank to the host buys 512 dynamic slots.
        const u32 pins = !has_mtp() ? 7 : available > 22528ull * 1024 ? 4 : 5;
        const auto device_budget = remaining(free_bytes(), fixed);
        if (!stream)
            cache.init(sizes, device_budget, gtt, pins);
        const uint64_t stage_size = std::max<uint64_t>(cache.stage_bytes, 4ull * checkpoint + kv_bytes + 12288);
        require(available * 1024 > cache.gtt_bytes + cache.ram_bytes + stage_size + 3072ull * mib,
                "Insufficient available RAM for all Nano experts");
        weights = allocate(trunk + draft, storage, local);
        auto *w = static_cast<std::byte *>(map(weights));
        read_file(root / "dense.slab", w, dense);
        if (stream) {
            auto &out = pool_buffers[4];
            out = allocate(head, storage, local);
            read_file(root / "output.slab", map(out), head);
            vkUnmapMemory(device, out.memory);
        } else
            read_file(root / "output.slab", w + dense, head);
        if (has_mtp()) {
            auto dir = config.mtp_dir;
            if (!stream && pins == 4)
                pool_buffers[4] = allocate(4, storage, local);
            std::ifstream side(dir / "mtp_dense.slab", std::ios::binary);
            if (stream)
                side.seekg(mtp_plane);
            require(bool(side.read(reinterpret_cast<char *>(w + trunk), draft)), "Missing draft weights");
            if (!stream) {
                mtp_embeddings.resize(mtp_plane);
                read_file(dir / "mtp_embedding.slab", mtp_embeddings.data(), mtp_plane);
            }
            for (u32 j = 0; j < 2; ++j) {
                auto &buf = pool_buffers[5 + j];
                buf = allocate(mtp_plane, storage, local);
                read_file(dir / (j ? "mtp_down.slab" : "mtp_up.slab"), map(buf), mtp_plane);
                vkUnmapMemory(device, buf.memory);
            }
        }
        vkUnmapMemory(device, weights.memory);
        if (stream) {
            mtp_embeddings.resize(emb_size);
            read_file(root / "embedding.slab", mtp_embeddings.data(), emb_size);
        } else {
            embeddings.resize(emb_size);
            read_file(root / "embedding.slab", embeddings.data(), emb_size);
        }
        vectors = allocate(vector_bytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                           local);
        data = static_cast<float *>(map(vectors));
        // The coherent readback is free for compact router IDs until the final projection.
        output = allocate(4ull * vocab * (config.spec_max_k + 1), storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
        logits = static_cast<float *>(map(output));
        history = allocate(kv_bytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, local);
        constexpr int levels[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        for (u32 j = 0; j < 256; ++j)
            put(lut + j, (levels[j % 16] & 255) | ((levels[j / 16] & 255) << 8));
        if (stream) {
            init_stream(sizes, std::min(device_budget, remaining(free_bytes(), reserve + 224ull * mib)), gtt,
                        available * 1024);
        } else {
            stage = allocate(stage_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
            staging = static_cast<std::byte *>(map(stage));
            for (u32 l = 0; l < 40; ++l)
                if (sizes[l]) {
                    auto &b = cache.banks[l];
                    auto &a = layers[l];
                    auto path = root / ("bank" + std::to_string(l) + ".slab");
                    auto len = 512ull * b.stride;
                    if (b.ram) {
                        a.ram.resize(len);
                        read_file(path, a.ram.data(), len);
                    } else {
                        bool pinned = b.descriptor != NanoCache::hot;
                        auto &buf = pinned ? pool_buffers[b.descriptor] : a.buffer;
                        buf = allocate(len, pinned ? storage : u32(VK_BUFFER_USAGE_TRANSFER_SRC_BIT),
                                       pinned ? local : host);
                        read_file(path, map(buf), len);
                        vkUnmapMemory(device, buf.memory);
                    }
                }
            pool_buffers[7] = allocate(uint64_t(cache.lru.cap) * cache.stride,
                                       storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
            counters.cache_slots = pins * 512 + cache.lru.cap;
        }
        bind_buffers(sizeof(Args), history, &pool_buffers, {output});
        VkSemaphoreCreateInfo si{};
        si.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VK_CHECK(vkCreateSemaphore(device, &si, nullptr, &copied));
        if (profile) {
            VkQueryPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = 512;
            VK_CHECK(vkCreateQueryPool(device, &info, nullptr, &queries));
        }
        reset();
        require(free_bytes() >= reserve, "Nano VRAM reserve exhausted");
        if (!stream)
            std::cerr << "Nano resident expert MiB pinned=" << cache.pinned_bytes / mib
                      << " GTT=" << cache.gtt_bytes / mib << " RAM=" << cache.ram_bytes / mib
                      << " hot_slots=" << cache.lru.cap << "\n";
    }

    void put(u32 at, u32 value) { data[at] = std::bit_cast<float>(value); }
    void start() {
        cmd = begin();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        barrier(cmd, cs, VK_ACCESS_SHADER_WRITE_BIT, cs, rw);
    }
    void dispatch(const std::string &shader, u32 op, Args a, u32 x, u32 mode = 0, u32 z = 0, u32 y = 1, u32 cols = 0,
                  u32 wave = 32, u32 batch = 1) {
        auto &pipe = pipes[{shader, op, mode, cols, wave, batch}];
        if (!pipe) {
            auto file = fs::read_symlink("/proc/self/exe").parent_path() / (shader + ".spv");
            pipe = make_pipeline(file.c_str(), op, mode, wave, cols, batch);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof a, a.data());
        vkCmdDispatch(cmd, x, y, z ? z : n);
        barrier(cmd, cs, VK_ACCESS_SHADER_WRITE_BIT, cs, rw);
    }
    void submit(VkCommandBuffer buf, VkQueue queue, bool signal = false, bool wait = false) {
        submitted.push_back(buf);
        VK_CHECK(vkEndCommandBuffer(buf));
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = 1;
        info.pCommandBuffers = &buf;
        VkPipelineStageFlags stage_mask = cs;
        if (signal) {
            info.signalSemaphoreCount = 1;
            info.pSignalSemaphores = &copied;
        }
        if (wait) {
            info.waitSemaphoreCount = 1;
            info.pWaitSemaphores = &copied;
            info.pWaitDstStageMask = &stage_mask;
        }
        VK_CHECK(vkQueueSubmit(queue, 1, &info, VK_NULL_HANDLE));
    }
    void drain() {
        barrier(cmd, cs | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        submit(cmd, compute);
        VK_CHECK(vkQueueWaitIdle(compute));
        vkFreeCommandBuffers(device, pool, submitted.size(), submitted.data());
        submitted.clear();
    }

    // Offsets are floats within a 1 MiB token row. Matrix inputs share one Q8_1 scratch region.
    static constexpr u32 streams = 0, input = 9216, shortcut = 12288, routes = 15360, latent = 15616, shared = 16640,
                         qkv = 19968, mixed = 37120, gate = 54272, alpha = 55808, beta = 55936, coeff = 56064,
                         values = 56320, projected = 60416, index_q = 64512, index_k = 65024, index_w = 65152,
                         selected = 65280, scores = 67584, packed = 100352, up = 104704, down = 157184,
                         combined = 164864, predicted = 165632, scratch = 166144, hidden = 200704, prev_h = 203776,
                         draft_e = 206848, draft_h = 209920, draft_x = 212992, residual = 216064, draft_result = 219136;

    void matrix(const std::string &key, u32 dst, u32 x, u32 width, u32 rows, bool head = false) {
        auto &a = get(head ? key : name(key + ".weight"));
        u32 width_bytes = a.type == 0    ? 1024
                          : a.type == 8  ? 272
                          : a.type == 12 ? 144
                          : a.type == 13 ? 176
                          : a.type == 14 ? 210
                          : a.type == 23 ? 136
                                         : 0;
        require(width_bytes && uint64_t(width / 256) * rows * width_bytes == a.bytes, "Invalid Nano projection");
        u32 op = stream && (head || (layer == 40 && key == "output")) ? 408 : a.type;
        if (op == 13 && width < 2048)
            op = 413;
        else if (op == 12 || op == 13 || op == 23) {
            dispatch("engine_prefill_block", 14, {packed, x}, width / 256, 0, 0, 1, 0, 64);
            x = packed;
            op += 300;
        }
        // Nine-row verification shares weights across three rows per dispatch tile.
        const u32 tile = n % 4 && n % 3 == 0 ? 3 : std::min(n, 4u);
        u32 groups = std::min(rows, 32768u);
        auto project = [&](u32 offset, u32 count, u32 batch) {
            dispatch("prefill_dense", op, {dst + offset, x + offset, a.at, lut, width, rows, 0, 0, 0, 0, 0, count},
                     groups, 64, count / batch, rows / groups, width, 64, batch);
        };
        const u32 tail = n % tile;
        project(0, n - tail, tile);
        if (tail)
            project((n - tail) * stride, tail, tail);
    }

    void read_stream(u32 dst, const std::string &kind, const std::string &norm) {
        dispatch("nano", 0,
                 {dst, streams, weight("hc_" + kind + "_read.weight", 3), weight(norm + ".weight", 3072), 3072}, 1, 0,
                 0, 1, 512, 64);
    }
    void write_stream(u32 src, const std::string &kind) {
        dispatch("nano", 1,
                 {streams, src, weight("hc_" + kind + "_mix.weight", 9), weight("hc_" + kind + "_write.weight", 3)},
                 24);
    }
    void route(u32 dst, u32 horizon = 0) {
        read_stream(shortcut, "moe", "ffn_pre_exp_norm");
        matrix("ffn_gate_inp", dst, shortcut, 3072, 512);
        dispatch("nano", 3, {dst == qkv ? routes : predicted, dst, weight("exp_probs_b.bias", 512), horizon * 10 * n},
                 1, 0, 0, 1, 128, 64);
    }
    void recurrent(u32 bank, bool verify) {
        const u32 dst = state_at + bank * state, at = dst + active * checkpoint, step = verify ? checkpoint : 0;
        matrix("attn_q", qkv, input, 3072, 3072);
        matrix("attn_k", qkv + 3072, input, 3072, 9216);
        matrix("attn_v", qkv + 12288, input, 3072, 4608);
        dispatch("nano", 6, {mixed, qkv, weight("ssm_conv1d.weight", 4 * 16896), at, step, dst, 0, 0, 0, 0, 0, n}, 132,
                 0, 1);
        dispatch("nano", 2, {mixed, mixed, 0, 0, 128}, 96, 2, 0, 1, 128, 64);
        matrix("ssm_alpha", alpha, input, 3072, 24);
        matrix("ssm_beta", beta, input, 3072, 72);
        dispatch("nano", 7, {coeff, alpha, weight("ssm_dt.bias", 24), weight("ssm_a.weight", 24), beta}, 1);
        dispatch("nano_gdp", 0, {values, mixed, coeff, at + conv, step, dst + conv, 0, 0, 0, 0, 0, n}, 192, 0, 1, 1, 0,
                 64);
        matrix("attn_gate", gate, input, 3072, 1536);
        dispatch("nano", 2, {values, values, weight("ssm_norm.weight", 1536), gate, 64}, 24, 3, 0, 1, 128, 64);
        matrix("attn_output", projected, values, 1536, 3072);
    }
    void attention(u32 bank, u32 pos, bool keys_only = false) {
        u32 at = bank * max_context() * 320;
        if (!keys_only)
            matrix("attn_q", qkv, input, 3072, 4096);
        matrix("attn_k", qkv + 4096, input, 3072, 256);
        matrix("attn_v", qkv + 4352, input, 3072, 256);
        matrix("indexer.attn_k", index_k, input, 3072, 128);
        dispatch("nano", 2,
                 {index_k, index_k, weight("indexer.k_norm.weight", 128), weight("indexer.k_norm.bias", 128), 128}, 1,
                 1);
        dispatch("nano_attention", 0, {0, qkv + 4096, qkv + 4352, index_k, at, pos}, 1);
        if (keys_only)
            return;
        if (pos + n > 2048) {
            dispatch("nano", 2,
                     {mixed, input, weight("indexer.q_norm.weight", 3072), weight("indexer.q_norm.bias", 3072), 3072},
                     1, 1);
            matrix("indexer.attn_q_b", index_q, mixed, 3072, 512);
            matrix("indexer.proj", index_w, input, 3072, 4);
            dispatch("nano_attention", 1, {scores, index_q, index_w, 0, at, pos}, (pos + n + 3) / 4);
            dispatch("nano_attention", 2, {selected, scores, 0, 0, at, pos}, 1);
        }
        const bool split = n <= 9 && pos + n >= 256;
        Args args{values, qkv, selected, scratch, at, pos};
        if (split)
            dispatch("nano_attention", 4, args, 16, 0, 0, std::min(64u, (pos + n + 31) / 32), 64, 64);
        dispatch("nano_attention", 3, args, 16, split, 0, 1, 64, 64);
        matrix("attn_output", projected, values, 4096, 3072);
    }
    void shared_ffn(bool moe) {
        if (layer < 40)
            read_stream(input, "ffn", "ffn_norm");
        u32 width = moe ? 4096 : 12288;
        matrix(moe ? "ffn_up_shexp" : "ffn_up", mixed, input, 3072, width);
        dispatch("nano", 4, {mixed, mixed}, width / 128);
        matrix(moe ? "ffn_down_shexp" : "ffn_down", shared, mixed, width, 3072);
    }

    // Read the router's small output after its fence. The mixer is already in flight.
    std::array<u32, 10> forecast{};
    u32 forecast_layer = 40;
    std::array<u32, 2> future{40, 40};
    void predict_banks() {
        auto &s = *stream;
        future.fill(40);
        if (!s.budget || n > 9)
            return;
        auto current = layer;
        for (u32 j = 0; j < s.ahead; ++j) {
            do {
                ++layer;
            } while (layer < 40 && !model.nano_moe(layer));
            if (layer >= 40)
                break;
            if (s.pinned[layer] != Stream::none)
                continue;
            future[j] = layer;
            route(scratch, j + 1);
        }
        layer = current;
    }

    void prefetch_banks() {
        auto &s = *stream;
        for (u32 j = 0; j < s.ahead; ++j) {
            u32 l = future[j];
            if (l >= 40)
                continue;
            auto &f = s.forecasts[(s.ordinal + j + 1) % 3];
            if (f.layer == 40) {
                f.offsets.fill(Stream::none);
                f.layer = l;
            }
            require(f.layer == l, "Stale Nano forecast");
            std::vector<IoUringBankReader::ReadReq> reads;
            for (u32 i = 0; i < 10 * n && reads.size() < s.budget; ++i) {
                auto id = std::bit_cast<u32>(logits[10 * n * (j + 1) + i]);
                require(id < 512, "Invalid Nano prefetch ID");
                auto key = l * 512 + id;
                if (f.offsets[id] != Stream::none || s.cache.device.index[key] != Stream::none ||
                    s.cache.host.index[key] != Stream::none)
                    continue;
                f.horizon[id] = j;
                f.offsets[id] = f.count++;
                reads.push_back({l, id * Stream::bytes, Stream::bytes, f.memory.get() + f.offsets[id] * Stream::bytes});
            }
            if (!reads.empty()) {
                f.reader.submit_batch(reads);
                counters.predicted[j] += reads.size();
                counters.expert_read_bytes += reads.size() * Stream::bytes;
            }
        }
    }

    void stream_experts(std::span<const u32> ids, std::array<u32, 512> &slots, bool &dma) {
        auto &s = *stream;
        constexpr auto bytes = Stream::bytes;
        constexpr u32 blocks = bytes / 4096;
        auto &f = s.forecasts[s.ordinal % 3];
        require(f.layer == 40 || f.layer == layer, "Unretired Nano prefetch");
        dma = false;
        if (s.pinned[layer] != Stream::none) {
            for (auto id : ids)
                slots[id] = id * blocks * 8 + s.pinned[layer];
            counters.lru_hits += ids.size();
            prefetch_banks();
            ++s.ordinal;
            return;
        }
        s.cache.begin(layer, ids);
        std::array<NanoStreamCache::Job, 512> jobs_by_id;
        std::vector<u32> ready, deferred;
        std::array<std::byte *, 512> read_from{};
        auto ram = [&](u32 src) { return s.memory.get() + bytes * (src - s.gtt_slots); };
        u32 rank = 0;
        for (auto id : ids) {
            auto job = s.cache.resolve(layer * 512 + id, rank++, n > 32);
            jobs_by_id[id] = job;
            slots[id] = (job.slot / 3) * blocks * 8 + job.slot % 3;
            if (!job.upload) {
                ++counters.lru_hits;
                continue;
            }
            ++counters.lru_misses;
            if (!job.read) {
                ++counters.l2_hits;
                ready.push_back(id);
            } else {
                ++counters.l3_reads;
                if (f.layer == layer && f.offsets[id] != Stream::none) {
                    ++counters.useful[f.horizon[id]];
                    read_from[id] = f.memory.get() + bytes * f.offsets[id];
                }
                deferred.push_back(id);
            }
        }
        // Alternate two small aligned read windows. Start the next one before
        // copying the completed records into mapped GTT and submitting DMA.
        constexpr u32 window = Stream::window;
        auto issue = [&](size_t first) {
            std::vector<IoUringBankReader::ReadReq> reads;
            for (size_t j = first; j < std::min(deferred.size(), first + window); ++j) {
                auto id = deferred[j];
                if (read_from[id])
                    continue;
                auto src = jobs_by_id[id].source;
                read_from[id] =
                    src >= s.gtt_slots && src != Stream::none ? ram(src) : s.bounce.get() + bytes * (j % (2 * window));
                reads.push_back({layer, bytes * id, bytes, read_from[id]});
            }
            counters.expert_read_bytes += reads.size() * bytes;
            return s.reader.submit_batch(reads);
        };
        auto pending_reads = issue(0);
        prefetch_banks();
        ++s.ordinal;
        auto send = [&](std::span<const u32> list, bool signal) {
            if (list.empty())
                return;
            std::vector<CopyPool::Job> copies;
            auto append = [&](std::byte *dst, const std::byte *src) {
                copies.push_back({reinterpret_cast<uint8_t *>(dst), reinterpret_cast<const uint8_t *>(src), bytes});
            };
            auto copy = begin();
            for (auto id : list) {
                auto job = jobs_by_id[id];
                auto src = job.source;
                bool direct = src < s.gtt_slots;
                if (direct) {
                    if (job.read)
                        append(s.mapped[src / 512] + bytes * (src % 512), read_from[id]);
                } else {
                    auto *p = job.read ? read_from[id] : ram(src);
                    if (src != Stream::none && p != ram(src))
                        append(ram(src), p);
                    append(staging + bytes * id, p);
                }
                auto buf = direct ? s.buffers[src / 512].handle : stage.handle;
                VkBufferCopy region{bytes * (direct ? src % 512 : id), bytes * (job.slot / 3), bytes};
                vkCmdCopyBuffer(copy, buf, pool_buffers[job.slot % 3].handle, 1, &region);
                transferred += bytes;
            }
            s.copies.copy_many(copies);
            submit(copy, transfer, signal);
            dma = true;
        };
        send(ready, deferred.empty());
        auto wait = Clock::now();
        if (f.count)
            f.reader.wait_batch(f.count);
        counters.nvme_wait_ms += elapsed(wait);
        for (size_t j = 0; j < deferred.size(); j += window) {
            wait = Clock::now();
            s.reader.wait_batch(pending_reads);
            counters.nvme_wait_ms += elapsed(wait);
            auto count = std::min<size_t>(window, deferred.size() - j);
            bool last = j + count == deferred.size();
            if (!last)
                pending_reads = issue(j + window);
            send(std::span(deferred).subspan(j, count), last);
        }
        f.layer = 40;
        f.count = 0;
    }

    u32 mx_batch() const { return n > 9 ? 4 : n > 1 ? 2 : 1; }

    u32 stage_experts(u32 next, bool &dma) {
        auto started = Clock::now();
        std::array<u32, 512> counts{}, offset{}, slots{};
        std::array<u32, 5120> ids;
        std::vector<u32> unique;
        for (u32 j = 0; j < 10 * n; ++j) {
            u32 id = std::bit_cast<u32>(logits[j]);
            require(id < 512, "Invalid Nano router ID");
            ids[j] = id;
            if (!counts[id]++)
                unique.push_back(id);
        }
        if (stream) {
            if (n > 32)
                std::stable_sort(unique.begin(), unique.end(), [&](u32 a, u32 b) { return counts[a] > counts[b]; });
            stream_experts(unique, slots, dma);
            u32 list = jobs + 6144, count = 0, batch = mx_batch();
            for (auto id : unique) {
                offset[id] = list;
                for (u32 j = 0; j < counts[id]; j += batch) {
                    put(jobs + 3 * count, slots[id]);
                    put(jobs + 3 * count + 1, list + j);
                    put(jobs + 3 * count + 2, std::min(batch, counts[id] - j));
                    ++count;
                }
                list += counts[id];
            }
            require(count <= 2048 && list <= lut, "Overflowing Nano batch");
            for (u32 j = 0; j < 10 * n; ++j)
                put(offset[ids[j]]++, j);
            plan_ms += elapsed(started);
            return count;
        }
        cache.begin_bank();
        if (forecast_layer == layer) {
            for (auto id : forecast)
                matched += counts[id] != 0;
            hints += forecast.size();
        }
        forecast_layer = next;
        for (u32 id : unique)
            slots[id] = cache.lookup(layer, id);
        VkCommandBuffer copy{};
        auto upload = [&](u32 l, u32 id) {
            auto &b = cache.banks[l];
            u32 address = cache.insert(l, id);
            uint64_t from = uint64_t(id) * b.stride, to = uint64_t(address / 8) * 4096;
            if (b.ram)
                std::memcpy(staging + from, layers[l].ram.data() + from, b.stride);
            if (!copy)
                copy = begin();
            VkBufferCopy region{from, to, b.stride};
            vkCmdCopyBuffer(copy, b.ram ? stage.handle : layers[l].buffer.handle, pool_buffers[7].handle, 1, &region);
            transferred += b.stride;
            return address;
        };
        u32 list = jobs + 3 * 512;
        for (u32 j = 0; j < unique.size(); ++j) {
            u32 id = unique[j];
            if (slots[id] == NanoCache::absent) {
                slots[id] = upload(layer, id);
                ++counters.lru_misses;
            } else
                ++counters.lru_hits;
            put(jobs + 3 * j, slots[id]);
            put(jobs + 3 * j + 1, list);
            put(jobs + 3 * j + 2, counts[id]);
            offset[id] = list;
            list += counts[id];
        }
        for (u32 j = 0; j < 10 * n; ++j)
            put(offset[ids[j]]++, j);
        // Only direct GTT hints may overlap the demand staging buffer.
        if (next < 40)
            for (u32 j = 0; j < 10; ++j) {
                auto id = std::bit_cast<u32>(logits[10 + j]);
                require(id < 512, "Invalid Nano prefetch ID");
                forecast[j] = id;
                if (cache.resident[next * 512 + id] == NanoCache::absent)
                    upload(next, id);
            }
        dma = copy != VK_NULL_HANDLE;
        if (dma)
            submit(copy, transfer, true);
        plan_ms += elapsed(started);
        return unique.size();
    }

    void routed(u32 unique) {
        for (u32 side = 0; side < 2; ++side) {
            u32 width = side ? 4096 : 768, rows = side ? 768 : 4096;
            u32 src = side ? up : latent;
            if (layer == 40) {
                dispatch("nano_routed", 39, {side ? down : up, src, 0, 0, width, rows, 0, routes}, rows, side, 1, 10, 0,
                         64);
            } else if (stream) {
                auto &a = layers[layer].plane[side];
                Args args{side ? down : up, src, a.at, 0, width, rows, 17, jobs};
                dispatch(n > 1 && n <= 9 ? "verify_routed" : "nano_routed", 39, args, rows, side, 1, unique, 64, 64,
                         mx_batch());
            } else {
                auto &a = layers[layer].plane[side];
                Args args{side ? down : up, src, a.at, grid(a.type), width, rows, plane_bytes(a.type), jobs};
                dispatch("nano_routed", a.type, args, rows, side, 1, unique, 0, 64);
            }
            if (side == 0) {
                dispatch("nano", 4, {up, up}, 320);
            }
        }
        dispatch("nano", 5, {combined, down, routes}, 6);
        dispatch("nano", 2, {combined, combined, weight("ffn_routed_norm.weight", 768), 0, 768}, 1, 0, 0, 1, 512, 64);
        matrix("ffn_latent_up", projected, combined, 768, 3072);
        dispatch("nano", 8, {shared, shared, projected}, 24);
    }

    void embed(std::span<const u32> ids) {
        for (u32 t = 0; t < n; ++t) {
            require(ids[t] < vocab, "Invalid token ID");
            auto *row = embeddings.data() + size_t(ids[t]) * 12 * 144;
            for (u32 b = 0; b < 12; ++b) {
                auto *q = row + 144 * b;
                _Float16 dm[2];
                std::memcpy(dm, q, 4);
                auto *s = q + 4;
                for (u32 g = 0; g < 8; ++g) {
                    int scale = g < 4 ? s[g] & 63 : (s[g + 4] & 15) | ((s[g - 4] >> 6) << 4);
                    int min = g < 4 ? s[g + 4] & 63 : (s[g + 4] >> 4) | ((s[g] >> 6) << 4);
                    for (u32 j = 0; j < 32; ++j) {
                        u32 code = (q[16 + 32 * (g / 2) + j] >> (4 * (g % 2))) & 15;
                        data[t * stride + input + 256 * b + 32 * g + j] =
                            float(dm[0]) * scale * code - float(dm[1]) * min;
                    }
                }
            }
        }
    }

    void embed_mtp(std::span<const u32> ids, u32 dst = draft_e) {
        for (u32 t = 0; t < ids.size(); ++t) {
            require(ids[t] < vocab, "Invalid MTP token");
            auto *row = mtp_embeddings.data() + size_t(ids[t]) * 96 * 34;
            for (u32 b = 0; b < 96; ++b) {
                _Float16 d;
                std::memcpy(&d, row + b * 34, 2);
                for (u32 j = 0; j < 32; ++j)
                    data[t * stride + dst + b * 32 + j] = float(d) * row[b * 34 + 2 + j];
            }
        }
    }

    void norm_mtp(u32 dst, u32 src, const std::string &key) {
        dispatch("nano", 2, {dst, src, weight(key + ".weight", 3072), 0, 3072}, 1, 0, 0, 1, 512, 64);
    }

    // Pair each token with the previous hidden vector. Only the keys survive prompt processing.
    void mtp_block(u32 pos, u32 previous, bool prime) {
        norm_mtp(draft_e, draft_e, "nextn.enorm");
        dispatch("nano", 2, {draft_h, hidden, weight("nextn.hnorm.weight", 3072), previous, 3072}, 1, 4, 0, 1, 512, 64);
        matrix("nextn.eh_proj", draft_x, draft_e, 6144, 3072);
        norm_mtp(input, draft_x, "attn_norm");
        attention(8, pos, prime);
        if (prime)
            return;
        dispatch("nano", 8, {residual, draft_x, projected}, 24);
        norm_mtp(input, residual, "ffn_norm");
        norm_mtp(shortcut, draft_x, "ffn_pre_exp_norm");
        matrix("ffn_gate_inp", qkv, shortcut, 3072, 512);
        dispatch("nano", 3, {routes, qkv, weight("exp_probs_b.bias", 512)}, 1, 1, 1, 1, 128, 64);
        matrix("ffn_latent_down", latent, shortcut, 3072, 768);
        shared_ffn(true);
        routed(10);
        dispatch("nano", 8, {residual, residual, shared}, 24);
        norm_mtp(draft_result, residual, "nextn.shared_head_norm");
        matrix("output", out_at, draft_result, 3072, vocab);
        dispatch("nano", 11, {0, out_at, 0, 0, vocab}, 512, 0, 1, 1, 64, 64);
    }

    std::span<const u32> draft_mtp(u32 token, u32 budget) override {
        require(has_mtp() && !pending && current_pos() && budget && budget <= proposals.size() &&
                    budget <= config.spec_max_k && current_pos() + budget < max_context(),
                "Invalid MTP proposal");
        auto started = Clock::now();
        n = 1;
        layer = 40;
        for (u32 j = 0; j < budget; ++j) {
            embed_mtp({&token, 1});
            start();
            mtp_block(current_pos() + j, j ? draft_result : h_at, false);
            drain();
            require(!errors, "MTP validation error");
            float best = -INFINITY;
            for (u32 r = 0; r < 512; ++r) {
                float score = logits[2 * r];
                auto id = std::bit_cast<u32>(logits[2 * r + 1]);
                require(std::isfinite(score) && id < vocab, "Invalid MTP prediction");
                if (score > best || (score == best && id < token)) {
                    best = score;
                    token = id;
                }
            }
            proposals[j] = token;
        }
        auto ms = elapsed(started);
        counters.mtp_ms += ms;
        counters.decode_ms += ms;
        return std::span(proposals).first(budget);
    }

    void forward(std::span<const u32> ids, bool verify, bool last) {
        const auto started = profile ? std::clock() : 0;
        n = ids.size();
        u32 pos = tokens.size(), gdp = 0, attn = 0;
        if (stream) {
            require(!stream->failed, "A previous MXFP4 transfer failed, restart required");
            stream->failed = true;
            stream->ordinal = 0;
            embed_mtp(ids, input);
        } else
            embed(ids);
        if (has_mtp())
            embed_mtp(ids);
        forecast_layer = 40;
        start();
        dispatch("nano", 9, {streams, input}, 24);
        for (layer = 0; layer < 40; ++layer) {
            bool moe = model.nano_moe(layer);
            u32 next = 40;
            if (moe) {
                stamp(router);
                route(qkv);
                matrix("ffn_latent_down", latent, shortcut, 3072, 768);
                if (stream)
                    predict_banks();
                else if (n == 1 && std::getenv("RDNA_NANO_LOOKAHEAD")) {
                    auto current = layer;
                    for (++layer; layer < 40 && !model.nano_moe(layer); ++layer) {
                    }
                    if (layer < 40 && cache.banks[layer].descriptor == 7 && !cache.banks[layer].ram) {
                        next = layer;
                        route(scratch, 1);
                    }
                    layer = current;
                }
                stamp(router, true);
                drain();
                start();
            }
            auto mixer = model.nano_attention(layer) ? attn_time : gdp_time;
            stamp(mixer);
            read_stream(input, "attn", "attn_norm");
            if (model.nano_attention(layer))
                attention(attn++, pos);
            else
                recurrent(gdp++, verify);
            write_stream(projected, "attn");
            stamp(mixer, true);
            if (!moe && layer >= 2 && layer < 38)
                continue;
            stamp(shared_time);
            shared_ffn(moe);
            stamp(shared_time, true);
            if (moe) {
                stamp(dma_wait);
                submit(cmd, compute);
                bool dma;
                auto count = stage_experts(next, dma);
                start();
                stamp(dma_wait, true);
                stamp(moe_time);
                routed(count);
                write_stream(shared, "ffn");
                stamp(moe_time, true);
                submit(cmd, compute, false, dma);
                start();
            } else
                write_stream(shared, "ffn");
        }
        active = 0;
        if (has_mtp()) {
            dispatch("nano", 10, {prev_h, h_at}, 24, 0, 1);
            dispatch("nano", 0, {hidden, streams, get("hc_head_read.weight").at, get("output_norm.weight").at, 3072}, 1,
                     0, 0, 1, 512, 64);
            mtp_block(pos, prev_h, true);
            h_at = hidden + (n - 1) * stride;
        }
        if (last) {
            const u32 offset = verify ? 0 : (n - 1) * stride;
            n = verify ? n : 1;
            if (!has_mtp())
                dispatch("nano", 0,
                         {input, streams + offset, get("hc_head_read.weight").at, get("output_norm.weight").at, 3072},
                         1, 0, 0, 1, 512, 64);
            matrix("output.weight", out_at, has_mtp() ? hidden + offset : input, 3072, vocab, true);
            barrier(cmd, cs, VK_ACCESS_SHADER_WRITE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy region{4ull * out_at, 0, 4ull * n * vocab};
            vkCmdCopyBuffer(cmd, vectors.handle, output.handle, 1, &region);
        }
        drain();
        if (profile) {
            double used = double(std::clock() - started) * 1000 / CLOCKS_PER_SEC;
            cpu_ms += used;
            if (verify || ids.size() == 1)
                decode_cpu_ms += used;
        }
        report_profile();
        require(!errors, "Nano Vulkan validation error");
        require(free_bytes() >= reserve, "Nano VRAM reserve exhausted");
        if (stream)
            stream->failed = false;
        tokens.insert(tokens.end(), ids.begin(), ids.end());
        if (last) {
            require(std::all_of(logits, logits + n * vocab, [](float x) { return std::isfinite(x); }),
                    "Nonfinite Nano logits");
            if (!verify)
                set_winner(0);
        }
    }
    void set_winner(u32 row) {
        auto *p = logits + row * vocab;
        winner = std::max_element(p, p + vocab) - p;
        valid = true;
    }
    void validate(std::span<const u32> ids, u32 start_pos) {
        require(!pending && start_pos == tokens.size() && ids.size() > start_pos && ids.size() <= max_context() &&
                    std::equal(tokens.begin(), tokens.end(), ids.begin()),
                "Invalid Nano prefix");
    }
    const ModelManifest &manifest() const override { return model; }
    u32 max_context() const override { return config.max_context; }
    u32 current_pos() const override { return tokens.size() - pending; }
    bool supports_spec_verify() const override { return config.spec_max_k > 0; }
    u32 validation_errors() const override { return errors.load(); }
    u32 greedy_token() const override {
        require(valid && !pending, "No current Nano logits");
        return winner;
    }
    EngineStats stats() const override {
        auto result = counters;
        result.free_vram_bytes = free_bytes();
        result.expert_dma_bytes = transferred;
        return result;
    }
    std::span<const float> prefill(std::span<const u32> ids, u32 start_pos, const CheckCancel &check) override {
        auto started = Clock::now();
        if (!start_pos)
            reset();
        validate(ids, start_pos);
        counters.cached_prefix_tokens = start_pos;
        while (start_pos < ids.size()) {
            if (check)
                check();
            auto count = std::min<size_t>(config.prefill_chunk, ids.size() - start_pos);
            forward(ids.subspan(start_pos, count), false, start_pos + count == ids.size());
            counters.prefill_tokens += count;
            start_pos += count;
        }
        counters.prefill_ms += elapsed(started);
        return {logits, vocab};
    }
    std::span<const float> decode(std::span<const u32> ids) override {
        auto started = Clock::now();
        validate(ids, ids.size() - 1);
        forward(ids.last(1), false, true);
        ++counters.decode_tokens;
        counters.decode_ms += elapsed(started);
        return {logits, vocab};
    }
    std::span<const float> verify_draft(std::span<const u32> ids, u32 k) override {
        auto started = Clock::now();
        require(k && k <= config.spec_max_k && ids.size() > k, "Invalid Nano verify length");
        validate(ids, ids.size() - k - 1);
        forward(ids.last(k + 1), true, true);
        pending = k + 1;
        ++counters.spec_steps;
        counters.spec_drafted += k;
        counters.decode_ms += elapsed(started);
        return {logits, pending * vocab};
    }
    void commit_verified(u32 accepted) override {
        auto started = Clock::now();
        require(accepted < pending, "Invalid Nano acceptance");
        // The next recurrent dispatch reads the selected row and writes from row zero.
        active = accepted;
        h_at = hidden + accepted * stride;
        tokens.resize(current_pos() + 1 + accepted);
        pending = 0;
        set_winner(accepted);
        counters.spec_accepted += accepted;
        counters.decode_tokens += accepted + 1;
        counters.decode_ms += elapsed(started);
    }
    size_t snapshot_bytes(u32 pos) const override {
        require(pos <= max_context(), "Invalid Nano checkpoint");
        return sizeof(StateSnapshot) + 4ull * (checkpoint + pos + uint64_t(kv_banks()) * pos * 320) +
               (has_mtp() ? 12288 : 0);
    }
    StateSnapshot snapshot() const override {
        require(!pending, "Cannot snapshot pending verification");
        StateSnapshot snap{current_pos(), tokens, {}};
        snap.state.resize(snapshot_bytes(snap.pos) - sizeof(StateSnapshot) - 4 * tokens.size());
        // Expert staging is idle between calls. DMA the live prefix instead of reading VRAM over BAR.
        auto copy = begin();
        barrier(copy, cs | VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        VkBufferCopy state_region{4ull * (state_at + active * checkpoint), 0, 4ull * checkpoint};
        vkCmdCopyBuffer(copy, vectors.handle, stage.handle, 1, &state_region);
        if (has_mtp()) {
            VkBufferCopy carry{4ull * h_at, snap.state.size() - 12288, 12288};
            vkCmdCopyBuffer(copy, vectors.handle, stage.handle, 1, &carry);
        }
        if (snap.pos) {
            std::array<VkBufferCopy, 9> rows;
            const uint64_t bytes = 1280ull * snap.pos;
            for (u32 i = 0; i < kv_banks(); ++i)
                rows[i] = {1280ull * i * max_context(), 4ull * checkpoint + i * bytes, bytes};
            vkCmdCopyBuffer(copy, history.handle, stage.handle, kv_banks(), rows.data());
        }
        barrier(copy, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(copy));
        run(copy);
        vkFreeCommandBuffers(device, pool, 1, &copy);
        std::memcpy(snap.state.data(), staging, snap.state.size());
        return snap;
    }
    void restore(const StateSnapshot &s) override {
        require(s.pos == s.token_history.size() &&
                    s.state.size() == snapshot_bytes(s.pos) - sizeof(StateSnapshot) - 4 * s.pos,
                "Invalid Nano snapshot");
        std::memcpy(data + state_at, s.state.data(), checkpoint * 4);
        void *kv = map(history);
        const size_t bytes = 1280ull * s.pos;
        for (u32 i = 0; i < kv_banks(); ++i)
            std::memcpy(static_cast<u32 *>(kv) + i * max_context() * 320,
                        s.state.data() + 4ull * checkpoint + i * bytes, bytes);
        vkUnmapMemory(device, history.memory);
        tokens = s.token_history;
        active = 0;
        h_at = hidden;
        if (has_mtp())
            std::memcpy(data + hidden, s.state.data() + s.state.size() - 12288, 12288);
        pending = 0;
        valid = false;
    }
    void reset() override {
        tokens.clear();
        active = 0;
        h_at = hidden;
        if (has_mtp())
            std::fill_n(data + hidden, 3072, 0.0f);
        pending = 0;
        valid = false;
        std::fill_n(data + state_at, checkpoint, 0.0f);
    }
};

} // namespace

std::unique_ptr<Engine> create_nano_engine(const ModelManifest &m, const EngineConfig &cfg) {
    m.validate_dimensions();
    require(cfg.max_context && cfg.max_context <= 32768 && cfg.prefill_chunk && cfg.prefill_chunk <= 512 &&
                cfg.spec_max_k <= 8,
            "Nano requires ctx <= 32768, chunk <= 512 and spec-max-k <= 8");
    auto engine = std::make_unique<Nano>(m, cfg);
    engine->init();
    return engine;
}

} // namespace rdna

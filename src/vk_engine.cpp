#include "vk_engine.hpp"
#include "expert_cache.hpp"
#include "io_uring_reader.hpp"
#include "route_prefetch.hpp"
#include "tiered_cache.hpp"

#include "vk_compute.hpp"
#include "prefill.hpp"

#include <charconv>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <map>
#include <numeric>
#include <thread>
#if defined(__x86_64__)
#include <immintrin.h>
#endif
#include <tuple>

namespace rdna {
namespace {

constexpr u32 cpu_layers = 12, max_expert_stride = 1024 * 4096;
constexpr u32 gather_stride = 2 * (8 * 12 + 128), prefill_stride = 256u << 10;

#if defined(__x86_64__)
__attribute__((target("avx2"))) static void stream_copy_4k(void *dst, const void *src, size_t bytes) {
    auto *d = static_cast<__m256i *>(dst);
    const auto *s = static_cast<const __m256i *>(src);
    const size_t n = bytes / 128;
    for (size_t i = 0; i < n; ++i) {
        __m256i v0 = _mm256_loadu_si256(s + 4 * i + 0);
        __m256i v1 = _mm256_loadu_si256(s + 4 * i + 1);
        __m256i v2 = _mm256_loadu_si256(s + 4 * i + 2);
        __m256i v3 = _mm256_loadu_si256(s + 4 * i + 3);
        _mm256_stream_si256(d + 4 * i + 0, v0);
        _mm256_stream_si256(d + 4 * i + 1, v1);
        _mm256_stream_si256(d + 4 * i + 2, v2);
        _mm256_stream_si256(d + 4 * i + 3, v3);
    }
    _mm_sfence();
    const size_t done = n * 128;
    if (done < bytes)
        std::memcpy(static_cast<uint8_t *>(dst) + done, static_cast<const uint8_t *>(src) + done, bytes - done);
}
#else
static void stream_copy_4k(void *dst, const void *src, size_t bytes) { std::memcpy(dst, src, bytes); }
#endif

// Lightweight persistent 4-thread DDR4 copy pool (3 workers + caller) to saturate dual-channel memory bandwidth
// on 2.5 MiB expert copies (gtt_to_ram, ram_to_stg, bounce_to_gtt).
struct CopyPool {
    struct Job {
        uint8_t *dst;
        const uint8_t *src;
        size_t bytes;
    };
    static constexpr size_t N_WORKERS = 3;
    std::vector<std::thread> workers;
    std::vector<Job> jobs;
    std::atomic<uint64_t> gen{0};
    std::atomic<size_t> next_job{0};
    std::atomic<uint32_t> done_workers{0};
    std::atomic<bool> stop{false};
    std::mutex mu;
    std::condition_variable cv;

    void start() {
        if (!workers.empty()) return;
        stop.store(false, std::memory_order_relaxed);
        workers.reserve(N_WORKERS);
        for (size_t w = 0; w < N_WORKERS; ++w) {
            workers.emplace_back([this] {
                uint64_t my_gen = 0;
                for (;;) {
                    uint64_t g = gen.load(std::memory_order_acquire);
                    if (g == my_gen) {
                        std::unique_lock<std::mutex> lk(mu);
                        cv.wait(lk, [&] { return stop.load(std::memory_order_relaxed) || gen.load(std::memory_order_acquire) != my_gen; });
                        if (stop.load(std::memory_order_relaxed)) return;
                        g = gen.load(std::memory_order_acquire);
                    }
                    my_gen = g;
                    run_jobs();
                    done_workers.fetch_add(1, std::memory_order_release);
                }
            });
        }
    }

    void shutdown() {
        if (workers.empty()) return;
        stop.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        for (auto &w : workers)
            if (w.joinable()) w.join();
        workers.clear();
    }

    ~CopyPool() { shutdown(); }

    void run_jobs() {
        const size_t total = jobs.size();
        for (;;) {
            size_t i = next_job.fetch_add(1, std::memory_order_relaxed);
            if (i >= total) break;
            stream_copy_4k(jobs[i].dst, jobs[i].src, jobs[i].bytes);
        }
    }

    void copy_many(const std::vector<Job> &in_jobs) {
        if (in_jobs.empty()) return;
        if (workers.empty()) start();
        jobs.clear();
        // Split each >= 1 MiB copy into 4x 4KiB-aligned stripes so even a single 2.5 MiB expert saturates all 4 threads.
        for (const auto &j : in_jobs) {
            if (j.bytes >= (1u << 20)) {
                size_t stripe = ((j.bytes / 4) + 4095) & ~size_t(4095);
                for (size_t off = 0; off < j.bytes; off += stripe) {
                    size_t len = std::min(stripe, j.bytes - off);
                    jobs.push_back({j.dst + off, j.src + off, len});
                }
            } else {
                jobs.push_back(j);
            }
        }
        next_job.store(0, std::memory_order_relaxed);
        done_workers.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            gen.fetch_add(1, std::memory_order_release);
        }
        cv.notify_all();
        run_jobs();
        while (done_workers.load(std::memory_order_acquire) < N_WORKERS) {
#if defined(__x86_64__)
            _mm_pause();
#endif
        }
    }
};

u32 param_u32(const json::Value &params, std::string_view key, u32 fallback) {
    if (auto *v = params.find(key)) {
        auto n = v->get<int64_t>();
        if (n < 0 || !std::in_range<u32>(n)) throw std::invalid_argument("Invalid arch parameter");
        return u32(n);
    }
    return fallback;
}

u32 decode_layer_count(const ModelManifest &m) {
    const u32 blocks = param_u32(m.arch_params, "block_count", 40);
    const u32 nextn = param_u32(m.arch_params, "nextn_predict_layers", 0);
    if (blocks <= nextn || blocks - nextn > 64) throw std::invalid_argument("Unsupported layer count");
    return blocks - nextn;
}
using expert_cache::link_stride;
constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
constexpr auto host = coherent | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
using Args = std::array<u32, 12>;
using Clock = std::chrono::steady_clock;

double elapsed(Clock::time_point start) {
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

uint64_t remaining(uint64_t total, uint64_t used) { return total > used ? total - used : 0; }

uint64_t available_ram_bytes() {
    std::ifstream in("/proc/meminfo");
    std::string key;
    uint64_t kb = 0;
    std::string unit;
    while (in >> key >> kb >> unit) {
        if (key == "MemAvailable:") return kb * 1024ull;
    }
    return 0;
}

// Optional fixed pacing for cold slab reads. Never delay inference or catch up on slow reads.
u32 load_rate() {
    const char *env = std::getenv("RDNA_LOAD_MIB_S");
    if (!env) return 0;
    u32 rate;
    auto end = env + std::strlen(env);
    auto parsed = std::from_chars(env, end, rate);
    if (parsed.ec != std::errc{} || parsed.ptr != end || !rate)
        throw std::invalid_argument("RDNA_LOAD_MIB_S must be a positive integer");
    return rate;
}

void load_slab(const fs::path &path, void *dst, size_t bytes, u32 rate) {
    if (!rate) return read_file(path, dst, bytes);
    std::ifstream file(path, std::ios::binary);
    auto *out = static_cast<char *>(dst);
    while (bytes) {
        const auto start = Clock::now();
        const auto size = std::min<size_t>(bytes, 8u << 20);
        if (!file.read(out, size)) throw std::runtime_error("Short slab: " + path.string());
        bytes -= size;
        out += size;
        std::this_thread::sleep_until(start + std::chrono::duration<double>(double(size) / (1u << 20) / rate));
    }
    if (file.peek() != EOF) throw std::runtime_error("Oversized slab: " + path.string());
}

} // namespace

struct VkEngine::Impl : Compute {
    ModelManifest model;
    const u32 vocab, layers, full_attn_interval, attn_layers;
    const u32 embd, ffn_exp, ffn_shexp, n_head, ssm_dt_rank, ssm_inner, conv_dim, q_dim, tile_stride;
    const bool is_qwen35, has_ple, has_hc, has_sparse_attn;
    u32 output_type = 14;
    const u32 limit, depth, width, dense_size, output_bytes;
    const uint64_t reserve;
    const bool stable_prefill;
    EngineStats counters;
    std::vector<u32> tokens;
    PromptInputs inputs;
    Lookup heads;
    struct Entry {
        u32 offset, size, stride, type;
    };
    std::map<std::string, Entry> index;
    std::map<std::tuple<std::string, u32, u32, u32, u32>, VkPipeline> kernels;
    std::vector<Buffer> banks;
    Buffer dummy_bank{};
    std::vector<bool> layer_pinned;
    ExpertPool cache{};
    Buffer history{}, readback{};
    float *data{}, *logits{};
    uint8_t *dense{}, *kv{};
    VkFence completed{};
    VkCommandBuffer cmd{}, decode_cmd{};
    using Pass = std::vector<VkCommandBuffer>;
    Pass suffix;
    static constexpr u32 wave_positions = 4 * 2048;
    u32 suffix_winner{};
    u32 layer = 0, cursor = 0, batch = 1, winner = 0;
    bool prompt = false, sparse = false, decoding = false, have_logits = false;
    u32 iq4_pairs, table, links, counts, position, group_at;
    u32 ple_history, state_end, gather_at, tiles_at, initial, scratch, logits_at, winner_at, decode_winner,
        prompt_depth;
    std::vector<u32> strides, layer_slots, layer_page;
    std::vector<u32> recurrent, history_at, pools, raw_keys;
    u32 kv_mirror = 0, mirror_depth = 0;
    u32 packed_input = 0, packed_width = 0, packed_at = 0;
    bool mirror_valid = false;
    bool tiered_mode = false;
    u32 tier_slot_stride = 0, tier_l1_slots = 0, tier_gtt_chunk_slots = 0;
    static constexpr u32 tier_stage_slots = 32;
    ZeroD2HTierPlanner tier_planner;
    IoUringBankReader uring_reader;
    IoUringBankReader uring_pf[2];
    CopyPool copy_pool;
    std::vector<CopyPool::Job> tier_copy_jobs;
    std::vector<Buffer> l2_gtt_bufs;
    std::vector<uint8_t *> l2_gtt_ptrs;
    uint8_t *l2_ram_buf = nullptr;
    uint8_t *nvme_bounce = nullptr;
    Buffer tier_stage_buf{}, tier_pf_stage_buf{};
    uint8_t *tier_stage_ptr = nullptr, *tier_pf_stage_ptr = nullptr;
    VkCommandBuffer tier_copy_cmd{}, tier_pf_copy_cmd{};
    VkSemaphore tier_pf_sem = VK_NULL_HANDLE;
    VkFence tier_pf_fence = VK_NULL_HANDLE;
    ZeroD2HTierPlanner::TransferPlan tier_plan;
    std::vector<IoUringBankReader::ReadReq> tier_nvme_reqs;
    std::vector<VkCommandBuffer> tier_pre, tier_post;
    VkCommandBuffer tier_head{};
    std::vector<u32> tier_ids_at, tier_pred_ids_at, tier_pred2_ids_at;
    uint64_t tier_l1_hits = 0, tier_l2_gtt_hits = 0, tier_l2_ram_hits = 0, tier_l3_misses = 0;
    uint64_t dec_l1_hits = 0, dec_l2_gtt_hits = 0, dec_l2_ram_hits = 0, dec_l3_misses = 0;
    uint64_t tier_prefetches = 0, tier_l1_prefetches = 0, tier_gtt_to_ram_cnt = 0;
    uint64_t tier_pred_hits = 0, tier_pred_total = 0;
    uint64_t tier_pred2_hits = 0, tier_pred2_total = 0;
    double tier_nvme_ms = 0, tier_cpu_ms = 0, tier_gpu_ms = 0;
    double tier_pf_dma_wait_ms = 0, tier_pf_nvme_wait_ms = 0;
    double dec_hit_gpu_ms = 0, dec_miss_gpu_ms = 0;
    uint64_t dec_hit_layers = 0, dec_miss_layers = 0;
    uint64_t tier_d2h_cnt = 0, tier_h2d_cnt = 0;
    bool tier_prefetch_enabled = true;
    RoutePrefetcher route_prefetcher;
    std::ofstream route_dump;
    u32 route_step = 0;
    u32 heap = 0;
    uint64_t heap_size = 0;
    fs::path drm;

    u32 ring_size() const { return (width + 6) & ~3u; }
    u32 output_offset() const { return dense_size + width * (embd * 2 + (has_ple ? 2176 : 0)); }
    bool is_full_attn(u32 l) const { return (l + 1) % full_attn_interval == 0; }

    void *map(Buffer buf) {
        void *p;
        VK_CHECK(vkMapMemory(device, buf.memory, 0, buf.size, 0, &p));
        return p;
    }

    u32 alloc(u32 n) {
        u32 at = cursor;
        cursor += n;
        require(cursor * 4ull <= vectors.size, "Vector storage exhausted");
        return at;
    }

    std::string blk(const std::string &key) const { return "blk." + std::to_string(layer) + "." + key; }

    u32 weight(const std::string &key) const { return index.at(blk(key)).offset; }
    u32 global_weight(const std::string &key) const { return index.at(key).offset; }

    void find_heap() {
        VkPhysicalDeviceMemoryProperties mem{};
        vkGetPhysicalDeviceMemoryProperties(physical, &mem);
        for (u32 i = 0; i < mem.memoryHeapCount; ++i) {
            auto h = mem.memoryHeaps[i];
            if ((h.flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) && h.size > heap_size) {
                heap = i;
                heap_size = h.size;
            }
        }
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        std::error_code ec;
        for (const auto &card : fs::directory_iterator("/sys/class/drm", ec)) {
            auto file = card.path().filename().string();
            if (!file.starts_with("card") || file.find('-') != file.npos) continue;
            auto dir = card.path() / "device";
            u32 vendor, id;
            if ((std::ifstream(dir / "vendor") >> std::hex >> vendor) &&
                (std::ifstream(dir / "device") >> std::hex >> id) && vendor == props.vendorID &&
                id == props.deviceID) {
                drm = dir;
                break;
            }
        }
    }

    uint64_t free_vram() const {
        uint64_t available = UINT64_MAX;
        if (memory_budget) {
            VkPhysicalDeviceMemoryBudgetPropertiesEXT budget{};
            budget.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT;
            VkPhysicalDeviceMemoryProperties2 props{};
            props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2;
            props.pNext = &budget;
            vkGetPhysicalDeviceMemoryProperties2(physical, &props);
            if (budget.heapBudget[heap])
                available = remaining(budget.heapBudget[heap], budget.heapUsage[heap]);
        }
        uint64_t total, used;
        if (!drm.empty() && (std::ifstream(drm / "mem_info_vram_total") >> total) &&
            (std::ifstream(drm / "mem_info_vram_used") >> used))
            available = std::min(available, remaining(total, used));
        if (available != UINT64_MAX) return available;
        // Without live telemetry leave half the heap to other users.
        return remaining(heap_size / 2, weights.size + vectors.size + 8 * cache.front().size);
    }

    void check_reserve() const {
        if (free_vram() < reserve) throw std::runtime_error("VRAM reserve exhausted");
    }

    void init_cache(uint64_t max_range, const fs::path &root, u32 rate) {
        // Leave another 192 MiB for pipelines and changes in desktop use.
        const uint64_t budget = std::min(max_range, remaining(free_vram(), reserve + (192ull << 20)) / 8);
        const u32 max_stride = std::max(slot_size, *std::max_element(strides.begin(), strides.end()));
        uint64_t pinned_bytes = 0, unpinned_row = 0;
        u32 unpinned_count = 0;
        for (u32 l = 0; l < layers; ++l) {
            if (layer_pinned[l])
                pinned_bytes += 32ull * strides[l];
            else {
                unpinned_row += strides[l];
                ++unpinned_count;
            }
        }
        auto transient = [&](u32 n) { return unpinned_count ? (32 - n) * max_stride : 0u; };
        auto required = [&](u32 n) { return pinned_bytes + n * unpinned_row + transient(n); };
        u32 rows = 0;
        while (rows < 32 && required(rows + 1) <= budget) ++rows;
        if (!rows && unpinned_count) throw std::runtime_error("Insufficient VRAM for expert cache and reserve");
        if (required(rows) > budget) throw std::runtime_error("Insufficient VRAM for pinned layers and reserve");
        uint64_t extra = budget - required(rows);
        u32 bytes = transient(rows);
        for (u32 l = 0; l < layers; ++l) {
            u32 n = layer_pinned[l] ? 32u : rows;
            if (!layer_pinned[l] && n < 32 && extra >= strides[l]) {
                ++n;
                extra -= strides[l];
            }
            layer_page[l] = bytes / 4096;
            layer_slots[l] = n * 8;
            counters.cache_slots += n * 8;
            bytes += n * strides[l];
            for (u32 s = 0; s < n * 8; ++s)
                put(table + 256 * l + s, ((layer_pinned[l] ? s : 256u) << 8) | s);
        }
        for (auto &b : cache)
            b = allocate(bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        // Preload any VRAM-pinned layers directly into cache[0..7] via one reusable staging buffer.
        uint64_t stage_bytes = 0;
        for (u32 l = 0; l < layers; ++l)
            if (layer_pinned[l]) stage_bytes = std::max<uint64_t>(stage_bytes, 256ull * strides[l]);
        if (stage_bytes) {
            Buffer stage = allocate(stage_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host);
            void *mapped = map(stage);
            VkCommandBuffer copy_cmd = begin();
            for (u32 l = 0; l < layers; ++l) {
                if (!layer_pinned[l]) continue;
                auto path = root / ("bank" + std::to_string(l) + ".slab");
                load_slab(path, mapped, 256ull * strides[l], rate);
                VK_CHECK(vkResetCommandBuffer(copy_cmd, 0));
                VkCommandBufferBeginInfo bi{};
                bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                VK_CHECK(vkBeginCommandBuffer(copy_cmd, &bi));
                for (u32 b = 0; b < 8; ++b) {
                    std::array<VkBufferCopy, 32> regions{};
                    for (u32 r = 0; r < 32; ++r) {
                        u32 e = r * 8 + b;
                        regions[r].srcOffset = uint64_t(e) * strides[l];
                        regions[r].dstOffset = uint64_t(layer_page[l]) * 4096 + uint64_t(r) * strides[l];
                        regions[r].size = strides[l];
                    }
                    vkCmdCopyBuffer(copy_cmd, stage.handle, cache[b].handle, 32, regions.data());
                }
                VK_CHECK(vkEndCommandBuffer(copy_cmd));
                submit(copy_cmd);
            }
            vkFreeCommandBuffers(device, pool, 1, &copy_cmd);
            vkUnmapMemory(device, stage.memory);
            release(stage);
        }
    }

    void init_tiered_cache(const fs::path &root, uint64_t gtt_budget) {
        u32 max_stride = 0;
        for (u32 s : strides) max_stride = std::max(max_stride, s);
        tier_slot_stride = max_stride;
        const uint64_t vram_budget = remaining(free_vram(), reserve + (96ull << 20));
        const u32 total_experts = layers * 256;
        const u32 l1_rows = u32(std::min<uint64_t>(vram_budget / (8ull * tier_slot_stride), (total_experts + 7) / 8));
        require(l1_rows >= 32, "Insufficient VRAM for 3-tier L1 expert cache (need >= 256 slots)");
        tier_l1_slots = l1_rows * 8;
        counters.cache_slots = tier_l1_slots;
        const uint64_t bank_bytes = uint64_t(l1_rows) * tier_slot_stride;
        for (auto &b : cache)
            b = allocate(bank_bytes,
                         VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                             VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                         VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);

        // Allocate GTT staging buffer (32 slots), async L1-prefetch staging buffer (8 slots), and NVMe bounce buffer.
        const size_t stage_bytes = size_t(tier_stage_slots) * tier_slot_stride;
        const size_t pf_stage_bytes = size_t(8) * tier_slot_stride;
        tier_stage_buf =
            allocate(stage_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
        tier_stage_ptr = static_cast<uint8_t *>(map(tier_stage_buf));
        tier_pf_stage_buf =
            allocate(pf_stage_bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
        tier_pf_stage_ptr = static_cast<uint8_t *>(map(tier_pf_stage_buf));
        nvme_bounce = static_cast<uint8_t *>(std::aligned_alloc(4096, (stage_bytes + 4095) & ~size_t(4095)));
        require(nvme_bounce != nullptr, "Failed to allocate aligned NVMe bounce buffer");

        // Allocate L2-GTT in <= 1 GiB chunks so each VkDeviceMemory stays well below limits.
        const uint64_t gtt_for_l2 = remaining(gtt_budget, stage_bytes + pf_stage_bytes + (256ull << 20));
        u32 l2_gtt_slots = u32(std::min<uint64_t>(gtt_for_l2 / tier_slot_stride, total_experts));
        tier_gtt_chunk_slots = std::max<u32>(1u, u32((1024ull << 20) / tier_slot_stride));
        u32 rem_gtt = l2_gtt_slots;
        while (rem_gtt > 0) {
            u32 chunk = std::min(rem_gtt, tier_gtt_chunk_slots);
            Buffer buf = allocate(uint64_t(chunk) * tier_slot_stride,
                                  VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
            l2_gtt_bufs.push_back(buf);
            l2_gtt_ptrs.push_back(static_cast<uint8_t *>(map(buf)));
            rem_gtt -= chunk;
        }

        // Allocate L2-RAM in regular page-aligned host RAM (breaks 15.62 GiB GTT cap).
        const u32 rem_after_gtt = total_experts > l2_gtt_slots ? total_experts - l2_gtt_slots : 0;
        const uint64_t ram_avail = available_ram_bytes();
        const uint64_t ram_for_l2 = remaining(ram_avail, 2560ull << 20);
        u32 l2_ram_slots = u32(std::min<uint64_t>(ram_for_l2 / tier_slot_stride, rem_after_gtt));
        if (l2_ram_slots > 0) {
            size_t ram_bytes = (size_t(l2_ram_slots) * tier_slot_stride + 4095) & ~size_t(4095);
            l2_ram_buf = static_cast<uint8_t *>(std::aligned_alloc(4096, ram_bytes));
            if (!l2_ram_buf) l2_ram_slots = 0;
        }

        tier_planner.init(layers, tier_l1_slots, l2_gtt_slots, l2_ram_slots, false);
        route_prefetcher.init(layers);
        const char *pf_env = std::getenv("RDNA_PREFETCH");
        tier_prefetch_enabled = !(pf_env && std::strcmp(pf_env, "0") == 0);
        uring_reader.open_banks(root, layers, 64);
        uring_pf[0].open_banks(root, layers, 16);
        uring_pf[1].open_banks(root, layers, 16);
        copy_pool.start();
        tier_copy_cmd = begin();
        VK_CHECK(vkEndCommandBuffer(tier_copy_cmd));
        tier_pf_copy_cmd = begin();
        VK_CHECK(vkEndCommandBuffer(tier_pf_copy_cmd));
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        VK_CHECK(vkCreateSemaphore(device, &sci, nullptr, &tier_pf_sem));
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &tier_pf_fence));

        if (const char *dump_dir = std::getenv("RDNA_DUMP_ROUTES")) {
            fs::create_directories(dump_dir);
            route_dump.open(fs::path(dump_dir) / "routes.csv", std::ios::trunc);
        }
        std::cerr << "[rdna-infer] 3-tier zero-D2H cache: L1=" << tier_l1_slots << " VRAM ("
                  << (uint64_t(tier_l1_slots) * tier_slot_stride >> 20) << " MiB), L2-GTT=" << l2_gtt_slots
                  << " (" << (uint64_t(l2_gtt_slots) * tier_slot_stride >> 20) << " MiB), L2-RAM=" << l2_ram_slots
                  << " (" << (uint64_t(l2_ram_slots) * tier_slot_stride >> 20) << " MiB), L2_total="
                  << (l2_gtt_slots + l2_ram_slots) << "/" << total_experts << " experts\n";
    }

    u32 tier_slot_address(u32 l1_slot) const {
        u32 page = (l1_slot / 8) * (tier_slot_stride / 4096);
        return (page << 3) | (l1_slot & 7u);
    }

    uint8_t *l2_gtt_ptr(u32 gtt_slot) const {
        u32 c = gtt_slot / tier_gtt_chunk_slots;
        u32 s = gtt_slot % tier_gtt_chunk_slots;
        return l2_gtt_ptrs[c] + size_t(s) * tier_slot_stride;
    }

    std::pair<VkBuffer, uint64_t> l2_gtt_loc(u32 gtt_slot) const {
        u32 c = gtt_slot / tier_gtt_chunk_slots;
        u32 s = gtt_slot % tier_gtt_chunk_slots;
        return {l2_gtt_bufs[c].handle, uint64_t(s) * tier_slot_stride};
    }

    // Execute a resolved Zero-D2H TransferPlan: CPU/NVMe transfers first, then record H2D ONLY into tier_copy_cmd.
    // Returns true if tier_copy_cmd has GPU H2D copies that must be submitted before compute.
    bool execute_tier_plan(const ZeroD2HTierPlanner::TransferPlan &plan, bool is_decode = false) {
        tier_l1_hits += plan.l1_hits;
        tier_l2_gtt_hits += plan.l2_gtt_hits;
        tier_l2_ram_hits += plan.l2_ram_hits;
        tier_l3_misses += plan.l3_misses;
        if (is_decode) {
            dec_l1_hits += plan.l1_hits;
            dec_l2_gtt_hits += plan.l2_gtt_hits;
            dec_l2_ram_hits += plan.l2_ram_hits;
            dec_l3_misses += plan.l3_misses;
        }
        counters.lru_hits += plan.l1_hits;
        counters.lru_misses += plan.l2_gtt_hits + plan.l2_ram_hits + plan.l3_misses;

        // 1. CPU demotions: L2-GTT -> L2-RAM before NVMe reads overwrite those GTT slots.
        if (!plan.gtt_to_ram.empty()) {
            tier_copy_jobs.clear();
            for (const auto &c : plan.gtt_to_ram) {
                tier_copy_jobs.push_back(
                    {l2_ram_buf + size_t(c.ram_slot) * tier_slot_stride, l2_gtt_ptr(c.gtt_slot), tier_slot_stride});
            }
            copy_pool.copy_many(tier_copy_jobs);
        }
        tier_gtt_to_ram_cnt += plan.gtt_to_ram.size();

        if (plan.h2d.empty()) return false;

        // 2. NVMe reads: bounce -> L2-GTT / stage in waves of tier_stage_slots.
        const bool fast_ram = plan.ram_to_stg.size() <= tier_stage_slots;
        bool ram_copied = false;
        auto do_ram_to_stg = [&] {
            tier_copy_jobs.clear();
            for (const auto &p : plan.ram_to_stg) {
                tier_copy_jobs.push_back({tier_stage_ptr + size_t(p.stage_idx) * tier_slot_stride,
                                          l2_ram_buf + size_t(p.ram_slot) * tier_slot_stride, tier_slot_stride});
            }
            copy_pool.copy_many(tier_copy_jobs);
            ram_copied = true;
        };
        for (size_t i = 0; i < plan.nvme_reads.size(); i += tier_stage_slots) {
            size_t end = std::min(plan.nvme_reads.size(), i + tier_stage_slots);
            tier_nvme_reqs.clear();
            for (size_t j = i; j < end; ++j) {
                const auto &r = plan.nvme_reads[j];
                u32 l = r.key / 256, eid = r.key % 256;
                tier_nvme_reqs.push_back({l, uint64_t(eid) * strides[l], strides[l],
                                          nvme_bounce + (j - i) * tier_slot_stride});
            }
            auto t_nv = Clock::now();
            uint32_t submitted = uring_reader.submit_batch(tier_nvme_reqs);
            if (!ram_copied && fast_ram && !plan.ram_to_stg.empty()) do_ram_to_stg();
            if (submitted) {
                uring_reader.wait_batch(submitted);
                tier_nvme_ms += elapsed(t_nv);
                tier_copy_jobs.clear();
                for (size_t j = i; j < end; ++j) {
                    const auto &r = plan.nvme_reads[j];
                    u32 l = r.key / 256;
                    uint8_t *dst = (r.gtt_slot != SlotLRU::NIL)
                                       ? l2_gtt_ptr(r.gtt_slot)
                                       : (tier_stage_ptr + size_t(r.stage_idx) * tier_slot_stride);
                    tier_copy_jobs.push_back({dst, nvme_bounce + (j - i) * tier_slot_stride, strides[l]});
                }
                copy_pool.copy_many(tier_copy_jobs);
            }
        }
        if (!ram_copied && fast_ram && !plan.ram_to_stg.empty()) do_ram_to_stg();

        // 3. Fast path (always in decode, and when L2-RAM promotes <= 32): ONE H2D command buffer!
        if (fast_ram) {
            tier_h2d_cnt += plan.h2d.size();
            VK_CHECK(vkResetCommandBuffer(tier_copy_cmd, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(tier_copy_cmd, &bi));
            for (const auto &h : plan.h2d) {
                VkBuffer src_buf = tier_stage_buf.handle;
                uint64_t src_off = uint64_t(h.src_slot) * tier_slot_stride;
                if (h.src == ZeroD2HTierPlanner::H2DSrc::L2Gtt) std::tie(src_buf, src_off) = l2_gtt_loc(h.src_slot);
                VkBufferCopy reg{src_off, uint64_t(h.l1_slot / 8) * tier_slot_stride, tier_slot_stride};
                vkCmdCopyBuffer(tier_copy_cmd, src_buf, cache[h.l1_slot & 7u].handle, 1, &reg);
            }
            barrier(tier_copy_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            VK_CHECK(vkEndCommandBuffer(tier_copy_cmd));
            return true;
        }

        // Prefill burst path (> 32 L2-RAM promotes when direct_ram_dma is off): flush L2-RAM in waves of 32, then GTT.
        auto run_copy = [&](auto &&record) {
            VK_CHECK(vkResetCommandBuffer(tier_copy_cmd, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(tier_copy_cmd, &bi));
            record();
            VK_CHECK(vkEndCommandBuffer(tier_copy_cmd));
            submit(tier_copy_cmd);
        };
        for (size_t i = 0; i < plan.ram_to_stg.size(); i += tier_stage_slots) {
            size_t end = std::min(plan.ram_to_stg.size(), i + tier_stage_slots);
            for (size_t j = i; j < end; ++j) {
                std::memcpy(tier_stage_ptr + (j - i) * tier_slot_stride,
                            l2_ram_buf + size_t(plan.ram_to_stg[j].ram_slot) * tier_slot_stride, tier_slot_stride);
            }
            tier_h2d_cnt += (end - i);
            run_copy([&] {
                for (size_t j = i; j < end; ++j) {
                    u32 l1s = plan.ram_to_stg[j].l1_slot;
                    VkBufferCopy reg{uint64_t(j - i) * tier_slot_stride, uint64_t(l1s / 8) * tier_slot_stride,
                                     tier_slot_stride};
                    vkCmdCopyBuffer(tier_copy_cmd, tier_stage_buf.handle, cache[l1s & 7u].handle, 1, &reg);
                }
                barrier(tier_copy_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            });
        }
        std::vector<ZeroD2HTierPlanner::GpuH2D> direct_h2d;
        for (const auto &h : plan.h2d)
            if (h.src != ZeroD2HTierPlanner::H2DSrc::Stage) direct_h2d.push_back(h);
        if (!direct_h2d.empty()) {
            tier_h2d_cnt += direct_h2d.size();
            VK_CHECK(vkResetCommandBuffer(tier_copy_cmd, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(tier_copy_cmd, &bi));
            for (const auto &h : direct_h2d) {
                auto [src_buf, src_off] = l2_gtt_loc(h.src_slot);
                VkBufferCopy reg{src_off, uint64_t(h.l1_slot / 8) * tier_slot_stride, tier_slot_stride};
                vkCmdCopyBuffer(tier_copy_cmd, src_buf, cache[h.l1_slot & 7u].handle, 1, &reg);
            }
            barrier(tier_copy_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            VK_CHECK(vkEndCommandBuffer(tier_copy_cmd));
            return true;
        }
        return false;
    }

    // Only the LRU metadata changes representation. Weights stay at their native
    // page offsets in the same eight buffers across both directions.
    void switch_cache(bool decode) {
        if (tiered_mode || decoding == decode) return;
        std::vector<u32> tags(layers * 256);
        std::vector<u32> nodes(layers * link_stride, 0);
        std::memcpy(tags.data(), data + table, tags.size() * sizeof(u32));
        if (!decode) std::memcpy(nodes.data(), data + links, nodes.size() * sizeof(u32));
        for (u32 l = 0; l < layers; ++l) {
            auto *t = tags.data() + 256 * l;
            auto *list = nodes.data() + link_stride * l;
            const u32 n = layer_slots[l];
            if (decode)
                expert_cache::to_links(t, list, l, n);
            else
                expert_cache::to_tags(t, list, n);
        }
        std::memcpy(data + table, tags.data(), tags.size() * sizeof(u32));
        if (decode) std::memcpy(data + links, nodes.data(), nodes.size() * sizeof(u32));
        decoding = decode;
    }

    Impl(const ModelManifest &m, const EngineConfig &cfg)
        : Compute(!cfg.validation, true, true), model(m), vocab(m.vocab_size), layers(decode_layer_count(m)),
          full_attn_interval(param_u32(m.arch_params, "full_attention_interval", 4)),
          attn_layers(layers / full_attn_interval),
          embd(param_u32(m.arch_params, "embedding_length", 2048)),
          ffn_exp(param_u32(m.arch_params, "expert_feed_forward_length", 512)),
          ffn_shexp(param_u32(m.arch_params, "expert_shared_feed_forward_length", ffn_exp)),
          n_head(param_u32(m.arch_params, "attention.head_count", 16)),
          ssm_dt_rank(param_u32(m.arch_params, "ssm.time_step_rank", 32)),
          ssm_inner(param_u32(m.arch_params, "ssm.inner_size", ssm_dt_rank * 128)),
          conv_dim(4096 + ssm_inner), q_dim(n_head * 256), tile_stride(q_dim + 2 * n_head),
          is_qwen35(m.arch == "qwen35moe"), has_ple(!is_qwen35),
          has_hc(!is_qwen35), has_sparse_attn(!is_qwen35), limit(cfg.max_context), depth((limit + 7) & ~7u),
          width(cfg.prefill_chunk), dense_size(fs::file_size(cfg.model_dir / "dense.slab")),
          output_bytes(fs::file_size(cfg.model_dir / "output.slab")),
          reserve(uint64_t(cfg.vram_reserve_mb) << 20), stable_prefill(cfg.stable_prefill),
          inputs(cfg.model_dir, width, has_ple, embd * 2), layer_pinned(layers, false), strides(layers, 0),
          layer_slots(layers, 0), layer_page(layers, 0), recurrent(layers, 0), history_at(layers, 0),
          pools(layers, 0), raw_keys(layers, 0) {}

    void init(const fs::path &root) {
        find_heap();
        tokens.reserve(limit);
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(physical, &props);
        const auto max_range = props.limits.maxStorageBufferRange;
        const auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | coherent;
        const auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
        const uint64_t weight_bytes = uint64_t(output_offset()) + output_bytes;
        const uint64_t kv_bytes = (uint64_t(depth) * 1088 * attn_layers + 4095) & ~4095ull;
        const uint64_t state_bytes =
            uint64_t(layers - attn_layers) * (3ull * conv_dim + uint64_t(ssm_dt_rank) * 128 * 128) * 4 +
            (has_ple ? 9ull * 8192 * 4 : 0) + (24ull << 20);
        const uint64_t vector_bytes = state_bytes + (has_sparse_attn ? (depth / 4) * attn_layers * 128 * 4 : 0) +
                                      depth * gather_stride * 4 +
                                      std::max(64u << 20, ((width + 3) & ~3u) * prefill_stride * 4);
        require(weight_bytes <= max_range && kv_bytes <= max_range && vector_bytes <= max_range,
                "Context or model exceeds storage buffer range");
        require(inputs.embedding.bytes >= uint64_t(embd) * 2 * vocab, "Invalid embedding size");
        if (dense_size != fs::file_size(root / "dense.slab") || output_offset() < dense_size)
            throw std::invalid_argument("Dense slab exceeds 32-bit weight addressing");
        if (free_vram() < reserve + weight_bytes + vector_bytes)
            throw std::runtime_error("Insufficient VRAM for fixed buffers and reserve");
        weights = allocate(weight_bytes, storage, local);
        dense = static_cast<uint8_t *>(map(weights));
        const u32 rate = load_rate();
        load_slab(root / "dense.slab", dense, dense_size, rate);
        load_slab(root / "output.slab", dense + output_offset(), output_bytes, rate);
        vectors = allocate(vector_bytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                           local);
        data = static_cast<float *>(map(vectors));
        history = allocate(kv_bytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host);
        kv = static_cast<uint8_t *>(map(history));
        readback = allocate(vocab * 4, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
        logits = static_cast<float *>(map(readback));

        std::ifstream manifest(root / model.slabs_index);
        std::string key, slab, hash;
        uint64_t offset, size, count, stride;
        int type;
        while (manifest >> key) {
            require(bool(manifest >> slab >> offset >> size >> count >> stride >> hash >> type),
                    "Invalid slab index");
            if (slab == "output") {
                if (type >= 0) output_type = u32(type);
                continue;
            }
            if (slab == "lookup" || slab == "embedding") continue;
            bool fixed = slab == "dense";
            require(size <= stride && offset <= stride - size && stride <= (fixed ? dense_size : max_expert_stride) &&
                        count == (fixed ? 1u : 256u),
                    "Invalid slab range");
            require(index.emplace(key, Entry{u32(offset), u32(size), u32(stride), u32(type)}).second,
                    "Duplicate tensor");
        }
        require(manifest.eof() && !index.empty(), "Missing slab index");
        if (has_ple) {
            auto params = [&](const char *key, auto &values) {
                auto t = index.at(key);
                require(t.size >= sizeof values && t.offset + sizeof values <= dense_size,
                        "Missing lookup parameter");
                std::memcpy(values.data(), dense + t.offset, sizeof values);
            };
            params("layer_multipliers", heads.multipliers);
            params("head_vocab_sizes", heads.head_sizes);
            params("head_offsets", heads.head_offsets);
        }
        uint64_t gtt_budget = UINT64_MAX;
        if (!drm.empty()) {
            uint64_t gtt_total = 0, gtt_used = 0;
            if ((std::ifstream(drm / "mem_info_gtt_total") >> gtt_total) &&
                (std::ifstream(drm / "mem_info_gtt_used") >> gtt_used))
                gtt_budget = remaining(remaining(gtt_total, gtt_used), 1536ull << 20);
        }
        uint64_t total_bank_bytes = 0;
        for (layer = 0; layer < layers; ++layer) {
            auto path = root / ("bank" + std::to_string(layer) + ".slab");
            size_t length = fs::file_size(path);
            require(length == index.at(blk("ffn_gate_exps.weight")).stride * 256 && length &&
                        length % (256 * 4096) == 0 && length <= max_range,
                    "Invalid expert bank");
            strides[layer] = length / 256;
            total_bank_bytes += length;
        }
        for (u32 l = 0; l < layers && total_bank_bytes > gtt_budget; ++l) {
            layer_pinned[l] = true;
            total_bank_bytes -= 256ull * strides[l];
        }
        uint64_t pinned_needed = 0;
        for (u32 l = 0; l < layers; ++l)
            if (layer_pinned[l]) pinned_needed += 256ull * strides[l];
        const bool force_tiered = std::getenv("RDNA_3TIER") != nullptr;
        const uint64_t avail_vram_for_cache = remaining(free_vram(), reserve + (96ull << 20));
        if (force_tiered || (pinned_needed > 0 && pinned_needed + (512ull << 20) > avail_vram_for_cache)) {
            tiered_mode = true;
            std::fill(layer_pinned.begin(), layer_pinned.end(), false);
        }
        constexpr int levels[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        iq4_pairs = alloc(256);
        for (u32 i = 0; i < 256; ++i)
            put(iq4_pairs + i, (levels[i % 16] & 255) | ((levels[i / 16] & 255) << 8));
        table = alloc(256 * layers);
        links = alloc(link_stride * layers);
        counts = alloc(layers + 1);
        position = alloc(width);
        group_at = alloc(9 + 512 + 3 * 256 + 8 * width);
        // Keep the large checkpoint upload page-aligned across prompt widths.
        alloc((-cursor) & 1023u);
        ple_history = has_ple ? alloc(9 * 8192) : cursor;
        for (u32 l = 0; l < layers; ++l)
            if (!is_full_attn(l)) {
                history_at[l] = alloc(3 * conv_dim);
                recurrent[l] = alloc(ssm_dt_rank * 128 * 128);
            }
        state_end = cursor;
        if (has_sparse_attn) {
            for (u32 l = 0; l < layers; ++l)
                if (is_full_attn(l)) {
                    pools[l] = alloc(depth / 4 * 128);
                    raw_keys[l] = alloc((ring_size() + 3) * 128);
                }
        }
        gather_at = alloc(depth * gather_stride);
        tiles_at = alloc(65 * tile_stride);
        initial = alloc(has_hc ? 8192 : embd);
        scratch = cursor;
        require(initial + ((width + 3) & ~3u) * prefill_stride <= vectors.size / 4,
                "Prefill scratch exceeds buffer");
        // One tile for layer scratch, one for the full-vocabulary head.
        kv_mirror = initial + 2 * prefill_stride;
        mirror_depth = std::min<uint64_t>(depth, (vectors.size / 4 - kv_mirror) / (4 * attn_layers * 68)) & ~7u;
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device, &fi, nullptr, &completed));
        if (tiered_mode) {
            init_tiered_cache(root, gtt_budget);
            dummy_bank = allocate(4096, storage, host);
            banks.assign(layers, dummy_bank);
            bind_buffers(sizeof(Args), history, &cache, banks);
            reset();
            record_tiered_decode();
        } else {
            init_cache(max_range, root, rate);
            banks.resize(layers);
            Buffer first_unpinned{};
            for (layer = 0; layer < layers; ++layer) {
                if (layer_pinned[layer]) continue;
                auto path = root / ("bank" + std::to_string(layer) + ".slab");
                size_t length = 256ull * strides[layer];
                banks[layer] = allocate(length, storage, host);
                load_slab(path, map(banks[layer]), length, rate);
                vkUnmapMemory(device, banks[layer].memory);
                if (!first_unpinned.handle) first_unpinned = banks[layer];
            }
            if (!first_unpinned.handle) {
                dummy_bank = allocate(4096, storage, host);
                first_unpinned = dummy_bank;
            }
            for (u32 l = 0; l < layers; ++l)
                if (layer_pinned[l]) banks[l] = first_unpinned;
            bind_buffers(sizeof(Args), history, &cache, banks);
            reset();
            record_decode();
            // A single prompt row has different arithmetic from decode. Its short
            // attention dispatch only needs the live position at submission time.
            if (stable_prefill) {
                prompt_depth = std::min(depth, wave_positions);
                suffix = record_prefill(1, prompt_depth > 2048, true);
                suffix_winner = winner_at;
            }
        }
        check_reserve();
    }

    ~Impl() {
        VK_CHECK(vkDeviceWaitIdle(device));
        for (auto &entry : kernels) vkDestroyPipeline(device, entry.second, nullptr);
        if (data) vkUnmapMemory(device, vectors.memory);
        if (dense) vkUnmapMemory(device, weights.memory);
        if (kv) vkUnmapMemory(device, history.memory);
        if (logits) vkUnmapMemory(device, readback.memory);
        if (tiered_mode) {
            uint64_t total_acc = tier_l1_hits + tier_l2_gtt_hits + tier_l2_ram_hits + tier_l3_misses;
            if (total_acc > 0) {
                double l1p = 100.0 * double(tier_l1_hits) / double(total_acc);
                double l12p = 100.0 * double(tier_l1_hits + tier_l2_gtt_hits + tier_l2_ram_hits) / double(total_acc);
                std::cerr << "[rdna-infer] 3-tier stats: acc=" << total_acc << " L1=" << l1p << "% L1+L2=" << l12p
                          << "% (L2-GTT=" << tier_l2_gtt_hits << " L2-RAM=" << tier_l2_ram_hits
                          << " L3-NVMe=" << tier_l3_misses << " pf_nvme=" << tier_prefetches
                          << " pf_l1=" << tier_l1_prefetches
                          << " d2h=" << tier_d2h_cnt << " h2d=" << tier_h2d_cnt
                          << " gtt2ram=" << tier_gtt_to_ram_cnt
                          << " dec_cpu_ms=" << tier_cpu_ms << " dec_gpu_ms=" << tier_gpu_ms
                          << " pf_dma_wait_ms=" << tier_pf_dma_wait_ms
                          << " pf_nvme_wait_ms=" << tier_pf_nvme_wait_ms
                          << " nvme_ms=" << tier_nvme_ms << " uring=" << uring_reader.using_io_uring() << ")\n";
                uint64_t dec_acc = dec_l1_hits + dec_l2_gtt_hits + dec_l2_ram_hits + dec_l3_misses;
                if (dec_acc > 0) {
                    double dl1 = 100.0 * double(dec_l1_hits) / double(dec_acc);
                    double dl12 = 100.0 * double(dec_l1_hits + dec_l2_gtt_hits + dec_l2_ram_hits) / double(dec_acc);
                    std::cerr << "[rdna-infer] 3-tier decode: acc=" << dec_acc << " L1=" << dl1 << "% L1+L2=" << dl12
                              << "% (L2-GTT=" << dec_l2_gtt_hits << " L2-RAM=" << dec_l2_ram_hits
                              << " L3-NVMe=" << dec_l3_misses
                              << " hit_layers=" << dec_hit_layers << " (" << dec_hit_gpu_ms << "ms)"
                              << " miss_layers=" << dec_miss_layers << " (" << dec_miss_gpu_ms << "ms)";
                    if (tier_pred_total > 0) {
                        std::cerr << " pred1_recall="
                                  << (100.0 * double(tier_pred_hits) / double(tier_pred_total)) << "%";
                    }
                    if (tier_pred2_total > 0) {
                        std::cerr << " pred2_recall="
                                  << (100.0 * double(tier_pred2_hits) / double(tier_pred2_total)) << "%";
                    }
                    std::cerr << ")\n";
                }
            }
            if (tier_stage_ptr) vkUnmapMemory(device, tier_stage_buf.memory);
            if (tier_stage_buf.handle) release(tier_stage_buf);
            if (tier_pf_stage_ptr) vkUnmapMemory(device, tier_pf_stage_buf.memory);
            if (tier_pf_stage_buf.handle) release(tier_pf_stage_buf);
            if (tier_pf_sem != VK_NULL_HANDLE) vkDestroySemaphore(device, tier_pf_sem, nullptr);
            if (tier_pf_fence != VK_NULL_HANDLE) vkDestroyFence(device, tier_pf_fence, nullptr);
            for (size_t i = 0; i < l2_gtt_bufs.size(); ++i) {
                if (l2_gtt_ptrs[i]) vkUnmapMemory(device, l2_gtt_bufs[i].memory);
                release(l2_gtt_bufs[i]);
            }
            copy_pool.shutdown();
            std::free(l2_ram_buf);
            std::free(nvme_bounce);
            uring_pf[0].close_all();
            uring_pf[1].close_all();
            uring_reader.close_all();
        } else {
            for (u32 l = 0; l < layers; ++l)
                if (!layer_pinned[l] && l < banks.size()) release(banks[l]);
        }
        if (dummy_bank.handle) release(dummy_bank);
        for (auto b : cache) release(b);
        release(readback);
        release(history);
        vkDestroyFence(device, completed, nullptr);
    }

    void put(u32 at, u32 x) { data[at] = std::bit_cast<float>(x); }

    VkPipeline kernel(const std::string &name, u32 op, u32 mode, u32 columns, u32 tile) {
        auto shader = (prompt || (tiered_mode && name == "router") ? "prefill_" : "") + name;
        if (shader == "prefill_block" || shader == "prefill_gdn_apply" || shader == "router" ||
            shader == "qsa")
            shader = "engine_" + shader;
        auto &pipeline = kernels[{shader, op, mode, columns, tile}];
        if (!pipeline) {
            auto path = fs::path(SHADER_DIR) / (shader + ".spv");
            bool wave32 = name == "routed" || name == "moe" || name == "moe_gu" || name == "mmq" || name == "mmq4" ||
                          name == "mmq64" || name == "gdn_prepare" || name == "gdn_apply" ||
                          (name == "dense" && mode == 32);
            pipeline = make_pipeline(path.c_str(), op, mode, wave32 ? 32 : 64, columns, tile);
        }
        return pipeline;
    }

    void dispatch(const std::string &name, u32 op, Args args, u32 rows, u32 mode = 0, bool sync = true,
                  u32 indirect = 0) {
        if (!cmd) {
            cmd = begin();
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0,
                                    nullptr);
        }
        bool matrix = name == "dense" || name == "projection" || name == "mmq" || name == "mmq64";
        u32 columns = matrix ? args[4] : 0;
        const u32 groups = rows > 262140 ? 32 : rows > 65535 ? 4 : 1;
        require(rows && rows % groups == 0 && rows / groups <= 65535, "Invalid dispatch");
        bool tiled = name == "dense" || name == "projection" || (name == "router" && op == 0) ||
                     (name == "block" && (op == 3 || op == 5));
        // Elementwise kernels only specialize whether the Z offset is needed.
        u32 tile = 1;
        u32 z = tiled ? 1 : batch;
        if (prompt) {
            if (name == "mmq64") {
                tile = 64;
                z = (batch + 63) / 64;
                args[11] = batch;
            } else if (name == "mmq") {
                tile = 32;
                z = (batch + 31) / 32;
                args[11] = batch;
            } else if (matrix) {
                tile = batch == 1 ? 1 : 4;
                z = (batch + tile - 1) / tile;
                args[11] = batch;
            } else if (name == "gdn_prepare") {
                z = (batch + 31) / 32;
                args[11] = batch;
            } else if (name == "gdn_apply") {
                z = 1;
                args[11] = batch;
            } else if (name == "block" && (op == 3 || op == 5))
                args[11] = batch;
            else if (name == "router")
                z = batch;
            else if (name == "group" || name == "moe" || name == "moe_gu" || (name == "qsa" && op == 5))
                z = 1;
        }
        if (prompt && name == "mmq" && batch <= 4) {
            if (op == 8) {
                rows = args[5];
                z = batch;
            } else
                rows = (args[5] + 7) / 8;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel("mmq4", op, 32, columns, 4));
        } else
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel(name, op, mode, columns, tile));
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args.data());
        if (name == "mmq" && args[5] <= 512 && args[4] >= 2048 && args[4] % 512 == 0)
            vkCmdDispatch(cmd, rows, 4, z);
        else if (indirect)
            vkCmdDispatchIndirect(cmd, vectors.handle, 4ull * indirect);
        else
            vkCmdDispatch(cmd, rows / groups, groups, z);
        if (name == "group" && op == 0)
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_DRAW_INDIRECT_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT |
                        VK_ACCESS_INDIRECT_COMMAND_READ_BIT);
        else if (sync)
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    VkCommandBuffer finish(bool output) {
        if (output) {
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            VkBufferCopy range{4ull * logits_at, 0, vocab * 4};
            vkCmdCopyBuffer(cmd, vectors.handle, readback.handle, 1, &range);
        }
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_HOST_BIT,
                VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
        return std::exchange(cmd, VK_NULL_HANDLE);
    }

    void submit_many(const VkCommandBuffer *buffers, u32 count) {
        VkSubmitInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        info.commandBufferCount = count;
        info.pCommandBuffers = buffers;
        VK_CHECK(vkQueueSubmit(compute, 1, &info, completed));
        VK_CHECK(vkWaitForFences(device, 1, &completed, VK_TRUE, UINT64_MAX));
        VK_CHECK(vkResetFences(device, 1, &completed));
    }

    void submit(VkCommandBuffer buffer) { submit_many(&buffer, 1); }

    // A one-token suffix must use the same input quantization as a full tile.
    bool use_mmq() const { return prompt && (batch > 1 || (stable_prefill && layer < layers)); }

    u32 matrix(const std::string &key, u32 x, u32 width, u32 rows, bool sync = true, bool global = false) {
        const auto &t = index.at(global ? key + ".weight" : blk(key + ".weight"));
        u32 type = t.type;
        u32 block = type == 0    ? 1024
                    : type == 30 ? 512
                    : type == 8  ? 272
                    : type == 12 ? 144
                    : type == 13 ? 176
                    : type == 14 ? 210
                                 : 136;
        require(t.size == width / 256 * rows * block, "Wrong matrix shape");
        if (use_mmq() && rows > 1 && (type == 30 || type == 0)) {
            if (rows <= 512 && width >= 2048 && width % 512 == 0) {
                u32 tmp = alloc(4 * rows);
                dispatch("mmq", type, {tmp, x, t.offset, 0, width, rows}, (rows + 31) / 32, 128, true);
                u32 dest = alloc(rows);
                dispatch("block", 19, {dest, tmp, 0, 0, rows}, (rows + 63) / 64, has_hc && width == 8192 ? 1 : 0, sync);
                return dest;
            }
            u32 dest = alloc(rows);
            dispatch("mmq", type, {dest, x, t.offset, 0, width, rows}, (rows + 31) / 32, 128, sync);
            return dest;
        }
        if (use_mmq() && rows > 1 &&
            (type == 8 || type == 12 || type == 13 || type == 14 || type == 23)) {
            // Projections sharing an immutable activation also share its Q8_1 blocks.
            if (packed_input != x || packed_width != width) {
                alloc((-cursor) & 3u);
                packed_input = x;
                packed_width = width;
                packed_at = alloc(width / 32 * 9);
                dispatch("block", 14, {packed_at, x}, width / 256, 1);
            }
            u32 packed = packed_at;
            if (rows >= 1024 && batch >= 64) {
                u32 dest = alloc(rows);
                dispatch("mmq64", type, {dest, packed, t.offset, iq4_pairs, width, rows}, (rows + 63) / 64,
                         128, sync);
                return dest;
            }
            if (rows <= 512 && width >= 2048 && width % 512 == 0) {
                u32 tmp = alloc(4 * rows);
                dispatch("mmq", type, {tmp, packed, t.offset, iq4_pairs, width, rows}, (rows + 31) / 32, 128,
                         true);
                u32 dest = alloc(rows);
                dispatch("block", 19, {dest, tmp, 0, 0, rows}, (rows + 63) / 64, has_hc && width == 8192 ? 1 : 0, sync);
                return dest;
            }
            u32 dest = alloc(rows);
            dispatch("mmq", type, {dest, packed, t.offset, iq4_pairs, width, rows}, (rows + 31) / 32, 128,
                     sync);
            return dest;
        }
        if ((type == 13 && (!has_hc || width >= 4096)) || (type == 23 && width >= 4096)) {
            u32 packed = alloc(width / 32 * 9);
            dispatch("block", 14, {packed, x}, width / 256);
            x = packed;
        }
        u32 dest = alloc(rows);
        u32 group = (width >= 4096 && rows <= 4096) || (type == 13 && !has_hc) ? 256 : 64;
        if (type == 8 && width == 256) group = 32;
        if (!prompt && type == 8 && width == 256 && rows % 4 == 0) {
            type = 108;
            rows /= 4;
        }
        if (!prompt && type == 23 && width == 2048 && rows % 4 == 0) {
            type = 123;
            group = 256;
            rows /= 4;
        }
        dispatch(type == 14 ? "projection" : "dense", type == 14 ? 0 : type,
                 {dest, x, t.offset, iq4_pairs, width}, rows, group, sync);
        return dest;
    }

    u32 norm(u32 x, u32 gamma, u32 n, u32 rows, u32 stride, u32 scale_stride, u32 op = 0, u32 gate = 0,
             bool sync = true) {
        u32 out = alloc(n * rows);
        dispatch("norm", op, {out, x, gamma, gate, n, stride, scale_stride}, rows, std::min(n, 512u), sync);
        return out;
    }

    u32 element(u32 op, u32 n, u32 x, u32 y = 0, u32 z = 0, u32 mode = 0) {
        u32 out = alloc(n);
        Args args{out, x, y, z};
        dispatch("block", op, args, (n + 63) / 64, mode);
        return out;
    }

    u32 ple(u32 residual) {
        u32 emb = element(6, 2048, dense_size);
        u32 key = matrix("ple_key", emb, 2048, 8192, false);
        u32 val = matrix("ple_value", emb, 2048, 2048);
        key = norm(key, weight("ple_norm_key.weight"), 2048, 4, 2048, 2048, 0, 0, false);
        u32 query = norm(residual, weight("ple_norm_query.weight"), 2048, 4, 2048, 2048);
        u32 gate = alloc(4);
        dispatch("block", 7, {gate, key, query}, 4);
        u32 gated = element(8, 8192, val, gate);
        u32 normalized = norm(gated, weight("ple_norm_conv.weight"), 2048, 4, 2048, 2048);
        u32 conv = element(3, 8192, normalized, ple_history, weight("ple_conv1d.weight"), 1);
        conv = element(15, 8192, conv);
        return element(9, 8192, residual, gated, conv);
    }

    std::pair<u32, u32> mixer(u32 &residual, u32 attn = 0, u32 inject = 0) {
        bool ffn = attn != 0;
        std::string prefix = ffn ? "hc_ffn_" : "hc_attn_";
        u32 gamma = weight(prefix + "norm.weight");
        u32 normalized = alloc(8192);
        if (ffn) {
            u32 combined = alloc(8192);
            dispatch("norm", 3, {normalized, residual, gamma, 0, 2048, 2048, 2048, attn, inject, combined}, 4,
                     512);
            residual = combined;
        } else
            dispatch("norm", 0, {normalized, residual, gamma, 0, 2048, 2048, 2048}, 4, 512);
        u32 activated = matrix(prefix + "down_inject", normalized, 8192, 260);
        u32 gate = matrix(prefix + "up", activated, 256, 8192);
        u32 pack = ffn && !prompt && layer >= cpu_layers ? 1 : 0;
        if (!ffn && !use_mmq()) {
            auto key = is_full_attn(layer) ? "attn_q.weight" : "attn_qkv_gate.weight";
            if (index.at(blk(key)).type == 13) pack = 2;
        }
        if (pack) alloc((-cursor) & 31u);
        u32 mixed = alloc(pack ? 4096 : 2048);
        dispatch("block", 1, {mixed, normalized, gate}, 32, pack);
        return {mixed, activated + 256};
    }

    u32 gdn(u32 x) {
        u32 qkv, z_gate;
        u32 decay = alloc(2 * ssm_dt_rank);
        if (is_qwen35) {
            u32 beta = matrix("ssm_beta", x, embd, ssm_dt_rank, false);
            u32 alpha = matrix("ssm_alpha", x, embd, ssm_dt_rank, false);
            qkv = matrix("attn_qkv", x, embd, conv_dim, false);
            z_gate = matrix("attn_gate", x, embd, ssm_inner);
            dispatch("block", 4, {decay, beta, weight("ssm_dt.bias"), weight("ssm_a"), alpha, ssm_dt_rank},
                     (2 * ssm_dt_rank + 63) / 64, 1, false);
        } else {
            u32 ba = matrix("ssm_beta_alpha", x, embd, 2 * ssm_dt_rank, false);
            qkv = matrix("attn_qkv_gate", x, embd, conv_dim + ssm_inner);
            z_gate = qkv + conv_dim;
            dispatch("block", 4, {decay, ba, weight("ssm_dt.bias"), weight("ssm_a"), 0, ssm_dt_rank},
                     (2 * ssm_dt_rank + 63) / 64, 0, false);
        }
        u32 conv, qk;
        u32 coeff = weight("ssm_conv1d.weight");
        const bool wy_transform = prompt && batch > 1 && !stable_prefill;
        if (prompt) {
            conv = element(3, conv_dim, qkv, history_at[layer], coeff);
            if (!wy_transform) alloc((-cursor) & 31u);
            qk = norm(conv, 0, 128, 32, 128, 0, wy_transform ? 1 : 6);
        } else {
            conv = alloc(conv_dim);
            alloc((-cursor) & 31u); // Align each eight-lane stripe to 128 bytes.
            qk = alloc(4096);
            dispatch("norm", 5, {qk, qkv, coeff, history_at[layer], 128, 128, 0, conv}, conv_dim / 128, 128);
        }
        u32 attn = alloc(ssm_inner);
        // The WY transform restarts its 32-token groups at each chunk boundary.
        if (wy_transform) {
            u32 saved = cursor;
            u32 wy = alloc(ssm_dt_rank * 2112);
            require(cursor - initial <= prefill_stride, "GDN scratch overflow");
            Args args{attn, qk, conv + 4096, recurrent[layer], decay, wy};
            dispatch("gdn_prepare", 0, args, ssm_dt_rank);
            dispatch("gdn_apply", 0, args, 8 * ssm_dt_rank);
            cursor = saved;
        } else {
            dispatch("block", 5, {attn, qk, conv + 4096, recurrent[layer], decay, ssm_dt_rank}, ssm_inner / 8);
        }
        u32 gated = norm(attn, weight("ssm_norm.weight"), 128, ssm_dt_rank, 128, 0, is_qwen35 ? 7 : 2, z_gate);
        u32 result = matrix("ssm_out", gated, ssm_inner, embd);
        return result;
    }

    void select_rows(u32 scores, u32 count, u32 selected) {
        if (batch == 1 && count <= wave_positions / 4) {
            dispatch("select", 6, {selected, scores, 0, 0, count, 0, position}, 1, 0, false);
            return;
        }
        u32 tiles = (count + 63) / 64;
        Args args{selected, scores, alloc(258 + 2 * tiles), 0, count, 0, position};
        dispatch("select", 0, args, 1);
        for (int bit = 24; bit >= 0; bit -= 8) {
            args[5] = bit;
            dispatch("select", 1, args, (count + 255) / 256);
            dispatch("select", 2, args, 1);
        }
        dispatch("select", 3, args, tiles);
        dispatch("select", 4, args, 1);
        dispatch("select", 5, args, tiles, 0, false);
    }

    u32 qsa(u32 x, bool kv_only = false) {
        const u32 attn_idx = layer / full_attn_interval;
        const u32 base = attn_idx * depth * 1088;
        auto launch = [&](u32 op, Args args, u32 groups, u32 back = 0, bool sync = true, u32 extra_mode = 0) {
            args[9] = position;
            args[10] = back;
            args[7] = base;
            args[8] = depth;
            // Score and selection write disjoint outputs in the short decode.
            bool do_sync = sync && (prompt || op != 3);
            bool mirror = !prompt && mirror_depth && (op == 4 || op == 5);
            if (mirror) {
                args[3] = kv_mirror + attn_idx * 4 * mirror_depth * 68;
                args[4] = mirror_depth;
            }
            dispatch("qsa", op, args, groups, u32(mirror) | extra_mode, do_sync);
        };
        auto apply = [&](u32 op, u32 n, u32 src, u32 width, u32 other = 0, bool sync = true) {
            u32 out = alloc(n);
            const auto theta = std::bit_cast<u32>(std::pow(1e7f, -2.0f / 64));
            launch(op, {out, src, other, 0, width, theta}, op == 1 ? n : n / 64, 0, sync);
            return out;
        };
        u32 iq = (kv_only || !has_sparse_attn) ? 0 : matrix("indexer.q_proj", x, embd, 512, false);
        u32 full = kv_only ? 0 : matrix("attn_q", x, embd, 2 * q_dim, false);
        u32 k = matrix("attn_k", x, embd, 512, false);
        u32 val = matrix("attn_v", x, embd, 512, !has_sparse_attn);
        u32 raw = has_sparse_attn ? matrix("indexer.k_proj", x, embd, 128) : 0;
        // The raw-key update also synchronizes the independent head norms.
        u32 q = 0;
        if (!kv_only) {
            q = norm(full, weight("attn_q_norm.weight"), 256, n_head, 512, 0, 0, 0, false);
            if (has_sparse_attn) iq = norm(iq, weight("indexer.q_norm.weight"), 128, 4, 128, 0, 0, 0, false);
        }
        k = norm(k, weight("attn_k_norm.weight"), 256, 2, 256, 0, 0, 0, !has_sparse_attn);
        if (has_sparse_attn) {
            u32 tail = raw_keys[layer];
            launch(9, {tail, raw, 2, ring_size(), tail + ring_size() * 128, position + batch - 1}, 2);
        }
        if (!kv_only) {
            q = apply(0, q_dim, q, 256, 0, false);
            if (has_sparse_attn) iq = apply(0, 512, iq, 128, 0, false);
        }
        k = apply(0, 512, k, 256, 0, !has_sparse_attn);
        if (has_sparse_attn) {
            u32 tail = raw_keys[layer];
            u32 mean = alloc(128);
            launch(8, {mean, tail, 0, ring_size()}, 2);
            u32 normalized = norm(mean, weight("indexer.k_norm.weight"), 128, 1, 128, 0);
            u32 rotated = alloc(128);
            launch(0, {rotated, normalized, 0, 0, 128, std::bit_cast<u32>(std::pow(1e7f, -2.0f / 64))}, 2, 3);
            launch(9, {pools[layer], rotated, 3}, 2);
        }
        if (kv_only) {
            k = apply(1, 512, k, 256, 0, false);
            val = apply(1, 512, val, 64);
            launch(4, {0, k, val}, 1);
            return 0;
        }
        const u32 rows = prompt ? prompt_depth : depth;
        u32 selected = 0;
        u32 cells = std::min(depth, 2051u);
        if (has_sparse_attn) {
            u32 scores = alloc(rows / 4);
            selected = alloc(cells);
            if (prompt ? sparse : depth > 2048) {
                // Only the multi-dispatch radix path can overlap its initialization with scoring.
                launch(2, {scores, iq, pools[layer], 0x3db504f3u}, (rows / 4 + 15) / 16, 0,
                       prompt || rows / 4 <= 2048);
                select_rows(scores, rows / 4, selected);
            } else
                launch(3, {selected, scores}, 1, 0, prompt);
        }
        q = apply(1, q_dim, q, 256, 0, false);
        k = apply(1, 512, k, 256, 0, false);
        val = apply(1, 512, val, 64);
        launch(4, {0, k, val}, 1);
        u32 gathered = gather_at;
        const u32 dense_flag = has_sparse_attn ? 0u : 16u;
        if (prompt) {
            if (!has_sparse_attn) {
                dispatch("qsa", 5, {gathered, 0, 0, 0, 0, 0, 0, base, depth, position + batch - 1}, rows * 4,
                         dense_flag);
            } else {
                // Rebuild this layer's live prefix before consuming the shared expansion.
                // A singleton only consumes the selected rows, at their original indices.
                dispatch("qsa", 5, {gathered, selected, 0, 0, 0, 0, 0, base, depth, position + batch - 1},
                         (batch == 1 ? cells : rows) * 4, batch == 1);
            }
        } else if (!has_sparse_attn) {
            launch(5, {gathered, 0}, 2048, 0, true, dense_flag);
        } else {
            launch(5, {gathered, selected}, cells * 4);
        }
        u32 out = alloc(q_dim);
        if (prompt && batch == 1) {
            u32 tiles = has_sparse_attn ? (std::min(rows, 2048u) + 31) / 32 + 1 : 64u;
            launch(10, {tiles_at, q, gathered, 0, n_head, 0, selected}, (n_head / 2) * tiles, 0, true, dense_flag);
            launch(11, {out, tiles_at, 0, 0, n_head}, q_dim / 64, 0, true, dense_flag);
        } else if (prompt) {
            launch(6, {out, q, gathered, 0, n_head, 0, selected}, n_head / 2, 0, true, dense_flag);
        } else {
            u32 tiles = has_sparse_attn ? (std::min(depth, 2048u) + 31) / 32 + 1 : 64u;
            launch(10, {tiles_at, q, gathered, 0, n_head, 0, selected}, n_head * tiles, 0, true, dense_flag);
            launch(11, {out, tiles_at, 0, 0, n_head}, q_dim / 8, 0, true, dense_flag);
        }
        u32 pre = apply(1, q_dim, out, 64);
        u32 gated = apply(7, q_dim, pre, 0, full);
        u32 result = matrix("attn_output", gated, q_dim, embd);
        return result;
    }

    void ffn(u32 x, u32 residual, u32 scatter, VkCommandBuffer *pre_out = nullptr, VkCommandBuffer *post_out = nullptr,
             u32 *ids_out = nullptr, u32 *pred_ids_out = nullptr, u32 *pred2_ids_out = nullptr) {
        auto adjacent = [&](const Entry &a, const Entry &b, u32 type, u32 size, u32 next_size) {
            return a.type == type && b.type == type && a.size == size && b.size == next_size &&
                   a.offset + size == b.offset;
        };
        const auto &router = index.at(blk("ffn_gate_inp.weight"));
        const auto &scalar = index.at(blk("ffn_gate_inp_shexp.weight"));
        u32 logits, scale = 0;
        if (!prompt && adjacent(router, scalar, 0, 256 * embd * 4, embd * 4)) {
            // The final row is the shared expert's scalar gate.
            logits = alloc(257);
            scale = logits + 256;
            dispatch("dense", 0, {logits, x, router.offset, 0, embd}, 257, 64);
        } else
            logits = matrix("ffn_gate_inp", x, embd, 256);
        u32 ids = alloc(24);
        dispatch("router", 0,
                 {ids, logits, table, links + layer * link_stride, layer, counts, layer_page[layer],
                  strides[layer] / 4096},
                 1, 0, prompt);
        bool resident = layer >= cpu_layers;
        constexpr u32 unit = 4096;
        if (prompt && !tiered_mode) {
            u32 tile_dims = ((embd / 128) << 16) | (ffn_exp / 32);
            dispatch("group", 0,
                     {group_at, ids, table + layer * 256, layer_page[layer], layer, counts, batch,
                      layer_slots[layer], strides[layer] / 4096, tile_dims},
                     1);
            dispatch("group", 1, {group_at, layer, strides[layer] / 16, unit / 16}, 8 * 16, 0, false, group_at);
        }
        Args args{};
        args[7] = prompt ? group_at + 9 + 512 : ids + 16;
        args[8] = unit;
        if (!scale) scale = matrix("ffn_gate_inp_shexp", x, embd, 1, false);
        const auto &gate = index.at(blk("ffn_gate_shexp.weight"));
        const auto &up = index.at(blk("ffn_up_shexp.weight"));
        const u32 q8_bytes = ffn_shexp * (embd / 32) * 34;
        u32 hidden;
        if (!prompt && adjacent(gate, up, 8, q8_bytes, q8_bytes)) {
            hidden = alloc(ffn_shexp);
            dispatch("dense", 208, {hidden, x, gate.offset, 0, embd}, ffn_shexp, 64);
        } else {
            u32 g = matrix("ffn_gate_shexp", x, embd, ffn_shexp, false);
            u32 u = matrix("ffn_up_shexp", x, embd, ffn_shexp);
            hidden = element(10, ffn_shexp, g, u);
        }
        // Decode overlaps routing with gate/up, then cache fills with the down
        // projection. Nonresident layers synchronize at activation quantization.
        if (!prompt && !tiered_mode)
            dispatch("router", 1, {ids, layer, strides[layer] / 16, unit / 16}, 8 * 16, 0, false);
        u32 shared = matrix("ffn_down_shexp", hidden, ffn_shexp, embd, !prompt && resident && !tiered_mode);

        auto quantize = [&](u32 src, u32 blocks) {
            u32 at = alloc(blocks * 65);
            dispatch("routed", 0, {at, src}, blocks);
            return at;
        };

        auto grid = [&](u32 type) {
            switch (type) {
            case 12:
            case 14:
            case 23:
                return 0u;
            case 16:
                return index.at("IQ2_XXS").offset;
            case 17:
                return index.at("IQ2_XS").offset;
            case 18:
                return index.at("IQ3_XXS").offset;
            case 21:
                return index.at("IQ3_S").offset;
            case 22:
                return index.at("IQ2_S").offset;
            case 29:
                return index.at("IQ1_M").offset;
            default:
                throw std::invalid_argument("Unsupported expert type");
            }
        };
        const auto &tg_check = index.at(blk("ffn_gate_exps.weight"));
        const auto &td_check = index.at(blk("ffn_down_exps.weight"));
        const bool q8_experts = (tg_check.type == 12 || tg_check.type == 14 || tg_check.type == 23 ||
                                 td_check.type == 12 || td_check.type == 14 || td_check.type == 23);
        const bool use_fp32_resident = resident && !q8_experts && has_hc;
        const u32 expert_blocks = (embd / 256) * ffn_exp;
        auto expert = [&](std::string plane, u32 src, bool down) {
            const auto &t = index.at(blk("ffn_" + plane + "_exps.weight"));
            u32 rows = down ? embd : ffn_exp;
            args[0] = alloc(rows * 8);
            args[1] = src;
            args[2] = t.offset;
            args[3] = grid(t.type);
            args[4] = down ? ffn_exp : embd;
            args[5] = rows;
            args[6] = t.size / expert_blocks;
            args[9] = 0;
            bool paired = (!prompt && !use_fp32_resident) || (use_fp32_resident && down && t.type == 21);
            if (prompt) {
                dispatch("moe", t.type, args, 64, stable_prefill ? 3 : 1, true, group_at + 6);
            } else
                dispatch("routed", t.type, args, rows * (paired ? 4 : 8), 2 * use_fp32_resident + down,
                         plane != "gate");
            return args[0];
        };
        // The mixer and SwiGLU also emit interleaved quads for resident weights.
        const bool interleaved = use_fp32_resident && !prompt;
        auto prepare = [&](u32 src, u32 width) {
            if (prompt || !use_fp32_resident) return quantize(src, width / 256);
            return interleaved ? src + width : src;
        };
        u32 packed = prepare(x, embd);
        if (pred_ids_out && !prompt && layer + 1 < layers && !has_hc) {
            const bool do_l2 = (pred2_ids_out && layer + 2 < layers);
            const std::string pfx1 = "blk." + std::to_string(layer + 1) + ".";
            u32 px1 = norm(residual, index.at(pfx1 + "post_attention_norm.weight").offset, embd, 1, embd, 0);
            u32 px2 = 0;
            if (do_l2) {
                const std::string pfx2 = "blk." + std::to_string(layer + 2) + ".";
                // Second norm also reads `residual` -> runs concurrently with px1 (no barrier needed).
                px2 = norm(residual, index.at(pfx2 + "post_attention_norm.weight").offset, embd, 1, embd, 0, 0, 0,
                           false);
            }
            const auto &nr1 = index.at(pfx1 + "ffn_gate_inp.weight");
            u32 pl1 = alloc(256);
            dispatch("dense", nr1.type, {pl1, px1, nr1.offset, nr1.type == 0 ? 0u : iq4_pairs, embd}, 256, 64, true);
            u32 pl2 = 0;
            if (do_l2) {
                const auto &nr2 = index.at("blk." + std::to_string(layer + 2) + ".ffn_gate_inp.weight");
                pl2 = alloc(256);
                // Second router matmul runs concurrently with pl1 (both wait on the single barrier above).
                dispatch("dense", nr2.type, {pl2, px2, nr2.offset, nr2.type == 0 ? 0u : iq4_pairs, embd}, 256, 64,
                         false);
            }
            u32 pids1 = alloc(16);
            dispatch("router", 2, {pids1, pl1, 0, 0, layer + 1, 0, 0, 0}, 1, 0, true);
            *pred_ids_out = pids1;
            if (do_l2) {
                u32 pids2 = alloc(16);
                dispatch("router", 2, {pids2, pl2, 0, 0, layer + 2, 0, 0, 0}, 1, 0, false);
                *pred2_ids_out = pids2;
            }
        }
        if (pre_out) {
            if (ids_out) *ids_out = ids;
            *pre_out = finish(false);
        }
        u32 g, u;
        if (prompt) {
            const auto &tg = index.at(blk("ffn_gate_exps.weight"));
            const auto &tu = index.at(blk("ffn_up_exps.weight"));
            require(tg.type == tu.type && tg.size == tu.size && tu.offset == tg.offset + tg.size,
                    "Non-contiguous gate/up");
            g = alloc(ffn_exp * 8);
            u = alloc(ffn_exp * 8);
            args[0] = g;
            args[1] = packed;
            args[2] = tg.offset;
            args[3] = grid(tg.type);
            args[4] = u;
            args[5] = ffn_exp;
            args[6] = tg.size / expert_blocks;
            args[9] = embd;
            dispatch("moe_gu", tg.type, args, 32, stable_prefill ? 2 : 0, true, group_at + 3);
        } else {
            g = expert("gate", packed, false);
            u = expert("up", packed, false);
        }
        u32 h = alloc(interleaved ? 16 * ffn_exp : 8 * ffn_exp);
        dispatch("routed", 1, {h, g, u, 0, 8 * ffn_exp}, 8 * ffn_exp / 32,
                 (use_fp32_resident && prompt) ? 2 : use_fp32_resident);
        u32 down = expert("down", prepare(h, 8 * ffn_exp), true);
        // Each lane replaces its own residual. Intermediate terms are probe-only.
        dispatch("block", 12,
                 {0, down, ids + 8, 0, shared, 0, initial, residual, has_hc ? scatter : embd, scale, 0,
                  counts + layers},
                 embd / 64, has_hc ? 1 : 2);
        if (post_out) *post_out = finish(false);
    }

    std::pair<u32, u32> head(u32 residual) {
        u32 mixed;
        if (has_hc) {
            std::string prefix = "output_hc_";
            auto normalized = norm(residual, global_weight(prefix + "norm.weight"), 2048, 4, 2048, 2048);
            auto low = matrix(prefix + "down", normalized, 8192, 256, true, true);
            auto gate = matrix(prefix + "up", low, 256, 8192, true, true);
            mixed = element(16, 2048, normalized, gate);
        } else {
            mixed = norm(residual, global_weight("output_norm.weight"), embd, 1, embd, 0);
        }
        u32 logits = alloc(vocab);
        dispatch(output_type == 14 ? "projection" : "dense", output_type == 14 ? 0 : output_type,
                 {logits, mixed, output_offset(), iq4_pairs, embd}, vocab, 64);
        auto partial = alloc(3 * 256);
        u32 winner = alloc(3);
        dispatch("block", 17, {partial, logits, 0, 0, vocab}, 256);
        dispatch("block", 17, {winner, partial, 0, 0, 256}, 1, 1);
        return {logits, winner};
    }

    void record_tiered_decode() {
        tier_pre.resize(layers);
        tier_post.resize(layers);
        tier_ids_at.resize(layers);
        tier_pred_ids_at.assign(layers, 0);
        tier_pred2_ids_at.assign(layers, 0);
        for (layer = 0; layer < layers; ++layer) {
            cursor = scratch;
            if (has_hc) {
                u32 residual = (has_ple && layer == 1) ? ple(initial) : initial;
                auto [x, inject] = mixer(residual);
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                auto [y, scatter] = mixer(residual, attn, inject);
                ffn(y, residual, scatter, &tier_pre[layer], &tier_post[layer], &tier_ids_at[layer],
                    &tier_pred_ids_at[layer], &tier_pred2_ids_at[layer]);
            } else {
                u32 x = norm(initial, weight("attn_norm.weight"), embd, 1, embd, 0);
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                u32 residual = element(20, embd, initial, attn);
                u32 y = norm(residual, weight("post_attention_norm.weight"), embd, 1, embd, 0);
                ffn(y, residual, 0, &tier_pre[layer], &tier_post[layer], &tier_ids_at[layer],
                    &tier_pred_ids_at[layer], &tier_pred2_ids_at[layer]);
            }
            require(cursor <= kv_mirror, "Decode scratch overlaps KV mirror");
        }
        cursor = scratch;
        std::tie(logits_at, decode_winner) = head(initial);
        require(cursor <= kv_mirror, "Decode scratch overlaps KV mirror");
        tier_head = finish(true);
    }

    void record_decode() {
        for (layer = 0; layer < layers; ++layer) {
            cursor = scratch;
            if (has_hc) {
                u32 residual = (has_ple && layer == 1) ? ple(initial) : initial;
                auto [x, inject] = mixer(residual);
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                auto [y, scatter] = mixer(residual, attn, inject);
                ffn(y, residual, scatter);
            } else {
                u32 x = norm(initial, weight("attn_norm.weight"), embd, 1, embd, 0);
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                u32 residual = element(20, embd, initial, attn);
                u32 y = norm(residual, weight("post_attention_norm.weight"), embd, 1, embd, 0);
                ffn(y, residual, 0);
            }
            require(cursor <= kv_mirror, "Decode scratch overlaps KV mirror");
        }
        cursor = scratch;
        std::tie(logits_at, decode_winner) = head(initial);
        require(cursor <= kv_mirror, "Decode scratch overlaps KV mirror");
        decode_cmd = finish(true);
    }

    Pass record_prefill(u32 count, bool select, bool last) {
        Pass pass;
        prompt = true;
        // Keep each submission well under GPU TDR while minimizing vkQueueSubmit overhead.
        const u32 layers_per_submit = count <= 256 ? layers : count <= 512 ? 20 : 8;
        batch = count;
        sparse = select;
        dispatch("block", 18, {initial, dense_size + (has_ple ? width * 2176 : 0), 0, 0, embd},
                 has_hc ? 128 : embd / 64);
        for (layer = 0; layer < layers; ++layer) {
            // The final residual write replaces this layer's input in each token slice.
            cursor = scratch;
            packed_input = 0;
            if (has_hc) {
                u32 residual = (has_ple && layer == 1) ? ple(initial) : initial;
                auto [x, inject] = mixer(residual);
                // Final layer has no recurrent successor. Only the output row needs its FFN.
                if (layer == layers - 1 && !last) {
                    qsa(x, true);
                    require(cursor - initial <= prefill_stride, "KV exceeds prefill stride");
                    continue;
                }
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                if (layer == layers - 1) {
                    u32 offset = (count - 1) * prefill_stride;
                    residual += offset;
                    attn += offset;
                    inject += offset;
                    batch = 1;
                }
                auto [y, scatter] = mixer(residual, attn, inject);
                ffn(y, residual, scatter);
            } else {
                u32 x = norm(initial, weight("attn_norm.weight"), embd, 1, embd, 0);
                if (layer == layers - 1 && !last) {
                    qsa(x, true);
                    require(cursor - initial <= prefill_stride, "KV exceeds prefill stride");
                    continue;
                }
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                u32 res_in = initial;
                if (layer == layers - 1) {
                    u32 offset = (count - 1) * prefill_stride;
                    res_in += offset;
                    attn += offset;
                    batch = 1;
                }
                u32 residual = element(20, embd, res_in, attn);
                u32 y = norm(residual, weight("post_attention_norm.weight"), embd, 1, embd, 0);
                ffn(y, residual, 0);
            }
            require(cursor - initial <= prefill_stride, "Layer exceeds prefill stride");
            if ((layer + 1) % layers_per_submit == 0 && layer != layers - 1) pass.push_back(finish(false));
        }
        if (last) {
            cursor = scratch;
            std::tie(logits_at, winner_at) = head(initial);
        }
        pass.push_back(finish(last));
        prompt = false;
        return pass;
    }

    void account(bool prefill, bool output) {
        std::vector<u32> stats(layers + 1);
        std::memcpy(stats.data(), data + counts, stats.size() * sizeof(u32));
        if (prefill && stats[layers]) throw std::runtime_error("Non-finite activation");
        for (u32 l = 0; l < layers; ++l) {
            u32 active = prefill ? stats[l] >> 16 : 8;
            u32 misses = prefill ? stats[l] & 65535 : stats[l];
            if (active > 256 || misses > active) throw std::runtime_error("Invalid expert routing");
            counters.lru_hits += active - misses;
            counters.lru_misses += misses;
        }
        if (output) {
            const u32 at = prefill ? winner_at : decode_winner;
            winner = std::bit_cast<u32>(data[at + 1]);
            if (std::bit_cast<u32>(data[at + 2]) || winner >= vocab)
                throw std::runtime_error("Non-finite logits");
            have_logits = true;
        }
    }

    void validate(std::span<const u32> ids, u32 start) const {
        if (ids.empty() || ids.size() > limit || start != tokens.size() || start > ids.size() ||
            !std::equal(tokens.begin(), tokens.end(), ids.begin()) ||
            std::any_of(ids.begin() + start, ids.end(), [&](u32 id) { return id >= vocab; }))
            throw std::invalid_argument("Invalid token prefix, position or context length");
    }

    void mirror_history() {
        u32 rows = std::min<u32>(tokens.size(), mirror_depth);
        if (!rows) return;
        const u32 num_planes = 4 * attn_layers;
        std::vector<VkBufferCopy> planes(num_planes);
        for (u32 i = 0; i < num_planes; ++i)
            planes[i] = {i * depth * 272ull, 4ull * kv_mirror + i * mirror_depth * 272ull, rows * 272ull};
        auto copy = begin();
        barrier(copy, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBuffer(copy, history.handle, vectors.handle, num_planes, planes.data());
        barrier(copy, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(copy));
        submit(copy);
        vkFreeCommandBuffers(device, pool, 1, &copy);
    }

    std::span<const float> decode(std::span<const u32> ids) {
        auto start = Clock::now();
        if (ids.size() != tokens.size() + 1) throw std::invalid_argument("Decode requires one new token");
        validate(ids, tokens.size());
        check_reserve();
        switch_cache(true);
        if (!mirror_valid) {
            mirror_history();
            mirror_valid = true;
        }
        tokens.push_back(ids.back());
        put(position, tokens.size());
        uint64_t offsets[16]{};
        if (has_ple) {
            // Queue the independent n-gram reads before faulting in any one row.
            heads.rows(tokens, tokens.size() - 1, [&](u32 h, uint64_t r) {
                require(r < inputs.lookup->bytes / 136, "Missing lookup row");
                offsets[h] = 136 * r;
                posix_fadvise(inputs.lookup->fd, offsets[h], 136, POSIX_FADV_WILLNEED);
            });
        }
        std::vector<uint16_t> row(embd);
        std::memcpy(row.data(), inputs.embedding.data + ids.back() * uint64_t(embd * 2), embd * 2);
        const u32 init_words = has_hc ? 8192 : embd;
        for (u32 i = 0; i < init_words; ++i) put(initial + i, u32(row[i % embd]) << 16);
        if (has_ple) {
            for (u32 h = 0; h < 16; ++h)
                std::memcpy(dense + dense_size + 136 * h, inputs.lookup->data + offsets[h], 136);
        }
        if (tiered_mode) {
            submit(tier_pre[0]);
            std::vector<u32> keys(8);
            std::vector<IoUringBankReader::ReadReq> pf_reqs;
            std::vector<ZeroD2HTierPlanner::PrePromoteL1> pf_l1;
            std::array<uint8_t, 8> prev_pred{};
            std::array<std::array<uint8_t, 8>, 2> prev_pred2{};
            std::array<bool, 2> has_prev_pred2{false, false};
            std::array<uint32_t, 2> pf_nvme_pending{0, 0};
            bool has_prev_pred = false;
            bool pf_sem_pending = false;
            const u32 cur_tok = tokens.back();
            const u32 step_idx = u32(tokens.size() - 1);
            for (u32 l = 0; l < layers; ++l) {
                // Drain the L-2 -> L ping-pong NVMe prefetch batch right before layer L resolves!
                // By now it has overlapped with 2 full layers (~0.85-1.0 ms) of GPU compute.
                const u32 pf_slot = l & 1u;
                if (pf_nvme_pending[pf_slot]) {
                    auto t_pfn = Clock::now();
                    uring_pf[pf_slot].wait_batch(pf_nvme_pending[pf_slot]);
                    tier_pf_nvme_wait_ms += elapsed(t_pfn);
                    pf_nvme_pending[pf_slot] = 0;
                }
                const u32 ids_off = tier_ids_at[l];
                std::array<uint8_t, 8> eids{};
                for (u32 r = 0; r < 8; ++r) {
                    u32 eid = std::bit_cast<u32>(data[ids_off + r]);
                    if (eid >= 256)
                        throw std::runtime_error("Invalid expert routing at layer " + std::to_string(l) +
                                                 " rank " + std::to_string(r) + " eid=" + std::to_string(eid) +
                                                 " tok=" + std::to_string(tokens.size()));
                    keys[r] = l * 256 + eid;
                    eids[r] = uint8_t(eid);
                }
                if (has_prev_pred) {
                    for (u32 r = 0; r < 8; ++r) {
                        for (u32 p = 0; p < 8; ++p) {
                            if (eids[r] == prev_pred[p]) {
                                ++tier_pred_hits;
                                break;
                            }
                        }
                    }
                    tier_pred_total += 8;
                }
                if (has_prev_pred2[pf_slot]) {
                    for (u32 r = 0; r < 8; ++r) {
                        for (u32 p = 0; p < 8; ++p) {
                            if (eids[r] == prev_pred2[pf_slot][p]) {
                                ++tier_pred2_hits;
                                break;
                            }
                        }
                    }
                    tier_pred2_total += 8;
                    has_prev_pred2[pf_slot] = false;
                }
                if (route_dump.is_open()) {
                    route_dump << "0," << route_step << "," << l;
                    for (u32 r = 0; r < 8; ++r) route_dump << "," << u32(eids[r]);
                    route_dump << "\n";
                }
                auto t_cpu = Clock::now();
                route_prefetcher.record_token_layer(cur_tok, step_idx, l, eids);
                tier_planner.resolve_into(keys, tier_plan);
                bool has_copy = execute_tier_plan(tier_plan, /*is_decode=*/true);
                for (u32 r = 0; r < 8; ++r) put(ids_off + 16 + r, tier_slot_address(tier_plan.l1_slots[r]));
                tier_cpu_ms += elapsed(t_cpu);
                VkCommandBuffer batch_cmds[3];
                u32 n_cmds = 0;
                if (has_copy) batch_cmds[n_cmds++] = tier_copy_cmd;
                batch_cmds[n_cmds++] = tier_post[l];
                batch_cmds[n_cmds++] = (l + 1 < layers) ? tier_pre[l + 1] : tier_head;

                auto t_gpu = Clock::now();
                VkPipelineStageFlags pf_wait_stage = VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
                VkSubmitInfo sinfo{};
                sinfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                if (pf_sem_pending) {
                    sinfo.waitSemaphoreCount = 1;
                    sinfo.pWaitSemaphores = &tier_pf_sem;
                    sinfo.pWaitDstStageMask = &pf_wait_stage;
                    pf_sem_pending = false;
                }
                sinfo.commandBufferCount = n_cmds;
                sinfo.pCommandBuffers = batch_cmds;
                VK_CHECK(vkQueueSubmit(compute, 1, &sinfo, completed));

                // Dual-Horizon Residual-Guided Speculative Prefetch:
                //   Horizon L+2 -> ping-pong async NVMe L3->L2-RAM (overlaps 2 full layers = ~0.9ms!)
                //   Horizon L+1 -> async transfer-queue L2->L1 PCIe pre-DMA (overlaps 1 layer = ~0.4ms!)
                bool pf_copy_submitted = false;
                if (l + 2 < layers && tier_pred2_ids_at[l] != 0) {
                    const u32 p2_off = tier_pred2_ids_at[l];
                    pf_reqs.clear();
                    for (u32 r = 0; r < 8; ++r) {
                        u32 peid = std::bit_cast<u32>(data[p2_off + r]);
                        if (peid < 256) {
                            prev_pred2[pf_slot][r] = uint8_t(peid);
                            has_prev_pred2[pf_slot] = true;
                            if (tier_prefetch_enabled && l2_ram_buf && uring_pf[pf_slot].is_async() &&
                                pf_reqs.size() < 4) {
                                u32 hk = (l + 2) * 256 + peid;
                                auto loc = tier_planner.admit_prefetch(hk);
                                if (loc.tier == ExclusiveTierPlanner::Tier::L2Ram) {
                                    // Pin slot against immediate eviction until layer l+2 consumes it.
                                    pf_reqs.push_back({l + 2, uint64_t(peid) * strides[l + 2], strides[l + 2],
                                                       l2_ram_buf + size_t(loc.slot) * tier_slot_stride});
                                }
                            }
                        }
                    }
                    if (!pf_reqs.empty()) {
                        pf_nvme_pending[pf_slot] = uring_pf[pf_slot].submit_batch(pf_reqs);
                        tier_prefetches += pf_nvme_pending[pf_slot];
                    }
                }
                has_prev_pred = false;
                if (l + 1 < layers && tier_pred_ids_at[l] != 0) {
                    const u32 pids_off = tier_pred_ids_at[l];
                    pf_l1.clear();
                    for (u32 r = 0; r < 8; ++r) {
                        u32 peid = std::bit_cast<u32>(data[pids_off + r]);
                        if (peid < 256) {
                            prev_pred[r] = uint8_t(peid);
                            has_prev_pred = true;
                            if (!tier_prefetch_enabled) continue;
                            u32 hk = (l + 1) * 256 + peid;
                            // Skip pre-DMA from L2-RAM if layer l+1's NVMe prefetch (on slot (l+1)&1) is still in flight!
                            if (pf_nvme_pending[(l + 1) & 1u] != 0 &&
                                tier_planner.l2_loc[hk].tier == ZeroD2HTierPlanner::Tier::L2Ram)
                                continue;
                            ZeroD2HTierPlanner::PrePromoteL1 pp{};
                            if (tier_planner.pre_promote_l1(hk, pp)) pf_l1.push_back(pp);
                        }
                    }
                    if (!pf_l1.empty()) {
                        tier_copy_jobs.clear();
                        u32 stg_idx = 0;
                        std::array<u32, 8> ram_stg_map{};
                        for (size_t i = 0; i < pf_l1.size(); ++i) {
                            if (pf_l1[i].src == ZeroD2HTierPlanner::H2DSrc::L2Ram) {
                                ram_stg_map[i] = stg_idx;
                                tier_copy_jobs.push_back({tier_pf_stage_ptr + size_t(stg_idx) * tier_slot_stride,
                                                          l2_ram_buf + size_t(pf_l1[i].src_slot) * tier_slot_stride,
                                                          tier_slot_stride});
                                ++stg_idx;
                            }
                        }
                        if (!tier_copy_jobs.empty()) copy_pool.copy_many(tier_copy_jobs);
                        VK_CHECK(vkResetCommandBuffer(tier_pf_copy_cmd, 0));
                        VkCommandBufferBeginInfo bi{};
                        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
                        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
                        VK_CHECK(vkBeginCommandBuffer(tier_pf_copy_cmd, &bi));
                        for (size_t i = 0; i < pf_l1.size(); ++i) {
                            VkBuffer src_buf = tier_pf_stage_buf.handle;
                            uint64_t src_off = uint64_t(ram_stg_map[i]) * tier_slot_stride;
                            if (pf_l1[i].src == ZeroD2HTierPlanner::H2DSrc::L2Gtt)
                                std::tie(src_buf, src_off) = l2_gtt_loc(pf_l1[i].src_slot);
                            VkBufferCopy reg{src_off, uint64_t(pf_l1[i].l1_slot / 8) * tier_slot_stride,
                                             tier_slot_stride};
                            vkCmdCopyBuffer(tier_pf_copy_cmd, src_buf, cache[pf_l1[i].l1_slot & 7u].handle, 1, &reg);
                        }
                        VK_CHECK(vkEndCommandBuffer(tier_pf_copy_cmd));
                        VkSubmitInfo pf_si{};
                        pf_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
                        pf_si.commandBufferCount = 1;
                        pf_si.pCommandBuffers = &tier_pf_copy_cmd;
                        pf_si.signalSemaphoreCount = 1;
                        pf_si.pSignalSemaphores = &tier_pf_sem;
                        VK_CHECK(vkQueueSubmit(transfer, 1, &pf_si, tier_pf_fence));
                        pf_copy_submitted = true;
                        pf_sem_pending = true;
                        tier_l1_prefetches += pf_l1.size();
                    }
                }
                VK_CHECK(vkWaitForFences(device, 1, &completed, VK_TRUE, UINT64_MAX));
                VK_CHECK(vkResetFences(device, 1, &completed));
                if (pf_copy_submitted) {
                    auto t_pfd = Clock::now();
                    VK_CHECK(vkWaitForFences(device, 1, &tier_pf_fence, VK_TRUE, UINT64_MAX));
                    VK_CHECK(vkResetFences(device, 1, &tier_pf_fence));
                    tier_pf_dma_wait_ms += elapsed(t_pfd);
                }
                double gpu_dt = elapsed(t_gpu);
                tier_gpu_ms += gpu_dt;
                if (has_copy) {
                    ++dec_miss_layers;
                    dec_miss_gpu_ms += gpu_dt;
                } else {
                    ++dec_hit_layers;
                    dec_hit_gpu_ms += gpu_dt;
                }
            }
            for (u32 s = 0; s < 2; ++s) {
                if (pf_nvme_pending[s]) {
                    uring_pf[s].wait_batch(pf_nvme_pending[s]);
                    pf_nvme_pending[s] = 0;
                }
            }
            if (route_dump.is_open()) ++route_step;
            winner = std::bit_cast<u32>(data[decode_winner + 1]);
            if (std::bit_cast<u32>(data[decode_winner + 2]) || winner >= vocab)
                throw std::runtime_error("Non-finite logits");
            have_logits = true;
            ++counters.decode_tokens;
            counters.decode_ms += elapsed(start);
            return {logits, vocab};
        }
        submit(decode_cmd);
        account(false, true);
        ++counters.decode_tokens;
        counters.decode_ms += elapsed(start);
        return {logits, vocab};
    }

    struct TieredPrefillPass {
        std::vector<VkCommandBuffer> pre, post;
        std::vector<u32> ids_at;
        VkCommandBuffer tail = VK_NULL_HANDLE; // last-layer kv_only or head
        u32 win_at = 0;
        bool has_last_ffn = false;
    };

    TieredPrefillPass record_tiered_prefill(u32 count, bool select, bool last) {
        TieredPrefillPass tp;
        tp.pre.assign(layers, VK_NULL_HANDLE);
        tp.post.assign(layers, VK_NULL_HANDLE);
        tp.ids_at.assign(layers, 0);
        tp.has_last_ffn = last;
        prompt = true;
        batch = count;
        sparse = select;
        dispatch("block", 18, {initial, dense_size + (has_ple ? width * 2176 : 0), 0, 0, embd},
                 has_hc ? 128 : embd / 64);
        for (layer = 0; layer < layers; ++layer) {
            cursor = scratch;
            packed_input = 0;
            if (has_hc) {
                u32 residual = (has_ple && layer == 1) ? ple(initial) : initial;
                auto [x, inject] = mixer(residual);
                if (layer == layers - 1 && !last) {
                    qsa(x, true);
                    require(cursor - initial <= prefill_stride, "KV exceeds prefill stride");
                    tp.tail = finish(false);
                    continue;
                }
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                if (layer == layers - 1) {
                    u32 offset = (count - 1) * prefill_stride;
                    residual += offset;
                    attn += offset;
                    inject += offset;
                    batch = 1;
                }
                auto [y, scatter] = mixer(residual, attn, inject);
                ffn(y, residual, scatter, &tp.pre[layer], &tp.post[layer], &tp.ids_at[layer]);
            } else {
                u32 x = norm(initial, weight("attn_norm.weight"), embd, 1, embd, 0);
                if (layer == layers - 1 && !last) {
                    qsa(x, true);
                    require(cursor - initial <= prefill_stride, "KV exceeds prefill stride");
                    tp.tail = finish(false);
                    continue;
                }
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                u32 res_in = initial;
                if (layer == layers - 1) {
                    u32 offset = (count - 1) * prefill_stride;
                    res_in += offset;
                    attn += offset;
                    batch = 1;
                }
                u32 residual = element(20, embd, res_in, attn);
                u32 y = norm(residual, weight("post_attention_norm.weight"), embd, 1, embd, 0);
                ffn(y, residual, 0, &tp.pre[layer], &tp.post[layer], &tp.ids_at[layer]);
            }
            require(cursor - initial <= prefill_stride, "Layer exceeds prefill stride");
        }
        if (last) {
            cursor = scratch;
            std::tie(logits_at, tp.win_at) = head(initial);
            tp.tail = finish(true);
        }
        prompt = false;
        return tp;
    }

    std::span<const float> prefill_tiered(std::span<const u32> ids, u32 prefix, Clock::time_point start) {
        mirror_valid = false;
        const u32 total = ids.size();
        tokens.assign(ids.begin(), ids.end());
        prompt_depth = (total + 7) & ~7u;
        const u32 embd_bytes = embd * 2;
        std::array<std::vector<u32>, 256> buckets;
        std::vector<u32> unique_keys;
        unique_keys.reserve(256);

        const u32 step_chunk = width;
        for (u32 first = prefix; first < total;) {
            u32 end = std::min(first + step_chunk, total);
            u32 count = end - first;
            bool is_last = (end == total);
            check_reserve();
            inputs.gather(heads, tokens, first, end, 0);
            put(counts + layers - 1, 0);
            put(counts + layers, 0);
            for (u32 i = first; i < end; ++i) put(position + i - first, i + 1);
            auto *src = inputs.staging[0].data();
            if (has_ple) {
                std::memcpy(dense + dense_size, src, count * 2176);
                std::memcpy(dense + dense_size + width * 2176, src + count * 2176, count * embd_bytes);
            } else {
                std::memcpy(dense + dense_size, src, count * embd_bytes);
            }
            auto tp = record_tiered_prefill(count, has_sparse_attn && end > 2048, is_last);
            submit(tp.pre[0]);
            for (u32 l = 0; l < layers; ++l) {
                if (!tp.pre[l]) break;
                const u32 n_tok = (l == layers - 1) ? 1u : count;
                const u32 base_ids = tp.ids_at[l];
                for (auto &b : buckets) b.clear();
                unique_keys.clear();
                for (u32 t = 0; t < n_tok; ++t) {
                    u32 tok_off = base_ids + t * prefill_stride;
                    for (u32 r = 0; r < 8; ++r) {
                        u32 eid = std::bit_cast<u32>(data[tok_off + r]);
                        if (eid >= 256)
                            throw std::runtime_error("Invalid expert routing in prefill at layer " +
                                                     std::to_string(l) + " tok " + std::to_string(t) + " rank " +
                                                     std::to_string(r) + " eid=" + std::to_string(eid));
                        buckets[eid].push_back(t * 8 + r);
                    }
                    if (route_dump.is_open() && l < layers - 1) {
                        route_dump << "0," << (route_step + t) << "," << l;
                        for (u32 r = 0; r < 8; ++r)
                            route_dump << "," << std::bit_cast<u32>(data[tok_off + r]);
                        route_dump << "\n";
                    }
                }
                for (u32 e = 0; e < 256; ++e)
                    if (!buckets[e].empty()) unique_keys.push_back(l * 256 + e);
                tier_planner.resolve_into(unique_keys, tier_plan);
                bool has_copy = execute_tier_plan(tier_plan, /*is_decode=*/false);
                // Populate indirect dispatch commands, job headers, and route list in group_at.
                const u32 jobs = u32(unique_keys.size());
                const u32 fills = group_at + 9;
                const u32 headers = fills + 512;
                const u32 list = headers + 3 * 256;
                put(group_at + 0, 0);
                put(group_at + 1, 0);
                put(group_at + 2, 1);
                put(group_at + 3, ffn_exp / 32);
                put(group_at + 4, jobs);
                put(group_at + 5, 1);
                put(group_at + 6, embd / 128);
                put(group_at + 7, jobs);
                put(group_at + 8, 1);
                u32 list_cur = 0;
                for (u32 j = 0; j < jobs; ++j) {
                    u32 eid = unique_keys[j] % 256;
                    u32 h = headers + 3 * j;
                    put(h + 0, tier_slot_address(tier_plan.l1_slots[j]));
                    put(h + 1, list + list_cur);
                    put(h + 2, u32(buckets[eid].size()));
                    for (u32 route_idx : buckets[eid]) put(list + list_cur++, route_idx);
                }
                VkCommandBuffer batch_cmds[3];
                u32 n_cmds = 0;
                if (has_copy) batch_cmds[n_cmds++] = tier_copy_cmd;
                batch_cmds[n_cmds++] = tp.post[l];
                if (l + 1 < layers && tp.pre[l + 1])
                    batch_cmds[n_cmds++] = tp.pre[l + 1];
                else if (tp.tail)
                    batch_cmds[n_cmds++] = tp.tail;
                submit_many(batch_cmds, n_cmds);
            }
            if (route_dump.is_open()) route_step += count;
            if (std::bit_cast<u32>(data[counts + layers])) throw std::runtime_error("Non-finite activation");
            if (is_last) {
                winner_at = tp.win_at;
                winner = std::bit_cast<u32>(data[winner_at + 1]);
                if (std::bit_cast<u32>(data[winner_at + 2]) || winner >= vocab)
                    throw std::runtime_error("Non-finite logits");
                have_logits = true;
            }
            for (auto c : tp.pre)
                if (c) vkFreeCommandBuffers(device, pool, 1, &c);
            for (auto c : tp.post)
                if (c) vkFreeCommandBuffers(device, pool, 1, &c);
            if (tp.tail) vkFreeCommandBuffers(device, pool, 1, &tp.tail);
            first = end;
        }
        counters.prefill_tokens += total - prefix;
        counters.prefill_ms += elapsed(start);
        return {logits, vocab};
    }

    std::span<const float> prefill(std::span<const u32> ids, u32 prefix) {
        auto start = Clock::now();
        validate(ids, prefix);
        counters.cached_prefix_tokens = prefix;
        if (ids.size() == prefix) {
            if (!have_logits) throw std::invalid_argument("Restored prefix requires a suffix");
            return {logits, vocab};
        }
        if (tiered_mode) return prefill_tiered(ids, prefix, start);
        switch_cache(false);
        mirror_valid = false;
        const u32 total = ids.size();
        tokens.assign(ids.begin(), ids.end());
        using Shape = std::tuple<u32, bool, bool>;
        std::map<Shape, Pass> passes;
        std::vector<std::pair<u32, Pass *>> plan;
        std::array<std::future<void>, 2> pending;
        auto queue_read = [&](u32 slot, u32 first, u32 end) {
            pending[slot] = std::async(std::launch::async, [this, slot, first, end] {
                inputs.gather(heads, tokens, first, end, slot);
            });
        };
        // Keep selection and expanded-KV dispatches proportional to the prompt.
        prompt_depth = (total + 7) & ~7u;
        const u32 step_chunk = width;
        for (u32 first = prefix; first < total;) {
            u32 end = std::min(first + step_chunk, total);
            if (plan.size() < 2) queue_read(plan.size(), first, end);
            if (end == total && end - first == 1 && total <= wave_positions && !suffix.empty()) {
                winner_at = suffix_winner;
                plan.emplace_back(end, &suffix);
                break;
            }
            Shape key{end - first, has_sparse_attn && end > 2048, end == total};
            auto [it, inserted] = passes.try_emplace(key);
            if (inserted) it->second = record_prefill(end - first, has_sparse_attn && end > 2048, end == total);
            plan.emplace_back(end, &it->second);
            first = end;
        }
        for (size_t step = 0; step < plan.size(); ++step) {
            auto [end, pass] = plan[step];
            check_reserve();
            u32 first = step ? plan[step - 1].first : prefix;
            u32 slot = step % 2;
            pending[slot].get();
            put(counts + layers - 1, 0);
            put(counts + layers, 0);
            for (u32 i = first; i < end; ++i) put(position + i - first, i + 1);
            auto *src = inputs.staging[slot].data();
            const u32 embd_bytes = embd * 2;
            if (has_ple) {
                std::memcpy(dense + dense_size, src, (end - first) * 2176);
                std::memcpy(dense + dense_size + width * 2176, src + (end - first) * 2176, (end - first) * embd_bytes);
            } else {
                std::memcpy(dense + dense_size, src, (end - first) * embd_bytes);
            }
            if (step + 2 < plan.size()) queue_read(slot, plan[step + 1].first, plan[step + 2].first);
            for (auto buffer : *pass) submit(buffer);
            account(true, end == total);
        }
        for (auto &[key, pass] : passes) vkFreeCommandBuffers(device, pool, pass.size(), pass.data());
        counters.prefill_tokens += total - prefix;
        counters.prefill_ms += elapsed(start);
        return {logits, vocab};
    }

    void reset() {
        tokens.clear();
        mirror_valid = false;
        have_logits = false;
        counters.cached_prefix_tokens = 0;
        std::fill(data + ple_history, data + gather_at, 0.0f);
    }

    // Only the unfinished four-key group can be read by a later token.
    std::vector<VkBufferCopy> state_ranges(u32 pos) const {
        std::vector<VkBufferCopy> ranges;
        VkDeviceSize offset = 0;
        auto add = [&](u32 at, u32 words) {
            if (words) ranges.push_back({at * 4ull, offset, words * 4ull});
            offset += words * 4ull;
        };
        add(ple_history, state_end - ple_history);
        if (has_sparse_attn) {
            for (u32 l = 0; l < layers; ++l)
                if (is_full_attn(l)) {
                    add(pools[l], pos / 4 * 128);
                    add(raw_keys[l] + ((pos & ~3u) % ring_size()) * 128, pos % 4 * 128);
                }
        }
        return ranges;
    }

    StateSnapshot snapshot() {
        StateSnapshot snap{u32(tokens.size()), tokens, {}};
        auto ranges = state_ranges(snap.pos);
        const size_t bytes = ranges.empty() ? 0 : ranges.back().dstOffset + ranges.back().size;
        const size_t plane = size_t(snap.pos) * 272;
        const u32 num_planes = 4 * attn_layers;
        snap.state.resize(bytes + num_planes * plane);
        if (bytes) {
            auto staging = allocate(bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
            auto copy = begin();
            barrier(copy, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
            vkCmdCopyBuffer(copy, vectors.handle, staging.handle, ranges.size(), ranges.data());
            barrier(copy, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            VK_CHECK(vkEndCommandBuffer(copy));
            submit(copy);
            vkFreeCommandBuffers(device, pool, 1, &copy);
            std::memcpy(snap.state.data(), map(staging), bytes);
            vkUnmapMemory(device, staging.memory);
            release(staging);
        }
        for (u32 i = 0; i < num_planes; ++i)
            std::memcpy(snap.state.data() + bytes + i * plane, kv + i * depth * 272, plane);
        return snap;
    }

    void restore(const StateSnapshot &snap) {
        if (snap.pos > limit || snap.token_history.size() != snap.pos ||
            std::ranges::any_of(snap.token_history, [&](u32 id) { return id >= vocab; }))
            throw std::invalid_argument("Invalid checkpoint history");
        auto ranges = state_ranges(snap.pos);
        const size_t bytes = ranges.empty() ? 0 : ranges.back().dstOffset + ranges.back().size;
        const size_t plane = size_t(snap.pos) * 272;
        const u32 num_planes = 4 * attn_layers;
        if (snap.state.size() != bytes + num_planes * plane) throw std::invalid_argument("Invalid checkpoint size");
        // The mapped host KV planes and device state have disjoint destinations.
        auto copy_history = [&] {
            for (u32 i = 0; i < num_planes; ++i)
                std::memcpy(kv + i * depth * 272, snap.state.data() + bytes + i * plane, plane);
        };
        auto policy = plane >= 256u * 1024 ? std::launch::async : std::launch::deferred;
        auto history_copy = std::async(policy, copy_history);
        for (auto r : ranges) std::memcpy(data + r.srcOffset / 4, snap.state.data() + r.dstOffset, r.size);
        history_copy.get();
        tokens = snap.token_history;
        mirror_valid = false;
        have_logits = false;
        counters.cached_prefix_tokens = snap.pos;
    }
};

VkEngine::VkEngine(const ModelManifest &m, const EngineConfig &cfg) {
    if (m.arch != "qwen4exp" && m.arch != "qwen35moe")
        throw std::invalid_argument("Unsupported architecture: " + m.arch);
    const u32 embd = param_u32(m.arch_params, "embedding_length", 2048);
    if (embd < 512 || embd > 8192 || embd % 512 != 0 ||
        param_u32(m.arch_params, "expert_count", 256) != 256 ||
        param_u32(m.arch_params, "expert_used_count", 8) != 8)
        throw std::invalid_argument("Unsupported model dimensions");
    if (!cfg.max_context || cfg.max_context > std::min(m.context_length, 262144u) || !cfg.prefill_chunk ||
        cfg.prefill_chunk > 1024)
        throw std::invalid_argument("Invalid context length or prefill chunk");
    impl_ = std::make_unique<Impl>(m, cfg);
    impl_->init(cfg.model_dir);
}

VkEngine::~VkEngine() = default;
const ModelManifest &VkEngine::manifest() const { return impl_->model; }
u32 VkEngine::max_context() const { return impl_->limit; }
u32 VkEngine::current_pos() const { return impl_->tokens.size(); }
std::span<const float> VkEngine::prefill(std::span<const u32> ids, u32 start) {
    return impl_->prefill(ids, start);
}
std::span<const float> VkEngine::decode(std::span<const u32> ids) { return impl_->decode(ids); }
u32 VkEngine::greedy_token() const {
    if (!impl_->have_logits) throw std::logic_error("No current logits");
    return impl_->winner;
}
StateSnapshot VkEngine::snapshot() const { return impl_->snapshot(); }
void VkEngine::restore(const StateSnapshot &snap) { impl_->restore(snap); }
void VkEngine::reset() { impl_->reset(); }
EngineStats VkEngine::stats() const {
    auto result = impl_->counters;
    result.free_vram_bytes = impl_->free_vram();
    return result;
}
u32 VkEngine::validation_errors() const { return impl_->errors.load(); }

std::unique_ptr<Engine> create_engine(const ModelManifest &m, const EngineConfig &cfg) {
    if (m.arch == "qwen4exp" || m.arch == "qwen35moe") return std::make_unique<VkEngine>(m, cfg);
    throw std::invalid_argument("Unsupported architecture: " + m.arch);
}

} // namespace rdna

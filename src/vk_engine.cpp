#include "vk_engine.hpp"
#include "copy_pool.hpp"
#include "expert_cache.hpp"
#include "io_uring_reader.hpp"
#include "route_prefetch.hpp"
#include "tiered_cache.hpp"
#include "vk_vision.hpp"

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
#include <tuple>

namespace rdna {
namespace {

constexpr u32 cpu_layers = 12, max_expert_stride = 1024 * 4096;
constexpr u32 gather_stride = 2 * (8 * 12 + 128), prefill_stride = 256u << 10;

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
    const u32 limit, depth, chunk, spec_rows, width, dense_size, output_bytes;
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
    VkCommandBuffer cmd{};
    using Pass = std::vector<VkCommandBuffer>;
    struct DecodePass {
        Pass pre, post;
        std::vector<u32> ids_at, pred_ids_at, pred2_ids_at, grid;
        VkCommandBuffer tail{};
        u32 win_at = 0;
        uint64_t calls = 0;
        double wall_ms = 0;
        double init_record_ms = 0, record_ms = 0, pre_ms = 0, moe_ms = 0, head_ms = 0;
        double expand_ms = 0, attention_ms = 0;

        void init_tiered(u32 layers) {
            pre.resize(layers);
            post.resize(layers);
            ids_at.resize(layers);
            pred_ids_at.resize(layers);
            pred2_ids_at.resize(layers);
            grid.resize(layers);
        }
    };
    DecodePass single;
    std::map<u32, DecodePass> verify_passes;
    VkQueryPool verify_queries{};
    std::vector<uint64_t> verify_ticks;
    VkQueryPool prefill_queries{};
    std::vector<uint64_t> prefill_ticks;
    u32 prefill_stamps = 0;
    std::map<u32, VkCommandBuffer> rollback_passes;
    bool verifying = false;
    u32 pending_rows = 0, logits_row = 0, rec_ckpt = 0, ple_ckpt = 0;
    std::vector<u32> conv_ckpt, replay;
    Pass suffix;
    static constexpr u32 wave_positions = 4 * 2048;
    u32 suffix_winner{};
    u32 layer = 0, cursor = 0, batch = 1, winner = 0;
    bool prompt = false, sparse = false, decoding = false, have_logits = false;
    u32 iq4_pairs, table, links, counts, position, mrope_pos_at, group_at;
    VkVision vision;
    u32 mrope_sections_packed = 11u | (11u << 8) | (10u << 16);
    bool mrope_active = false;
    int32_t mrope_delta = 0;
    std::vector<MRopePos> active_mrope;
    std::span<const ImageSpan> active_images;
    u32 ple_history, state_end, gather_at, tiles_at, initial, scratch, logits_at, winner_at, prompt_depth;
    std::vector<u32> strides, layer_slots, layer_page;
    std::vector<u32> recurrent, history_at, pools, raw_keys;
    u32 kv_mirror = 0, mirror_depth = 0;
    u32 packed_input = 0, packed_width = 0, packed_at = 0;
    bool mirror_valid = false, expanded_kv = false;
    bool tiered_mode = false;
    u32 tier_slot_stride = 0, tier_l1_slots = 0, tier_gtt_chunk_slots = 0;
    u32 tier_banks = 8, prefill_slots = 0, prefill_bank_offset = 0;
    static constexpr u32 tier_stage_slots = 32, pf_nvme_slots = 16;
    static constexpr u32 verify_tile = 9;
    static constexpr u32 paired_qsa = 32;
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
    VkCommandBuffer tier_copy_cmd{}, tier_pf_copy_cmd{}, tier_pf_gtt_cmd{};
    VkSemaphore tier_pf_sem[2]{};
    VkFence tier_pf_fence = VK_NULL_HANDLE;
    ZeroD2HTierPlanner::TransferPlan tier_plan;
    std::vector<IoUringBankReader::ReadReq> tier_nvme_reqs;
    ExpertRoutes demand, pred1, pred2[2];
    std::vector<uint8_t> route_ids;
    std::vector<ZeroD2HTierPlanner::PrePromoteL1> uploads;
    std::vector<u32> pending[2];
    uint64_t tier_l1_hits = 0, tier_l2_gtt_hits = 0, tier_l2_ram_hits = 0, tier_l3_misses = 0;
    struct TierStats {
        uint64_t l1_hits = 0, l2_gtt_hits = 0, l2_ram_hits = 0, l3_misses = 0;
        uint64_t pred_hits = 0, pred_total = 0, pred2_hits = 0, pred2_total = 0;
        double cpu_ms = 0, gpu_ms = 0, pf_dma_wait_ms = 0, pf_nvme_wait_ms = 0;
        double plan_ms = 0;
        uint64_t ram_uploads = 0;
    } dec, ver;
    double ver_rollback_ms = 0;
    uint64_t tier_prefetches = 0, tier_l1_prefetches = 0, tier_gtt_to_ram_cnt = 0;
    double tier_nvme_ms = 0;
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
    u32 replay_stride() const { return conv_dim + 2 * ssm_dt_rank; }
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
        uint64_t used_bytes = weights.size + vectors.size;
        for (auto &bank : cache) used_bytes += bank.size;
        return remaining(heap_size / 2, used_bytes);
    }

    void check_reserve() const {
        if (free_vram() < reserve) throw std::runtime_error("VRAM reserve exhausted");
    }

    uint64_t cache_reserve() const {
        // Leave room for pre-recorded verification pipelines and command buffers.
        return reserve + (spec_rows > 1 ? 128ull << 20 : 0);
    }

    void init_cache(uint64_t max_range, const fs::path &root, u32 rate) {
        // Leave another 192 MiB for pipelines and changes in desktop use.
        const uint64_t budget = std::min(max_range, remaining(free_vram(), cache_reserve() + (192ull << 20)) / 8);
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

    void init_tiered_cache(const fs::path &root, uint64_t gtt_budget, uint64_t prompt_bytes, u32 max_range) {
        u32 max_stride = 0;
        for (u32 s : strides) max_stride = std::max(max_stride, s);
        tier_slot_stride = max_stride;
        const uint64_t vram_budget = remaining(free_vram(), cache_reserve() + (96ull << 20));
        const u32 total_experts = layers * 256;
        const u32 l1_rows = u32(std::min<uint64_t>(vram_budget / (8ull * tier_slot_stride), (total_experts + 7) / 8));
        require(l1_rows >= 32, "Insufficient VRAM for 3-tier L1 expert cache (need >= 256 slots)");
        tier_l1_slots = l1_rows * 8;
        counters.cache_slots = tier_l1_slots;
        // Bank 7 can address the unused tail of vectors until decode expands KV.
        // Keep permanent slot numbers stable across prefill and generation.
        const uint64_t offset = (prompt_bytes + 4095) & ~4095ull;
        if (expanded_kv && tier_l1_slots < total_experts && remaining(vectors.size, offset) >= tier_slot_stride &&
            uint64_t((tier_l1_slots + 6) / 7) * tier_slot_stride <= max_range) {
            tier_banks = 7;
            prefill_bank_offset = offset;
            prefill_slots = std::min<uint64_t>(total_experts - tier_l1_slots,
                                                (vectors.size - offset) / tier_slot_stride);
        }
        for (u32 b = 0; b < tier_banks; ++b) {
            const u32 rows = (tier_l1_slots + tier_banks - 1 - b) / tier_banks;
            cache[b] = allocate(uint64_t(rows) * tier_slot_stride,
                                VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                                VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
        }

        // Demand and speculative transfers have independent staging buffers.
        const size_t stage_bytes = size_t(tier_stage_slots) * tier_slot_stride;
        // GTT uploads bypass staging. Scalar decode can stage all eight routes.
        const size_t pf_stage_bytes = size_t(std::max(8u, ZeroD2HTierPlanner::verify_ram_uploads)) * tier_slot_stride;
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
        for (auto &reader : uring_pf) reader.open_banks(root, layers, pf_nvme_slots);
        copy_pool.start();
        tier_copy_cmd = begin();
        VK_CHECK(vkEndCommandBuffer(tier_copy_cmd));
        tier_pf_copy_cmd = begin();
        VK_CHECK(vkEndCommandBuffer(tier_pf_copy_cmd));
        if (spec_rows > 1) {
            tier_pf_gtt_cmd = begin();
            VK_CHECK(vkEndCommandBuffer(tier_pf_gtt_cmd));
        }
        VkSemaphoreCreateInfo sci{};
        sci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (auto &sem : tier_pf_sem) VK_CHECK(vkCreateSemaphore(device, &sci, nullptr, &sem));
        VkFenceCreateInfo fci{};
        fci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device, &fci, nullptr, &tier_pf_fence));

        if (const char *dump_dir = std::getenv("RDNA_DUMP_ROUTES")) {
            fs::create_directories(dump_dir);
            route_dump.open(fs::path(dump_dir) / "routes.csv", std::ios::trunc);
        }
        std::cerr << "[rdna-infer] 3-tier zero-D2H cache: L1=" << tier_l1_slots << " VRAM ("
                  << (uint64_t(tier_l1_slots) * tier_slot_stride >> 20) << " MiB), prefill_extra=" << prefill_slots
                  << ", L2-GTT=" << l2_gtt_slots
                  << " (" << (uint64_t(l2_gtt_slots) * tier_slot_stride >> 20) << " MiB), L2-RAM=" << l2_ram_slots
                  << " (" << (uint64_t(l2_ram_slots) * tier_slot_stride >> 20) << " MiB), L2_total="
                  << (l2_gtt_slots + l2_ram_slots) << "/" << total_experts << " experts\n";
    }

    u32 tier_slot_address(u32 slot) const {
        const bool borrowed = slot >= tier_l1_slots;
        const u32 bank = borrowed ? 7 : slot % tier_banks;
        const u32 offset = borrowed ? prefill_bank_offset + (slot - tier_l1_slots) * tier_slot_stride
                                    : (slot / tier_banks) * tier_slot_stride;
        return (offset / 4096 << 3) | bank;
    }

    void upload_slot(VkCommandBuffer cmd, VkBuffer src, uint64_t src_off, u32 slot) const {
        const u32 address = tier_slot_address(slot);
        VkBufferCopy reg{src_off, uint64_t(address >> 3) * 4096, tier_slot_stride};
        const auto dst = slot >= tier_l1_slots ? vectors.handle : cache[address & 7u].handle;
        vkCmdCopyBuffer(cmd, src, dst, 1, &reg);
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
    bool execute_tier_plan(const ZeroD2HTierPlanner::TransferPlan &plan, TierStats *stats = nullptr) {
        tier_l1_hits += plan.l1_hits;
        tier_l2_gtt_hits += plan.l2_gtt_hits;
        tier_l2_ram_hits += plan.l2_ram_hits;
        tier_l3_misses += plan.l3_misses;
        if (stats) {
            stats->l1_hits += plan.l1_hits;
            stats->l2_gtt_hits += plan.l2_gtt_hits;
            stats->l2_ram_hits += plan.l2_ram_hits;
            stats->l3_misses += plan.l3_misses;
        }
        counters.lru_hits += plan.l1_hits;
        counters.lru_misses += plan.l2_gtt_hits + plan.l2_ram_hits + plan.l3_misses;

        tier_gtt_to_ram_cnt += plan.gtt_to_ram.size();

        if (plan.h2d.empty()) return false;

        // RAM hits and uncached NVMe reads share one contiguous staging index space.
        using Src = ZeroD2HTierPlanner::H2DSrc;
        u32 staged = 0;
        for (auto &h : plan.h2d) staged += h.src == Src::Stage;
        tier_h2d_cnt += plan.h2d.size();
        for (u32 base = 0;; base += tier_stage_slots) {
            auto in_wave = [&](u32 slot) {
                return slot == SlotLRU::NIL ? base == 0 : slot >= base && slot < base + tier_stage_slots;
            };
            auto stage = [&](u32 slot) { return tier_stage_ptr + size_t(slot - base) * tier_slot_stride; };
            tier_copy_jobs.clear();
            // Reads land in bounce memory. Save GTT victims while disk I/O runs,
            // before the first bounce copy can overwrite their slots.
            if (!base) {
                for (const auto &c : plan.gtt_to_ram)
                    tier_copy_jobs.push_back({l2_ram_buf + size_t(c.ram_slot) * tier_slot_stride,
                                              l2_gtt_ptr(c.gtt_slot), tier_slot_stride});
            }
            for (const auto &p : plan.ram_to_stg)
                if (in_wave(p.stage_idx))
                    tier_copy_jobs.push_back({stage(p.stage_idx), l2_ram_buf + size_t(p.ram_slot) * tier_slot_stride,
                                              tier_slot_stride});

            // Overlap RAM staging with the first disk batch. Bounce slots are independent of stage slots.
            for (size_t i = 0; i < plan.nvme_reads.size();) {
                tier_nvme_reqs.clear();
                std::array<uint8_t *, tier_stage_slots> destinations;
                while (i < plan.nvme_reads.size() && tier_nvme_reqs.size() < tier_stage_slots) {
                    const auto &r = plan.nvme_reads[i++];
                    if (!in_wave(r.stage_idx)) continue;
                    u32 l = r.key / 256, eid = r.key % 256;
                    size_t j = tier_nvme_reqs.size();
                    destinations[j] = r.gtt_slot == SlotLRU::NIL ? stage(r.stage_idx) : l2_gtt_ptr(r.gtt_slot);
                    tier_nvme_reqs.push_back({l, uint64_t(eid) * strides[l], strides[l],
                                              nvme_bounce + j * tier_slot_stride});
                }
                if (tier_nvme_reqs.empty()) break;
                auto start = Clock::now();
                u32 submitted = uring_reader.submit_batch(tier_nvme_reqs);
                copy_pool.copy_many(tier_copy_jobs);
                tier_copy_jobs.clear();
                uring_reader.wait_batch(submitted);
                tier_nvme_ms += elapsed(start);
                for (u32 j = 0; j < submitted; ++j)
                    tier_copy_jobs.push_back({destinations[j], nvme_bounce + size_t(j) * tier_slot_stride,
                                              tier_nvme_reqs[j].bytes});
                copy_pool.copy_many(tier_copy_jobs);
                tier_copy_jobs.clear();
            }
            copy_pool.copy_many(tier_copy_jobs);

            VK_CHECK(vkResetCommandBuffer(tier_copy_cmd, 0));
            VkCommandBufferBeginInfo bi{};
            bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
            bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
            VK_CHECK(vkBeginCommandBuffer(tier_copy_cmd, &bi));
            for (const auto &h : plan.h2d) {
                VkBuffer src_buf = tier_stage_buf.handle;
                uint64_t src_off;
                if (h.src == Src::L2Gtt) {
                    if (base) continue;
                    std::tie(src_buf, src_off) = l2_gtt_loc(h.src_slot);
                } else {
                    if (!in_wave(h.src_slot)) continue;
                    src_off = uint64_t(h.src_slot - base) * tier_slot_stride;
                }
                upload_slot(tier_copy_cmd, src_buf, src_off, h.l1_slot);
            }
            barrier(tier_copy_cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            VK_CHECK(vkEndCommandBuffer(tier_copy_cmd));
            if (base + tier_stage_slots >= staged) return true;
            submit(tier_copy_cmd);
        }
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
        : Compute(!cfg.validation, true, true), model(m), vocab(m.vocab_size), layers(m.decode_layers()),
          full_attn_interval(m.dimension("full_attention_interval")),
          attn_layers(layers / full_attn_interval),
          embd(m.dimension("embedding_length")),
          ffn_exp(m.dimension("expert_feed_forward_length")),
          ffn_shexp(m.dimension("expert_shared_feed_forward_length")),
          n_head(m.dimension("attention.head_count")),
          ssm_dt_rank(m.dimension("ssm.time_step_rank")),
          ssm_inner(m.dimension("ssm.inner_size")),
          conv_dim(4096 + ssm_inner), q_dim(n_head * 256), tile_stride(q_dim + 2 * n_head),
          is_qwen35(m.arch == "qwen35moe"), has_ple(!is_qwen35),
          has_hc(!is_qwen35), has_sparse_attn(!is_qwen35), limit(cfg.max_context), depth((limit + 7) & ~7u),
          chunk(cfg.prefill_chunk), spec_rows(cfg.spec_max_k + 1), width(std::max(chunk, spec_rows)),
          dense_size(fs::file_size(cfg.model_dir / "dense.slab")),
          output_bytes(fs::file_size(cfg.model_dir / "output.slab")),
          reserve(uint64_t(std::max(2048u, cfg.vram_reserve_mb)) << 20), stable_prefill(cfg.stable_prefill),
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
        const uint64_t spec_bytes = spec_rows == 1 ? 0 :
            4ull * (layers - attn_layers) * (ssm_dt_rank * 128 * 128 +
                                             spec_rows * (3 * conv_dim + replay_stride())) +
            (has_ple ? 4ull * spec_rows * 9 * 8192 : 0);
        const uint64_t scratch_bytes = std::max(64u << 20, ((width + 3) & ~3u) * prefill_stride * 4);
        uint64_t vector_bytes = state_bytes + spec_bytes + scratch_bytes +
                                (has_sparse_attn ? (depth / 4) * attn_layers * 128 * 4 : 0) +
                                depth * gather_stride * 4;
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
        history = allocate(kv_bytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host);
        kv = static_cast<uint8_t *>(map(history));
        readback = allocate(4ull * vocab * spec_rows, VK_BUFFER_USAGE_TRANSFER_DST_BIT, host);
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
        const uint64_t prompt_bytes = vector_bytes;
        const bool force_tiered = std::getenv("RDNA_3TIER") != nullptr;
        const uint64_t avail_vram_for_cache =
            remaining(free_vram(), vector_bytes + cache_reserve() + (96ull << 20));
        if (force_tiered || (pinned_needed > 0 && pinned_needed + (512ull << 20) > avail_vram_for_cache)) {
            tiered_mode = true;
            std::fill(layer_pinned.begin(), layer_pinned.end(), false);
            if (!has_sparse_attn) {
                // Dense decode reads every row. Reuse idle prompt scratch first,
                // leaving at least half the cache budget and one layer for experts.
                const uint64_t experts = std::max<uint64_t>(avail_vram_for_cache / 2,
                                                            256ull * std::ranges::max(strides));
                const uint64_t live = 4ull * ((spec_rows + 1) & ~1u) * prefill_stride;
                const uint64_t room = std::min(remaining(avail_vram_for_cache, experts), max_range - vector_bytes);
                const uint64_t full = 4ull * (attn_layers - 1) * depth * gather_stride;
                expanded_kv = full + live <= scratch_bytes + room;
                const uint64_t mirror = expanded_kv ? full : kv_bytes;
                vector_bytes += std::min(remaining(mirror + live, scratch_bytes), room);
            }
        }
        vectors = allocate(vector_bytes, storage | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                                             VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
                           local);
        data = static_cast<float *>(map(vectors));
        constexpr int levels[] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        iq4_pairs = alloc(256);
        for (u32 i = 0; i < 256; ++i)
            put(iq4_pairs + i, (levels[i % 16] & 255) | ((levels[i / 16] & 255) << 8));
        table = alloc(256 * layers);
        links = alloc(link_stride * layers);
        counts = alloc(layers + 1);
        position = alloc(width);
        mrope_pos_at = alloc(3 * width);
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
        // One 64-way split per concurrent query fits in the 24 MiB state allowance.
        const u32 tiles = tiered_mode && !has_sparse_attn ? 64 * std::min(spec_rows, verify_tile) : 65;
        tiles_at = alloc(tiles * tile_stride);
        if (spec_rows > 1) {
            rec_ckpt = alloc((layers - attn_layers) * ssm_dt_rank * 128 * 128);
            if (has_ple) ple_ckpt = alloc(spec_rows * 9 * 8192);
            conv_ckpt.resize(layers);
            replay.resize(layers);
            for (u32 l = 0; l < layers; ++l) {
                if (is_full_attn(l)) continue;
                conv_ckpt[l] = alloc(spec_rows * 3 * conv_dim);
                replay[l] = alloc(spec_rows * replay_stride());
            }
        }
        initial = alloc(has_hc ? 8192 : embd);
        scratch = cursor;
        require(initial + ((width + 3) & ~3u) * prefill_stride <= prompt_bytes / 4,
                "Prefill scratch exceeds buffer");
        // Drafts larger than the register tile retain the two-row fallback.
        kv_mirror = initial + ((spec_rows + 1) & ~1u) * prefill_stride;
        const uint64_t mirror_words = vectors.size / 4 - kv_mirror;
        if (expanded_kv)
            require(mirror_words >= uint64_t(attn_layers - 1) * depth * gather_stride, "KV mirror exceeds buffer");
        else
            mirror_depth = std::min<uint64_t>(depth, mirror_words / (4 * attn_layers * 68)) & ~7u;
        VkFenceCreateInfo fi{};
        fi.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
        VK_CHECK(vkCreateFence(device, &fi, nullptr, &completed));
        if (const char *profile = std::getenv("RDNA_VERIFY_PROFILE");
            profile && std::strcmp(profile, "1") == 0) {
            VkQueryPoolCreateInfo info{};
            info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
            info.queryType = VK_QUERY_TYPE_TIMESTAMP;
            info.queryCount = 4 * layers + 2 + 3 * attn_layers;
            verify_ticks.resize(info.queryCount);
            VK_CHECK(vkCreateQueryPool(device, &info, nullptr, &verify_queries));
        }
        if (tiered_mode) {
            if (const char *profile = std::getenv("RDNA_PREFILL_PROFILE");
                !has_sparse_attn && profile && std::strcmp(profile, "1") == 0) {
                VkQueryPoolCreateInfo info{};
                info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
                info.queryType = VK_QUERY_TYPE_TIMESTAMP;
                info.queryCount = 3 * attn_layers + 2 * layers;
                prefill_ticks.resize(info.queryCount);
                VK_CHECK(vkCreateQueryPool(device, &info, nullptr, &prefill_queries));
            }
            init_tiered_cache(root, gtt_budget, prompt_bytes, max_range);
            dummy_bank = allocate(4096, storage, host);
            banks.assign(layers, dummy_bank);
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
        }
        auto bindings = cache;
        if (tier_banks == 7) bindings.back() = vectors;
        bind_buffers(sizeof(Args), history, &bindings, banks);
        reset();
        record_decode(single, 1);
        // Include short matches and drafts clamped by the token or context limit.
        for (u32 rows = 2; rows <= std::min({spec_rows, verify_tile, limit}); ++rows) {
            auto start = Clock::now();
            auto &pass = verify_passes[rows];
            record_decode(pass, rows);
            rollback_passes[rows - 1] = record_rollback(rows - 1);
            pass.init_record_ms = elapsed(start);
        }
        // A single prompt row has different arithmetic from decode.
        if (!tiered_mode && stable_prefill) {
            prompt_depth = std::min(depth, wave_positions);
            suffix = record_prefill(1, prompt_depth > 2048, true);
            suffix_winner = winner_at;
        }
        if (auto sec = model.arch_params.find("rope.dimension_sections");
            sec && sec->is<json::Value::Array>() && sec->get<json::Value::Array>().size() >= 3) {
            const auto &a = sec->get<json::Value::Array>();
            u32 s0 = u32(a[0].get<int64_t>()), s1 = u32(a[1].get<int64_t>()), s2 = u32(a[2].get<int64_t>());
            mrope_sections_packed = (s0 & 255u) | ((s1 & 255u) << 8) | ((s2 & 255u) << 16);
        }
        vision.init(*this, root, model);
        check_reserve();
    }

    ~Impl() {
        VK_CHECK(vkDeviceWaitIdle(device));
        auto report = [&](u32 rows, const DecodePass &pass) {
            if (!pass.calls) return;
            std::cerr << "[rdna-infer] verify_rows=" << rows << " calls=" << pass.calls
                      << " mean_ms=" << pass.wall_ms / pass.calls;
            if (verify_queries)
                std::cerr << " ver_pre_ms=" << pass.pre_ms / pass.calls
                          << " expand_ms=" << pass.expand_ms / pass.calls
                          << " attention_ms=" << pass.attention_ms / pass.calls
                          << " ver_moe_ms=" << pass.moe_ms / pass.calls
                          << " ver_head_ms=" << pass.head_ms / pass.calls
                          << " ver_record_ms=" << pass.record_ms
                          << " ver_init_record_ms=" << pass.init_record_ms;
            std::cerr << '\n';
        };
        if (verify_queries) report(1, single);
        for (const auto &[rows, pass] : verify_passes) report(rows, pass);
        if (verify_queries) vkDestroyQueryPool(device, verify_queries, nullptr);
        if (prefill_queries) vkDestroyQueryPool(device, prefill_queries, nullptr);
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
                          << " dec_cpu_ms=" << dec.cpu_ms << " dec_gpu_ms=" << dec.gpu_ms
                          << " pf_dma_wait_ms=" << dec.pf_dma_wait_ms
                          << " pf_nvme_wait_ms=" << dec.pf_nvme_wait_ms
                          << " nvme_ms=" << tier_nvme_ms << " uring=" << uring_reader.using_io_uring() << ")\n";
                auto pct = [](uint64_t n, uint64_t d) { return d ? 100.0 * double(n) / double(d) : 0.0; };
                const auto acc = ver.l1_hits + ver.l2_gtt_hits + ver.l2_ram_hits + ver.l3_misses;
                std::cerr << "[rdna-infer] 3-tier verify: ver_steps=" << counters.spec_steps
                          << " ver_cpu_ms=" << ver.cpu_ms << " ver_gpu_ms=" << ver.gpu_ms
                          << " ver_plan_ms=" << ver.plan_ms << " ver_pf_ram=" << ver.ram_uploads
                          << " ver_pf_dma_wait_ms=" << ver.pf_dma_wait_ms
                          << " ver_pf_nvme_wait_ms=" << ver.pf_nvme_wait_ms
                          << " ver_rollback_ms=" << ver_rollback_ms
                          << " ver_l1_hit_pct=" << pct(ver.l1_hits, acc)
                          << " ver_l1l2_hit_pct=" << pct(acc - ver.l3_misses, acc)
                          << " ver_pred1_recall=" << pct(ver.pred_hits, ver.pred_total)
                          << " ver_pred2_recall=" << pct(ver.pred2_hits, ver.pred2_total) << '\n';
                uint64_t dec_acc = dec.l1_hits + dec.l2_gtt_hits + dec.l2_ram_hits + dec.l3_misses;
                if (dec_acc > 0) {
                    double dl1 = 100.0 * double(dec.l1_hits) / double(dec_acc);
                    double dl12 = 100.0 * double(dec.l1_hits + dec.l2_gtt_hits + dec.l2_ram_hits) / double(dec_acc);
                    std::cerr << "[rdna-infer] 3-tier decode: acc=" << dec_acc << " L1=" << dl1 << "% L1+L2=" << dl12
                              << "% (L2-GTT=" << dec.l2_gtt_hits << " L2-RAM=" << dec.l2_ram_hits
                              << " L3-NVMe=" << dec.l3_misses
                              << " hit_layers=" << dec_hit_layers << " (" << dec_hit_gpu_ms << "ms)"
                              << " miss_layers=" << dec_miss_layers << " (" << dec_miss_gpu_ms << "ms)";
                    if (dec.pred_total > 0) {
                        std::cerr << " pred1_recall="
                                  << (100.0 * double(dec.pred_hits) / double(dec.pred_total)) << "%";
                    }
                    if (dec.pred2_total > 0) {
                        std::cerr << " pred2_recall="
                                  << (100.0 * double(dec.pred2_hits) / double(dec.pred2_total)) << "%";
                    }
                    std::cerr << ")\n";
                }
            }
            if (tier_stage_ptr) vkUnmapMemory(device, tier_stage_buf.memory);
            if (tier_stage_buf.handle) release(tier_stage_buf);
            if (tier_pf_stage_ptr) vkUnmapMemory(device, tier_pf_stage_buf.memory);
            if (tier_pf_stage_buf.handle) release(tier_pf_stage_buf);
            for (auto sem : tier_pf_sem)
                if (sem) vkDestroySemaphore(device, sem, nullptr);
            if (tier_pf_fence != VK_NULL_HANDLE) vkDestroyFence(device, tier_pf_fence, nullptr);
            for (size_t i = 0; i < l2_gtt_bufs.size(); ++i) {
                if (l2_gtt_ptrs[i]) vkUnmapMemory(device, l2_gtt_bufs[i].memory);
                release(l2_gtt_bufs[i]);
            }
            copy_pool.shutdown();
            uring_pf[0].close_all();
            uring_pf[1].close_all();
            uring_reader.close_all();
            std::free(l2_ram_buf);
            std::free(nvme_bounce);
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

    static bool scalar_qsa(const std::string &name, u32 op) {
        return name == "qsa" && (op == 4 || op == 5 || op == 10 || op == 11);
    }

    VkPipeline kernel(const std::string &name, u32 op, u32 mode, u32 columns, u32 tile) {
        auto shader = (prompt || (verifying && !scalar_qsa(name, op)) || (tiered_mode && name == "router")
                           ? "prefill_" : "") + name;
        if (verifying && name == "routed") {
            shader = "verify_routed";
            columns = 32; // Local size. Nano uses the same module with Wave64.
        }
        if (name == "qsa" && ((op == 10 && (mode & paired_qsa)) || (op == 5 && expanded_kv)))
            shader = "prefill_qsa";
        if (shader == "prefill_block" || shader == "prefill_gdn_apply" || shader == "router" ||
            shader == "qsa")
            shader = "engine_" + shader;
        auto &pipeline = kernels[{shader, op, mode, columns, tile}];
        if (!pipeline) {
            static const auto shader_dir = fs::read_symlink("/proc/self/exe").parent_path();
            auto path = shader_dir / (shader + ".spv");
            bool wave32 = name == "routed" || name == "moe" || name == "moe_gu" || name == "mmq" || name == "mmq4" ||
                          name == "mmq64" || name == "gdn_prepare" || name == "gdn_apply" ||
                          (name == "dense" && mode == 32);
            pipeline = make_pipeline(path.c_str(), op, mode, wave32 ? 32 : 64, columns, tile);
        }
        return pipeline;
    }

    void begin_compute() {
        if (!cmd) {
            cmd = begin();
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                    VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0,
                                    nullptr);
        }
    }

    void prefill_stamp() {
        if (!prompt || !prefill_queries) return;
        begin_compute();
        if (!prefill_stamps) vkCmdResetQueryPool(cmd, prefill_queries, 0, prefill_ticks.size());
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, prefill_queries, prefill_stamps++);
    }

    void report_prefill(u32 end, u32 count, bool last, double wall_ms, double io_ms) {
        VK_CHECK(vkGetQueryPoolResults(device, prefill_queries, 0, prefill_stamps,
                                       prefill_ticks.size() * sizeof(uint64_t), prefill_ticks.data(),
                                       sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        auto ms = [&](u32 i) { return double(prefill_ticks[i + 1] - prefill_ticks[i]) * timestamp_ns * 1e-6; };
        double expand = 0, attention = 0, experts = 0;
        u32 i = 0;
        for (u32 l = 0; l < layers - !last; ++l) {
            if (is_full_attn(l)) {
                expand += ms(i);
                attention += ms(i + 1);
                i += 3;
            }
            // The gap spans host routing, disk and RAM staging, and all upload waves.
            experts += ms(i);
            i += 2;
        }
        std::cerr << "[rdna-infer] prefill_end=" << end << " count=" << count << " wall_ms=" << wall_ms
                  << " expand_ms=" << expand << " attention_ms=" << attention
                  << " expert_gap_ms=" << experts << " io_stage_ms=" << io_ms << '\n';
    }

    void verify_stamp(u32 index) {
        if (!verify_queries || prompt || (!tiered_mode && !verifying)) return;
        begin_compute();
        if (!index) vkCmdResetQueryPool(cmd, verify_queries, 0, verify_ticks.size());
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, verify_queries, index);
    }

    void collect_verify_times(DecodePass &pass) {
        auto *ticks = verify_ticks.data();
        VK_CHECK(vkGetQueryPoolResults(device, verify_queries, 0, verify_ticks.size(),
                                       verify_ticks.size() * sizeof(uint64_t), ticks, sizeof(uint64_t),
                                       VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        auto ms = [&](u32 i) { return double(ticks[i + 1] - ticks[i]) * timestamp_ns * 1e-6; };
        // Exclude the host routing gap and demand transfers between submissions.
        for (u32 l = 0; l < layers; ++l) {
            pass.pre_ms += ms(4 * l);
            pass.moe_ms += ms(4 * l + 2);
        }
        pass.head_ms += ms(4 * layers);
        for (u32 i = 4 * layers + 2; i < verify_ticks.size(); i += 3) {
            pass.expand_ms += ms(i);
            pass.attention_ms += ms(i + 1);
        }
    }

    void dispatch(const std::string &name, u32 op, Args args, u32 rows, u32 mode = 0, bool sync = true,
                  u32 indirect = 0) {
        begin_compute();
        bool matrix = name == "dense" || name == "projection" || name == "mmq" || name == "mmq64";
        u32 columns = matrix ? args[4] : 0;
        const u32 groups = rows > 262140 ? 32 : rows > 65535 ? 4 : 1;
        require(rows && rows % groups == 0 && rows / groups <= 65535, "Invalid dispatch");
        bool tiled = name == "dense" || name == "projection" || (name == "router" && op == 0) ||
                     (name == "block" && (op == 3 || op == 5));
        // Elementwise kernels only specialize whether the Z offset is needed.
        u32 tile = 1;
        u32 z = tiled ? 1 : batch;
        if (verifying) {
            // Routed jobs skip unused routes. Dense tiles compute every row,
            // so specialize tiered matrices for the live width, including K=1.
            const u32 paired_width = std::min(batch | 1u, spec_rows);
            if (matrix) {
                tile = batch <= verify_tile ? (tiered_mode ? batch : paired_width) : 2;
                z = (batch + tile - 1) / tile;
                args[11] = batch;
            } else if (name == "routed" && op > 1) {
                tile = std::min(paired_width, verify_tile);
                z = 1;
            } else if (name == "block" && (op == 3 || op == 5))
                args[11] = batch;
            else if (name == "group" || scalar_qsa(name, op))
                z = 1;
            else
                z = batch;
        } else if (prompt) {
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
            std::vector<VkBufferCopy> rows(verifying ? batch : 1);
            for (u32 i = 0; i < rows.size(); ++i)
                rows[i] = {4ull * (logits_at + i * prefill_stride), 4ull * i * vocab, 4ull * vocab};
            vkCmdCopyBuffer(cmd, vectors.handle, readback.handle, rows.size(), rows.data());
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
            // Decode layout stores the scale before each group of eight words.
            if (verifying && packed_input == x && packed_width == width) {
                x = packed_at;
            } else {
                u32 packed = alloc(width / 32 * 9);
                dispatch("block", 14, {packed, x}, width / 256);
                if (verifying) {
                    packed_input = x;
                    packed_width = width;
                    packed_at = packed;
                }
                x = packed;
            }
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
        // The small 8192-column mixer also applies SiLU in store_sum.
        if (verifying && type == 13 && group == 256 && rows % 2 == 0 &&
            (width != 8192 || rows > 260)) {
            type = 213;
            rows /= 2;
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
        if (verifying && op == 3) {
            args[4] = mode ? ple_ckpt : conv_ckpt[layer];
            args[5] = n * (mode ? 9 : 3);
        }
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
        if (prompt || verifying) {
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
            if (verifying)
                dispatch("block", 21, {replay[layer], qk, conv, decay, conv_dim, replay_stride()},
                         replay_stride() / 64, 0, false);
            dispatch("block", 5, {attn, qk, conv + 4096, recurrent[layer], decay, ssm_dt_rank}, ssm_inner / 8);
        }
        u32 gated = norm(attn, weight("ssm_norm.weight"), 128, ssm_dt_rank, 128, 0, is_qwen35 ? 7 : 2, z_gate);
        u32 result = matrix("ssm_out", gated, ssm_inner, embd);
        return result;
    }

    void select_rows(u32 scores, u32 count, u32 selected) {
        if ((batch == 1 || verifying) && count <= wave_positions / 4) {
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

    // Layer zero reuses the prompt gather buffer. Later layers occupy idle scratch.
    u32 expanded_at(u32 index) const {
        return index ? kv_mirror + (index - 1) * depth * gather_stride : gather_at;
    }

    u32 qsa(u32 x, bool kv_only = false) {
        const u32 attn_idx = layer / full_attn_interval;
        const u32 base = attn_idx * depth * 1088;
        auto launch = [&](u32 op, Args args, u32 groups, u32 back = 0, bool sync = true, u32 extra_mode = 0,
                          u32 token = 0) {
            args[9] = position + token;
            args[10] = back;
            if (!(op == 0 && (extra_mode & 2u))) {
                args[7] = base;
                args[8] = depth;
            }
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
            if (op == 0 && (mrope_active || (!prompt && vision.loaded()))) {
                launch(op, {out, src, other, 0, width, theta, 0, mrope_sections_packed, mrope_pos_at},
                       n / 64, 0, sync, 2u);
            } else {
                launch(op, {out, src, other, 0, width, theta}, op == 1 ? n : n / 64, 0, sync);
            }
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
        // Dense queries share one expansion. Sparse queries each own their selection.
        const u32 queries = verifying ? batch : 1;
        for (u32 t = 0; t < queries; ++t) {
            u32 off = t * prefill_stride;
            launch(4, {0, k + off, val + off}, 1, 0, true, 0, t);
        }
        u32 gathered = gather_at;
        const u32 dense_flag = has_sparse_attn ? 0u : 16u;
        const bool paired = !has_sparse_attn && tiered_mode && !prompt;
        const u32 layout = dense_flag | (paired ? paired_qsa : 0u);
        const u32 tick = 4 * layers + 2 + 3 * attn_idx;
        verify_stamp(tick);
        prefill_stamp();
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
        } else if (expanded_kv) {
            // Rejected draft rows are overwritten before they become visible.
            gathered = expanded_at(attn_idx);
            launch(5, {gathered, 0, 0, 0, 0, 0, queries}, queries * 4, 0, true, dense_flag, queries - 1);
        } else if (!has_sparse_attn) {
            launch(5, {gathered, 0}, 2048, 0, true, layout, queries - 1);
        } else if (!verifying) {
            launch(5, {gathered, selected}, cells * 4);
        }
        verify_stamp(tick + 1);
        prefill_stamp();
        const bool blocked = prompt && !has_sparse_attn && batch > 1 && tiered_mode;
        u32 out = alloc(blocked ? tile_stride : q_dim);
        if (prompt && batch == 1) {
            u32 tiles = has_sparse_attn ? (std::min(rows, 2048u) + 31) / 32 + 1 : 64u;
            launch(10, {tiles_at, q, gathered, 0, n_head, 0, selected}, (n_head / 2) * tiles, 0, true, dense_flag);
            launch(11, {out, tiles_at, 0, 0, n_head}, q_dim / 64, 0, true, dense_flag);
        } else if (blocked) {
            // Reuse a 7 MiB KV window across all queries. Keep the 32-row
            // reduction order and normalize only after the final window.
            constexpr u32 window = 4096;
            for (u32 first = 0; first < rows; first += window) {
                Args args{out, q, gathered, 0, n_head, first / 32};
                if (first + window < rows) args[11] = (first + window) / 32;
                launch(6, args, n_head / 2, 0, true, dense_flag);
            }
        } else if (prompt) {
            launch(6, {out, q, gathered, 0, n_head, 0, selected}, n_head / 2, 0, true, dense_flag);
        } else if (paired) {
            for (u32 t = 0; t < queries; t += verify_tile) {
                u32 count = std::min(queries - t, verify_tile);
                launch(10, {tiles_at, q + t * prefill_stride, gathered, 0, n_head, count},
                       (n_head / 2) * 64 * count, 0, true, layout, t);
                for (u32 j = 0; j < count; ++j)
                    launch(11, {out + (t + j) * prefill_stride, tiles_at + j * 64 * tile_stride, 0, 0, n_head},
                           q_dim / 8, 0, true, dense_flag, t + j);
            }
        } else {
            u32 tiles = has_sparse_attn ? (std::min(depth, 2048u) + 31) / 32 + 1 : 64u;
            // Preserve decode's split-K reduction order and reuse its tiles.
            for (u32 t = 0; t < queries; ++t) {
                u32 off = t * prefill_stride;
                if (verifying && has_sparse_attn)
                    launch(5, {gathered, selected + off}, cells * 4, 0, true, 0, t);
                launch(10, {tiles_at, q + off, gathered, 0, n_head, 0, selected + off},
                       n_head * tiles, 0, true, dense_flag, t);
                launch(11, {out + off, tiles_at, 0, 0, n_head}, q_dim / 8, 0, true, dense_flag, t);
            }
        }
        verify_stamp(tick + 2);
        prefill_stamp();
        u32 pre = apply(1, q_dim, out, 64);
        u32 gated = apply(7, q_dim, pre, 0, full);
        u32 result = matrix("attn_output", gated, q_dim, embd);
        return result;
    }

    void ffn(u32 x, u32 residual, u32 scatter, DecodePass *pass = nullptr) {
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
                 1, 0, prompt || verifying);
        bool resident = layer >= cpu_layers;
        constexpr u32 unit = 4096;
        const auto &tg_check = index.at(blk("ffn_gate_exps.weight"));
        const auto &td_check = index.at(blk("ffn_down_exps.weight"));
        const bool q8_experts = (tg_check.type == 12 || tg_check.type == 14 || tg_check.type == 23 ||
                                 td_check.type == 12 || td_check.type == 14 || td_check.type == 23);
        const bool use_fp32_resident = resident && !q8_experts && has_hc;
        if (prompt || verifying) {
            u32 gu = verifying ? ffn_exp / (use_fp32_resident ? 1 : 2) : ffn_exp / 32;
            u32 dn = verifying ? embd / (use_fp32_resident && td_check.type != 21 ? 1 : 2) : embd / 128;
            u32 tile_dims = (dn << 16) | gu;
            if (pass) pass->grid[layer] = tile_dims;
            if (!tiered_mode) {
                dispatch("group", 0,
                         {group_at, ids, table + layer * 256, layer_page[layer], layer, counts, batch,
                          layer_slots[layer], strides[layer] / 4096, tile_dims},
                         1);
                dispatch("group", 1, {group_at, layer, strides[layer] / 16, unit / 16}, 8 * 16, 0, false, group_at);
            }
        }
        Args args{};
        args[7] = prompt || verifying ? group_at + 9 + 512 : ids + 16;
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
        if (!prompt && !verifying && !tiered_mode)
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
                         plane != "gate", verifying ? group_at + (down ? 6 : 3) : 0);
            return args[0];
        };
        // The mixer and SwiGLU also emit interleaved quads for resident weights.
        const bool interleaved = use_fp32_resident && !prompt;
        auto prepare = [&](u32 src, u32 width) {
            if (prompt || !use_fp32_resident) return quantize(src, width / 256);
            return interleaved ? src + width : src;
        };
        u32 packed = prepare(x, embd);
        if (pass && !prompt && layer + 1 < layers && !has_hc) {
            const bool do_l2 = layer + 2 < layers;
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
            pass->pred_ids_at[layer] = pids1;
            if (do_l2) {
                u32 pids2 = alloc(16);
                dispatch("router", 2, {pids2, pl2, 0, 0, layer + 2, 0, 0, 0}, 1, 0, false);
                pass->pred2_ids_at[layer] = pids2;
            }
        }
        verify_stamp(4 * layer + 1);
        prefill_stamp();
        if (pass) {
            pass->ids_at[layer] = ids;
            pass->pre[layer] = finish(false);
        }
        verify_stamp(4 * layer + 2);
        prefill_stamp();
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
        verify_stamp(4 * layer + 3);
        if (pass) pass->post[layer] = finish(false);
    }

    std::pair<u32, u32> head(u32 residual) {
        u32 mixed;
        if (has_hc) {
            std::string prefix = "output_hc_";
            auto normalized = norm(residual, global_weight(prefix + "norm.weight"), 2048, 4, 2048, 2048);
            auto low = matrix(prefix + "down", normalized, 8192, 256, true, true);
            auto gate = matrix(prefix + "up", low, 256, 8192, true, true);
            // The four-stream intermediates and vocabulary cannot coexist in
            // a single token slice. The residual is dead after normalization.
            mixed = initial;
            dispatch("block", 16, {mixed, normalized, gate}, 2048 / 64);
            cursor = scratch;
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

    // Each copy stays inside the device-local vector buffer. Only live
    // recurrent matrices are copied on entry. Convolutions save each step.
    void checkpoint(u32 keep = 0) {
        std::vector<VkBufferCopy> regions;
        auto copy = [&](u32 src, u32 dst, u32 words) {
            regions.push_back({4ull * src, 4ull * dst, 4ull * words});
        };
        const u32 words = ssm_dt_rank * 128 * 128;
        u32 at = rec_ckpt;
        for (u32 l = 0; l < layers; ++l) {
            if (is_full_attn(l)) continue;
            if (keep) {
                copy(at, recurrent[l], words);
                copy(conv_ckpt[l] + (keep - 1) * 3 * conv_dim, history_at[l], 3 * conv_dim);
            } else
                copy(recurrent[l], at, words);
            at += words;
        }
        if (keep && has_ple) copy(ple_ckpt + (keep - 1) * 9 * 8192, ple_history, 9 * 8192);
        cmd = begin();
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT);
        vkCmdCopyBuffer(cmd, vectors.handle, vectors.handle, regions.size(), regions.data());
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_ACCESS_TRANSFER_WRITE_BIT | VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
    }

    VkCommandBuffer record_rollback(u32 keep) {
        checkpoint(keep);
        verifying = true;
        batch = keep;
        // Block 5 is decode's sequential GDN update. The WY prefill kernel
        // changes the reduction order and cannot reproduce the live state.
        for (u32 l = 0; l < layers; ++l) {
            if (is_full_attn(l)) continue;
            u32 src = replay[l];
            dispatch("block", 5, {initial, src, src + 4096, recurrent[l], src + conv_dim,
                                  ssm_dt_rank, replay_stride()}, ssm_inner / 8);
        }
        batch = 1;
        verifying = false;
        return finish(false);
    }

    void record_decode(DecodePass &pass, u32 count) {
        batch = count;
        verifying = count > 1;
        if (verifying) checkpoint();
        verify_stamp(0);
        if (verifying) {
            dispatch("block", 18, {initial, dense_size + (has_ple ? width * 2176 : 0), 0, 0, embd},
                     has_hc ? 128 : embd / 64);
        }
        if (tiered_mode) pass.init_tiered(layers);
        for (layer = 0; layer < layers; ++layer) {
            if (layer) verify_stamp(4 * layer);
            cursor = scratch;
            packed_input = 0;
            if (has_hc) {
                u32 residual = (has_ple && layer == 1) ? ple(initial) : initial;
                auto [x, inject] = mixer(residual);
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                auto [y, scatter] = mixer(residual, attn, inject);
                ffn(y, residual, scatter, tiered_mode ? &pass : nullptr);
            } else {
                u32 x = norm(initial, weight("attn_norm.weight"), embd, 1, embd, 0);
                u32 attn = is_full_attn(layer) ? qsa(x) : gdn(x);
                u32 residual = element(20, embd, initial, attn);
                u32 y = norm(residual, weight("post_attention_norm.weight"), embd, 1, embd, 0);
                ffn(y, residual, 0, tiered_mode ? &pass : nullptr);
            }
            require(cursor - initial <= prefill_stride, "Decode layer exceeds token stride");
        }
        cursor = scratch;
        packed_input = 0;
        verify_stamp(4 * layers);
        std::tie(logits_at, pass.win_at) = head(initial);
        verify_stamp(4 * layers + 1);
        require(cursor - initial <= prefill_stride, "Decode head exceeds token stride");
        pass.tail = finish(true);
        batch = 1;
        verifying = false;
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
            const u32 at = prefill ? winner_at : single.win_at;
            winner = std::bit_cast<u32>(data[at + 1]);
            if (std::bit_cast<u32>(data[at + 2]) || winner >= vocab)
                throw std::runtime_error("Non-finite logits");
            have_logits = true;
        }
    }

    void validate(std::span<const u32> ids, u32 start) const {
        if (pending_rows) throw std::logic_error("Uncommitted verification");
        if (ids.empty() || ids.size() > limit || start != tokens.size() || start > ids.size() ||
            !std::equal(tokens.begin(), tokens.end(), ids.begin()) ||
            std::any_of(ids.begin() + start, ids.end(), [&](u32 id) { return id >= vocab; }))
            throw std::invalid_argument("Invalid token prefix, position or context length");
    }

    void mirror_history() {
        if (expanded_kv) {
            tier_planner.resize_l1(tier_l1_slots);
            if (tokens.empty()) return;
            put(position, tokens.size());
            for (u32 l = 0; l < attn_layers; ++l)
                dispatch("qsa", 5, {expanded_at(l), 0, 0, 0, 0, 0, 0, l * depth * 1088, depth, position},
                         ((tokens.size() + 7) & ~7u) * 4, 16);
            auto expand = finish(false);
            submit(expand);
            vkFreeCommandBuffers(device, pool, 1, &expand);
            return;
        }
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

    void submit_uploads(std::span<const ZeroD2HTierPlanner::PrePromoteL1> jobs, u32 s, bool last) {
        VkCommandBuffer copy = last ? tier_pf_copy_cmd : tier_pf_gtt_cmd;
        VK_CHECK(vkResetCommandBuffer(copy, 0));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        bi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
        VK_CHECK(vkBeginCommandBuffer(copy, &bi));
        u32 next_stage = 0;
        for (const auto &job : jobs) {
            VkBuffer src_buf = tier_pf_stage_buf.handle;
            uint64_t src_off;
            if (job.src == ZeroD2HTierPlanner::H2DSrc::L2Gtt)
                std::tie(src_buf, src_off) = l2_gtt_loc(job.src_slot);
            else
                src_off = uint64_t(next_stage++) * tier_slot_stride;
            upload_slot(copy, src_buf, src_off, job.l1_slot);
        }
        VK_CHECK(vkEndCommandBuffer(copy));
        VkSubmitInfo pf_si{};
        pf_si.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        pf_si.commandBufferCount = 1;
        pf_si.pCommandBuffers = &copy;
        // The last signal and fence cover both submissions on this queue.
        pf_si.signalSemaphoreCount = last;
        pf_si.pSignalSemaphores = &tier_pf_sem[s];
        VK_CHECK(vkQueueSubmit(transfer, 1, &pf_si, last ? tier_pf_fence : VK_NULL_HANDLE));
    }

    void submit_prefetch(u32 s, TierStats &stats) {
        tier_copy_jobs.clear();
        for (const auto &job : uploads) {
            if (job.src != ZeroD2HTierPlanner::H2DSrc::L2Ram) continue;
            tier_copy_jobs.push_back({tier_pf_stage_ptr + tier_copy_jobs.size() * tier_slot_stride,
                                      l2_ram_buf + size_t(job.src_slot) * tier_slot_stride, tier_slot_stride});
        }
        // GTT uploads are ordered first. Start that DMA while the CPU stages RAM.
        auto jobs = std::span(uploads);
        const auto direct = jobs.size() - tier_copy_jobs.size();
        if (direct && !tier_copy_jobs.empty()) {
            submit_uploads(jobs.first(direct), s, false);
            jobs = jobs.subspan(direct);
        }
        copy_pool.copy_many(tier_copy_jobs);
        submit_uploads(jobs, s, true);
        tier_l1_prefetches += uploads.size();
        stats.ram_uploads += tier_copy_jobs.size();
    }

    // Same indirect layout as group.comp. Keep the token and original rank in every route.
    void write_expert_jobs(const ExpertRoutes &routes, std::span<const uint8_t> ids, u32 grid) {
        const u32 jobs = routes.keys.size(), headers = group_at + 9 + 512;
        put(group_at + 3, grid & 0xffffu);
        put(group_at + 4, jobs);
        put(group_at + 5, 1);
        put(group_at + 6, grid >> 16);
        put(group_at + 7, jobs);
        put(group_at + 8, 1);
        std::array<u32, 256> next;
        u32 list = headers + 3 * 256;
        for (u32 j = 0; j < jobs; ++j) {
            u32 id = routes.keys[j] % 256;
            next[id] = list;
            put(headers + 3 * j, tier_slot_address(tier_plan.l1_slots[j]));
            put(headers + 3 * j + 1, list);
            put(headers + 3 * j + 2, routes.count[id]);
            list += routes.count[id];
        }
        for (u32 i = 0; i < ids.size(); ++i) put(next[ids[i]]++, i);
    }

    void drain_transfers() {
        VK_CHECK(vkDeviceWaitIdle(device));
        VK_CHECK(vkResetFences(device, 1, &completed));
        VK_CHECK(vkResetFences(device, 1, &tier_pf_fence));
        // A failed layer may leave the previous binary semaphore signaled.
        VkSemaphoreCreateInfo info{};
        info.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
        for (auto &sem : tier_pf_sem) {
            vkDestroySemaphore(device, sem, nullptr);
            VK_CHECK(vkCreateSemaphore(device, &info, nullptr, &sem));
        }
        uring_reader.discard_batch();
        for (u32 s = 0; s < 2; ++s) {
            uring_pf[s].discard_batch();
            pending[s].clear();
        }
        uploads.clear();
    }

    void verify_tiered(const DecodePass &pass, u32 rows) {
        tier_planner.run_batch([&] { execute_verify(pass, rows); }, [&] { drain_transfers(); });
    }

    // Decode is the single-row case. Predictions live in scratch reused by the next pre pass.
    void execute_verify(const DecodePass &pass, u32 rows) {
        const bool scalar = rows == 1;
        TierStats &stats = scalar ? dec : ver;
        pred1.clear();
        for (auto &p : pred2) p.clear();
        route_ids.resize(rows * 8);
        auto &ids = route_ids;
        auto read_ids = [&](u32 at, u32 token) {
            std::array<u32, 8> top;
            std::memcpy(top.data(), data + at + token * prefill_stride, sizeof(top));
            return top;
        };
        auto finish_reads = [&](u32 s) {
            if (pending[s].empty()) return;
            auto start = Clock::now();
            uring_pf[s].wait_batch(pending[s].size());
            stats.pf_nvme_wait_ms += elapsed(start);
            for (auto slot : pending[s]) tier_planner.ram_busy[slot] = 0;
            pending[s].clear();
        };
        bool wait_dma = false;
        bool pf_fence_pending = false;
        std::vector<u32> pending_gtt;
        auto finish_dma = [&]() {
            if (!pf_fence_pending) return;
            auto start = Clock::now();
            VK_CHECK(vkWaitForFences(device, 1, &tier_pf_fence, VK_TRUE, UINT64_MAX));
            VK_CHECK(vkResetFences(device, 1, &tier_pf_fence));
            stats.pf_dma_wait_ms += elapsed(start);
            for (auto slot : pending_gtt) tier_planner.gtt_busy[slot] = 0;
            pending_gtt.clear();
            pf_fence_pending = false;
        };
        auto gpu_start = Clock::now();
        submit(pass.pre.front());
        stats.gpu_ms += elapsed(gpu_start);
        for (u32 l = 0; l < layers; ++l) {
            const u32 s = l & 1u;
            demand.clear();
            for (u32 t = 0; t < rows; ++t) {
                auto top = read_ids(pass.ids_at[l], t);
                for (u32 r = 0; r < 8; ++r) {
                    require(top[r] < 256, "Invalid expert route");
                    ids[8 * t + r] = uint8_t(top[r]);
                    demand.add(l, top[r], r);
                }
            }
            if (scalar) {
                std::array<uint8_t, 8> eids;
                std::copy_n(ids.begin(), 8, eids.begin());
                route_prefetcher.record_token_layer(tokens.back(), tokens.size() - 1, l, eids);
                if (route_dump.is_open()) {
                    route_dump << "0," << route_step << "," << l;
                    for (auto id : ids) route_dump << "," << u32(id);
                    route_dump << "\n";
                }
            }

            // Measure recall on the unique demand set before applying either transfer budget.
            auto predict = [&](ExpertRoutes &pred, u32 at, u32 target, uint64_t &hits, uint64_t &total) {
                if (!pred.keys.empty()) {
                    total += demand.keys.size();
                    for (u32 key : demand.keys) hits += pred.count[key % 256] != 0;
                }
                pred.clear();
                if (!at) return;
                for (u32 t = 0; t < rows; ++t) {
                    auto top = read_ids(at, t);
                    for (u32 r = 0; r < 8; ++r)
                        if (top[r] < 256) pred.add(target, top[r], r);
                }
            };
            predict(pred1, pass.pred_ids_at[l], l + 1, stats.pred_hits, stats.pred_total);
            predict(pred2[s], pass.pred2_ids_at[l], l + 2, stats.pred2_hits, stats.pred2_total);

            if (!pending[s].empty() &&
                (uring_pf[s].batch_ready(pending[s].size()) || tier_planner.needs_ram_busy(demand.keys)))
                finish_reads(s);
            auto plan_start = scalar ? Clock::time_point{} : Clock::now();
            tier_planner.resolve_into(demand.keys, tier_plan);
            bool copy = execute_tier_plan(tier_plan, &stats);
            if (!scalar) stats.plan_ms += elapsed(plan_start);
            if (scalar) {
                for (u32 r = 0; r < 8; ++r)
                    put(pass.ids_at[l] + 16 + r, tier_slot_address(tier_plan.l1_slots[r]));
            } else write_expert_jobs(demand, ids, pass.grid[l]);

            VkCommandBuffer cmds[]{tier_copy_cmd, pass.post[l], l + 1 < layers ? pass.pre[l + 1] : pass.tail};
            VkPipelineStageFlags stages = VK_PIPELINE_STAGE_TRANSFER_BIT | VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT;
            VkSubmitInfo info{};
            info.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
            info.waitSemaphoreCount = wait_dma;
            // The previous wait must retire before its binary semaphore is signaled again.
            info.pWaitSemaphores = &tier_pf_sem[s ^ 1u];
            info.pWaitDstStageMask = &stages;
            info.commandBufferCount = 2 + copy;
            info.pCommandBuffers = cmds + !copy;
            gpu_start = Clock::now();
            VK_CHECK(vkQueueSubmit(compute, 1, &info, completed));

            // Overlap previous prefetch DMA fence and unreferenced L+2 NVMe reads with GPU compute.
            finish_dma();
            finish_reads(s);

            uploads.clear();
            if (tier_prefetch_enabled) {
                if (!scalar) pred1.prioritize();
                // Last layer's L+2 reads now target L+1. Promote completed
                // batches immediately, leaving slow reads pinned until demand.
                u32 prev = s ^ 1u;
                if (!scalar && !pending[prev].empty() && uring_pf[prev].batch_ready(pending[prev].size()))
                    finish_reads(prev);
                tier_planner.plan_uploads(pred1.keys, scalar, uploads);
                if (l2_ram_buf && uring_pf[s].is_async()) {
                    auto &future = pred2[s];
                    if (!scalar) future.prioritize();
                    auto &reads = tier_nvme_reqs;
                    reads.clear();
                    for (auto key : future.keys) {
                        u32 id = key % 256;
                        auto loc = tier_planner.admit_prefetch(key);
                        if (loc.tier != ZeroD2HTierPlanner::Tier::L2Ram) continue;
                        pending[s].push_back(loc.slot);
                        reads.push_back({l + 2, uint64_t(id) * strides[l + 2], strides[l + 2],
                                         l2_ram_buf + size_t(loc.slot) * tier_slot_stride});
                        if (reads.size() == (scalar ? 4u : pf_nvme_slots)) break;
                    }
                    if (!reads.empty()) tier_prefetches += uring_pf[s].submit_batch(reads);
                }
                if (!uploads.empty()) {
                    submit_prefetch(s, stats);
                    for (const auto &u : uploads)
                        if (u.src == ZeroD2HTierPlanner::H2DSrc::L2Gtt) pending_gtt.push_back(u.src_slot);
                    pf_fence_pending = true;
                }
            }

            VK_CHECK(vkWaitForFences(device, 1, &completed, VK_TRUE, UINT64_MAX));
            VK_CHECK(vkResetFences(device, 1, &completed));
            wait_dma = !uploads.empty();
            double dt = elapsed(gpu_start);
            stats.gpu_ms += dt;
            if (scalar) {
                ++(copy ? dec_miss_layers : dec_hit_layers);
                (copy ? dec_miss_gpu_ms : dec_hit_gpu_ms) += dt;
            }
        }
        finish_dma();
    }

    std::span<const float> verify_draft(std::span<const u32> ids, u32 drafted) {
        auto start = Clock::now();
        if (!drafted || drafted >= spec_rows || ids.size() != tokens.size() + drafted + 1)
            throw std::invalid_argument("Invalid draft size");
        const u32 first = tokens.size(), rows = drafted + 1;
        validate(ids, first);
        check_reserve();
        switch_cache(false);
        if (!mirror_valid) {
            mirror_history();
            mirror_valid = true;
        }
        // Only explicitly configured drafts larger than the register tile are cold.
        auto &pass = rows <= verify_tile ? verify_passes.at(rows) : verify_passes[rows];
        if (rows > verify_tile && !pass.tail) {
            auto record_start = Clock::now();
            record_decode(pass, rows);
            pass.record_ms = elapsed(record_start);
            check_reserve();
        }
        tokens.insert(tokens.end(), ids.begin() + first, ids.end());
        inputs.gather(heads, tokens, first, tokens.size(), 0);
        const auto *src = inputs.staging[0].data();
        if (has_ple) {
            std::memcpy(dense + dense_size, src, rows * 2176);
            src += rows * 2176;
        }
        std::memcpy(dense + dense_size + (has_ple ? width * 2176 : 0), src, rows * embd * 2);
        put(counts + layers, 0);
        for (u32 t = 0; t < rows; ++t) {
            put(position + t, first + t + 1);
            if (vision.loaded()) {
                u32 lp = u32(int64_t(first + t) + mrope_delta);
                put(mrope_pos_at + 3 * t + 0, lp);
                put(mrope_pos_at + 3 * t + 1, lp);
                put(mrope_pos_at + 3 * t + 2, lp);
            }
        }
        const double before = ver.gpu_ms;
        if (tiered_mode)
            verify_tiered(pass, rows);
        else {
            submit(pass.tail);
            account(true, false);
        }
        if (std::bit_cast<u32>(data[counts + layers])) throw std::runtime_error("Non-finite activation");
        for (u32 t = 0; t < rows; ++t) {
            u32 at = pass.win_at + t * prefill_stride;
            if (std::bit_cast<u32>(data[at + 2]) || std::bit_cast<u32>(data[at + 1]) >= vocab)
                throw std::runtime_error("Non-finite verification logits");
        }
        pending_rows = rows;
        have_logits = false;
        ++counters.spec_steps;
        counters.spec_drafted += drafted;
        const double dt = elapsed(start);
        ++pass.calls;
        pass.wall_ms += dt;
        // Submission through fence completion includes overlapped prefetch. Wait counters are subsets.
        if (tiered_mode) ver.cpu_ms += dt - (ver.gpu_ms - before);
        if (verify_queries) collect_verify_times(pass);
        counters.decode_ms += dt;
        return {logits, size_t(rows) * vocab};
    }

    void commit_verified(u32 accepted) {
        auto start = Clock::now();
        if (accepted >= pending_rows) throw std::invalid_argument("Invalid verification commit");
        const u32 keep = accepted + 1;
        winner = std::bit_cast<u32>(data[verify_passes.at(pending_rows).win_at + accepted * prefill_stride + 1]);
        if (keep < pending_rows) {
            auto &rollback = keep < verify_tile ? rollback_passes.at(keep) : rollback_passes[keep];
            if (!rollback) rollback = record_rollback(keep);
            submit(rollback);
            ver_rollback_ms += elapsed(start);
        }
        // KV and pooled keys are position-addressed. The raw ring holds at
        // least a whole batch plus the preceding unfinished four-key group.
        tokens.resize(tokens.size() - pending_rows + keep);
        put(position, tokens.size());
        pending_rows = 0;
        logits_row = accepted;
        have_logits = true;
        counters.spec_accepted += accepted;
        counters.decode_tokens += keep;
        counters.decode_ms += elapsed(start);
    }

    std::span<const float> decode(std::span<const u32> ids) {
        auto start = Clock::now();
        if (ids.size() != tokens.size() + 1) throw std::invalid_argument("Decode requires one new token");
        validate(ids, tokens.size());
        logits_row = 0;
        check_reserve();
        switch_cache(true);
        if (!mirror_valid) {
            mirror_history();
            mirror_valid = true;
        }
        tokens.push_back(ids.back());
        put(position, tokens.size());
        if (vision.loaded()) {
            u32 lp = u32(int64_t(tokens.size() - 1) + mrope_delta);
            put(mrope_pos_at + 0, lp);
            put(mrope_pos_at + 1, lp);
            put(mrope_pos_at + 2, lp);
        }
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
            const double before = dec.gpu_ms;
            verify_tiered(single, 1);
            if (verify_queries) {
                ++single.calls;
                single.wall_ms += elapsed(start);
                collect_verify_times(single);
            }
            dec.cpu_ms += elapsed(start) - (dec.gpu_ms - before);
            if (route_dump.is_open()) ++route_step;
            winner = std::bit_cast<u32>(data[single.win_at + 1]);
            if (std::bit_cast<u32>(data[single.win_at + 2]) || winner >= vocab)
                throw std::runtime_error("Non-finite logits");
            have_logits = true;
            ++counters.decode_tokens;
            counters.decode_ms += elapsed(start);
            return {logits, vocab};
        }
        submit(single.tail);
        account(false, true);
        ++counters.decode_tokens;
        counters.decode_ms += elapsed(start);
        return {logits, vocab};
    }

    DecodePass record_tiered_prefill(u32 count, bool select, bool last) {
        prefill_stamps = 0;
        DecodePass tp;
        tp.init_tiered(layers);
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
                ffn(y, residual, scatter, &tp);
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
                ffn(y, residual, 0, &tp);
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

    std::span<const float> prefill_tiered(std::span<const u32> ids, u32 prefix, Clock::time_point start,
                                          const CheckCancel &check) {
        mirror_valid = false;
        const u32 total = ids.size();
        if (total - prefix > chunk) tier_planner.resize_l1(tier_l1_slots + prefill_slots);
        tokens.assign(ids.begin(), ids.end());
        const u32 embd_bytes = embd * 2;
        ExpertRoutes routes;
        std::vector<uint8_t> route_ids;

        auto execute = [&](const DecodePass &tp, u32 count, bool is_last) {
            submit(tp.pre[0]);
            for (u32 l = 0; l < layers; ++l) {
                if (!tp.pre[l]) break;
                const u32 n_tok = (l == layers - 1) ? 1u : count;
                const u32 base_ids = tp.ids_at[l];
                routes.clear();
                route_ids.resize(8 * n_tok);
                for (u32 t = 0; t < n_tok; ++t) {
                    u32 tok_off = base_ids + t * prefill_stride;
                    for (u32 r = 0; r < 8; ++r) {
                        u32 eid = std::bit_cast<u32>(data[tok_off + r]);
                        if (eid >= 256)
                            throw std::runtime_error("Invalid expert routing in prefill at layer " +
                                                     std::to_string(l) + " tok " + std::to_string(t) + " rank " +
                                                     std::to_string(r) + " eid=" + std::to_string(eid));
                        routes.add(l, eid, r);
                        route_ids[t * 8 + r] = uint8_t(eid);
                    }
                    if (route_dump.is_open() && l < layers - 1) {
                        route_dump << "0," << (route_step + t) << "," << l;
                        for (u32 r = 0; r < 8; ++r)
                            route_dump << "," << std::bit_cast<u32>(data[tok_off + r]);
                        route_dump << "\n";
                    }
                }
                const bool scan = routes.keys.size() >= 128;
                if (scan) routes.prioritize();
                else std::sort(routes.keys.begin(), routes.keys.end());
                tier_planner.resolve_into(routes.keys, tier_plan, scan);
                bool has_copy = execute_tier_plan(tier_plan);
                write_expert_jobs(routes, route_ids, tp.grid[l]);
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
        };
        auto release_pass = [&](const DecodePass &tp) {
            for (auto c : tp.pre)
                if (c) vkFreeCommandBuffers(device, pool, 1, &c);
            for (auto c : tp.post)
                if (c) vkFreeCommandBuffers(device, pool, 1, &c);
            if (tp.tail) vkFreeCommandBuffers(device, pool, 1, &tp.tail);
        };
        for (u32 first = prefix; first < total;) {
            if (check) check();
            u32 end = std::min(first + chunk, total);
            u32 count = end - first;
            bool is_last = (end == total);
            const auto chunk_start = Clock::now();
            const double io_start = tier_nvme_ms;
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
            stage_multimodal_chunk(first, end);
            prompt_depth = (end + 7) & ~7u;
            auto tp = record_tiered_prefill(count, has_sparse_attn && end > 2048, is_last);
            try {
                tier_planner.run_batch([&] { execute(tp, count, is_last); }, [&] { drain_transfers(); });
            } catch (...) {
                release_pass(tp);
                throw;
            }
            release_pass(tp);
            if (prefill_queries)
                report_prefill(end, count, is_last, elapsed(chunk_start), tier_nvme_ms - io_start);
            first = end;
        }
        counters.prefill_tokens += total - prefix;
        counters.prefill_ms += elapsed(start);
        return {logits, vocab};
    }

    static uint16_t bf16_rne(float x) {
        u32 bits = std::bit_cast<u32>(x);
        if ((bits & 0x7fffffffu) > 0x7f800000u) return uint16_t((bits >> 16) | 0x0040u);
        u32 lsb = (bits >> 16) & 1u;
        return uint16_t((bits + 0x7fffu + lsb) >> 16);
    }

    void stage_multimodal_chunk(u32 first, u32 end) {
        if (!mrope_active) return;
        for (u32 i = first; i < end; ++i) {
            const auto &mp = active_mrope[i];
            const u32 local = i - first;
            put(mrope_pos_at + 3 * local + 0, mp.t);
            put(mrope_pos_at + 3 * local + 1, mp.h);
            put(mrope_pos_at + 3 * local + 2, mp.w);
        }
        if (active_images.empty()) return;
        auto *embd_dst = reinterpret_cast<uint16_t *>(dense + dense_size + (has_ple ? width * 2176 : 0));
        for (const auto &img : active_images) {
            if (!img.embeddings) continue;
            const u32 lo = std::max(first, img.token_offset);
            const u32 hi = std::min(end, img.token_offset + img.n_tokens);
            for (u32 i = lo; i < hi; ++i) {
                const float *src = img.embeddings + size_t(i - img.token_offset) * embd;
                uint16_t *dst = embd_dst + size_t(i - first) * embd;
                for (u32 d = 0; d < embd; ++d) dst[d] = bf16_rne(src[d]);
            }
        }
    }

    std::span<const float> prefill_multimodal(std::span<const u32> ids, std::span<const ImageSpan> images,
                                              u32 prefix, const CheckCancel &check) {
        if (images.empty()) {
            mrope_active = false;
            mrope_delta = 0;
            active_images = {};
            active_mrope.clear();
            return prefill(ids, prefix, check);
        }
        if (!vision.loaded()) throw std::runtime_error("Model bundle has no vision weights");
        u32 next_pos = 0;
        active_mrope = compute_mrope_positions(ids.size(), images, &next_pos);
        mrope_delta = int32_t(next_pos) - int32_t(ids.size());
        active_images = images;
        mrope_active = true;
        struct Clear {
            Impl &self;
            ~Clear() {
                self.mrope_active = false;
                self.active_images = {};
            }
        } clear{*this};
        return prefill(ids, prefix, check);
    }

    std::span<const float> prefill(std::span<const u32> ids, u32 prefix, const CheckCancel &check) {
        auto start = Clock::now();
        validate(ids, prefix);
        counters.cached_prefix_tokens = prefix;
        if (ids.size() == prefix) {
            if (!have_logits) throw std::invalid_argument("Restored prefix requires a suffix");
            return {logits + size_t(logits_row) * vocab, vocab};
        }
        logits_row = 0;
        if (tiered_mode) return prefill_tiered(ids, prefix, start, check);
        switch_cache(false);
        mirror_valid = false;
        const u32 total = ids.size();
        tokens.assign(ids.begin(), ids.end());
        using Shape = std::tuple<u32, bool, bool>;
        std::map<Shape, Pass> passes;
        struct ReleasePasses {
            Impl &engine;
            std::map<Shape, Pass> &buffers;
            ~ReleasePasses() {
                for (auto &[key, pass] : buffers)
                    if (!pass.empty()) vkFreeCommandBuffers(engine.device, engine.pool, pass.size(), pass.data());
            }
        } release_passes{*this, passes};
        std::vector<std::pair<u32, Pass *>> plan;
        std::array<std::future<void>, 2> pending;
        auto queue_read = [&](u32 slot, u32 first, u32 end) {
            pending[slot] = std::async(std::launch::async, [this, slot, first, end] {
                inputs.gather(heads, tokens, first, end, slot);
            });
        };
        // Keep selection and expanded-KV dispatches proportional to the prompt.
        prompt_depth = (total + 7) & ~7u;
        const u32 step_chunk = chunk;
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
            if (check) check();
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
            stage_multimodal_chunk(first, end);
            if (step + 2 < plan.size()) queue_read(slot, plan[step + 1].first, plan[step + 2].first);
            for (auto buffer : *pass) submit(buffer);
            account(true, end == total);
        }
        counters.prefill_tokens += total - prefix;
        counters.prefill_ms += elapsed(start);
        return {logits, vocab};
    }

    void reset() {
        route_prefetcher.reset();
        pending_rows = 0;
        mrope_delta = 0;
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
        if (pending_rows) throw std::logic_error("Uncommitted verification");
        StateSnapshot snap{u32(tokens.size()), tokens, {}, {}, mrope_delta};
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
        route_prefetcher.reset();
        tokens = snap.token_history;
        pending_rows = 0;
        mrope_delta = snap.mrope_delta;
        mirror_valid = false;
        have_logits = false;
        counters.cached_prefix_tokens = snap.pos;
    }
};

VkEngine::VkEngine(const ModelManifest &m, const EngineConfig &cfg) {
    if (m.arch != "qwen4exp" && m.arch != "qwen35moe")
        throw std::invalid_argument("Unsupported architecture: " + m.arch);
    m.validate_dimensions();
    const auto limit = std::min(m.context_length, 262144u);
    if (!cfg.max_context || cfg.max_context > limit)
        throw std::invalid_argument("--ctx must be between 1 and " + std::to_string(limit) + " for this model");
    if (!cfg.prefill_chunk || cfg.prefill_chunk > 1024)
        throw std::invalid_argument("--chunk must be between 1 and 1024");
    if (cfg.spec_max_k >= 1024)
        throw std::invalid_argument("--spec-max-k must be between 0 and 1023");
    impl_ = std::make_unique<Impl>(m, cfg);
    impl_->init(cfg.model_dir);
}

VkEngine::~VkEngine() = default;
const ModelManifest &VkEngine::manifest() const { return impl_->model; }
u32 VkEngine::max_context() const { return impl_->limit; }
u32 VkEngine::current_pos() const { return impl_->tokens.size() - impl_->pending_rows; }
bool VkEngine::supports_spec_verify() const { return impl_->spec_rows > 1; }
std::span<const float> VkEngine::verify_draft(std::span<const u32> ids, u32 count) {
    return impl_->verify_draft(ids, count);
}
void VkEngine::commit_verified(u32 accepted) { impl_->commit_verified(accepted); }
std::span<const float> VkEngine::prefill(std::span<const u32> ids, u32 start, const CheckCancel &check) {
    return impl_->prefill(ids, start, check);
}
std::span<const float> VkEngine::prefill_multimodal(std::span<const u32> ids, std::span<const ImageSpan> images,
                                                    u32 start, const CheckCancel &check) {
    return impl_->prefill_multimodal(ids, images, start, check);
}
bool VkEngine::supports_vision() const { return impl_->vision.loaded(); }
std::vector<float> VkEngine::encode_image(const PreparedImage &img) { return impl_->vision.encode(img); }
std::span<const float> VkEngine::decode(std::span<const u32> ids) { return impl_->decode(ids); }
u32 VkEngine::greedy_token() const {
    if (!impl_->have_logits) throw std::logic_error("No current logits");
    return impl_->winner;
}
size_t VkEngine::snapshot_bytes(u32 pos) const {
    if (pos > impl_->limit) throw std::invalid_argument("Checkpoint exceeds context");
    const size_t words = impl_->state_end - impl_->ple_history;
    const size_t sparse = impl_->has_sparse_attn ? 128ull * (pos / 4 + pos % 4) * sizeof(float) : 0;
    return sizeof(StateSnapshot) + sizeof(u32) * pos + sizeof(float) * words +
           impl_->attn_layers * (1088ull * pos + sparse);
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

std::unique_ptr<Engine> create_nano_engine(const ModelManifest &, const EngineConfig &);

std::unique_ptr<Engine> create_engine(const ModelManifest &m, const EngineConfig &cfg) {
    if (m.arch == "nemochonk") return create_nano_engine(m, cfg);
    if (!cfg.mtp_dir.empty()) throw std::invalid_argument("--mtp requires Nano");
    if (m.arch == "qwen4exp" || m.arch == "qwen35moe") return std::make_unique<VkEngine>(m, cfg);
    throw std::invalid_argument("Unsupported architecture: " + m.arch);
}

} // namespace rdna

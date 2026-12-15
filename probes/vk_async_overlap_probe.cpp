#include "vk_expert.hpp"
#include <chrono>
#include <numeric>
#include <string_view>

struct Route {
    u32 bytes, misses;
    u32 ids[8];
};
using Step = std::array<Route, 40>;

static std::vector<Step> load(const char* path) {
    std::ifstream in(path);
    std::vector<Step> steps(2 * 2 * 64);
    for (auto& step : steps) {
        for (auto& r : step) {
            require(in >> r.bytes >> r.misses && r.bytes >= 98 * 4096 &&
                    r.bytes <= slot_size && r.bytes % 4096 == 0 && r.misses < 256, "Bad route");
            for (auto& id : r.ids)
                require(in >> id && id < 256, "Bad expert ID");
        }
    }
    require((in >> std::ws).eof(), "Trailing route data");
    return steps;
}

static VkSemaphore timeline(VkDevice device) {
    VkSemaphoreTypeCreateInfo type{};
    type.sType = VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO;
    type.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
    VkSemaphoreCreateInfo ci{};
    ci.sType = VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO;
    ci.pNext = &type;
    VkSemaphore sem;
    VK_CHECK(vkCreateSemaphore(device, &ci, nullptr, &sem));
    return sem;
}

struct Batch {
    VkSubmitInfo2 submits[80]{};
    VkSemaphoreSubmitInfo waits[80][2]{}, signals[80]{};
    VkCommandBufferSubmitInfo commands[80]{};
    u32 count = 0;

    static VkSemaphoreSubmitInfo semaphore(VkSemaphore sem, uint64_t value) {
        return {VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr, sem, value,
                VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
    }

    void add(VkCommandBuffer cmd, VkSemaphore done, uint64_t before,
             VkSemaphore signal, uint64_t after, VkSemaphore ready = VK_NULL_HANDLE) {
        u32 i = count++;
        waits[i][0] = semaphore(done, before);
        if (ready)
            waits[i][1] = semaphore(ready, after);
        signals[i] = semaphore(signal, after);
        commands[i] = {VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
        submits[i] = {VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0, ready ? 2u : 1u, waits[i],
                      1, &commands[i], 1, &signals[i]};
    }

    void submit(VkQueue queue) const {
        if (count)
            VK_CHECK(vkQueueSubmit2(queue, count, submits, VK_NULL_HANDLE));
    }
};

struct Timing {
    double ms, overlap_ms;
};

struct Replay {
    Gpu& gpu;
    const Slab& slab;
    VkSemaphore done, ready;
    VkQueryPool queries;
    uint64_t tick = 0;
    std::vector<Output> reference;

    Replay(Gpu& g, const Slab& s, const Fixture& fixture)
        : gpu(g), slab(s), done(timeline(g.device)), ready(timeline(g.device)) {
        VkQueryPoolCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
        ci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        ci.queryCount = 160;
        VK_CHECK(vkCreateQueryPool(gpu.device, &ci, nullptr, &queries));
        for (u32 id = 0; id < 256; ++id)
            reference.push_back(s.reference(id, fixture.input.data()));
    }

    ~Replay() {
        vkDestroyQueryPool(gpu.device, queries, nullptr);
        vkDestroySemaphore(gpu.device, done, nullptr);
        vkDestroySemaphore(gpu.device, ready, nullptr);
    }

    Timing run(const Step& step, bool overlap, Errors& diff) {
        using Clock = std::chrono::steady_clock;
        std::array<VkCommandBuffer, 80> commands;
        u32 count = 0;
        u32 copies[40]{};
        u32 query = 80;
        auto start = Clock::now();
        Batch work, dma;
        for (u32 layer = 0; layer < step.size(); ++layer) {
            const auto& route = step[layer];
            Jobs jobs{};
            jobs.output_base = input_size + layer * 8 * output_size;
            VkBufferCopy regions[8];
            u32 n = 0;
            for (u32 i = 0; i < 8; ++i) {
                u32 src = header_size + route.ids[i] * slab.h.stride;
                jobs.gate[i] = jobs.resident[i] = src / 4;
                if (route.misses & (1u << i)) {
                    u32 dst = slab.bytes + ((layer % 2) * 8 + i) * slot_size;
                    regions[n++] = {src, dst, route.bytes};
                    jobs.gate[i] = dst / 4;
                }
            }

            // L+1 can start copying once L-1 releases the same eight slots.
            if (n) {
                auto copy = commands[count++] = gpu.begin();
                copies[layer] = query;
                gpu.stamp(copy, queries, query);
                vkCmdCopyBuffer(copy, gpu.host.handle, gpu.weights.handle, n, regions);
                vkCmdWriteTimestamp(copy, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, query + 1);
                query += 2;
                VK_CHECK(vkEndCommandBuffer(copy));
                (overlap ? dma : work).add(copy, done, tick - (overlap && layer > 0), ready, tick + 1);
            }
            auto compute = commands[count++] = gpu.dispatch(jobs, queries, layer * 2);
            work.add(compute, done, tick, done, tick + 1, n ? ready : VK_NULL_HANDLE);
            ++tick;
        }
        dma.submit(gpu.transfer);
        work.submit(gpu.compute);
        VkSemaphoreWaitInfo wait{};
        wait.sType = VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO;
        wait.semaphoreCount = 1;
        wait.pSemaphores = &done;
        wait.pValues = &tick;
        VK_CHECK(vkWaitSemaphores(gpu.device, &wait, UINT64_MAX));
        auto end = Clock::now();
        uint64_t stamps[160], concurrent = 0;
        VK_CHECK(vkGetQueryPoolResults(gpu.device, queries, 0, query, sizeof stamps, stamps,
                                       sizeof(uint64_t), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT));
        for (u32 l = 1; l < 40; ++l) {
            if (!copies[l])
                continue;
            auto lo = std::max(stamps[2 * l - 2], stamps[copies[l]]);
            auto hi = std::min(stamps[2 * l - 1], stamps[copies[l] + 1]);
            if (hi > lo)
                concurrent += hi - lo;
        }
        vkFreeCommandBuffers(gpu.device, gpu.pool, count, commands.data());
        gpu.run(gpu.download);
        for (u32 i = 0; i < 40 * 8; ++i)
            diff.compare(reference[step[i / 8].ids[i % 8]], gpu.mapped[i]);
        require(!gpu.errors, "Validation failed during replay");
        if (diff.mismatch || diff.non_finite)
            diff.check("replay", slab.h.layer);
        return {std::chrono::duration<double, std::milli>(end - start).count(),
                double(concurrent) * gpu.timestamp_ns / 1e6};
    }
};

static void report(const char* mode, u32 sample, bool overlap, const std::vector<Timing>& times) {
    std::vector<double> ms;
    double concurrent = 0;
    for (auto t : times) {
        ms.push_back(t.ms);
        concurrent += t.overlap_ms;
    }
    std::sort(ms.begin(), ms.end());
    double mean = std::accumulate(ms.begin(), ms.end(), 0.0) / ms.size();
    double p95 = ms[(ms.size() * 95 - 1) / 100];
    std::printf("%s sample=%u %s n=%zu mean_ms=%.4f p95_ms=%.4f first_ms=%.4f "
                "overlap_ms=%.4f p95_margin_ms=%.4f\n", mode, sample, overlap ? "async" : "serial",
                ms.size(), mean, p95, times.front().ms, concurrent / ms.size(), 17.01 - p95);
}

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);
    require(argc == 4 || argc == 5, "Usage: vk_async_overlap_probe layer37.slab routes.txt warm|cold [pilot]");
    std::string_view mode = argv[3];
    require(mode == "warm" || mode == "cold", "Expected warm or cold");
    require(argc == 4 || std::string_view(argv[4]) == "pilot", "Expected pilot");
    auto steps = load(argv[2]);
    Slab slab(argv[1]);
    require(slab.h.layer == 37, "Replay needs the IQ3_XXS bank");
    Fixture fixture(slab, argv[1]);
    Gpu gpu(slab, fixture.input, 40);
    gpu.parity(slab, fixture);
    Replay replay(gpu, slab, fixture);
    Errors diff;
    for (u32 sample = 0; sample < 2; ++sample) {
        std::vector<Timing> times[2];
        u32 first = (mode == "cold" ? 128 : 0) + sample * 64;
        for (u32 step = 0; step < (argc == 5 ? 1u : 64u); ++step) {
            for (u32 trial = 0; trial < 2; ++trial) {
                bool overlap = (step + trial + sample) % 2;
                times[overlap].push_back(replay.run(steps[first + step], overlap, diff));
            }
        }
        for (bool overlap : {false, true})
            report(argv[3], sample, overlap, times[overlap]);
    }
    diff.check("replay", slab.h.layer);
}

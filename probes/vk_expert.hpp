#pragma once

#include "vk_compute.hpp"

struct Jobs {
    u32 gate[8], resident[8], output_base;
    std::array<float, 8> weights;
};
static_assert(sizeof(Jobs) == 100);

struct Gpu : Compute {
    VkPipeline pipeline[5]{};
    Buffer host, readback;
    VkCommandBuffer download;
    const Output* mapped;

    void pipelines(const Header& h, bool routed) {
        bind_buffers(sizeof(Jobs));
        const u32 passes = !routed ? 2 : h.plane[0].type == 16 ? 5 : 3;
        for (u32 pass = 0; pass < passes; ++pass)
            pipeline[pass] = make_pipeline(EXPERT_SPV, h.plane[pass == 1 ? 2 : 0].type, pass);
    }

    Gpu(const Slab& slab, const std::array<float, input_size>& input, u32 layers, bool routed = false) {
        require(!routed || layers == 1, "Routed probe expects one layer");
        constexpr auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
        constexpr auto visible = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        host = allocate(slab.bytes + slot_size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, visible, slab.data.get());
        weights = allocate(slab.bytes + 16 * slot_size,
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, local);
        const auto results = layers * 8 * sizeof(Output) + (routed ? 9 * input_size * sizeof(float) : 0);
        const size_t quant = routed && slab.h.plane[0].type == 16 ? 16 * 65 * sizeof(float) : 0;
        vectors = allocate(sizeof input + results + quant,
                           VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
        readback = allocate(results, VK_BUFFER_USAGE_TRANSFER_DST_BIT,
                            visible | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
        void* ptr;
        VK_CHECK(vkMapMemory(device, readback.memory, 0, readback.size, 0, &ptr));
        mapped = static_cast<const Output*>(ptr);
        pipelines(slab.h, routed);
        auto cmd = begin();
        VkBufferCopy region{0, 0, slab.bytes};
        vkCmdCopyBuffer(cmd, host.handle, weights.handle, 1, &region);
        vkCmdUpdateBuffer(cmd, vectors.handle, 0, sizeof input, input.data());
        barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
        run(cmd);
        vkFreeCommandBuffers(device, pool, 1, &cmd);

        download = begin();
        barrier(download, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_READ_BIT);
        region = {sizeof input, 0, readback.size};
        vkCmdCopyBuffer(download, vectors.handle, readback.handle, 1, &region);
        barrier(download, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(download));
    }

    static void stamp(VkCommandBuffer cmd, VkQueryPool queries, u32 index) {
        vkCmdResetQueryPool(cmd, queries, index, 2);
        vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, queries, index);
    }

    VkCommandBuffer dispatch(const Jobs& jobs, VkQueryPool queries = VK_NULL_HANDLE, u32 index = 0) {
        auto cmd = begin();
        if (queries)
            stamp(cmd, queries, index);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof jobs, &jobs);
        auto quantize = [&](u32 pass, u32 blocks) {
            if (!pipeline[pass])
                return;
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline[pass]);
            vkCmdDispatch(cmd, blocks, 1, 1);
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        };
        quantize(3, 8);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline[0]);
        vkCmdDispatch(cmd, 512, 8, 1);
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
        quantize(4, 16);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline[1]);
        vkCmdDispatch(cmd, 2048, 8, 1);
        if (pipeline[2]) {
            barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                    VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline[2]);
            vkCmdDispatch(cmd, input_size / 32, 1, 1);
        }
        if (queries)
            vkCmdWriteTimestamp(cmd, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT, queries, index + 1);
        VK_CHECK(vkEndCommandBuffer(cmd));
        return cmd;
    }

    void parity(const Slab& slab, const Fixture& fixture) {
        Jobs jobs{};
        jobs.output_base = input_size;
        for (u32 id = 0; id < 8; ++id)
            jobs.gate[id] = jobs.resident[id] = (header_size + id * slab.h.stride) / 4;
        auto cmd = dispatch(jobs);
        run(cmd);
        vkFreeCommandBuffers(device, pool, 1, &cmd);
        run(download);
        Errors diff;
        for (u32 id = 0; id < 8; ++id)
            diff.compare(fixture.expected[id], mapped[id]);
        diff.check("cpu_vs_gpu", slab.h.layer);
        require(!errors, "Validation failed");
    }

    ~Gpu() {
        VK_CHECK(vkDeviceWaitIdle(device));
        for (auto p : pipeline)
            vkDestroyPipeline(device, p, nullptr);
        vkUnmapMemory(device, readback.memory);
        release(host);
        release(readback);
    }
};

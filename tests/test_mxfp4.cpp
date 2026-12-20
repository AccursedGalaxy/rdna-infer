#include "io_uring_reader.hpp"
#include "nano_cache.hpp"
#include "vk_compute.hpp"

#include <bit>
#include <memory>

namespace {
constexpr u32 bytes = rdna::NanoStreamCache::stride, stride = 256 << 10;
constexpr u32 src = 1024, dst = 65536;
constexpr int levels[] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};

// Integer products and power-of-two scales make this reference independent of reduction order.
float dot(const unsigned char *q, const float *x, u32 width) {
    float sum = 0;
    for (u32 b = 0; b < width; b += 32, q += 17) {
        int block = 0;
        for (u32 i = 0; i < 16; ++i) {
            block += levels[q[1 + i] & 15] * int(x[b + i]);
            block += levels[q[1 + i] >> 4] * int(x[b + i + 16]);
        }
        sum += std::ldexp(float(block), int(q[0]) - 128);
    }
    return sum;
}
} // namespace

int main() {
    Compute gpu(false, true, true);
    constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    gpu.weights = gpu.allocate(4096, storage, host);
    gpu.vectors = gpu.allocate(4 * stride * 4, storage, host);
    auto bank =
        gpu.allocate(2 * bytes, storage | VK_BUFFER_USAGE_TRANSFER_DST_BIT, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    std::unique_ptr<unsigned char, decltype(&std::free)> data(
        static_cast<unsigned char *>(std::aligned_alloc(4096, bytes)), std::free);
    require(data != nullptr, "Allocation failed");
    auto staging = gpu.allocate(bytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, host, data.get());
    std::vector<unsigned char> packed(bytes);
    for (u32 b = 0; b < bytes / 17; ++b) {
        packed[17 * b] = 126 + b % 5;
        for (u32 j = 1; j <= 16; ++j)
            packed[17 * b + j] = (b * 73 + j * 57 + (b >> 3)) & 255;
    }
    char tmp[] = "/tmp/rdna-mxfp4-XXXXXX";
    require(mkdtemp(tmp) != nullptr, "Cannot create fixture");
    auto path = std::filesystem::path(tmp) / "bank0.slab";
    std::ofstream(path, std::ios::binary).write(reinterpret_cast<char *>(packed.data()), bytes);
    rdna::IoUringBankReader reader;
    reader.open_banks(tmp, 1);
    std::filesystem::remove(path);
    std::filesystem::remove(tmp);
    reader.read_batch_sync({{0, 0, bytes, data.get()}});
    require(!std::memcmp(data.get(), packed.data(), bytes), "Invalid imported pages");
    Compute::ExpertPool pool;
    pool.fill(gpu.weights);
    pool[2] = bank;
    gpu.bind_buffers(48, gpu.weights, &pool, {gpu.weights});
    void *ptr;
    VK_CHECK(vkMapMemory(gpu.device, gpu.vectors.memory, 0, gpu.vectors.size, 0, &ptr));
    auto *v = static_cast<float *>(ptr);
    for (u32 batch : {1, 2, 4}) {
        auto file = std::filesystem::path(SHADER_DIR) / (batch == 2 ? "verify_routed.spv" : "nano_routed.spv");
        for (u32 side : {0, 1}) {
            u32 width = side ? 4096 : 768, rows = side ? 768 : 4096;
            u32 count = batch == 4 ? 3 : batch;
            auto pipeline = gpu.make_pipeline(file.c_str(), 39, side, 64, 64, batch);
            std::fill_n(v, 4 * stride, 0.f);
            v[0] = std::bit_cast<float>((bytes / 4096) * 8 + 2);
            v[1] = std::bit_cast<float>(8u);
            v[2] = std::bit_cast<float>(count);
            auto input = [&](u32 t) { return v + stride * t + src + side * (9 - t) * 4096; };
            for (u32 t = 0; t < count; ++t) {
                v[8 + t] = std::bit_cast<float>(10 * t + 9 - t);
                for (u32 j = 0; j < width; ++j)
                    input(t)[j] = int((j + t * 7) % 17) - 8;
            }
            auto cmd = gpu.begin();
            VkBufferCopy copy{0, bytes, bytes};
            vkCmdCopyBuffer(cmd, staging.handle, bank.handle, 1, &copy);
            Compute::barrier(cmd, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_ACCESS_TRANSFER_WRITE_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT);
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gpu.pipeline_layout, 0, 1, &gpu.set, 0,
                                    nullptr);
            vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
            const u32 args[12] = {dst, src, side * bytes / 2, 0, width, rows, 17};
            vkCmdPushConstants(cmd, gpu.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args);
            vkCmdDispatch(cmd, rows, 1, 1);
            Compute::barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                             VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
            VK_CHECK(vkEndCommandBuffer(cmd));
            gpu.run(cmd);
            vkDestroyPipeline(gpu.device, pipeline, nullptr);
            for (u32 t = 0; t < count; ++t)
                for (u32 row = 0; row < rows; ++row) {
                    auto q = packed.data() + side * bytes / 2 + row * (width / 32) * 17;
                    require(v[t * stride + dst + (9 - t) * rows + row] == dot(q, input(t), width), "MXFP4 mismatch");
                }
            std::printf("batch=%u side=%u exact=%u val_errors=%u non_finite=0\n", batch, side, count * rows,
                        gpu.errors.load());
        }
    }
    vkUnmapMemory(gpu.device, gpu.vectors.memory);
    gpu.release(bank);
    gpu.release(staging);
    return gpu.errors.load() ? 1 : 0;
}

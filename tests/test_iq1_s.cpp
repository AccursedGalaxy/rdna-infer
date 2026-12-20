#include "vk_compute.hpp"

// Nano down projection. Integer inputs and power-of-two scales keep every sum exact.
int main(int argc, char **argv) {
    require(argc == 2, "Expected the IQ1_S fixture directory");
    const std::filesystem::path dir(argv[1]);
    Compute gpu(false, true, true);
    constexpr u32 rows = 768, blocks = 16, stride = 256 << 10;
    constexpr u32 src = 1024, dst = 65536, bank_bytes = rows * blocks * 50;
    constexpr auto storage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    constexpr auto host = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    gpu.weights = gpu.allocate(2048 * 8, storage, host);
    gpu.vectors = gpu.allocate(2 * stride * 4, storage, host);
    auto bank = gpu.allocate(bank_bytes, storage, host);
    auto load = [&](Buffer b, const char *path) {
        void *ptr;
        VK_CHECK(vkMapMemory(gpu.device, b.memory, 0, b.size, 0, &ptr));
        read_file(dir / path, ptr, b.size);
        vkUnmapMemory(gpu.device, b.memory);
    };
    load(gpu.weights, "grid");
    load(bank, "blocks");
    std::array<float, 2 * rows> expected;
    read_file(dir / "expected", expected.data(), sizeof expected);
    Compute::ExpertPool pool;
    pool.fill(bank);
    gpu.bind_buffers(48, bank, &pool, {bank});
    void *ptr;
    VK_CHECK(vkMapMemory(gpu.device, gpu.vectors.memory, 0, gpu.vectors.size, 0, &ptr));
    auto *v = static_cast<float *>(ptr);
    constexpr const char *names[] = {"routed", "verify_routed", "prefill_moe", "nano_routed"};
    for (u32 pass = 0; pass < std::size(names); ++pass) {
        std::fill_n(v, 2 * stride, 0.f);
        const char *shader = names[pass];
        const auto path = std::filesystem::path(SHADER_DIR) / (std::string(shader) + ".spv");
        const u32 tile = pass == 1 ? 2 : 1;
        VkPipeline pipeline = gpu.make_pipeline(path.c_str(), 19, pass == 2 ? 7 : 1, pass >= 3 ? 64 : 32,
                                                pass == 1 ? 32 : 0, tile);
        v[1] = std::bit_cast<float>(8u);
        v[2] = std::bit_cast<float>(2u);
        for (u32 t = 0; t < 2; ++t) {
            u32 rank = pass == 0 ? 0 : 9 - t;
            v[8 + t] = std::bit_cast<float>(10 * t + rank);
            float *x = v + t * stride + src + rank * blocks * (pass >= 3 ? 256 : 65);
            if (pass >= 3) {
                for (u32 b = 0; b < blocks; ++b)
                    for (u32 j = 0; j < 256; ++j)
                        x[b * 256 + j] = int((j + b + t) % 17) - 8;
                continue;
            }
            for (u32 b = 0; b < blocks; ++b) {
                x[65 * b] = 1;
                for (u32 i = 0; i < 256; ++i)
                    reinterpret_cast<unsigned char *>(x + 65 * b + 1)[i] = (i + b + t) % 17 - 8;
            }
        }
        auto cmd = gpu.begin();
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, gpu.pipeline_layout, 0, 1, &gpu.set, 0, nullptr);
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline);
        const u32 args[12] = {dst, src, 0, 0, blocks * 256, rows, 50, 0, 4096, 0, 10, 0};
        vkCmdPushConstants(cmd, gpu.pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args);
        vkCmdDispatch(cmd, rows / (pass == 2 ? 128 : pass >= 3 ? 1 : 2), 1, 1);
        Compute::barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                         VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
        gpu.run(cmd);
        vkDestroyPipeline(gpu.device, pipeline, nullptr);
        for (u32 t = 0; t < (pass ? 2u : 1u); ++t) {
            auto *out = v + t * stride + dst + (pass ? (9 - t) * rows : 0);
            if (std::memcmp(out, expected.data() + t * rows, rows * sizeof(float))) {
                std::fprintf(stderr, "%s: IQ1_S projection mismatch on token %u\n", shader, t);
                return 1;
            }
        }
        std::printf("%s exact=%u val_errors=%u\n", shader, pass ? 2 * rows : rows, gpu.errors.load());
    }
    vkUnmapMemory(gpu.device, gpu.vectors.memory);
    gpu.release(bank);
    return gpu.errors.load() ? 1 : 0;
}

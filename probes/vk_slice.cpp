#include "vk_compute.hpp"
#include "diff.hpp"
#include <map>
#include <numeric>
#include <string>
#include <tuple>

namespace fs = std::filesystem;
constexpr u32 vocab = 248320;
constexpr auto coherent = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
using Args = std::array<u32, 20>;

struct Runner : Compute {
    fs::path fixtures;
    std::map<std::tuple<std::string,u32,u32>, VkPipeline> kernels;
    float* data;
    VkCommandBuffer cmd{};
    bool exact = true;

    void* map(Buffer buf) {
        void* p;
        VK_CHECK(vkMapMemory(device, buf.memory, 0, buf.size, 0, &p));
        return p;
    }

    Runner(const fs::path& dir, const fs::path& slab, u32 extra = 0, void* kv = nullptr)
        : fixtures(dir) {
        const auto local = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT | coherent;
        weights = allocate(fs::file_size(slab) + extra, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                           VK_BUFFER_USAGE_TRANSFER_DST_BIT, local);
        read_file(slab, map(weights), fs::file_size(slab));
        vkUnmapMemory(device, weights.memory);
        vectors = allocate(16 << 20, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, local);
        data = static_cast<float*>(map(vectors));
        if (kv)
            history = allocate(16384, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, coherent, kv);
        bind_buffers(sizeof(Args), history);
    }

    Buffer history{};
    ~Runner() {
        for (auto& entry : kernels)
            vkDestroyPipeline(device, entry.second, nullptr);
        vkUnmapMemory(device, vectors.memory);
        if (history.handle) release(history);
    }

    VkPipeline kernel(const std::string& name, u32 op, u32 mode) {
        auto& pipeline = kernels[{name, op, mode}];
        if (!pipeline) {
            std::fprintf(stderr, "kernel %s %u %u\n", name.c_str(), op, mode);
            auto path = fs::path(SHADER_DIR) / (name + ".spv");
            pipeline = make_pipeline(path.c_str(), op, mode, 64);
        }
        return pipeline;
    }

    void dispatch(const std::string& name, u32 op, Args args, u32 rows, u32 mode = 0) {
        if (!cmd) {
            cmd = begin();
            vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_layout, 0, 1, &set, 0, nullptr);
        }
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, kernel(name, op, mode));
        vkCmdPushConstants(cmd, pipeline_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof args, args.data());
        const u32 groups = rows > 65535 ? 4 : 1;
        require(rows && rows % groups == 0 && rows/groups <= 65535, "Invalid dispatch");
        vkCmdDispatch(cmd, rows/groups, groups, 1);
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_READ_BIT | VK_ACCESS_SHADER_WRITE_BIT);
    }

    void submit() {
        barrier(cmd, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, VK_ACCESS_SHADER_WRITE_BIT,
                VK_PIPELINE_STAGE_HOST_BIT, VK_ACCESS_HOST_READ_BIT);
        VK_CHECK(vkEndCommandBuffer(cmd));
        run(cmd);
        vkFreeCommandBuffers(device, pool, 1, &cmd);
        cmd = VK_NULL_HANDLE;
    }

    void compare(u32 layer, const std::string& key, const float* ref, u32 at, u32 n) {
        Diff diff;
        for (u32 i = 0; i < n; ++i) diff.add(ref[i], data[at+i]);
        exact &= diff.report(layer, key.c_str());
    }

    void projection() {
        std::vector<float> logits(vocab);
        read_file(fixtures/"result_norm.bin", data, input_size*4);
        read_file(fixtures/"logits.bin", logits.data(), vocab*4);
        dispatch("projection", 0, {input_size,0,0,0,input_size}, vocab);
        submit();
        compare(40, "logits", logits.data(), input_size, vocab);
        auto top = [](const float* x) {
            std::vector<u32> ids(vocab);
            std::iota(ids.begin(), ids.end(), 0);
            std::partial_sort(ids.begin(), ids.begin()+5, ids.end(), [x](u32 i, u32 j) {
                return x[i] == x[j] ? i < j : x[i] > x[j];
            });
            ids.resize(5);
            return ids;
        };
        auto ref = top(logits.data()), test = top(data+input_size);
        for (u32 i = 0; i < 5; ++i)
            std::printf("rank=%u reference=%u actual=%u\n", i+1, ref[i], test[i]);
        std::printf("top1=%d top5_ordered=%d\n", ref.front()==test.front(), ref==test);
    }
};

int main(int argc, char** argv) {
    require(argc == 4, "Usage: vk_slice projection slab_dir fixture_dir");
    fs::path root(argv[2]);
    require(std::string(argv[1]) == "projection" && fs::file_size(root/"output.slab") == 417177600,
            "Expected Q6_K output projection");
    Runner runner(argv[3], root/"output.slab");
    runner.projection();
    return runner.exact ? 0 : 1;
}

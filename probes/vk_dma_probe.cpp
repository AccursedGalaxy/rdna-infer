#include <vulkan/vulkan.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include <algorithm>
#include <numeric>

#define VK_CHECK(x) do { VkResult r = (x); if (r != VK_SUCCESS) { fprintf(stderr, "VK err %d at line %d\n", r, __LINE__); exit(1); } } while (0)

static uint32_t find_mem(const VkPhysicalDeviceMemoryProperties& mp, uint32_t bits, VkMemoryPropertyFlags req, VkMemoryPropertyFlags forbid = 0) {
    for (uint32_t i = 0; i < mp.memoryTypeCount; ++i) {
        if ((bits & (1u << i)) && (mp.memoryTypes[i].propertyFlags & req) == req && (mp.memoryTypes[i].propertyFlags & forbid) == 0)
            return i;
    }
    return UINT32_MAX;
}

int main() {
    if (!std::getenv("SAFE_GPU_RUN_ACTIVE")) {
        std::fprintf(stderr, "Run via scripts/safe_gpu_run.sh. See docs/AGENT_SETUP.md\n");
        return 1;
    }
    VkApplicationInfo app{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    VkInstance inst;
    VK_CHECK(vkCreateInstance(&ici, nullptr, &inst));

    uint32_t ndev = 0;
    vkEnumeratePhysicalDevices(inst, &ndev, nullptr);
    std::vector<VkPhysicalDevice> devs(ndev);
    vkEnumeratePhysicalDevices(inst, &ndev, devs.data());
    VkPhysicalDevice phys = VK_NULL_HANDLE;
    VkPhysicalDeviceProperties props{};
    for (auto d : devs) {
        vkGetPhysicalDeviceProperties(d, &props);
        if (props.vendorID == 0x1002) { phys = d; break; }
    }
    if (!phys) { fprintf(stderr, "No AMD GPU found\n"); return 1; }
    printf("Device: %s\n", props.deviceName);

    uint32_t nqf = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, nullptr);
    std::vector<VkQueueFamilyProperties> qfp(nqf);
    vkGetPhysicalDeviceQueueFamilyProperties(phys, &nqf, qfp.data());
    uint32_t compute_fam = UINT32_MAX;
    for (uint32_t i = 0; i < nqf; ++i) {
        printf("QF %u: count=%u flags=0x%x\n", i, qfp[i].queueCount, qfp[i].queueFlags);
        if ((qfp[i].queueFlags & VK_QUEUE_COMPUTE_BIT) && !(qfp[i].queueFlags & VK_QUEUE_GRAPHICS_BIT) && qfp[i].queueCount >= 2)
            compute_fam = i;
    }
    if (compute_fam == UINT32_MAX) compute_fam = 0;
    printf("Using compute/transfer QF %u\n", compute_fam);

    float prios[2] = {1.0f, 1.0f};
    VkDeviceQueueCreateInfo dqci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    dqci.queueFamilyIndex = compute_fam;
    dqci.queueCount = (qfp[compute_fam].queueCount >= 2) ? 2 : 1;
    dqci.pQueuePriorities = prios;

    const char* exts[] = { VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME };
    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &dqci;
    dci.enabledExtensionCount = 1;
    dci.ppEnabledExtensionNames = exts;
    VkDevice dev;
    VK_CHECK(vkCreateDevice(phys, &dci, nullptr, &dev));

    VkQueue q0, q1;
    vkGetDeviceQueue(dev, compute_fam, 0, &q0);
    vkGetDeviceQueue(dev, compute_fam, dqci.queueCount > 1 ? 1 : 0, &q1);

    auto pfnGetHostMemProps = (PFN_vkGetMemoryHostPointerPropertiesEXT)vkGetDeviceProcAddr(dev, "vkGetMemoryHostPointerPropertiesEXT");

    VkPhysicalDeviceMemoryProperties mp;
    vkGetPhysicalDeviceMemoryProperties(phys, &mp);

    const VkDeviceSize MAX_SZ = 136ull * 1024 * 1024; // 136 MiB

    // 1. Device-local destination buffer (VRAM)
    VkBuffer dst_buf;
    VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
    bci.size = MAX_SZ;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &dst_buf));
    VkMemoryRequirements mr;
    vkGetBufferMemoryRequirements(dev, dst_buf, &mr);
    uint32_t vram_idx = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    if (vram_idx == UINT32_MAX) vram_idx = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT);
    VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = vram_idx;
    VkDeviceMemory dst_mem;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &dst_mem));
    VK_CHECK(vkBindBufferMemory(dev, dst_buf, dst_mem, 0));

    // 2. Host-visible GTT staging buffer
    VkBuffer stg_buf;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &stg_buf));
    vkGetBufferMemoryRequirements(dev, stg_buf, &mr);
    uint32_t host_idx = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT | VK_MEMORY_PROPERTY_HOST_CACHED_BIT);
    if (host_idx == UINT32_MAX) host_idx = find_mem(mp, mr.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT);
    mai.allocationSize = mr.size;
    mai.memoryTypeIndex = host_idx;
    VkDeviceMemory stg_mem;
    VK_CHECK(vkAllocateMemory(dev, &mai, nullptr, &stg_mem));
    VK_CHECK(vkBindBufferMemory(dev, stg_buf, stg_mem, 0));
    void* mapped = nullptr;
    VK_CHECK(vkMapMemory(dev, stg_mem, 0, MAX_SZ, 0, &mapped));
    memset(mapped, 0x5a, MAX_SZ);

    // 3. VK_EXT_external_memory_host imported RAM buffer (zero-copy!)
    void* ext_ptr = nullptr;
    if (posix_memalign(&ext_ptr, 4096, MAX_SZ) != 0) { fprintf(stderr, "memalign fail\n"); return 1; }
    memset(ext_ptr, 0x3c, MAX_SZ);
    VkExternalMemoryBufferCreateInfo embci{VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO};
    embci.handleTypes = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    VkBuffer ext_buf;
    bci.pNext = &embci;
    bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT;
    VK_CHECK(vkCreateBuffer(dev, &bci, nullptr, &ext_buf));
    vkGetBufferMemoryRequirements(dev, ext_buf, &mr);
    VkMemoryHostPointerPropertiesEXT hp{VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT};
    VK_CHECK(pfnGetHostMemProps(dev, VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT, ext_ptr, &hp));
    uint32_t ext_idx = find_mem(mp, mr.memoryTypeBits & hp.memoryTypeBits, VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT);
    VkImportMemoryHostPointerInfoEXT imp{VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT};
    imp.handleType = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
    imp.pHostPointer = ext_ptr;
    VkMemoryAllocateInfo emai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
    emai.pNext = &imp;
    emai.allocationSize = MAX_SZ;
    emai.memoryTypeIndex = ext_idx;
    VkDeviceMemory ext_mem;
    VK_CHECK(vkAllocateMemory(dev, &emai, nullptr, &ext_mem));
    VK_CHECK(vkBindBufferMemory(dev, ext_buf, ext_mem, 0));
    printf("Imported 136 MiB host RAM via VK_EXT_external_memory_host (memType=%u)\n", ext_idx);

    VkCommandPool pool;
    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.queueFamilyIndex = compute_fam;
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    VK_CHECK(vkCreateCommandPool(dev, &cpci, nullptr, &pool));
    VkCommandBuffer cmd;
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = pool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1;
    VK_CHECK(vkAllocateCommandBuffers(dev, &cbai, &cmd));
    VkFence fence;
    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VK_CHECK(vkCreateFence(dev, &fci, nullptr, &fence));

    auto bench_copy = [&](const char* label, VkBuffer src, VkDeviceSize sz, int chunks) {
        const int WARM = 3, ITERS = 15;
        std::vector<double> ms;
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        std::vector<VkBufferCopy> regions(chunks);
        VkDeviceSize csz = sz / chunks;
        for (int c = 0; c < chunks; ++c) {
            regions[c] = { c * csz, c * csz, csz };
        }
        for (int it = 0; it < WARM + ITERS; ++it) {
            vkResetCommandBuffer(cmd, 0);
            vkBeginCommandBuffer(cmd, &bi);
            vkCmdCopyBuffer(cmd, src, dst_buf, chunks, regions.data());
            vkEndCommandBuffer(cmd);
            vkResetFences(dev, 1, &fence);
            VkSubmitInfo si{VK_STRUCTURE_TYPE_SUBMIT_INFO};
            si.commandBufferCount = 1;
            si.pCommandBuffers = &cmd;
            auto t0 = std::chrono::steady_clock::now();
            VK_CHECK(vkQueueSubmit(q1, 1, &si, fence));
            VK_CHECK(vkWaitForFences(dev, 1, &fence, VK_TRUE, UINT64_MAX));
            auto t1 = std::chrono::steady_clock::now();
            if (it >= WARM) ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        }
        std::sort(ms.begin(), ms.end());
        double med = ms[ms.size() / 2];
        double gbs = (double(sz) / 1e9) / (med / 1e3);
        printf("%-18s | %6.2f MiB (%2d chunks) | med = %6.3f ms | %5.2f GB/s\n",
               label, double(sz) / (1024.0 * 1024.0), chunks, med, gbs);
    };

    printf("\n--- Host -> VRAM DMA micro-benchmark (Swift expert miss sizes) ---\n");
    for (auto [mib, chunks] : std::vector<std::pair<double,int>>{{1.0, 1}, {4.0, 4}, {8.0, 8}, {32.0, 32}, {75.0, 64}, {130.0, 104}}) {
        VkDeviceSize sz = (VkDeviceSize(mib * 1024 * 1024) / (chunks * 4096)) * (chunks * 4096);
        if (sz == 0) sz = chunks * 4096;
        bench_copy("GTT staging", stg_buf, sz, chunks);
        bench_copy("ext_mem_host", ext_buf, sz, chunks);
    }

    vkDeviceWaitIdle(dev);
    vkDestroyFence(dev, fence, nullptr);
    vkDestroyCommandPool(dev, pool, nullptr);
    vkDestroyBuffer(dev, ext_buf, nullptr);
    vkFreeMemory(dev, ext_mem, nullptr);
    free(ext_ptr);
    vkUnmapMemory(dev, stg_mem);
    vkDestroyBuffer(dev, stg_buf, nullptr);
    vkFreeMemory(dev, stg_mem, nullptr);
    vkDestroyBuffer(dev, dst_buf, nullptr);
    vkFreeMemory(dev, dst_mem, nullptr);
    vkDestroyDevice(dev, nullptr);
    vkDestroyInstance(inst, nullptr);
    return 0;
}

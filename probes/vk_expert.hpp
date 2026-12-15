#pragma once

#include "expert.hpp"
#include <atomic>
#include <vulkan/vulkan.h>

#define VK_CHECK(call) do { VkResult result = (call); if (result != VK_SUCCESS) { \
    std::fprintf(stderr, "%s failed (%d)\n", #call, result); std::exit(1); } } while (0)

struct Jobs {
    u32 gate[8], resident[8], output_base;
    std::array<float, 8> weights;
};
static_assert(sizeof(Jobs) == 100);

struct Buffer {
    VkBuffer handle;
    VkDeviceMemory memory;
    VkDeviceSize size;
};

struct Gpu {
    VkInstance instance;
    VkDebugUtilsMessengerEXT messenger;
    VkPhysicalDevice physical{};
    VkDevice device;
    VkQueue compute, transfer;
    float timestamp_ns;
    VkCommandPool pool;
    VkDescriptorSetLayout layout;
    VkDescriptorPool descriptors;
    VkDescriptorSet set;
    VkPipelineLayout pipeline_layout;
    VkPipeline pipeline[5]{};
    Buffer host, weights, vectors, readback;
    VkCommandBuffer download;
    const Output* mapped;
    std::atomic_uint errors{0};

    static VKAPI_ATTR VkBool32 VKAPI_CALL debug(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
            VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
        if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
            ++static_cast<Gpu*>(user)->errors;
        std::fprintf(stderr, "%s\n", data->pMessage);
        return VK_FALSE;
    }

    void init() {
        require(std::getenv("SAFE_GPU_RUN_ACTIVE"), "Use scripts/safe_gpu_run.sh");
        VkApplicationInfo app{};
        app.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO;
        app.apiVersion = VK_API_VERSION_1_3;
        const char* validation = "VK_LAYER_KHRONOS_validation";
        const char* utils = VK_EXT_DEBUG_UTILS_EXTENSION_NAME;
        VkDebugUtilsMessengerCreateInfoEXT monitor{};
        monitor.sType = VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT;
        monitor.messageSeverity = VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT |
                                  VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT;
        monitor.messageType = VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                              VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        monitor.pfnUserCallback = debug;
        monitor.pUserData = this;
        VkInstanceCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO;
        ci.pNext = &monitor;
        ci.pApplicationInfo = &app;
        ci.enabledLayerCount = ci.enabledExtensionCount = 1;
        ci.ppEnabledLayerNames = &validation;
        ci.ppEnabledExtensionNames = &utils;
        VK_CHECK(vkCreateInstance(&ci, nullptr, &instance));
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        require(create, "Missing debug utils");
        VK_CHECK(create(instance, &monitor, nullptr, &messenger));

        u32 count = 0;
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, nullptr));
        std::vector<VkPhysicalDevice> devices(count);
        VK_CHECK(vkEnumeratePhysicalDevices(instance, &count, devices.data()));
        VkPhysicalDeviceDriverProperties driver{};
        driver.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_DRIVER_PROPERTIES;
        VkPhysicalDeviceExternalMemoryHostPropertiesEXT host_props{};
        host_props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT;
        host_props.pNext = &driver;
        VkPhysicalDeviceVulkan13Properties limits{};
        limits.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
        limits.pNext = &host_props;
        VkPhysicalDeviceSubgroupProperties subgroup{};
        subgroup.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES;
        subgroup.pNext = &limits;
        VkPhysicalDeviceProperties2 props{};
        props.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
        props.pNext = &subgroup;
        for (auto gpu : devices) {
            vkGetPhysicalDeviceProperties2(gpu, &props);
            if (props.properties.vendorID == 0x1002 && driver.driverID == VK_DRIVER_ID_MESA_RADV) {
                physical = gpu;
                break;
            }
        }
        require(physical, "No AMD RADV device");
        std::printf("device=%s driver=%s host_alignment=%llu\n", props.properties.deviceName,
                    driver.driverInfo, (unsigned long long)host_props.minImportedHostPointerAlignment);
        require(props.properties.apiVersion >= VK_API_VERSION_1_3 &&
                host_props.minImportedHostPointerAlignment && host_props.minImportedHostPointerAlignment <= 4096 &&
                limits.minSubgroupSize <= 32 && limits.maxSubgroupSize >= 32 &&
                (limits.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT), "Need Wave32 and 4 KiB import");
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        require(count > 1 && families[1].queueCount >= 2 &&
                (families[1].queueFlags & VK_QUEUE_COMPUTE_BIT), "Need two QF 1 compute queues");
        require(families[1].timestampValidBits == 64, "Need 64-bit queue timestamps");
        timestamp_ns = props.properties.limits.timestampPeriod;

        float priorities[] = {1, 1};
        VkDeviceQueueCreateInfo queues{};
        queues.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO;
        queues.queueFamilyIndex = 1;
        queues.queueCount = 2;
        queues.pQueuePriorities = priorities;
        VkPhysicalDeviceVulkan13Features features13{};
        features13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
        features13.subgroupSizeControl = VK_TRUE;
        features13.synchronization2 = VK_TRUE;
        features13.shaderIntegerDotProduct = VK_TRUE;
        VkPhysicalDeviceVulkan12Features features12{};
        features12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
        features12.timelineSemaphore = VK_TRUE;
        features12.pNext = &features13;
        VkPhysicalDeviceFeatures features{};
        features.shaderFloat64 = VK_TRUE;
        const char* ext = VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME;
        VkDeviceCreateInfo dc{};
        dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dc.pNext = &features12;
        dc.pEnabledFeatures = &features;
        dc.queueCreateInfoCount = 1;
        dc.pQueueCreateInfos = &queues;
        dc.enabledExtensionCount = 1;
        dc.ppEnabledExtensionNames = &ext;
        VK_CHECK(vkCreateDevice(physical, &dc, nullptr, &device));
        vkGetDeviceQueue(device, 1, 0, &compute);
        vkGetDeviceQueue(device, 1, 1, &transfer);
        VkCommandPoolCreateInfo pc{};
        pc.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pc.queueFamilyIndex = 1;
        VK_CHECK(vkCreateCommandPool(device, &pc, nullptr, &pool));
    }

    Buffer allocate(VkDeviceSize size, VkBufferUsageFlags usage, VkMemoryPropertyFlags flags,
                    void* source = nullptr) {
        constexpr auto type = VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT;
        VkExternalMemoryBufferCreateInfo external{};
        external.sType = VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO;
        external.handleTypes = type;
        VkBufferCreateInfo bc{};
        bc.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
        bc.pNext = source ? &external : nullptr;
        bc.size = size;
        bc.usage = usage;
        Buffer buf{};
        buf.size = size;
        VK_CHECK(vkCreateBuffer(device, &bc, nullptr, &buf.handle));
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(device, buf.handle, &req);

        VkImportMemoryHostPointerInfoEXT import{};
        import.sType = VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT;
        import.handleType = type;
        import.pHostPointer = source;
        if (source) {
            require(req.size == size, "Import size mismatch");
            auto query = reinterpret_cast<PFN_vkGetMemoryHostPointerPropertiesEXT>(
                vkGetDeviceProcAddr(device, "vkGetMemoryHostPointerPropertiesEXT"));
            VkMemoryHostPointerPropertiesEXT hp{};
            hp.sType = VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT;
            VK_CHECK(query(device, type, source, &hp));
            req.memoryTypeBits &= hp.memoryTypeBits;
        }
        VkPhysicalDeviceMemoryProperties mem;
        vkGetPhysicalDeviceMemoryProperties(physical, &mem);
        VkMemoryAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO;
        ai.pNext = source ? &import : nullptr;
        ai.allocationSize = req.size;
        u32& i = ai.memoryTypeIndex;
        while (i < mem.memoryTypeCount && (!(req.memoryTypeBits & (1u << i)) ||
               (mem.memoryTypes[i].propertyFlags & flags) != flags))
            ++i;
        require(i < mem.memoryTypeCount, "No compatible memory type");
        VK_CHECK(vkAllocateMemory(device, &ai, nullptr, &buf.memory));
        VK_CHECK(vkBindBufferMemory(device, buf.handle, buf.memory, 0));
        return buf;
    }

    VkCommandBuffer begin() {
        VkCommandBufferAllocateInfo ai{};
        ai.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
        ai.commandPool = pool;
        ai.commandBufferCount = 1;
        VkCommandBuffer cmd;
        VK_CHECK(vkAllocateCommandBuffers(device, &ai, &cmd));
        VkCommandBufferBeginInfo bi{};
        bi.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
        VK_CHECK(vkBeginCommandBuffer(cmd, &bi));
        return cmd;
    }

    static void barrier(VkCommandBuffer cmd, VkPipelineStageFlags src, VkAccessFlags writes,
                        VkPipelineStageFlags dst, VkAccessFlags reads) {
        VkMemoryBarrier memory{};
        memory.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER;
        memory.srcAccessMask = writes;
        memory.dstAccessMask = reads;
        vkCmdPipelineBarrier(cmd, src, dst, 0, 1, &memory, 0, nullptr, 0, nullptr);
    }

    void run(VkCommandBuffer cmd) {
        VkSubmitInfo submit{};
        submit.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
        submit.commandBufferCount = 1;
        submit.pCommandBuffers = &cmd;
        VK_CHECK(vkQueueSubmit(compute, 1, &submit, VK_NULL_HANDLE));
        VK_CHECK(vkQueueWaitIdle(compute));
    }

    void pipelines(const Header& h, bool routed) {
        VkDescriptorSetLayoutBinding bindings[2]{};
        for (u32 i = 0; i < 2; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        VkDescriptorSetLayoutCreateInfo lc{};
        lc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lc.bindingCount = 2;
        lc.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &lc, nullptr, &layout));
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 2};
        VkDescriptorPoolCreateInfo pc{};
        pc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
        pc.maxSets = pc.poolSizeCount = 1;
        pc.pPoolSizes = &size;
        VK_CHECK(vkCreateDescriptorPool(device, &pc, nullptr, &descriptors));
        VkDescriptorSetAllocateInfo alloc{};
        alloc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
        alloc.descriptorPool = descriptors;
        alloc.descriptorSetCount = 1;
        alloc.pSetLayouts = &layout;
        VK_CHECK(vkAllocateDescriptorSets(device, &alloc, &set));
        VkDescriptorBufferInfo info[] = {{weights.handle, 0, weights.size}, {vectors.handle, 0, vectors.size}};
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.descriptorCount = 2;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = info;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(Jobs)};
        VkPipelineLayoutCreateInfo pl{};
        pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl.setLayoutCount = pl.pushConstantRangeCount = 1;
        pl.pSetLayouts = &layout;
        pl.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(device, &pl, nullptr, &pipeline_layout));

        auto bytes = std::filesystem::file_size(EXPERT_SPV);
        std::vector<u32> code(bytes / 4);
        require(bytes % 4 == 0, "Invalid SPIR-V size");
        read_file(EXPERT_SPV, code.data(), bytes);
        VkShaderModuleCreateInfo mc{};
        mc.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mc.codeSize = bytes;
        mc.pCode = code.data();
        VkShaderModule module;
        VK_CHECK(vkCreateShaderModule(device, &mc, nullptr, &module));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{};
        wave.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        wave.requiredSubgroupSize = 32;
        VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}};
        const u32 passes = !routed ? 2 : h.plane[0].type == 16 ? 5 : 3;
        for (u32 pass = 0; pass < passes; ++pass) {
            u32 constants[] = {h.plane[pass == 1 ? 2 : 0].type, pass};
            VkSpecializationInfo spec{2, entries, sizeof constants, constants};
            VkComputePipelineCreateInfo ci{};
            ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
            ci.layout = pipeline_layout;
            ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
            ci.stage.pNext = &wave;
            ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
            ci.stage.module = module;
            ci.stage.pName = "main";
            ci.stage.pSpecializationInfo = &spec;
            VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &pipeline[pass]));
        }
        vkDestroyShaderModule(device, module, nullptr);
    }

    Gpu(const Slab& slab, const std::array<float, input_size>& input, u32 layers, bool routed = false) {
        require(!routed || layers == 1, "Routed probe expects one layer");
        init();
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
        vkDestroyCommandPool(device, pool, nullptr);
        for (auto p : pipeline)
            vkDestroyPipeline(device, p, nullptr);
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        vkDestroyDescriptorPool(device, descriptors, nullptr);
        vkDestroyDescriptorSetLayout(device, layout, nullptr);
        vkUnmapMemory(device, readback.memory);
        for (auto buf : {host, weights, vectors, readback}) {
            vkDestroyBuffer(device, buf.handle, nullptr);
            vkFreeMemory(device, buf.memory, nullptr);
        }
        vkDestroyDevice(device, nullptr);
        auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        destroy(instance, messenger, nullptr);
        vkDestroyInstance(instance, nullptr);
        std::printf("val_errors=%u\n", errors.load());
        require(!errors, "Validation failed");
    }
};

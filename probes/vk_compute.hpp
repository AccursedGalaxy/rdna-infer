#pragma once

#include "expert.hpp"
#include <atomic>
#include <vulkan/vulkan.h>

#define VK_CHECK(call) do { VkResult result = (call); if (result != VK_SUCCESS) { \
    std::fprintf(stderr, "%s failed (%d)\n", #call, result); std::exit(1); } } while (0)

struct Buffer {
    VkBuffer handle;
    VkDeviceMemory memory;
    VkDeviceSize size;
};

struct Compute {
    VkInstance instance;
    VkDebugUtilsMessengerEXT messenger;
    VkPhysicalDevice physical{};
    VkDevice device;
    VkQueue compute, transfer;
    float timestamp_ns;
    VkCommandPool pool;
    VkDescriptorSetLayout layout{};
    VkDescriptorPool descriptors{};
    VkDescriptorSet set;
    VkPipelineLayout pipeline_layout{};
    Buffer weights{}, vectors{};
    std::atomic_uint errors{0};
    bool persistent, memory_budget = false;

    static VKAPI_ATTR VkBool32 VKAPI_CALL debug(VkDebugUtilsMessageSeverityFlagBitsEXT severity,
            VkDebugUtilsMessageTypeFlagsEXT, const VkDebugUtilsMessengerCallbackDataEXT* data, void* user) {
        if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
            ++static_cast<Compute*>(user)->errors;
        std::fprintf(stderr, "%s\n", data->pMessage);
        return VK_FALSE;
    }

    explicit Compute(bool timed = false, bool prompt = false, bool session = false) : persistent(session) {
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
        if (timed) {
            require(session || (!std::getenv("RADV_DEBUG") && !std::getenv("VK_INSTANCE_LAYERS")),
                    "Remove diagnostics only for validated timing runs");
            ci.enabledLayerCount = 0;
        }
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
        if (!session) std::printf("device=%s driver=%s host_alignment=%llu\n", props.properties.deviceName,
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
        features12.shaderFloat16 = VK_TRUE;
        features12.pNext = &features13;
        VkPhysicalDeviceFeatures features{};
        features.shaderFloat64 = VK_TRUE;
        features.shaderStorageBufferArrayDynamicIndexing = VK_TRUE;
        const char* ext[] = {VK_EXT_EXTERNAL_MEMORY_HOST_EXTENSION_NAME,
                             VK_VALVE_SHADER_MIXED_FLOAT_DOT_PRODUCT_EXTENSION_NAME,
                             VK_EXT_MEMORY_BUDGET_EXTENSION_NAME};
        if (session && prompt) {
            VK_CHECK(vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,nullptr));
            std::vector<VkExtensionProperties> extensions(count);
            VK_CHECK(vkEnumerateDeviceExtensionProperties(physical,nullptr,&count,extensions.data()));
            for (const auto& e : extensions)
                if (!std::strcmp(e.extensionName,ext[2])) memory_budget = true;
        }
        VkPhysicalDeviceShaderMixedFloatDotProductFeaturesVALVE dot{};
        dot.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_MIXED_FLOAT_DOT_PRODUCT_FEATURES_VALVE;
        dot.shaderMixedFloatDotProductFloat16AccFloat32 = VK_TRUE;
        if (prompt) features13.pNext = &dot;
        VkDeviceCreateInfo dc{};
        dc.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO;
        dc.pNext = &features12;
        dc.pEnabledFeatures = &features;
        dc.queueCreateInfoCount = 1;
        dc.pQueueCreateInfos = &queues;
        dc.enabledExtensionCount = prompt ? 2 + memory_budget : 1;
        dc.ppEnabledExtensionNames = ext;
        VK_CHECK(vkCreateDevice(physical, &dc, nullptr, &device));
        vkGetDeviceQueue(device, 1, 0, &compute);
        vkGetDeviceQueue(device, 1, 1, &transfer);
        VkCommandPoolCreateInfo pc{};
        pc.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pc.queueFamilyIndex = 1;
        pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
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

    using ExpertPool = std::array<Buffer,8>;
    void bind_buffers(u32 push_bytes, Buffer history = {}, const ExpertPool* experts = nullptr,
                      const std::vector<Buffer>& banks = {}) {
        require(banks.empty()==(experts==nullptr),"Expected paired expert cache and host banks");
        const u32 count = experts ? 5 : history.handle ? 3 : 2;
        VkDescriptorSetLayoutBinding bindings[5]{};
        for (u32 i = 0; i < count; ++i)
            bindings[i] = {i, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr};
        if (experts) bindings[3].descriptorCount = experts->size();
        if (experts) bindings[4].descriptorCount = 42;
        const u32 total = experts ? 3 + experts->size() + 42 : count;
        VkDescriptorSetLayoutCreateInfo lc{};
        lc.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
        lc.bindingCount = count;
        lc.pBindings = bindings;
        VK_CHECK(vkCreateDescriptorSetLayout(device, &lc, nullptr, &layout));
        VkDescriptorPoolSize size{VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, total};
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
        VkDescriptorBufferInfo info[53] = {{weights.handle, 0, weights.size}, {vectors.handle, 0, vectors.size},
                                         {history.handle, 0, history.size}};
        if (experts)
            for (size_t i=0; i<experts->size(); ++i)
                info[3+i] = {(*experts)[i].handle,0,(*experts)[i].size};
        // Shorter runs still need valid descriptors for every bank.
        for (u32 i=0; i<bindings[4].descriptorCount; ++i) {
            const auto& bank = banks[i%banks.size()];
            info[11+i] = {bank.handle,0,bank.size};
        }
        VkWriteDescriptorSet write{};
        write.sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        write.dstSet = set;
        write.descriptorCount = total;
        write.descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        write.pBufferInfo = info;
        vkUpdateDescriptorSets(device, 1, &write, 0, nullptr);

        VkPushConstantRange range{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_bytes};
        VkPipelineLayoutCreateInfo pl{};
        pl.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
        pl.setLayoutCount = pl.pushConstantRangeCount = 1;
        pl.pSetLayouts = &layout;
        pl.pPushConstantRanges = &range;
        VK_CHECK(vkCreatePipelineLayout(device, &pl, nullptr, &pipeline_layout));
    }

    VkPipeline make_pipeline(const char* path, u32 format, u32 pass, u32 width = 32, u32 columns = 0,
                             u32 batch = 1) {
        auto bytes = std::filesystem::file_size(path);
        std::vector<u32> code(bytes / 4);
        require(bytes % 4 == 0, "Invalid SPIR-V size");
        read_file(path, code.data(), bytes);
        VkShaderModuleCreateInfo mc{};
        mc.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
        mc.codeSize = bytes;
        mc.pCode = code.data();
        VkShaderModule module;
        VK_CHECK(vkCreateShaderModule(device, &mc, nullptr, &module));
        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo wave{};
        wave.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
        wave.requiredSubgroupSize = width;
        VkSpecializationMapEntry entries[] = {{0, 0, 4}, {1, 4, 4}, {2, 8, 4}, {3, 12, 4}};
        u32 constants[] = {format, pass, columns, batch};
        VkPipeline result_pipeline;
        VkSpecializationInfo spec{batch>1 ? 4u : columns ? 3u : 2u, entries, sizeof constants, constants};
        VkComputePipelineCreateInfo ci{};
        ci.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
        ci.layout = pipeline_layout;
        ci.stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
        ci.stage.pNext = &wave;
        ci.stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        ci.stage.module = module;
        ci.stage.pName = "main";
        ci.stage.pSpecializationInfo = &spec;
        VK_CHECK(vkCreateComputePipelines(device, VK_NULL_HANDLE, 1, &ci, nullptr, &result_pipeline));
        vkDestroyShaderModule(device, module, nullptr);
        return result_pipeline;
    }

    void release(Buffer buf) {
        vkDestroyBuffer(device, buf.handle, nullptr);
        vkFreeMemory(device, buf.memory, nullptr);
    }

    ~Compute() {
        vkDestroyCommandPool(device, pool, nullptr);
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        vkDestroyDescriptorPool(device, descriptors, nullptr);
        vkDestroyDescriptorSetLayout(device, layout, nullptr);
        release(weights);
        release(vectors);
        vkDestroyDevice(device, nullptr);
        auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
        destroy(instance, messenger, nullptr);
        vkDestroyInstance(instance, nullptr);
        if (!persistent) std::printf("val_errors=%u\n", errors.load());
        require(!errors, "Validation failed");
    }
};

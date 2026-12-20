#pragma once

#include "expert.hpp"
#include <atomic>
#include <exception>
#include <string>
#include <vulkan/vulkan.h>

#define VK_CHECK(call) do { VkResult result = (call); if (result != VK_SUCCESS) { \
    std::fprintf(stderr, "%s failed (%d)\n", #call, result); std::exit(1); } } while (0)

struct Buffer {
    VkBuffer handle;
    VkDeviceMemory memory;
    VkDeviceSize size;
};

struct Compute {
    VkInstance instance{};
    VkDebugUtilsMessengerEXT messenger{};
    VkPhysicalDevice physical{};
    VkDevice device{};
    VkQueue compute, transfer;
    float timestamp_ns;
    VkCommandPool pool{};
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
        require(std::getenv("SAFE_GPU_RUN_ACTIVE"),
                "Run via ./scripts/safe_gpu_run.sh --timeout 300 --max-junction 95 --cooldown 3 -- <command>. "
                "See docs/AGENT_SETUP.md and GPU support Issue #1 https://github.com/AccursedGalaxy/rdna-infer/issues/1");
        try {
            initialize(timed, prompt);
        } catch (const std::exception& e) {
            shutdown();
            throw std::runtime_error(std::string("Vulkan startup failed. ") + e.what() +
                "\nRequires an AMD GPU with Mesa RADV and Vulkan 1.3. Check vulkaninfo --summary and "
                "VK_DRIVER_FILES. See GPU support Issue #1 https://github.com/AccursedGalaxy/rdna-infer/issues/1");
        }
    }

    static void startup_check(VkResult result, const char* operation) {
        if (result == VK_SUCCESS) return;
        const char* reason = "Vulkan error";
        switch (result) {
        case VK_ERROR_LAYER_NOT_PRESENT: reason = "Install VK_LAYER_KHRONOS_validation for --validate"; break;
        case VK_ERROR_INCOMPATIBLE_DRIVER: reason = "No compatible Vulkan driver found"; break;
        case VK_ERROR_INITIALIZATION_FAILED: reason = "Driver initialization failed"; break;
        case VK_ERROR_EXTENSION_NOT_PRESENT: reason = "Required Vulkan extension missing. Check the loader and Mesa"; break;
        case VK_ERROR_FEATURE_NOT_PRESENT: reason = "Missing required GPU features. Check Mesa and GPU support"; break;
        default: break;
        }
        throw std::runtime_error(std::string(operation) + " (" + std::to_string(result) + "). " + reason);
    }

    void initialize(bool timed, bool prompt) {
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
            require(persistent || (!std::getenv("RADV_DEBUG") && !std::getenv("VK_INSTANCE_LAYERS")),
                    "Remove diagnostics only for validated timing runs");
            ci.enabledLayerCount = 0;
        }
        ci.ppEnabledLayerNames = &validation;
        ci.ppEnabledExtensionNames = &utils;
        VkInstance new_instance;
        startup_check(vkCreateInstance(&ci, nullptr, &new_instance), "vkCreateInstance");
        instance = new_instance;
        auto create = reinterpret_cast<PFN_vkCreateDebugUtilsMessengerEXT>(
            vkGetInstanceProcAddr(instance, "vkCreateDebugUtilsMessengerEXT"));
        require(create, "Missing debug utils");
        VkDebugUtilsMessengerEXT new_messenger;
        startup_check(create(instance, &monitor, nullptr, &new_messenger), "vkCreateDebugUtilsMessengerEXT");
        messenger = new_messenger;

        u32 count = 0;
        startup_check(vkEnumeratePhysicalDevices(instance, &count, nullptr), "vkEnumeratePhysicalDevices");
        require(count, "The Vulkan loader found no devices");
        std::vector<VkPhysicalDevice> devices(count);
        startup_check(vkEnumeratePhysicalDevices(instance, &count, devices.data()), "vkEnumeratePhysicalDevices");
        devices.resize(count);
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
        std::string detected;
        for (auto gpu : devices) {
            vkGetPhysicalDeviceProperties2(gpu, &props);
            if (!detected.empty()) detected += ", ";
            detected += props.properties.deviceName;
            if (props.properties.vendorID == 0x1002 && driver.driverID == VK_DRIVER_ID_MESA_RADV) {
                physical = gpu;
                break;
            }
        }
        if (!physical) throw std::runtime_error("No AMD RADV device. Detected " + detected);
        if (!persistent) std::printf("device=%s driver=%s host_alignment=%llu\n", props.properties.deviceName,
                    driver.driverInfo, (unsigned long long)host_props.minImportedHostPointerAlignment);
        if (props.properties.apiVersion < VK_API_VERSION_1_3)
            throw std::runtime_error(std::string(props.properties.deviceName) + " reports Vulkan " +
                std::to_string(VK_API_VERSION_MAJOR(props.properties.apiVersion)) + "." +
                std::to_string(VK_API_VERSION_MINOR(props.properties.apiVersion)) + ". Update Mesa");
        require(host_props.minImportedHostPointerAlignment && host_props.minImportedHostPointerAlignment <= 4096,
                "Need VK_EXT_external_memory_host with 4 KiB host imports");
        require(limits.minSubgroupSize <= 32 && limits.maxSubgroupSize >= (persistent ? 64u : 32u) &&
                (limits.requiredSubgroupSizeStages & VK_SHADER_STAGE_COMPUTE_BIT) &&
                (subgroup.supportedOperations & VK_SUBGROUP_FEATURE_SHUFFLE_BIT),
                persistent ? "Need Wave32 and Wave64 compute with subgroup shuffle" : "Need Wave32 with subgroup shuffle");
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, nullptr);
        std::vector<VkQueueFamilyProperties> families(count);
        vkGetPhysicalDeviceQueueFamilyProperties(physical, &count, families.data());
        require(count > 1 && families[1].queueCount >= 2 &&
                (families[1].queueFlags & VK_QUEUE_COMPUTE_BIT), "Need two compute queues in queue family 1");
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
        if (prompt) {
            startup_check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, nullptr),
                          "vkEnumerateDeviceExtensionProperties");
            std::vector<VkExtensionProperties> extensions(count);
            startup_check(vkEnumerateDeviceExtensionProperties(physical, nullptr, &count, extensions.data()),
                          "vkEnumerateDeviceExtensionProperties");
            auto supports = [&](const char* name) {
                return std::any_of(extensions.begin(), extensions.end(),
                    [&](const auto& e) { return !std::strcmp(e.extensionName, name); });
            };
            if (!supports(ext[1]))
                throw std::runtime_error(std::string(driver.driverInfo) + " lacks " + ext[1] + ". Update Mesa");
            memory_budget = persistent && supports(ext[2]);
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
        VkDevice new_device;
        startup_check(vkCreateDevice(physical, &dc, nullptr, &new_device), "vkCreateDevice");
        device = new_device;
        vkGetDeviceQueue(device, 1, 0, &compute);
        vkGetDeviceQueue(device, 1, 1, &transfer);
        VkCommandPoolCreateInfo pc{};
        pc.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
        pc.queueFamilyIndex = 1;
        pc.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
        VkCommandPool new_pool;
        startup_check(vkCreateCommandPool(device, &pc, nullptr, &new_pool), "vkCreateCommandPool");
        pool = new_pool;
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

    VkCommandBuffer begin() const {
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

    void run(VkCommandBuffer cmd) const {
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
        if (experts) bindings[4].descriptorCount = 64;
        const u32 total = experts ? 3 + experts->size() + 64 : count;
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
        VkDescriptorBufferInfo info[75] = {{weights.handle, 0, weights.size}, {vectors.handle, 0, vectors.size},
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

    void shutdown() {
        if (device) {
            vkDestroyCommandPool(device, pool, nullptr);
            vkDestroyDevice(device, nullptr);
        }
        if (messenger) {
            auto destroy = reinterpret_cast<PFN_vkDestroyDebugUtilsMessengerEXT>(
                vkGetInstanceProcAddr(instance, "vkDestroyDebugUtilsMessengerEXT"));
            destroy(instance, messenger, nullptr);
        }
        if (instance) vkDestroyInstance(instance, nullptr);
    }

    ~Compute() {
        vkDestroyPipelineLayout(device, pipeline_layout, nullptr);
        vkDestroyDescriptorPool(device, descriptors, nullptr);
        vkDestroyDescriptorSetLayout(device, layout, nullptr);
        release(weights);
        release(vectors);
        shutdown();
        if (!persistent) std::printf("val_errors=%u\n", errors.load());
        if (errors && !std::uncaught_exceptions()) {
            std::fprintf(stderr, "Vulkan validation failed\n");
            std::exit(1);
        }
    }
};

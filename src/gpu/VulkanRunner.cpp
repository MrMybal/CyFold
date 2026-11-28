#include "cyfold/gpu/VulkanRunner.h"

#include <volk.h>

#include <algorithm>
#include <array>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <string>
#include <vector>

namespace cyfold::gpu {

namespace {

struct BufferAlloc {
    VkBuffer buffer = VK_NULL_HANDLE;
    VkDeviceMemory memory = VK_NULL_HANDLE;
    VkDeviceSize size = 0u;
    void* mapped = nullptr;
};

bool hasLayer(const std::vector<VkLayerProperties>& layers, const char* name) noexcept {
    for (const auto& l : layers) {
        if (std::strcmp(l.layerName, name) == 0) {
            return true;
        }
    }
    return false;
}

bool hasExtension(const std::vector<VkExtensionProperties>& exts, const char* name) noexcept {
    for (const auto& e : exts) {
        if (std::strcmp(e.extensionName, name) == 0) {
            return true;
        }
    }
    return false;
}

Result<std::vector<uint32_t>> readSpvFile(const std::filesystem::path& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return Status::error(ErrorCode::IoError, "Failed to open SPIR-V file: " + path.string());
    }
    const std::streamsize byteSize = ifs.tellg();
    if (byteSize <= 0 || (byteSize % 4) != 0) {
        return Status::error(ErrorCode::CorruptedStream, "Invalid SPIR-V file size: " + path.string());
    }
    ifs.seekg(0, std::ios::beg);
    std::vector<uint32_t> words(static_cast<size_t>(byteSize) / 4u);
    if (!ifs.read(reinterpret_cast<char*>(words.data()), byteSize)) {
        return Status::error(ErrorCode::IoError, "Failed to read SPIR-V file: " + path.string());
    }
    return words;
}

} // namespace

struct VulkanRunner::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    uint32_t computeQueueFamily = 0u;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;

    std::array<VkPipeline, 4> pipelines{};
    VkPhysicalDeviceProperties deviceProps{};
    VkPhysicalDeviceMemoryProperties memProps{};

    bool initialized = false;
    bool validationActive = false;
    std::mutex logMutex;
    uint32_t validationErrors = 0u;
    std::vector<std::string> validationMsgs;

    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT severity,
        VkDebugUtilsMessageTypeFlagsEXT type,
        const VkDebugUtilsMessengerCallbackDataEXT* callbackData,
        void* userData) {
        auto* self = static_cast<Impl*>(userData);
        if (self == nullptr || callbackData == nullptr || callbackData->pMessage == nullptr) {
            return VK_FALSE;
        }
        const bool isValidation =
            (type & (VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                     VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)) != 0;
        if (!isValidation) {
            return VK_FALSE;
        }
        std::lock_guard<std::mutex> lock(self->logMutex);
        if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) != 0) {
            ++self->validationErrors;
            self->validationMsgs.emplace_back(std::string("[ERROR] ") + callbackData->pMessage);
        } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
            self->validationMsgs.emplace_back(std::string("[WARN] ") + callbackData->pMessage);
        }
        return VK_FALSE;
    }

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required, VkMemoryPropertyFlags preferred = 0u) const noexcept {
        if (preferred != 0u) {
            for (uint32_t i = 0u; i < memProps.memoryTypeCount; ++i) {
                if ((typeBits & (1u << i)) != 0u &&
                    (memProps.memoryTypes[i].propertyFlags & (required | preferred)) == (required | preferred)) {
                    return i;
                }
            }
        }
        for (uint32_t i = 0u; i < memProps.memoryTypeCount; ++i) {
            if ((typeBits & (1u << i)) != 0u &&
                (memProps.memoryTypes[i].propertyFlags & required) == required) {
                return i;
            }
        }
        return UINT32_MAX;
    }

    Status createBuffer(
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags memFlags,
        bool mapMemory,
        BufferAlloc& out) {
        out = {};
        out.size = std::max<VkDeviceSize>(16u, size);

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = out.size;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        if (vkCreateBuffer(device, &bci, nullptr, &out.buffer) != VK_SUCCESS) {
            return Status::error(ErrorCode::GpuError, "vkCreateBuffer failed");
        }

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out.buffer, &req);
        const uint32_t memType = findMemoryType(req.memoryTypeBits, memFlags);
        if (memType == UINT32_MAX) {
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            return Status::error(ErrorCode::GpuError, "Failed to find suitable Vulkan memory type");
        }

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = memType;
        if (vkAllocateMemory(device, &mai, nullptr, &out.memory) != VK_SUCCESS) {
            vkDestroyBuffer(device, out.buffer, nullptr);
            out.buffer = VK_NULL_HANDLE;
            return Status::error(ErrorCode::GpuError, "vkAllocateMemory failed");
        }

        if (vkBindBufferMemory(device, out.buffer, out.memory, 0u) != VK_SUCCESS) {
            destroyBuffer(out);
            return Status::error(ErrorCode::GpuError, "vkBindBufferMemory failed");
        }

        if (mapMemory) {
            if (vkMapMemory(device, out.memory, 0u, out.size, 0u, &out.mapped) != VK_SUCCESS) {
                destroyBuffer(out);
                return Status::error(ErrorCode::GpuError, "vkMapMemory failed");
            }
        }
        return Status::ok();
    }

    void destroyBuffer(BufferAlloc& b) noexcept {
        if (b.mapped != nullptr && b.memory != VK_NULL_HANDLE) {
            vkUnmapMemory(device, b.memory);
            b.mapped = nullptr;
        }
        if (b.buffer != VK_NULL_HANDLE) {
            vkDestroyBuffer(device, b.buffer, nullptr);
            b.buffer = VK_NULL_HANDLE;
        }
        if (b.memory != VK_NULL_HANDLE) {
            vkFreeMemory(device, b.memory, nullptr);
            b.memory = VK_NULL_HANDLE;
        }
        b.size = 0u;
    }

    Status createComputePipeline(
        const std::filesystem::path& spvPath,
        const char* entryName,
        VkPipeline& outPipeline) {
        auto codeRes = readSpvFile(spvPath);
        if (!codeRes.isOk()) {
            return codeRes.status();
        }
        const auto& code = codeRes.value();

        VkShaderModuleCreateInfo smci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO};
        smci.codeSize = code.size() * sizeof(uint32_t);
        smci.pCode = code.data();

        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(device, &smci, nullptr, &mod) != VK_SUCCESS) {
            return Status::error(ErrorCode::GpuError, "vkCreateShaderModule failed for " + spvPath.string());
        }

        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod;
        stage.pName = entryName;

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = stage;
        cpci.layout = pipelineLayout;

        const VkResult res = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &outPipeline);
        vkDestroyShaderModule(device, mod, nullptr);
        if (res != VK_SUCCESS) {
            return Status::error(ErrorCode::GpuError, "vkCreateComputePipelines failed for " + spvPath.string());
        }
        return Status::ok();
    }
};

VulkanRunner::VulkanRunner() : impl_(new Impl()) {}

VulkanRunner::~VulkanRunner() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

Status VulkanRunner::initialize(const VulkanRunnerConfig& config) {
    shutdown();

    if (volkInitialize() != VK_SUCCESS) {
        return Status::error(ErrorCode::GpuError, "volkInitialize failed (Vulkan loader unavailable)");
    }

    uint32_t layerCount = 0u;
    vkEnumerateInstanceLayerProperties(&layerCount, nullptr);
    std::vector<VkLayerProperties> availableLayers(layerCount);
    if (layerCount > 0u) {
        vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data());
    }

    uint32_t extCount = 0u;
    vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr);
    std::vector<VkExtensionProperties> availableExts(extCount);
    if (extCount > 0u) {
        vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availableExts.data());
    }

    std::vector<const char*> enabledLayers;
    std::vector<const char*> enabledExts;

    if (config.enableValidation) {
        if (hasLayer(availableLayers, "VK_LAYER_KHRONOS_validation")) {
            enabledLayers.push_back("VK_LAYER_KHRONOS_validation");
            impl_->validationActive = true;
        } else if (config.requireValidation) {
            return Status::error(ErrorCode::GpuError, "VK_LAYER_KHRONOS_validation required but not installed");
        }
    }

    const bool hasDebugUtils = hasExtension(availableExts, VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    if (impl_->validationActive && hasDebugUtils) {
        enabledExts.push_back(VK_EXT_DEBUG_UTILS_EXTENSION_NAME);
    }

    VkApplicationInfo appInfo{VK_STRUCTURE_TYPE_APPLICATION_INFO};
    appInfo.pApplicationName = "CyFoldVulkanRunner";
    appInfo.applicationVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.pEngineName = "CyFold";
    appInfo.engineVersion = VK_MAKE_VERSION(0, 1, 0);
    appInfo.apiVersion = VK_API_VERSION_1_3;

    VkInstanceCreateInfo ici{VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &appInfo;
    ici.enabledLayerCount = static_cast<uint32_t>(enabledLayers.size());
    ici.ppEnabledLayerNames = enabledLayers.empty() ? nullptr : enabledLayers.data();
    ici.enabledExtensionCount = static_cast<uint32_t>(enabledExts.size());
    ici.ppEnabledExtensionNames = enabledExts.empty() ? nullptr : enabledExts.data();

    VkDebugUtilsMessengerCreateInfoEXT dbgInfo{VK_STRUCTURE_TYPE_DEBUG_UTILS_MESSENGER_CREATE_INFO_EXT};
    if (impl_->validationActive && hasDebugUtils) {
        dbgInfo.messageSeverity =
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT;
        dbgInfo.messageType =
            VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
            VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT;
        dbgInfo.pfnUserCallback = &Impl::debugCallback;
        dbgInfo.pUserData = impl_;
        ici.pNext = &dbgInfo;
    }

    if (vkCreateInstance(&ici, nullptr, &impl_->instance) != VK_SUCCESS) {
        return Status::error(ErrorCode::GpuError, "vkCreateInstance (Vulkan 1.3) failed");
    }
    volkLoadInstance(impl_->instance);

    if (impl_->validationActive && hasDebugUtils && vkCreateDebugUtilsMessengerEXT != nullptr) {
        vkCreateDebugUtilsMessengerEXT(impl_->instance, &dbgInfo, nullptr, &impl_->debugMessenger);
    }

    uint32_t pdCount = 0u;
    vkEnumeratePhysicalDevices(impl_->instance, &pdCount, nullptr);
    if (pdCount == 0u) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "No Vulkan physical devices found");
    }
    std::vector<VkPhysicalDevice> pds(pdCount);
    vkEnumeratePhysicalDevices(impl_->instance, &pdCount, pds.data());

    // Prefer discrete Vulkan 1.3+ GPU with compute queue
    int bestScore = -1;
    for (VkPhysicalDevice pd : pds) {
        VkPhysicalDeviceProperties props{};
        vkGetPhysicalDeviceProperties(pd, &props);
        if (props.apiVersion < VK_API_VERSION_1_3) {
            continue;
        }
        uint32_t qfCount = 0u;
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, nullptr);
        std::vector<VkQueueFamilyProperties> qfs(qfCount);
        vkGetPhysicalDeviceQueueFamilyProperties(pd, &qfCount, qfs.data());

        uint32_t foundQf = UINT32_MAX;
        for (uint32_t qi = 0u; qi < qfCount; ++qi) {
            if ((qfs[qi].queueFlags & VK_QUEUE_COMPUTE_BIT) != 0u) {
                foundQf = qi;
                break;
            }
        }
        if (foundQf == UINT32_MAX) {
            continue;
        }

        int score = (props.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU) ? 100 : 10;
        if (score > bestScore) {
            bestScore = score;
            impl_->physicalDevice = pd;
            impl_->computeQueueFamily = foundQf;
            impl_->deviceProps = props;
        }
    }

    if (impl_->physicalDevice == VK_NULL_HANDLE) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "No Vulkan 1.3 compute-capable GPU found");
    }

    vkGetPhysicalDeviceMemoryProperties(impl_->physicalDevice, &impl_->memProps);

    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = impl_->computeQueueFamily;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &queuePriority;

    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    feat13.synchronization2 = VK_TRUE;

    VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    feat12.scalarBlockLayout = VK_TRUE;
    feat12.pNext = &feat13;

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &feat12;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;

    if (vkCreateDevice(impl_->physicalDevice, &dci, nullptr, &impl_->device) != VK_SUCCESS) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "vkCreateDevice failed");
    }
    volkLoadDevice(impl_->device);
    vkGetDeviceQueue(impl_->device, impl_->computeQueueFamily, 0u, &impl_->computeQueue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = impl_->computeQueueFamily;
    if (vkCreateCommandPool(impl_->device, &cpci, nullptr, &impl_->commandPool) != VK_SUCCESS) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "vkCreateCommandPool failed");
    }

    // Descriptor set layout: 4 storage buffers (gCompressed, gOutput, gScratch, gErrorFlags)
    VkDescriptorSetLayoutBinding bindings[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        bindings[i].binding = i;
        bindings[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        bindings[i].descriptorCount = 1u;
        bindings[i].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    }

    VkDescriptorSetLayoutCreateInfo dslci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO};
    dslci.bindingCount = 4u;
    dslci.pBindings = bindings;
    if (vkCreateDescriptorSetLayout(impl_->device, &dslci, nullptr, &impl_->descriptorSetLayout) != VK_SUCCESS) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "vkCreateDescriptorSetLayout failed");
    }

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 16u;

    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 4u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &poolSize;
    if (vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->descriptorPool) != VK_SUCCESS) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "vkCreateDescriptorPool failed");
    }

    VkPushConstantRange pcRange{};
    pcRange.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pcRange.offset = 0u;
    pcRange.size = sizeof(gpu::DispatchDesc);

    VkPipelineLayoutCreateInfo plci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO};
    plci.setLayoutCount = 1u;
    plci.pSetLayouts = &impl_->descriptorSetLayout;
    plci.pushConstantRangeCount = 1u;
    plci.pPushConstantRanges = &pcRange;
    if (vkCreatePipelineLayout(impl_->device, &plci, nullptr, &impl_->pipelineLayout) != VK_SUCCESS) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "vkCreatePipelineLayout failed");
    }

    VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
    qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
    qpci.queryCount = 2u;
    if (vkCreateQueryPool(impl_->device, &qpci, nullptr, &impl_->queryPool) != VK_SUCCESS) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "vkCreateQueryPool failed");
    }

    const std::filesystem::path spvDir(config.shaderSpvDir);
    struct ShaderSpec {
        GpuDecodeShader id;
        const char* file;
        const char* entry;
    };
    const ShaderSpec specs[4] = {
        {GpuDecodeShader::DecodeFast, "DecodeFast.cs.spv", "csDecodeFast"},
        {GpuDecodeShader::DecodeRans32, "DecodeRans32.cs.spv", "csDecodeRans32"},
        {GpuDecodeShader::DecodeStructured, "DecodeStructured.cs.spv", "csDecodeStructured"},
        {GpuDecodeShader::DecodeTexture, "DecodeTexture.cs.spv", "csDecodeTexture"},
    };

    for (const auto& s : specs) {
        Status st = impl_->createComputePipeline(
            spvDir / s.file, s.entry, impl_->pipelines[static_cast<size_t>(s.id)]);
        if (!st.isOk()) {
            shutdown();
            return st;
        }
    }

    impl_->initialized = true;
    return Status::ok();
}

void VulkanRunner::shutdown() noexcept {
    if (impl_ == nullptr) {
        return;
    }
    if (impl_->device != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(impl_->device);
        for (VkPipeline& p : impl_->pipelines) {
            if (p != VK_NULL_HANDLE) {
                vkDestroyPipeline(impl_->device, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        }
        if (impl_->queryPool != VK_NULL_HANDLE) {
            vkDestroyQueryPool(impl_->device, impl_->queryPool, nullptr);
            impl_->queryPool = VK_NULL_HANDLE;
        }
        if (impl_->pipelineLayout != VK_NULL_HANDLE) {
            vkDestroyPipelineLayout(impl_->device, impl_->pipelineLayout, nullptr);
            impl_->pipelineLayout = VK_NULL_HANDLE;
        }
        if (impl_->descriptorPool != VK_NULL_HANDLE) {
            vkDestroyDescriptorPool(impl_->device, impl_->descriptorPool, nullptr);
            impl_->descriptorPool = VK_NULL_HANDLE;
        }
        if (impl_->descriptorSetLayout != VK_NULL_HANDLE) {
            vkDestroyDescriptorSetLayout(impl_->device, impl_->descriptorSetLayout, nullptr);
            impl_->descriptorSetLayout = VK_NULL_HANDLE;
        }
        if (impl_->commandPool != VK_NULL_HANDLE) {
            vkDestroyCommandPool(impl_->device, impl_->commandPool, nullptr);
            impl_->commandPool = VK_NULL_HANDLE;
        }
        vkDestroyDevice(impl_->device, nullptr);
        impl_->device = VK_NULL_HANDLE;
    }
    if (impl_->debugMessenger != VK_NULL_HANDLE && vkDestroyDebugUtilsMessengerEXT != nullptr) {
        vkDestroyDebugUtilsMessengerEXT(impl_->instance, impl_->debugMessenger, nullptr);
        impl_->debugMessenger = VK_NULL_HANDLE;
    }
    if (impl_->instance != VK_NULL_HANDLE) {
        vkDestroyInstance(impl_->instance, nullptr);
        impl_->instance = VK_NULL_HANDLE;
    }
    impl_->initialized = false;
}

bool VulkanRunner::isInitialized() const noexcept {
    return impl_ != nullptr && impl_->initialized;
}

bool VulkanRunner::validationLayersActive() const noexcept {
    return impl_ != nullptr && impl_->validationActive;
}

uint32_t VulkanRunner::validationErrorCount() const noexcept {
    if (impl_ == nullptr) return 0u;
    std::lock_guard<std::mutex> lock(impl_->logMutex);
    return impl_->validationErrors;
}

std::string VulkanRunner::deviceName() const {
    if (impl_ == nullptr || !impl_->initialized) return "";
    return std::string(impl_->deviceProps.deviceName);
}

std::vector<std::string> VulkanRunner::validationMessages() const {
    if (impl_ == nullptr) return {};
    std::lock_guard<std::mutex> lock(impl_->logMutex);
    return impl_->validationMsgs;
}

Status VulkanRunner::decompressFrame(
    std::span<const uint8_t> compressedFrame,
    std::vector<uint8_t>& outDecoded,
    GpuDecodeStats* outStats,
    const DecodeLimits& limits) {
    if (!isInitialized()) {
        return Status::error(ErrorCode::GpuError, "VulkanRunner is not initialized");
    }

    auto planRes = buildGpuDispatchPlan(compressedFrame, limits);
    if (!planRes.isOk()) {
        return planRes.status();
    }
    const GpuDispatchPlan& plan = planRes.value();

    outDecoded.resize(static_cast<size_t>(plan.exactUncompressedBytes));
    if (plan.exactUncompressedBytes == 0ULL || plan.groupCountX == 0u) {
        if (outStats != nullptr) {
            outStats->shader = plan.shader;
            outStats->blockCount = 0u;
            outStats->gpuKernelMs = 0.0;
            outStats->gpuThroughputGBps = 0.0;
        }
        return Status::ok();
    }

    // Create staging (host-visible coherent) + device-local VRAM buffers for accurate GPU kernel timing.
    BufferAlloc stageIn{}, stageOut{}, stageErr{};
    BufferAlloc devIn{}, devOut{}, devScratch{}, devErr{};

    auto cleanupBuffers = [&]() {
        impl_->destroyBuffer(stageIn);
        impl_->destroyBuffer(stageOut);
        impl_->destroyBuffer(stageErr);
        impl_->destroyBuffer(devIn);
        impl_->destroyBuffer(devOut);
        impl_->destroyBuffer(devScratch);
        impl_->destroyBuffer(devErr);
    };

    const VkMemoryPropertyFlags hostFlags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags devFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    Status st = impl_->createBuffer(plan.requiredInputBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostFlags, true, stageIn);
    if (!st.isOk()) { cleanupBuffers(); return st; }
    st = impl_->createBuffer(plan.requiredOutputBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostFlags, true, stageOut);
    if (!st.isOk()) { cleanupBuffers(); return st; }
    st = impl_->createBuffer(plan.requiredErrorFlagBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostFlags, true, stageErr);
    if (!st.isOk()) { cleanupBuffers(); return st; }

    st = impl_->createBuffer(
        plan.requiredInputBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        devFlags, false, devIn);
    if (!st.isOk()) { cleanupBuffers(); return st; }
    st = impl_->createBuffer(
        plan.requiredOutputBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        devFlags, false, devOut);
    if (!st.isOk()) { cleanupBuffers(); return st; }
    st = impl_->createBuffer(
        plan.requiredScratchBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        devFlags, false, devScratch);
    if (!st.isOk()) { cleanupBuffers(); return st; }
    st = impl_->createBuffer(
        plan.requiredErrorFlagBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        devFlags, false, devErr);
    if (!st.isOk()) { cleanupBuffers(); return st; }

    // Upload compressed frame bytes into staging input
    std::memset(stageIn.mapped, 0, static_cast<size_t>(stageIn.size));
    std::memcpy(stageIn.mapped, compressedFrame.data(), compressedFrame.size());

    // Allocate descriptor set
    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = impl_->descriptorPool;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts = &impl_->descriptorSetLayout;
    VkDescriptorSet descSet = VK_NULL_HANDLE;
    if (vkAllocateDescriptorSets(impl_->device, &dsai, &descSet) != VK_SUCCESS) {
        cleanupBuffers();
        return Status::error(ErrorCode::GpuError, "vkAllocateDescriptorSets failed");
    }

    VkDescriptorBufferInfo bufInfos[4] = {
        {devIn.buffer, 0u, devIn.size},
        {devOut.buffer, 0u, devOut.size},
        {devScratch.buffer, 0u, devScratch.size},
        {devErr.buffer, 0u, devErr.size},
    };
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = descSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(impl_->device, 4u, writes, 0u, nullptr);

    // Record command buffer
    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = impl_->commandPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(impl_->device, &cbai, &cmd) != VK_SUCCESS) {
        vkFreeDescriptorSets(impl_->device, impl_->descriptorPool, 1u, &descSet);
        cleanupBuffers();
        return Status::error(ErrorCode::GpuError, "vkAllocateCommandBuffers failed");
    }

    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &cbbi);

    vkCmdResetQueryPool(cmd, impl_->queryPool, 0u, 2u);

    VkBufferCopy uploadCopy{0u, 0u, devIn.size};
    vkCmdCopyBuffer(cmd, stageIn.buffer, devIn.buffer, 1u, &uploadCopy);
    vkCmdFillBuffer(cmd, devErr.buffer, 0u, devErr.size, 0u);
    vkCmdFillBuffer(cmd, devOut.buffer, 0u, devOut.size, 0u);

    VkMemoryBarrier2 toCompute{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    toCompute.srcStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    toCompute.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
    toCompute.dstStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toCompute.dstAccessMask = VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT;

    VkDependencyInfo dep1{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep1.memoryBarrierCount = 1u;
    dep1.pMemoryBarriers = &toCompute;
    vkCmdPipelineBarrier2(cmd, &dep1);

    VkPipeline pipe = impl_->pipelines[static_cast<size_t>(plan.shader)];
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout, 0u, 1u, &descSet, 0u, nullptr);
    vkCmdPushConstants(
        cmd, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
        0u, sizeof(gpu::DispatchDesc), &plan.pushConstants);

    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, impl_->queryPool, 0u);
    vkCmdDispatch(cmd, plan.groupCountX, plan.groupCountY, plan.groupCountZ);
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, impl_->queryPool, 1u);

    VkMemoryBarrier2 toTransfer{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    toTransfer.srcStageMask = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
    toTransfer.srcAccessMask = VK_ACCESS_2_SHADER_WRITE_BIT;
    toTransfer.dstStageMask = VK_PIPELINE_STAGE_2_TRANSFER_BIT;
    toTransfer.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;

    VkDependencyInfo dep2{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep2.memoryBarrierCount = 1u;
    dep2.pMemoryBarriers = &toTransfer;
    vkCmdPipelineBarrier2(cmd, &dep2);

    VkBufferCopy outCopy{0u, 0u, devOut.size};
    vkCmdCopyBuffer(cmd, devOut.buffer, stageOut.buffer, 1u, &outCopy);
    VkBufferCopy errCopy{0u, 0u, devErr.size};
    vkCmdCopyBuffer(cmd, devErr.buffer, stageErr.buffer, 1u, &errCopy);

    vkEndCommandBuffer(cmd);

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    VkFence fence = VK_NULL_HANDLE;
    vkCreateFence(impl_->device, &fci, nullptr, &fence);

    VkCommandBufferSubmitInfo cbSubmit{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbSubmit.commandBuffer = cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1u;
    submit.pCommandBufferInfos = &cbSubmit;

    const VkResult subRes = vkQueueSubmit2(impl_->computeQueue, 1u, &submit, fence);
    if (subRes == VK_SUCCESS) {
        vkWaitForFences(impl_->device, 1u, &fence, VK_TRUE, UINT64_MAX);
    }

    vkDestroyFence(impl_->device, fence, nullptr);
    vkFreeCommandBuffers(impl_->device, impl_->commandPool, 1u, &cmd);
    vkFreeDescriptorSets(impl_->device, impl_->descriptorPool, 1u, &descSet);

    if (subRes != VK_SUCCESS) {
        cleanupBuffers();
        return Status::error(ErrorCode::GpuError, "vkQueueSubmit2 failed");
    }

    // Check GPU block error flags
    const auto* errs = static_cast<const uint32_t*>(stageErr.mapped);
    for (uint32_t bi = 0u; bi < plan.groupCountX; ++bi) {
        if (errs[bi] != 0u) {
            const uint32_t code = errs[bi];
            cleanupBuffers();
            return Status::error(
                ErrorCode::CorruptedStream,
                "GPU shader reported decode error " + std::to_string(code) +
                    " on block " + std::to_string(bi));
        }
    }

    std::memcpy(outDecoded.data(), stageOut.mapped, static_cast<size_t>(plan.exactUncompressedBytes));

    if (outStats != nullptr) {
        uint64_t timestamps[2] = {0ULL, 0ULL};
        const VkResult qRes = vkGetQueryPoolResults(
            impl_->device, impl_->queryPool, 0u, 2u,
            sizeof(timestamps), timestamps, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        outStats->shader = plan.shader;
        outStats->blockCount = plan.groupCountX;
        if (qRes == VK_SUCCESS && timestamps[1] > timestamps[0]) {
            const double ns = static_cast<double>(timestamps[1] - timestamps[0]) *
                              static_cast<double>(impl_->deviceProps.limits.timestampPeriod);
            outStats->gpuKernelMs = ns * 1e-6;
            const double sec = ns * 1e-9;
            outStats->gpuThroughputGBps =
                (sec > 0.0) ? (static_cast<double>(plan.exactUncompressedBytes) / (sec * 1e9)) : 0.0;
        } else {
            outStats->gpuKernelMs = 0.0;
            outStats->gpuThroughputGBps = 0.0;
        }
    }

    cleanupBuffers();
    return Status::ok();
}

} // namespace cyfold::gpu

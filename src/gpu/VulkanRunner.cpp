#include "core/Trace.h"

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

#include "cyfold/codec/FrameCodec.h"
#include "cyfold/core/Hash.h"
#include "cyfold/core/Types.h"

namespace cyfold::gpu {

namespace {

// Largest groupshared footprint of the decode shaders: the classic rANS shaders need
// (1024 + 256 + 4096 + 3 * 32 + 1) * 4 = 21892 B; the parallel-layout shaders (ParallelLzEngine.slang)
// need their pool (four rANS tables of 1632 words, which also holds the LZ records and resolve entries
// of either workgroup size) plus a few scalars = 26684 B. Both fit the 32 KiB Vulkan 1.3 minimum.
constexpr uint32_t kRequiredSharedMemoryBytesClassic = (1024u + 256u + 4096u + 3u * 32u + 1u) * 4u;
constexpr uint32_t kRequiredSharedMemoryBytesParallel = (4u * 1632u + 32u + 96u + 1u + 2u + 2u + 1u + 4u + 5u) * 4u;
constexpr uint32_t kRequiredSharedMemoryBytes =
    kRequiredSharedMemoryBytesClassic > kRequiredSharedMemoryBytesParallel ? kRequiredSharedMemoryBytesClassic
                                                                : kRequiredSharedMemoryBytesParallel;
constexpr uint64_t kDefaultScratchBytesPerDispatch = 256ULL * 1024ULL * 1024ULL;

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

std::string vkResultText(VkResult r) {
    switch (r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        default: return "VkResult(" + std::to_string(static_cast<int>(r)) + ")";
    }
}

Status vkError(const char* what, VkResult r) {
    CYFOLD_TRACE_LOG(Error, "CyFold.Vulkan", what);
    return Status::error(ErrorCode::GpuError, std::string(what) + " failed: " + vkResultText(r));
}

Result<std::vector<uint32_t>> readSpvFile(const std::filesystem::path& path) {
    CYFOLD_TRACE_SCOPE("CyFold.Vulkan.ReadShader");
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

std::string gpuBlockErrorText(uint32_t code) {
    if (code == kGpuErrorFlagNotDecoded) {
        return "block was not decoded by any dispatch";
    }
    return "GPU shader reported decode error " + std::to_string(code);
}

} // namespace

struct VulkanRunner::Impl {
    VkInstance instance = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debugMessenger = VK_NULL_HANDLE;
    VkPhysicalDevice physicalDevice = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
    VkQueue computeQueue = VK_NULL_HANDLE;
    uint32_t computeQueueFamily = 0u;
    uint32_t timestampValidBits = 0u;

    VkCommandPool commandPool = VK_NULL_HANDLE;
    VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
    VkDescriptorSetLayout descriptorSetLayout = VK_NULL_HANDLE;
    VkPipelineLayout pipelineLayout = VK_NULL_HANDLE;
    VkQueryPool queryPool = VK_NULL_HANDLE;

    std::array<VkPipeline, kGpuDecodeShaderCount> pipelines{};
    std::array<VkPipeline, kGpuDecodeShaderCount> pipelines256{}; // 256-thread parallel-layout variants
    uint32_t parallelWorkgroupSize = 0u;
    uint32_t subgroupSize = 0u;
    VkPhysicalDeviceProperties deviceProps{};
    VkPhysicalDeviceMemoryProperties memProps{};
    VkDeviceSize maxMemoryAllocationSize = 0u;

    GpuPlanOptions planOptions{};
    uint64_t fenceTimeoutNs = 30'000'000'000ULL;
    uint32_t benchmarkRepeats = 1u;

    bool initialized = false;
    bool validationActive = false;
    bool robustBufferAccess = false;
    bool lost = false;
    mutable std::mutex logMutex;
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
            CYFOLD_TRACE_LOG(Error, "CyFold.Vulkan.Validation", callbackData->pMessage);
            ++self->validationErrors;
            self->validationMsgs.emplace_back(std::string("[ERROR] ") + callbackData->pMessage);
        } else if ((severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) != 0) {
            CYFOLD_TRACE_LOG(Warning, "CyFold.Vulkan.Validation", callbackData->pMessage);
            self->validationMsgs.emplace_back(std::string("[WARN] ") + callbackData->pMessage);
        }
        return VK_FALSE;
    }

    uint32_t findMemoryType(uint32_t typeBits, VkMemoryPropertyFlags required) const noexcept {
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
        const VkDeviceSize bufSize = std::max<VkDeviceSize>(16u, (size + 3u) & ~VkDeviceSize{3u});

        VkBufferCreateInfo bci{VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
        bci.size = bufSize;
        bci.usage = usage;
        bci.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

        VkResult r = vkCreateBuffer(device, &bci, nullptr, &out.buffer);
        if (r != VK_SUCCESS) {
            out.buffer = VK_NULL_HANDLE;
            return vkError("vkCreateBuffer", r);
        }
        out.size = bufSize;

        VkMemoryRequirements req{};
        vkGetBufferMemoryRequirements(device, out.buffer, &req);
        const uint32_t memType = findMemoryType(req.memoryTypeBits, memFlags);
        if (memType == UINT32_MAX) {
            destroyBuffer(out);
            return Status::error(ErrorCode::GpuError, "Failed to find suitable Vulkan memory type");
        }
        if (maxMemoryAllocationSize != 0u && req.size > maxMemoryAllocationSize) {
            destroyBuffer(out);
            return Status::error(ErrorCode::LimitExceeded, "GPU buffer exceeds maxMemoryAllocationSize");
        }

        VkMemoryAllocateInfo mai{VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = req.size;
        mai.memoryTypeIndex = memType;
        r = vkAllocateMemory(device, &mai, nullptr, &out.memory);
        if (r != VK_SUCCESS) {
            out.memory = VK_NULL_HANDLE;
            destroyBuffer(out);
            return vkError("vkAllocateMemory", r);
        }

        r = vkBindBufferMemory(device, out.buffer, out.memory, 0u);
        if (r != VK_SUCCESS) {
            destroyBuffer(out);
            return vkError("vkBindBufferMemory", r);
        }

        if (mapMemory) {
            r = vkMapMemory(device, out.memory, 0u, VK_WHOLE_SIZE, 0u, &out.mapped);
            if (r != VK_SUCCESS) {
                out.mapped = nullptr;
                destroyBuffer(out);
                return vkError("vkMapMemory", r);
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
        VkResult r = vkCreateShaderModule(device, &smci, nullptr, &mod);
        if (r != VK_SUCCESS) {
            return Status::error(
                ErrorCode::GpuError, "vkCreateShaderModule failed for " + spvPath.string() + ": " + vkResultText(r));
        }

        VkPipelineShaderStageCreateInfo stage{VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO};
        stage.stage = VK_SHADER_STAGE_COMPUTE_BIT;
        stage.module = mod;
        stage.pName = entryName;

        VkComputePipelineCreateInfo cpci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO};
        cpci.stage = stage;
        cpci.layout = pipelineLayout;

        r = vkCreateComputePipelines(device, VK_NULL_HANDLE, 1u, &cpci, nullptr, &outPipeline);
        vkDestroyShaderModule(device, mod, nullptr);
        if (r != VK_SUCCESS) {
            outPipeline = VK_NULL_HANDLE;
            return Status::error(
                ErrorCode::GpuError,
                "vkCreateComputePipelines failed for " + spvPath.string() + ": " + vkResultText(r));
        }
        return Status::ok();
    }

    // Owns every per-frame Vulkan object; destroyed in reverse order on every exit path. The caller
    // guarantees the GPU no longer uses them (fence signalled or vkDeviceWaitIdle returned) before
    // this goes out of scope.
    struct FrameResources {
        explicit FrameResources(Impl* impl) : impl_(impl) {}
        ~FrameResources() {
            VkDevice dev = impl_->device;
            if (fence != VK_NULL_HANDLE) vkDestroyFence(dev, fence, nullptr);
            if (cmd != VK_NULL_HANDLE) vkFreeCommandBuffers(dev, impl_->commandPool, 1u, &cmd);
            if (descSet != VK_NULL_HANDLE) vkFreeDescriptorSets(dev, impl_->descriptorPool, 1u, &descSet);
            // Buffers belong to the runner's cache (reused by the next frame), not to the frame.
        }
        FrameResources(const FrameResources&) = delete;
        FrameResources& operator=(const FrameResources&) = delete;

        Impl* impl_;
        BufferAlloc stageIn{}, stageOut{}, stageErr{};
        BufferAlloc devIn{}, devOut{}, devScratch{}, devErr{};
        VkDescriptorSet descSet = VK_NULL_HANDLE;
        VkCommandBuffer cmd = VK_NULL_HANDLE;
        VkFence fence = VK_NULL_HANDLE;
    };

    // Grow-only buffer cache, one entry per role. Re-allocating hundreds of MiB of device-local
    // scratch for every frame made kernel timings swing by 3x (first-touch residency on WDDM) and
    // is not what a streaming engine does; frames now reuse the buffers of earlier frames.
    enum BufferSlot : uint32_t {
        kSlotStageIn = 0, kSlotStageOut, kSlotStageErr, kSlotDevIn, kSlotDevOut, kSlotDevScratch, kSlotDevErr, kSlotCount
    };
    BufferAlloc cachedBuffers[kSlotCount]{};

    // Returns a cached buffer of at least `size` bytes for `slot`, (re)creating it when too small.
    // Usage / memory flags are fixed per slot by the caller.
    Status acquireBuffer(
        uint32_t slot,
        VkDeviceSize size,
        VkBufferUsageFlags usage,
        VkMemoryPropertyFlags memFlags,
        bool mapMemory,
        BufferAlloc& out) {
        BufferAlloc& c = cachedBuffers[slot];
        const VkDeviceSize needed = std::max<VkDeviceSize>(16u, (size + 3u) & ~VkDeviceSize{3u});
        if (c.buffer == VK_NULL_HANDLE || c.size < needed) {
            destroyBuffer(c);
            Status st = createBuffer(needed, usage, memFlags, mapMemory, c);
            if (!st.isOk()) {
                return st;
            }
        }
        out = c;
        return Status::ok();
    }

    void releaseCachedBuffers() noexcept {
        for (BufferAlloc& b : cachedBuffers) {
            destroyBuffer(b);
        }
    }

    // Marks the device as lost on VK_ERROR_DEVICE_LOST (all later decodes fail fast).
    void noteResult(VkResult r) noexcept {
        if (r == VK_ERROR_DEVICE_LOST) {
            lost = true;
        }
    }
};

namespace {

void memoryBarrier(
    VkCommandBuffer cmd,
    VkPipelineStageFlags2 srcStage,
    VkAccessFlags2 srcAccess,
    VkPipelineStageFlags2 dstStage,
    VkAccessFlags2 dstAccess) {
    VkMemoryBarrier2 mb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2};
    mb.srcStageMask = srcStage;
    mb.srcAccessMask = srcAccess;
    mb.dstStageMask = dstStage;
    mb.dstAccessMask = dstAccess;
    VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO};
    dep.memoryBarrierCount = 1u;
    dep.pMemoryBarriers = &mb;
    vkCmdPipelineBarrier2(cmd, &dep);
}

Status verifyDecodedChecksums(
    const FrameInfo& info,
    const std::vector<uint8_t>& decoded,
    const DecodeLimits& limits) {
    if (limits.verifyBlockChecksums && (info.flags & kFrameFlagHasBlockChecksums) != 0u) {
        for (uint32_t bi = 0u; bi < info.blockCount; ++bi) {
            const gpu::BlockDesc& d = info.blocks[bi];
            const size_t off = static_cast<size_t>(d.uncompressedOffsetLo);
            const uint32_t actual = static_cast<uint32_t>(xxh64(decoded.data() + off, d.uncompressedSize));
            if (actual != d.blockChecksum32) {
                return Status::error(
                    ErrorCode::ChecksumMismatch,
                    "Block XXH64 checksum mismatch after GPU decode (block " + std::to_string(bi) + ")");
            }
        }
    }
    if (limits.verifyFrameChecksum && (info.flags & kFrameFlagHasFrameChecksum) != 0u) {
        if (xxh64(decoded.data(), decoded.size()) != info.frameChecksumXxh64) {
            return Status::error(ErrorCode::ChecksumMismatch, "Frame XXH64 checksum mismatch after GPU decode");
        }
    }
    return Status::ok();
}

} // namespace

VulkanRunner::VulkanRunner() : impl_(new Impl()) {}

VulkanRunner::~VulkanRunner() {
    shutdown();
    delete impl_;
    impl_ = nullptr;
}

Status VulkanRunner::initialize(const VulkanRunnerConfig& config) {
    CYFOLD_TRACE_SCOPE("CyFold.Vulkan.Initialize");
    shutdown();
    impl_->lost = false;
    impl_->validationActive = false;
    impl_->robustBufferAccess = false;

    if (volkInitialize() != VK_SUCCESS) {
        return Status::error(ErrorCode::GpuError, "volkInitialize failed (Vulkan loader unavailable)");
    }

    uint32_t layerCount = 0u;
    std::vector<VkLayerProperties> availableLayers;
    if (vkEnumerateInstanceLayerProperties(&layerCount, nullptr) == VK_SUCCESS && layerCount > 0u) {
        availableLayers.resize(layerCount);
        if (vkEnumerateInstanceLayerProperties(&layerCount, availableLayers.data()) < VK_SUCCESS) {
            availableLayers.clear();
        }
        availableLayers.resize(std::min<size_t>(availableLayers.size(), layerCount));
    }

    uint32_t extCount = 0u;
    std::vector<VkExtensionProperties> availableExts;
    if (vkEnumerateInstanceExtensionProperties(nullptr, &extCount, nullptr) == VK_SUCCESS && extCount > 0u) {
        availableExts.resize(extCount);
        if (vkEnumerateInstanceExtensionProperties(nullptr, &extCount, availableExts.data()) < VK_SUCCESS) {
            availableExts.clear();
        }
        availableExts.resize(std::min<size_t>(availableExts.size(), extCount));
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

    VkResult r = vkCreateInstance(&ici, nullptr, &impl_->instance);
    if (r != VK_SUCCESS) {
        impl_->instance = VK_NULL_HANDLE;
        return vkError("vkCreateInstance (Vulkan 1.3)", r);
    }
    volkLoadInstance(impl_->instance);

    if (impl_->validationActive && hasDebugUtils && vkCreateDebugUtilsMessengerEXT != nullptr) {
        if (vkCreateDebugUtilsMessengerEXT(impl_->instance, &dbgInfo, nullptr, &impl_->debugMessenger) != VK_SUCCESS) {
            impl_->debugMessenger = VK_NULL_HANDLE;
        }
    }

    uint32_t pdCount = 0u;
    r = vkEnumeratePhysicalDevices(impl_->instance, &pdCount, nullptr);
    if (r != VK_SUCCESS || pdCount == 0u) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "No Vulkan physical devices found");
    }
    std::vector<VkPhysicalDevice> pds(pdCount);
    r = vkEnumeratePhysicalDevices(impl_->instance, &pdCount, pds.data());
    if (r < VK_SUCCESS) {
        shutdown();
        return vkError("vkEnumeratePhysicalDevices", r);
    }
    pds.resize(pdCount);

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
            impl_->timestampValidBits = qfs[foundQf].timestampValidBits;
            impl_->deviceProps = props;
        }
    }

    if (impl_->physicalDevice == VK_NULL_HANDLE) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "No Vulkan 1.3 compute-capable GPU found");
    }

    vkGetPhysicalDeviceMemoryProperties(impl_->physicalDevice, &impl_->memProps);

    // Capabilities required by the decode shaders.
    VkPhysicalDeviceVulkan11Properties props11{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES};
    VkPhysicalDeviceProperties2 props2{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2};
    props2.pNext = &props11;
    vkGetPhysicalDeviceProperties2(impl_->physicalDevice, &props2);
    const VkSubgroupFeatureFlags neededSubgroupOps =
        VK_SUBGROUP_FEATURE_BASIC_BIT | VK_SUBGROUP_FEATURE_VOTE_BIT |
        VK_SUBGROUP_FEATURE_BALLOT_BIT | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
    if ((props11.subgroupSupportedStages & VK_SHADER_STAGE_COMPUTE_BIT) == 0u ||
        (props11.subgroupSupportedOperations & neededSubgroupOps) != neededSubgroupOps) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "GPU lacks compute subgroup vote/ballot/shuffle operations");
    }
    const VkPhysicalDeviceLimits& lim = impl_->deviceProps.limits;
    if (lim.maxComputeSharedMemorySize < kRequiredSharedMemoryBytes || lim.maxComputeWorkGroupSize[0] < 128u ||
        lim.maxComputeWorkGroupInvocations < 128u || lim.maxPushConstantsSize < sizeof(gpu::DispatchDesc)) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "GPU compute limits too small for the CyFold decode shaders");
    }
    impl_->maxMemoryAllocationSize = props11.maxMemoryAllocationSize;
    impl_->subgroupSize = props11.subgroupSize;

    VkPhysicalDeviceVulkan13Features sup13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    VkPhysicalDeviceVulkan12Features sup12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    sup12.pNext = &sup13;
    VkPhysicalDeviceFeatures2 supFeatures{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    supFeatures.pNext = &sup12;
    vkGetPhysicalDeviceFeatures2(impl_->physicalDevice, &supFeatures);
    if (sup13.synchronization2 != VK_TRUE) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "GPU lacks synchronization2");
    }

    // Dispatch splitting caps (clamped to the device limits).
    const uint64_t maxRange = static_cast<uint64_t>(lim.maxStorageBufferRange);
    uint64_t scratchCap = config.maxScratchBytesPerDispatch != 0u ? config.maxScratchBytesPerDispatch
                                                                   : kDefaultScratchBytesPerDispatch;
    scratchCap = std::min(scratchCap, maxRange);
    if (impl_->maxMemoryAllocationSize != 0u) {
        scratchCap = std::min<uint64_t>(scratchCap, impl_->maxMemoryAllocationSize);
    }
    uint32_t groupCap = lim.maxComputeWorkGroupCount[0];
    if (config.maxGroupsPerDispatch != 0u) {
        groupCap = std::min(groupCap, config.maxGroupsPerDispatch);
    }
    impl_->planOptions.maxGroupsPerDispatch = std::max(1u, groupCap);
    impl_->planOptions.maxScratchBytesPerDispatch = scratchCap;
    impl_->fenceTimeoutNs = config.fenceTimeoutNs != 0u ? config.fenceTimeoutNs : 30'000'000'000ULL;
    impl_->benchmarkRepeats = std::clamp<uint32_t>(config.benchmarkRepeats, 1u, 4096u);

    const float queuePriority = 1.0f;
    VkDeviceQueueCreateInfo qci{VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = impl_->computeQueueFamily;
    qci.queueCount = 1u;
    qci.pQueuePriorities = &queuePriority;

    VkPhysicalDeviceVulkan13Features feat13{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES};
    feat13.synchronization2 = VK_TRUE;

    VkPhysicalDeviceVulkan12Features feat12{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    feat12.scalarBlockLayout = sup12.scalarBlockLayout;
    feat12.pNext = &feat13;

    // robustBufferAccess is defense in depth only: every shader access is bound-checked explicitly.
    VkPhysicalDeviceFeatures2 features{VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2};
    features.pNext = &feat12;
    if (config.enableRobustBufferAccess && supFeatures.features.robustBufferAccess == VK_TRUE) {
        features.features.robustBufferAccess = VK_TRUE;
    }

    VkDeviceCreateInfo dci{VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.pNext = &features;
    dci.queueCreateInfoCount = 1u;
    dci.pQueueCreateInfos = &qci;

    r = vkCreateDevice(impl_->physicalDevice, &dci, nullptr, &impl_->device);
    if (r != VK_SUCCESS) {
        impl_->device = VK_NULL_HANDLE;
        shutdown();
        return vkError("vkCreateDevice", r);
    }
    impl_->robustBufferAccess = (features.features.robustBufferAccess == VK_TRUE);
    volkLoadDevice(impl_->device);
    vkGetDeviceQueue(impl_->device, impl_->computeQueueFamily, 0u, &impl_->computeQueue);

    VkCommandPoolCreateInfo cpci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO};
    cpci.flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    cpci.queueFamilyIndex = impl_->computeQueueFamily;
    r = vkCreateCommandPool(impl_->device, &cpci, nullptr, &impl_->commandPool);
    if (r != VK_SUCCESS) {
        impl_->commandPool = VK_NULL_HANDLE;
        shutdown();
        return vkError("vkCreateCommandPool", r);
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
    r = vkCreateDescriptorSetLayout(impl_->device, &dslci, nullptr, &impl_->descriptorSetLayout);
    if (r != VK_SUCCESS) {
        impl_->descriptorSetLayout = VK_NULL_HANDLE;
        shutdown();
        return vkError("vkCreateDescriptorSetLayout", r);
    }

    VkDescriptorPoolSize poolSize{};
    poolSize.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
    poolSize.descriptorCount = 16u;

    VkDescriptorPoolCreateInfo dpci{VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO};
    dpci.flags = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    dpci.maxSets = 4u;
    dpci.poolSizeCount = 1u;
    dpci.pPoolSizes = &poolSize;
    r = vkCreateDescriptorPool(impl_->device, &dpci, nullptr, &impl_->descriptorPool);
    if (r != VK_SUCCESS) {
        impl_->descriptorPool = VK_NULL_HANDLE;
        shutdown();
        return vkError("vkCreateDescriptorPool", r);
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
    r = vkCreatePipelineLayout(impl_->device, &plci, nullptr, &impl_->pipelineLayout);
    if (r != VK_SUCCESS) {
        impl_->pipelineLayout = VK_NULL_HANDLE;
        shutdown();
        return vkError("vkCreatePipelineLayout", r);
    }

    if (impl_->timestampValidBits > 0u) {
        VkQueryPoolCreateInfo qpci{VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO};
        qpci.queryType = VK_QUERY_TYPE_TIMESTAMP;
        qpci.queryCount = 2u;
        r = vkCreateQueryPool(impl_->device, &qpci, nullptr, &impl_->queryPool);
        if (r != VK_SUCCESS) {
            impl_->queryPool = VK_NULL_HANDLE;
            shutdown();
            return vkError("vkCreateQueryPool", r);
        }
    }

    const std::filesystem::path spvDir(config.shaderSpvDir);
    for (uint32_t i = 0u; i < kGpuDecodeShaderCount; ++i) {
        const auto id = static_cast<GpuDecodeShader>(i);
        Status st = impl_->createComputePipeline(
            spvDir / std::string(gpuDecodeShaderSpvFile(id)), std::string(gpuDecodeShaderEntryPoint(id)).c_str(),
            impl_->pipelines[i]);
        if (!st.isOk()) {
            shutdown();
            return st;
        }
    }

    // 256-thread parallel-layout variants: used when the device allows them (or when forced).
    if (config.parallelWorkgroupSize != 0u && config.parallelWorkgroupSize != kGpuParallelWorkgroupSize &&
        config.parallelWorkgroupSize != kGpuParallelWorkgroupSizeLarge) {
        shutdown();
        return Status::error(ErrorCode::InvalidArgument, "VulkanRunnerConfig::parallelWorkgroupSize must be 0, 128 or 256");
    }
    const VkPhysicalDeviceLimits& devLim = impl_->deviceProps.limits;
    const bool large256Ok = devLim.maxComputeWorkGroupInvocations >= kGpuParallelWorkgroupSizeLarge &&
                            devLim.maxComputeWorkGroupSize[0] >= kGpuParallelWorkgroupSizeLarge;
    impl_->parallelWorkgroupSize = kGpuParallelWorkgroupSize;
    if (config.parallelWorkgroupSize != kGpuParallelWorkgroupSize && large256Ok) {
        bool all = true;
        for (uint32_t i = 0u; i < kGpuDecodeShaderCount && all; ++i) {
            const auto id = static_cast<GpuDecodeShader>(i);
            if (!gpuDecodeShaderIsParallel(id)) continue;
            const auto path = spvDir / std::string(gpuDecodeShaderSpvFile(id, kGpuParallelWorkgroupSizeLarge));
            std::error_code ec;
            all = std::filesystem::exists(path, ec) &&
                  impl_->createComputePipeline(path, std::string(gpuDecodeShaderEntryPoint(id)).c_str(),
                                               impl_->pipelines256[i]).isOk();
        }
        if (all) impl_->parallelWorkgroupSize = kGpuParallelWorkgroupSizeLarge;
    }
    if (config.parallelWorkgroupSize == kGpuParallelWorkgroupSizeLarge &&
        impl_->parallelWorkgroupSize != kGpuParallelWorkgroupSizeLarge) {
        shutdown();
        return Status::error(ErrorCode::GpuError, "256-thread parallel-layout shaders unavailable on this device");
    }
    impl_->planOptions.parallelWorkgroupSize = impl_->parallelWorkgroupSize;

    impl_->initialized = true;
    return Status::ok();
}

void VulkanRunner::shutdown() noexcept {
    CYFOLD_TRACE_SCOPE("CyFold.Vulkan.Shutdown");
    if (impl_ == nullptr) {
        return;
    }
    if (impl_->device != VK_NULL_HANDLE) {
        (void)vkDeviceWaitIdle(impl_->device);
        impl_->releaseCachedBuffers();
        for (VkPipeline& p : impl_->pipelines) {
            if (p != VK_NULL_HANDLE) {
                vkDestroyPipeline(impl_->device, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        }
        for (VkPipeline& p : impl_->pipelines256) {
            if (p != VK_NULL_HANDLE) {
                vkDestroyPipeline(impl_->device, p, nullptr);
                p = VK_NULL_HANDLE;
            }
        }
        impl_->parallelWorkgroupSize = 0u;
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
    impl_->physicalDevice = VK_NULL_HANDLE;
    impl_->computeQueue = VK_NULL_HANDLE;
    impl_->initialized = false;
}

bool VulkanRunner::isInitialized() const noexcept {
    return impl_ != nullptr && impl_->initialized;
}

bool VulkanRunner::validationLayersActive() const noexcept {
    return impl_ != nullptr && impl_->validationActive;
}

bool VulkanRunner::robustBufferAccessEnabled() const noexcept {
    return impl_ != nullptr && impl_->robustBufferAccess;
}

bool VulkanRunner::deviceLost() const noexcept {
    return impl_ != nullptr && impl_->lost;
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

uint32_t VulkanRunner::subgroupSize() const noexcept {
    return isInitialized() ? impl_->subgroupSize : 0u;
}

uint32_t VulkanRunner::parallelWorkgroupSize() const noexcept {
    return isInitialized() ? impl_->parallelWorkgroupSize : 0u;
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
    CYFOLD_TRACE_SCOPE("CyFold.Vulkan.Decompress");
    outDecoded.clear();
    if (outStats != nullptr) {
        *outStats = GpuDecodeStats{};
    }
    if (!isInitialized()) {
        return Status::error(ErrorCode::GpuError, "VulkanRunner is not initialized");
    }
    if (impl_->lost) {
        return Status::error(ErrorCode::GpuError, "Vulkan device lost; re-initialize the VulkanRunner");
    }

    auto infoRes = inspectFrame(compressedFrame, limits);
    if (!infoRes.isOk()) {
        return infoRes.status();
    }
    const FrameInfo& info = infoRes.value();

    auto planRes = buildGpuDispatchPlanFromInfo(compressedFrame, info, impl_->planOptions);
    if (!planRes.isOk()) {
        return planRes.status();
    }
    const GpuDispatchPlan& plan = planRes.value();

    if (outStats != nullptr) {
        outStats->shader = plan.primaryShader;
        outStats->blockCount = plan.blockCount;
        outStats->dispatchCount = static_cast<uint32_t>(plan.dispatches.size());
    }

    std::vector<uint8_t> decoded(static_cast<size_t>(plan.exactUncompressedBytes));
    if (plan.dispatches.empty()) {
        // Empty frame: nothing to dispatch, but the stored checksums must still verify.
        Status st = verifyDecodedChecksums(info, decoded, limits);
        if (!st.isOk()) {
            return st;
        }
        outDecoded = std::move(decoded);
        return Status::ok();
    }

    const uint64_t maxRange = static_cast<uint64_t>(impl_->deviceProps.limits.maxStorageBufferRange);
    if (plan.requiredInputBytes > maxRange || plan.requiredOutputBytes > maxRange ||
        plan.requiredScratchBytes > maxRange || plan.requiredErrorFlagBytes > maxRange) {
        return Status::error(ErrorCode::LimitExceeded, "GPU buffers exceed maxStorageBufferRange");
    }

    Impl::FrameResources res(impl_);

    const VkMemoryPropertyFlags hostFlags =
        VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
    const VkMemoryPropertyFlags devFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

    // Exact (4-byte aligned) sizes of this frame; cached buffers may be larger.
    auto aligned = [](uint64_t v) -> VkDeviceSize { return std::max<VkDeviceSize>(16u, (v + 3u) & ~uint64_t{3u}); };
    const VkDeviceSize inBytes = aligned(plan.requiredInputBytes);
    const VkDeviceSize outBytes = aligned(plan.requiredOutputBytes);
    const VkDeviceSize scratchBytes = aligned(plan.requiredScratchBytes);
    const VkDeviceSize errBytes = aligned(plan.requiredErrorFlagBytes);

    using Slot = Impl::BufferSlot;
    Status st = impl_->acquireBuffer(Slot::kSlotStageIn, inBytes, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, hostFlags, true, res.stageIn);
    if (!st.isOk()) return st;
    st = impl_->acquireBuffer(Slot::kSlotStageOut, outBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostFlags, true, res.stageOut);
    if (!st.isOk()) return st;
    st = impl_->acquireBuffer(Slot::kSlotStageErr, errBytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT, hostFlags, true, res.stageErr);
    if (!st.isOk()) return st;
    st = impl_->acquireBuffer(
        Slot::kSlotDevIn, inBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        devFlags, false, res.devIn);
    if (!st.isOk()) return st;
    st = impl_->acquireBuffer(
        Slot::kSlotDevOut, outBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        devFlags, false, res.devOut);
    if (!st.isOk()) return st;
    st = impl_->acquireBuffer(
        Slot::kSlotDevScratch, scratchBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        devFlags, false, res.devScratch);
    if (!st.isOk()) return st;
    st = impl_->acquireBuffer(
        Slot::kSlotDevErr, errBytes,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        devFlags, false, res.devErr);
    if (!st.isOk()) return st;

    // Upload compressed frame bytes into staging input (zero padding up to the 4-byte aligned size)
    std::memset(static_cast<uint8_t*>(res.stageIn.mapped) + compressedFrame.size(), 0,
                static_cast<size_t>(inBytes - compressedFrame.size()));
    std::memcpy(res.stageIn.mapped, compressedFrame.data(), compressedFrame.size());

    VkDescriptorSetAllocateInfo dsai{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO};
    dsai.descriptorPool = impl_->descriptorPool;
    dsai.descriptorSetCount = 1u;
    dsai.pSetLayouts = &impl_->descriptorSetLayout;
    VkResult r = vkAllocateDescriptorSets(impl_->device, &dsai, &res.descSet);
    if (r != VK_SUCCESS) {
        res.descSet = VK_NULL_HANDLE;
        return vkError("vkAllocateDescriptorSets", r);
    }

    // Descriptor ranges are this frame's exact sizes (cached buffers may be larger): the shaders
    // read them back with GetDimensions() and bound-check every access against them.
    VkDescriptorBufferInfo bufInfos[4] = {
        {res.devIn.buffer, 0u, inBytes},
        {res.devOut.buffer, 0u, outBytes},
        {res.devScratch.buffer, 0u, scratchBytes},
        {res.devErr.buffer, 0u, errBytes},
    };
    VkWriteDescriptorSet writes[4]{};
    for (uint32_t i = 0u; i < 4u; ++i) {
        writes[i].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
        writes[i].dstSet = res.descSet;
        writes[i].dstBinding = i;
        writes[i].descriptorCount = 1u;
        writes[i].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
        writes[i].pBufferInfo = &bufInfos[i];
    }
    vkUpdateDescriptorSets(impl_->device, 4u, writes, 0u, nullptr);

    VkCommandBufferAllocateInfo cbai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO};
    cbai.commandPool = impl_->commandPool;
    cbai.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    cbai.commandBufferCount = 1u;
    r = vkAllocateCommandBuffers(impl_->device, &cbai, &res.cmd);
    if (r != VK_SUCCESS) {
        res.cmd = VK_NULL_HANDLE;
        return vkError("vkAllocateCommandBuffers", r);
    }

    VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO};
    r = vkCreateFence(impl_->device, &fci, nullptr, &res.fence);
    if (r != VK_SUCCESS) {
        res.fence = VK_NULL_HANDLE;
        return vkError("vkCreateFence", r);
    }

    // ---- Record
    VkCommandBuffer cmd = res.cmd;
    VkCommandBufferBeginInfo cbbi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    cbbi.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    r = vkBeginCommandBuffer(cmd, &cbbi);
    if (r != VK_SUCCESS) {
        return vkError("vkBeginCommandBuffer", r);
    }

    const bool useTimestamps = impl_->queryPool != VK_NULL_HANDLE;
    if (useTimestamps) {
        vkCmdResetQueryPool(cmd, impl_->queryPool, 0u, 2u);
    }

    VkBufferCopy uploadCopy{0u, 0u, inBytes};
    vkCmdCopyBuffer(cmd, res.stageIn.buffer, res.devIn.buffer, 1u, &uploadCopy);
    vkCmdFillBuffer(cmd, res.devErr.buffer, 0u, errBytes, plan.errorFlagClearValue);
    vkCmdFillBuffer(cmd, res.devOut.buffer, 0u, outBytes, 0u);

    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

    vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, impl_->pipelineLayout, 0u, 1u, &res.descSet, 0u, nullptr);

    if (useTimestamps) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, impl_->queryPool, 0u);
    }
    VkPipeline boundPipe = VK_NULL_HANDLE;
    bool scratchInUse = false;
    for (uint32_t rep = 0u; rep < impl_->benchmarkRepeats; ++rep) {
        if (rep > 0u) {
            // Benchmark repetitions rewrite the same output / scratch / error words: serialise them.
            memoryBarrier(
                cmd,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            scratchInUse = false;
        }
        for (const GpuDispatch& d : plan.dispatches) {
            // All scratch-using dispatches reuse the same scratch slots: serialise them (WAR/WAW).
            // Other dispatches touch disjoint gOutput words / error flags and only read gCompressed.
            if (d.usesScratch && scratchInUse) {
                memoryBarrier(
                    cmd,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }
            scratchInUse = scratchInUse || d.usesScratch;

            VkPipeline pipe = (d.workgroupSize == kGpuParallelWorkgroupSizeLarge)
                                  ? impl_->pipelines256[static_cast<size_t>(d.shader)]
                                  : impl_->pipelines[static_cast<size_t>(d.shader)];
            if (pipe == VK_NULL_HANDLE) {
                return Status::error(ErrorCode::GpuError, "No pipeline for the planned shader / workgroup size");
            }
            if (pipe != boundPipe) {
                vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe);
                boundPipe = pipe;
            }
            vkCmdPushConstants(
                cmd, impl_->pipelineLayout, VK_SHADER_STAGE_COMPUTE_BIT,
                0u, sizeof(gpu::DispatchDesc), &d.pushConstants);
            vkCmdDispatch(cmd, d.groupCountX, d.groupCountY, d.groupCountZ);
        }
    }
    if (useTimestamps) {
        vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, impl_->queryPool, 1u);
    }

    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

    VkBufferCopy outCopy{0u, 0u, outBytes};
    vkCmdCopyBuffer(cmd, res.devOut.buffer, res.stageOut.buffer, 1u, &outCopy);
    VkBufferCopy errCopy{0u, 0u, errBytes};
    vkCmdCopyBuffer(cmd, res.devErr.buffer, res.stageErr.buffer, 1u, &errCopy);

    // Make the transfer writes available to host reads of the mapped staging buffers.
    memoryBarrier(
        cmd,
        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
        VK_PIPELINE_STAGE_2_HOST_BIT, VK_ACCESS_2_HOST_READ_BIT);

    r = vkEndCommandBuffer(cmd);
    if (r != VK_SUCCESS) {
        return vkError("vkEndCommandBuffer", r);
    }

    // ---- Submit & wait
    VkCommandBufferSubmitInfo cbSubmit{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO};
    cbSubmit.commandBuffer = cmd;
    VkSubmitInfo2 submit{VK_STRUCTURE_TYPE_SUBMIT_INFO_2};
    submit.commandBufferInfoCount = 1u;
    submit.pCommandBufferInfos = &cbSubmit;

    r = vkQueueSubmit2(impl_->computeQueue, 1u, &submit, res.fence);
    if (r != VK_SUCCESS) {
        impl_->noteResult(r);
        return vkError("vkQueueSubmit2", r);
    }

    r = vkWaitForFences(impl_->device, 1u, &res.fence, VK_TRUE, impl_->fenceTimeoutNs);
    if (r != VK_SUCCESS) {
        impl_->noteResult(r);
        // The work may still be executing: do not release its resources before the device is idle.
        const VkResult idle = vkDeviceWaitIdle(impl_->device);
        impl_->noteResult(idle);
        if (r == VK_TIMEOUT) {
            return Status::error(ErrorCode::GpuError, "GPU decode timed out waiting for the fence");
        }
        return vkError("vkWaitForFences", r);
    }

    // ---- Readback
    const auto* errs = static_cast<const uint32_t*>(res.stageErr.mapped);
    for (uint32_t bi = 0u; bi < plan.blockCount; ++bi) {
        if (errs[bi] != 0u) {
            return Status::error(
                ErrorCode::CorruptedStream,
                gpuBlockErrorText(errs[bi]) + " on block " + std::to_string(bi));
        }
    }

    std::memcpy(decoded.data(), res.stageOut.mapped, static_cast<size_t>(plan.exactUncompressedBytes));

    st = verifyDecodedChecksums(info, decoded, limits);
    if (!st.isOk()) {
        return st;
    }

    if ((outStats != nullptr || CYFOLD_TRACE_ENABLED) && useTimestamps) {
        uint64_t timestamps[2] = {0ULL, 0ULL};
        const VkResult qRes = vkGetQueryPoolResults(
            impl_->device, impl_->queryPool, 0u, 2u,
            sizeof(timestamps), timestamps, sizeof(uint64_t),
            VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
        impl_->noteResult(qRes);
        if (qRes == VK_SUCCESS && timestamps[1] > timestamps[0]) {
            const double ns = static_cast<double>(timestamps[1] - timestamps[0]) *
                              static_cast<double>(impl_->deviceProps.limits.timestampPeriod) /
                              static_cast<double>(impl_->benchmarkRepeats);
            CYFOLD_TRACE_VALUE(gpuKernelMs, ns * 1e-6);
            // Device timestamps are not calibrated to the CPU clock. Keep the
            // actual measured device interval unaligned rather than inventing a CPU start.
#if CYFOLD_TRACE_ENABLED
            static const cyi::GpuQueue traceQueue{"CyFold Vulkan compute"};
            const double period = static_cast<double>(impl_->deviceProps.limits.timestampPeriod);
            CYFOLD_TRACE_GPU_ZONE("CyFold.Vulkan.Compute", traceQueue, cyi::NoFrame,
                static_cast<uint64_t>(static_cast<double>(timestamps[0]) * period),
                static_cast<uint64_t>(static_cast<double>(timestamps[1]) * period));
#endif
            const double sec = ns * 1e-9;
            if (outStats != nullptr) {
                outStats->gpuKernelMs = ns * 1e-6;
                outStats->gpuThroughputGBps =
                    (sec > 0.0) ? (static_cast<double>(plan.exactUncompressedBytes) / (sec * 1e9)) : 0.0;
            }
        }
    }

    outDecoded = std::move(decoded);
    return Status::ok();
}

} // namespace cyfold::gpu

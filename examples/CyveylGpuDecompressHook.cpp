#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

// Demonstrates how Cyveyl builds a backend-agnostic Vulkan 1.3 compute dispatch plan
// directly from a DMA-uploaded .cyfold frame without linking any Vulkan headers in CyFold::Core.
int main() {
    std::vector<uint8_t> page(256u * 1024u);
    for (size_t i = 0u; i < page.size(); ++i) {
        page[i] = static_cast<uint8_t>((i / 8u) & 0xFFu);
    }

    cyfold::CompressOptions opts{};
    opts.profile = cyfold::Profile::Balanced;
    opts.level = 5u;
    auto compressed = cyfold::compress(page, opts).value();

    auto planRes = cyfold::buildGpuDispatchPlan(compressed);
    if (!planRes.isOk()) {
        std::cerr << "buildGpuDispatchPlan failed: " << planRes.status().toString() << "\n";
        return 1;
    }

    const auto& plan = planRes.value();
    std::cout << "Cyveyl GPU Decompression Hook Plan:\n"
              << "  Shader File      : " << cyfold::gpuDecodeShaderFile(plan.shader) << "\n"
              << "  Entry Point      : " << cyfold::gpuDecodeShaderEntryPoint(plan.shader) << "\n"
              << "  vkCmdDispatch    : (" << plan.groupCountX << ", " << plan.groupCountY << ", " << plan.groupCountZ << ")\n"
              << "  VRAM Input Bytes : " << plan.requiredInputBytes << "\n"
              << "  VRAM Output Bytes: " << plan.requiredOutputBytes << "\n"
              << "  VRAM Scratch     : " << plan.requiredScratchBytes << "\n"
              << "  PushConstants    : " << sizeof(plan.pushConstants) << " bytes (align 16B)\n";
    return 0;
}

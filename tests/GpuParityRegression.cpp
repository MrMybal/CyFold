#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"
#include "cyfold/gpu/VulkanRunner.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] GpuParityRegression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

std::vector<uint8_t> makeTextCorpus(size_t size) {
    const char* lines[] = {
        "{\"asset\":\"cyprisme_lod0\",\"cluster\":4096,\"vertices\":64,\"tris\":124,\"profile\":\"Balanced\"}\n",
        "{\"asset\":\"cyprisme_lod1\",\"cluster\":4097,\"vertices\":64,\"tris\":122,\"profile\":\"Fast\"}\n",
        "{\"asset\":\"cyveyl_tex_bc7\",\"cluster\":4098,\"vertices\":64,\"tris\":128,\"profile\":\"Texture\"}\n",
    };
    std::vector<uint8_t> out;
    out.reserve(size);
    size_t idx = 0u;
    while (out.size() < size) {
        const char* p = lines[idx % 3u];
        const size_t len = std::strlen(p);
        const size_t take = (out.size() + len <= size) ? len : (size - out.size());
        out.insert(out.end(), reinterpret_cast<const uint8_t*>(p), reinterpret_cast<const uint8_t*>(p) + take);
        ++idx;
    }
    return out;
}

std::vector<uint8_t> makeRandomCorpus(size_t size) {
    std::vector<uint8_t> out(size);
    uint64_t x = 0xDEADBEEFCAFEBABEULL;
    for (size_t i = 0u; i < size; ++i) {
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        out[i] = static_cast<uint8_t>((x >> 24u) & 0xFFu);
    }
    return out;
}

void verifyGpuVsCpu(
    cyfold::gpu::VulkanRunner& runner,
    const char* label,
    std::span<const uint8_t> input,
    const cyfold::CompressOptions& opts,
    bool expectExactInputMatch = true) {
    auto compRes = cyfold::compress(input, opts);
    CHECK(compRes.isOk());
    if (!compRes.isOk()) {
        std::cerr << "  compress failed for " << label << ": " << compRes.status().toString() << "\n";
        return;
    }

    auto cpuRes = cyfold::decompress(compRes.value());
    CHECK(cpuRes.isOk());
    if (!cpuRes.isOk()) {
        std::cerr << "  CPU decompress failed for " << label << ": " << cpuRes.status().toString() << "\n";
        return;
    }
    if (expectExactInputMatch) {
        CHECK(cpuRes.value().size() == input.size());
        CHECK(std::memcmp(cpuRes.value().data(), input.data(), input.size()) == 0);
    }

    std::vector<uint8_t> gpuOut;
    cyfold::gpu::GpuDecodeStats stats{};
    auto gpuSt = runner.decompressFrame(compRes.value(), gpuOut, &stats);
    CHECK(gpuSt.isOk());
    if (!gpuSt.isOk()) {
        std::cerr << "  GPU decompress failed for " << label << ": " << gpuSt.toString() << "\n";
        return;
    }

    const bool exactMatch = (gpuOut == cpuRes.value());
    CHECK(exactMatch);
    if (!exactMatch) {
        for (size_t i = 0u; i < std::min(gpuOut.size(), cpuRes.value().size()); ++i) {
            if (gpuOut[i] != cpuRes.value()[i]) {
                std::cerr << "  FIRST MISMATCH for " << label << " at byte " << i
                          << ": GPU=0x" << std::hex << static_cast<int>(gpuOut[i])
                          << " CPU=0x" << static_cast<int>(cpuRes.value()[i]) << std::dec << "\n";
                break;
            }
        }
    } else {
        std::cout << "[GPU==CPU BIT-EXACT] " << label
                  << " | shader=" << cyfold::gpuDecodeShaderName(stats.shader)
                  << " | blocks=" << stats.blockCount
                  << " | in=" << compRes.value().size() << "B -> out=" << gpuOut.size() << "B"
                  << " | kernel=" << stats.gpuKernelMs << " ms (" << stats.gpuThroughputGBps << " GB/s)\n";
    }
}

} // namespace

int main() {
    cyfold::gpu::VulkanRunner runner;
    cyfold::gpu::VulkanRunnerConfig cfg{};
    cfg.shaderSpvDir = CYFOLD_SHADER_BINARY_DIR;
    cfg.enableValidation = true;
    cfg.requireValidation = false;

    auto initSt = runner.initialize(cfg);
    CHECK(initSt.isOk());
    if (!initSt.isOk()) {
        std::cerr << "[FAIL] VulkanRunner::initialize failed: " << initSt.toString() << "\n";
        return 1;
    }

    std::cout << "[INFO] Vulkan GPU: " << runner.deviceName()
              << " | validationLayersActive=" << (runner.validationLayersActive() ? "ON" : "OFF") << "\n";

    // 1. StoredRaw + Fast (multi-block + non-multiple tail + incompressible random)
    const auto text = makeTextCorpus(262144u + 137u);
    const auto randData = makeRandomCorpus(150000u);

    {
        cyfold::CompressOptions o{};
        o.profile = cyfold::Profile::Fast;
        o.forceStoredRaw = true;
        verifyGpuVsCpu(runner, "StoredRaw (256KB+tail)", text, o);

        o.forceStoredRaw = false;
        o.level = 5u;
        verifyGpuVsCpu(runner, "Fast-L5 (256KB+tail)", text, o);
        verifyGpuVsCpu(runner, "Fast-L5 Random (StoredRaw fallback)", randData, o);
    }

    // 2. Balanced (rANS32 + LZ77 rep-offsets across Fast/Lazy/Optimal levels + 16KB/32KB/64KB blocks)
    {
        cyfold::CompressOptions o{};
        o.profile = cyfold::Profile::Balanced;
        o.level = 1u;
        verifyGpuVsCpu(runner, "Balanced-L1 (FastHash+rANS32)", text, o);
        o.level = 5u;
        verifyGpuVsCpu(runner, "Balanced-L5 (Lazy+rANS32)", text, o);
        o.level = 9u;
        verifyGpuVsCpu(runner, "Balanced-L9 (Optimal+rANS32)", text, o);

        o.level = 5u;
        o.blockSize = 16384u;
        verifyGpuVsCpu(runner, "Balanced-L5 16KB blocks", text, o);
    }

    // 3. Structured (ByteShuffle 2/4/8/16B, DeltaZigZag, BitPackRle, Auto)
    {
        std::vector<float> f32(49152u);
        for (size_t i = 0u; i < f32.size(); ++i) {
            f32[i] = 42.0f + std::sin(static_cast<float>(i) * 0.005f) * 10.0f;
        }
        std::span<const uint8_t> f32Bytes(reinterpret_cast<const uint8_t*>(f32.data()), f32.size() * 4u);

        std::vector<double> f64(24576u);
        for (size_t i = 0u; i < f64.size(); ++i) {
            f64[i] = 6'371'000.0 + static_cast<double>(i) * 0.25;
        }
        std::span<const uint8_t> f64Bytes(reinterpret_cast<const uint8_t*>(f64.data()), f64.size() * 8u);

        std::vector<uint32_t> indices(49152u);
        uint32_t v = 100u;
        for (size_t i = 0u; i < indices.size(); ++i) {
            v += static_cast<uint32_t>((i % 5u) + 1u);
            indices[i] = v;
        }
        std::span<const uint8_t> idxBytes(reinterpret_cast<const uint8_t*>(indices.data()), indices.size() * 4u);

        cyfold::CompressOptions o{};
        o.profile = cyfold::Profile::Structured;
        o.level = 5u;
        o.structuredStride = 4u;
        o.structuredFilterMask = static_cast<uint8_t>(cyfold::StructuredFilter::Auto);
        verifyGpuVsCpu(runner, "Structured Float32 Auto (stride 4)", f32Bytes, o);

        o.structuredStride = 8u;
        verifyGpuVsCpu(runner, "Structured Double64 LWC Auto (stride 8)", f64Bytes, o);

        o.structuredStride = 16u;
        o.structuredFilterMask = cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::ByteShuffle;
        verifyGpuVsCpu(runner, "Structured Vec4 Delta+Shuffle (stride 16)", f32Bytes, o);

        o.structuredStride = 2u;
        o.structuredFilterMask = cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::BitPackRle;
        verifyGpuVsCpu(runner, "Structured U16 Delta+BitPackRle (stride 2)", idxBytes, o);

        o.structuredStride = 4u;
        o.structuredFilterMask = cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::BitPackRle;
        verifyGpuVsCpu(runner, "Structured U32 Delta+BitPackRle (stride 4)", idxBytes, o);
    }

    // 4. Texture (BC1, BC4, BC5, BC7, ASTC lossless + BC1 RDO)
    {
        std::vector<uint8_t> tex(131072u);
        for (size_t i = 0u; i < tex.size(); ++i) {
            tex[i] = static_cast<uint8_t>(((i / 16u) * 3u + (i % 16u) * 11u) & 0xFFu);
        }

        const cyfold::TextureFormat fmts[] = {
            cyfold::TextureFormat::BC1,
            cyfold::TextureFormat::BC4,
            cyfold::TextureFormat::BC5,
            cyfold::TextureFormat::BC7,
            cyfold::TextureFormat::ASTC,
        };
        for (auto fmt : fmts) {
            cyfold::CompressOptions o{};
            o.profile = cyfold::Profile::Texture;
            o.level = 5u;
            o.textureFormat = fmt;
            o.rdoLambda = 0.0f;
            std::string label = std::string("Texture Lossless ") + std::string(cyfold::textureFormatName(fmt));
            verifyGpuVsCpu(runner, label.c_str(), tex, o, true);
        }

        // Texture BC1 RDO: GPU output must match CPU decoded output bit-for-bit!
        cyfold::CompressOptions rdo{};
        rdo.profile = cyfold::Profile::Texture;
        rdo.level = 5u;
        rdo.textureFormat = cyfold::TextureFormat::BC1;
        rdo.rdoLambda = 1.5f;
        verifyGpuVsCpu(runner, "Texture BC1 RDO (GPU == CPU exact)", tex, rdo, false);
    }

    // Check 0 Vulkan Validation Layer errors!
    const uint32_t valErrs = runner.validationErrorCount();
    if (valErrs > 0u) {
        for (const auto& m : runner.validationMessages()) {
            std::cerr << "  [VK VALIDATION] " << m << "\n";
        }
    }
    CHECK(valErrs == 0u);
    runner.shutdown();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] GpuParityRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] GpuParityRegression PASSED (GPU == CPU bit-exact on all 4 profiles, 0 validation errors).\n";
    return 0;
}

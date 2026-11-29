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

// ---------------------------------------------------------------------------------------------
// Hand-built .cyfold v1 frames (valid container, crafted block payloads)
// ---------------------------------------------------------------------------------------------
void putLe32(std::vector<uint8_t>& v, size_t off, uint32_t x) {
    v[off + 0u] = static_cast<uint8_t>(x & 0xFFu);
    v[off + 1u] = static_cast<uint8_t>((x >> 8u) & 0xFFu);
    v[off + 2u] = static_cast<uint8_t>((x >> 16u) & 0xFFu);
    v[off + 3u] = static_cast<uint8_t>((x >> 24u) & 0xFFu);
}

void appendLe32(std::vector<uint8_t>& v, uint32_t x) {
    v.resize(v.size() + 4u);
    putLe32(v, v.size() - 4u, x);
}

struct CraftedBlock {
    uint32_t mode = 0u;
    std::vector<uint8_t> payload;
    uint32_t uncompressedSize = 0u;
    std::vector<uint8_t> plain; // expected decoded bytes (for checksums); may be empty for malicious blocks
};

// Lays out header (48 B) + directory + 4-byte aligned payloads; passes the current inspectFrame
// (header checksum, contiguous offsets, in-bounds payloads) with correct block/frame XXH64s.
std::vector<uint8_t> buildFrame(const std::vector<CraftedBlock>& blocks, uint32_t blockSize, uint8_t profile = 0u) {
    const size_t dirOff = sizeof(cyfold::gpu::FrameHeader);
    size_t payloadOff = dirOff + blocks.size() * sizeof(cyfold::gpu::BlockDesc);
    std::vector<uint8_t> frame(payloadOff, 0u);
    std::vector<uint8_t> allPlain;
    uint64_t uncompOff = 0u;
    for (size_t i = 0u; i < blocks.size(); ++i) {
        const CraftedBlock& b = blocks[i];
        payloadOff = (frame.size() + 3u) & ~size_t{3u};
        frame.resize(payloadOff, 0u);
        frame.insert(frame.end(), b.payload.begin(), b.payload.end());
        std::vector<uint8_t> plain = b.plain;
        plain.resize(b.uncompressedSize, 0u);
        const size_t e = dirOff + i * sizeof(cyfold::gpu::BlockDesc);
        putLe32(frame, e + 0u, static_cast<uint32_t>(payloadOff));
        putLe32(frame, e + 4u, 0u);
        putLe32(frame, e + 8u, static_cast<uint32_t>(b.payload.size()));
        putLe32(frame, e + 12u, b.uncompressedSize);
        putLe32(frame, e + 16u, static_cast<uint32_t>(uncompOff));
        putLe32(frame, e + 20u, 0u);
        putLe32(frame, e + 24u, b.mode);
        putLe32(frame, e + 28u, static_cast<uint32_t>(cyfold::xxh64(plain.data(), plain.size())));
        uncompOff += b.uncompressedSize;
        allPlain.insert(allPlain.end(), plain.begin(), plain.end());
    }
    const uint64_t frameHash = cyfold::xxh64(allPlain.data(), allPlain.size());
    const uint32_t flags = cyfold::kFrameFlagHasFrameChecksum | cyfold::kFrameFlagHasBlockChecksums;
    putLe32(frame, 0u, cyfold::gpu::kFrameMagic0);
    putLe32(frame, 4u, cyfold::gpu::kFrameMagic1);
    putLe32(frame, 8u, static_cast<uint32_t>(uncompOff));
    putLe32(frame, 12u, static_cast<uint32_t>(uncompOff >> 32u));
    putLe32(frame, 16u, blockSize);
    putLe32(frame, 20u, static_cast<uint32_t>(blocks.size()));
    putLe32(frame, 24u, static_cast<uint32_t>(profile) | (5u << 8u) | (flags << 16u));
    putLe32(frame, 28u, 0u);
    putLe32(frame, 32u, static_cast<uint32_t>(frameHash));
    putLe32(frame, 36u, static_cast<uint32_t>(frameHash >> 32u));
    putLe32(frame, 40u, static_cast<uint32_t>(dirOff));
    putLe32(frame, 44u, static_cast<uint32_t>(cyfold::xxh64(frame.data(), 44u)));
    return frame;
}

// Extracts the (single) block of a frame produced by cyfold::compress.
CraftedBlock extractSingleBlock(const std::vector<uint8_t>& frame, std::span<const uint8_t> plain) {
    CraftedBlock out{};
    auto info = cyfold::inspectFrame(frame);
    if (!info.isOk() || info.value().blockCount != 1u) {
        return out;
    }
    const cyfold::gpu::BlockDesc& d = info.value().blocks[0];
    out.mode = d.blockCodecMode;
    out.uncompressedSize = d.uncompressedSize;
    out.payload.assign(frame.begin() + d.compressedOffsetLo, frame.begin() + d.compressedOffsetLo + d.compressedSize);
    out.plain.assign(plain.begin(), plain.end());
    return out;
}

CraftedBlock structuredBlock(
    uint32_t filterMask, uint32_t stride, uint32_t innerMode, uint32_t filteredSize,
    const std::vector<uint8_t>& inner, uint32_t uncompressedSize, std::vector<uint8_t> plain = {}) {
    CraftedBlock b{};
    b.mode = cyfold::gpu::kBlockModeStructured;
    appendLe32(b.payload, filterMask);
    appendLe32(b.payload, stride);
    appendLe32(b.payload, innerMode);
    appendLe32(b.payload, filteredSize);
    b.payload.insert(b.payload.end(), inner.begin(), inner.end());
    b.uncompressedSize = uncompressedSize;
    b.plain = std::move(plain);
    return b;
}

CraftedBlock textureBlock(
    uint32_t fmt, uint32_t texBlockCount, uint32_t innerMode, const std::vector<uint8_t>& inner,
    uint32_t uncompressedSize) {
    CraftedBlock b{};
    b.mode = cyfold::gpu::kBlockModeTexture;
    appendLe32(b.payload, fmt);
    appendLe32(b.payload, texBlockCount);
    appendLe32(b.payload, innerMode);
    appendLe32(b.payload, 0u);
    b.payload.insert(b.payload.end(), inner.begin(), inner.end());
    b.uncompressedSize = uncompressedSize;
    return b;
}

// Malicious frame: the CPU decoder must reject it and the GPU must report the expected shader error
// code (checksums disabled so the rejection comes from the shader, not the host verification).
void expectGpuReject(
    cyfold::gpu::VulkanRunner& runner,
    const char* label,
    const std::vector<uint8_t>& frame,
    const char* expectedCode,
    bool expectCpuReject = true) {
    if (expectCpuReject) {
        auto cpuRes = cyfold::decompress(frame);
        CHECK(!cpuRes.isOk());
        if (cpuRes.isOk()) {
            std::cerr << "  CPU unexpectedly accepted " << label << "\n";
        }
    }
    cyfold::DecodeLimits noChecksums{};
    noChecksums.verifyBlockChecksums = false;
    noChecksums.verifyFrameChecksum = false;
    std::vector<uint8_t> gpuOut;
    const cyfold::Status st = runner.decompressFrame(frame, gpuOut, nullptr, noChecksums);
    CHECK(!st.isOk());
    CHECK(gpuOut.empty());
    CHECK(!runner.deviceLost());
    const std::string msg = st.toString();
    const bool codeOk = (expectedCode == nullptr) || (msg.find(expectedCode) != std::string::npos);
    CHECK(codeOk);
    std::cout << (codeOk && !st.isOk() ? "[GPU REJECT OK] " : "[GPU REJECT ??] ") << label << " -> " << msg << "\n";
}

void expectGpuMatchesCpu(cyfold::gpu::VulkanRunner& runner, const char* label, const std::vector<uint8_t>& frame,
                         uint32_t minDispatches = 1u) {
    auto cpuRes = cyfold::decompress(frame);
    CHECK(cpuRes.isOk());
    if (!cpuRes.isOk()) {
        std::cerr << "  CPU decompress failed for " << label << ": " << cpuRes.status().toString() << "\n";
        return;
    }
    std::vector<uint8_t> gpuOut;
    cyfold::gpu::GpuDecodeStats stats{};
    const cyfold::Status st = runner.decompressFrame(frame, gpuOut, &stats);
    CHECK(st.isOk());
    if (!st.isOk()) {
        std::cerr << "  GPU decompress failed for " << label << ": " << st.toString() << "\n";
        return;
    }
    const bool exact = (gpuOut == cpuRes.value());
    CHECK(exact);
    CHECK(stats.dispatchCount >= minDispatches);
    std::cout << (exact ? "[GPU==CPU BIT-EXACT] " : "[GPU!=CPU MISMATCH] ") << label
              << " | blocks=" << stats.blockCount << " | dispatches=" << stats.dispatchCount << "\n";
}

std::vector<uint8_t> makeU16HighEntropy(size_t bytes) {
    std::vector<uint8_t> out(bytes);
    uint32_t x = 0x12345678u;
    for (size_t i = 0u; i + 1u < bytes; i += 2u) {
        x = x * 1664525u + 1013904223u;
        const uint16_t v = static_cast<uint16_t>(0x8000u | ((x >> 16u) & 0x7FFFu)); // bit width 16 everywhere
        out[i] = static_cast<uint8_t>(v & 0xFFu);
        out[i + 1u] = static_cast<uint8_t>(v >> 8u);
    }
    return out;
}

void runPlanSplittingTests() {
    // 32768 x 64 KiB Balanced/Structured blocks: the old single-dispatch plan asked for 8 GiB of scratch.
    constexpr uint32_t kBlocks = 32768u;
    cyfold::FrameInfo info{};
    info.blockSize = 65536u;
    info.blockCount = kBlocks;
    info.uncompressedSize = static_cast<uint64_t>(kBlocks) * 65536ULL;
    info.directoryOffset = 48u;
    info.blocks.resize(kBlocks);
    const size_t dirEnd = 48u + static_cast<size_t>(kBlocks) * 32u;
    for (uint32_t i = 0u; i < kBlocks; ++i) {
        cyfold::gpu::BlockDesc& d = info.blocks[i];
        d.compressedOffsetLo = static_cast<uint32_t>(dirEnd);
        d.compressedSize = 16u;
        d.uncompressedSize = 65536u;
        d.uncompressedOffsetLo = i * 65536u;
        d.blockCodecMode = (i % 3u == 0u) ? cyfold::gpu::kBlockModeStructured : cyfold::gpu::kBlockModeBalanced;
    }
    std::vector<uint8_t> fakeFrame(dirEnd + 16u, 0u);

    auto planRes = cyfold::buildGpuDispatchPlanFromInfo(fakeFrame, info, cyfold::GpuPlanOptions{});
    CHECK(planRes.isOk());
    if (!planRes.isOk()) return;
    const auto& plan = planRes.value();
    CHECK(plan.requiredScratchBytes <= cyfold::kGpuDefaultMaxScratchBytesPerDispatch);
    CHECK(plan.dispatches.size() > 2u);
    uint64_t coveredRans = 0u;
    uint64_t coveredStruct = 0u;
    for (const auto& d : plan.dispatches) {
        CHECK(d.groupCountX >= 1u && d.groupCountX <= cyfold::kGpuDefaultMaxGroupsPerDispatch);
        CHECK(static_cast<uint64_t>(d.groupCountX) * cyfold::kGpuScratchBytesPerBlock <= plan.requiredScratchBytes);
        CHECK(d.pushConstants.blockCount == kBlocks);
        CHECK(d.pushConstants.scratchStrideBytes == cyfold::kGpuScratchBytesPerBlock);
        if (d.shader == cyfold::GpuDecodeShader::DecodeRans32) coveredRans += d.groupCountX;
        if (d.shader == cyfold::GpuDecodeShader::DecodeStructured) coveredStruct += d.groupCountX;
    }
    // Each shader's dispatches tile [first, last] of its blocks contiguously.
    CHECK(coveredRans == kBlocks - 1u);   // blocks 1 .. 32767
    CHECK(coveredStruct == kBlocks - 1u); // blocks 0 .. 32766 (last multiple of 3)
    std::cout << "[PLAN OK] 32768 mixed blocks -> " << plan.dispatches.size()
              << " dispatches, scratch=" << plan.requiredScratchBytes << " B\n";

    cyfold::GpuPlanOptions tiny{};
    tiny.maxScratchBytesPerDispatch = 1000u;
    CHECK(!cyfold::buildGpuDispatchPlanFromInfo(fakeFrame, info, tiny).isOk());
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

    std::cout << "[INFO] Vulkan GPU: " << runner.deviceName() << " | subgroup size = " << runner.subgroupSize()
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

    // 5. Crafted malicious frames: every one must be rejected by the shader (no OOB, no device loss).
    {
        constexpr uint32_t kBs = 16384u;
        constexpr uint32_t kOut = 4096u;
        const std::vector<uint8_t> inner64(64u, 0xABu);
        const std::vector<uint8_t> inner100(100u, 0x11u);

        // Structured header validation (defects 1 & 3).
        expectGpuReject(runner, "Structured filteredSize=0x7FFFFFF0 (inner StoredRaw)",
                        buildFrame({structuredBlock(0u, 4u, 0u, 0x7FFFFFF0u, inner64, kOut)}, kBs), "decode error 413");
        expectGpuReject(runner, "Structured BitPackRle filteredSize=69636",
                        buildFrame({structuredBlock(4u, 2u, 1u, 69636u, inner64, kOut)}, kBs), "decode error 413");
        expectGpuReject(runner, "Structured filterMask=0 with filteredSize < uncompressedSize",
                        buildFrame({structuredBlock(0u, 4u, 0u, 1024u, std::vector<uint8_t>(1024u, 7u), kOut)}, kBs),
                        "decode error 414");
        expectGpuReject(runner, "Structured inner StoredRaw innerSize != filteredSize",
                        buildFrame({structuredBlock(0u, 4u, 0u, kOut, inner100, kOut)}, kBs), "decode error 415");
        expectGpuReject(runner, "Structured invalid filterMask bit",
                        buildFrame({structuredBlock(0x10u, 4u, 0u, kOut, std::vector<uint8_t>(kOut, 1u), kOut)}, kBs),
                        "decode error 412");
        expectGpuReject(runner, "Structured invalid stride 3",
                        buildFrame({structuredBlock(0u, 3u, 0u, kOut, std::vector<uint8_t>(kOut, 1u), kOut)}, kBs),
                        "decode error 412");
        expectGpuReject(runner, "Structured BitPackRle stride 8 with filteredSize != size",
                        buildFrame({structuredBlock(4u, 8u, 0u, 4000u, std::vector<uint8_t>(4000u, 1u), kOut)}, kBs),
                        "decode error 416");
        expectGpuReject(runner, "Structured invalid innerMode 7",
                        buildFrame({structuredBlock(0u, 4u, 7u, kOut, inner64, kOut)}, kBs), "decode error 411");

        // 32-bit overflow in sub-stream bounds checks (defect 2).
        {
            CraftedBlock fast{};
            fast.mode = cyfold::gpu::kBlockModeFast;
            appendLe32(fast.payload, 0xFFFFFFF0u); // tokenCount
            appendLe32(fast.payload, 0x20u);       // literalCount
            appendLe32(fast.payload, 0u);          // matchCount
            appendLe32(fast.payload, 0u);          // extraLenBytes
            fast.payload.resize(64u, 0u);
            fast.uncompressedSize = kOut;
            expectGpuReject(runner, "Fast tokenCount overflow (16+tok+lit wraps)", buildFrame({fast}, kBs), "decode error 102");

            CraftedBlock fast2 = fast;
            putLe32(fast2.payload, 0u, 0u);
            putLe32(fast2.payload, 4u, 0u);
            putLe32(fast2.payload, 8u, 0x80000008u); // matchCount * 2 wraps to 16
            expectGpuReject(runner, "Fast matchCount*2 overflow", buildFrame({fast2}, kBs), "decode error 102");

            CraftedBlock bal{};
            bal.mode = cyfold::gpu::kBlockModeBalanced;
            for (uint32_t w : {0u, 0u, 0u, 0u, 48u, 0xFFFFFFF0u, 48u, 0u, 48u, 0u, 48u, 0u}) appendLe32(bal.payload, w);
            bal.payload.resize(64u, 0u);
            bal.uncompressedSize = kOut;
            expectGpuReject(runner, "Balanced offLit+szLit overflow", buildFrame({bal}, kBs), "decode error 303");

            CraftedBlock bal2 = bal;
            putLe32(bal2.payload, 12u, 0xFFFFFFF0u); // extraSize
            putLe32(bal2.payload, 20u, 0u);          // szLit
            putLe32(bal2.payload, 44u, 16u);         // szOC -> offExtra = 64
            expectGpuReject(runner, "Balanced offExtra+extraSize overflow", buildFrame({bal2}, kBs), "decode error 304");

            // The same Balanced payload as a Structured inner codec and as a Texture inner codec.
            std::vector<uint8_t> innerBal(bal.payload);
            expectGpuReject(runner, "Structured inner Balanced overflow",
                            buildFrame({structuredBlock(0u, 4u, 2u, kOut, innerBal, kOut)}, kBs), "decode error 303");
            expectGpuReject(runner, "Texture inner Balanced overflow",
                            buildFrame({textureBlock(0u, 0u, 2u, innerBal, kOut)}, kBs), "decode error 303");
        }

        // StoredRaw compressedSize != uncompressedSize in Balanced / Structured / Texture frames (defect 3).
        {
            CraftedBlock raw{};
            raw.mode = cyfold::gpu::kBlockModeStoredRaw;
            raw.payload = inner100;
            raw.uncompressedSize = kOut;
            for (uint8_t profile : {uint8_t{1u}, uint8_t{2u}, uint8_t{3u}}) {
                const std::string label = "StoredRaw size mismatch in profile " + std::to_string(profile) + " frame";
                expectGpuReject(runner, label.c_str(), buildFrame({raw}, kBs, profile), "decode error 2 ");
            }
        }

        // Texture header validation (defect 3).
        expectGpuReject(runner, "Texture format 5",
                        buildFrame({textureBlock(5u, 0u, 0u, std::vector<uint8_t>(kOut, 3u), kOut)}, kBs, 3u),
                        "decode error 503");
        expectGpuReject(runner, "Texture inner StoredRaw size mismatch",
                        buildFrame({textureBlock(0u, 0u, 0u, inner100, kOut)}, kBs, 3u), "decode error 504");
        expectGpuReject(runner, "Texture texBlockCount*8 overflow",
                        buildFrame({textureBlock(0u, 0x20000000u, 0u, std::vector<uint8_t>(kOut, 3u), kOut)}, kBs, 3u),
                        "decode error 502");

        // Non-final block not a multiple of 4 bytes -> unaligned output offset (CPU still accepts this
        // today; inspectFrame is being tightened to require non-final blocks == blockSize).
        {
            CraftedBlock b0{};
            b0.mode = cyfold::gpu::kBlockModeStoredRaw;
            b0.payload.assign(10001u, 0x5Au);
            b0.uncompressedSize = 10001u;
            b0.plain = b0.payload;
            CraftedBlock b1{};
            b1.mode = cyfold::gpu::kBlockModeStoredRaw;
            b1.payload.assign(9999u, 0xA5u);
            b1.uncompressedSize = 9999u;
            b1.plain = b1.payload;
            const std::vector<uint8_t> frame = buildFrame({b0, b1}, kBs);
            // Rejected either by the (tightened) inspectFrame or by the GPU plan's alignment check.
            expectGpuReject(runner, "Unaligned uncompressedOffset (non-final block of 10001 B)", frame, nullptr, false);
            // The plan check itself, independent of inspectFrame (synthetic FrameInfo).
            cyfold::FrameInfo info{};
            info.blockSize = kBs;
            info.blockCount = 2u;
            info.uncompressedSize = 20000u;
            info.directoryOffset = 48u;
            info.blocks.resize(2u);
            info.blocks[0].compressedOffsetLo = 112u;
            info.blocks[0].compressedSize = 10001u;
            info.blocks[0].uncompressedSize = 10001u;
            info.blocks[1].compressedOffsetLo = 10116u;
            info.blocks[1].compressedSize = 9999u;
            info.blocks[1].uncompressedSize = 9999u;
            info.blocks[1].uncompressedOffsetLo = 10001u;
            auto planRes = cyfold::buildGpuDispatchPlanFromInfo(frame, info, cyfold::GpuPlanOptions{});
            CHECK(!planRes.isOk() && planRes.status().code == cyfold::ErrorCode::CorruptedHeader);
            info.directoryOffset = 50u;
            info.blocks[0].uncompressedSize = 10000u;
            info.blocks[1].uncompressedOffsetLo = 10000u;
            CHECK(!cyfold::buildGpuDispatchPlanFromInfo(frame, info, cyfold::GpuPlanOptions{}).isOk());
            info.directoryOffset = 48u;
            info.blocks[1].uncompressedOffsetHi = 1u;
            CHECK(!cyfold::buildGpuDispatchPlanFromInfo(frame, info, cyfold::GpuPlanOptions{}).isOk());
            info.blocks[1].uncompressedOffsetHi = 0u;
            CHECK(cyfold::buildGpuDispatchPlanFromInfo(frame, info, cyfold::GpuPlanOptions{}).isOk());
        }

        CHECK(!runner.deviceLost());
    }

    // 6. Multi-dispatch: tiny per-dispatch caps force many dispatches per shader (defect 5).
    {
        cyfold::gpu::VulkanRunner small;
        cyfold::gpu::VulkanRunnerConfig smallCfg = cfg;
        smallCfg.maxGroupsPerDispatch = 3u;
        smallCfg.maxScratchBytesPerDispatch = 2u * cyfold::kGpuScratchBytesPerBlock;
        auto smallInit = small.initialize(smallCfg);
        CHECK(smallInit.isOk());
        if (smallInit.isOk()) {
            cyfold::CompressOptions o{};
            o.blockSize = 16384u;
            o.level = 5u;
            o.profile = cyfold::Profile::Balanced;
            expectGpuMatchesCpu(small, "Multi-dispatch Balanced 17 x 16KB (2 groups/dispatch)",
                                cyfold::compress(text, o).value(), 8u);
            o.profile = cyfold::Profile::Fast;
            expectGpuMatchesCpu(small, "Multi-dispatch Fast 17 x 16KB (3 groups/dispatch)",
                                cyfold::compress(text, o).value(), 6u);
            std::vector<float> f32(65536u);
            for (size_t i = 0u; i < f32.size(); ++i) {
                f32[i] = 3.0f + static_cast<float>(i % 97u) * 0.125f;
            }
            std::span<const uint8_t> f32Bytes(reinterpret_cast<const uint8_t*>(f32.data()), f32.size() * 4u);
            o.profile = cyfold::Profile::Structured;
            o.structuredStride = 4u;
            expectGpuMatchesCpu(small, "Multi-dispatch Structured 16 x 16KB (2 groups/dispatch)",
                                cyfold::compress(f32Bytes, o).value(), 8u);
            const uint32_t smallValErrs = small.validationErrorCount();
            CHECK(smallValErrs == 0u);
            small.shutdown();
        }
    }

    // 7. Mixed block modes in one frame (StoredRaw/Fast/Balanced/Structured/Texture): per-mode routing.
    std::vector<uint8_t> mixedFrame;
    {
        constexpr uint32_t kBs = 16384u;
        std::vector<CraftedBlock> blocks;
        auto addChunk = [&](std::span<const uint8_t> chunk, cyfold::CompressOptions o) {
            o.blockSize = kBs;
            auto f = cyfold::compress(chunk, o);
            CHECK(f.isOk());
            if (f.isOk()) blocks.push_back(extractSingleBlock(f.value(), chunk));
        };
        std::vector<float> f32(kBs / 4u);
        for (size_t i = 0u; i < f32.size(); ++i) f32[i] = 1.0f + static_cast<float>(i) * 0.5f;
        std::vector<uint8_t> texChunk(kBs);
        for (size_t i = 0u; i < texChunk.size(); ++i) texChunk[i] = static_cast<uint8_t>(((i / 16u) * 5u + (i % 16u) * 7u) & 0xFFu);

        cyfold::CompressOptions o{};
        o.profile = cyfold::Profile::Balanced;
        addChunk(std::span<const uint8_t>(text.data(), kBs), o);
        o.profile = cyfold::Profile::Fast;
        addChunk(std::span<const uint8_t>(text.data() + kBs, kBs), o);
        o.profile = cyfold::Profile::Structured;
        o.structuredStride = 4u;
        addChunk(std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(f32.data()), kBs), o);
        o.profile = cyfold::Profile::Texture;
        o.textureFormat = cyfold::TextureFormat::BC7;
        addChunk(texChunk, o);
        o.profile = cyfold::Profile::Fast;
        addChunk(std::span<const uint8_t>(randData.data(), kBs), o); // incompressible -> StoredRaw
        o.profile = cyfold::Profile::Balanced;
        addChunk(std::span<const uint8_t>(text.data() + 3u * kBs, kBs), o);
        o.profile = cyfold::Profile::Fast;
        addChunk(std::span<const uint8_t>(text.data() + 4u * kBs, 5003u), o); // short final block

        uint32_t modeMask = 0u;
        for (const auto& b : blocks) modeMask |= 1u << (b.mode & 0xFFu);
        CHECK(modeMask == 0x1Fu); // all five block modes present
        mixedFrame = buildFrame(blocks, kBs, 0u);
        expectGpuMatchesCpu(runner, "Mixed-mode frame (Raw+Fast+Balanced+Structured+Texture)", mixedFrame, 4u);

        // Corrupt one stored block checksum: the GPU path must now fail the host-side XXH64 check (defect 6).
        std::vector<uint8_t> badCrc = mixedFrame;
        badCrc[48u + 2u * 32u + 28u] ^= 0x01u;
        CHECK(!cyfold::decompress(badCrc).isOk());
        std::vector<uint8_t> gpuOut;
        const cyfold::Status crcSt = runner.decompressFrame(badCrc, gpuOut);
        CHECK(!crcSt.isOk() && crcSt.code == cyfold::ErrorCode::ChecksumMismatch);
        cyfold::DecodeLimits noBlockCrc{};
        noBlockCrc.verifyBlockChecksums = false;
        CHECK(runner.decompressFrame(badCrc, gpuOut, nullptr, noBlockCrc).isOk());
    }

    // 8. Expanding BitPackRle (filteredSize > uncompressedSize) with inner Balanced / Fast / StoredRaw (defect 7).
    {
        constexpr uint32_t kBs = 16384u;
        const std::vector<uint8_t> plain = makeU16HighEntropy(kBs);
        std::vector<uint8_t> filtered;
        cyfold::bitPackRleEncode(plain, 2u, filtered);
        CHECK(filtered.size() > plain.size());
        const auto fsz = static_cast<uint32_t>(filtered.size());

        std::vector<uint8_t> balPayload;
        CHECK(cyfold::encodeBalancedBlock(filtered, 5u, balPayload).isOk());
        std::vector<uint8_t> fastPayload;
        CHECK(cyfold::encodeFastBlock(filtered, 5u, fastPayload).isOk());

        const std::vector<CraftedBlock> blocks = {
            structuredBlock(cyfold::gpu::kStructuredFilterBitPackRle, 2u, cyfold::gpu::kBlockModeBalanced, fsz,
                            balPayload, kBs, plain),
            structuredBlock(cyfold::gpu::kStructuredFilterBitPackRle, 2u, cyfold::gpu::kBlockModeFast, fsz,
                            fastPayload, kBs, plain),
            structuredBlock(cyfold::gpu::kStructuredFilterBitPackRle, 2u, cyfold::gpu::kBlockModeStoredRaw, fsz,
                            filtered, kBs, plain),
        };
        const std::vector<uint8_t> frame = buildFrame(blocks, kBs, 2u);
        auto cpuRes = cyfold::decompress(frame);
        CHECK(cpuRes.isOk());
        if (cpuRes.isOk()) {
            CHECK(cpuRes.value().size() == 3u * plain.size());
            CHECK(std::memcmp(cpuRes.value().data(), plain.data(), plain.size()) == 0);
        }
        expectGpuMatchesCpu(runner, "Structured expanding BitPackRle (filtered 16640 > 16384) inner Balanced/Fast/Raw",
                            frame);

        // Largest legal staging size: 64 KiB block expanded to 66560 B (inner StoredRaw).
        const std::vector<uint8_t> plain64 = makeU16HighEntropy(65536u);
        std::vector<uint8_t> filtered64;
        cyfold::bitPackRleEncode(plain64, 2u, filtered64);
        const std::vector<uint8_t> frame64 = buildFrame(
            {structuredBlock(cyfold::gpu::kStructuredFilterBitPackRle, 2u, cyfold::gpu::kBlockModeStoredRaw,
                             static_cast<uint32_t>(filtered64.size()), filtered64, 65536u, plain64)},
            65536u, 2u);
        expectGpuMatchesCpu(runner, "Structured expanding BitPackRle 64KB -> 66560 B staging (inner Raw)", frame64);
    }

    // 9. Dispatch plan splitting / budget limits (host only).
    runPlanSplittingTests();

    // Runner still healthy after all malicious frames.
    CHECK(!runner.deviceLost());
    {
        cyfold::CompressOptions o{};
        o.profile = cyfold::Profile::Balanced;
        verifyGpuVsCpu(runner, "Balanced-L5 after malicious frames", text, o);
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

#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] DomainRegression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void testByteShuffleSimdParity() {
    const uint32_t strides[] = {2u, 4u, 8u, 16u};
    const size_t sizes[] = {0u, 1u, 15u, 64u, 1027u, 65536u};

    const cyfold::SimdBackend backends[] = {
        cyfold::SimdBackend::Scalar,
        cyfold::SimdBackend::Avx2,
        cyfold::SimdBackend::Avx512,
        cyfold::SimdBackend::Neon,
    };

    for (uint32_t stride : strides) {
        for (size_t sz : sizes) {
            std::vector<uint8_t> src(sz);
            for (size_t i = 0u; i < sz; ++i) {
                src[i] = static_cast<uint8_t>((i * 53u + 11u) & 0xFFu);
            }

            std::vector<uint8_t> refShuf(sz, 0u);
            cyfold::byteShuffleScalar(src.data(), refShuf.data(), sz, stride);

            for (auto b : backends) {
                if (!cyfold::isSimdBackendSupported(b)) {
                    continue;
                }
                cyfold::setSimdBackendOverride(b);
                std::vector<uint8_t> shuf(sz, 0xCCu);
                std::vector<uint8_t> unshuf(sz, 0xDDu);
                cyfold::byteShuffle(src, shuf, stride);
                CHECK(shuf == refShuf);
                cyfold::byteUnshuffle(shuf, unshuf, stride);
                CHECK(unshuf == src);
            }
            cyfold::setSimdBackendOverride(cyfold::SimdBackend::Automatic);
        }
    }
}

void testStructuredGainOnFloat32Double64AndIndices() {
    // 1. Smooth float32 SoA positions (131072 bytes = 32768 floats)
    std::vector<float> floats(32768u);
    for (size_t i = 0u; i < floats.size(); ++i) {
        floats[i] = 100.0f + std::sin(static_cast<float>(i) * 0.002f) * 2.5f +
                    static_cast<float>(i & 7u) * 0.001f;
    }
    const std::span<const uint8_t> floatBytes(
        reinterpret_cast<const uint8_t*>(floats.data()), floats.size() * sizeof(float));

    cyfold::CompressOptions balOpts{};
    balOpts.profile = cyfold::Profile::Balanced;
    balOpts.level = 5u;
    auto balFloat = cyfold::compress(floatBytes, balOpts);
    CHECK(balFloat.isOk());

    cyfold::CompressOptions structF32{};
    structF32.profile = cyfold::Profile::Structured;
    structF32.level = 5u;
    structF32.structuredStride = 4u;
    structF32.structuredFilterMask = static_cast<uint8_t>(cyfold::StructuredFilter::Auto);
    auto stFloat = cyfold::compress(floatBytes, structF32);
    CHECK(stFloat.isOk());
    auto decFloat = cyfold::decompress(stFloat.value());
    CHECK(decFloat.isOk());
    CHECK(std::memcmp(decFloat.value().data(), floatBytes.data(), floatBytes.size()) == 0);
    std::cout << "[INFO] Float32 128KB: Balanced=" << balFloat.value().size()
              << " Structured=" << stFloat.value().size() << "\n";
    CHECK(stFloat.value().size() < balFloat.value().size());

    // 2. Double64 LWC planetary coordinates (131072 bytes = 16384 doubles)
    std::vector<double> lwc(16384u);
    for (size_t i = 0u; i < lwc.size(); ++i) {
        lwc[i] = 6'371'000.0 + static_cast<double>(i) * 0.125 + std::cos(static_cast<double>(i) * 0.01) * 0.01;
    }
    const std::span<const uint8_t> lwcBytes(
        reinterpret_cast<const uint8_t*>(lwc.data()), lwc.size() * sizeof(double));

    auto balLwc = cyfold::compress(lwcBytes, balOpts);
    CHECK(balLwc.isOk());

    cyfold::CompressOptions structF64 = structF32;
    structF64.structuredStride = 8u;
    auto stLwc = cyfold::compress(lwcBytes, structF64);
    CHECK(stLwc.isOk());
    auto decLwc = cyfold::decompress(stLwc.value());
    CHECK(decLwc.isOk());
    CHECK(std::memcmp(decLwc.value().data(), lwcBytes.data(), lwcBytes.size()) == 0);
    std::cout << "[INFO] Double64 LWC 128KB: Balanced=" << balLwc.value().size()
              << " Structured=" << stLwc.value().size() << "\n";
    CHECK(stLwc.value().size() < balLwc.value().size());

    // 3. Monotonic uint32 triangle index buffer (131072 bytes = 32768 uint32s)
    std::vector<uint32_t> indices(32768u);
    uint32_t v = 1000u;
    for (size_t i = 0u; i < indices.size(); ++i) {
        v += static_cast<uint32_t>((i % 3u == 0u) ? 1u : ((i % 7u) + 1u));
        indices[i] = v;
    }
    const std::span<const uint8_t> idxBytes(
        reinterpret_cast<const uint8_t*>(indices.data()), indices.size() * sizeof(uint32_t));

    auto balIdx = cyfold::compress(idxBytes, balOpts);
    CHECK(balIdx.isOk());
    auto stIdx = cyfold::compress(idxBytes, structF32);
    CHECK(stIdx.isOk());
    auto decIdx = cyfold::decompress(stIdx.value());
    CHECK(decIdx.isOk());
    CHECK(std::memcmp(decIdx.value().data(), idxBytes.data(), idxBytes.size()) == 0);
    std::cout << "[INFO] UInt32 Indices 128KB: Balanced=" << balIdx.value().size()
              << " Structured=" << stIdx.value().size() << "\n";
    CHECK(stIdx.value().size() < balIdx.value().size());

    // 4. Explicit stride 16 (SoA float4) and explicit BitPackRle round-trip
    cyfold::CompressOptions struct16 = structF32;
    struct16.structuredStride = 16u;
    auto st16 = cyfold::compress(floatBytes, struct16);
    CHECK(st16.isOk());
    auto dec16 = cyfold::decompress(st16.value());
    CHECK(dec16.isOk());
    CHECK(std::memcmp(dec16.value().data(), floatBytes.data(), floatBytes.size()) == 0);

    cyfold::CompressOptions explicitBitpack{};
    explicitBitpack.profile = cyfold::Profile::Structured;
    explicitBitpack.structuredStride = 4u;
    explicitBitpack.structuredFilterMask =
        cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::BitPackRle;
    auto stBp = cyfold::compress(idxBytes, explicitBitpack);
    CHECK(stBp.isOk());
    auto decBp = cyfold::decompress(stBp.value());
    CHECK(decBp.isOk());
    CHECK(std::memcmp(decBp.value().data(), idxBytes.data(), idxBytes.size()) == 0);
}

// Generates a realistic smooth synthetic BC1 texture (smooth color gradient + slight block jitter).
std::vector<uint8_t> makeSyntheticBc1(size_t blockCount) {
    std::vector<uint8_t> out(blockCount * 8u);
    for (size_t i = 0u; i < blockCount; ++i) {
        const uint32_t gx = static_cast<uint32_t>(i % 64u);
        const uint32_t gy = static_cast<uint32_t>(i / 64u);
        const uint32_t r0 = (gx / 2u) & 31u;
        const uint32_t g0 = ((gx + gy) / 2u) & 63u;
        const uint32_t b0 = (gy / 2u) & 31u;
        const uint32_t r1 = (r0 > 2u) ? (r0 - 2u) : 0u;
        const uint32_t g1 = (g0 > 4u) ? (g0 - 4u) : 0u;
        const uint32_t b1 = (b0 > 1u) ? (b0 - 1u) : 0u;
        const uint16_t c0 = static_cast<uint16_t>((r0 << 11u) | (g0 << 5u) | b0);
        const uint16_t c1 = static_cast<uint16_t>((r1 << 11u) | (g1 << 5u) | b1);
        const uint32_t idx = 0x55AA55AAu ^ static_cast<uint32_t>((i & 3u) * 0x01010101u);

        uint8_t* blk = out.data() + i * 8u;
        blk[0] = static_cast<uint8_t>(c0 & 0xFFu);
        blk[1] = static_cast<uint8_t>((c0 >> 8u) & 0xFFu);
        blk[2] = static_cast<uint8_t>(c1 & 0xFFu);
        blk[3] = static_cast<uint8_t>((c1 >> 8u) & 0xFFu);
        blk[4] = static_cast<uint8_t>(idx & 0xFFu);
        blk[5] = static_cast<uint8_t>((idx >> 8u) & 0xFFu);
        blk[6] = static_cast<uint8_t>((idx >> 16u) & 0xFFu);
        blk[7] = static_cast<uint8_t>((idx >> 24u) & 0xFFu);
    }
    return out;
}

std::vector<uint8_t> makeSyntheticBc5(size_t blockCount) {
    std::vector<uint8_t> out(blockCount * 16u);
    uint32_t rng = 0x9E3779B9u;
    for (size_t i = 0u; i < blockCount; ++i) {
        rng = rng * 1664525u + 1013904223u;
        uint8_t* blk = out.data() + i * 16u;
        const uint8_t baseR = static_cast<uint8_t>(120u + ((i / 16u) & 31u) + ((rng >> 28u) & 3u));
        const uint8_t baseG = static_cast<uint8_t>(110u + (((i / 24u) * 2u) & 31u) + ((rng >> 24u) & 3u));
        blk[0] = static_cast<uint8_t>(baseR + 6u);
        blk[1] = baseR;
        blk[8] = static_cast<uint8_t>(baseG + 5u);
        blk[9] = baseG;
        for (size_t b = 0u; b < 6u; ++b) {
            rng = rng * 1664525u + 1013904223u;
            blk[2u + b] = static_cast<uint8_t>(0x24u + ((rng >> 26u) & 7u));
            blk[10u + b] = static_cast<uint8_t>(0x49u + ((rng >> 22u) & 7u));
        }
    }
    return out;
}

std::vector<uint8_t> makeSyntheticBc7(size_t blockCount) {
    std::vector<uint8_t> out(blockCount * 16u, 0u);
    for (size_t i = 0u; i < blockCount; ++i) {
        uint8_t* blk = out.data() + i * 16u;
        // Mode 6 (byte 0 bit 6 set = 0x40)
        const uint64_t r0 = (40u + ((i / 4u) & 31u)) & 127u;
        const uint64_t r1 = (r0 > 4u) ? (r0 - 4u) : 0u;
        const uint64_t g0 = (50u + ((i / 8u) & 31u)) & 127u;
        const uint64_t g1 = (g0 > 4u) ? (g0 - 4u) : 0u;
        const uint64_t b0 = (60u + ((i / 16u) & 15u)) & 127u;
        const uint64_t b1 = (b0 > 2u) ? (b0 - 2u) : 0u;
        const uint64_t a0 = 127u;
        const uint64_t a1 = 127u;

        const uint64_t lo =
            0x40ULL |
            (r0 << 7u) | (r1 << 14u) |
            (g0 << 21u) | (g1 << 28u) |
            (b0 << 35u) | (b1 << 42u) |
            (a0 << 49u) | ((a1 & 0x7Fu) << 56u);
        const uint64_t hi = 0x123456789ABCDEF0ULL ^ ((static_cast<uint64_t>(i & 3u)) * 0x0101010101010101ULL);

        for (int b = 0; b < 8; ++b) {
            blk[b] = static_cast<uint8_t>((lo >> (b * 8)) & 0xFFu);
            blk[8 + b] = static_cast<uint8_t>((hi >> (b * 8)) & 0xFFu);
        }
    }
    return out;
}

void testTextureLosslessAndRdo() {
    const auto bc1 = makeSyntheticBc1(8192u); // 64 KB
    const auto bc5 = makeSyntheticBc5(4096u); // 64 KB
    const auto bc7 = makeSyntheticBc7(4096u); // 64 KB

    auto runFormatTest = [](cyfold::TextureFormat fmt, const std::vector<uint8_t>& tex, const char* label) {
        cyfold::CompressOptions balOpts{};
        balOpts.profile = cyfold::Profile::Balanced;
        balOpts.level = 5u;
        auto bal = cyfold::compress(tex, balOpts);
        CHECK(bal.isOk());

        // Lossless Texture Stream-Split
        cyfold::CompressOptions texLossless{};
        texLossless.profile = cyfold::Profile::Texture;
        texLossless.level = 5u;
        texLossless.textureFormat = fmt;
        texLossless.rdoLambda = 0.0f;

        auto compLossless = cyfold::compress(tex, texLossless);
        CHECK(compLossless.isOk());
        auto decLossless = cyfold::decompress(compLossless.value());
        CHECK(decLossless.isOk());
        CHECK(decLossless.value() == tex);

        // RDO Texture mode (controlled PSNR + size gain)
        cyfold::CompressOptions texRdo = texLossless;
        texRdo.rdoLambda = 1.5f;
        auto compRdo = cyfold::compress(tex, texRdo);
        CHECK(compRdo.isOk());
        auto decRdo = cyfold::decompress(compRdo.value());
        CHECK(decRdo.isOk());

        const auto metrics = cyfold::evaluateTextureQuality(fmt, tex, decRdo.value());
        std::cout << "[INFO] Texture " << label << " 64KB: Balanced=" << bal.value().size()
                  << " Lossless=" << compLossless.value().size()
                  << " RDO=" << compRdo.value().size()
                  << " PSNR=" << metrics.psnrDb << " dB\n";

        CHECK(compLossless.value().size() <= bal.value().size());
        CHECK(compRdo.value().size() <= compLossless.value().size());
        CHECK(metrics.psnrDb >= 32.0);
    };

    runFormatTest(cyfold::TextureFormat::BC1, bc1, "BC1");
    runFormatTest(cyfold::TextureFormat::BC5, bc5, "BC5");
    runFormatTest(cyfold::TextureFormat::BC7, bc7, "BC7");

    // Verify BC4 & ASTC lossless stream-split round-trip as well
    for (auto fmt : {cyfold::TextureFormat::BC4, cyfold::TextureFormat::ASTC}) {
        std::vector<uint8_t> synth(32768u);
        for (size_t i = 0u; i < synth.size(); ++i) {
            synth[i] = static_cast<uint8_t>(((i / 16u) + (i % 16u) * 7u) & 0xFFu);
        }
        cyfold::CompressOptions opts{};
        opts.profile = cyfold::Profile::Texture;
        opts.textureFormat = fmt;
        opts.rdoLambda = 0.0f;
        auto comp = cyfold::compress(synth, opts);
        CHECK(comp.isOk());
        auto dec = cyfold::decompress(comp.value());
        CHECK(dec.isOk());
        CHECK(dec.value() == synth);
    }
}

} // namespace

int main() {
    testByteShuffleSimdParity();
    testStructuredGainOnFloat32Double64AndIndices();
    testTextureLosslessAndRdo();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] DomainRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] DomainRegression PASSED (0 errors).\n";
    return 0;
}

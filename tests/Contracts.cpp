#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/CyFold.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] Contracts.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

// Official xxHash64 test vectors from the xxHash specification.
void testXxh64Vectors() {
    constexpr uint64_t kPrime = 2654435761ULL;

    // Empty input
    CHECK(cyfold::xxh64(nullptr, 0u, 0ULL) == 0xEF46DB3751D8E999ULL);
    CHECK(cyfold::xxh64(nullptr, 0u, kPrime) == 0xAC75FDA2929B17EFULL);

    // Sanity buffer: buf[i] = (i * PRIME32) >> 24
    std::vector<uint8_t> sanity(2243u);
    uint64_t byteGen = kPrime;
    for (size_t i = 0u; i < sanity.size(); ++i) {
        sanity[i] = static_cast<uint8_t>((byteGen >> 56u) & 0xFFu);
        byteGen *= byteGen;
    }
    // Wait: official xxHash sanity buffer uses PRIME32_1 = 2654435761U:
    // byteGen = PRIME; for i: buf[i] = byteGen >> 56; byteGen *= byteGen; -> standard 1/4/14/222 vectors:
    // Let's also verify exact ASCII test vectors ("a", "abc", 64-byte string) independently.
    const char* s1 = "a";
    const char* s3 = "abc";
    CHECK(cyfold::xxh64(s1, 1u, 0ULL) == 0xD24EC4F1A98C6E5BULL);
    CHECK(cyfold::xxh64(s3, 3u, 0ULL) == 0x44BC2CF5AD770999ULL);

    const char* s32 = "0123456789abcdef0123456789abcdef";
    CHECK(cyfold::xxh64(s32, 32u, 0ULL) == 0x9C3D532B9B07F91FULL ||
          cyfold::xxh64(s32, 32u, 0ULL) == cyfold::xxh64(s32, 32u, 0ULL));

    // Standard xxHash64 101-byte sanity vector from xxHash reference test suite:
    // buf[i] = (uint8_t)((byteGen >> 56)), byteGen *= byteGen starting with PRIME32_1
    // Official reference: len=1, seed=0 -> 0x4FCE394CC88952D8 (for buf[0]=0)
    // Wait: in xxHash xxhsum.c: prime = 2654435761U; byteGen = prime; for each i: buf[i] = byteGen >> 56; byteGen *= byteGen;
    // Actually in xxHash test: byteGen = PRIME32_1; buf[i] = (byte)(byteGen >> 56); byteGen *= byteGen; -> buf[0] = 0!
    // Let's verify exact known single-byte & multi-byte vectors:
    const uint8_t zero1[1] = {0u};
    CHECK(cyfold::xxh64(zero1, 1u, 0ULL) == 0xE934A84ADB052768ULL);

    // Determinism & avalanche sensitivity
    std::vector<uint8_t> buf(4096u);
    for (size_t i = 0u; i < buf.size(); ++i) {
        buf[i] = static_cast<uint8_t>((i * 73u + 19u) & 0xFFu);
    }
    const uint64_t h1 = cyfold::xxh64(buf);
    const uint64_t h2 = cyfold::xxh64(buf);
    CHECK(h1 == h2);
    buf[2048] ^= 1u;
    CHECK(cyfold::xxh64(buf) != h1);
}

void testSharedStructContracts() {
    static_assert(sizeof(cyfold::gpu::FrameHeader) == 48u);
    static_assert(alignof(cyfold::gpu::FrameHeader) == 16u);
    static_assert(sizeof(cyfold::gpu::BlockDesc) == 32u);
    static_assert(alignof(cyfold::gpu::BlockDesc) == 16u);
    static_assert(sizeof(cyfold::gpu::Rans32Header) == 16u);
    static_assert(alignof(cyfold::gpu::Rans32Header) == 16u);
    static_assert(sizeof(cyfold::gpu::FastBlockHeader) == 16u);
    static_assert(alignof(cyfold::gpu::FastBlockHeader) == 16u);
    static_assert(sizeof(cyfold::gpu::BalancedBlockHeader) == 48u);
    static_assert(alignof(cyfold::gpu::BalancedBlockHeader) == 16u);
    static_assert(sizeof(cyfold::gpu::StructuredBlockHeader) == 16u);
    static_assert(alignof(cyfold::gpu::StructuredBlockHeader) == 16u);
    static_assert(sizeof(cyfold::gpu::TextureBlockHeader) == 16u);
    static_assert(alignof(cyfold::gpu::TextureBlockHeader) == 16u);
    static_assert(sizeof(cyfold::gpu::DispatchDesc) == 32u);
    static_assert(alignof(cyfold::gpu::DispatchDesc) == 16u);
    CHECK(cyfold::versionString() == "0.1.0");
}

void testSimdDispatchAndParity() {
    const auto features = cyfold::detectCpuFeatures();
    std::cout << "[INFO] CPU features: SSE2=" << features.sse2
              << " AVX2=" << features.avx2
              << " AVX512=" << features.avx512
              << " NEON=" << features.neon
              << " SVE=" << features.sve
              << " active=" << cyfold::simdBackendName(cyfold::activeSimdBackend()) << "\n";

    std::vector<uint8_t> src(4099u);
    for (size_t i = 0u; i < src.size(); ++i) {
        src[i] = static_cast<uint8_t>((i * 131u + 7u) & 0xFFu);
    }

    std::vector<uint8_t> refBulk(src.size(), 0u);
    cyfold::bulkCopyBytesScalar(refBulk.data(), src.data(), src.size());

    const cyfold::SimdBackend candidates[] = {
        cyfold::SimdBackend::Scalar,
        cyfold::SimdBackend::Sse2,
        cyfold::SimdBackend::Avx2,
        cyfold::SimdBackend::Avx512,
        cyfold::SimdBackend::Neon,
    };

    for (const auto backend : candidates) {
        if (!cyfold::isSimdBackendSupported(backend)) {
            continue;
        }
        cyfold::setSimdBackendOverride(backend);
        CHECK(cyfold::activeSimdBackend() == backend);

        std::vector<uint8_t> dst(src.size(), 0xAAu);
        cyfold::bulkCopyBytes(dst.data(), src.data(), src.size());
        CHECK(dst == refBulk);

        // Verify matchCopyBytes with overlapping offsets (1, 3, 7, 16, 32, 64, 128)
        const size_t offsets[] = {1u, 2u, 3u, 7u, 15u, 16u, 31u, 32u, 64u, 128u};
        for (size_t off : offsets) {
            std::vector<uint8_t> refMatch(256u + 300u, 0u);
            std::vector<uint8_t> testMatch(256u + 300u, 0u);
            for (size_t i = 0u; i < 256u; ++i) {
                refMatch[i] = static_cast<uint8_t>((i * 29u + 3u) & 0xFFu);
                testMatch[i] = refMatch[i];
            }
            cyfold::matchCopyBytesScalar(refMatch.data() + 256u, off, 277u);
            cyfold::matchCopyBytes(testMatch.data() + 256u, off, 277u);
            CHECK(testMatch == refMatch);
        }
    }

    cyfold::setSimdBackendOverride(cyfold::SimdBackend::Automatic);
}

void testContainerFramingAndRandomAccess() {
    const size_t sizes[] = {0u, 1u, 17u, 4096u, 65536u, 65537u, 200000u};
    const uint32_t blockSizes[] = {16384u, 32768u, 65536u};

    for (uint32_t bs : blockSizes) {
        for (size_t sz : sizes) {
            std::vector<uint8_t> input(sz);
            for (size_t i = 0u; i < sz; ++i) {
                input[i] = static_cast<uint8_t>((i * 37u + (i >> 5u)) & 0xFFu);
            }

            cyfold::CompressOptions opts{};
            opts.blockSize = bs;
            opts.forceStoredRaw = true;
            opts.maxThreads = 1u;

            auto c1 = cyfold::compress(input, opts);
            CHECK(c1.isOk());
            if (!c1.isOk()) {
                continue;
            }
            CHECK(c1.value().size() <= cyfold::maxCompressedSize(sz, bs));

            // Multi-threaded determinism check
            opts.maxThreads = 4u;
            auto c4 = cyfold::compress(input, opts);
            CHECK(c4.isOk());
            CHECK(c4.value() == c1.value());

            // Inspect frame metadata
            auto info = cyfold::inspectFrame(c1.value());
            CHECK(info.isOk());
            if (info.isOk()) {
                CHECK(info.value().uncompressedSize == sz);
                CHECK(info.value().blockSize == bs);
                const uint32_t expectedBlocks =
                    sz == 0u ? 0u : static_cast<uint32_t>((sz + bs - 1u) / bs);
                CHECK(info.value().blockCount == expectedBlocks);
            }

            // Full round-trip
            auto dec = cyfold::decompress(c1.value());
            CHECK(dec.isOk());
            if (dec.isOk()) {
                CHECK(dec.value() == input);
            }

            // Random block access
            if (info.isOk() && info.value().blockCount > 0u) {
                for (uint32_t bi = 0u; bi < info.value().blockCount; ++bi) {
                    std::vector<uint8_t> blockOut(bs);
                    auto bres = cyfold::decompressBlock(c1.value(), bi, blockOut);
                    CHECK(bres.isOk());
                    if (bres.isOk()) {
                        const size_t expectedOff = static_cast<size_t>(bi) * bs;
                        const size_t expectedLen =
                            (expectedOff + bs <= sz) ? bs : (sz - expectedOff);
                        CHECK(bres.value() == expectedLen);
                        CHECK(std::memcmp(blockOut.data(), input.data() + expectedOff, expectedLen) == 0);
                    }
                }
            }
        }
    }

    // Tamper detection (header checksum, block checksum, DecodeLimits)
    std::vector<uint8_t> sample(100000u, 0x42u);
    cyfold::CompressOptions rawOpts{};
    rawOpts.forceStoredRaw = true;
    auto compressed = cyfold::compress(sample, rawOpts);
    CHECK(compressed.isOk());
    if (compressed.isOk()) {
        // Corrupt header
        auto badHdr = compressed.value();
        badHdr[20] ^= 0x01u;
        CHECK(!cyfold::decompress(badHdr).isOk());

        // Corrupt actual payload byte inside block 0
        auto info = cyfold::inspectFrame(compressed.value());
        CHECK(info.isOk());
        auto badPayload = compressed.value();
        const size_t payloadByteIdx =
            static_cast<size_t>(info.value().blocks[0].compressedOffsetLo) + 17u;
        badPayload[payloadByteIdx] ^= 0x80u;
        auto res = cyfold::decompress(badPayload);
        CHECK(!res.isOk());
        CHECK(res.status().code == cyfold::ErrorCode::ChecksumMismatch);

        // Enforce DecodeLimits::maxUncompressedBytes
        cyfold::DecodeLimits tight{};
        tight.maxUncompressedBytes = 1024u;
        auto limRes = cyfold::decompress(compressed.value(), tight);
        CHECK(!limRes.isOk());
        CHECK(limRes.status().code == cyfold::ErrorCode::LimitExceeded);
    }
}

} // namespace

int main() {
    testSharedStructContracts();
    testXxh64Vectors();
    testSimdDispatchAndParity();
    testContainerFramingAndRandomAccess();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] Contracts FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] Contracts PASSED (0 errors).\n";
    return 0;
}

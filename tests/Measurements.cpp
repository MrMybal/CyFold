#if defined(_MSC_VER)
#define _CRT_SECURE_NO_WARNINGS 1 // std::getenv for the optional benchmark tuning knobs
#endif
#include <chrono>
#include <cstdlib>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <thread>
#include <vector>

#include "cyfold/CyFold.h"

#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    #include "cyfold/gpu/VulkanRunner.h"
#endif

namespace {

std::vector<uint8_t> makeJsonCorpus(size_t size) {
    const char* tpl =
        "{\"meshletId\":4096,\"lod\":0,\"bounds\":[12.5,-4.25,108.0,2.5],\"material\":\"pbr_titanium_rough\",\"flags\":7}\n"
        "{\"meshletId\":4097,\"lod\":0,\"bounds\":[13.5,-4.25,108.0,2.5],\"material\":\"pbr_titanium_rough\",\"flags\":7}\n";
    const size_t tlen = std::strlen(tpl);
    std::vector<uint8_t> out(size);
    for (size_t i = 0u; i < size; ++i) {
        out[i] = static_cast<uint8_t>(tpl[i % tlen]);
    }
    return out;
}

std::vector<uint8_t> makeFloat32Soa(size_t size) {
    const size_t count = size / 4u;
    std::vector<uint8_t> out(count * 4u);
    auto* f = reinterpret_cast<float*>(out.data());
    for (size_t i = 0u; i < count; ++i) {
        f[i] = 250.0f + std::sin(static_cast<float>(i) * 0.001f) * 8.0f;
    }
    return out;
}

std::vector<uint8_t> makeBc7Synthetic(size_t size) {
    const size_t blocks = size / 16u;
    std::vector<uint8_t> out(blocks * 16u, 0u);
    for (size_t i = 0u; i < blocks; ++i) {
        uint8_t* b = out.data() + i * 16u;
        b[0] = 0x40u;
        b[1] = static_cast<uint8_t>((i / 8u) & 0x7Fu);
        b[2] = static_cast<uint8_t>(((i / 16u) * 3u) & 0x7Fu);
        b[3] = static_cast<uint8_t>(((i / 32u) * 5u) & 0x7Fu);
        for (size_t k = 4u; k < 16u; ++k) {
            b[k] = static_cast<uint8_t>(((i + k) * 17u) & 0xFFu);
        }
    }
    return out;
}

// std::getenv without MSVC's C4996 deprecation noise.
[[maybe_unused]] const char* benchEnv(const char* name) {
    return std::getenv(name);
}

} // namespace

int main() {
    constexpr size_t kCorpusBytes = 8u * 1024u * 1024u; // 8 MiB = 128 blocks of 64 KB
    const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());

    const auto jsonData = makeJsonCorpus(kCorpusBytes);
    const auto floatData = makeFloat32Soa(kCorpusBytes);
    const auto texData = makeBc7Synthetic(kCorpusBytes);

#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    cyfold::gpu::VulkanRunner runner;
    cyfold::gpu::VulkanRunnerConfig cfg{};
    cfg.shaderSpvDir = CYFOLD_SHADER_BINARY_DIR;
    cfg.enableValidation = false; // Disable validation during timing benchmarks
    // Tuning knobs for GPU experiments (not used by CI): CYFOLD_BENCH_SCRATCH_MB, CYFOLD_BENCH_NO_RBA.
    if (const char* v = benchEnv("CYFOLD_BENCH_SCRATCH_MB")) {
        cfg.maxScratchBytesPerDispatch = std::strtoull(v, nullptr, 10) * 1024ULL * 1024ULL;
    }
    if (benchEnv("CYFOLD_BENCH_NO_RBA") != nullptr) {
        cfg.enableRobustBufferAccess = false;
    }
    const bool hasGpu = runner.initialize(cfg).isOk();
#else
    const bool hasGpu = false;
#endif

    std::cout << "=== CyFold Measurements Suite (8 MiB / 128 x 64KB blocks) ===\n";
    std::cout << "CPU SIMD Active: " << cyfold::simdBackendName(cyfold::activeSimdBackend())
              << " | Hardware Threads: " << hwThreads << "\n";
#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    if (hasGpu) {
        std::cout << "GPU Device     : " << runner.deviceName() << "\n";
    }
#endif
    std::cout << "\n";

    std::cout << std::left
              << std::setw(26) << "Case"
              << std::right
              << std::setw(8) << "Ratio"
              << std::setw(12) << "Enc1T MB/s"
              << std::setw(12) << "EncNT MB/s"
              << std::setw(12) << "Dec1T GB/s"
              << std::setw(12) << "DecNT GB/s"
              << std::setw(12) << "GpuDec GB/s" << "\n";
    std::cout << std::string(94, '-') << "\n";

    struct BenchCase {
        const char* name;
        const std::vector<uint8_t>* data;
        cyfold::CompressOptions opts;
    };

    cyfold::CompressOptions optFast{.profile = cyfold::Profile::Fast, .level = 3u};
    cyfold::CompressOptions optBalL5{.profile = cyfold::Profile::Balanced, .level = 5u};
    cyfold::CompressOptions optStruct{.profile = cyfold::Profile::Structured, .level = 5u, .structuredStride = 4u};
    cyfold::CompressOptions optTex{.profile = cyfold::Profile::Texture, .level = 5u, .textureFormat = cyfold::TextureFormat::BC7};

    const BenchCase cases[] = {
        {"JSON / Fast L3", &jsonData, optFast},
        {"JSON / Balanced L5", &jsonData, optBalL5},
        {"Float32 SoA / Struct", &floatData, optStruct},
        {"BC7 Texture / Lossless", &texData, optTex},
    };

    for (const auto& bc : cases) {
        const auto& src = *bc.data;

        // Encode 1T
        auto o1 = bc.opts;
        o1.maxThreads = 1u;
        const auto e1t0 = std::chrono::steady_clock::now();
        auto c1 = cyfold::compress(src, o1);
        const auto e1t1 = std::chrono::steady_clock::now();
        const double enc1MBps = static_cast<double>(src.size()) /
                                (std::chrono::duration<double>(e1t1 - e1t0).count() * 1e6);

        // Encode NT
        auto oN = bc.opts;
        oN.maxThreads = hwThreads;
        const auto eNt0 = std::chrono::steady_clock::now();
        auto cN = cyfold::compress(src, oN);
        const auto eNt1 = std::chrono::steady_clock::now();
        const double encNMBps = static_cast<double>(src.size()) /
                                (std::chrono::duration<double>(eNt1 - eNt0).count() * 1e6);

        const auto& frame = cN.value();
        const double ratio = static_cast<double>(src.size()) / static_cast<double>(frame.size());

        // Decode 1T (3 runs, best)
        std::vector<uint8_t> decBuf(src.size());
        double bestDec1Sec = 1e9;
        for (int r = 0; r < 3; ++r) {
            const auto d0 = std::chrono::steady_clock::now();
            auto res = cyfold::decompressToBuffer(frame, decBuf);
            const auto d1 = std::chrono::steady_clock::now();
            if (res.isOk()) {
                bestDec1Sec = std::min(bestDec1Sec, std::chrono::duration<double>(d1 - d0).count());
            }
        }
        const double dec1GBps = static_cast<double>(src.size()) / (bestDec1Sec * 1e9);

        // Decode NT (parallel block decode across hwThreads, per-block checksums kept).
        // The pool is created once and reused: thread start-up is not part of the measurement.
        cyfold::DefaultJobSystem pool(hwThreads);
        const cyfold::DecodeLimits streamingLimits = cyfold::DecodeLimits::streaming();
        (void)cyfold::decompressToBuffer(frame, decBuf, streamingLimits, pool); // warm-up

        double bestDecNSec = 1e9;
        for (int r = 0; r < 3; ++r) {
            const auto d0 = std::chrono::steady_clock::now();
            auto res = cyfold::decompressToBuffer(frame, decBuf, streamingLimits, pool);
            const auto d1 = std::chrono::steady_clock::now();
            if (!res.isOk() || decBuf != src) {
                std::cerr << "[FAIL] parallel decode failed for " << bc.name << "\n";
                return 1;
            }
            bestDecNSec = std::min(bestDecNSec, std::chrono::duration<double>(d1 - d0).count());
        }
        const double decNGBps = static_cast<double>(src.size()) / (bestDecNSec * 1e9);

        double gpuGBps = 0.0;
#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
        if (hasGpu) {
            std::vector<uint8_t> gpuOut;
            cyfold::gpu::GpuDecodeStats stats{};
            // Warmup + timed run
            (void)runner.decompressFrame(frame, gpuOut, &stats);
            if (runner.decompressFrame(frame, gpuOut, &stats).isOk()) {
                gpuGBps = stats.gpuThroughputGBps;
            }
        }
#endif

        std::cout << std::left << std::setw(26) << bc.name
                  << std::right << std::fixed << std::setprecision(2)
                  << std::setw(7) << ratio << "x"
                  << std::setw(12) << enc1MBps
                  << std::setw(12) << encNMBps
                  << std::setw(12) << dec1GBps
                  << std::setw(12) << decNGBps;
        if (hasGpu) {
            std::cout << std::setw(12) << gpuGBps << "\n";
        } else {
            std::cout << std::setw(12) << "N/A" << "\n";
        }
    }

    if (hasGpu) {
        std::cout << "\n=== GPU Saturation Benchmark (64 MiB / 1024 x 64KB blocks) ===\n";
        constexpr size_t kLargeBytes = 64u * 1024u * 1024u;
        const auto largeJson = makeJsonCorpus(kLargeBytes);
        const auto largeBc7 = makeBc7Synthetic(kLargeBytes);

        struct GpuSatCase {
            const char* name;
            const std::vector<uint8_t>* data;
            cyfold::CompressOptions opts;
        };
        const GpuSatCase satCases[] = {
            {"64 MiB JSON / Fast L3", &largeJson, optFast},
            {"64 MiB JSON / Balanced L5", &largeJson, optBalL5},
            {"64 MiB BC7  / Texture", &largeBc7, optTex},
        };
        for (const auto& sc : satCases) {
            auto o = sc.opts;
            o.maxThreads = hwThreads;
            auto comp = cyfold::compress(*sc.data, o).value();
#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
            std::vector<uint8_t> gpuOut;
            cyfold::gpu::GpuDecodeStats stats{};
            // Keep the GPU busy ~0.5 s first: short bursts leave it in a low power state (memory clock
            // down to ~10%), which skews scratch-heavy shaders by up to 3x. Then take the best of 7.
            bool ok = true;
            const auto warmEnd = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (ok && std::chrono::steady_clock::now() < warmEnd) {
                ok = runner.decompressFrame(comp, gpuOut, &stats).isOk();
            }
            cyfold::gpu::GpuDecodeStats best{};
            for (int run = 0; run < 7 && ok; ++run) {
                ok = runner.decompressFrame(comp, gpuOut, &stats).isOk();
                if (ok && (run == 0 || stats.gpuKernelMs < best.gpuKernelMs)) {
                    best = stats;
                }
            }
            stats = best;
            if (ok) {
                const bool exact = (gpuOut == *sc.data);
                std::cout << "  " << std::left << std::setw(28) << sc.name
                          << " | blocks=" << std::setw(4) << stats.blockCount
                          << " | dispatches=" << std::setw(2) << stats.dispatchCount
                          << " | kernel=" << std::fixed << std::setprecision(2) << std::setw(6) << stats.gpuKernelMs << " ms"
                          << " | GPU=" << std::setw(6) << stats.gpuThroughputGBps << " GB/s"
                          << " | bit-exact=" << (exact ? "YES" : "NO") << "\n";
            }
#endif
        }
    }

    return 0;
}

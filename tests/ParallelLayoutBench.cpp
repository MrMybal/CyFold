// Classic vs parallel frame layout measurements (docs/ParallelLayout.md section "Measurements").
//
//   cyfold_parallel_layout_bench <kind>=<file-or-directory> ... [f32syn] [idxsyn]
//
// kind selects the profiles measured on the corpus:
//   code / text      : Fast, Balanced, Auto           (a directory concatenates its *.h / *.hpp / *.c)
//   bc1 / bc5 / bc7  : Texture (that format), Auto
//   f32 / f16 / idx  : Structured (stride 4 / 2 / 2), Auto
//   f32syn / idxsyn  : synthetic float32 SoA / uint16 index buffer (16 MiB), Structured + Auto
// For every profile: classic 64 KiB, parallel 64 KiB and parallel 256 KiB blocks, level 5. Columns:
// ratio, CPU decode 1 thread / all threads, GPU kernel throughput on the whole corpus, and GPU kernel
// latency of a 1 MiB streaming request (its own frame, taken from the middle of the corpus). GPU
// timings repeat the decode back to back in one submission (VulkanRunnerConfig::benchmarkRepeats)
// after a warm-up, so the GPU runs at its P0 clocks; best of 5. CYFOLD_BENCH_WG=128 / 256 forces the
// workgroup size of the parallel shaders, CYFOLD_BENCH_MAX_MB caps corpus sizes (default 64) and
// CYFOLD_BENCH_OPTION_A=1 adds the "32 independent sub-streams" ratio estimate.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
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

std::vector<uint8_t> loadCorpus(const std::filesystem::path& path, size_t maxBytes) {
    std::vector<uint8_t> data;
    auto append = [&](const std::filesystem::path& p) {
        std::ifstream f(p, std::ios::binary);
        if (!f) return;
        std::vector<char> buf((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        data.insert(data.end(), buf.begin(), buf.end());
    };
    std::error_code ec;
    if (std::filesystem::is_directory(path, ec)) {
        std::vector<std::filesystem::path> files;
        for (auto it = std::filesystem::recursive_directory_iterator(
                 path, std::filesystem::directory_options::skip_permission_denied, ec);
             it != std::filesystem::recursive_directory_iterator(); it.increment(ec)) {
            if (ec) break;
            const auto ext = it->path().extension().string();
            if (it->is_regular_file(ec) && (ext == ".h" || ext == ".hpp" || ext == ".c")) files.push_back(it->path());
        }
        std::sort(files.begin(), files.end());
        for (const auto& f : files) {
            if (data.size() >= maxBytes) break;
            append(f);
        }
    } else {
        append(path);
    }
    if (data.size() > maxBytes) data.resize(maxBytes);
    return data;
}

std::vector<uint8_t> makeFloatSoa(size_t size) {
    std::vector<uint8_t> out(size & ~size_t{3u});
    for (size_t i = 0u; i * 4u < out.size(); ++i) {
        const float f = 250.0f + std::sin(static_cast<float>(i) * 0.001f) * 8.0f + static_cast<float>(i % 7u) * 0.01f;
        std::memcpy(out.data() + i * 4u, &f, 4u);
    }
    return out;
}

// Triangle-list style uint16 indices: mostly small forward deltas with occasional restarts.
std::vector<uint8_t> makeIndices(size_t size) {
    std::vector<uint8_t> out(size & ~size_t{1u});
    uint32_t base = 0u;
    uint64_t x = 0x1234567ULL;
    for (size_t i = 0u; i * 2u < out.size(); ++i) {
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        if ((i % 3u) == 0u) base = (base + 1u + static_cast<uint32_t>(x % 3u)) & 0xFFFFu;
        const uint16_t v = static_cast<uint16_t>((base + (i % 3u) + ((x >> 8u) % 2u)) & 0xFFFFu);
        out[i * 2u] = static_cast<uint8_t>(v & 0xFFu);
        out[i * 2u + 1u] = static_cast<uint8_t>(v >> 8u);
    }
    return out;
}

std::string envValue(const char* name) {
#if defined(_MSC_VER)
    char* v = nullptr;
    size_t len = 0u;
    std::string out;
    if (_dupenv_s(&v, &len, name) == 0 && v != nullptr) out = v;
    std::free(v);
    return out;
#else
    const char* v = std::getenv(name);
    return v != nullptr ? std::string(v) : std::string();
#endif
}

double secondsSince(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
}

struct ProfileSpec {
    cyfold::Profile profile;
    uint8_t stride;
    cyfold::TextureFormat format;
};

std::vector<ProfileSpec> profilesFor(const std::string& kind) {
    using P = cyfold::Profile;
    using F = cyfold::TextureFormat;
    if (kind == "code" || kind == "text") return {{P::Fast, 4u, F::BC7}, {P::Balanced, 4u, F::BC7}, {P::Auto, 4u, F::BC7}};
    if (kind == "bc1") return {{P::Texture, 4u, F::BC1}, {P::Auto, 4u, F::BC1}};
    if (kind == "bc5") return {{P::Texture, 4u, F::BC5}, {P::Auto, 4u, F::BC5}};
    if (kind == "bc7") return {{P::Texture, 4u, F::BC7}, {P::Auto, 4u, F::BC7}};
    if (kind == "f32" || kind == "f32syn") return {{P::Structured, 4u, F::BC7}, {P::Auto, 4u, F::BC7}};
    if (kind == "f16" || kind == "idx" || kind == "idxsyn") return {{P::Structured, 2u, F::BC7}, {P::Auto, 2u, F::BC7}};
    return {};
}

// Option A of the design doc: every block split into 32 independent classic Fast sub-streams.
uint64_t independentSubstreamBytes(const std::vector<uint8_t>& data, uint32_t blockSize) {
    uint64_t total = 0u;
    const uint32_t seg = blockSize / 32u;
    std::vector<uint8_t> payload;
    for (size_t off = 0u; off < data.size(); off += seg) {
        const size_t len = std::min<size_t>(seg, data.size() - off);
        if (!cyfold::encodeFastBlock(std::span<const uint8_t>(data.data() + off, len), 5u, payload).isOk()) return 0u;
        total += std::min<size_t>(payload.size(), len) + 4u; // + per-sub-stream size word
    }
    return total + 48u + 32u * ((data.size() + blockSize - 1u) / blockSize);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: cyfold_parallel_layout_bench <kind>=<file-or-dir> ... [f32syn] [idxsyn]\n";
        return 2;
    }
    const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
    cyfold::DefaultJobSystem jobs(hwThreads);
    const bool optionA = !envValue("CYFOLD_BENCH_OPTION_A").empty();
    const std::string maxMbEnv = envValue("CYFOLD_BENCH_MAX_MB");
    const size_t maxBytes = (maxMbEnv.empty() ? size_t{64u} : std::strtoul(maxMbEnv.c_str(), nullptr, 10)) << 20u;

#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    cyfold::gpu::VulkanRunner runner;
    cyfold::gpu::VulkanRunnerConfig cfg{};
    cfg.shaderSpvDir = CYFOLD_SHADER_BINARY_DIR;
    cfg.enableValidation = false;
    cfg.benchmarkRepeats = 32u;
    // CYFOLD_BENCH_WG=128 / 256 forces the parallel shaders' workgroup size (default: automatic).
    const std::string wgEnv = envValue("CYFOLD_BENCH_WG");
    cfg.parallelWorkgroupSize = wgEnv.empty() ? 0u : static_cast<uint32_t>(std::strtoul(wgEnv.c_str(), nullptr, 10));
    const bool hasGpu = runner.initialize(cfg).isOk();
    if (hasGpu) {
        std::cout << "GPU: " << runner.deviceName() << " | parallel workgroup " << runner.parallelWorkgroupSize()
                  << " threads\n";
    }
#else
    const bool hasGpu = false;
#endif
    (void)hasGpu;
    std::cout << "CPU threads: " << hwThreads << "\n";

    cyfold::DecodeLimits lim = cyfold::DecodeLimits::streaming();
    lim.verifyBlockChecksums = false; // measure the codec, not XXH64
    lim.maxUncompressedBytes = 1ULL << 31u;
    lim.maxExpansionRatio = 0u;

    struct Layout {
        const char* name;
        cyfold::FrameLayout layout;
        uint32_t blockSize;
    };
    const Layout layouts[] = {
        {"classic 64K", cyfold::FrameLayout::Classic, 65536u},
        {"parallel 64K", cyfold::FrameLayout::Parallel, 65536u},
        {"parallel 256K", cyfold::FrameLayout::Parallel, 262144u},
    };

    for (int a = 1; a < argc; ++a) {
        const std::string arg = argv[a];
        const size_t eq = arg.find('=');
        const std::string kind = eq == std::string::npos ? arg : arg.substr(0u, eq);
        std::vector<uint8_t> data;
        if (kind == "f32syn") data = makeFloatSoa(16u << 20u);
        else if (kind == "idxsyn") data = makeIndices(16u << 20u);
        else if (eq != std::string::npos) data = loadCorpus(arg.substr(eq + 1u), maxBytes);
        const auto profiles = profilesFor(kind);
        if (data.empty() || profiles.empty()) {
            std::cerr << "skip: " << arg << "\n";
            continue;
        }
        std::cout << "\n=== " << arg << " (" << data.size() << " B) ===\n";
        std::cout << std::left << std::setw(26) << "profile / layout" << std::right << std::setw(8) << "ratio"
                  << std::setw(11) << "CPU1T GB/s" << std::setw(11) << "CPUNT GB/s" << std::setw(10) << "GPU GB/s"
                  << std::setw(13) << "GPU 1MiB ms" << "\n";

        for (const ProfileSpec& ps : profiles) {
            for (const Layout& L : layouts) {
                cyfold::CompressOptions o{};
                o.profile = ps.profile;
                o.level = 5u;
                o.blockSize = L.blockSize;
                o.frameLayout = L.layout;
                o.structuredStride = ps.stride;
                o.textureFormat = ps.format;
                o.maxThreads = hwThreads;
                auto comp = cyfold::compress(data, o);
                if (!comp.isOk()) {
                    std::cerr << "compress failed: " << comp.status().toString() << "\n";
                    continue;
                }
                const auto& frame = comp.value();
                std::vector<uint8_t> out(data.size());

                double best1 = 1e30;
                for (int r = 0; r < 3; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    auto res = cyfold::decompressToBuffer(frame, out, lim);
                    const double s = secondsSince(t0);
                    if (!res.isOk() || out != data) {
                        std::cerr << "CPU decode mismatch\n";
                        return 1;
                    }
                    best1 = std::min(best1, s);
                }
                double bestN = 1e30;
                for (int r = 0; r < 10; ++r) {
                    const auto t0 = std::chrono::steady_clock::now();
                    auto res = cyfold::decompressToBuffer(frame, out, lim, jobs);
                    const double s = secondsSince(t0);
                    if (!res.isOk()) return 1;
                    bestN = std::min(bestN, s);
                }

                double gpuGBps = 0.0;
                double latMs = 0.0;
#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
                if (hasGpu) {
                    auto bestKernel = [&](const std::vector<uint8_t>& f, const std::vector<uint8_t>& expect) {
                        // ~0.5 s of back-to-back work first: short isolated submissions run at low clocks.
                        const auto warmEnd = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
                        while (std::chrono::steady_clock::now() < warmEnd) {
                            std::vector<uint8_t> g;
                            if (!runner.decompressFrame(f, g, nullptr, lim).isOk()) return -1.0;
                        }
                        double best = 1e30;
                        for (int r = 0; r < 5; ++r) {
                            std::vector<uint8_t> g;
                            cyfold::gpu::GpuDecodeStats st{};
                            if (!runner.decompressFrame(f, g, &st, lim).isOk() || g != expect) return -1.0;
                            best = std::min(best, st.gpuKernelMs);
                        }
                        return best;
                    };
                    const double ms = bestKernel(frame, data);
                    gpuGBps = ms > 0.0 ? static_cast<double>(data.size()) / (ms * 1e6) : -1.0;
                    const size_t req = size_t{1u} << 20u;
                    if (data.size() >= req) {
                        const size_t start = ((data.size() - req) / 2u) & ~size_t{0xFFFFu};
                        std::vector<uint8_t> slice(data.begin() + static_cast<std::ptrdiff_t>(start),
                                                   data.begin() + static_cast<std::ptrdiff_t>(start + req));
                        auto sc = cyfold::compress(slice, o);
                        if (sc.isOk()) latMs = bestKernel(sc.value(), slice);
                    }
                }
#endif
                const std::string name = std::string(cyfold::profileName(ps.profile)) + " / " + L.name;
                const double ratio = static_cast<double>(data.size()) / static_cast<double>(frame.size());
                std::cout << std::left << std::setw(26) << name << std::right << std::fixed << std::setprecision(3)
                          << std::setw(8) << ratio << std::setprecision(2) << std::setw(11)
                          << static_cast<double>(data.size()) / (best1 * 1e9) << std::setw(11)
                          << static_cast<double>(data.size()) / (bestN * 1e9) << std::setw(10) << gpuGBps
                          << std::setprecision(3) << std::setw(13) << latMs << "\n";
            }
        }
        if (optionA) {
            for (uint32_t bs : {65536u, 262144u}) {
                const uint64_t bytes = independentSubstreamBytes(data, bs);
                std::cout << "option A (32 independent sub-streams, " << bs / 1024u << "K block): ratio " << std::fixed
                          << std::setprecision(3) << static_cast<double>(data.size()) / static_cast<double>(bytes) << "\n";
            }
        }
    }
    return 0;
}

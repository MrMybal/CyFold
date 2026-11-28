// Format v1 vs v2 measurements on real files (docs/ParallelLayout.md section "Measurements").
//
//   cyfold_parallel_layout_bench <file-or-directory> [...]
//
// A directory argument concatenates every *.h / *.hpp / *.c file below it (sorted, up to 64 MiB).
// For each corpus: ratio, CPU decode (1 thread / all threads), GPU kernel throughput for the whole
// corpus and GPU kernel latency for streaming-sized requests, plus the ratio an "independent
// 32 sub-streams per block" layout (option A of the design doc) would cost.
#include <algorithm>
#include <chrono>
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

std::vector<uint8_t> loadCorpus(const std::filesystem::path& path) {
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
            if (data.size() >= (64u << 20u)) break;
            append(f);
        }
        if (data.size() > (64u << 20u)) data.resize(64u << 20u);
    } else {
        append(path);
    }
    return data;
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

struct Config {
    const char* name;
    uint8_t version;
    uint32_t blockSize;
};

// Option A estimate: every block split into 32 independent v1 Fast sub-streams (window = segment).
uint64_t independentSubstreamBytes(const std::vector<uint8_t>& data, uint32_t blockSize) {
    uint64_t total = 0u;
    const uint32_t seg = blockSize / 32u;
    std::vector<uint8_t> payload;
    for (size_t off = 0u; off < data.size(); off += seg) {
        const size_t len = std::min<size_t>(seg, data.size() - off);
        if (!cyfold::encodeFastBlock(std::span<const uint8_t>(data.data() + off, len), 5u, payload).isOk()) {
            return 0u;
        }
        total += std::min<size_t>(payload.size(), len) + 4u; // + per-sub-stream size word
    }
    return total + 48u + 32u * ((data.size() + blockSize - 1u) / blockSize);
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        std::cerr << "usage: cyfold_parallel_layout_bench <file-or-directory> [...]\n";
        return 2;
    }
    const uint32_t hwThreads = std::max(1u, std::thread::hardware_concurrency());
    cyfold::DefaultJobSystem jobs(hwThreads);
    // Shader experiments only: CYFOLD_BENCH_NOVERIFY=1 skips the GPU output comparison;
    // CYFOLD_BENCH_CONFIGS=n limits the run to the first n configurations.
    const bool verifyGpu = envValue("CYFOLD_BENCH_NOVERIFY").empty();
    const std::string cfgEnv = envValue("CYFOLD_BENCH_CONFIGS");
    const size_t maxConfigs = cfgEnv.empty() ? 4u : std::strtoul(cfgEnv.c_str(), nullptr, 10);

#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    cyfold::gpu::VulkanRunner runner;
    cyfold::gpu::VulkanRunnerConfig cfg{};
    cfg.shaderSpvDir = CYFOLD_SHADER_BINARY_DIR;
    cfg.enableValidation = false;
    // Each timed submission repeats the decode back to back (>= ~0.3 s of GPU work at the largest
    // request) so the GPU runs at its P0 clocks; reported times are per repetition.
    cfg.benchmarkRepeats = 64u;
    const bool hasGpu = runner.initialize(cfg).isOk();
    if (hasGpu) std::cout << "GPU: " << runner.deviceName() << "\n";
#else
    const bool hasGpu = false;
#endif
    std::cout << "CPU threads: " << hwThreads << "\n";

    const Config configs[] = {
        {"v1 Fast 64K", 1u, 65536u},
        {"v2 Fast 64K", 2u, 65536u},
        {"v2 Fast 128K", 2u, 131072u},
        {"v2 Fast 256K", 2u, 262144u},
    };
    cyfold::DecodeLimits lim = cyfold::DecodeLimits::streaming();
    lim.verifyBlockChecksums = false; // measure the codec, not XXH64
    lim.maxUncompressedBytes = 1ULL << 31u;

    for (int a = 1; a < argc; ++a) {
        const auto data = loadCorpus(argv[a]);
        if (data.empty()) {
            std::cerr << "skip (empty / unreadable): " << argv[a] << "\n";
            continue;
        }
        std::cout << "\n=== " << argv[a] << " (" << data.size() << " B) ===\n";
        std::cout << std::left << std::setw(14) << "config" << std::right << std::setw(8) << "ratio" << std::setw(11)
                  << "enc MB/s" << std::setw(11) << "dec1T GB/s" << std::setw(11) << "decNT GB/s" << std::setw(11)
                  << "GPU GB/s" << std::setw(12) << "GPU 1MiB ms" << std::setw(12) << "GPU 4MiB ms" << std::setw(13)
                  << "GPU 16MiB ms" << "\n";

        for (size_t ci = 0u; ci < std::min<size_t>(maxConfigs, 4u); ++ci) {
            const Config& c = configs[ci];
            cyfold::CompressOptions o{};
            o.profile = cyfold::Profile::Fast;
            o.level = 5u;
            o.blockSize = c.blockSize;
            o.frameLayout = static_cast<cyfold::FrameLayout>(c.version);
            o.maxThreads = hwThreads;
            const auto te = std::chrono::steady_clock::now();
            auto comp = cyfold::compress(data, o);
            const double encSec = secondsSince(te);
            if (!comp.isOk()) {
                std::cerr << c.name << ": " << comp.status().toString() << "\n";
                continue;
            }
            const auto& frame = comp.value();
            std::vector<uint8_t> out(data.size());

            double best1 = 1e30;
            for (int r = 0; r < 5; ++r) {
                const auto t0 = std::chrono::steady_clock::now();
                auto res = cyfold::decompressToBuffer(frame, out, lim);
                const double s = secondsSince(t0);
                if (!res.isOk() || out != data) {
                    std::cerr << c.name << ": CPU decode mismatch\n";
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
            double latMs[3] = {0.0, 0.0, 0.0};
#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
            if (hasGpu) {
                auto bestKernel = [&](const std::vector<uint8_t>& f, const std::vector<uint8_t>& expect) {
                    // Keep the GPU busy ~0.5 s first: short isolated submissions run at low clocks.
                    const auto warmEnd = std::chrono::steady_clock::now() + std::chrono::milliseconds(300);
                    while (std::chrono::steady_clock::now() < warmEnd) {
                        std::vector<uint8_t> g;
                        if (!runner.decompressFrame(f, g, nullptr, lim).isOk()) return -1.0;
                    }
                    double best = 1e30;
                    for (int r = 0; r < 5; ++r) {
                        std::vector<uint8_t> g;
                        cyfold::gpu::GpuDecodeStats st{};
                        if (!runner.decompressFrame(f, g, &st, lim).isOk() || (verifyGpu && g != expect)) return -1.0;
                        best = std::min(best, st.gpuKernelMs);
                    }
                    return best;
                };
                const double ms = bestKernel(frame, data);
                gpuGBps = ms > 0.0 ? static_cast<double>(data.size()) / (ms * 1e6) : 0.0;
                const size_t reqSizes[3] = {1u << 20u, 4u << 20u, 16u << 20u};
                for (int k = 0; k < 3; ++k) {
                    if (data.size() < reqSizes[k]) continue;
                    // Streaming request = its own frame, taken from the middle of the corpus.
                    const size_t start = (data.size() - reqSizes[k]) / 2u & ~size_t{0xFFFFu};
                    std::vector<uint8_t> slice(data.begin() + static_cast<std::ptrdiff_t>(start),
                                               data.begin() + static_cast<std::ptrdiff_t>(start + reqSizes[k]));
                    auto sc = cyfold::compress(slice, o);
                    if (sc.isOk()) latMs[k] = bestKernel(sc.value(), slice);
                }
            }
#endif
            const double ratio = static_cast<double>(data.size()) / static_cast<double>(frame.size());
            std::cout << std::left << std::setw(14) << c.name << std::right << std::fixed << std::setprecision(3)
                      << std::setw(8) << ratio << std::setprecision(1) << std::setw(11)
                      << static_cast<double>(data.size()) / (encSec * 1e6) << std::setprecision(2) << std::setw(11)
                      << static_cast<double>(data.size()) / (best1 * 1e9) << std::setw(11)
                      << static_cast<double>(data.size()) / (bestN * 1e9) << std::setw(11) << gpuGBps
                      << std::setprecision(3) << std::setw(12) << latMs[0] << std::setw(12) << latMs[1]
                      << std::setw(13) << latMs[2] << "\n";
        }
        for (uint32_t bs : {65536u, 262144u}) {
            const uint64_t bytes = independentSubstreamBytes(data, bs);
            std::cout << "option A (32 independent sub-streams, " << bs / 1024u << "K block, " << bs / 32768u
                      << "K window): ratio " << std::fixed << std::setprecision(3)
                      << static_cast<double>(data.size()) / static_cast<double>(bytes) << "\n";
        }
    }
    return 0;
}

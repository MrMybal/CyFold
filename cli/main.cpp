#include "core/Trace.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#include "cyfold/CyFold.h"

#if CYFOLD_TRACE_ENABLED
#include <CyInsightLib/CyInsight.hpp>
#endif

#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    #include "cyfold/gpu/VulkanRunner.h"
#endif

namespace {

bool readFileBytes(const std::string& path, std::vector<uint8_t>& out) {
    CYFOLD_TRACE_SCOPE("CyFold.CLI.Read");
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs.is_open()) {
        return false;
    }
    const std::streamsize sz = ifs.tellg();
    if (sz < 0) {
        return false;
    }
    ifs.seekg(0, std::ios::beg);
    out.resize(static_cast<size_t>(sz));
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(out.data()), sz)) {
        return false;
    }
    return true;
}

bool writeFileBytes(const std::string& path, std::span<const uint8_t> data) {
    CYFOLD_TRACE_SCOPE("CyFold.CLI.Write");
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    // close() flushes the buffered tail: a full disk is only reported here.
    ofs.close();
    return !ofs.fail();
}

// Strict unsigned integer parsing: the whole token must be digits and fit in [minV, maxV].
bool parseUnsigned(std::string_view text, uint64_t minV, uint64_t maxV, uint64_t& out) {
    if (text.empty() || text.size() > 20u) {
        return false;
    }
    uint64_t v = 0u;
    for (char c : text) {
        if (c < '0' || c > '9') {
            return false;
        }
        const uint64_t digit = static_cast<uint64_t>(c - '0');
        if (v > (UINT64_MAX - digit) / 10u) {
            return false;
        }
        v = v * 10u + digit;
    }
    if (v < minV || v > maxV) {
        return false;
    }
    out = v;
    return true;
}

bool parseFloat(std::string_view text, float minV, float maxV, float& out) {
    if (text.empty()) {
        return false;
    }
    const std::string tmp(text);
    char* end = nullptr;
    const float v = std::strtof(tmp.c_str(), &end);
    if (end != tmp.c_str() + tmp.size() || !(v >= minV && v <= maxV)) {
        return false;
    }
    out = v;
    return true;
}

// Fetches the value following option `name`, or reports a missing / invalid value.
struct ArgCursor {
    int argc;
    char** argv;
    int i;

    bool value(std::string_view name, std::string_view& out) {
        if (i + 1 >= argc) {
            std::cerr << "Missing value for " << name << "\n";
            return false;
        }
        out = std::string_view(argv[++i]);
        return true;
    }

    bool number(std::string_view name, uint64_t minV, uint64_t maxV, uint64_t& out) {
        std::string_view v;
        if (!value(name, v)) {
            return false;
        }
        if (!parseUnsigned(v, minV, maxV, out)) {
            std::cerr << "Invalid value for " << name << ": '" << v << "' (expected " << minV << ".." << maxV << ")\n";
            return false;
        }
        return true;
    }
};

void printUsage() {
    std::cout
        << "CyFold CLI v" << cyfold::versionString() << " (SIMD: "
        << cyfold::simdBackendName(cyfold::activeSimdBackend()) << ")\n"
        << "Usage:\n"
        << "  cyfold_cli [--trace capture.cytrace] <command> [arguments]\n"
        << "  cyfold_cli compress <in> <out> [--profile fast|balanced|structured|texture|auto]\n"
        << "             [--level 1..9] [--layout classic|parallel]\n"
        << "             [--block-size 16384|32768|65536 (parallel: also 131072|262144)]\n"
        << "             [--stride 2|4|8|16] [--format bc1|bc4|bc5|bc7|astc]\n"
        << "             [--rdo <lambda>] [--min-savings 0..99] [--threads N]\n"
        << "  cyfold_cli decompress <in> <out> [--max-size-mb N] [--threads N]\n"
        << "  cyfold_cli inspect <in> [--max-size-mb N]\n"
        << "  cyfold_cli bench [--size-mb N]\n"
        << "  cyfold_cli verify-gpu <in> [--shaders <spv_dir>]\n";
}

int cmdCompress(int argc, char** argv) {
    CYFOLD_TRACE_SCOPE("CyFold.CLI.Compress");
    if (argc < 4) {
        printUsage();
        return 1;
    }
    const std::string inPath = argv[2];
    const std::string outPath = argv[3];

    cyfold::CompressOptions opts{};
    ArgCursor cur{argc, argv, 3};
    for (cur.i = 4; cur.i < argc; ++cur.i) {
        const std::string_view arg(argv[cur.i]);
        uint64_t n = 0u;
        std::string_view v;
        if (arg == "--profile") {
            if (!cur.value(arg, v)) return 1;
            if (v == "fast") opts.profile = cyfold::Profile::Fast;
            else if (v == "balanced") opts.profile = cyfold::Profile::Balanced;
            else if (v == "structured") opts.profile = cyfold::Profile::Structured;
            else if (v == "texture") opts.profile = cyfold::Profile::Texture;
            else if (v == "auto") opts.profile = cyfold::Profile::Auto;
            else { std::cerr << "Unknown profile: " << v << "\n"; return 1; }
        } else if (arg == "--level") {
            if (!cur.number(arg, 1u, 9u, n)) return 1;
            opts.level = static_cast<uint8_t>(n);
        } else if (arg == "--layout") {
            if (!cur.value(arg, v)) return 1;
            if (v == "classic") opts.frameLayout = cyfold::FrameLayout::Classic;
            else if (v == "parallel") opts.frameLayout = cyfold::FrameLayout::Parallel;
            else { std::cerr << "Unknown layout: " << v << " (expected classic or parallel)\n"; return 1; }
        } else if (arg == "--block-size") {
            if (!cur.number(arg, 16384u, cyfold::kParallelLayoutMaxBlockSize, n)) return 1;
            if (!cyfold::isValidBlockSizeForLayout(static_cast<uint32_t>(n), cyfold::FrameLayout::Parallel)) {
                std::cerr << "--block-size must be 16384, 32768, 65536, 131072 or 262144\n";
                return 1;
            }
            opts.blockSize = static_cast<uint32_t>(n);
        } else if (arg == "--stride") {
            if (!cur.number(arg, 2u, 16u, n)) return 1;
            if (!cyfold::isValidStructuredStride(static_cast<uint32_t>(n))) {
                std::cerr << "--stride must be 2, 4, 8 or 16\n";
                return 1;
            }
            opts.structuredStride = static_cast<uint8_t>(n);
        } else if (arg == "--format") {
            if (!cur.value(arg, v)) return 1;
            if (v == "bc1") opts.textureFormat = cyfold::TextureFormat::BC1;
            else if (v == "bc4") opts.textureFormat = cyfold::TextureFormat::BC4;
            else if (v == "bc5") opts.textureFormat = cyfold::TextureFormat::BC5;
            else if (v == "bc7") opts.textureFormat = cyfold::TextureFormat::BC7;
            else if (v == "astc") opts.textureFormat = cyfold::TextureFormat::ASTC;
            else { std::cerr << "Unknown texture format: " << v << "\n"; return 1; }
        } else if (arg == "--rdo") {
            if (!cur.value(arg, v)) return 1;
            if (!parseFloat(v, 0.0f, 1000.0f, opts.rdoLambda)) {
                std::cerr << "Invalid value for --rdo: '" << v << "' (expected 0..1000)\n";
                return 1;
            }
        } else if (arg == "--min-savings") {
            if (!cur.number(arg, 0u, 99u, n)) return 1;
            opts.minSavingsPercent = static_cast<uint8_t>(n);
        } else if (arg == "--threads") {
            if (!cur.number(arg, 0u, 1024u, n)) return 1;
            opts.maxThreads = static_cast<uint32_t>(n);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return 1;
        }
    }

    std::vector<uint8_t> input;
    if (!readFileBytes(inPath, input)) {
        std::cerr << "Failed to read input file: " << inPath << "\n";
        return 1;
    }

    const auto t0 = std::chrono::steady_clock::now();
    auto res = cyfold::compress(input, opts);
    const auto t1 = std::chrono::steady_clock::now();
    if (!res.isOk()) {
        std::cerr << "Compression failed: " << res.status().toString() << "\n";
        return 1;
    }
    if (!writeFileBytes(outPath, res.value())) {
        std::cerr << "Failed to write output file: " << outPath << "\n";
        return 1;
    }

    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    const double ratio = res.value().empty() ? 1.0 : static_cast<double>(input.size()) / static_cast<double>(res.value().size());
    std::cout << "Compressed " << input.size() << " -> " << res.value().size()
              << " bytes (" << std::fixed << std::setprecision(2) << ratio << "x) in "
              << ms << " ms [profile=" << cyfold::profileName(opts.profile)
              << ", level=" << static_cast<int>(opts.level) << ", layout=" << cyfold::frameLayoutName(opts.frameLayout)
              << "]\n";
    return 0;
}

// Parses the decode-side options shared by decompress / inspect.
bool parseDecodeOptions(int argc, char** argv, int first, cyfold::DecodeLimits& limits, uint32_t* threads) {
    ArgCursor cur{argc, argv, first};
    for (cur.i = first; cur.i < argc; ++cur.i) {
        const std::string_view arg(argv[cur.i]);
        uint64_t n = 0u;
        if (arg == "--max-size-mb") {
            if (!cur.number(arg, 1u, 1u << 30u, n)) return false;
            limits.maxUncompressedBytes = n * 1024u * 1024u;
            const uint64_t blocks = (limits.maxUncompressedBytes + cyfold::kMinBlockSize - 1u) / cyfold::kMinBlockSize;
            limits.maxBlockCount = blocks > UINT32_MAX ? UINT32_MAX : static_cast<uint32_t>(blocks);
        } else if (arg == "--threads" && threads != nullptr) {
            if (!cur.number(arg, 0u, 1024u, n)) return false;
            *threads = static_cast<uint32_t>(n);
        } else {
            std::cerr << "Unknown option: " << arg << "\n";
            return false;
        }
    }
    return true;
}

int cmdDecompress(int argc, char** argv) {
    CYFOLD_TRACE_SCOPE("CyFold.CLI.Decompress");
    if (argc < 4) {
        printUsage();
        return 1;
    }
    cyfold::DecodeLimits limits{};
    uint32_t threads = 1u;
    if (!parseDecodeOptions(argc, argv, 4, limits, &threads)) {
        return 1;
    }
    std::vector<uint8_t> input;
    if (!readFileBytes(argv[2], input)) {
        std::cerr << "Failed to read input file: " << argv[2] << "\n";
        return 1;
    }
    auto infoRes = cyfold::inspectFrame(input, limits);
    if (!infoRes.isOk()) {
        std::cerr << "Decompression failed: " << infoRes.status().toString() << "\n";
        return 1;
    }
    std::vector<uint8_t> output(static_cast<size_t>(infoRes.value().uncompressedSize));
    cyfold::DefaultJobSystem jobs(threads);
    const auto t0 = std::chrono::steady_clock::now();
    auto res = threads == 1u ? cyfold::decompressToBuffer(input, output, limits)
                             : cyfold::decompressToBuffer(input, output, limits, jobs);
    const auto t1 = std::chrono::steady_clock::now();
    if (!res.isOk()) {
        std::cerr << "Decompression failed: " << res.status().toString() << "\n";
        return 1;
    }
    if (!writeFileBytes(argv[3], output)) {
        std::cerr << "Failed to write output file: " << argv[3] << "\n";
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Decompressed " << input.size() << " -> " << output.size()
              << " bytes in " << std::fixed << std::setprecision(2) << ms << " ms\n";
    return 0;
}

int cmdInspect(int argc, char** argv) {
    CYFOLD_TRACE_SCOPE("CyFold.CLI.Inspect");
    if (argc < 3) {
        printUsage();
        return 1;
    }
    cyfold::DecodeLimits limits{};
    if (!parseDecodeOptions(argc, argv, 3, limits, nullptr)) {
        return 1;
    }
    std::vector<uint8_t> input;
    if (!readFileBytes(argv[2], input)) {
        std::cerr << "Failed to read input file: " << argv[2] << "\n";
        return 1;
    }
    auto res = cyfold::inspectFrame(input, limits);
    if (!res.isOk()) {
        std::cerr << "Inspect failed: " << res.status().toString() << "\n";
        return 1;
    }
    const auto& info = res.value();
    uint32_t modeCounts[5] = {};
    for (const auto& b : info.blocks) {
        const uint32_t m = b.blockCodecMode & 0xFFu;
        if (m < 5u) ++modeCounts[m];
    }
    const double ratio = input.empty() ? 1.0 : static_cast<double>(info.uncompressedSize) / static_cast<double>(input.size());
    std::cout << "CyFold Frame Inspect:\n"
              << "  CompressedSize   : " << input.size() << " bytes\n"
              << "  UncompressedSize : " << info.uncompressedSize << " bytes\n"
              << "  Ratio            : " << std::fixed << std::setprecision(2) << ratio << "x\n"
              << "  Profile          : " << cyfold::profileName(info.profile)
              << " (level " << static_cast<int>(info.level) << ")\n"
              << "  Layout           : " << cyfold::frameLayoutName(info.layout) << "\n"
              << "  BlockSize        : " << info.blockSize << " bytes\n"
              << "  BlockCount       : " << info.blockCount << "\n"
              << "  Modes            : StoredRaw=" << modeCounts[0]
              << " Fast=" << modeCounts[1]
              << " Balanced=" << modeCounts[2]
              << " Structured=" << modeCounts[3]
              << " Texture=" << modeCounts[4] << "\n"
              << "  FrameXXH64       : 0x" << std::hex << std::setw(16) << std::setfill('0')
              << info.frameChecksumXxh64 << std::dec << std::setfill(' ') << "\n";
    return 0;
}

int cmdBench(int argc, char** argv) {
    CYFOLD_TRACE_SCOPE("CyFold.CLI.Bench");
    size_t sizeMb = 4u;
    for (int i = 2; i < argc; ++i) {
        uint64_t n = 0u;
        if (std::string_view(argv[i]) == "--size-mb" && i + 1 < argc && parseUnsigned(argv[i + 1], 1u, 4096u, n)) {
            sizeMb = static_cast<size_t>(n);
            ++i;
        } else {
            std::cerr << "Usage: cyfold_cli bench [--size-mb 1..4096]\n";
            return 1;
        }
    }
    const size_t totalBytes = sizeMb * 1024u * 1024u;
    std::vector<uint8_t> data(totalBytes);
    for (size_t i = 0u; i < totalBytes; ++i) {
        data[i] = static_cast<uint8_t>(((i >> 3u) + (i & 31u) * 5u) & 0xFFu);
    }

    std::cout << "CyFold Quick Bench (" << sizeMb << " MiB, SIMD="
              << cyfold::simdBackendName(cyfold::activeSimdBackend()) << ")\n";
    for (auto profile : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured, cyfold::Profile::Auto}) {
        cyfold::CompressOptions opts{};
        opts.profile = profile;
        opts.level = 5u;
        opts.maxThreads = 4u;

        const auto t0 = std::chrono::steady_clock::now();
        auto c = cyfold::compress(data, opts);
        const auto t1 = std::chrono::steady_clock::now();
        if (!c.isOk()) {
            std::cerr << "  " << cyfold::profileName(profile) << ": compression failed: " << c.status().toString() << "\n";
            return 1;
        }
        auto d = cyfold::decompress(c.value());
        const auto t2 = std::chrono::steady_clock::now();

        const double encSec = std::chrono::duration<double>(t1 - t0).count();
        const double decSec = std::chrono::duration<double>(t2 - t1).count();
        const double ratio = static_cast<double>(totalBytes) / static_cast<double>(c.value().size());
        std::cout << "  " << std::setw(10) << cyfold::profileName(profile)
                  << " | ratio=" << std::fixed << std::setprecision(2) << ratio << "x"
                  << " | enc=" << (static_cast<double>(totalBytes) / (encSec * 1e6)) << " MB/s"
                  << " | dec1T=" << (static_cast<double>(totalBytes) / (decSec * 1e9)) << " GB/s"
                  << " | ok=" << (d.isOk() && d.value() == data ? "YES" : "NO") << "\n";
    }
    return 0;
}

int cmdVerifyGpu(int argc, char** argv) {
    CYFOLD_TRACE_SCOPE("CyFold.CLI.VerifyGPU");
#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    if (argc < 3) {
        printUsage();
        return 1;
    }
    const std::string inPath = argv[2];
    std::string shaderDir = CYFOLD_SHADER_BINARY_DIR;
    for (int i = 3; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--shaders" && i + 1 < argc) {
            shaderDir = argv[++i];
        }
    }
    std::vector<uint8_t> compressed;
    if (!readFileBytes(inPath, compressed)) {
        std::cerr << "Failed to read compressed file: " << inPath << "\n";
        return 1;
    }
    auto cpuRes = cyfold::decompress(compressed);
    if (!cpuRes.isOk()) {
        std::cerr << "CPU decode failed: " << cpuRes.status().toString() << "\n";
        return 1;
    }

    cyfold::gpu::VulkanRunner runner;
    cyfold::gpu::VulkanRunnerConfig cfg{};
    cfg.shaderSpvDir = shaderDir;
    cfg.enableValidation = true;
    auto initSt = runner.initialize(cfg);
    if (!initSt.isOk()) {
        std::cerr << "VulkanRunner init failed: " << initSt.toString() << "\n";
        return 1;
    }

    std::vector<uint8_t> gpuOut;
    cyfold::gpu::GpuDecodeStats stats{};
    auto gpuSt = runner.decompressFrame(compressed, gpuOut, &stats);
    if (!gpuSt.isOk()) {
        std::cerr << "GPU decode failed: " << gpuSt.toString() << "\n";
        return 1;
    }

    const bool exact = (gpuOut == cpuRes.value());
    const uint32_t valErrs = runner.validationErrorCount();
    std::cout << "GPU Verification (" << runner.deviceName() << "):\n"
              << "  Shader           : " << cyfold::gpuDecodeShaderName(stats.shader) << "\n"
              << "  Blocks           : " << stats.blockCount << "\n"
              << "  GPU Kernel       : " << std::fixed << std::setprecision(3) << stats.gpuKernelMs
              << " ms (" << stats.gpuThroughputGBps << " GB/s)\n"
              << "  Bit-Exact Parity : " << (exact ? "PASS (GPU == CPU)" : "FAIL") << "\n"
              << "  ValidationErrors : " << valErrs << "\n";
    return (exact && valErrs == 0u) ? 0 : 1;
#else
    (void)argc;
    (void)argv;
    std::cerr << "verify-gpu requires building with CyFold::VulkanRunner enabled.\n";
    return 1;
#endif
}

int runCommand(int argc, char** argv) {
    if (argc < 2) {
        printUsage();
        return 1;
    }
    const std::string_view cmd(argv[1]);
    if (cmd == "compress") return cmdCompress(argc, argv);
    if (cmd == "decompress") return cmdDecompress(argc, argv);
    if (cmd == "inspect") return cmdInspect(argc, argv);
    if (cmd == "bench") return cmdBench(argc, argv);
    if (cmd == "verify-gpu") return cmdVerifyGpu(argc, argv);
    printUsage();
    return 1;
}

#if CYFOLD_TRACE_ENABLED
int runTracedCommand(int argc, char** argv, const char* path) {
    cyi::Session session;
    cyi::Config config;
    config.file = path;
    config.max_threads = std::max<size_t>(32u, static_cast<size_t>(std::thread::hardware_concurrency()) + 2u);
    config.events_per_thread = 8192u;
    std::string error;
    const bool tracing = session.Start(config, error);
    if (!tracing) {
        std::cerr << "Unable to start trace: " << error << "; continuing command.\n";
    }
    CYFOLD_TRACE_THREAD_NAME("CyFold CLI");
    CYI_FRAME_BEGIN(0);
    int result;
    {
        CYFOLD_TRACE_SCOPE("CyFold.CLI.Command");
        result = runCommand(argc, argv);
        if (result != 0) {
            CYFOLD_TRACE_LOG(Error, "CyFold.CLI", "Command failed; see command output for details");
        }
    }
    CYI_FRAME_END();
    // Command-owned job systems and Vulkan runners have returned and joined
    // their workers before the application closes the session.
    session.Stop();
    if (tracing) {
        try {
            const auto snapshot = session.Read();
            if (!snapshot.error.empty()) {
                std::cerr << "Trace error: " << snapshot.error << "\n";
            }
            if (snapshot.dropped != 0u || snapshot.oversized != 0u) {
                std::cerr << "Trace contains dropped or oversized events; timings may be incomplete.\n";
            }
        } catch (const std::exception& e) {
            std::cerr << "Unable to read trace summary: " << e.what() << "\n";
        }
    }
    return result;
}
#endif

} // namespace

int main(int argc, char** argv) {
    if (argc > 1 && std::string_view(argv[1]) == "--trace") {
        if (argc < 4 || argv[2][0] == '\0') {
            std::cerr << "Expected --trace <capture.cytrace> followed by a command.\n";
            return 1;
        }
#if CYFOLD_TRACE_ENABLED
        return runTracedCommand(argc - 2, argv + 2, argv[2]);
#else
        std::cerr << "Trace capture requires building CyFold with -DCYFOLD_TRACE=ON.\n";
        return 1;
#endif
    }
    return runCommand(argc, argv);
}

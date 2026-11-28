#include <chrono>
#include <cstdint>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <string>
#include <string_view>
#include <vector>

#include "cyfold/CyFold.h"

#if defined(CYFOLD_HAS_VULKAN_RUNNER) && CYFOLD_HAS_VULKAN_RUNNER
    #include "cyfold/gpu/VulkanRunner.h"
#endif

namespace {

bool readFileBytes(const std::string& path, std::vector<uint8_t>& out) {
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
    std::ofstream ofs(path, std::ios::binary | std::ios::trunc);
    if (!ofs.is_open()) {
        return false;
    }
    if (!data.empty()) {
        ofs.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()));
    }
    return ofs.good();
}

void printUsage() {
    std::cout
        << "CyFold CLI v" << cyfold::versionString() << " (SIMD: "
        << cyfold::simdBackendName(cyfold::activeSimdBackend()) << ")\n"
        << "Usage:\n"
        << "  cyfold_cli compress <in> <out> [--profile fast|balanced|structured|texture]\n"
        << "             [--level 1..9] [--block-size 16384|32768|65536]\n"
        << "             [--stride 2|4|8|16] [--format bc1|bc4|bc5|bc7|astc]\n"
        << "             [--rdo <lambda>] [--threads N]\n"
        << "  cyfold_cli decompress <in> <out>\n"
        << "  cyfold_cli inspect <in>\n"
        << "  cyfold_cli bench [--size-mb N]\n"
        << "  cyfold_cli verify-gpu <in> [--shaders <spv_dir>]\n";
}

int cmdCompress(int argc, char** argv) {
    if (argc < 4) {
        printUsage();
        return 1;
    }
    const std::string inPath = argv[2];
    const std::string outPath = argv[3];

    cyfold::CompressOptions opts{};
    for (int i = 4; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        auto nextVal = [&]() -> std::string_view {
            return (i + 1 < argc) ? std::string_view(argv[++i]) : std::string_view{};
        };
        if (arg == "--profile") {
            const auto v = nextVal();
            if (v == "fast") opts.profile = cyfold::Profile::Fast;
            else if (v == "balanced") opts.profile = cyfold::Profile::Balanced;
            else if (v == "structured") opts.profile = cyfold::Profile::Structured;
            else if (v == "texture") opts.profile = cyfold::Profile::Texture;
            else { std::cerr << "Unknown profile: " << v << "\n"; return 1; }
        } else if (arg == "--level") {
            opts.level = static_cast<uint8_t>(std::stoi(std::string(nextVal())));
        } else if (arg == "--block-size") {
            opts.blockSize = static_cast<uint32_t>(std::stoul(std::string(nextVal())));
        } else if (arg == "--stride") {
            opts.structuredStride = static_cast<uint8_t>(std::stoi(std::string(nextVal())));
        } else if (arg == "--format") {
            const auto v = nextVal();
            if (v == "bc1") opts.textureFormat = cyfold::TextureFormat::BC1;
            else if (v == "bc4") opts.textureFormat = cyfold::TextureFormat::BC4;
            else if (v == "bc5") opts.textureFormat = cyfold::TextureFormat::BC5;
            else if (v == "bc7") opts.textureFormat = cyfold::TextureFormat::BC7;
            else if (v == "astc") opts.textureFormat = cyfold::TextureFormat::ASTC;
            else { std::cerr << "Unknown texture format: " << v << "\n"; return 1; }
        } else if (arg == "--rdo") {
            opts.rdoLambda = std::stof(std::string(nextVal()));
        } else if (arg == "--threads") {
            opts.maxThreads = static_cast<uint32_t>(std::stoul(std::string(nextVal())));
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
              << ", level=" << static_cast<int>(opts.level) << "]\n";
    return 0;
}

int cmdDecompress(int argc, char** argv) {
    if (argc < 4) {
        printUsage();
        return 1;
    }
    std::vector<uint8_t> input;
    if (!readFileBytes(argv[2], input)) {
        std::cerr << "Failed to read input file: " << argv[2] << "\n";
        return 1;
    }
    const auto t0 = std::chrono::steady_clock::now();
    auto res = cyfold::decompress(input);
    const auto t1 = std::chrono::steady_clock::now();
    if (!res.isOk()) {
        std::cerr << "Decompression failed: " << res.status().toString() << "\n";
        return 1;
    }
    if (!writeFileBytes(argv[3], res.value())) {
        std::cerr << "Failed to write output file: " << argv[3] << "\n";
        return 1;
    }
    const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    std::cout << "Decompressed " << input.size() << " -> " << res.value().size()
              << " bytes in " << std::fixed << std::setprecision(2) << ms << " ms\n";
    return 0;
}

int cmdInspect(int argc, char** argv) {
    if (argc < 3) {
        printUsage();
        return 1;
    }
    std::vector<uint8_t> input;
    if (!readFileBytes(argv[2], input)) {
        std::cerr << "Failed to read input file: " << argv[2] << "\n";
        return 1;
    }
    auto res = cyfold::inspectFrame(input);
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
              << "  BlockSize        : " << info.blockSize << " bytes\n"
              << "  BlockCount       : " << info.blockCount << "\n"
              << "  Modes            : StoredRaw=" << modeCounts[0]
              << " Fast=" << modeCounts[1]
              << " Balanced=" << modeCounts[2]
              << " Structured=" << modeCounts[3]
              << " Texture=" << modeCounts[4] << "\n"
              << "  FrameXXH64       : 0x" << std::hex << info.frameChecksumXxh64 << std::dec << "\n";
    return 0;
}

int cmdBench(int argc, char** argv) {
    size_t sizeMb = 4u;
    for (int i = 2; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--size-mb" && i + 1 < argc) {
            sizeMb = static_cast<size_t>(std::stoul(argv[++i]));
        }
    }
    const size_t totalBytes = sizeMb * 1024u * 1024u;
    std::vector<uint8_t> data(totalBytes);
    for (size_t i = 0u; i < totalBytes; ++i) {
        data[i] = static_cast<uint8_t>(((i >> 3u) + (i & 31u) * 5u) & 0xFFu);
    }

    std::cout << "CyFold Quick Bench (" << sizeMb << " MiB, SIMD="
              << cyfold::simdBackendName(cyfold::activeSimdBackend()) << ")\n";
    for (auto profile : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured}) {
        cyfold::CompressOptions opts{};
        opts.profile = profile;
        opts.level = 5u;
        opts.maxThreads = 4u;

        const auto t0 = std::chrono::steady_clock::now();
        auto c = cyfold::compress(data, opts);
        const auto t1 = std::chrono::steady_clock::now();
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

} // namespace

int main(int argc, char** argv) {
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

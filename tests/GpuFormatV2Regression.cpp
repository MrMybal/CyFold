// Format v2 GPU regression: DecodeFastV2 (intra-block parallel LZ) must be bit-exact with the CPU
// decoder, and must accept / reject exactly the same malformed payloads.
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

#include "cyfold/CyFold.h"
#include "cyfold/gpu/VulkanRunner.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] GpuFormatV2Regression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

struct Rng {
    uint64_t x = 0xC0FFEE1234567ULL;
    uint32_t next() {
        x ^= x << 13u;
        x ^= x >> 7u;
        x ^= x << 17u;
        return static_cast<uint32_t>(x >> 16u);
    }
};

std::vector<uint8_t> makeText(size_t size) {
    static const char* words[] = {"vertex", "index", "meshlet", "material", "albedo", "normal", "roughness",
                                  "{\"lod\":", "0.125,", "cluster", "bounds", "texture", "streaming", "\n"};
    Rng rng;
    std::vector<uint8_t> out;
    out.reserve(size);
    while (out.size() < size) {
        const char* w = words[rng.next() % 14u];
        for (const char* p = w; *p != '\0' && out.size() < size; ++p) out.push_back(static_cast<uint8_t>(*p));
        if (out.size() < size) out.push_back(' ');
    }
    return out;
}

std::vector<uint8_t> makeRandom(size_t size, uint64_t seed) {
    Rng rng;
    rng.x ^= seed * 0x2545F4914F6CDD1DULL;
    std::vector<uint8_t> out(size);
    for (auto& b : out) b = static_cast<uint8_t>(rng.next());
    return out;
}

std::vector<uint8_t> makeLongRuns() {
    std::vector<uint8_t> noise = makeRandom(70000u, 7u);
    std::vector<uint8_t> out = noise;
    out.resize(out.size() + 150000u, 0u);
    out.insert(out.end(), noise.begin(), noise.begin() + 30000);
    out.resize(out.size() + 1000u, 0xABu);
    return out;
}

// Short periods (offsets 1..7) with literal noise: stresses the in-step dependency chase.
std::vector<uint8_t> makePeriodic(size_t size) {
    std::vector<uint8_t> out;
    out.reserve(size);
    Rng rng;
    while (out.size() < size) {
        const uint32_t period = 1u + rng.next() % 7u;
        const uint32_t len = 4u + rng.next() % 900u;
        uint8_t pat[7];
        for (auto& p : pat) p = static_cast<uint8_t>(rng.next());
        for (uint32_t i = 0u; i < len && out.size() < size; ++i) out.push_back(pat[i % period]);
        const uint32_t lits = rng.next() % 23u;
        for (uint32_t i = 0u; i < lits && out.size() < size; ++i) out.push_back(static_cast<uint8_t>(rng.next()));
    }
    return out;
}

// Fixed-size records, each a copy of the previous one with one byte changed: every match copies
// the previous record (offset = record size), i.e. the longest dependency chains inside one resolve
// step (pointer-jumping worst case).
std::vector<uint8_t> makeRecords(size_t size, uint32_t recordBytes) {
    std::vector<uint8_t> out(size);
    Rng rng;
    for (size_t i = 0u; i < size; ++i) {
        out[i] = (i < recordBytes || i % recordBytes == 7u) ? static_cast<uint8_t>(rng.next()) : out[i - recordBytes];
    }
    return out;
}

std::vector<uint8_t> readFilePrefix(const char* path, size_t maxBytes) {
    std::ifstream f(path, std::ios::binary);
    if (!f) return {};
    std::vector<uint8_t> data(maxBytes);
    f.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(maxBytes));
    data.resize(static_cast<size_t>(f.gcount()));
    return data;
}

void verifyV2(cyfold::gpu::VulkanRunner& runner, const std::string& label, const std::vector<uint8_t>& input,
              uint32_t blockSize, uint8_t level) {
    cyfold::CompressOptions o{};
    o.formatVersion = 2u;
    o.blockSize = blockSize;
    o.level = level;
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) return;
    cyfold::DecodeLimits lim{};
    lim.maxExpansionRatio = 0u; // all-zero 256 KiB blocks exceed the default 1024:1 cap
    auto cpu = cyfold::decompress(comp.value(), lim);
    CHECK(cpu.isOk() && cpu.value() == input);
    std::vector<uint8_t> gpuOut;
    cyfold::gpu::GpuDecodeStats stats{};
    const cyfold::Status st = runner.decompressFrame(comp.value(), gpuOut, &stats, lim);
    CHECK(st.isOk());
    if (!st.isOk()) {
        std::cerr << "  GPU failed for " << label << " bs=" << blockSize << ": " << st.toString() << "\n";
        return;
    }
    CHECK(stats.shader == cyfold::GpuDecodeShader::DecodeFastV2);
    const bool exact = gpuOut == input;
    CHECK(exact);
    if (!exact) {
        for (size_t i = 0u; i < std::min(gpuOut.size(), input.size()); ++i) {
            if (gpuOut[i] != input[i]) {
                std::cerr << "  FIRST MISMATCH " << label << " bs=" << blockSize << " at byte " << i << "\n";
                break;
            }
        }
        return;
    }
    std::cout << "[V2 GPU==CPU BIT-EXACT] " << label << " bs=" << blockSize << " L" << int(level)
              << " | blocks=" << stats.blockCount << " | " << input.size() << " -> " << comp.value().size()
              << " B | kernel=" << stats.gpuKernelMs << " ms\n";
}

// Mutates FastV2 payload bytes (container left valid) and checks GPU / CPU agreement.
void fuzzParity(cyfold::gpu::VulkanRunner& runner, const char* label, const std::vector<uint8_t>& input,
                uint32_t blockSize, int iterations) {
    cyfold::CompressOptions o{};
    o.formatVersion = 2u;
    o.blockSize = blockSize;
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) return;
    auto info = cyfold::inspectFrame(comp.value());
    CHECK(info.isOk());
    if (!info.isOk()) return;

    cyfold::DecodeLimits noSums{};
    noSums.verifyBlockChecksums = false;
    noSums.verifyFrameChecksum = false;

    Rng rng;
    int agreeReject = 0;
    int agreeAccept = 0;
    for (int iter = 0; iter < iterations; ++iter) {
        std::vector<uint8_t> frame = comp.value();
        const auto& d = info.value().blocks[rng.next() % info.value().blockCount];
        if ((d.blockCodecMode & 0xFFu) != cyfold::gpu::kBlockModeFast || d.compressedSize == 0u) continue;
        uint8_t* p = frame.data() + cyfold::blockCompressedOffset(d);
        const uint32_t flips = 1u + rng.next() % 3u;
        for (uint32_t f = 0u; f < flips; ++f) {
            const uint32_t span = (rng.next() & 1u) ? std::min<uint32_t>(d.compressedSize, 256u) : d.compressedSize;
            p[rng.next() % span] ^= static_cast<uint8_t>(1u << (rng.next() % 8u));
        }
        auto cpu = cyfold::decompress(frame, noSums);
        std::vector<uint8_t> gpuOut;
        const cyfold::Status st = runner.decompressFrame(frame, gpuOut, nullptr, noSums);
        CHECK(!runner.deviceLost());
        CHECK(cpu.isOk() == st.isOk());
        if (cpu.isOk() != st.isOk()) {
            std::cerr << "  parity mismatch " << label << " iter " << iter << ": cpu="
                      << (cpu.isOk() ? std::string("ok") : cpu.status().toString()) << " gpu=" << st.toString() << "\n";
            continue;
        }
        if (cpu.isOk()) {
            CHECK(gpuOut == cpu.value());
            ++agreeAccept;
        } else {
            ++agreeReject;
        }
    }
    std::cout << "[V2 FUZZ PARITY] " << label << " : reject=" << agreeReject << " accept=" << agreeAccept << "\n";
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
    std::cout << "[INFO] Vulkan GPU: " << runner.deviceName() << "\n";

    const auto text = makeText(1000000u + 77u);
    const auto periodic = makePeriodic(800000u);
    const auto longRuns = makeLongRuns();
    const auto noise = makeRandom(200000u, 3u);
    const std::vector<uint8_t> zeros(700001u, 0u);

    for (uint32_t bs : {16384u, 65536u, 131072u, 262144u}) {
        for (uint8_t lv : {uint8_t{1u}, uint8_t{5u}, uint8_t{9u}}) {
            verifyV2(runner, "text", text, bs, lv);
            verifyV2(runner, "periodic", periodic, bs, lv);
        }
        verifyV2(runner, "longRuns", longRuns, bs, 5u);
        verifyV2(runner, "records8", makeRecords(300000u, 8u), bs, 5u);
        verifyV2(runner, "records24", makeRecords(300000u, 24u), bs, 5u);
        verifyV2(runner, "noise", noise, bs, 5u);
        verifyV2(runner, "zeros", zeros, bs, 5u);
    }
    for (size_t n : {1u, 2u, 3u, 5u, 9u, 33u, 1000u, 70001u}) {
        verifyV2(runner, "small", makeText(n), 65536u, 5u);
    }

    // Real data when available (Windows system DLL, plain C headers).
    const char* realFiles[] = {"C:/Windows/System32/nvcuvid.dll", "C:/Windows/System32/kernel32.dll"};
    for (const char* path : realFiles) {
        const auto data = readFilePrefix(path, 8u << 20u);
        if (data.empty()) continue;
        for (uint32_t bs : {65536u, 262144u}) {
            verifyV2(runner, path, data, bs, 5u);
        }
    }

    fuzzParity(runner, "text/64K", text, 65536u, 600);
    fuzzParity(runner, "periodic/256K", periodic, 262144u, 600);
    fuzzParity(runner, "longRuns/256K", longRuns, 262144u, 300);
    fuzzParity(runner, "records24/64K", makeRecords(300000u, 24u), 65536u, 300);

    // v1 frames keep going through the v1 shaders.
    {
        cyfold::CompressOptions o{};
        auto c = cyfold::compress(text, o);
        CHECK(c.isOk());
        std::vector<uint8_t> out;
        cyfold::gpu::GpuDecodeStats stats{};
        CHECK(c.isOk() && runner.decompressFrame(c.value(), out, &stats).isOk() && out == text);
        CHECK(stats.shader == cyfold::GpuDecodeShader::DecodeFast);
    }

    CHECK(!runner.deviceLost());
    const uint32_t valErrs = runner.validationErrorCount();
    for (const auto& m : runner.validationMessages()) std::cerr << "  [VK VALIDATION] " << m << "\n";
    CHECK(valErrs == 0u);
    runner.shutdown();

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] GpuFormatV2Regression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] GpuFormatV2Regression PASSED\n";
    return 0;
}

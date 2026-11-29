// Parallel frame layout GPU regression: the DecodeParallel* shaders must be bit-exact with the CPU
// decoder for every profile, and must accept / reject exactly the same malformed payloads.
#include <cmath>
#include <cstdint>
#include <cstring>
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
        std::cerr << "[FAIL] GpuParallelLayoutRegression.cpp:" << line << " -> " << expr << "\n";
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

// Short periods (offsets 1..7) with literal noise: stresses the in-step dependency resolution.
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

// Fixed-size records, each a copy of the previous one with one byte changed: every match copies the
// previous record (longest dependency chains inside one resolve step; repeat offsets for Balanced).
std::vector<uint8_t> makeRecords(size_t size, uint32_t recordBytes) {
    std::vector<uint8_t> out(size);
    Rng rng;
    for (size_t i = 0u; i < size; ++i) {
        out[i] = (i < recordBytes || i % recordBytes == 7u) ? static_cast<uint8_t>(rng.next()) : out[i - recordBytes];
    }
    return out;
}

std::vector<uint8_t> makeFloatSoa(size_t size) {
    std::vector<uint8_t> out(size & ~size_t{3u});
    for (size_t i = 0u; i * 4u < out.size(); ++i) {
        const float f = 250.0f + std::sin(static_cast<float>(i) * 0.001f) * 8.0f;
        std::memcpy(out.data() + i * 4u, &f, 4u);
    }
    return out;
}

// u16 values in a narrow range: BitPackRle-friendly for Structured stride 2.
std::vector<uint8_t> makeU16Narrow(size_t size) {
    std::vector<uint8_t> out(size & ~size_t{1u});
    Rng rng;
    for (size_t i = 0u; i * 2u < out.size(); ++i) {
        const uint16_t v = static_cast<uint16_t>(1000u + (i % 64u) * 3u + (rng.next() & 3u));
        out[i * 2u] = static_cast<uint8_t>(v & 0xFFu);
        out[i * 2u + 1u] = static_cast<uint8_t>(v >> 8u);
    }
    return out;
}

std::vector<uint8_t> makeBcBlocks(size_t size, uint32_t blockBytes) {
    std::vector<uint8_t> out((size / blockBytes) * blockBytes);
    Rng rng;
    for (size_t i = 0u; i < out.size() / blockBytes; ++i) {
        uint8_t* b = out.data() + i * blockBytes;
        b[0] = blockBytes == 16u ? 0x40u : static_cast<uint8_t>(0x80u | ((i / 64u) & 0x3Fu));
        b[1] = static_cast<uint8_t>((i / 8u) & 0x7Fu);
        for (uint32_t k = 2u; k < blockBytes; ++k) {
            b[k] = (k < 6u) ? static_cast<uint8_t>((i / 16u) * k) : static_cast<uint8_t>(rng.next() & 0x0Fu);
        }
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

cyfold::DecodeLimits noRatio() {
    cyfold::DecodeLimits lim{};
    lim.maxExpansionRatio = 0u; // all-zero 256 KiB blocks exceed the default 1024:1 cap
    return lim;
}

cyfold::DecodeLimits noChecks() {
    cyfold::DecodeLimits lim = noRatio();
    lim.verifyBlockChecksums = false;
    lim.verifyFrameChecksum = false;
    return lim;
}

cyfold::CompressOptions par(cyfold::Profile profile, uint32_t blockSize, uint8_t level) {
    cyfold::CompressOptions o{};
    o.profile = profile;
    o.level = level;
    o.blockSize = blockSize;
    o.frameLayout = cyfold::FrameLayout::Parallel;
    return o;
}

bool isParallelShader(cyfold::GpuDecodeShader s) {
    return s == cyfold::GpuDecodeShader::DecodeParallelFast || s == cyfold::GpuDecodeShader::DecodeParallelBalanced ||
           s == cyfold::GpuDecodeShader::DecodeParallelStructured || s == cyfold::GpuDecodeShader::DecodeParallelTexture;
}

void verify(cyfold::gpu::VulkanRunner& runner, const std::string& label, const std::vector<uint8_t>& input,
            const cyfold::CompressOptions& o) {
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) return;
    auto cpu = cyfold::decompress(comp.value(), noRatio());
    CHECK(cpu.isOk() && cpu.value() == input);
    std::vector<uint8_t> gpuOut;
    cyfold::gpu::GpuDecodeStats stats{};
    const cyfold::Status st = runner.decompressFrame(comp.value(), gpuOut, &stats, noRatio());
    CHECK(st.isOk());
    if (!st.isOk()) {
        std::cerr << "  GPU failed for " << label << ": " << st.toString() << "\n";
        return;
    }
    CHECK(isParallelShader(stats.shader));
    const bool exact = gpuOut == input;
    CHECK(exact);
    if (!exact) {
        for (size_t i = 0u; i < std::min(gpuOut.size(), input.size()); ++i) {
            if (gpuOut[i] != input[i]) {
                std::cerr << "  FIRST MISMATCH " << label << " at byte " << i << "\n";
                break;
            }
        }
        return;
    }
    std::cout << "[PARALLEL GPU==CPU BIT-EXACT] " << label << " | " << cyfold::gpuDecodeShaderName(stats.shader)
              << " | blocks=" << stats.blockCount << " | " << input.size() << " -> " << comp.value().size()
              << " B | kernel=" << stats.gpuKernelMs << " ms\n";
}

// CPU and GPU must agree on a (possibly malformed) frame: both reject, or both accept with identical
// output. Checksums disabled so the shader's own validation is exercised.
bool agree(cyfold::gpu::VulkanRunner& runner, const std::string& label, const std::vector<uint8_t>& frame,
           bool& accepted) {
    auto cpu = cyfold::decompress(frame, noChecks());
    std::vector<uint8_t> gpuOut;
    const cyfold::Status st = runner.decompressFrame(frame, gpuOut, nullptr, noChecks());
    CHECK(!runner.deviceLost());
    accepted = cpu.isOk();
    if (cpu.isOk() != st.isOk()) {
        std::cerr << "  parity mismatch " << label << ": cpu="
                  << (cpu.isOk() ? std::string("ok") : cpu.status().toString()) << " gpu=" << st.toString() << "\n";
        CHECK(cpu.isOk() == st.isOk());
        return false;
    }
    if (cpu.isOk()) {
        CHECK(gpuOut == cpu.value());
        return gpuOut == cpu.value();
    }
    return true;
}

// Mutates block payload bytes (container left valid) and checks GPU / CPU agreement.
void fuzzParity(cyfold::gpu::VulkanRunner& runner, const std::string& label, const std::vector<uint8_t>& input,
                const cyfold::CompressOptions& o, int iterations) {
    auto comp = cyfold::compress(input, o);
    CHECK(comp.isOk());
    if (!comp.isOk()) return;
    auto info = cyfold::inspectFrame(comp.value(), noRatio());
    CHECK(info.isOk());
    if (!info.isOk()) return;

    Rng rng;
    int rejected = 0;
    int accepted = 0;
    for (int iter = 0; iter < iterations; ++iter) {
        std::vector<uint8_t> frame = comp.value();
        const auto& d = info.value().blocks[rng.next() % info.value().blockCount];
        if ((d.blockCodecMode & 0xFFu) == cyfold::gpu::kBlockModeStoredRaw || d.compressedSize == 0u) continue;
        uint8_t* p = frame.data() + cyfold::blockCompressedOffset(d);
        const uint32_t flips = 1u + rng.next() % 3u;
        for (uint32_t f = 0u; f < flips; ++f) {
            const uint32_t span = (rng.next() & 1u) ? std::min<uint32_t>(d.compressedSize, 256u) : d.compressedSize;
            p[rng.next() % span] ^= static_cast<uint8_t>(1u << (rng.next() % 8u));
        }
        bool acc = false;
        agree(runner, label + " iter " + std::to_string(iter), frame, acc);
        (acc ? accepted : rejected) += 1;
    }
    std::cout << "[PARALLEL FUZZ PARITY] " << label << " : reject=" << rejected << " accept=" << accepted << "\n";
}

void putLe32(std::vector<uint8_t>& v, size_t off, uint32_t x) {
    for (uint32_t i = 0u; i < 4u; ++i) v[off + i] = static_cast<uint8_t>((x >> (8u * i)) & 0xFFu);
}

uint32_t getLe32(const std::vector<uint8_t>& v, size_t off) {
    return static_cast<uint32_t>(v[off]) | (static_cast<uint32_t>(v[off + 1u]) << 8u) |
           (static_cast<uint32_t>(v[off + 2u]) << 16u) | (static_cast<uint32_t>(v[off + 3u]) << 24u);
}

// Crafted malicious frames: header fields of the first non-raw block patched to hostile values. Both
// decoders must reject them (GPU without device loss).
void craftedRejects(cyfold::gpu::VulkanRunner& runner) {
    struct Patch {
        const char* name;
        uint32_t fieldOffset; // inside the block payload
        uint32_t value;
    };
    struct Case {
        const char* name;
        std::vector<uint8_t> input;
        cyfold::CompressOptions opts;
        std::vector<Patch> patches;
    };
    const auto text = makeText(300000u);
    auto texOpts = par(cyfold::Profile::Texture, 65536u, 5u);
    texOpts.textureFormat = cyfold::TextureFormat::BC7;
    auto structOpts = par(cyfold::Profile::Structured, 131072u, 5u);
    std::vector<Case> cases = {
        {"Fast", text, par(cyfold::Profile::Fast, 65536u, 5u),
         {{"tokenCount=0", 0u, 0u}, {"tokenCount huge", 0u, 0xFFFFFFF0u}, {"literalCount huge", 4u, 0x7FFFFFFFu},
          {"matchCount > tokens", 8u, 0xFFFFFFFFu}, {"ext8Count huge", 12u, 0x40000000u},
          {"ext16Count huge", 16u, 0xFFFFFFFFu}, {"offsetWidth=4", 20u, 4u}, {"reserved!=0", 24u, 1u}}},
        {"Balanced", text, par(cyfold::Profile::Balanced, 262144u, 5u),
         {{"seqCount huge", 0u, 0xFFFFFFFFu}, {"litCount > out", 4u, 0x00100000u}, {"trailing > lit", 8u, 0xFFFFFFFFu},
          {"extraSize huge", 12u, 0xFFFFFFF0u}, {"lit slice out", 16u, 0xFFFFFF00u}, {"lit size huge", 20u, 0xFFFFFFF0u},
          {"oc slice at 0", 40u, 0u}, {"oc size huge", 44u, 0x7FFFFFFFu}}},
        {"Structured", makeFloatSoa(400000u), structOpts,
         {{"filterMask bad", 0u, 0x10u}, {"stride 3", 4u, 3u}, {"innerMode 7", 8u, 7u},
          {"filteredSize huge", 12u, 0x01000000u}, {"filteredSize > slot", 12u, 131072u + 4097u}}},
        {"Texture", makeBcBlocks(300000u, 16u), texOpts,
         {{"format 9", 0u, 9u}, {"texBlockCount huge", 4u, 0x10000000u}, {"innerMode 9", 8u, 9u}}},
    };
    for (const Case& c : cases) {
        auto comp = cyfold::compress(c.input, c.opts);
        CHECK(comp.isOk());
        if (!comp.isOk()) continue;
        auto info = cyfold::inspectFrame(comp.value(), noRatio());
        CHECK(info.isOk());
        if (!info.isOk()) continue;
        const cyfold::gpu::BlockDesc* target = nullptr;
        for (const auto& d : info.value().blocks) {
            if ((d.blockCodecMode & 0xFFu) != cyfold::gpu::kBlockModeStoredRaw) {
                target = &d;
                break;
            }
        }
        CHECK(target != nullptr);
        if (target == nullptr) continue;
        // Structured / Texture: patch the 16-byte profile header; their inner payload follows.
        for (const Patch& p : c.patches) {
            std::vector<uint8_t> frame = comp.value();
            const size_t off = static_cast<size_t>(cyfold::blockCompressedOffset(*target)) + p.fieldOffset;
            if (getLe32(frame, off) == p.value) continue;
            putLe32(frame, off, p.value);
            bool acc = false;
            const bool ok = agree(runner, std::string(c.name) + " " + p.name, frame, acc);
            CHECK(!acc);
            std::cout << (ok && !acc ? "[PARALLEL REJECT OK] " : "[PARALLEL REJECT ??] ") << c.name << " " << p.name
                      << "\n";
        }
    }
}

void planTests() {
    // Parallel-layout frames use a per-frame scratch stride of 5 * (blockSize + 4096).
    for (uint32_t bs : {16384u, 65536u, 262144u}) {
        const auto data = makeText(3u * bs + 17u);
        auto comp = cyfold::compress(data, par(cyfold::Profile::Balanced, bs, 5u));
        CHECK(comp.isOk());
        if (!comp.isOk()) continue;
        auto plan = cyfold::buildGpuDispatchPlan(comp.value());
        CHECK(plan.isOk());
        if (!plan.isOk()) continue;
        CHECK(plan.value().scratchStrideBytes == 5u * (bs + 4096u));
        for (const auto& d : plan.value().dispatches) {
            CHECK(isParallelShader(d.shader));
            if (d.usesScratch) CHECK(d.pushConstants.scratchStrideBytes == 5u * (bs + 4096u));
        }
    }
    std::cout << "[PARALLEL PLAN OK]\n";
}

// Structured blocks with explicit filter masks, every stride, odd element counts and tail bytes:
// exercises the parallel BitPackRle / DeltaZigZag / ByteUnshuffle inverse filters.
void filterCases(cyfold::gpu::VulkanRunner& runner, int fuzzIterations) {
    const auto u16 = makeU16Narrow(200000u);
    const auto floats = makeFloatSoa(300000u);
    struct MaskCase {
        const char* name;
        uint8_t mask;
    };
    const MaskCase masks[] = {
        {"delta", static_cast<uint8_t>(cyfold::StructuredFilter::DeltaZigZag)},
        {"bitpack", static_cast<uint8_t>(cyfold::StructuredFilter::BitPackRle)},
        {"delta+bitpack", cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::BitPackRle},
        {"delta+shuffle", cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::ByteShuffle},
        {"all", static_cast<uint8_t>(0x07u)},
    };
    for (uint8_t stride : {uint8_t{2u}, uint8_t{4u}, uint8_t{8u}, uint8_t{16u}}) {
        for (const MaskCase& m : masks) {
            for (uint32_t bs : {16384u, 65536u, 262144u}) {
                for (size_t extra : {size_t{0u}, size_t{1u}, size_t{3u}, size_t{stride} + 1u, size_t{2u * stride} - 1u}) {
                    const auto& base = stride == 2u ? u16 : floats;
                    std::vector<uint8_t> data(base.begin(), base.begin() + static_cast<std::ptrdiff_t>(
                                                                std::min(base.size(), size_t{150002u} + extra)));
                    auto o = par(cyfold::Profile::Structured, bs, 5u);
                    o.structuredStride = stride;
                    o.structuredFilterMask = m.mask;
                    verify(runner, "Structured s" + std::to_string(stride) + " " + m.name + " bs=" + std::to_string(bs) +
                                       " n=" + std::to_string(data.size()),
                           data, o);
                }
            }
        }
    }
    for (uint8_t stride : {uint8_t{2u}, uint8_t{4u}}) {
        auto o = par(cyfold::Profile::Structured, 65536u, 5u);
        o.structuredStride = stride;
        o.structuredFilterMask = cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::BitPackRle;
        fuzzParity(runner, "Structured delta+bitpack s" + std::to_string(stride), stride == 2u ? u16 : floats, o,
                   fuzzIterations);
    }
    for (uint8_t stride : {uint8_t{8u}, uint8_t{16u}}) {
        auto o = par(cyfold::Profile::Structured, 131072u, 1u);
        o.structuredStride = stride;
        o.structuredFilterMask = cyfold::StructuredFilter::DeltaZigZag | cyfold::StructuredFilter::ByteShuffle;
        fuzzParity(runner, "Structured delta+shuffle s" + std::to_string(stride), floats, o, fuzzIterations / 2);
    }
}

void runSuite(cyfold::gpu::VulkanRunner& runner, int fuzzScale) {

    const auto text = makeText(1000000u + 77u);
    const auto periodic = makePeriodic(600000u);
    const auto longRuns = makeLongRuns();
    const auto noise = makeRandom(200000u, 3u);
    const std::vector<uint8_t> zeros(700001u, 0u);
    const auto records = makeRecords(300000u, 24u);
    const auto floats = makeFloatSoa(500000u);
    const auto u16 = makeU16Narrow(300000u);
    const auto bc1 = makeBcBlocks(400000u, 8u);
    const auto bc7 = makeBcBlocks(400000u, 16u);

    for (uint32_t bs : {16384u, 65536u, 131072u, 262144u}) {
        const std::string b = " bs=" + std::to_string(bs);
        for (uint8_t lv : {uint8_t{1u}, uint8_t{5u}, uint8_t{9u}}) {
            const std::string l = " L" + std::to_string(lv);
            for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Auto}) {
                const std::string n = std::string(cyfold::profileName(p)) + b + l;
                verify(runner, n + " text", text, par(p, bs, lv));
                verify(runner, n + " periodic", periodic, par(p, bs, lv));
                verify(runner, n + " records24", records, par(p, bs, lv));
            }
            for (uint8_t stride : {uint8_t{2u}, uint8_t{4u}, uint8_t{8u}}) {
                auto o = par(cyfold::Profile::Structured, bs, lv);
                o.structuredStride = stride;
                verify(runner, "Structured" + b + l + " floats s" + std::to_string(stride), floats, o);
            }
            {
                auto o = par(cyfold::Profile::Structured, bs, lv);
                o.structuredStride = 2u;
                verify(runner, "Structured" + b + l + " u16 s2", u16, o);
            }
            for (cyfold::TextureFormat f : {cyfold::TextureFormat::BC1, cyfold::TextureFormat::BC4,
                                            cyfold::TextureFormat::BC5, cyfold::TextureFormat::BC7,
                                            cyfold::TextureFormat::ASTC}) {
                auto o = par(cyfold::Profile::Texture, bs, lv);
                o.textureFormat = f;
                verify(runner, "Texture" + b + l + " " + std::string(cyfold::textureFormatName(f)),
                       cyfold::textureBlockBytes(f) == 8u ? bc1 : bc7, o);
            }
        }
        for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured}) {
            const std::string n = std::string(cyfold::profileName(p)) + b;
            verify(runner, n + " longRuns", longRuns, par(p, bs, 5u));
            verify(runner, n + " noise", noise, par(p, bs, 5u));
            verify(runner, n + " zeros", zeros, par(p, bs, 5u));
            verify(runner, n + " records8", makeRecords(300000u, 8u), par(p, bs, 5u));
        }
    }
    for (size_t n : {size_t{1u}, size_t{2u}, size_t{3u}, size_t{5u}, size_t{9u}, size_t{33u}, size_t{1000u},
                     size_t{70001u}}) {
        for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Structured,
                                  cyfold::Profile::Auto}) {
            verify(runner, "small " + std::to_string(n) + " " + std::string(cyfold::profileName(p)), makeText(n),
                   par(p, 65536u, 5u));
        }
    }

    // Real data when available (Windows system DLLs).
    for (const char* path : {"C:/Windows/System32/nvcuvid.dll", "C:/Windows/System32/kernel32.dll"}) {
        const auto data = readFilePrefix(path, 4u << 20u);
        if (data.empty()) continue;
        for (uint32_t bs : {65536u, 262144u}) {
            for (cyfold::Profile p : {cyfold::Profile::Fast, cyfold::Profile::Balanced, cyfold::Profile::Auto}) {
                verify(runner, std::string(path) + " " + std::string(cyfold::profileName(p)) + " bs=" + std::to_string(bs),
                       data, par(p, bs, 5u));
            }
        }
    }

    fuzzParity(runner, "Fast text/64K", text, par(cyfold::Profile::Fast, 65536u, 5u), 400 * fuzzScale / 4);
    fuzzParity(runner, "Fast periodic/256K", periodic, par(cyfold::Profile::Fast, 262144u, 5u), 300 * fuzzScale / 4);
    fuzzParity(runner, "Fast records24/64K", records, par(cyfold::Profile::Fast, 65536u, 5u), 200 * fuzzScale / 4);
    fuzzParity(runner, "Balanced text/64K L1", text, par(cyfold::Profile::Balanced, 65536u, 1u), 300 * fuzzScale / 4);
    fuzzParity(runner, "Balanced text/64K L5", text, par(cyfold::Profile::Balanced, 65536u, 5u), 400 * fuzzScale / 4);
    fuzzParity(runner, "Balanced records24/256K L9", records, par(cyfold::Profile::Balanced, 262144u, 9u), 300 * fuzzScale / 4);
    fuzzParity(runner, "Balanced longRuns/256K L5", longRuns, par(cyfold::Profile::Balanced, 262144u, 5u), 300 * fuzzScale / 4);
    {
        auto o = par(cyfold::Profile::Structured, 131072u, 5u);
        fuzzParity(runner, "Structured floats/128K L5", floats, o, 300 * fuzzScale / 4);
        o.level = 1u;
        fuzzParity(runner, "Structured floats/128K L1", floats, o, 300 * fuzzScale / 4);
        o.structuredStride = 2u;
        o.level = 5u;
        fuzzParity(runner, "Structured u16 s2/128K", u16, o, 300 * fuzzScale / 4);
    }
    {
        auto o = par(cyfold::Profile::Texture, 65536u, 5u);
        o.textureFormat = cyfold::TextureFormat::BC7;
        fuzzParity(runner, "Texture BC7/64K L5", bc7, o, 300 * fuzzScale / 4);
        o.textureFormat = cyfold::TextureFormat::BC1;
        o.level = 1u;
        fuzzParity(runner, "Texture BC1/64K L1", bc1, o, 300 * fuzzScale / 4);
    }
    fuzzParity(runner, "Auto text/256K", text, par(cyfold::Profile::Auto, 262144u, 5u), 300 * fuzzScale / 4);

    filterCases(runner, 100 * fuzzScale);
    craftedRejects(runner);
    planTests();

    // Classic frames keep going through the classic shaders.
    {
        auto c = cyfold::compress(text, cyfold::CompressOptions{});
        CHECK(c.isOk());
        std::vector<uint8_t> out;
        cyfold::gpu::GpuDecodeStats stats{};
        CHECK(c.isOk() && runner.decompressFrame(c.value(), out, &stats).isOk() && out == text);
        CHECK(stats.shader == cyfold::GpuDecodeShader::DecodeFast);
    }

}

} // namespace

int main() {
    // Every suite runs on both workgroup sizes of the parallel shaders (256 only where supported).
    for (uint32_t wg : {cyfold::kGpuParallelWorkgroupSize, cyfold::kGpuParallelWorkgroupSizeLarge}) {
        cyfold::gpu::VulkanRunner runner;
        cyfold::gpu::VulkanRunnerConfig cfg{};
        cfg.shaderSpvDir = CYFOLD_SHADER_BINARY_DIR;
        cfg.enableValidation = true;
        cfg.requireValidation = false;
        cfg.parallelWorkgroupSize = wg;
        auto initSt = runner.initialize(cfg);
        if (!initSt.isOk() && wg == cyfold::kGpuParallelWorkgroupSizeLarge) {
            std::cout << "[INFO] 256-thread parallel shaders unavailable: " << initSt.toString() << "\n";
            continue;
        }
        CHECK(initSt.isOk());
        if (!initSt.isOk()) {
            std::cerr << "[FAIL] VulkanRunner::initialize failed: " << initSt.toString() << "\n";
            return 1;
        }
        CHECK(runner.parallelWorkgroupSize() == wg);
        std::cout << "[INFO] Vulkan GPU: " << runner.deviceName() << " | subgroup size = " << runner.subgroupSize()
                  << " | parallel workgroup = " << runner.parallelWorkgroupSize() << " threads\n";
        runSuite(runner, wg == cyfold::kGpuParallelWorkgroupSize ? 4 : 2);

        CHECK(!runner.deviceLost());
        const uint32_t valErrs = runner.validationErrorCount();
        for (const auto& m : runner.validationMessages()) std::cerr << "  [VK VALIDATION] " << m << "\n";
        CHECK(valErrs == 0u);
        runner.shutdown();
    }
    {
        // Automatic choice: 256 where the device allows it.
        cyfold::gpu::VulkanRunner runner;
        cyfold::gpu::VulkanRunnerConfig cfg{};
        cfg.shaderSpvDir = CYFOLD_SHADER_BINARY_DIR;
        cfg.enableValidation = false;
        CHECK(runner.initialize(cfg).isOk());
        std::cout << "[INFO] automatic parallel workgroup size: " << runner.parallelWorkgroupSize() << "\n";
        CHECK(runner.parallelWorkgroupSize() == 128u || runner.parallelWorkgroupSize() == 256u);
    }

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] GpuParallelLayoutRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] GpuParallelLayoutRegression PASSED\n";
    return 0;
}

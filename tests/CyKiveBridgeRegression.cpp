#include <cstdint>
#include <cstring>
#include <iostream>
#include <vector>

#include "cyfold/bridge/CyKiveCodec.h"

namespace {

int gFailures = 0;

void check(bool cond, const char* expr, int line) {
    if (!cond) {
        std::cerr << "[FAIL] CyKiveBridgeRegression.cpp:" << line << " -> " << expr << "\n";
        ++gFailures;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

} // namespace

int main() {
    cyfold::CompressOptions opts{};
    opts.profile = cyfold::Profile::Balanced;
    opts.level = 5u;

    cyfold::bridge::CyKiveCompressionCodec codec(opts);
    const cykive::ICompressionCodec& iface = codec;
    CHECK(iface.codecId() == cyfold::bridge::CyKiveCompressionCodec::kCodecId);

    std::vector<uint8_t> payload(140000u);
    for (size_t i = 0u; i < payload.size(); ++i) {
        payload[i] = static_cast<uint8_t>((i / 8u + (i & 7u) * 3u) & 0xFFu);
    }

    std::vector<uint8_t> compressed;
    auto stComp = iface.compress(payload, compressed);
    CHECK(stComp.isOk());
    CHECK(compressed.size() < payload.size());

    cykive::ReadLimits limits{};
    std::vector<uint8_t> decoded;
    auto stDec = iface.decompress(compressed, payload.size(), decoded, limits);
    CHECK(stDec.isOk());
    CHECK(decoded == payload);

    // Verify ReadLimits allocation ceiling enforcement
    cykive::ReadLimits tight{};
    tight.maxTotalAllocationBytes = 1024u;
    std::vector<uint8_t> blocked;
    auto stTight = iface.decompress(compressed, payload.size(), blocked, tight);
    CHECK(!stTight.isOk());
    CHECK(stTight.code == cykive::ErrorCode::AllocationLimitExceeded);

    // Verify expectedUncompressedSize mismatch detection
    auto stMismatch = iface.decompress(compressed, payload.size() + 1u, blocked, limits);
    CHECK(!stMismatch.isOk());

    if (gFailures != 0) {
        std::cerr << "[SUMMARY] CyKiveBridgeRegression FAILED with " << gFailures << " error(s).\n";
        return 1;
    }
    std::cout << "[SUMMARY] CyKiveBridgeRegression PASSED (0 errors).\n";
    return 0;
}

#include "core/Trace.h"

#include "cyfold/bridge/CyKiveCodec.h"

#include "cyfold/codec/FrameCodec.h"
#include "cyfold/core/Limits.h"

namespace cyfold::bridge {

cykive::Status CyKiveCompressionCodec::compress(
    std::span<const uint8_t> input,
    std::vector<uint8_t>& output) const {
    CYFOLD_TRACE_SCOPE("CyFold.CyKive.Compress");
    auto res = cyfold::compress(input, options_);
    if (!res.isOk()) {
        return cykive::Status::error(
            cykive::ErrorCode::CompressionError,
            "CyFold compress failed: " + res.status().toString());
    }
    output = std::move(res.value());
    return cykive::Status::ok();
}

cykive::Status CyKiveCompressionCodec::decompress(
    std::span<const uint8_t> input,
    uint64_t expectedUncompressedSize,
    std::vector<uint8_t>& output,
    const cykive::ReadLimits& limits) const {
    CYFOLD_TRACE_SCOPE("CyFold.CyKive.Decompress");
    if (expectedUncompressedSize > limits.maxTotalAllocationBytes) {
        return cykive::Status::error(
            cykive::ErrorCode::AllocationLimitExceeded,
            "CyFold expectedUncompressedSize exceeds cykive::ReadLimits::maxTotalAllocationBytes");
    }

    cyfold::DecodeLimits cyLimits{};
    cyLimits.maxUncompressedBytes = limits.maxTotalAllocationBytes;
    cyLimits.verifyHeaderChecksum = limits.verifyChecksum;
    cyLimits.verifyFrameChecksum = limits.verifyChecksum;
    cyLimits.verifyBlockChecksums = limits.verifyChecksum;

    auto infoRes = cyfold::inspectFrame(input, cyLimits);
    if (!infoRes.isOk()) {
        const cykive::ErrorCode mapped =
            (infoRes.status().code == cyfold::ErrorCode::LimitExceeded)
                ? cykive::ErrorCode::AllocationLimitExceeded
                : cykive::ErrorCode::CompressionError;
        return cykive::Status::error(mapped, "CyFold inspectFrame failed: " + infoRes.status().toString());
    }
    if (infoRes.value().uncompressedSize != expectedUncompressedSize) {
        return cykive::Status::error(
            cykive::ErrorCode::CompressionError,
            "CyFold frame uncompressedSize does not match CyKive expectedUncompressedSize");
    }

    output.resize(static_cast<size_t>(expectedUncompressedSize));
    auto decRes = cyfold::decompressToBuffer(input, output, cyLimits);
    if (!decRes.isOk()) {
        const cykive::ErrorCode mapped =
            (decRes.status().code == cyfold::ErrorCode::ChecksumMismatch)
                ? cykive::ErrorCode::ChecksumMismatch
                : cykive::ErrorCode::CompressionError;
        return cykive::Status::error(mapped, "CyFold decompress failed: " + decRes.status().toString());
    }
    return cykive::Status::ok();
}

} // namespace cyfold::bridge

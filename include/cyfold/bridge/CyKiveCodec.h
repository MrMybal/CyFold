#pragma once

#include <cstdint>
#include <span>
#include <vector>

#include "cyfold/core/Types.h"
#include "cykive/binary/Compression.h"

namespace cyfold::bridge {

// Ready-to-use adapter implementing cykive::ICompressionCodec backed by CyFold::Core.
class CyKiveCompressionCodec final : public cykive::ICompressionCodec {
public:
    static constexpr uint32_t kCodecId = 0x43594631u; // "CYF1"

    explicit CyKiveCompressionCodec(CompressOptions options = {}) noexcept
        : options_(options) {}

    [[nodiscard]] uint32_t codecId() const noexcept override {
        return kCodecId;
    }

    [[nodiscard]] const CompressOptions& options() const noexcept {
        return options_;
    }

    void setOptions(const CompressOptions& options) noexcept {
        options_ = options;
    }

    [[nodiscard]] cykive::Status compress(
        std::span<const uint8_t> input,
        std::vector<uint8_t>& output) const override;

    [[nodiscard]] cykive::Status decompress(
        std::span<const uint8_t> input,
        uint64_t expectedUncompressedSize,
        std::vector<uint8_t>& output,
        const cykive::ReadLimits& limits) const override;

private:
    CompressOptions options_{};
};

} // namespace cyfold::bridge

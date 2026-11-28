#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace cyfold {

enum class ErrorCode : uint32_t {
    Ok = 0,
    InvalidArgument,
    InvalidMagic,
    UnsupportedVersion,
    UnsupportedProfile,
    CorruptedHeader,
    CorruptedStream,
    TruncatedInput,
    OutputBufferTooSmall,
    OutputSizeMismatch,
    ChecksumMismatch,
    LimitExceeded,
    InvalidBlockIndex,
    InvalidFrequencyTable,
    InvalidLzOffset,
    GpuError,
    IoError,
    InternalError
};

[[nodiscard]] constexpr std::string_view errorCodeName(ErrorCode code) noexcept {
    switch (code) {
        case ErrorCode::Ok: return "Ok";
        case ErrorCode::InvalidArgument: return "InvalidArgument";
        case ErrorCode::InvalidMagic: return "InvalidMagic";
        case ErrorCode::UnsupportedVersion: return "UnsupportedVersion";
        case ErrorCode::UnsupportedProfile: return "UnsupportedProfile";
        case ErrorCode::CorruptedHeader: return "CorruptedHeader";
        case ErrorCode::CorruptedStream: return "CorruptedStream";
        case ErrorCode::TruncatedInput: return "TruncatedInput";
        case ErrorCode::OutputBufferTooSmall: return "OutputBufferTooSmall";
        case ErrorCode::OutputSizeMismatch: return "OutputSizeMismatch";
        case ErrorCode::ChecksumMismatch: return "ChecksumMismatch";
        case ErrorCode::LimitExceeded: return "LimitExceeded";
        case ErrorCode::InvalidBlockIndex: return "InvalidBlockIndex";
        case ErrorCode::InvalidFrequencyTable: return "InvalidFrequencyTable";
        case ErrorCode::InvalidLzOffset: return "InvalidLzOffset";
        case ErrorCode::GpuError: return "GpuError";
        case ErrorCode::IoError: return "IoError";
        case ErrorCode::InternalError: return "InternalError";
    }
    return "Unknown";
}

struct Status {
    ErrorCode code = ErrorCode::Ok;
    std::string message;

    [[nodiscard]] static Status ok() noexcept {
        return Status{};
    }

    [[nodiscard]] static Status error(ErrorCode code, std::string message) {
        return Status{code, std::move(message)};
    }

    [[nodiscard]] bool isOk() const noexcept {
        return code == ErrorCode::Ok;
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return isOk();
    }

    [[nodiscard]] std::string toString() const {
        if (isOk()) {
            return "Ok";
        }
        std::string out(errorCodeName(code));
        if (!message.empty()) {
            out.append(": ");
            out.append(message);
        }
        return out;
    }
};

template <typename T>
class Result {
public:
    Result(const T& value) : value_(value), status_(Status::ok()) {}
    Result(T&& value) : value_(std::move(value)), status_(Status::ok()) {}
    Result(Status status) : value_(std::nullopt), status_(std::move(status)) {}

    [[nodiscard]] bool isOk() const noexcept {
        return status_.isOk() && value_.has_value();
    }

    [[nodiscard]] explicit operator bool() const noexcept {
        return isOk();
    }

    [[nodiscard]] const Status& status() const noexcept {
        return status_;
    }

    [[nodiscard]] T& value() & {
        return *value_;
    }

    [[nodiscard]] const T& value() const& {
        return *value_;
    }

    [[nodiscard]] T value() && {
        return std::move(*value_);
    }

private:
    std::optional<T> value_;
    Status status_;
};

} // namespace cyfold

#pragma once

#include <cstdint>
#include <string_view>

namespace cyfold {

inline constexpr uint32_t kVersionMajor = 0;
inline constexpr uint32_t kVersionMinor = 2;
inline constexpr uint32_t kVersionPatch = 0;
// Container version byte written by default (FrameLayout::Classic). Each FrameLayout value is the
// container version byte of that layout (Parallel = 2).
inline constexpr uint32_t kFormatVersion = 1;

[[nodiscard]] constexpr std::string_view versionString() noexcept {
    return "0.2.0";
}

} // namespace cyfold

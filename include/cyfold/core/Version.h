#pragma once

#include <cstdint>
#include <string_view>

namespace cyfold {

inline constexpr uint32_t kVersionMajor = 0;
inline constexpr uint32_t kVersionMinor = 3;
inline constexpr uint32_t kVersionPatch = 1;
// Container version byte written by default (FrameLayout::Classic). Each FrameLayout value is the
// container version byte of that layout (Parallel = 2).
inline constexpr uint32_t kFormatVersion = 1;

[[nodiscard]] constexpr std::string_view versionString() noexcept {
    return "0.3.1";
}

} // namespace cyfold

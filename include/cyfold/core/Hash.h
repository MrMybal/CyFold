#pragma once

#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>

namespace cyfold {

// Standard, deterministic XXH64 (zero external dependencies, strict little-endian reads).
class Xxh64 {
public:
    static constexpr uint64_t kPrime1 = 0x9E3779B185EBCA87ULL;
    static constexpr uint64_t kPrime2 = 0xC2B2AE3D27D4EB4FULL;
    static constexpr uint64_t kPrime3 = 0x165667B19E3779F9ULL;
    static constexpr uint64_t kPrime4 = 0x85EBCA77C2B2AE63ULL;
    static constexpr uint64_t kPrime5 = 0x27D4EB2F165667C5ULL;

    [[nodiscard]] static uint64_t hash(const void* data, size_t len, uint64_t seed = 0ULL) noexcept {
        // Length-driven loops: no pointer is ever formed past one-past-the-end (and nullptr+0 is
        // never offset), which keeps the function free of UB for empty / null inputs.
        const auto* p = static_cast<const uint8_t*>(data);
        size_t remaining = len;
        uint64_t h64 = 0ULL;

        if (remaining >= 32u) {
            uint64_t v1 = seed + kPrime1 + kPrime2;
            uint64_t v2 = seed + kPrime2;
            uint64_t v3 = seed;
            uint64_t v4 = seed - kPrime1;

            do {
                v1 = round(v1, readLe64(p));
                v2 = round(v2, readLe64(p + 8));
                v3 = round(v3, readLe64(p + 16));
                v4 = round(v4, readLe64(p + 24));
                p += 32;
                remaining -= 32u;
            } while (remaining >= 32u);

            h64 = rotl64(v1, 1) + rotl64(v2, 7) + rotl64(v3, 12) + rotl64(v4, 18);
            h64 = mergeRound(h64, v1);
            h64 = mergeRound(h64, v2);
            h64 = mergeRound(h64, v3);
            h64 = mergeRound(h64, v4);
        } else {
            h64 = seed + kPrime5;
        }

        h64 += static_cast<uint64_t>(len);

        while (remaining >= 8u) {
            const uint64_t k1 = round(0ULL, readLe64(p));
            h64 ^= k1;
            h64 = rotl64(h64, 27) * kPrime1 + kPrime4;
            p += 8;
            remaining -= 8u;
        }

        if (remaining >= 4u) {
            h64 ^= static_cast<uint64_t>(readLe32(p)) * kPrime1;
            h64 = rotl64(h64, 23) * kPrime2 + kPrime3;
            p += 4;
            remaining -= 4u;
        }

        while (remaining > 0u) {
            h64 ^= static_cast<uint64_t>(*p) * kPrime5;
            h64 = rotl64(h64, 11) * kPrime1;
            ++p;
            --remaining;
        }

        return avalanche(h64);
    }

    [[nodiscard]] static uint64_t hash(std::span<const uint8_t> data, uint64_t seed = 0ULL) noexcept {
        return hash(data.data(), data.size(), seed);
    }

private:
    [[nodiscard]] static constexpr uint64_t rotl64(uint64_t x, unsigned r) noexcept {
        return (x << r) | (x >> (64u - r));
    }

    // memcpy loads compile to a single (unaligned) load; byte-swapped only on big-endian hosts.
    [[nodiscard]] static uint32_t readLe32(const uint8_t* p) noexcept {
        uint32_t v;
        std::memcpy(&v, p, sizeof(v));
        if constexpr (std::endian::native == std::endian::big) {
            v = ((v & 0x000000FFu) << 24u) | ((v & 0x0000FF00u) << 8u) |
                ((v & 0x00FF0000u) >> 8u) | ((v & 0xFF000000u) >> 24u);
        }
        return v;
    }

    [[nodiscard]] static uint64_t readLe64(const uint8_t* p) noexcept {
        uint64_t v;
        std::memcpy(&v, p, sizeof(v));
        if constexpr (std::endian::native == std::endian::big) {
            v = (static_cast<uint64_t>(readLe32(p)) | (static_cast<uint64_t>(readLe32(p + 4)) << 32u));
        }
        return v;
    }

    [[nodiscard]] static constexpr uint64_t round(uint64_t acc, uint64_t input) noexcept {
        acc += input * kPrime2;
        acc = rotl64(acc, 31);
        acc *= kPrime1;
        return acc;
    }

    [[nodiscard]] static constexpr uint64_t mergeRound(uint64_t acc, uint64_t val) noexcept {
        val = round(0ULL, val);
        acc ^= val;
        acc = acc * kPrime1 + kPrime4;
        return acc;
    }

    [[nodiscard]] static constexpr uint64_t avalanche(uint64_t h) noexcept {
        h ^= h >> 33u;
        h *= kPrime2;
        h ^= h >> 29u;
        h *= kPrime3;
        h ^= h >> 32u;
        return h;
    }
};

[[nodiscard]] inline uint64_t xxh64(const void* data, size_t len, uint64_t seed = 0ULL) noexcept {
    return Xxh64::hash(data, len, seed);
}

[[nodiscard]] inline uint64_t xxh64(std::span<const uint8_t> data, uint64_t seed = 0ULL) noexcept {
    return Xxh64::hash(data, seed);
}

} // namespace cyfold

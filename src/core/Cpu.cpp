#include "cyfold/core/Cpu.h"

#include <atomic>

#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
    #include <intrin.h>
#elif (defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__))
    #include <cpuid.h>
    #include <immintrin.h>
#endif

#if defined(__APPLE__) && (defined(__x86_64__) || defined(__i386__))
    #include <sys/sysctl.h>
    #include <sys/types.h>
#endif

#if defined(__linux__) && defined(__aarch64__)
    #include <sys/auxv.h>
    #ifndef HWCAP_SVE
        #define HWCAP_SVE (1UL << 22)
    #endif
#endif

namespace cyfold {

namespace {

std::atomic<uint8_t> gSimdOverride{static_cast<uint8_t>(SimdBackend::Automatic)};

#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || \
    ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)))
uint64_t readXcr0() noexcept {
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    uint32_t eax = 0u;
    uint32_t edx = 0u;
    __asm__ __volatile__("xgetbv" : "=a"(eax), "=d"(edx) : "c"(0));
    return (static_cast<uint64_t>(edx) << 32u) | static_cast<uint64_t>(eax);
#endif
}

void queryCpuid(int leaf, int subleaf, uint32_t regs[4]) noexcept {
#if defined(_MSC_VER)
    int info[4] = {0, 0, 0, 0};
    __cpuidex(info, leaf, subleaf);
    for (int i = 0; i < 4; ++i) {
        regs[i] = static_cast<uint32_t>(info[i]);
    }
#else
    __cpuid_count(static_cast<unsigned int>(leaf), static_cast<unsigned int>(subleaf),
                  regs[0], regs[1], regs[2], regs[3]);
#endif
}
#endif

CpuFeatures detectCpuFeaturesUncached() noexcept {
    CpuFeatures f{};
#if (defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))) || \
    ((defined(__GNUC__) || defined(__clang__)) && (defined(__x86_64__) || defined(__i386__)))
    uint32_t regs[4] = {0, 0, 0, 0};
    queryCpuid(0, 0, regs);
    const uint32_t maxLeaf = regs[0];
    // Vendor string "AuthenticAMD" = EBX "Auth", EDX "enti", ECX "cAMD".
    const bool isAmd = regs[1] == 0x68747541u && regs[3] == 0x69746E65u && regs[2] == 0x444D4163u;

    if (maxLeaf >= 1u) {
        queryCpuid(1, 0, regs);
        f.sse2 = (regs[3] & (1u << 26u)) != 0u;
        const bool osXsave = (regs[2] & (1u << 27u)) != 0u;
        const bool avx = (regs[2] & (1u << 28u)) != 0u;

        if (osXsave && avx && maxLeaf >= 7u) {
            const uint64_t xcr0 = readXcr0();
            const bool ymmEnabled = (xcr0 & 0x6ULL) == 0x6ULL;
            const bool zmmEnabled = (xcr0 & 0xE6ULL) == 0xE6ULL;

            queryCpuid(7, 0, regs);
            if (ymmEnabled) {
                f.avx2 = (regs[1] & (1u << 5u)) != 0u;
            }
            bool zmmUsable = zmmEnabled;
#if defined(__APPLE__)
            // macOS enables the AVX-512 register state lazily (on first use), so XCR0 does not
            // advertise ZMM state up front; the kernel reports support through sysctl instead.
            if (!zmmUsable && ymmEnabled) {
                int value = 0;
                size_t size = sizeof(value);
                zmmUsable = sysctlbyname("hw.optional.avx512f", &value, &size, nullptr, 0) == 0 && value != 0;
            }
#endif
            if (zmmUsable && ymmEnabled) {
                const bool avx512f = (regs[1] & (1u << 16u)) != 0u;
                const bool avx512dq = (regs[1] & (1u << 17u)) != 0u;
                const bool avx512bw = (regs[1] & (1u << 30u)) != 0u;
                const bool avx512vl = (regs[1] & (1u << 31u)) != 0u;
                // The AVX-512 backend also calls AVX2 kernels: require AVX2 explicitly (a hypervisor
                // may mask the AVX2 CPUID bit while still exposing AVX-512F).
                f.avx512 = f.avx2 && avx512f && avx512dq && avx512bw && avx512vl;
                f.slowGather512 = f.avx512 && isAmd;
            }
        }
    }
#elif defined(__aarch64__) || defined(_M_ARM64)
    f.neon = true;
#if defined(__linux__)
    const unsigned long hwcap = getauxval(AT_HWCAP);
    f.sve = (hwcap & HWCAP_SVE) != 0UL;
#endif
#endif
    return f;
}

} // namespace

CpuFeatures detectCpuFeatures() noexcept {
    static const CpuFeatures kCached = detectCpuFeaturesUncached();
    return kCached;
}

bool isSimdBackendSupported(SimdBackend backend) noexcept {
    const CpuFeatures f = detectCpuFeatures();
    switch (backend) {
        case SimdBackend::Automatic:
        case SimdBackend::Scalar:
            return true;
        case SimdBackend::Sse2:
#if defined(CYFOLD_HAS_SSE2_TU)
            return f.sse2;
#else
            return false;
#endif
        case SimdBackend::Avx2:
#if defined(CYFOLD_HAS_AVX2_TU)
            return f.avx2;
#else
            return false;
#endif
        case SimdBackend::Avx512:
#if defined(CYFOLD_HAS_AVX512_TU)
            return f.avx512;
#else
            return false;
#endif
        case SimdBackend::Neon:
#if defined(CYFOLD_HAS_NEON_TU)
            return f.neon;
#else
            return false;
#endif
        case SimdBackend::Sve:
            return false; // SVE TU reserved; falls back to NEON/Scalar
    }
    return false;
}

void setSimdBackendOverride(SimdBackend backend) noexcept {
    gSimdOverride.store(static_cast<uint8_t>(backend), std::memory_order_relaxed);
}

SimdBackend simdBackendOverride() noexcept {
    return static_cast<SimdBackend>(gSimdOverride.load(std::memory_order_relaxed));
}

namespace {

SimdBackend resolveAutomaticBackend() noexcept {
    if (isSimdBackendSupported(SimdBackend::Avx512)) {
        return SimdBackend::Avx512;
    }
    if (isSimdBackendSupported(SimdBackend::Avx2)) {
        return SimdBackend::Avx2;
    }
    if (isSimdBackendSupported(SimdBackend::Neon)) {
        return SimdBackend::Neon;
    }
    if (isSimdBackendSupported(SimdBackend::Sse2)) {
        return SimdBackend::Sse2;
    }
    return SimdBackend::Scalar;
}

} // namespace

SimdBackend activeSimdBackend() noexcept {
    const SimdBackend forced = simdBackendOverride();
    if (forced != SimdBackend::Automatic && isSimdBackendSupported(forced)) {
        return forced;
    }
    static const SimdBackend kAutomatic = resolveAutomaticBackend();
    return kAutomatic;
}

void bulkCopyBytes(void* dst, const void* src, size_t bytes) noexcept {
    switch (activeSimdBackend()) {
#if defined(CYFOLD_HAS_AVX512_TU)
        case SimdBackend::Avx512:
            bulkCopyBytesAvx512(dst, src, bytes);
            return;
#endif
#if defined(CYFOLD_HAS_AVX2_TU)
        case SimdBackend::Avx2:
            bulkCopyBytesAvx2(dst, src, bytes);
            return;
#endif
#if defined(CYFOLD_HAS_NEON_TU)
        case SimdBackend::Neon:
            bulkCopyBytesNeon(dst, src, bytes);
            return;
#endif
        default:
            bulkCopyBytesScalar(dst, src, bytes);
            return;
    }
}

void matchCopyBytes(uint8_t* dst, size_t offset, size_t length) noexcept {
    switch (activeSimdBackend()) {
#if defined(CYFOLD_HAS_AVX512_TU)
        case SimdBackend::Avx512:
            matchCopyBytesAvx512(dst, offset, length);
            return;
#endif
#if defined(CYFOLD_HAS_AVX2_TU)
        case SimdBackend::Avx2:
            matchCopyBytesAvx2(dst, offset, length);
            return;
#endif
#if defined(CYFOLD_HAS_NEON_TU)
        case SimdBackend::Neon:
            matchCopyBytesNeon(dst, offset, length);
            return;
#endif
        default:
            matchCopyBytesScalar(dst, offset, length);
            return;
    }
}

} // namespace cyfold

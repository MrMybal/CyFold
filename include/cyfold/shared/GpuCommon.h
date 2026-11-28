#ifndef CYFOLD_SHARED_GPU_COMMON_H
#define CYFOLD_SHARED_GPU_COMMON_H

#if defined(__SLANG__)
    #define CYFOLD_SHARED_NAMESPACE_BEGIN namespace cyfold { namespace gpu {
    #define CYFOLD_SHARED_NAMESPACE_END } }
    #define CYFOLD_PUBLIC public
    #define CYFOLD_ALIGN16
    #define CYFOLD_U32 uint
    #define CYFOLD_FIELD_U32 public uint
    #define CYFOLD_I32 int
    #define CYFOLD_STATIC_ASSERT(cond, msg)
    #define CYFOLD_CONSTEXPR public static const
#else
    #include <cstddef>
    #include <cstdint>

    #define CYFOLD_SHARED_NAMESPACE_BEGIN namespace cyfold::gpu {
    #define CYFOLD_SHARED_NAMESPACE_END }
    #define CYFOLD_PUBLIC
    #define CYFOLD_ALIGN16 alignas(16)
    #define CYFOLD_U32 std::uint32_t
    #define CYFOLD_FIELD_U32 std::uint32_t
    #define CYFOLD_I32 std::int32_t
    #define CYFOLD_STATIC_ASSERT(cond, msg) static_assert((cond), msg)
    #define CYFOLD_CONSTEXPR inline constexpr
#endif

#endif // CYFOLD_SHARED_GPU_COMMON_H

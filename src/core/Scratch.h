#pragma once

// Internal per-thread decode scratch (not installed).
//
// Block decoders need temporary buffers (rANS sub-streams, Structured/Texture intermediate data).
// Allocating them per block costs a heap round-trip per 64 KiB block and causes allocator
// contention when blocks are decoded on many threads. Instead every thread keeps a few lazily
// grown buffers that are reused across blocks and never value-initialised.
// The memory is released by cyfold::releaseThreadDecodeScratch() or at thread exit.

#include <cstddef>
#include <cstdint>

namespace cyfold::detail {

enum class ScratchSlot : uint32_t {
    Balanced = 0,      // rANS literal + code streams of a Balanced block
    StructuredA = 1,   // Structured: filtered / intermediate data
    StructuredB = 2,   // Structured: second ping-pong buffer
    Texture = 3,       // Texture: stream-split buffer
    Count = 4
};

// Returns a buffer of at least `bytes` bytes for the calling thread, or nullptr on allocation
// failure. The content is unspecified. Valid until the next call with the same slot on this thread.
[[nodiscard]] uint8_t* threadScratch(ScratchSlot slot, size_t bytes) noexcept;

} // namespace cyfold::detail

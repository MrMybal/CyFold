#include "Scratch.h"

#include <memory>
#include <new>

#include "cyfold/codec/FrameCodec.h"

namespace cyfold {

namespace {

struct ThreadScratch {
    std::unique_ptr<uint8_t[]> buffers[static_cast<size_t>(detail::ScratchSlot::Count)];
    size_t sizes[static_cast<size_t>(detail::ScratchSlot::Count)] = {};
};

ThreadScratch& localScratch() noexcept {
    thread_local ThreadScratch tls;
    return tls;
}

} // namespace

namespace detail {

uint8_t* threadScratch(ScratchSlot slot, size_t bytes) noexcept {
    ThreadScratch& tls = localScratch();
    const size_t idx = static_cast<size_t>(slot);
    if (bytes > tls.sizes[idx] || !tls.buffers[idx]) {
        // Grow to the next 64 KiB multiple (one block + slack) so repeated calls do not reallocate.
        const size_t want = ((bytes > 0u ? bytes : 1u) + 0xFFFFu) & ~size_t{0xFFFFu};
        tls.buffers[idx].reset();
        tls.sizes[idx] = 0u;
        uint8_t* p = new (std::nothrow) uint8_t[want];
        if (p == nullptr) {
            return nullptr;
        }
        tls.buffers[idx].reset(p);
        tls.sizes[idx] = want;
    }
    return tls.buffers[idx].get();
}

} // namespace detail

void releaseThreadDecodeScratch() noexcept {
    ThreadScratch& tls = localScratch();
    for (size_t i = 0u; i < static_cast<size_t>(detail::ScratchSlot::Count); ++i) {
        tls.buffers[i].reset();
        tls.sizes[i] = 0u;
    }
}

} // namespace cyfold

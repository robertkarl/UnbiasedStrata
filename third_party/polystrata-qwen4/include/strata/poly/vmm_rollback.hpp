#pragma once

#include <cstddef>
#include <exception>
#include <vector>

namespace strata::poly {

// Execute atomic multi-range VMM mapping with stream-synchronized rollback on failure.
// When any map_fn(i) throws, sync_fn() is invoked before any unmap_fn(i, prev_mapped[i])
// so queued asynchronous device operations (such as cudaMemsetAsync zero_vram) finish before
// virtual addresses are unmapped and backing handles are returned to a pool or released.
template <class MapFn, class SyncFn, class UnmapFn>
void map_ranges_with_rollback(size_t count, const std::vector<size_t>& prev_mapped, MapFn&& map_fn,
                              SyncFn&& sync_fn, UnmapFn&& unmap_fn) {
    try {
        for (size_t i = 0; i < count; ++i) {
            map_fn(i);
        }
    } catch (...) {
        sync_fn();
        for (size_t i = 0; i < count; ++i) {
            const size_t prev = i < prev_mapped.size() ? prev_mapped[i] : 0;
            unmap_fn(i, prev);
        }
        throw;
    }
}

}  // namespace strata::poly
